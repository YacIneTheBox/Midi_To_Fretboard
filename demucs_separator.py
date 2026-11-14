import hashlib
import os
import subprocess
import tempfile
import numpy as np
import soundfile as sf

_CACHED_MODEL = None
_CACHED_DEVICE = None
CACHE_DIR = os.path.join(tempfile.gettempdir(), "bf_demucs_stems_cache")


def _get_demucs_model():
    """Charge et garde en mémoire le modèle Demucs v4 6-stems (`htdemucs_6s`) sur GPU CUDA."""
    global _CACHED_MODEL, _CACHED_DEVICE
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL, _CACHED_DEVICE

    import torch
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("htdemucs_6s")
    model.to(device)
    model.eval()
    _CACHED_MODEL = model
    _CACHED_DEVICE = device
    return model, device


def _compute_file_hash(file_path: str, max_duration_sec: float) -> str:
    h = hashlib.sha1()
    h.update(f"v3_hq:dur={max_duration_sec}:".encode("utf-8"))
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()[:16]


def separate_guitar_stems(
    input_audio_path: str,
    max_duration_sec: float = 90.0,
) -> dict[str, str]:
    """
    Sépare un fichier audio complet en pistes isolées via Demucs v4 (`htdemucs_6s`) sur GPU :
    - `guitar_stem`: piste de guitare pure (sans batterie, sans chant, sans basse)
    - `harmonic_stem`: guitare + harmonie (piano/other) sans batterie ni chant
    - `bass_stem`: piste de basse isolée (pour fondations d'accords et fingerstyle)

    Retourne un dictionnaire contenant les chemins vers les fichiers WAV 22050 Hz mono.
    Utilise un cache disque par empreinte SHA-1 pour accélérer les changements de mode.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    file_hash = _compute_file_hash(input_audio_path, max_duration_sec)
    stem_dir = os.path.join(CACHE_DIR, file_hash)

    guitar_path = os.path.join(stem_dir, "guitar_22k.wav")
    harmonic_path = os.path.join(stem_dir, "harmonic_22k.wav")
    bass_path = os.path.join(stem_dir, "bass_22k.wav")

    if (
        os.path.exists(guitar_path)
        and os.path.exists(harmonic_path)
        and os.path.exists(bass_path)
    ):
        return {
            "guitar": guitar_path,
            "harmonic": harmonic_path,
            "bass": bass_path,
            "cached": "true",
        }

    os.makedirs(stem_dir, exist_ok=True)

    # 1. Décodage stéréo 44100 Hz via ffmpeg pour Demucs
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_44k:
        cmd = [
            "ffmpeg",
            "-y",
            "-i", input_audio_path,
            "-t", str(max_duration_sec),
            "-ar", "44100",
            "-ac", "2",
            tmp_44k.name,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Erreur ffmpeg lors de la préparation Demucs : {res.stderr}")

        audio_44k, sr = sf.read(tmp_44k.name, dtype="float32")

    if audio_44k.ndim == 1:
        audio_44k = np.stack([audio_44k, audio_44k], axis=-1)

    import torch
    from demucs.apply import apply_model

    model, device = _get_demucs_model()

    # Format attendu par Demucs : (batch=1, channels=2, samples)
    wav_tensor = torch.from_numpy(audio_44k.T).unsqueeze(0).to(device)
    ref = wav_tensor.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    wav_norm = (wav_tensor - ref_mean) / ref_std

    with torch.no_grad():
        sources = apply_model(
            model,
            wav_norm,
            shifts=2 if device == "cuda" else 0,
            split=True,
            overlap=0.25,
            device=device,
        )[0]
        sources = sources * ref_std + ref_mean

    # Stems de htdemucs_6s : ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano']
    src_map = {name: sources[idx].cpu().numpy() for idx, name in enumerate(model.sources)}

    drums_mono = src_map["drums"].mean(axis=0)
    vocals_mono = src_map["vocals"].mean(axis=0)
    guitar_mono = src_map["guitar"].mean(axis=0)
    other_mono = src_map["other"].mean(axis=0)
    piano_mono = src_map["piano"].mean(axis=0)
    bass_mono = src_map["bass"].mean(axis=0)

    mix_mono = audio_44k.mean(axis=-1)
    mix_rms = float(np.sqrt(np.mean(mix_mono ** 2)) + 1e-9)
    drums_rms = float(np.sqrt(np.mean(drums_mono ** 2)))
    vocals_rms = float(np.sqrt(np.mean(vocals_mono ** 2)))
    guitar_rms = float(np.sqrt(np.mean(guitar_mono ** 2)) + 1e-9)
    other_rms = float(np.sqrt(np.mean((other_mono + piano_mono) ** 2)) + 1e-9)

    # Si l'enregistrement est déjà une guitare seule / instrumentale (sans batterie ni chant significatifs),
    # htdemucs_6s répartit parfois les cordes graves (E2/A2) dans 'bass' et les attaques nylon dans 'piano'.
    # On recombine tous les stems non-vocaux/non-percussifs pour conserver 100% des transitoires et des basses.
    is_solo_instrumental = (drums_rms + vocals_rms) < (0.18 * mix_rms)

    if is_solo_instrumental:
        lead_signal = guitar_mono + other_mono + piano_mono + bass_mono
    elif guitar_rms < 0.008 and other_rms > guitar_rms * 2.0:
        lead_signal = guitar_mono + 0.85 * (other_mono + piano_mono)
    else:
        # Guitare principale + léger soutien de `other` (certaines guitares avec effets sont dans `other`)
        lead_signal = guitar_mono + 0.25 * other_mono

    harmonic_signal = guitar_mono + 0.55 * other_mono + 0.45 * piano_mono + 0.30 * bass_mono

    # Sous-échantillonnage haute précision 44100 Hz -> 22050 Hz avec filtre anti-repliement (anti-aliasing)
    from scipy.signal import resample_poly

    lead_22k = resample_poly(lead_signal, up=1, down=2).astype(np.float32)
    harm_22k = resample_poly(harmonic_signal, up=1, down=2).astype(np.float32)
    bass_22k = resample_poly(bass_mono, up=1, down=2).astype(np.float32)

    # Normalisation douce pour optimiser la plage dynamique de Basic Pitch / Librosa
    def _norm(sig: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(sig)) + 1e-8)
        if peak > 0.002:
            return (sig / peak * 0.92).astype(np.float32)
        return sig.astype(np.float32)

    sf.write(guitar_path, _norm(lead_22k), 22050)
    sf.write(harmonic_path, _norm(harm_22k), 22050)
    sf.write(bass_path, _norm(bass_22k), 22050)

    return {
        "guitar": guitar_path,
        "harmonic": harmonic_path,
        "bass": bass_path,
        "cached": "false",
    }
