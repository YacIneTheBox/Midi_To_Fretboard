import hashlib
import json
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


def _compute_file_hash(file_path: str, max_duration_sec: float | None) -> str:
    h = hashlib.sha1()
    h.update(f"v5:dur={max_duration_sec}:".encode("utf-8"))
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()[:16]


def compute_file_hash(file_path: str, max_duration_sec: float | None = None) -> str:
    """Empreinte du fichier audio (sert de clé de cache)."""
    return _compute_file_hash(file_path, max_duration_sec)


def decode_to_wav(input_audio_path: str, out_path: str, sr: int, channels: int,
                  max_duration_sec: float | None = None) -> None:
    """Décode n'importe quel format audio (mp3, m4a…) en WAV float32 via ffmpeg."""
    cmd = ["ffmpeg", "-y", "-i", input_audio_path]
    if max_duration_sec:
        cmd += ["-t", str(max_duration_sec)]
    cmd += ["-ar", str(sr), "-ac", str(channels), "-c:a", "pcm_f32le", out_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Erreur ffmpeg lors du décodage de {input_audio_path} : {res.stderr[-800:]}")


def separate_guitar_stems(
    input_audio_path: str,
    max_duration_sec: float | None = None,
) -> dict[str, str]:
    """
    Sépare un fichier audio complet en pistes isolées via Demucs v4 (`htdemucs_6s`) sur GPU :
    - `guitar_stem`: piste de guitare pure (sans batterie, sans chant, sans basse)
    - `harmonic_stem`: guitare + harmonie (piano/other) sans batterie ni chant
    - `bass_stem`: piste de basse isolée (pour fondations d'accords et fingerstyle)

    - `mix`: le mélange original (22050 Hz mono), à transcrire tel quel si `is_solo`
    - `is_solo`: "true" si l'enregistrement ne contient ni batterie ni chant significatifs

    Retourne un dictionnaire contenant les chemins vers les fichiers WAV 22050 Hz mono.
    Utilise un cache disque par empreinte SHA-1 pour accélérer les changements de mode.
    `max_duration_sec=None` traite le morceau entier.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    file_hash = _compute_file_hash(input_audio_path, max_duration_sec)
    stem_dir = os.path.join(CACHE_DIR, file_hash)

    guitar_path = os.path.join(stem_dir, "guitar_22k.wav")
    guitar_16k_path = os.path.join(stem_dir, "guitar_16k.wav")
    harmonic_path = os.path.join(stem_dir, "harmonic_22k.wav")
    bass_path = os.path.join(stem_dir, "bass_22k.wav")
    mix_path = os.path.join(stem_dir, "mix_22k.wav")
    mix_16k_path = os.path.join(stem_dir, "mix_16k.wav")
    meta_path = os.path.join(stem_dir, "stems_meta.json")

    cached_files = (guitar_path, guitar_16k_path, harmonic_path, bass_path, mix_path, mix_16k_path, meta_path)
    if all(os.path.exists(p) for p in cached_files):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        return {
            "guitar": guitar_path,
            "guitar_16k": guitar_16k_path,
            "harmonic": harmonic_path,
            "bass": bass_path,
            "mix": mix_path,
            "mix_16k": mix_16k_path,
            "is_solo": meta["is_solo"],
            "cached": "true",
        }

    os.makedirs(stem_dir, exist_ok=True)

    # 1. Décodage stéréo 44100 Hz via ffmpeg pour Demucs
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_44k:
        decode_to_wav(input_audio_path, tmp_44k.name, 44100, 2, max_duration_sec)
        audio_44k, sr = sf.read(tmp_44k.name, dtype="float32")

    if audio_44k.ndim == 1:
        audio_44k = np.stack([audio_44k, audio_44k], axis=-1)

    import torch
    from demucs.apply import apply_model

    model, device = _get_demucs_model()

    # Format attendu par Demucs : (batch=1, channels=2, samples).
    # Le morceau entier reste en mémoire CPU : Demucs n'envoie au GPU que des segments
    # de quelques secondes, ce qui évite de saturer la carte sur un morceau long.
    wav_tensor = torch.from_numpy(np.ascontiguousarray(audio_44k.T)).unsqueeze(0)
    ref = wav_tensor.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    wav_norm = (wav_tensor - ref_mean) / ref_std

    def _separate(run_device: str):
        with torch.no_grad():
            return apply_model(
                model,
                wav_norm,
                shifts=2 if run_device == "cuda" else 0,
                split=True,
                overlap=0.25,
                device=run_device,
            )[0]

    try:
        sources = _separate(device)
    except torch.OutOfMemoryError:
        # Carte graphique saturée (autre programme, morceau très long) : repli sur le CPU
        torch.cuda.empty_cache()
        model.to("cpu")
        try:
            sources = _separate("cpu")
        finally:
            model.to(device)
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()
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

    # Sous-échantillonnage direct depuis 44100 Hz (filtre polyphase anti-repliement, sans double rééchantillonnage)
    from scipy.signal import resample_poly

    lead_22k = resample_poly(lead_signal, up=1, down=2).astype(np.float32)
    lead_16k = resample_poly(lead_signal, up=160, down=441).astype(np.float32)
    harm_22k = resample_poly(harmonic_signal, up=1, down=2).astype(np.float32)
    bass_22k = resample_poly(bass_mono, up=1, down=2).astype(np.float32)
    mix_22k = resample_poly(mix_mono, up=1, down=2).astype(np.float32)
    mix_16k = resample_poly(mix_mono, up=160, down=441).astype(np.float32)

    # Protection anti-saturation uniquement (préserve la dynamique et évite d'amplifier le bruit)
    def _safe_float(sig: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(sig)) + 1e-8)
        if peak > 0.99:
            return (sig / peak * 0.95).astype(np.float32)
        return sig.astype(np.float32)

    sf.write(guitar_path, _safe_float(lead_22k), 22050, subtype="FLOAT")
    sf.write(guitar_16k_path, _safe_float(lead_16k), 16000, subtype="FLOAT")
    sf.write(harmonic_path, _safe_float(harm_22k), 22050, subtype="FLOAT")
    sf.write(bass_path, _safe_float(bass_22k), 22050, subtype="FLOAT")
    sf.write(mix_path, _safe_float(mix_22k), 22050, subtype="FLOAT")
    sf.write(mix_16k_path, _safe_float(mix_16k), 16000, subtype="FLOAT")

    is_solo = "true" if is_solo_instrumental else "false"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "is_solo": is_solo,
            "drums_rms": drums_rms,
            "vocals_rms": vocals_rms,
            "mix_rms": mix_rms,
        }, f)

    return {
        "guitar": guitar_path,
        "guitar_16k": guitar_16k_path,
        "harmonic": harmonic_path,
        "bass": bass_path,
        "mix": mix_path,
        "mix_16k": mix_16k_path,
        "is_solo": is_solo,
        "cached": "false",
    }
