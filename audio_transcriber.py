"""
Pipeline audio → notes fidèles, mises en cache.

- source="solo" : l'audio est transcrit directement (guitare seule, recommandé).
- source="band" : Demucs isole la guitare avant transcription (morceau avec groupe).
- source="auto" : Demucs détecte s'il y a batterie/chant ; sinon transcrit l'original.
"""
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Callable

from midi_parser import Note

PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
CACHE_DIR = os.path.join(tempfile.gettempdir(), "bf_demucs_stems_cache")
ANALYSIS_ENGINE_VERSION = "v5_hr_guitar"

BACKENDS = ("guitar_gaps", "guitar_fl")
DEFAULT_BACKEND = "guitar_gaps"

_NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_DIATONIC = (0, 2, 4, 5, 7, 9, 11)


@dataclass
class Transcription:
    notes: list[Note]
    beat_chords: list[dict] = field(default_factory=list)
    source: str = "solo"
    backend: str = DEFAULT_BACKEND


def _file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def backend_for(guitar: str | None) -> str:
    """Moteur par défaut selon le type de guitare (cost_model.GUITAR_PROFILES[…]["backend"])."""
    if guitar is None:
        return DEFAULT_BACKEND
    from cost_model import GUITAR_PROFILES
    return GUITAR_PROFILES[guitar].get("backend", DEFAULT_BACKEND)


def _detect_beat_chords(harmonic_wav: str, bass_wav: str | None) -> list[dict]:
    """Étiquettes d'accords (gabarits majeur/mineur) pour le contexte d'affichage uniquement."""
    import librosa
    import numpy as np

    y_harm, sr = librosa.load(harmonic_wav, sr=22050, mono=True)
    duration = float(len(y_harm)) / sr

    _, beat_frames = librosa.beat.beat_track(y=y_harm, sr=sr)
    beat_frames = np.asarray(beat_frames, dtype=int)
    if beat_frames.size < 4:
        beat_times = np.arange(0.0, duration, 0.5)
        beat_frames = librosa.time_to_frames(beat_times, sr=sr)

    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    if bass_wav and os.path.exists(bass_wav):
        y_bass, _ = librosa.load(bass_wav, sr=22050, mono=True)
        chroma_b = librosa.feature.chroma_cqt(
            y=y_bass, sr=sr, fmin=librosa.note_to_hz("E1"), n_octaves=3
        )
        n = min(chroma.shape[1], chroma_b.shape[1])
        chroma = chroma[:, :n] + 0.45 * chroma_b[:, :n]

    global_c = np.mean(chroma, axis=1)
    best_root = max(range(12), key=lambda r: sum(global_c[(r + o) % 12] for o in _DIATONIC))
    diatonic_pcs = {(best_root + o) % 12 for o in _DIATONIC}

    templates, chord_tones = {}, {}
    for r in range(12):
        for suffix, third in (("", 4), ("m", 3)):
            v = np.zeros(12)
            v[[r, (r + third) % 12, (r + 7) % 12]] = [1.0, 0.85, 0.9]
            templates[_NOTES[r] + suffix] = v / np.linalg.norm(v)
            chord_tones[_NOTES[r] + suffix] = (r, (r + third) % 12, (r + 7) % 12)

    step = 2
    bounds = list(beat_frames[::step]) + [chroma.shape[1]]
    beat_chords = []
    for f0, f1 in zip(bounds[:-1], bounds[1:]):
        f0, f1 = int(f0), int(min(f1, chroma.shape[1]))
        if f1 <= f0:
            continue
        seg = np.mean(chroma[:, f0:f1], axis=1)
        norm = float(np.linalg.norm(seg))
        if norm < 1e-4:
            continue
        seg = seg / norm

        def score(name):
            in_scale = sum(1 for pc in chord_tones[name] if pc in diatonic_pcs)
            return float(np.dot(seg, templates[name])) + (0.06 if in_scale == 3 else -0.04)

        beat_chords.append(
            {"time": round(float(librosa.frames_to_time(f0, sr=sr)), 3), "chord": max(templates, key=score)}
        )

    return beat_chords


def transcribe_notes(
    audio_path: str,
    source: str = "auto",
    force_recompute: bool = False,
    params: dict | None = None,
    backend: str | None = None,
    progress: "Callable[[str], None] | None" = None,
    guitar: str | None = None,
) -> Transcription:
    """
    Transcrit fidèlement un fichier audio en notes (début, fin, hauteur, intensité).
    `progress(message)` est appelé au début de chaque étape (affichage de l'avancement).
    `guitar` : type de guitare ("classical", "folk") ; sans `backend`, choisit le moteur adapté.
    """
    backend = backend or backend_for(guitar)
    report = progress or (lambda _msg: None)
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Fichier audio introuvable : {audio_path}")
    if source not in ("auto", "solo", "band"):
        raise ValueError(f"source inconnue : {source} (auto, solo ou band)")
    if backend not in BACKENDS:
        raise ValueError(f"backend inconnu : {backend} ({', '.join(BACKENDS)})")

    report("Lecture du fichier")
    file_hash = _file_sha1(audio_path)[:16]
    work_dir = os.path.join(CACHE_DIR, file_hash)
    os.makedirs(work_dir, exist_ok=True)

    # 1. Choix de l'audio à transcrire (float32, sans double rééchantillonnage pour hr_transcriber)
    bass = None
    if source == "solo":
        audio = os.path.join(work_dir, "mix_22k.wav")
        audio_16k = os.path.join(work_dir, "mix_16k.wav")
        if not os.path.exists(audio):
            report("Décodage de l'audio")
            from demucs_separator import decode_to_wav
            decode_to_wav(audio_path, audio, 22050, 1)
        if not os.path.exists(audio_16k):
            from demucs_separator import decode_to_wav
            decode_to_wav(audio_path, audio_16k, 16000, 1)
        harmonic = audio
        used = "solo"
    else:
        from demucs_separator import separate_guitar_stems
        report("Séparation des instruments (Demucs)")
        stems = separate_guitar_stems(audio_path)
        if source == "auto" and stems.get("is_solo") == "true":
            audio, audio_16k, harmonic, used = stems["mix"], stems.get("mix_16k", stems["mix"]), stems["mix"], "solo"
        else:
            audio = stems["guitar"]
            audio_16k = stems.get("guitar_16k", stems["guitar"])
            harmonic, bass, used = stems["harmonic"], stems["bass"], "band"

    # 2. Transcription (cache par fichier + moteur + source + paramètres)
    params_key = hashlib.sha1(json.dumps(params or {}, sort_keys=True).encode()).hexdigest()[:8]
    cache_path = os.path.join(
        work_dir,
        f"analysis_{ANALYSIS_ENGINE_VERSION}_{backend}_{used}_{params_key}.json",
    )
    if os.path.exists(cache_path) and not force_recompute:
        with open(cache_path, encoding="utf-8") as f:
            analysis = json.load(f)
    else:
        report(f"Transcription des notes ({backend})")
        import hr_transcriber

        analysis = {
            "notes": hr_transcriber.transcribe(audio_16k, backend, params),
            "beat_chords": _detect_beat_chords(harmonic, bass),
        }
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f)

    notes = [
        Note(start=n["start"], end=n["end"], pitch=n["pitch"], velocity=n.get("amp", 1.0))
        for n in analysis.get("notes", [])
    ]
    report("Analyse du son de chaque corde")
    notes = _with_string_probs(audio, notes)
    return Transcription(
        notes=notes,
        beat_chords=analysis.get("beat_chords", []),
        source=used,
        backend=backend,
    )


def _with_string_probs(audio: str, notes: list[Note]) -> list[Note]:
    """Ajoute à chaque note la probabilité de chaque corde (étape D) ; inchangé si pas de modèle."""
    try:
        import string_model
        probs = string_model.predict_for_audio(audio, notes)
    except Exception as exc:  # le modèle de cordes est un plus : jamais bloquant
        print(f"⚠️ Prédiction des cordes indisponible : {exc}", file=sys.stderr)
        return notes
    return [dataclasses.replace(n, string_probs=p) if p else n for n, p in zip(notes, probs)]
