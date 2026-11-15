"""
Worker de transcription (exécuté dans l'environnement qui contient basic-pitch et librosa,
par défaut ~/Documents/GuitarJamAi/.venv, via `audio_transcriber.py`).

Rôle : produire une transcription FIDÈLE, sans aucune notion de difficulté.
  1. Notes : Basic Pitch (réseau de neurones), seuils réglés sur GuitarSet.
  2. Tempo / temps forts : librosa (étiquettes et grille uniquement).
  3. Accords : modèle à gabarits majeur/mineur (étiquettes uniquement, jamais injectés en notes).

Sortie : un fichier JSON (--out) contenant notes, bpm, beat_times, beat_chords, key.
"""
import argparse
import json
import os
import sys
import warnings

# Paramètres Basic Pitch réglés sur GuitarSet (benchmark/tune_basic_pitch.py, 2026-11-14) :
# note F1 sur le split test = 0.821 (défauts Basic Pitch : 0.779, anciens réglages : 0.786)
DEFAULT_PARAMS = {
    "onset": 0.55,
    "frame": 0.5,
    "min_len_ms": 58.0,
    "melodia": False,
    "min_freq": 70.0,     # Ré1 grave (drop D / accordages bas) avec marge
    "max_freq": 1400.0,   # Mi aigu case 24 ≈ 1319 Hz
}

NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
DIATONIC = (0, 2, 4, 5, 7, 9, 11)


def load_model():
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model

    return Model(ICASSP_2022_MODEL_PATH)


def model_output_to_notes(model_output, params: dict) -> list[dict]:
    from basic_pitch import note_creation
    from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP

    min_len_frames = max(1, int(round(params["min_len_ms"] / 1000 * AUDIO_SAMPLE_RATE / FFT_HOP)))
    _, events = note_creation.model_output_to_notes(
        model_output,
        onset_thresh=params["onset"],
        frame_thresh=params["frame"],
        min_note_len=min_len_frames,
        min_freq=params.get("min_freq"),
        max_freq=params.get("max_freq"),
        melodia_trick=params.get("melodia", False),
        include_pitch_bends=False,
    )
    notes = [
        {"start": round(float(s), 4), "end": round(float(e), 4), "pitch": int(p), "amp": round(float(a), 4)}
        for s, e, p, a, *_ in events
    ]
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    return notes


def analyze_harmony(harmonic_wav: str, bass_wav: str | None) -> dict:
    """Tempo, temps forts et étiquettes d'accords (n'ajoute aucune note)."""
    import librosa
    import numpy as np

    y_harm, sr = librosa.load(harmonic_wav, sr=22050, mono=True)
    duration = float(len(y_harm)) / sr

    tempo, beat_frames = librosa.beat.beat_track(y=y_harm, sr=sr)
    tempo_arr = np.atleast_1d(tempo)
    bpm = float(tempo_arr[0]) if tempo_arr.size else 120.0
    beat_frames = np.asarray(beat_frames, dtype=int)
    if beat_frames.size < 4:
        # Pas de pulsation claire : grille régulière à 120 BPM pour les étiquettes
        beat_times = np.arange(0.0, duration, 0.5)
        beat_frames = librosa.time_to_frames(beat_times, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    if bass_wav and os.path.exists(bass_wav):
        y_bass, _ = librosa.load(bass_wav, sr=22050, mono=True)
        chroma_b = librosa.feature.chroma_cqt(
            y=y_bass, sr=sr, fmin=librosa.note_to_hz("E1"), n_octaves=3
        )
        n = min(chroma.shape[1], chroma_b.shape[1])
        chroma = chroma[:, :n] + 0.45 * chroma_b[:, :n]

    global_c = np.mean(chroma, axis=1)
    best_root = max(range(12), key=lambda r: sum(global_c[(r + o) % 12] for o in DIATONIC))
    diatonic_pcs = {(best_root + o) % 12 for o in DIATONIC}

    templates, chord_tones = {}, {}
    for r in range(12):
        for suffix, third in (("", 4), ("m", 3)):
            v = np.zeros(12)
            v[[r, (r + third) % 12, (r + 7) % 12]] = [1.0, 0.85, 0.9]
            templates[NOTES[r] + suffix] = v / np.linalg.norm(v)
            chord_tones[NOTES[r] + suffix] = (r, (r + third) % 12, (r + 7) % 12)

    # Segments de 2 temps, y compris le dernier segment jusqu'à la fin du morceau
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

    return {
        "bpm": round(bpm, 1),
        "key_root": NOTES[best_root],
        "scale_pcs": sorted(diatonic_pcs),
        "beat_times": [round(float(t), 3) for t in beat_times],
        "beat_chords": beat_chords,
        "duration": round(duration, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="audio à transcrire (guitare isolée ou seule)")
    ap.add_argument("--harmonic", help="audio pour tempo/accords (défaut : --audio)")
    ap.add_argument("--bass", help="piste de basse (optionnelle)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="{}", help="JSON surchargeant DEFAULT_PARAMS")
    ap.add_argument("--no-harmony", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    warnings.filterwarnings("ignore")

    params = {**DEFAULT_PARAMS, **json.loads(args.params)}

    from basic_pitch.inference import run_inference

    model_output = run_inference(args.audio, load_model())
    result = {"params": params, "notes": model_output_to_notes(model_output, params)}
    if not args.no_harmony:
        result.update(analyze_harmony(args.harmonic or args.audio, args.bass))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    sys.exit(main())
