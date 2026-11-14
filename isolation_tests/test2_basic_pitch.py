import argparse
import json
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isolation_tests.common import (
    find_python_with_tools,
    write_notes_to_midi,
    render_notes_to_wav,
    make_ab_stereo,
    calculate_note_f1,
)

_BASIC_PITCH_WORKER = """
import sys
import json
import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import librosa
import numpy as np
from basic_pitch.inference import predict

wav_path = sys.argv[1]
onset_thresh = float(sys.argv[2])
frame_thresh = float(sys.argv[3])
min_note_len = float(sys.argv[4])
min_freq = float(sys.argv[5])
max_freq = float(sys.argv[6])
use_multimodel = sys.argv[7] == "1" if len(sys.argv) > 7 else False

_, _, note_events = predict(
    wav_path,
    onset_threshold=onset_thresh,
    frame_threshold=frame_thresh,
    minimum_note_length=min_note_len,
    minimum_frequency=min_freq,
    maximum_frequency=max_freq,
    melodia_trick=not use_multimodel,
)

raw_candidates = sorted(
    [
        {
            "start": round(float(n[0]), 3),
            "end": round(float(n[1]), 3),
            "pitch": int(n[2]),
            "amp": round(float(n[3]), 3),
        }
        for n in note_events
    ],
    key=lambda x: (x["start"], -x["amp"]),
)

if not use_multimodel:
    print("__JSON_START__" + json.dumps(raw_candidates) + "__JSON_END__")
    sys.exit(0)

y_guit, sr = librosa.load(wav_path, sr=22050, mono=True)
hop = 256
cqt = np.abs(
    librosa.cqt(
        y=y_guit,
        sr=sr,
        hop_length=hop,
        fmin=librosa.note_to_hz("E2"),
        n_bins=49,
        bins_per_octave=12,
    )
)
cqt_max = float(np.max(cqt)) + 1e-8
cqt_norm = cqt / cqt_max * 1.5
cqt_times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop)
cqt_diff = np.maximum(0.0, cqt_norm[:, 1:] - cqt_norm[:, :-1])
cqt_diff = np.pad(cqt_diff, ((0, 0), (1, 0)))

f0_hz, _, _ = librosa.pyin(
    y_guit,
    fmin=librosa.note_to_hz("E2"),
    fmax=librosa.note_to_hz("E6"),
    sr=sr,
    hop_length=hop,
)
pyin_midi = np.round(librosa.hz_to_midi(f0_hz))

verified = []
for n in raw_candidates:
    p = n["pitch"]
    if not (40 <= p <= 88):
        continue
    b = p - 40
    f0_idx = int(np.searchsorted(cqt_times, n["start"]))
    w_pre = slice(max(0, f0_idx - 3), max(1, f0_idx))
    w_atk = slice(max(0, f0_idx - 1), min(cqt_norm.shape[1], f0_idx + 5))

    pre_e = float(np.mean(cqt_norm[b, w_pre])) if w_pre.stop > w_pre.start else 0.0
    post_e = float(np.max(cqt_norm[b, w_atk])) if w_atk.stop > w_atk.start else 0.0
    flux_e = float(np.max(cqt_diff[b, w_atk])) if w_atk.stop > w_atk.start else 0.0
    atk_ratio = (post_e + 1e-4) / (pre_e + 1e-4)

    pyin_seg = pyin_midi[w_atk]
    pyin_match = bool(np.any(np.abs(pyin_seg - p) <= 0.5))

    is_valid_pluck = (
        pyin_match
        or (flux_e >= 0.075 and post_e >= 0.18)
        or (n["amp"] >= 0.65 and post_e >= 0.22 and atk_ratio >= 1.8)
    )
    if not is_valid_pluck:
        continue

    n["cqt_e"] = round(post_e, 3)
    n["pyin"] = pyin_match

    merged_into_prev = False
    for prev in reversed(verified[-4:]):
        if prev["pitch"] == p:
            gap = n["start"] - prev["end"]
            dt_onset = n["start"] - prev["start"]
            if (gap < 0.085 and atk_ratio < 1.85) or dt_onset < 0.085:
                prev["end"] = round(max(prev["end"], n["end"]), 3)
                prev["amp"] = round(max(prev["amp"], n["amp"]), 3)
                prev["cqt_e"] = max(prev["cqt_e"], n["cqt_e"])
                merged_into_prev = True
            break

    if not merged_into_prev:
        verified.append(n)

notes = []
for n in verified:
    p = n["pitch"]
    t0 = n["start"]
    is_harmonic_ghost = False
    for other in verified:
        if other is n:
            continue
        if abs(other["start"] - t0) <= 0.045:
            dp = p - other["pitch"]
            if dp in (12, 19, -12) and other["cqt_e"] >= n["cqt_e"] * 1.85 and not n["pyin"]:
                is_harmonic_ghost = True
                break
    if not is_harmonic_ghost:
        notes.append(n)

print("__JSON_START__" + json.dumps(notes) + "__JSON_END__")
"""


def run_basic_pitch_predict(
    wav_path: str,
    onset_threshold: float = 0.52,
    frame_threshold: float = 0.32,
    minimum_note_length: float = 55.0,
    minimum_frequency: float = 80.0,
    maximum_frequency: float = 1320.0,
    use_multimodel: bool = True,
) -> list[dict]:
    """Exécute l'inférence neuronale Basic Pitch (+ fusion CQT/pYIN optionnelle) via GuitarJamAi/.venv."""
    py_exec = find_python_with_tools()
    if not py_exec or not os.path.exists(py_exec):
        raise RuntimeError("Interpréteur Python avec Basic Pitch introuvable.")

    cmd = [
        py_exec,
        "-c",
        _BASIC_PITCH_WORKER,
        wav_path,
        str(onset_threshold),
        str(frame_threshold),
        str(minimum_note_length),
        str(minimum_frequency),
        str(maximum_frequency),
        "1" if use_multimodel else "0",
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Erreur lors de l'exécution de Basic Pitch :\n{res.stderr}")

    stdout = res.stdout
    if "__JSON_START__" not in stdout:
        raise RuntimeError(f"Sortie inattendue de Basic Pitch :\n{stdout}")

    json_str = stdout.split("__JSON_START__")[1].split("__JSON_END__")[0]
    return json.loads(json_str)


def generate_synthetic_benchmark() -> tuple[list[dict], float]:
    """
    Génère une séquence musicale de guitare de référence (Vérité Terrain / Ground Truth) :
    - Gamme de Ré mineur ascendante/descendante (notes isolées)
    - Dyades et tierces
    - Accords de 3 et 4 notes (Dm, F, C, Bb)
    - Riff rapide
    """
    ref_notes = []
    t = 0.5

    # 1. Notes seules (Gamme de Dm : D3, E3, F3, G3, A3, Bb3, C4, D4)
    scale = [50, 52, 53, 55, 57, 58, 60, 62]
    for p in scale:
        ref_notes.append({"start": round(t, 3), "end": round(t + 0.35, 3), "pitch": p, "amp": 0.85})
        t += 0.40

    t += 0.30
    # 2. Dyades (tierces et quintes)
    dyads = [(50, 57), (53, 60), (55, 62), (57, 64)]
    for p1, p2 in dyads:
        ref_notes.append({"start": round(t, 3), "end": round(t + 0.45, 3), "pitch": p1, "amp": 0.80})
        ref_notes.append({"start": round(t, 3), "end": round(t + 0.45, 3), "pitch": p2, "amp": 0.80})
        t += 0.50

    t += 0.30
    # 3. Accords (Dm, F, C, Bb)
    chords = [
        [50, 57, 62, 65],  # Dm
        [48, 53, 57, 60],  # F
        [48, 52, 55, 60],  # C
        [46, 53, 58, 62],  # Bb
    ]
    for ch in chords:
        for p in ch:
            ref_notes.append({"start": round(t, 3), "end": round(t + 0.70, 3), "pitch": p, "amp": 0.85})
        t += 0.80

    total_duration = t + 0.5
    return ref_notes, total_duration


def run_stage2_synthetic(output_dir: str = "isolation_tests/out/_synthetic/stage2") -> dict:
    """Exécute le benchmark synthétique de Basic Pitch avec calcul de métriques F1 objectives."""
    os.makedirs(output_dir, exist_ok=True)
    print("\n=======================================================")
    print("🔬 TEST 2A : BENCHMARK SYNTHÉTIQUE BASIC PITCH (VÉRITÉ TERRAIN)")
    print("=======================================================")

    ref_notes, dur = generate_synthetic_benchmark()
    ref_mid = os.path.join(output_dir, "ground_truth.mid")
    ref_wav = os.path.join(output_dir, "ground_truth_synth.wav")

    write_notes_to_midi(ref_notes, ref_mid)
    render_notes_to_wav(ref_notes, ref_wav, total_duration=dur)
    print(f"✅ Vérité terrain synthétisée : {len(ref_notes)} notes sur {dur:.1f}s")

    # Grille de balayage des hyperparamètres pour trouver le réglage optimal
    param_grid = [
        {"onset": 0.50, "frame": 0.30, "min_len": 60.0},
        {"onset": 0.56, "frame": 0.36, "min_len": 75.0},  # Actuel dans le projet
        {"onset": 0.65, "frame": 0.35, "min_len": 80.0},
        {"onset": 0.72, "frame": 0.40, "min_len": 90.0},
    ]

    print("\n🔎 Balayage des hyperparamètres Basic Pitch :")
    results = []
    best_res = None
    best_f1 = -1.0

    for p in param_grid:
        est_notes = run_basic_pitch_predict(
            ref_wav,
            onset_threshold=p["onset"],
            frame_threshold=p["frame"],
            minimum_note_length=p["min_len"],
        )
        metrics = calculate_note_f1(ref_notes, est_notes, onset_tolerance=0.06)
        entry = {
            "params": p,
            "metrics": metrics,
            "notes_detected": len(est_notes),
        }
        results.append(entry)

        line = (
            f"  onset={p['onset']:.2f} frame={p['frame']:.2f} min_len={p['min_len']:<4} -> "
            f"Notes={metrics['est_count']:>2}/{metrics['ref_count']} | "
            f"Précision={metrics['precision']*100:>5.1f}% | Rappel={metrics['recall']*100:>5.1f}% | "
            f"F1={metrics['f1']*100:>5.1f}% | F1-Chroma={metrics['chroma_f1']*100:>5.1f}% | "
            f"Jitter={metrics['mean_jitter_ms']:>4.1f}ms"
        )
        print(line)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_res = entry

    # Sauvegarder les meilleures notes et l'audio A/B
    best_p = best_res["params"]
    best_notes = run_basic_pitch_predict(
        ref_wav,
        onset_threshold=best_p["onset"],
        frame_threshold=best_p["frame"],
        minimum_note_length=best_p["min_len"],
    )
    best_mid = os.path.join(output_dir, "best_detected.mid")
    best_ab = os.path.join(output_dir, "ab_stereo_benchmark.wav")
    write_notes_to_midi(best_notes, best_mid)
    make_ab_stereo(ref_wav, best_notes, best_ab)

    report = {
        "ground_truth_count": len(ref_notes),
        "results": results,
        "best_result": best_res,
        "ab_stereo_path": best_ab,
    }
    with open(os.path.join(output_dir, "synthetic_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n🏆 Meilleur réglage trouvé : onset={best_p['onset']} frame={best_p['frame']} min_len={best_p['min_len']}")
    print(f"📊 F1 Score : {best_res['metrics']['f1']*100:.1f}% (F1 Chroma : {best_res['metrics']['chroma_f1']*100:.1f}%)")
    return report


def run_stage2_real(
    wav_path: str,
    output_dir: str = "isolation_tests/out",
    onset_threshold: float = 0.56,
    frame_threshold: float = 0.36,
    minimum_note_length: float = 75.0,
    stage_subdir: str | None = None,
) -> dict:
    """Exécute l'inférence Basic Pitch sur un fichier audio réel ou un stem guitare."""
    if stage_subdir:
        stage2_dir = stage_subdir
    else:
        base_name = os.path.splitext(os.path.basename(wav_path))[0]
        safe_slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in base_name)[:40]
        stage2_dir = os.path.join(output_dir, safe_slug, "stage2")
    os.makedirs(stage2_dir, exist_ok=True)

    print("\n=======================================================")
    print("🔬 TEST 2B : TRANSCRIPTION BASIC PITCH SUR AUDIO RÉEL")
    print(f"🎵 Fichier analysé : {os.path.basename(wav_path)}")
    print(f"📂 Dossier de sortie : {stage2_dir}")
    print(f"⚙️ Paramètres : onset={onset_threshold}, frame={frame_threshold}, min_len={minimum_note_length}ms")
    print("=======================================================")

    raw_notes = run_basic_pitch_predict(
        wav_path,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=minimum_note_length,
    )

    raw_mid = os.path.join(stage2_dir, "raw_notes.mid")
    raw_ab = os.path.join(stage2_dir, "ab_stereo.wav")
    raw_json = os.path.join(stage2_dir, "raw_notes.json")

    write_notes_to_midi(raw_notes, raw_mid)
    make_ab_stereo(wav_path, raw_notes, raw_ab)

    # Diagnostic statistique des notes
    durations = [n["end"] - n["start"] for n in raw_notes]
    amps = [n["amp"] for n in raw_notes]
    pitches = [n["pitch"] for n in raw_notes]

    ghost_notes = sum(1 for d in durations if d < 0.08)
    very_low = sum(1 for p in pitches if p < 40)   # Sous E2
    very_high = sum(1 for p in pitches if p > 84)  # Au-dessus de C6

    report = {
        "wav_path": wav_path,
        "notes_count": len(raw_notes),
        "raw_midi_path": raw_mid,
        "ab_stereo_path": raw_ab,
        "stats": {
            "mean_duration_sec": round(float(np.mean(durations)), 3) if durations else 0,
            "mean_amplitude": round(float(np.mean(amps)), 3) if amps else 0,
            "ghost_notes_count": ghost_notes,
            "sub_bass_notes_count": very_low,
            "ultra_high_notes_count": very_high,
        },
        "notes": raw_notes,
    }

    with open(raw_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"✅ Notes détectées : {len(raw_notes)}")
    if durations:
        print(f"   Durée moyenne : {np.mean(durations):.3f}s | Amplitude moyenne : {np.mean(amps):.2f}")
        print(f"   Ghost notes (< 80ms) : {ghost_notes} ({ghost_notes/len(raw_notes)*100:.1f}%)")
    if very_low:
        print(f"   ⚠️ Notes anormalement graves (< E2=40) : {very_low}")
    if very_high:
        print(f"   ⚠️ Notes anormalement aiguës (> C6=84) : {very_high}")

    print(f"\n🎧 Écoutez le fichier A/B stéréo au casque :")
    print(f"   {raw_ab}")
    print(f"   (Gauche = Audio original / Droite = Notes détectées synthétisées)")
    print(f"🎹 Fichier MIDI brut généré : {raw_mid}\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test d'isolation Étage 2 : Basic Pitch")
    parser.add_argument("wav_path", nargs="?", default=None)
    parser.add_argument("--synthetic", action="store_true", help="Lancer le benchmark synthétique")
    parser.add_argument("--onset", type=float, default=0.56)
    parser.add_argument("--frame", type=float, default=0.36)
    parser.add_argument("--min-len", type=float, default=75.0)
    args = parser.parse_args()

    if args.synthetic or not args.wav_path:
        run_stage2_synthetic()
    else:
        run_stage2_real(
            args.wav_path,
            onset_threshold=args.onset,
            frame_threshold=args.frame,
            minimum_note_length=args.min_len,
        )
