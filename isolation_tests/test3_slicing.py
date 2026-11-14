import argparse
import json
import os
import sys
from converteur import midi_to_note
from midi_parser import TimeSlice

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from audio_transcriber import (
    fold_to_guitar_sweet_spot,
    quantize_to_beat_grid,
    build_lead_slice_pitches,
    find_active_chord_name,
)
from constraints import DIFFICULTY_PROFILES


def simulate_slicing_pipeline(
    raw_notes: list[dict],
    beat_times: list[float] | None = None,
    scale_pcs: set[int] | None = None,
    difficulty: str = "medium",
    time_window_sec: float | None = None,
    apply_scale_filter: bool = True,
    apply_octave_fold: bool = True,
) -> tuple[list[TimeSlice], dict]:
    """
    Simule et décompose étape par étape le pipeline de transformation des notes brutes
    en TimeSlice pour mesurer exactement où et pourquoi des notes disparaissent.
    """
    profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["medium"])
    max_notes = profile["max_notes_per_chord"]
    window = time_window_sec if time_window_sec is not None else {"easy": 0.095, "medium": 0.055, "hard": 0.038}.get(difficulty, 0.055)
    subdivisions = 2 if difficulty in ("easy", "medium") else 4

    stats = {
        "raw_notes_count": len(raw_notes),
        "dropped_too_short": 0,
        "dropped_low_amp": 0,
        "dropped_scale_filter": 0,
        "notes_after_filter": 0,
        "grouped_clusters_count": 0,
        "notes_pruned_in_clusters": 0,
        "dropped_consecutive_duplicates": 0,
        "final_slices_count": 0,
        "window_tested_sec": window,
    }

    if not raw_notes:
        return [], stats

    # 1. Étape de filtrage de confiance & gamme
    confident_notes = []
    for n in raw_notes:
        dur = n["end"] - n["start"]
        if dur < 0.07:
            stats["dropped_too_short"] += 1
            continue
        if n["amp"] < 0.40:
            stats["dropped_low_amp"] += 1
            continue

        if apply_scale_filter and scale_pcs is not None:
            if (n["pitch"] % 12) not in scale_pcs and n["amp"] < 0.64:
                stats["dropped_scale_filter"] += 1
                continue

        confident_notes.append(n)

    stats["notes_after_filter"] = len(confident_notes)
    if not confident_notes:
        return [], stats

    # 2. Regroupement temporel par fenêtre de clustering
    confident_notes.sort(key=lambda n: (n["start"], -n["amp"]))
    grouped: list[tuple[float, list[dict]]] = []
    curr_t = confident_notes[0]["start"]
    curr_g = [confident_notes[0]]

    for n in confident_notes[1:]:
        if n["start"] - curr_t <= window:
            curr_g.append(n)
        else:
            grouped.append((curr_t, curr_g))
            curr_t = n["start"]
            curr_g = [n]
    grouped.append((curr_t, curr_g))

    stats["grouped_clusters_count"] = len(grouped)
    for _, grp in grouped:
        if len(grp) > max_notes:
            stats["notes_pruned_in_clusters"] += (len(grp) - max_notes)

    # 3. Extraction de la note dominante / dyade et quantification
    b_times = beat_times or []
    slices: list[TimeSlice] = []

    for idx, (t_raw, grp) in enumerate(grouped):
        t_q = quantize_to_beat_grid(t_raw, b_times, subdivisions=subdivisions) if b_times else round(t_raw, 3)
        next_dt = grouped[idx + 1][0] - t_raw if idx + 1 < len(grouped) else 0.5
        allow_ds = (next_dt >= 0.28) and (max_notes >= 2)

        # Extraction des pitches
        if apply_octave_fold:
            pitches = build_lead_slice_pitches(grp, max_notes=max_notes, allow_double_stops=allow_ds)
        else:
            # Sans repliement d'octave pour comparaison
            unique_p = sorted(list(set(n["pitch"] for n in grp)), reverse=True)
            pitches = unique_p[:max_notes]

        if not pitches:
            continue

        # Détection doublon rapproché (85ms en mode haute précision vs 420ms ancien mode)
        dup_thresh = 0.42 if window >= 0.20 else 0.085
        if slices and slices[-1].pitches == pitches and (t_q - slices[-1].time_sec) < dup_thresh:
            stats["dropped_consecutive_duplicates"] += 1
            continue

        lbl = "+".join(midi_to_note(p) for p in pitches)
        slices.append(TimeSlice(time_sec=t_q, pitches=pitches, label=lbl))

    stats["final_slices_count"] = len(slices)
    return slices, stats


def run_stage3_diagnostic(
    raw_notes_path: str,
    output_dir: str = "isolation_tests/out",
    difficulty: str = "medium",
) -> dict:
    """Exécute le diagnostic d'isolation de l'Étage 3 sur un fichier raw_notes.json."""
    if not os.path.exists(raw_notes_path):
        raise FileNotFoundError(f"Fichier de notes introuvable : {raw_notes_path}")

    with open(raw_notes_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_notes = data.get("notes", data if isinstance(data, list) else [])
    base_name = os.path.splitext(os.path.basename(raw_notes_path))[0]
    stage3_dir = os.path.join(os.path.dirname(raw_notes_path), "..", "stage3")
    os.makedirs(stage3_dir, exist_ok=True)

    print("\n=======================================================")
    print("🔬 TEST 3 : DIAGNOSTIC DU DÉCOUPAGE & DES TIMESLICES")
    print(f"🎵 Fichier analysé : {os.path.basename(raw_notes_path)} ({len(raw_notes)} notes brutes)")
    print(f"📂 Dossier de sortie : {stage3_dir}")
    print("=======================================================")

    # Test avec plusieurs fenêtres de clustering temporel
    windows_to_test = [0.040, 0.080, 0.150, 0.240, 0.380]
    print("\n📊 Impact de la fenêtre de regroupement temporel (Δt) :")
    window_reports = []

    for w in windows_to_test:
        sl, st = simulate_slicing_pipeline(
            raw_notes,
            difficulty=difficulty,
            time_window_sec=w,
            apply_scale_filter=False,
        )
        window_reports.append({"window_sec": w, "slices_count": len(sl), "stats": st})
        drop_pct = (1.0 - (len(sl) / len(raw_notes))) * 100 if raw_notes else 0
        print(
            f"  Δt = {w*1000:>3.0f} ms -> {len(sl):>3} tranches TimeSlice générées "
            f"({drop_pct:>5.1f}% de notes compressées/fusionnées)"
        )

    # Simulation nominale du projet actuel (240ms avec filtre de gamme)
    slices_nominal, stats_nominal = simulate_slicing_pipeline(
        raw_notes,
        difficulty=difficulty,
        time_window_sec=0.24,
        apply_scale_filter=True,
    )

    # Analyse des anomalies dans les tranches finales
    anomalies = []
    for i in range(len(slices_nominal) - 1):
        dt = slices_nominal[i + 1].time_sec - slices_nominal[i].time_sec
        if dt < 0.10:
            anomalies.append(f"⚠️ Tranche trop rapprochée : dt={dt*1000:.0f}ms à t={slices_nominal[i].time_sec:.2f}s")
        elif dt > 3.0:
            anomalies.append(f"⚠️ Grand trou sans note : dt={dt:.2f}s à t={slices_nominal[i].time_sec:.2f}s")

    print("\n📉 Rapport des pertes de notes (Configuration nominale 0.24s) :")
    print(f"  Notes brutes en entrée : {stats_nominal['raw_notes_count']}")
    print(f"  Notes trop courtes (<70ms) : -{stats_nominal['dropped_too_short']}")
    print(f"  Notes trop faibles (amp<0.40) : -{stats_nominal['dropped_low_amp']}")
    print(f"  Notes hors-gamme rejetées : -{stats_nominal['dropped_scale_filter']}")
    print(f"  Notes restantes après filtre : {stats_nominal['notes_after_filter']}")
    print(f"  Tranches créées par clustering : {stats_nominal['grouped_clusters_count']}")
    print(f"  Doublons supprimés : -{stats_nominal['dropped_consecutive_duplicates']}")
    print(f"  ➡️ Tranches finales transmises au solveur : {stats_nominal['final_slices_count']}")

    report = {
        "nominal_stats": stats_nominal,
        "window_benchmark": window_reports,
        "anomalies": anomalies,
        "slices_sample": [
            {"time": s.time_sec, "label": s.label, "pitches": s.pitches}
            for s in slices_nominal[:25]
        ],
    }

    report_path = os.path.join(stage3_dir, "slicing_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n💾 Rapport sauvegardé dans :\n   {report_path}\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test d'isolation Étage 3 : TimeSlice & Groupement")
    parser.add_argument("raw_notes_path", nargs="?", default="isolation_tests/out/_synthetic/stage2/raw_notes.json")
    parser.add_argument("--difficulty", default="medium")
    args = parser.parse_args()

    if not os.path.exists(args.raw_notes_path):
        # Chercher un raw_notes.json récent
        for root, _, files in os.walk("isolation_tests/out"):
            if "raw_notes.json" in files:
                args.raw_notes_path = os.path.join(root, "raw_notes.json")
                break

    if os.path.exists(args.raw_notes_path):
        run_stage3_diagnostic(args.raw_notes_path, difficulty=args.difficulty)
    else:
        print(f"❌ Aucun fichier de notes trouvé. Lancez d'abord le test 2.")
