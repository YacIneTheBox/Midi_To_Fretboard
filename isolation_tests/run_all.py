import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isolation_tests.test1_demucs import run_stage1_demucs
from isolation_tests.test2_basic_pitch import run_stage2_real, run_stage2_synthetic
from isolation_tests.test3_slicing import simulate_slicing_pipeline
from isolation_tests.test4_solver import evaluate_progression
from fretboard import Fretboard
from tab_exporter import format_ascii_tab, export_to_json
from constraints import generate_valid_voicings
from solver import solve_with_details


def run_full_isolation_diagnostic(
    audio_path: str,
    output_root: str = "isolation_tests/out",
    difficulty: str = "medium",
    duration: float = 60.0,
) -> str:
    """Exécute l'analyse d'isolation complète de bout en bout et génère un rapport de diagnostic."""
    start_time = time.time()
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    safe_slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in base_name)[:40]
    song_dir = os.path.join(output_root, safe_slug)
    os.makedirs(song_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"🚀 BANC DE TEST D'ISOLATION COMPLET : DIVIDE & CONQUER")
    print(f"📁 Morceau analysé : {os.path.basename(audio_path)}")
    print(f"⏱️ Durée analysée : {duration}s | Difficulté : {difficulty}")
    print("=" * 70)

    # -------------------------------------------------------------
    # ÉTAGE 1 : DEMUCS v4
    # -------------------------------------------------------------
    rep1 = run_stage1_demucs(audio_path, output_dir=output_root, max_duration_sec=duration)
    guitar_wav = rep1["guitar_stem"]

    # -------------------------------------------------------------
    # ÉTAGE 2 : BASIC PITCH (Inférence directe sans cache)
    # -------------------------------------------------------------
    # On teste avec le réglage optimisé issu du benchmark (onset=0.65, min_len=80ms)
    stage2_dir = os.path.join(song_dir, "stage2")
    rep2 = run_stage2_real(
        guitar_wav,
        output_dir=output_root,
        onset_threshold=0.65,
        frame_threshold=0.36,
        minimum_note_length=80.0,
        stage_subdir=stage2_dir,
    )
    raw_notes = rep2["notes"]

    # -------------------------------------------------------------
    # ÉTAGE 3 : DÉCOUPAGE & TIMESLICES
    # -------------------------------------------------------------
    stage3_dir = os.path.join(song_dir, "stage3")
    os.makedirs(stage3_dir, exist_ok=True)

    # Comparer fenêtre étroite (60ms recommandée par docs/IsolationTest.txt) vs fenêtre large (240ms)
    slices_60ms, stats_60ms = simulate_slicing_pipeline(
        raw_notes, difficulty=difficulty, time_window_sec=0.060, apply_scale_filter=False
    )
    slices_nominal, stats_nominal = simulate_slicing_pipeline(
        raw_notes, difficulty=difficulty, time_window_sec=0.240, apply_scale_filter=True
    )

    # -------------------------------------------------------------
    # ÉTAGE 4 : SOLVEUR BIOMÉCANIQUE SUR LES TRANCHES
    # -------------------------------------------------------------
    stage4_dir = os.path.join(song_dir, "stage4")
    os.makedirs(stage4_dir, exist_ok=True)

    fb = Fretboard()
    target_slices = slices_60ms if slices_60ms else slices_nominal
    candidates = []
    kept_labels = []
    kept_times = []

    for s in target_slices:
        cand = generate_valid_voicings(s.pitches, fb, difficulty=difficulty)
        if cand:
            candidates.append(cand)
            kept_labels.append(s.label)
            kept_times.append(s.time_sec)

    solver_status = "OK"
    tab_ascii = ""
    total_cost = 0.0

    if candidates:
        res = solve_with_details(candidates)
        total_cost = res.total_cost
        tab_ascii = format_ascii_tab(res.path[:12], kept_labels[:12])
        json_path = os.path.join(stage4_dir, "solved.json")
        export_to_json(
            res.path,
            json_path,
            labels=kept_labels,
            times_sec=kept_times,
            total_cost=total_cost,
            difficulty=difficulty,
        )
    else:
        solver_status = "FAIL (Aucun voicing trouvé)"

    total_time = time.time() - start_time

    # -------------------------------------------------------------
    # SYNTHÈSE DU RAPPORT (REPORT.md)
    # -------------------------------------------------------------
    report_md_path = os.path.join(song_dir, "REPORT.md")

    # Diagnostic du coupable
    verdict_lines = []
    if rep1["metrics"]["guitar"]["rms_energy"] < 0.01:
        verdict_lines.append("🔴 **Étage 1 (Demucs) Coupable** : Le stem guitare est quasi-silencieux ou n'a pas détecté de guitare.")
    elif rep2["notes_count"] < 5:
        verdict_lines.append("🔴 **Étage 2 (Basic Pitch) Coupable** : Basic Pitch n'a extrait presque aucune note (< 5 notes).")
    elif stats_nominal["dropped_scale_filter"] > len(raw_notes) * 0.35:
        verdict_lines.append("🟠 **Étage 3 (Filtre de Gamme) Trop Strict** : Plus de 35% des notes ont été détruites par le filtre de gamme !")
    elif stats_nominal["final_slices_count"] < len(raw_notes) * 0.25:
        verdict_lines.append("🟠 **Étage 3 (Fenêtre de Clustering) Trop Large** : La fenêtre de 240ms fusionne et détruit trop de notes.")
    else:
        verdict_lines.append("🟢 **Chaîne Fonctionnelle** : Aucun blocage fatal, ajustements de réglages requis sur la sensibilité.")

    report_content = f"""# 📋 Rapport de Diagnostic d'Isolation

- **Morceau analysé** : `{os.path.basename(audio_path)}`
- **Durée analysée** : {duration:.1f} secondes
- **Date du test** : {time.strftime('%Y-%m-%d %H:%M:%S')}
- **Temps total d'exécution du banc** : {total_time:.1f}s

---

## 🎯 Verdict : Qui est le fautif ?

{chr(10).join(verdict_lines)}

---

## 🔍 Bilan Étage par Étage

### Étage 1 : Isolation Audio (Demucs v4 6-stems)
- **Stem Guitare** : RMS = `{rep1['metrics']['guitar']['rms_energy']}` | Bande Guitare = `{rep1['metrics']['guitar']['guitar_band_ratio']*100:.1f}%`
- **Fuite Cymbales / Aigus (>5kHz)** : `{rep1['metrics']['guitar']['high_freq_bleed_ratio']*100:.1f}%`
- **Fuite Sub-Bass (<80Hz)** : `{rep1['metrics']['guitar']['sub_bass_bleed_ratio']*100:.1f}%`
- **Fichier audio à écouter** : [`guitar.wav`]({os.path.abspath(rep1['guitar_stem'])})
- **Statut** : `{rep1['status']}`

### Étage 2 : Transcription Neuronale (Basic Pitch)
- **Notes détectées** : `{rep2['notes_count']}` notes
- **Ghost notes (< 80ms)** : `{rep2['stats']['ghost_notes_count']}` notes ({rep2['stats']['ghost_notes_count']/max(1, rep2['notes_count'])*100:.1f}%)
- **Durée moyenne des notes** : `{rep2['stats']['mean_duration_sec']:.3f}s`
- **Fichier A/B Stéréo (Casque)** : [`ab_stereo.wav`]({os.path.abspath(rep2['ab_stereo_path'])})
  *(Oreille gauche = audio original, Oreille droite = notes détectées synthétisées)*
- **Fichier MIDI brut** : [`raw_notes.mid`]({os.path.abspath(rep2['raw_midi_path'])})

### Étage 3 : Découpage & TimeSlices
- **Notes brutes en entrée** : `{stats_nominal['raw_notes_count']}`
- **Notes perdues (trop courtes <70ms)** : `-{stats_nominal['dropped_too_short']}`
- **Notes perdues (amplitude < 0.40)** : `-{stats_nominal['dropped_low_amp']}`
- **Notes détruites par le filtre de gamme** : `-{stats_nominal['dropped_scale_filter']}`
- **Tranches avec fenêtre 240ms (Nominale)** : `{stats_nominal['final_slices_count']}` tranches
- **Tranches avec fenêtre 60ms (IsolationTest)** : `{stats_60ms['final_slices_count']}` tranches (+{len(slices_60ms) - len(slices_nominal)} notes préservées !)

### Étage 4 : Moteur Biomécanique (Viterbi)
- **Statut de résolution** : `{solver_status}`
- **Nombre d'accords arrangés** : `{len(candidates)}`
- **Coût biomécanique cumulé** : `{total_cost:.2f}`
- **Tablature interactive Web** : [`stage4/solved.json`]({os.path.abspath(os.path.join(stage4_dir, 'solved.json'))})

```
{tab_ascii}
```

---

## 🛠️ Actions Correctives Conseillées

1. **Supprimer ou assouplir le filtre de gamme diatonique** dans `audio_transcriber.py` : il supprime des notes légitimes si le morceau module ou utilise des chromatismes.
2. **Réduire la fenêtre de regroupement temporel** : passer de 240ms à **50-80ms** pour ne pas écraser les notes rapides en un seul bloc.
3. **Mettre à jour les seuils de Basic Pitch** avec les valeurs optimales trouvées par le benchmark (`onset=0.65`, `min_note_length=80ms`).
"""

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print("\n" + "=" * 70)
    print(f"✅ DIAGNOSTIC TERMINÉ AVEC SUCCÈS")
    print(f"📄 Rapport complet rédigé dans :")
    print(f"   {report_md_path}")
    print("=" * 70 + "\n")
    return report_md_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exécuteur global du banc de test d'isolation")
    parser.add_argument("audio_path", nargs="?", default="/home/yacine/Downloads/Asturias - Guitar Lesson + TAB.mp3")
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--difficulty", default="medium")
    args = parser.parse_args()

    if not os.path.exists(args.audio_path):
        print(f"❌ Fichier introuvable : {args.audio_path}")
        sys.exit(1)

    run_full_isolation_diagnostic(
        args.audio_path,
        duration=args.duration,
        difficulty=args.difficulty,
    )
