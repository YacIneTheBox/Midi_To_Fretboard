import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fretboard import Fretboard, FretPosition
from constraints import generate_valid_voicings, is_playable
from cost_model import transition_cost, static_voicing_cost, get_anchor_fret
from solver import solve_with_details
from fingering import assign_fingers
from tab_exporter import format_ascii_tab, export_to_json
from converteur import midi_to_note


def evaluate_progression(
    progression: list[list[int]],
    labels: list[str],
    fretboard: Fretboard | None = None,
    difficulty: str = "medium",
) -> dict:
    """Évalue la résolution d'une progression d'accords par le moteur biomécanique."""
    fb = fretboard or Fretboard()
    candidates_list = []

    for pitches, lbl in zip(progression, labels):
        cand = generate_valid_voicings(pitches, fb, difficulty=difficulty)
        if not cand:
            raise ValueError(f"Aucun voicing jouable généré pour {lbl} ({pitches})")
        candidates_list.append(cand)

    result = solve_with_details(candidates_list)

    # Analyse biomécanique du chemin choisi
    anchors = [get_anchor_fret(v) for v in result.path]
    anchor_jumps = [abs(anchors[i + 1] - anchors[i]) for i in range(len(anchors) - 1)]
    spans = [
        (max(p.fret for p in v if p.fret > 0) - min(p.fret for p in v if p.fret > 0))
        if any(p.fret > 0 for p in v)
        else 0
        for v in result.path
    ]

    # Vérifications de bon sens
    anomalies = []
    for idx, (lbl, v, span) in enumerate(zip(labels, result.path, spans)):
        if span > 4:
            anomalies.append(f"❌ Accord #{idx} ({lbl}) : Écartement excessif de {span} cases !")
        f_map = assign_fingers(v)
        doigts_utilises = set(f_map.values()) - {0}
        if len(doigts_utilises) > 4:
            anomalies.append(f"❌ Accord #{idx} ({lbl}) : Plus de 4 doigts requis !")

    for idx, jump in enumerate(anchor_jumps):
        if jump > 5:
            anomalies.append(f"⚠️ Saut de manche violent ({jump} cases) entre #{idx} et #{idx+1}")

    return {
        "labels": labels,
        "path": result.path,
        "total_cost": round(result.total_cost, 2),
        "anchors": anchors,
        "max_anchor_jump": max(anchor_jumps) if anchor_jumps else 0,
        "mean_anchor_jump": round(float(sum(anchor_jumps) / len(anchor_jumps)), 2) if anchor_jumps else 0,
        "max_span": max(spans) if spans else 0,
        "anomalies": anomalies,
    }


def run_stage4_tests(output_dir: str = "isolation_tests/out/stage4") -> dict:
    """Exécute la batterie de tests biomécaniques sur des progressions pures et parfaites."""
    os.makedirs(output_dir, exist_ok=True)
    fb = Fretboard()

    print("\n=======================================================")
    print("🔬 TEST 4 : MOTEUR BIOMÉCANIQUE & SOLVEUR VITERBI")
    print("=======================================================")

    test_cases = [
        {
            "name": "Do Majeur -> Sol Majeur (Test classique du protocole)",
            # C: C3, E3, G3, C4 | G: G2, B2, D3, G3
            "pitches": [[48, 52, 55, 60], [43, 47, 50, 55]],
            "labels": ["C Maj", "G Maj"],
        },
        {
            "name": "Pop Progression (Am -> F -> C -> G)",
            "pitches": [
                [45, 52, 57, 60],  # Am
                [41, 48, 53, 57],  # F
                [48, 52, 55, 60],  # C
                [43, 47, 50, 55],  # G
            ],
            "labels": ["Am", "F", "C", "G"],
        },
        {
            "name": "Ligne mélodique solo (Riff blues/pentatonique)",
            "pitches": [[60], [62], [63], [65], [67], [65], [63], [60]],
            "labels": ["C4", "D4", "Eb4", "F4", "G4", "F4", "Eb4", "C4"],
        },
    ]

    all_reports = []
    for tc in test_cases:
        print(f"\n🎵 Évaluation : {tc['name']}")
        eval_res = evaluate_progression(tc["pitches"], tc["labels"], fb)
        all_reports.append(eval_res)

        print(f"  Coût total cumulé : {eval_res['total_cost']}")
        print(f"  Ancres de manche : {eval_res['anchors']} (Saut max = {eval_res['max_anchor_jump']} cases)")
        print(f"  Écart maximal des doigts : {eval_res['max_span']} cases")

        print("  Tablature obtenue :")
        tab_str = format_ascii_tab(eval_res["path"], eval_res["labels"])
        for line in tab_str.split("\n"):
            print(f"    {line}")

        if eval_res["anomalies"]:
            for a in eval_res["anomalies"]:
                print(f"    {a}")
        else:
            print("  ✨ Résolution fluide et ergonomique sans anomalie.")

    # Exporter le dernier cas en solved.json pour visualisation dans l'UI Web
    last_res = all_reports[1]  # Progression Am - F - C - G
    json_path = os.path.join(output_dir, "solved_stage4_test.json")
    export_to_json(
        last_res["path"],
        json_path,
        labels=last_res["labels"],
        times_sec=[0.0, 1.0, 2.0, 3.0],
        total_cost=last_res["total_cost"],
        difficulty="medium",
    )
    print(f"\n💾 Tablature de test exportée vers l'UI Web :")
    print(f"   {json_path}")

    return {"reports": all_reports}


# ---------------------------------------------------------------------------
# Compatibilité Pytest (pour validation automatique)
# ---------------------------------------------------------------------------
def test_c_to_g_biomechanics():
    fb = Fretboard()
    res = evaluate_progression([[48, 52, 55, 60], [43, 47, 50, 55]], ["C", "G"], fb)
    assert len(res["anomalies"]) == 0
    assert res["max_span"] <= 4
    # Do et Sol doivent être joués en bas de manche (cases 0 à 4)
    assert all(a <= 4 for a in res["anchors"])


def test_am_f_c_g_biomechanics():
    fb = Fretboard()
    res = evaluate_progression(
        [[45, 52, 57, 60], [41, 48, 53, 57], [48, 52, 55, 60], [43, 47, 50, 55]],
        ["Am", "F", "C", "G"],
        fb,
    )
    assert len(res["anomalies"]) == 0
    assert res["max_span"] <= 4


def test_melody_continuity():
    fb = Fretboard()
    res = evaluate_progression([[60], [62], [63], [65]], ["C4", "D4", "Eb4", "F4"], fb)
    assert res["max_anchor_jump"] <= 4


if __name__ == "__main__":
    run_stage4_tests()
