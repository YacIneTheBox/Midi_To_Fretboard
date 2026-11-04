import os
from fretboard import Fretboard, FretPosition
from constraints import generate_valid_voicings
from cost_model import transition_cost, get_anchor_fret
from solver import solve_with_details
from midi_parser import create_sample_midi, parse_midi_file
from tab_exporter import format_ascii_tab, export_to_json


if __name__ == "__main__":
    fb = Fretboard()

    print("🎸 Test 1 : Accord de La mineur (A3, C4, E4)")
    am_pitches = [57, 60, 64]
    am_voicings = generate_valid_voicings(am_pitches, fb)

    print(f"-> {len(am_voicings)} positions jouables trouvées :")
    for v in am_voicings:
        print("  ", v)

    print("\n" + "=" * 78 + "\n")

    print("🎸 Test 2 : Comparaison de coûts de transition (C -> Am)")
    c_major = (
        FretPosition(1, 3),
        FretPosition(2, 2),
        FretPosition(3, 0),
        FretPosition(4, 1),
        FretPosition(5, 0),
    )
    am_open = (
        FretPosition(1, 0),
        FretPosition(2, 2),
        FretPosition(3, 2),
        FretPosition(4, 1),
        FretPosition(5, 0),
    )
    am_barre = (
        FretPosition(0, 5),
        FretPosition(1, 7),
        FretPosition(2, 7),
        FretPosition(3, 5),
        FretPosition(4, 5),
        FretPosition(5, 5),
    )

    print("C -> Am (Ouvert)  : Coût =", transition_cost(c_major, am_open))
    print("C -> Am (Barré 5) : Coût =", transition_cost(c_major, am_barre))

    print("\n" + "=" * 78 + "\n")

    print("🎸 Test 3 : Pipeline Complet (Fichier MIDI -> Viterbi -> Tablature ASCII & JSON)")
    progression = [
        ("C",  [48, 52, 55, 60, 64]),  # Do Majeur
        ("Am", [45, 52, 57, 60, 64]),  # La mineur
        ("F",  [41, 48, 53, 57, 60]),  # Fa Majeur
        ("G",  [43, 47, 50, 55, 59]),  # Sol Majeur
    ]

    # 1. Création et lecture d'un vrai fichier MIDI (.mid)
    midi_path = "demo_progression.mid"
    create_sample_midi(midi_path, [pitches for _, pitches in progression])
    slices = parse_midi_file(midi_path)
    print(f"📥 Fichier MIDI '{midi_path}' lu avec succès : {len(slices)} tranches temporelles extraites.")

    # 2. Génération des candidats pour chaque tranche temporelle
    song_candidates = []
    chord_labels = [name for name, _ in progression]
    times_sec = [s.time_sec for s in slices]

    for idx, s in enumerate(slices):
        candidates = generate_valid_voicings(s.pitches, fb)
        song_candidates.append(candidates)
        print(f"  t={s.time_sec:>4.1f}s ({chord_labels[idx]:<2}) : {len(candidates)} voicings candidats valides")

    # 3. Résolution optimale via Viterbi
    result = solve_with_details(song_candidates)

    print(f"\n✅ Chemin optimal trouvé (Coût biomécanique cumulé = {result.total_cost:.2f}) :\n")
    for name, voicing in zip(chord_labels, result.path):
        print(f"  {name:<2} (ancre case {get_anchor_fret(voicing)}) : {voicing}")

    # 4. Affichage de la Tablature ASCII
    print("\n📄 Tablature ASCII générée :\n")
    print(format_ascii_tab(result.path, chord_labels))

    # 5. Export JSON pour le visualiseur Web
    json_path = "solved_progression.json"
    export_to_json(
        result.path,
        json_path,
        labels=chord_labels,
        times_sec=times_sec,
        total_cost=result.total_cost,
    )
    print(f"\n💾 Séquence exportée vers '{json_path}' (importable dans guitarFretVisu/index.html).")
