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

    # Gestion dynamique du fichier MIDI (argument CLI ou fichier par défaut)
    import sys
    if len(sys.argv) > 1:
        midi_path = sys.argv[1]
    elif os.path.exists("testmar.mid"):
        midi_path = "testmar.mid"
    elif os.path.exists("testmar.midi"):
        midi_path = "testmar.midi"
    else:
        midi_path = "demo_progression.mid"
        if not os.path.exists(midi_path):
            demo_prog = [
                [48, 52, 55, 60, 64],  # Do Majeur
                [45, 52, 57, 60, 64],  # La mineur
                [41, 48, 53, 57, 60],  # Fa Majeur
                [43, 47, 50, 55, 59],  # Sol Majeur
            ]
            create_sample_midi(midi_path, demo_prog)

    if not os.path.exists(midi_path):
        print(f"❌ Erreur : Fichier MIDI introuvable à l'emplacement '{midi_path}'")
        sys.exit(1)

    slices = parse_midi_file(midi_path)
    print(f"📥 Fichier MIDI '{midi_path}' lu avec succès : {len(slices)} tranches temporelles extraites.")

    if not slices:
        print("⚠️ Aucune note trouvée dans le fichier MIDI.")
        sys.exit(0)

    # 2. Génération des candidats pour chaque tranche temporelle
    song_candidates = []
    chord_labels = []
    valid_times_sec = []

    from converteur import midi_to_note

    for s in slices:
        candidates = generate_valid_voicings(s.pitches, fb)
        lbl = "+".join(midi_to_note(p) for p in s.pitches)
        if not candidates:
            print(f"⚠️  t={s.time_sec:>5.2f}s : Aucun voicing jouable pour ({lbl}) -> ignoré")
            continue
        print(f"  t={s.time_sec:>5.2f}s ({lbl:<14}) : {len(candidates)} voicings candidats valides")
        song_candidates.append(candidates)
        chord_labels.append(lbl)
        valid_times_sec.append(s.time_sec)

    if not song_candidates:
        print("❌ Aucun accord jouable n'a pu être extrait.")
        sys.exit(1)

    # 3. Résolution optimale via Viterbi
    result = solve_with_details(song_candidates)

    print(f"\n✅ Chemin optimal trouvé ({len(result.path)} tranches résolues, Coût biomécanique cumulé = {result.total_cost:.2f}) :\n")
    for lbl, voicing in zip(chord_labels, result.path):
        print(f"  {lbl:<15} (ancre case {get_anchor_fret(voicing):>2}) : {voicing}")

    # 4. Affichage de la Tablature ASCII
    print("\n📄 Tablature ASCII générée :\n")
    print(format_ascii_tab(result.path, chord_labels))

    # 5. Export JSON pour le visualiseur Web
    json_path = "solved_progression.json"
    export_to_json(
        result.path,
        json_path,
        labels=chord_labels,
        times_sec=valid_times_sec,
        total_cost=result.total_cost,
    )
    print(f"\n💾 Séquence exportée vers '{json_path}' (importable dans guitarFretVisu/index.html).")
