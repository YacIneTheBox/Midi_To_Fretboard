import argparse
import os
import sys
from fretboard import Fretboard, FretPosition, TUNING_PRESETS
from constraints import generate_valid_voicings, DIFFICULTY_PROFILES
from cost_model import transition_cost, get_anchor_fret
from fingering import assign_fingers
from solver import solve_with_details
from midi_parser import create_sample_midi, parse_midi_file
from tab_exporter import format_ascii_tab, export_to_json
from musicxml_exporter import export_to_musicxml
from converteur import midi_to_note


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Biomechanical Fretboard Arranger — Convertisseur MIDI vers Tablature Guitare"
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        default=None,
        help="Chemin du fichier audio (.mp3, .wav, .m4a, .ogg) ou MIDI (.mid/.midi) à arranger",
    )
    parser.add_argument(
        "--difficulty",
        "-d",
        choices=list(DIFFICULTY_PROFILES.keys()),
        default="medium",
        help="Niveau de difficulté : easy (Débutant), medium (Intermédiaire), hard (Expert)",
    )
    parser.add_argument(
        "--tuning",
        "-t",
        choices=list(TUNING_PRESETS.keys()),
        default="standard",
        help="Accordage de la guitare (standard, drop_d, dadgad, open_g, half_step_down)",
    )
    parser.add_argument(
        "--capo",
        "-c",
        type=int,
        default=0,
        help="Case du capodastre (0 = sans capodastre)",
    )
    parser.add_argument(
        "--mode",
        "-m",
        choices=["full", "chords", "lead"],
        default="full",
        help="Mode d'arrangement audio : full (Accords + Riffs), chords (Grille d'accords), lead (Solo / Riffs)",
    )

    parser.add_argument(
        "--source",
        "-s",
        choices=["auto", "solo", "band"],
        default="auto",
        help="Audio : solo (guitare seule, pas de séparation), band (morceau avec groupe : Demucs isole la guitare), auto (détection)",
    )

    args = parser.parse_args()

    fb = Fretboard(tuning=args.tuning, capo=args.capo)
    profile = DIFFICULTY_PROFILES[args.difficulty]

    print(
        f"🎸 Configuration : Accordage={args.tuning.upper()} | Capodastre={args.capo} | "
        f"Difficulté={profile['label']} (max {profile['max_notes_per_chord']} notes/accord, "
        f"écart min entre notes {profile['min_step_interval_sec']}s)"
    )
    print("=" * 82)

    AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".flac")
    MIDI_EXTENSIONS = (".mid", ".midi")

    input_path = args.input_file
    if not input_path:
        # Recherche automatique d'un fichier audio ou MIDI dans le répertoire
        for fname in os.listdir("."):
            lower = fname.lower()
            if lower.endswith(AUDIO_EXTENSIONS) or lower.endswith(MIDI_EXTENSIONS):
                if fname not in ("demo_progression.mid",):
                    input_path = fname
                    break

    if not input_path:
        input_path = "demo_progression.mid"
        if not os.path.exists(input_path):
            demo_prog = [
                [48, 52, 55, 60, 64],  # Do Majeur
                [45, 52, 57, 60, 64],  # La mineur
                [41, 48, 53, 57, 60],  # Fa Majeur
                [43, 47, 50, 55, 59],  # Sol Majeur
            ]
            create_sample_midi(input_path, demo_prog)

    if not os.path.exists(input_path):
        print(f"❌ Erreur : Fichier introuvable à l'emplacement '{input_path}'")
        sys.exit(1)

    lower_path = input_path.lower()
    is_audio = lower_path.endswith(AUDIO_EXTENSIONS)

    if is_audio:
        from audio_transcriber import transcribe_audio_to_slices
        print(f"🎙️ Fichier Audio détecté : '{input_path}' (Mode: {args.mode.upper()})")
        print(f"🧠 Transcription en cours (source={args.source})...")
        slices = transcribe_audio_to_slices(
            input_path, difficulty=args.difficulty, mode=args.mode, source=args.source
        )
        print(f"📥 Audio transcrit : {len(slices)} tranches temporelles extraites.")
    else:
        slices = parse_midi_file(input_path, difficulty=args.difficulty)
        print(f"📥 Fichier MIDI '{input_path}' lu : {len(slices)} tranches temporelles retenues.")

    if not slices:
        print("⚠️ Aucune note trouvée.")
        sys.exit(0)

    song_candidates = []
    chord_labels = []
    valid_times_sec = []

    for s in slices:
        candidates = generate_valid_voicings(
            s.pitches, fb, difficulty=args.difficulty
        )
        lbl = s.label if getattr(s, "label", "") else "+".join(midi_to_note(p) for p in s.pitches)
        if not candidates:
            print(f"⚠️  t={s.time_sec:>5.2f}s : Aucun voicing jouable pour ({lbl}) -> ignoré")
            continue
        song_candidates.append(candidates)
        chord_labels.append(lbl)
        valid_times_sec.append(s.time_sec)

    if not song_candidates:
        print("❌ Aucun accord jouable n'a pu être extrait.")
        sys.exit(1)

    result = solve_with_details(song_candidates)

    print(
        f"\n✅ Chemin optimal trouvé ({len(result.path)} accords, Coût biomécanique = {result.total_cost:.2f}) :\n"
    )
    for lbl, voicing in zip(chord_labels, result.path):
        f_map = assign_fingers(voicing)
        details = ", ".join(
            f"(corde {6 - p.string}, case {p.fret}, doigt {f_map[p]})" for p in voicing
        )
        print(f"  {lbl:<16} [ancre case {get_anchor_fret(voicing):>2}] : {details}")

    print("\n📄 Tablature ASCII générée :\n")
    print(format_ascii_tab(result.path, chord_labels))

    json_path = "solved_progression.json"
    export_to_json(
        result.path,
        json_path,
        labels=chord_labels,
        times_sec=valid_times_sec,
        total_cost=result.total_cost,
        tuning=fb.base_tuning,
        capo=fb.capo,
        difficulty=args.difficulty,
    )

    xml_path = "solved_progression.musicxml"
    export_to_musicxml(
        result.path,
        xml_path,
        title=f"Arrangement ({os.path.basename(input_path)})",
        tuning=fb.base_tuning,
        capo=fb.capo,
    )
    print(f"\n💾 Exporté vers '{json_path}' (Web) et '{xml_path}' (MuseScore / Guitar Pro).")
