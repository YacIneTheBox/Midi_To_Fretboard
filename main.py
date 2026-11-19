import argparse
import os
import sys
from fretboard import TUNING_PRESETS
from constraints import DIFFICULTY_PROFILES
from cost_model import GUITAR_PROFILES, get_anchor_fret
from fingering import assign_fingers
from midi_parser import create_sample_midi, read_midi
from rhythm import parse_time_signature
from tab_exporter import format_ascii_tab
from converteur import midi_to_note
import pipeline

AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".flac")
MIDI_EXTENSIONS = (".mid", ".midi")
DEMO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_progression.mid")
DEMO_PROGRESSION = [
    [48, 52, 55, 60, 64],  # Do Majeur
    [45, 52, 57, 60, 64],  # La mineur
    [41, 48, 53, 57, 60],  # Fa Majeur
    [43, 47, 50, 55, 59],  # Sol Majeur
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Biomechanical Fretboard Arranger — Convertisseur MIDI vers Tablature Guitare"
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        default=None,
        help="Chemin du fichier audio (.mp3, .wav, .m4a, .ogg, .flac) ou MIDI (.mid/.midi) à arranger "
             "(sans argument : progression de démonstration)",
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
        help="Mode d'arrangement : full (Accords + Riffs), chords (Grille d'accords), lead (Solo / Riffs)",
    )

    parser.add_argument(
        "--source",
        "-s",
        choices=["auto", "solo", "band"],
        default="auto",
        help="Audio : solo (guitare seule, pas de séparation), band (morceau avec groupe : Demucs isole la guitare), auto (détection)",
    )

    parser.add_argument(
        "--backend",
        "-b",
        choices=["guitar_gaps", "guitar_fl", "basic_pitch"],
        default=None,
        help="Audio : modèle de transcription (défaut selon --guitare : guitar_gaps en classique, guitar_fl en folk ; ou basic_pitch)",
    )

    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="Audio : tempo approximatif (noires/min). Active le rythme écrit dans le MusicXML "
             "(sans lui, l'export audio met une noire par accord). Ignoré pour un MIDI (tempo du fichier).",
    )
    parser.add_argument(
        "--time-signature",
        default="4/4",
        help="Audio, avec --bpm : signature rythmique (4/4, 3/4, 2/4, 6/8…). Défaut 4/4.",
    )

    parser.add_argument(
        "--guitare",
        choices=["classique", "folk"],
        default="classique",
        help="Type de guitare : classique (nylon, défaut) ou folk (cordes métal : les cordes sont "
             "aussi devinées au son). Change la façon de choisir cordes et cases.",
    )
    parser.add_argument(
        "--qualite",
        choices=["rapide", "detaille"],
        default="rapide",
        help="rapide (défaut) ou detaille : choix des cordes plus long et plus précis (guitare "
             "classique : position réelle de la main sur le manche)",
    )
    parser.add_argument(
        "--partie",
        choices=["tout", "solo", "accompagnement"],
        default="tout",
        help="Deux guitares en même temps (rythmique + solo) : ne garder que le solo ou l'accompagnement",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=".",
        help="Dossier où écrire solved_progression.json et solved_progression.musicxml (défaut : dossier courant)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        time_signature = parse_time_signature(args.time_signature)
        if args.bpm is not None and not 20 <= args.bpm <= 300:
            raise ValueError("--bpm doit être entre 20 et 300")
        if not 0 <= args.capo <= 12:
            raise ValueError("--capo doit être entre 0 et 12")
    except ValueError as exc:
        parser.error(str(exc))

    profile = DIFFICULTY_PROFILES[args.difficulty]
    print(
        f"🎸 Configuration : Accordage={args.tuning.upper()} | Capodastre={args.capo} | "
        f"Difficulté={profile['label']} (max {profile['max_notes_per_chord']} notes/accord, "
        f"écart min entre notes {profile['min_step_interval_sec']}s)"
    )
    print("=" * 82)

    input_path = args.input_file
    if not input_path:
        input_path = DEMO_PATH
        if not os.path.exists(input_path):
            create_sample_midi(input_path, DEMO_PROGRESSION)
        print(f"ℹ️ Aucun fichier donné : progression de démonstration '{os.path.basename(input_path)}'.")

    if not os.path.exists(input_path):
        print(f"❌ Erreur : Fichier introuvable à l'emplacement '{input_path}'")
        return 1

    lower_path = input_path.lower()
    is_audio = lower_path.endswith(AUDIO_EXTENSIONS)
    if not is_audio and not lower_path.endswith(MIDI_EXTENSIONS):
        print(f"❌ Format non pris en charge : '{input_path}' (audio {', '.join(AUDIO_EXTENSIONS)} ou MIDI)")
        return 1

    quality = {"rapide": "fast", "detaille": "detailed"}[args.qualite]
    guitar = {"classique": "classical", "folk": "folk"}[args.guitare]
    beat_chords: list[dict] = []
    if is_audio:
        from audio_transcriber import transcribe_notes
        print(f"🎙️ Fichier Audio détecté : '{input_path}' (Mode: {args.mode.upper()})")
        print(f"🧠 Transcription en cours (source={args.source})...")
        transcription = transcribe_notes(input_path, source=args.source, backend=args.backend,
                                         progress=lambda msg: print(f"   … {msg}"), guitar=guitar)
        notes, beat_chords = transcription.notes, transcription.beat_chords
        rhythm = {"bpm": args.bpm, "time_signature": time_signature} if args.bpm else None
        print(f"📥 Audio transcrit : {len(notes)} notes.")
    else:
        try:
            notes, grid = read_midi(input_path)
        except ValueError as exc:
            print(f"❌ MIDI illisible : {exc}")
            return 1
        rhythm = {"grid": grid} if grid else None
        print(f"📥 Fichier MIDI '{input_path}' lu : {len(notes)} notes.")

    try:
        arr = pipeline.arrange(notes, tuning=args.tuning, capo=args.capo, difficulty=args.difficulty,
                               mode=args.mode, guitar=guitar, beat_chords=beat_chords, quality=quality,
                               part={"tout": "all", "solo": "solo", "accompagnement": "comp"}[args.partie])
    except pipeline.ArrangementError as exc:
        print(f"⚠️ {exc}")
        return 1

    for s in arr.skipped:
        lbl = s.label or "+".join(midi_to_note(p) for p in s.pitches)
        print(f"⚠️  t={s.time_sec:>5.2f}s : Aucun voicing jouable pour ({lbl}) -> ignoré")
    print(f"🎯 Guitare {GUITAR_PROFILES[guitar]['label']} : choix des cordes selon le confort de la main"
          + (" et le son de chaque note" if arr.uses_sound else ""))
    print(
        f"\n✅ Chemin optimal trouvé ({len(arr.path)} accords, Coût biomécanique = {arr.total_cost:.2f}) :\n"
    )
    for lbl, voicing in zip(arr.labels, arr.path):
        f_map = assign_fingers(voicing)
        details = ", ".join(
            f"(corde {6 - p.string}, case {p.fret}, doigt {f_map[p]})" for p in voicing
        )
        print(f"  {lbl:<16} [ancre case {get_anchor_fret(voicing):>2}] : {details}")

    print("\n📄 Tablature ASCII générée :\n")
    print(format_ascii_tab(arr.path, arr.labels))

    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, "solved_progression.json")
    xml_path = os.path.join(args.output_dir, "solved_progression.musicxml")
    pipeline.to_json(arr, json_path)
    grid = pipeline.beat_grid_for(arr, rhythm)
    pipeline.to_musicxml(arr, grid, title=f"Arrangement ({os.path.basename(input_path)})",
                         exact_durations=not is_audio, filepath=xml_path)
    if grid:
        print(f"🎼 Rythme écrit : {grid.beats_per_bar}/{grid.beat_type}, ~{grid.bpm:.0f} BPM.")
    else:
        print("🎼 Rythme écrit non calculé (audio sans --bpm) : une noire par accord dans le MusicXML.")
    print(f"\n💾 Exporté vers '{json_path}' (Web) et '{xml_path}' (MuseScore / Guitar Pro).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
