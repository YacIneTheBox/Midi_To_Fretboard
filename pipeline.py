"""
Pipeline commun au CLI (main.py) et au serveur (server.py) :

    notes fidèles → tranches (difficulté / mode) → voicings → Viterbi → exports JSON / MusicXML

Un seul endroit décide comment une suite de notes devient une tablature : le CLI et
l'interface web donnent donc toujours le même résultat pour les mêmes réglages.
"""
from dataclasses import dataclass, field

import parts
import string_model
from arrangement import arrange_notes
from constraints import generate_valid_voicings
from converteur import midi_to_note
from cost_model import DEFAULT_GUITAR, GUITAR_PROFILES, ringing_pitches_per_step
from fretboard import Fretboard, FretPosition
from midi_parser import Note, TimeSlice
from musicxml_exporter import export_to_musicxml
from rhythm import BeatGrid, grid_from_onsets
from solver import solve_with_details
from tab_exporter import export_to_json

Voicing = tuple[FretPosition, ...]


QUALITIES = ("fast", "detailed")


class ArrangementError(ValueError):
    """Rien de jouable : aucune note, ou aucune tranche plaçable sur le manche."""


@dataclass
class Arrangement:
    fretboard: Fretboard
    difficulty: str
    mode: str
    guitar: str
    path: list[Voicing]
    total_cost: float
    slices: list[TimeSlice]                 # tranches retenues (une par voicing de `path`)
    labels: list[str]
    skipped: list[TimeSlice] = field(default_factory=list)  # tranches sans voicing jouable
    notes: list[Note] = field(default_factory=list)          # notes arrangées (après choix de la partie)
    uses_sound: bool = False                # le son a aidé à choisir les cordes (profil folk)

    @property
    def times_sec(self) -> list[float]:
        return [s.time_sec for s in self.slices]

    @property
    def durations_sec(self) -> list[float | None]:
        return [s.duration_sec or None for s in self.slices]


def arrange(
    notes: list[Note],
    tuning: str = "standard",
    capo: int = 0,
    difficulty: str = "medium",
    mode: str = "full",
    guitar: str = DEFAULT_GUITAR,
    beat_chords: list[dict] | None = None,
    quality: str = "fast",
    part: str = "all",
) -> Arrangement:
    """
    Notes fidèles → suite de voicings la moins fatigante (lève ArrangementError si rien n'est jouable).
    `quality` : "fast" ou "detailed" (variante plus lente et plus précise du profil, voir solver).
    `part` : "all", ou "solo" / "comp" quand deux guitares jouent ensemble (voir parts.py).
    """
    if guitar not in GUITAR_PROFILES:
        raise ValueError(f"Type de guitare inconnu : {guitar}")
    if quality not in QUALITIES:
        raise ValueError(f"Qualité inconnue : {quality} ({', '.join(QUALITIES)})")
    notes = parts.select_part(notes, part)
    slices = arrange_notes(notes, difficulty=difficulty, mode=mode, beat_chords=beat_chords or [])
    if not slices:
        raise ArrangementError("Aucune note à arranger." if part == "all" else "Aucune note dans cette partie.")

    fb = Fretboard(tuning=tuning, capo=capo)
    candidates, kept, skipped = [], [], []
    for s in slices:
        cands = generate_valid_voicings(s.pitches, fb, difficulty=difficulty)
        if cands:
            candidates.append(cands)
            kept.append(s)
        else:
            skipped.append(s)
    if not candidates:
        raise ArrangementError("Impossible d'arranger ces notes sur la guitare.")

    step_cost = string_model.step_cost_for(kept, notes, fb.tuning,
                                           enabled=GUITAR_PROFILES[guitar]["sound_strings"])
    result = solve_with_details(
        candidates, guitar=guitar, step_cost_fn=step_cost, detailed=quality == "detailed",
        times_sec=[s.time_sec for s in kept],
        sustain_pitches=ringing_pitches_per_step(kept, notes),
        tuning=fb.tuning,
    )
    # Étiquette : nom d'accord détecté, sinon les notes réellement jouées (octave comprise)
    labels = [
        s.label or "+".join(midi_to_note(fb.tuning[p.string] + p.fret) for p in sorted(v, key=lambda p: p.string))
        for s, v in zip(kept, result.path)
    ]
    return Arrangement(fb, difficulty, mode, guitar, result.path, result.total_cost, kept, labels,
                       skipped, notes=notes, uses_sound=step_cost is not None)


def beat_grid_for(arr: Arrangement, rhythm: dict | None) -> BeatGrid | None:
    """
    `rhythm` = {"grid": BeatGrid} (MIDI : grille exacte du fichier) ou {"bpm", "time_signature"}
    (audio : temps suivis sur les attaques). None → pas de rythme écrit.
    """
    if not rhythm:
        return None
    if rhythm.get("grid"):
        return rhythm["grid"]
    return grid_from_onsets(arr.times_sec, [len(v) for v in arr.path], rhythm["bpm"], rhythm["time_signature"])


def to_json(arr: Arrangement, filepath: str | None = None) -> dict:
    fb = arr.fretboard
    return export_to_json(
        arr.path, filepath, labels=arr.labels, times_sec=arr.times_sec, durations_sec=arr.durations_sec,
        total_cost=arr.total_cost, tuning=fb.base_tuning, capo=fb.capo, difficulty=arr.difficulty,
    )


def to_musicxml(arr: Arrangement, grid: BeatGrid | None, title: str, exact_durations: bool,
                filepath: str | None = None) -> str:
    """
    `exact_durations` : durées du fichier (MIDI) → silences écrits ; sinon jeu lié (audio, dont
    les fins de note transcrites sont imprécises).
    """
    fb = arr.fretboard
    return export_to_musicxml(
        arr.path, filepath, title=title, tuning=fb.base_tuning, capo=fb.capo,
        times_sec=arr.times_sec if grid else None, grid=grid,
        last_duration_sec=arr.slices[-1].duration_sec or 1.0,
        durations_sec=arr.durations_sec if grid and exact_durations else None,
    )
