"""
Arrangement : transforme des notes transcrites (fidèles) en tranches jouables (TimeSlice)
selon le niveau de difficulté. C'est la SEULE étape qui simplifie la musique.

Utilisée à l'identique pour l'audio (audio_transcriber.py) et le MIDI (midi_parser.py).

1. Regroupement en accords : notes dont l'attaque tombe dans une fenêtre courte (50 ms).
2. Réduction de densité (medium) : si deux groupes sont trop rapprochés pour le
   niveau, on garde le plus important (plus fort / plus long) au lieu de les fusionner.
3. Réduction du nombre de notes par accord (mélodie + basse + notes internes réparties).
"""
from converteur import midi_to_note
from constraints import DIFFICULTY_PROFILES, simplify_chord_pitches
from midi_parser import Note, TimeSlice

CHORD_WINDOW_SEC = 0.05


def group_notes(notes: list[Note], window: float = CHORD_WINDOW_SEC) -> list[list[Note]]:
    """Regroupe les notes attaquées quasi simultanément (fenêtre mesurée depuis la 1re note)."""
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    groups: list[list[Note]] = []
    for n in ordered:
        if groups and n.start - groups[-1][0].start <= window:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def _group_weight(group: list[Note]) -> float:
    return sum(n.velocity * max(0.05, n.end - n.start) ** 0.5 for n in group)


def thin_density(groups: list[list[Note]], min_step_sec: float) -> list[list[Note]]:
    """Garde au plus un groupe par intervalle `min_step_sec`, en privilégiant le plus important."""
    if min_step_sec <= 0:
        return list(groups)
    kept: list[list[Note]] = []
    for g in groups:
        if kept and g[0].start - kept[-1][0].start < min_step_sec:
            if _group_weight(g) > _group_weight(kept[-1]) and (
                len(kept) < 2 or g[0].start - kept[-2][0].start >= min_step_sec
            ):
                kept[-1] = g
            continue
        kept.append(g)
    return kept


def _unique_pitches(group: list[Note]) -> list[int]:
    return sorted({n.pitch for n in group})


def arrange_notes(
    notes: list[Note],
    difficulty: str = "hard",
    chord_window_sec: float = CHORD_WINDOW_SEC,
    beat_chords: list[dict] | None = None,
) -> list[TimeSlice]:
    """Notes fidèles → tranches jouables pour un niveau donné."""
    profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["hard"])
    max_notes = profile["max_notes_per_chord"]

    groups = thin_density(group_notes(notes, chord_window_sec), profile["min_step_interval_sec"])

    slices: list[TimeSlice] = []
    for g in groups:
        pitches = simplify_chord_pitches(_unique_pitches(g), max_notes)
        if not pitches:
            continue
        kept = [n for n in g if n.pitch in pitches] or g
        duration = max(n.end for n in kept) - g[0].start
        note_lbl = "+".join(midi_to_note(p) for p in pitches)
        ctx = find_active_chord_name(g[0].start, beat_chords or [])
        slices.append(
            TimeSlice(
                time_sec=round(g[0].start, 3),
                pitches=pitches,
                label=f"{ctx} · {note_lbl}" if ctx else note_lbl,
                duration_sec=round(max(0.05, duration), 3),
            )
        )
    return slices


def find_active_chord_name(t_sec: float, beat_chords: list[dict]) -> str:
    """Retourne le nom de l'accord actif à l'instant `t_sec`."""
    active = ""
    for bc in beat_chords:
        if bc["time"] <= t_sec + 0.08:
            active = bc["chord"]
        else:
            break
    return active
