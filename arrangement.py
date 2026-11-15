"""
Arrangement : transforme des notes transcrites (fidèles) en tranches jouables (TimeSlice)
selon le niveau de difficulté et le mode. C'est la SEULE étape qui simplifie la musique.

Utilisée à l'identique pour l'audio (audio_transcriber.py) et le MIDI (midi_parser.py).

1. Regroupement en accords : notes dont l'attaque tombe dans une fenêtre courte (50 ms).
2. Réduction de densité (easy / medium) : si deux groupes sont trop rapprochés pour le
   niveau, on garde le plus important (plus fort / plus long) au lieu de les fusionner.
3. Réduction du nombre de notes par accord (mélodie + basse + notes internes réparties).
"""
from converteur import midi_to_note
from constraints import DIFFICULTY_PROFILES, simplify_chord_pitches
from midi_parser import Note, TimeSlice

CHORD_WINDOW_SEC = 0.05

# Voicings guitaristiques de référence pour le mode « chords » (grille d'accords)
CANONICAL_GUITAR_CHORDS: dict[str, list[int]] = {
    "C":   [48, 52, 55, 60],  # x3201x
    "Cm":  [48, 55, 60, 63],  # x3554x
    "C#":  [49, 56, 61, 65],  # x4666x
    "C#m": [49, 56, 61, 64],  # x4665x
    "D":   [50, 57, 62, 66],  # xx0232
    "Dm":  [50, 57, 62, 65],  # xx0231
    "Eb":  [51, 58, 63, 67],  # xx1343
    "Ebm": [51, 58, 63, 66],  # xx1342
    "E":   [40, 47, 52, 56],  # 0221xx
    "Em":  [40, 47, 52, 55],  # 0220xx
    "F":   [41, 48, 53, 57],  # 1332xx
    "Fm":  [41, 48, 53, 56],  # 1331xx
    "F#":  [42, 49, 54, 58],  # 2443xx
    "F#m": [42, 49, 54, 57],  # 2442xx
    "G":   [43, 47, 50, 55],  # 3200xx
    "Gm":  [43, 50, 55, 58],  # 3553xx
    "Ab":  [44, 51, 56, 60],  # 4665xx
    "Abm": [44, 51, 56, 59],  # 4664xx
    "A":   [45, 52, 57, 61],  # x0222x
    "Am":  [45, 52, 57, 60],  # x0221x
    "Bb":  [46, 53, 58, 62],  # x1333x
    "Bbm": [46, 53, 58, 61],  # x1332x
    "B":   [47, 54, 59, 63],  # x2444x
    "Bm":  [47, 54, 59, 62],  # x2443x
}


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
    mode: str = "full",
    chord_window_sec: float = CHORD_WINDOW_SEC,
    beat_chords: list[dict] | None = None,
) -> list[TimeSlice]:
    """Notes fidèles → tranches jouables pour un niveau et un mode donnés."""
    profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["hard"])
    max_notes = profile["max_notes_per_chord"]

    if mode == "chords" and beat_chords:
        return chord_chart(beat_chords, difficulty)

    groups = thin_density(group_notes(notes, chord_window_sec), profile["min_step_interval_sec"])
    slice_max = min(2, max_notes) if mode == "lead" else max_notes

    slices: list[TimeSlice] = []
    for g in groups:
        pitches = simplify_chord_pitches(_unique_pitches(g), slice_max)
        if not pitches:
            continue
        kept = [n for n in g if n.pitch in pitches] or g
        duration = max(n.end for n in kept) - g[0].start
        note_lbl = "+".join(midi_to_note(p) for p in pitches)
        ctx = find_active_chord_name(g[0].start, beat_chords or []) if mode == "full" else ""
        slices.append(
            TimeSlice(
                time_sec=round(g[0].start, 3),
                pitches=pitches,
                label=f"{ctx} · {note_lbl}" if ctx else note_lbl,
                duration_sec=round(max(0.05, duration), 3),
            )
        )
    return slices


def chord_chart(beat_chords: list[dict], difficulty: str) -> list[TimeSlice]:
    """Mode « chords » : une grille d'accords standard calée sur les accords détectés."""
    slices: list[TimeSlice] = []
    for i, bc in enumerate(beat_chords):
        name = bc["chord"]
        if name not in CANONICAL_GUITAR_CHORDS:
            continue
        if slices and slices[-1].label == name:
            continue  # l'accord continue : pas de nouvelle tranche
        base = CANONICAL_GUITAR_CHORDS[name]
        if difficulty == "easy":
            pitches = base[:2]
        elif difficulty == "medium":
            pitches = base[:3]
        else:
            pitches = list(base)
        # L'accord sonne jusqu'au prochain changement d'accord
        nxt = next((c["time"] for c in beat_chords[i + 1:] if c["chord"] != name), bc["time"] + 2.0)
        slices.append(TimeSlice(time_sec=round(bc["time"], 3), pitches=pitches, label=name,
                                duration_sec=round(max(0.1, nxt - bc["time"]), 3)))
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
