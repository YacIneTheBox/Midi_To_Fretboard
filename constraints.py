import itertools
from fretboard import FretPosition, Fretboard

DIFFICULTY_PROFILES: dict[str, dict] = {
    "easy": {
        "label": "Facile (Débutant)",
        "min_step_interval_sec": 0.35,  # Max ~2.8 notes/sec
        "max_notes_per_chord": 2,       # Mélodie + Basse uniquement (2 doigts max)
        "max_span": 3,                  # Écartement réduit à 3 cases
    },
    "medium": {
        "label": "Intermédiaire (Normal)",
        "min_step_interval_sec": 0.16,  # Max ~6 notes/sec
        "max_notes_per_chord": 4,       # Jusqu'à 4 notes par accord
        "max_span": 4,                  # Écartement standard de 4 cases
    },
    "hard": {
        "label": "Expert (Complet)",
        "min_step_interval_sec": 0.035, # Vélocité originale complète
        "max_notes_per_chord": 6,       # Polyphonie complète 6 cordes
        "max_span": 4,                  # Écartement 4 cases + barrés 6 cordes
    },
}


def is_playable(voicing: tuple[FretPosition, ...], max_span: int = 4) -> bool:
    """Vérifie si une combinaison de notes est physiquement jouable par une main humaine."""

    # RÈGLE A : Pas de collision de cordes
    strings_used = set(pos.string for pos in voicing)
    if len(strings_used) < len(voicing):
        return False  # Impossible : deux notes sur la même corde

    # On isole uniquement les cases pressées par un doigt (on ignore les cordes à vide)
    fretted_notes = [pos.fret for pos in voicing if pos.fret > 0]

    # S'il y a 0 ou 1 doigt utilisé, c'est forcément jouable niveau écartement !
    if len(fretted_notes) < 2:
        return True

    # RÈGLE B : L'écartement maximal
    if max(fretted_notes) - min(fretted_notes) > max_span:
        return False

    # RÈGLE C : La limite des 4 doigts et le Barré
    if len(fretted_notes) <= 4:
        return True

    # Si > 4 notes frettées, l'index fait un barré sur `barre_fret = min(fretted_notes)`.
    barre_fret = min(fretted_notes)
    doigts_supplementaires = sum(1 for fret in fretted_notes if fret > barre_fret)
    if doigts_supplementaires > 3:
        return False

    # Vérifier que le barré ne bloque pas une corde à vide plus aiguë
    lowest_barre_string = min(pos.string for pos in voicing if pos.fret == barre_fret)
    for pos in voicing:
        if pos.fret == 0 and pos.string > lowest_barre_string:
            return False

    return True


def _try_exact_voicings(
    unique_pitches: list[int],
    fretboard: Fretboard,
    max_span: int = 4,
) -> list[tuple[FretPosition, ...]]:
    """Tente de trouver des voicings exacts pour une liste triée de notes MIDI."""
    if not unique_pitches or len(unique_pitches) > len(fretboard.tuning):
        return []

    position_lists = [fretboard.get_positions(p) for p in unique_pitches]
    if any(len(lst) == 0 for lst in position_lists):
        return []

    return [
        voicing
        for voicing in itertools.product(*position_lists)
        if is_playable(voicing, max_span=max_span)
    ]


def fold_pitch_to_guitar_range(
    pitch: int, min_pitch: int = 40, max_pitch: int = 83
) -> int:
    """Ramène une note MIDI (trop grave ou trop aiguë au piano) dans la tessiture de la guitare."""
    while pitch < min_pitch:
        pitch += 12
    while pitch > max_pitch:
        pitch -= 12
    return pitch


def simplify_chord_pitches(pitches: list[int], max_notes: int) -> list[int]:
    """
    Réduit le nombre de notes simultanées d'un accord selon le niveau de difficulté,
    en conservant toujours la mélodie (note la plus aiguë) et la basse (note la plus grave).
    """
    unique = sorted(set(pitches))
    if len(unique) <= max_notes:
        return unique
    if max_notes <= 1:
        return [unique[-1]]
    if max_notes == 2:
        return [unique[0], unique[-1]]

    # Garder basse + mélodie + les notes intermédiaires les mieux réparties
    inner = unique[1:-1]
    keep_inner = inner[: max_notes - 2]
    return sorted(set([unique[0], *keep_inner, unique[-1]]))


def generate_valid_voicings(
    pitches: list[int],
    fretboard: Fretboard,
    adapt_piano: bool = True,
    difficulty: str = "hard",
) -> list[tuple[FretPosition, ...]]:
    """
    Génère toutes les combinaisons jouables pour une liste de notes MIDI.
    Prend en compte le profil de difficulté ('easy', 'medium', 'hard') pour limiter
    le nombre de notes simultanées et l'écartement maximal des doigts.
    """
    if not pitches:
        return []

    profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["hard"])
    max_span = profile["max_span"]
    max_notes = profile["max_notes_per_chord"]

    unique_pitches = simplify_chord_pitches(pitches, max_notes)
    direct_voicings = _try_exact_voicings(unique_pitches, fretboard, max_span=max_span)
    if not adapt_piano:
        return direct_voicings

    min_guitar = min(fretboard.tuning)
    max_guitar = max(fretboard.tuning) + fretboard.num_frets

    # 1. Repliement dans la tessiture physique de la guitare sans altérer la mélodie
    folded = sorted(
        set(fold_pitch_to_guitar_range(p, min_guitar, max_guitar) for p in unique_pitches)
    )
    folded = simplify_chord_pitches(folded, max_notes)
    folded_voicings = _try_exact_voicings(folded, fretboard, max_span=max_span)

    # 2. Si l'accord s'étend sur plus d'une octave et demie (> 16 demi-tons),
    # on génère aussi la variante "compactée" où la basse est remontée d'une octave (+12)
    melody_pitch = folded[-1]
    compacted_voicings: list[tuple[FretPosition, ...]] = []
    if len(folded) >= 2 and (melody_pitch - folded[0] > 16):
        compacted = []
        for p in folded[:-1]:
            while melody_pitch - p > 16 and p + 12 < melody_pitch:
                p += 12
            compacted.append(p)
        compacted.append(melody_pitch)
        compacted = simplify_chord_pitches(compacted, max_notes)
        compacted_voicings = _try_exact_voicings(compacted, fretboard, max_span=max_span)

    combined = list(dict.fromkeys(direct_voicings + folded_voicings + compacted_voicings))
    if combined:
        return combined

    # 3. Réduction harmonique progressive préservant toujours la mélodie + la basse
    melody = folded[-1]
    bass = folded[0]
    while melody - bass > 19 and bass + 12 < melody:
        bass += 12
    inner_notes = [p for p in folded[1:-1] if p != bass]

    max_inner = min(max_notes - 2, 3, len(inner_notes))
    for k in range(max_inner, -1, -1):
        for combo in itertools.combinations(inner_notes, max(0, k)):
            candidate_subset = sorted(set([bass, *combo, melody]))[:max_notes]
            voicings = _try_exact_voicings(candidate_subset, fretboard, max_span=max_span)
            if voicings:
                return voicings

    # 4. Dernier recours : la note de mélodie seule (toujours jouable)
    return _try_exact_voicings([melody_pitch], fretboard, max_span=max_span)
