import itertools
from fretboard import FretPosition, Fretboard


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
    unique_pitches: list[int], fretboard: Fretboard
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
        if is_playable(voicing)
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


def generate_valid_voicings(
    pitches: list[int],
    fretboard: Fretboard,
    adapt_piano: bool = True,
) -> list[tuple[FretPosition, ...]]:
    """
    Génère toutes les combinaisons jouables pour une liste de notes MIDI.
    Préserve toujours la hauteur exacte de la mélodie (note la plus aiguë) et,
    si `adapt_piano=True`, propose également des voicings où la basse du piano
    est rapprochée d'une octave lorsque l'écart entre les deux mains du piano
    empêche un jeu fluide à une seule main sur la guitare.
    """
    if not pitches:
        return []

    unique_pitches = sorted(set(pitches))
    direct_voicings = _try_exact_voicings(unique_pitches, fretboard)
    if not adapt_piano:
        return direct_voicings

    min_guitar = min(fretboard.tuning)
    max_guitar = max(fretboard.tuning) + fretboard.num_frets

    # 1. Repliement dans la tessiture physique de la guitare (40..83) sans altérer la mélodie
    folded = sorted(
        set(fold_pitch_to_guitar_range(p, min_guitar, max_guitar) for p in unique_pitches)
    )
    folded_voicings = _try_exact_voicings(folded, fretboard)

    # 2. Si l'accord s'étend sur plus d'une octave et demie (> 16 demi-tons, typique du piano à 2 mains),
    # on génère aussi la variante "compactée" où la basse est remontée d'une octave (+12)
    # tout en gardant la note mélodique (folded[-1]) 100% intacte !
    melody_pitch = folded[-1]
    compacted_voicings: list[tuple[FretPosition, ...]] = []
    if len(folded) >= 2 and (melody_pitch - folded[0] > 16):
        compacted = []
        for p in folded[:-1]:
            while melody_pitch - p > 16 and p + 12 < melody_pitch:
                p += 12
            compacted.append(p)
        compacted.append(melody_pitch)
        compacted = sorted(set(compacted))
        compacted_voicings = _try_exact_voicings(compacted, fretboard)

    # Union sans doublons des voicings directs et compactés pour laisser Viterbi choisir
    # le chemin le plus fluide sur le manche
    combined = list(dict.fromkeys(direct_voicings + folded_voicings + compacted_voicings))
    if combined:
        return combined

    # 3. Réduction harmonique progressive si un accord de piano comporte trop de notes simultanées
    # On garde TOUJOURS la mélodie (note la plus aiguë) + la basse + le max de notes intermédiaires
    for source_notes in (folded,):
        melody = source_notes[-1]
        bass = source_notes[0]
        while melody - bass > 19 and bass + 12 < melody:
            bass += 12
        inner_notes = [p for p in source_notes[1:-1] if p != bass]

        for k in range(min(3, len(inner_notes)), -1, -1):
            for combo in itertools.combinations(inner_notes, k):
                candidate_subset = sorted(set([bass, *combo, melody]))
                voicings = _try_exact_voicings(candidate_subset, fretboard)
                if voicings:
                    return voicings

    # 4. Dernier recours : la note de mélodie seule (toujours jouable)
    return _try_exact_voicings([melody_pitch], fretboard)
