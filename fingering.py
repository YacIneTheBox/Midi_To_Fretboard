from dataclasses import dataclass
from fretboard import FretPosition

FINGER_NAMES = {
    0: "Vide (0)",
    1: "Index (1)",
    2: "Majeur (2)",
    3: "Annulaire (3)",
    4: "Auriculaire (4)",
}


@dataclass(frozen=True)
class FingeredPosition:
    string: int
    fret: int
    finger: int  # 0=Vide, 1=Index, 2=Majeur, 3=Annulaire, 4=Auriculaire


def assign_fingers(voicing: tuple[FretPosition, ...]) -> dict[FretPosition, int]:
    """
    Attribue anatomiquement un doigt de la main gauche (1=Index, 2=Majeur,
    3=Annulaire, 4=Auriculaire, 0=Corde à vide) à chaque note d'un voicing.
    """
    assignment: dict[FretPosition, int] = {}
    fretted: list[FretPosition] = []

    for pos in voicing:
        if pos.fret == 0:
            assignment[pos] = 0
        else:
            fretted.append(pos)

    if not fretted:
        return assignment

    min_fret = min(p.fret for p in fretted)
    max_fret = max(p.fret for p in fretted)

    # Cas 1 : Une seule note frettée
    if len(fretted) == 1:
        pos = fretted[0]
        if max_fret <= 3:
            # En bas du manche, 1 doigt par case (case 1->1, case 2->2, case 3->3)
            assignment[pos] = min(4, pos.fret)
        else:
            assignment[pos] = 1
        return assignment

    # Trier les notes frettées par case croissante, puis de la corde grave (0) vers l'aiguë (5)
    fretted_sorted = sorted(fretted, key=lambda p: (p.fret, p.string))
    notes_at_min = [p for p in fretted_sorted if p.fret == min_fret]
    notes_above_min = [p for p in fretted_sorted if p.fret > min_fret]

    # Cas 2 : Accord en barré (plus de 4 notes frettées, ou plusieurs notes sur min_fret
    # alors que les autres doigts sont mobilisés plus haut)
    is_barre = len(fretted) > 4 or (len(notes_at_min) >= 2 and len(fretted) >= 4)

    if is_barre:
        for p in notes_at_min:
            assignment[p] = 1  # L'index barre toutes les notes sur min_fret
        for idx, p in enumerate(notes_above_min):
            assignment[p] = min(4, 2 + idx)
        return assignment

    # Cas 3 : Accord standard sans barré complet (<= 4 notes frettées)
    # Si toutes les notes sont en position ouverte (cases 1..3) et sur des cases distinctes
    distinct_frets = len(set(p.fret for p in fretted_sorted))
    if max_fret <= 3 and distinct_frets == len(fretted_sorted):
        for p in fretted_sorted:
            assignment[p] = min(4, p.fret)
        return assignment

    # Attribution séquentielle ergonomique respectant l'écartement des cases et l'ordre des cordes
    next_finger = 1
    prev_fret = min_fret

    for idx, p in enumerate(fretted_sorted):
        fret_step = p.fret - prev_fret
        if idx > 0:
            next_finger = max(next_finger + 1, next_finger + fret_step)
        remaining_notes = len(fretted_sorted) - 1 - idx
        max_allowed = 4 - remaining_notes
        chosen_finger = min(max_allowed, max(1, next_finger))
        assignment[p] = chosen_finger
        next_finger = chosen_finger
        prev_fret = p.fret

    return assignment


def to_fingered_voicing(voicing: tuple[FretPosition, ...]) -> tuple[FingeredPosition, ...]:
    """Convertit un voicing en tuple de FingeredPosition trié par corde."""
    f_map = assign_fingers(voicing)
    return tuple(
        FingeredPosition(string=p.string, fret=p.fret, finger=f_map[p])
        for p in sorted(voicing, key=lambda x: x.string)
    )
