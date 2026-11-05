from fretboard import FretPosition
from fingering import assign_fingers


def get_anchor_fret(voicing: tuple[FretPosition, ...]) -> int:
    """
    Trouve la case de référence (l'ancre) de la main pour un accord.
    C'est la case la plus basse jouée, en ignorant les cordes à vide.
    """
    fretted_notes = [pos.fret for pos in voicing if pos.fret > 0]
    if not fretted_notes:
        return 0
    return min(fretted_notes)


def transition_cost(
    voicing_A: tuple[FretPosition, ...],
    voicing_B: tuple[FretPosition, ...],
) -> float:
    """
    Calcule la difficulté biomécanique pour passer de l'accord A à l'accord B.
    Plus le score est bas, plus la transition est facile.
    """
    cost = 0.0

    # --- 1. Le déplacement de la main (Verrouillage en boîte de 4 cases) ---
    anchor_A = get_anchor_fret(voicing_A)
    anchor_B = get_anchor_fret(voicing_B)

    if anchor_A == 0 and anchor_B == 0:
        cost += 0.0
    elif anchor_A == 0 or anchor_B == 0:
        max_anchor = max(anchor_A, anchor_B)
        # Évite de sauter entre une position haute (ex: case 7) et des cordes à vide
        cost += max(0.0, max_anchor - 2) * 2.2 + 0.6
    else:
        jump = abs(anchor_A - anchor_B)
        cost += jump * 1.8 + (max(0, jump - 2) ** 1.5) * 1.2

    # --- 2. Distance moyenne des doigts & proximité verticale des cordes ---
    frets_A = [p.fret for p in voicing_A if p.fret > 0]
    frets_B = [p.fret for p in voicing_B if p.fret > 0]
    if frets_A and frets_B:
        centroid_A = sum(frets_A) / len(frets_A)
        centroid_B = sum(frets_B) / len(frets_B)
        cost += abs(centroid_A - centroid_B) * 0.6

    strings_A = [p.string for p in voicing_A]
    strings_B = [p.string for p in voicing_B]
    if strings_A and strings_B:
        str_cent_A = sum(strings_A) / len(strings_A)
        str_cent_B = sum(strings_B) / len(strings_B)
        cost += abs(str_cent_A - str_cent_B) * 0.25

    # --- 3. La conservation des doigts (Le pivot) ---
    nb_commun = len(set(voicing_A) & set(voicing_B))
    cost -= nb_commun * 1.0

    # --- 4. Continuité anatomique doigt par doigt (1..4) ---
    fingers_A = assign_fingers(voicing_A)
    fingers_B = assign_fingers(voicing_B)

    # Bonus supplémentaire si le MÊME doigt reste posé sur la même corde/case
    for pos, f_a in fingers_A.items():
        if f_a > 0 and fingers_B.get(pos) == f_a:
            cost -= 0.25

    return cost


def static_voicing_cost(voicing: tuple[FretPosition, ...]) -> float:
    """
    Calcule le coût biomécanique intrinsèque (statique) d'un voicing isolé.
    Favorise :
    - Un faible écartement interne des doigts (stretch réduit)
    - Les positions ergonomiques en bas/milieu de manche
    - Les cordes adjacentes (évite les sauts de cordes inutiles au sein d'un accord)
    - Évite de mélanger une corde à vide avec une position très haute sur le manche (> case 5)
    """
    fretted_notes = [pos.fret for pos in voicing if pos.fret > 0]
    open_notes = [pos for pos in voicing if pos.fret == 0]

    if not fretted_notes:
        return 0.45

    min_fret = min(fretted_notes)
    max_fret = max(fretted_notes)

    # 1. Coût d'écartement interne de la main (favorise fortement 0 à 2 cases d'écart)
    span = max_fret - min_fret if len(fretted_notes) >= 2 else 0
    span_cost = (span ** 1.6) * 0.85

    # 2. Zone de confort ergonomique (cases 1..7 très confortables, > 7 progressif, > 12 coûteux)
    height_cost = (
        max_fret * 0.10
        + max(0, max_fret - 7) * 0.45
        + max(0, max_fret - 12) * 1.1
    )

    # 3. Pénalité si on mélange une corde à vide (0) avec des doigts > case 3
    open_high_mismatch = 0.0
    if open_notes and max_fret > 3:
        open_high_mismatch = (max_fret - 2) * 2.0

    # 4. Compacité verticale des cordes (favorise fortement les cordes adjacentes)
    strings = sorted(pos.string for pos in voicing)
    string_holes = (strings[-1] - strings[0] + 1) - len(strings) if len(strings) >= 2 else 0
    string_skip_cost = string_holes * 1.1

    fretted_count_cost = len(fretted_notes) * 0.1

    return (
        span_cost
        + height_cost
        + open_high_mismatch
        + string_skip_cost
        + fretted_count_cost
    )
