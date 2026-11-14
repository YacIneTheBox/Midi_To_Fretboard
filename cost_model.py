"""
Coûts biomécaniques du solveur.

Chaque coût est une somme pondérée de caractéristiques (features) : cela permet de régler
les poids sur des tablatures réelles (benchmark/tune_solver.py) sans toucher au code.
"""
from functools import lru_cache

from fretboard import FretPosition
from fingering import assign_fingers

# Poids réglés sur les tablatures réelles de GuitarSet (benchmark/tune_solver.py, 2026-11-14).
# Notes placées exactement comme le guitariste (split test, vraies notes) : 0.571 → 0.694
# (solos 0.439 → 0.623, accompagnements 0.703 → 0.765). Anciens poids entre parenthèses.

# Poids du coût statique (difficulté intrinsèque d'un voicing)
STATIC_WEIGHTS: dict[str, float] = {
    "span_pow": 5.0,        # écartement interne ** 1.6                       (0.85)
    "max_fret": -0.4,       # hauteur sur le manche : légère préférence pour monter (0.10)
    "above_7": 0.675,       # au-delà de la case 7                            (0.45)
    "above_12": 7.425,      # au-delà de la case 12                           (1.1)
    "open_high": -0.3125,   # corde à vide mélangée à une case > 3            (2.0)
    "string_holes": 1.1,    # cordes sautées dans l'accord (sans effet mesuré, gardé prudent)
    "n_fretted": -0.15,     # nombre de doigts posés                          (0.1)
    "all_open": 0.075,      # voicing uniquement en cordes à vide             (0.45)
    "n_open": 0.0,          # nombre de cordes à vide
    "min_fret": 0.0,        # case la plus basse frettée
}

# Poids du coût de transition (passage d'un voicing au suivant)
TRANSITION_WEIGHTS: dict[str, float] = {
    "open_dist": 1.65,       # vers/depuis cordes à vide : max(0, ancre - 2)  (2.2)
    "open_switch": 2.7,      # vers/depuis cordes à vide : coût fixe          (0.6)
    "jump": 1.8,             # déplacement de l'ancre (case la plus basse)    (1.8)
    "jump_excess": 3.6,      # max(0, saut - 2) ** 1.5                        (1.2)
    "centroid": 1.0,         # déplacement du centre des doigts               (0.6)
    "string_centroid": 2.5,  # déplacement vertical (cordes)                  (0.25)
    "common": -2.5,          # positions conservées (bonus)                   (-1.0)
    "same_finger": -0.15,    # même doigt sur la même position (bonus)        (-0.25)
}


def get_anchor_fret(voicing: tuple[FretPosition, ...]) -> int:
    """
    Trouve la case de référence (l'ancre) de la main pour un accord.
    C'est la case la plus basse jouée, en ignorant les cordes à vide.
    """
    fretted_notes = [pos.fret for pos in voicing if pos.fret > 0]
    if not fretted_notes:
        return 0
    return min(fretted_notes)


@lru_cache(maxsize=200_000)
def _fingers(voicing: tuple[FretPosition, ...]) -> tuple[tuple[FretPosition, int], ...]:
    return tuple(assign_fingers(voicing).items())


@lru_cache(maxsize=200_000)
def static_features(voicing: tuple[FretPosition, ...]) -> dict[str, float]:
    fretted = [p.fret for p in voicing if p.fret > 0]
    n_open = sum(1 for p in voicing if p.fret == 0)
    f = dict.fromkeys(STATIC_WEIGHTS, 0.0)
    f["n_open"] = float(n_open)
    if not fretted:
        f["all_open"] = 1.0
        return f
    min_fret, max_fret = min(fretted), max(fretted)
    span = max_fret - min_fret if len(fretted) >= 2 else 0
    strings = sorted(p.string for p in voicing)
    f.update(
        span_pow=span ** 1.6,
        max_fret=float(max_fret),
        above_7=float(max(0, max_fret - 7)),
        above_12=float(max(0, max_fret - 12)),
        open_high=float(max_fret - 2) if (n_open and max_fret > 3) else 0.0,
        string_holes=float((strings[-1] - strings[0] + 1) - len(strings)) if len(strings) >= 2 else 0.0,
        n_fretted=float(len(fretted)),
        min_fret=float(min_fret),
    )
    return f


def transition_features(
    voicing_A: tuple[FretPosition, ...],
    voicing_B: tuple[FretPosition, ...],
) -> dict[str, float]:
    f = dict.fromkeys(TRANSITION_WEIGHTS, 0.0)
    anchor_A = get_anchor_fret(voicing_A)
    anchor_B = get_anchor_fret(voicing_B)
    if (anchor_A == 0) != (anchor_B == 0):
        f["open_dist"] = float(max(0, max(anchor_A, anchor_B) - 2))
        f["open_switch"] = 1.0
    elif anchor_A and anchor_B:
        jump = abs(anchor_A - anchor_B)
        f["jump"] = float(jump)
        f["jump_excess"] = max(0, jump - 2) ** 1.5

    frets_A = [p.fret for p in voicing_A if p.fret > 0]
    frets_B = [p.fret for p in voicing_B if p.fret > 0]
    if frets_A and frets_B:
        f["centroid"] = abs(sum(frets_A) / len(frets_A) - sum(frets_B) / len(frets_B))
    if voicing_A and voicing_B:
        f["string_centroid"] = abs(
            sum(p.string for p in voicing_A) / len(voicing_A)
            - sum(p.string for p in voicing_B) / len(voicing_B)
        )

    f["common"] = float(len(set(voicing_A) & set(voicing_B)))
    fingers_B = dict(_fingers(voicing_B))
    f["same_finger"] = float(
        sum(1 for pos, fa in _fingers(voicing_A) if fa > 0 and fingers_B.get(pos) == fa)
    )
    return f


def transition_cost(
    voicing_A: tuple[FretPosition, ...],
    voicing_B: tuple[FretPosition, ...],
    weights: dict[str, float] | None = None,
) -> float:
    """
    Calcule la difficulté biomécanique pour passer de l'accord A à l'accord B.
    Plus le score est bas, plus la transition est facile.
    """
    w = weights or TRANSITION_WEIGHTS
    return sum(w[k] * v for k, v in transition_features(voicing_A, voicing_B).items() if v)


def static_voicing_cost(
    voicing: tuple[FretPosition, ...],
    weights: dict[str, float] | None = None,
) -> float:
    """
    Coût biomécanique intrinsèque (statique) d'un voicing isolé : écartement, hauteur
    sur le manche, cordes à vide mélangées à des positions hautes, cordes sautées.
    """
    w = weights or STATIC_WEIGHTS
    return sum(w[k] * v for k, v in static_features(voicing).items() if v)
