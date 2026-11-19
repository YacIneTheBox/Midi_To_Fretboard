"""
Coûts biomécaniques du solveur.

Chaque coût est une somme pondérée de caractéristiques (features) : cela permet de régler
les poids sur des tablatures réelles (benchmark/tune_solver.py) sans toucher au code.
"""
from functools import lru_cache

from fretboard import FretPosition
from fingering import assign_fingers

# Poids réglés sur les tablatures réelles de GuitarSet (benchmark/tune_solver.py), re-réglés le
# 2026-11-15 après l'assouplissement des règles du niveau Expert (constraints.py : jeu au doigt,
# écart de 5 cases). Notes placées exactement comme le guitariste (split test, vraies notes,
# sans le son) : 0.676 → 0.704 (solos 0.620 → 0.623, accompagnements 0.732 → 0.786).
# Le gros du choix des cordes vient maintenant du son (string_model.py).

# Poids du coût statique (difficulté intrinsèque d'un voicing)
STATIC_WEIGHTS: dict[str, float] = {
    "span_pow": 5.0,        # écartement interne ** 1.6
    "max_fret": -0.3,       # hauteur sur le manche : légère préférence pour monter
    "above_7": 0.5063,       # au-delà de la case 7
    "above_12": 4.1765,      # au-delà de la case 12
    "open_high": 2.5,   # corde à vide mélangée à une case > 3
    "string_holes": 6.6,    # cordes sautées dans l'accord (remplace l'ancienne interdiction)
    "n_fretted": -0.15,     # nombre de doigts posés
    "all_open": 0.1125,      # voicing uniquement en cordes à vide
    "n_open": 0.15,          # nombre de cordes à vide
    "min_fret": 0.0,        # case la plus basse frettée
}

# Poids du coût de transition (passage d'un voicing au suivant)
TRANSITION_WEIGHTS: dict[str, float] = {
    "open_dist": 3.3,       # vers/depuis cordes à vide : max(0, ancre - 2)
    "open_switch": 4.05,      # vers/depuis cordes à vide : coût fixe
    "jump": 1.8,             # déplacement de l'ancre (case la plus basse)
    "jump_excess": 2.7,      # max(0, saut - 2) ** 1.5
    "centroid": 1.0,         # déplacement du centre des doigts
    "string_centroid": 2.5,  # déplacement vertical (cordes)
    "common": -22.5,          # positions conservées (bonus)
    "same_finger": -0.05,    # même doigt sur la même position (bonus)
    "hand_offset": 0.0,      # index posé sous la note la plus basse (modèle « position », voir position_states)
}


# Guitare classique (nylon) : réglés sur 400 tablatures de classtab.org avec le modèle de la main
# (benchmark/tune_solver_classtab.py, 2026-11-16). Bonne corde sur 264 tablatures de compositeurs
# jamais vus : 75,6 % (anciens poids) → 86,0 %. Vrais enregistrements, jamais utilisés pour
# régler : Asturias 62,0 %, Écossaise 99,7 %, Gymnopédie 82,1 % (Asturias joue un passage en
# position VII–X par choix de timbre ; ces poids préfèrent la 1re position). Moins bons sur la
# guitare folk (GuitarSet test 70,2 → 45,7) : d'où deux profils.
CLASSICAL_STATIC_WEIGHTS: dict[str, float] = {
    "span_pow": 11.25,
    "max_fret": 6.0,
    "above_7": 1.1388,
    "above_12": 36.0,
    "open_high": 5.0,
    "string_holes": 6.0,
    "n_fretted": 18.0,
    "all_open": 6.0,
    "n_open": -6.0,
    "min_fret": 1.0,
}
CLASSICAL_TRANSITION_WEIGHTS: dict[str, float] = {
    "open_dist": 3.3,
    "open_switch": 0.0,
    "jump": 6.0,
    "jump_excess": 5.4,
    "centroid": 18.0,
    "string_centroid": 6.0,
    "common": -25.3125,
    "same_finger": -6.0,
    "hand_offset": 0.0,
}

# Profils par type de guitare (réglage « Type de guitare » de l'interface, --guitare du CLI)
#   hand_model    : la main reste en place pendant les cordes à vide (hand_states)
#   sound_strings : cordes devinées au son (string_model.py, entraîné sur cordes métal)
#   backend       : modèle de transcription audio par défaut (F1 notes, voir README) :
#                   guitar_gaps (classique, GAPS 0.938) / guitar_fl (folk, GuitarSet 0.899 contre 0.870)
# Sens imposé à chaque poids lors du réglage (benchmark/tune_solver*.py) :
#   "+" pénalité (≥ 0), "-" bonus (≤ 0), "±" préférence libre (ex. monter ou rester bas).
# Sans ces bornes, le réglage sur peu de morceaux pouvait récompenser une gêne (cordes sautées,
# passage forcé vers les cordes à vide). Exception mesurée : `string_centroid` (changement de
# corde) reste libre : réglé sur 3 morceaux, il devenait négatif (Asturias) ; réglé sur les
# tablatures de classtab, il redevient une pénalité. On laisse les données trancher.
WEIGHT_SIGNS: dict[str, str] = {
    "span_pow": "+", "max_fret": "±", "above_7": "+", "above_12": "+", "open_high": "+",
    "string_holes": "+", "n_fretted": "±", "all_open": "±", "n_open": "±", "min_fret": "±",
    "open_dist": "+", "open_switch": "+", "jump": "+", "jump_excess": "+", "centroid": "+",
    "string_centroid": "±", "common": "-", "same_finger": "-", "hand_offset": "+",
    "centroid_fast": "+", "jump_fast": "+",
}


def weight_allowed(key: str, value: float) -> bool:
    """Vrai si `value` respecte le sens imposé au poids `key` (WEIGHT_SIGNS)."""
    sign = WEIGHT_SIGNS.get(key, "±")
    return sign == "±" or (value >= 0 if sign == "+" else value <= 0)


def clamp_weights(weights: dict[str, float]) -> dict[str, float]:
    """Ramène à 0 les poids de mauvais signe."""
    return {k: (v if weight_allowed(k, v) else 0.0) for k, v in weights.items()}


# Analyse « détaillée », guitare classique : position réelle de la main (position_states, plus
# lent). Poids réglés sur classtab avec ce modèle (benchmark/tune_solver_classtab.py --hand position).
# Mesures (bonne corde) : classtab test 86,0 → 86,2 % ; vrais enregistrements Asturias 62,0 → 63,4,
# Écossaise 99,7 → 100, Gymnopédie 82,1 → 84,7 % (comparé au mode rapide).
CLASSICAL_POSITION_STATIC_WEIGHTS: dict[str, float] = {
    "span_pow": 11.25,
    "max_fret": 6.0,
    "above_7": 1.1388,
    "above_12": 36.0,
    "open_high": 5.0,
    "string_holes": 6.0,
    "n_fretted": 18.0,
    "all_open": 6.0,
    "n_open": -6.0,
    "min_fret": 1.0,
}
CLASSICAL_POSITION_TRANSITION_WEIGHTS: dict[str, float] = {
    "open_dist": 3.3,
    "open_switch": 0.0,
    "jump": 18.0,
    "jump_excess": 0.0,
    "centroid": 18.0,
    "string_centroid": 2.5,
    "common": -12.6562,
    "same_finger": -6.0,
    "hand_offset": 0.4,
}

GUITAR_PROFILES: dict[str, dict] = {
    "classical": {"label": "Classique (nylon)", "static": CLASSICAL_STATIC_WEIGHTS,
                  "transition": CLASSICAL_TRANSITION_WEIGHTS, "hand_model": True, "sound_strings": False,
                  "backend": "guitar_gaps",
                  "detailed": {"static": CLASSICAL_POSITION_STATIC_WEIGHTS,
                               "transition": CLASSICAL_POSITION_TRANSITION_WEIGHTS, "hand_model": "position"}},
    "folk": {"label": "Folk (cordes métal)", "static": STATIC_WEIGHTS,
             "transition": TRANSITION_WEIGHTS, "hand_model": False, "sound_strings": True,
             "backend": "guitar_fl"},
}
DEFAULT_GUITAR = "classical"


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
    hand_A: int | None = None,
    hand_B: int | None = None,
) -> dict[str, float]:
    """
    Caractéristiques du passage A → B. Sans `hand_*` (ancien modèle), un voicing tout à vide
    place la main en case 0. Avec `hand_*` (position réelle de la main, voir hand_states),
    une corde à vide ne déplace pas la main : seul compte le trajet entre positions frettées.
    """
    f = dict.fromkeys(TRANSITION_WEIGHTS, 0.0)
    if hand_A is not None and hand_B is not None:
        if (not any(p.fret for p in voicing_A)) != (not any(p.fret for p in voicing_B)):
            f["open_switch"] = 1.0
        fretted_B = [p.fret for p in voicing_B if p.fret]
        if fretted_B and hand_B:
            f["hand_offset"] = float(min(fretted_B) - hand_B)
        if hand_A and hand_B:  # 0 = main encore libre (début du morceau en cordes à vide)
            jump = abs(hand_A - hand_B)
            f["jump"] = float(jump)
            f["jump_excess"] = max(0, jump - 2) ** 1.5
        return _common_transition_features(voicing_A, voicing_B, f)
    anchor_A = get_anchor_fret(voicing_A)
    anchor_B = get_anchor_fret(voicing_B)
    if (anchor_A == 0) != (anchor_B == 0):
        f["open_dist"] = float(max(0, max(anchor_A, anchor_B) - 2))
        f["open_switch"] = 1.0
    elif anchor_A and anchor_B:
        jump = abs(anchor_A - anchor_B)
        f["jump"] = float(jump)
        f["jump_excess"] = max(0, jump - 2) ** 1.5
    return _common_transition_features(voicing_A, voicing_B, f)


def _common_transition_features(voicing_A, voicing_B, f: dict[str, float]) -> dict[str, float]:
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


def hand_states(song_candidates: list[list[tuple[FretPosition, ...]]]) -> list[list[tuple]]:
    """
    États (voicing, position de la main) pour le Viterbi : la main se trouve à la case la plus
    basse frettée ; pendant un voicing tout à vide, elle reste où elle était (un état par
    position possible héritée de l'étape précédente ; 0 = main libre au début).
    """
    states, prev_hands = [], {0}
    for cands in song_candidates:
        cur = []
        for v in cands:
            if any(p.fret for p in v):
                cur.append((v, get_anchor_fret(v)))
            else:
                cur.extend((v, h) for h in sorted(prev_hands))
        states.append(cur)
        prev_hands = {h for _, h in cur}
    return states


def position_states(song_candidates: list[list[tuple[FretPosition, ...]]], reach: int = 3) -> list[list[tuple]]:
    """
    Comme hand_states, mais la main (case de l'index) peut se trouver sous la note la plus basse :
    toute position h telle que les cases frettées tiennent dans [h, h + reach] (sinon h = case la
    plus basse, main écartée). Ainsi, jouer cases 7, 9, 10 puis 8 en position VII ne compte aucun
    déplacement, alors que hand_states verrait la main bouger à chaque note. Plus d'états : plus lent.
    """
    states, prev_hands = [], {0}
    for cands in song_candidates:
        cur = []
        for v in cands:
            frets = [p.fret for p in v if p.fret]
            if frets:
                lo, hi = max(1, max(frets) - reach), min(frets)
                cur.extend((v, h) for h in (range(lo, hi + 1) if lo <= hi else (hi,)))
            else:
                cur.extend((v, h) for h in sorted(prev_hands))
        states.append(cur)
        prev_hands = {h for _, h in cur}
    return states


def hand_transition_allowed(state_A: tuple, state_B: tuple) -> bool:
    """Un voicing tout à vide garde la main de l'état précédent."""
    v_B, h_B = state_B
    return any(p.fret for p in v_B) or h_B == state_A[1]


def hand_transition_cost(state_A: tuple, state_B: tuple, weights: dict[str, float] | None = None) -> float:
    """Coût de transition entre états (voicing, main) ; infini si la main « sauterait » sur une corde à vide."""
    if not hand_transition_allowed(state_A, state_B):
        return float("inf")
    w = weights or TRANSITION_WEIGHTS
    f = transition_features(state_A[0], state_B[0], state_A[1], state_B[1])
    return sum(w[k] * v for k, v in f.items() if v)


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
