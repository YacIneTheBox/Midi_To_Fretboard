"""
Coûts biomécaniques du solveur.

Chaque coût est une somme pondérée de caractéristiques (features) : cela permet de régler
les poids sur des tablatures réelles (benchmark/tune_solver.py) sans toucher au code.
"""
from functools import lru_cache
import math

import numpy as np

from fretboard import FretPosition
from fingering import assign_fingers

FAST_TAU = 0.3       # constante de temps (s) pour les déplacements rapides (jump_fast / centroid_fast)
SUSTAIN_TOL = 0.06   # marge (s) au-delà de l'attaque suivante pour considérer une note comme tenue

# Poids du profil folk entraînés par CRF linéaire (benchmark/train_crf.py --profile folk,
# L2 alpha=1e-3, pondération uniforme par morceau, incluant dt et sustain_cut).
# Évaluation GuitarSet test (joueurs 03-05, jamais vus) :
#   - solveur + son (string_model, λ=1.0, calibrage log-probabilité natif) : 0.9023
#     (solos 0.8637, accompagnements 0.9410 ; joueur validation 02 : 0.9054 vs 0.8940 avant)
#   - solveur seul (sans son) : 0.6930 (comp 0.7945, solo 0.5914)

# Poids du coût statique (difficulté intrinsèque d'un voicing, profil folk)
STATIC_WEIGHTS: dict[str, float] = {
    "span_pow": 0.3206,     # écartement interne ** 1.6
    "max_fret": -0.1366,    # hauteur sur le manche
    "above_7": 0.0563,      # au-delà de la case 7
    "above_12": 0.1444,     # au-delà de la case 12
    "open_high": 0.3335,    # corde à vide mélangée à une case > 3
    "string_holes": 1.2514, # cordes sautées dans l'accord
    "n_fretted": 0.039,     # nombre de doigts posés
    "all_open": 0.2049,     # voicing uniquement en cordes à vide
    "n_open": -0.039,       # nombre de cordes à vide
    "min_fret": 0.1035,     # case la plus basse frettée
}

# Poids du coût de transition (passage d'un voicing au suivant, profil folk)
TRANSITION_WEIGHTS: dict[str, float] = {
    "open_dist": 0.3198,    # vers/depuis cordes à vide : max(0, ancre - 2)
    "open_switch": 0.5272,  # vers/depuis cordes à vide : coût fixe
    "jump": 0.0,            # déplacement de l'ancre (case la plus basse)
    "jump_excess": 0.1508,  # max(0, saut - 2) ** 1.5
    "centroid": 0.2436,     # déplacement du centre des doigts
    "string_centroid": 0.7968,  # déplacement vertical (cordes)
    "common": -1.3056,      # positions conservées (bonus)
    "same_finger": -0.1798, # même doigt sur la même position (bonus)
    "hand_offset": 0.0,     # index posé sous la note la plus basse (modèle « position »)
    "centroid_fast": 0.5284,  # déplacement rapide du centre des doigts (exp(-dt / FAST_TAU))
    "jump_fast": 0.0,       # saut rapide de l'ancre (exp(-dt / FAST_TAU))
    "sustain_cut": 2.9548,  # étouffement d'une corde portant une note encore tenue
}


# Guitare classique (nylon) : entraînés par CRF linéaire (benchmark/train_crf.py --profile classical,
# L2 alpha=1e-3, 400 tablatures classtab.org). Bonne corde : classtab test 85,9 % (compositeurs
# jamais vus) ; vrais enregistrements (jamais utilisés) : 69,0 % par note (Asturias 62,5 %,
# Écossaise 99,2 %, Gymnopédie 81,5 % — contre 68,7 % en descente de coordonnées).
CLASSICAL_STATIC_WEIGHTS: dict[str, float] = {
    "span_pow": 0.5406,
    "max_fret": -0.1452,
    "above_7": 0.0,
    "above_12": 0.3764,
    "open_high": 0.2252,
    "string_holes": 0.3668,
    "n_fretted": 0.4691,
    "all_open": 0.5828,
    "n_open": -0.4691,
    "min_fret": 0.2877,
}
CLASSICAL_TRANSITION_WEIGHTS: dict[str, float] = {
    "open_dist": 0.0,
    "open_switch": 0.5831,
    "jump": 0.3537,
    "jump_excess": 0.0232,
    "centroid": 0.3241,
    "string_centroid": 0.1122,
    "common": -0.4544,
    "same_finger": -0.458,
    "hand_offset": 0.0,
    "centroid_fast": 0.0,
    "jump_fast": 0.0,
    "sustain_cut": 0.0,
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
    "centroid_fast": "+", "jump_fast": "+", "sustain_cut": "+",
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
    "centroid_fast": 0.0,
    "jump_fast": 0.0,
    "sustain_cut": 0.0,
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
    dt: float | None = None,
    sustain_pitches: frozenset[int] | set[int] | None = None,
    tuning: tuple[int, ...] | None = None,
) -> dict[str, float]:
    """
    Caractéristiques du passage A → B. Sans `hand_*` (ancien modèle), un voicing tout à vide
    place la main en case 0. Avec `hand_*` (position réelle de la main, voir hand_states),
    une corde à vide ne déplace pas la main : seul compte le trajet entre positions frettées.
    `dt` : écart temporel (s) entre A et B ; alimente `jump_fast` et `centroid_fast`.
    `sustain_pitches` + `tuning` : notes de A encore tenues à l'attaque de B (`sustain_cut`).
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
        return _common_transition_features(voicing_A, voicing_B, f, dt, sustain_pitches, tuning)
    anchor_A = get_anchor_fret(voicing_A)
    anchor_B = get_anchor_fret(voicing_B)
    if (anchor_A == 0) != (anchor_B == 0):
        f["open_dist"] = float(max(0, max(anchor_A, anchor_B) - 2))
        f["open_switch"] = 1.0
    elif anchor_A and anchor_B:
        jump = abs(anchor_A - anchor_B)
        f["jump"] = float(jump)
        f["jump_excess"] = max(0, jump - 2) ** 1.5
    return _common_transition_features(voicing_A, voicing_B, f, dt, sustain_pitches, tuning)


def _common_transition_features(
    voicing_A,
    voicing_B,
    f: dict[str, float],
    dt: float | None = None,
    sustain_pitches: frozenset[int] | set[int] | None = None,
    tuning: tuple[int, ...] | None = None,
) -> dict[str, float]:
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
    if dt is not None:
        decay = math.exp(-max(0.0, dt) / FAST_TAU)
        f["jump_fast"] = f["jump"] * decay
        f["centroid_fast"] = f["centroid"] * decay
    if sustain_pitches and tuning is not None:
        b_by_string = {p.string: p.fret for p in voicing_B}
        f["sustain_cut"] = float(
            sum(
                1
                for p in voicing_A
                if (tuning[p.string] + p.fret) in sustain_pitches
                and p.string in b_by_string
                and b_by_string[p.string] != p.fret
            )
        )
    return f


def ringing_pitches_per_step(
    slices,
    notes=(),
    tolerance: float = SUSTAIN_TOL,
) -> list[frozenset[int]]:
    """
    Pour chaque transition `t-1 → t` (longueur `max(0, len(slices) - 1)`), retourne les hauteurs
    attaquées en `t-1` qui résonnent encore au-delà de `slices[t].time_sec + tolerance` sans être
    ré-attaquées en `t`. Si `notes` est fourni, utilise la fin réelle de chaque note correspondante ;
    sinon utilise `slices[t-1].duration_sec`.
    """
    if len(slices) < 2:
        return []
    by_pitch: dict[int, list[tuple[float, float]]] = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append((n.start, n.end))
    for lst in by_pitch.values():
        lst.sort()

    out: list[frozenset[int]] = []
    for t in range(1, len(slices)):
        prev_s, curr_s = slices[t - 1], slices[t]
        cutoff = curr_s.time_sec + tolerance
        curr_set = set(curr_s.pitches)
        ringing: set[int] = set()
        for p in prev_s.pitches:
            if p in curr_set:
                continue
            cands = by_pitch.get(p)
            if cands:
                # Note correspondante la plus proche de prev_s.time_sec (fenêtre ±0,08 s)
                best_end = None
                best_dt = 0.08
                for st, en in cands:
                    d = abs(st - prev_s.time_sec)
                    if d <= best_dt:
                        best_dt = d
                        best_end = en
                if best_end is not None and best_end > cutoff:
                    ringing.add(p)
            elif prev_s.duration_sec and (prev_s.time_sec + prev_s.duration_sec) > cutoff:
                ringing.add(p)
        out.append(frozenset(ringing))
    return out


@lru_cache(maxsize=200_000)
def _voicing_meta(voicing: tuple[FretPosition, ...]):
    frets = [p.fret for p in voicing if p.fret > 0]
    has_fretted = bool(frets)
    anchor = min(frets) if has_fretted else 0
    fret_c = (sum(frets) / len(frets)) if has_fretted else 0.0
    str_c = (sum(p.string for p in voicing) / len(voicing)) if voicing else 0.0
    pos_set = frozenset(voicing)
    fingered = frozenset((pos, fa) for pos, fa in _fingers(voicing) if fa > 0)
    return has_fretted, anchor, fret_c, str_c, bool(voicing), pos_set, fingered


def transition_cost_matrix(
    prev_states: list,
    curr_states: list,
    weights: dict[str, float] | None = None,
    hand_model: bool = False,
    dt: float | None = None,
    sustain_pitches: frozenset[int] | set[int] | None = None,
    tuning: tuple[int, ...] | None = None,
) -> np.ndarray:
    """
    Calcule en NumPy la matrice (N_prev, N_curr) des coûts de transition entre deux étapes.
    Strictement équivalente à `transition_cost` / `hand_transition_cost`.
    """
    w = weights or TRANSITION_WEIGHTS
    n_a, n_b = len(prev_states), len(curr_states)
    voicings_a = [st[0] for st in prev_states] if hand_model else prev_states
    voicings_b = [st[0] for st in curr_states] if hand_model else curr_states
    meta_a = [_voicing_meta(v) for v in voicings_a]
    meta_b = [_voicing_meta(v) for v in voicings_b]

    has_f_a = np.fromiter((m[0] for m in meta_a), dtype=bool, count=n_a)
    has_f_b = np.fromiter((m[0] for m in meta_b), dtype=bool, count=n_b)
    min_f_b = np.fromiter((m[1] for m in meta_b), dtype=np.float64, count=n_b)
    if hand_model:
        hand_a = np.fromiter((st[1] for st in prev_states), dtype=np.float64, count=n_a)
        hand_b = np.fromiter((st[1] for st in curr_states), dtype=np.float64, count=n_b)
    else:
        hand_a = np.fromiter((m[1] for m in meta_a), dtype=np.float64, count=n_a)
        hand_b = min_f_b

    fret_c_a = np.fromiter((m[2] for m in meta_a), dtype=np.float64, count=n_a)
    fret_c_b = np.fromiter((m[2] for m in meta_b), dtype=np.float64, count=n_b)
    str_c_a = np.fromiter((m[3] for m in meta_a), dtype=np.float64, count=n_a)
    str_c_b = np.fromiter((m[3] for m in meta_b), dtype=np.float64, count=n_b)
    nonempty_a = np.fromiter((m[4] for m in meta_a), dtype=bool, count=n_a)
    nonempty_b = np.fromiter((m[4] for m in meta_b), dtype=bool, count=n_b)

    cost = np.zeros((n_a, n_b), dtype=np.float64)
    decay = math.exp(-max(0.0, dt) / FAST_TAU) if dt is not None else 0.0
    w_jump = w.get("jump", 0.0) + w.get("jump_fast", 0.0) * decay
    w_jump_ex = w.get("jump_excess", 0.0)
    w_open_sw = w.get("open_switch", 0.0)
    w_open_d = w.get("open_dist", 0.0)
    w_hoff = w.get("hand_offset", 0.0)

    if hand_model:
        if w_open_sw:
            cost += w_open_sw * (has_f_a[:, None] != has_f_b[None, :])
        if w_hoff:
            hoff = np.where(has_f_b & (hand_b > 0.0), min_f_b - hand_b, 0.0)
            cost += w_hoff * hoff[None, :]
        if w_jump or w_jump_ex:
            both_h = (hand_a[:, None] > 0.0) & (hand_b[None, :] > 0.0)
            jump = np.where(both_h, np.abs(hand_a[:, None] - hand_b[None, :]), 0.0)
            if w_jump:
                cost += w_jump * jump
            if w_jump_ex:
                excess = np.maximum(0.0, jump - 2.0)
                cost += w_jump_ex * (excess * np.sqrt(excess))
    else:
        a_zero = hand_a[:, None] == 0.0
        b_zero = hand_b[None, :] == 0.0
        one_open = a_zero != b_zero
        if w_open_sw:
            cost += w_open_sw * one_open
        if w_open_d:
            open_dist = np.where(one_open, np.maximum(0.0, np.maximum(hand_a[:, None], hand_b[None, :]) - 2.0), 0.0)
            cost += w_open_d * open_dist
        if w_jump or w_jump_ex:
            both_h = (~a_zero) & (~b_zero)
            jump = np.where(both_h, np.abs(hand_a[:, None] - hand_b[None, :]), 0.0)
            if w_jump:
                cost += w_jump * jump
            if w_jump_ex:
                excess = np.maximum(0.0, jump - 2.0)
                cost += w_jump_ex * (excess * np.sqrt(excess))

    w_cent = w.get("centroid", 0.0) + w.get("centroid_fast", 0.0) * decay
    if w_cent:
        both_f = has_f_a[:, None] & has_f_b[None, :]
        cost += w_cent * np.where(both_f, np.abs(fret_c_a[:, None] - fret_c_b[None, :]), 0.0)

    w_scent = w.get("string_centroid", 0.0)
    if w_scent:
        both_ne = nonempty_a[:, None] & nonempty_b[None, :]
        cost += w_scent * np.where(both_ne, np.abs(str_c_a[:, None] - str_c_b[None, :]), 0.0)

    w_common = w.get("common", 0.0)
    if w_common:
        all_pos_a = set().union(*(m[5] for m in meta_a))
        shared_pos = list(all_pos_a.intersection(set().union(*(m[5] for m in meta_b))))
        if shared_pos:
            idx = {p: k for k, p in enumerate(shared_pos)}
            pa = np.zeros((n_a, len(shared_pos)), dtype=np.float64)
            pb = np.zeros((n_b, len(shared_pos)), dtype=np.float64)
            for i, m in enumerate(meta_a):
                for p in m[5]:
                    k = idx.get(p)
                    if k is not None:
                        pa[i, k] = 1.0
            for j, m in enumerate(meta_b):
                for p in m[5]:
                    k = idx.get(p)
                    if k is not None:
                        pb[j, k] = 1.0
            cost += w_common * (pa @ pb.T)

    w_sf = w.get("same_finger", 0.0)
    if w_sf:
        all_fg_a = set().union(*(m[6] for m in meta_a))
        shared_fg = list(all_fg_a.intersection(set().union(*(m[6] for m in meta_b))))
        if shared_fg:
            idx = {p: k for k, p in enumerate(shared_fg)}
            fa = np.zeros((n_a, len(shared_fg)), dtype=np.float64)
            fb = np.zeros((n_b, len(shared_fg)), dtype=np.float64)
            for i, m in enumerate(meta_a):
                for p in m[6]:
                    k = idx.get(p)
                    if k is not None:
                        fa[i, k] = 1.0
            for j, m in enumerate(meta_b):
                for p in m[6]:
                    k = idx.get(p)
                    if k is not None:
                        fb[j, k] = 1.0
            cost += w_sf * (fa @ fb.T)

    w_sc = w.get("sustain_cut", 0.0)
    if w_sc and sustain_pitches and tuning is not None:
        n_strings = len(tuning)
        sa = np.zeros((n_a, n_strings), dtype=np.float64)
        ub = np.zeros((n_b, n_strings), dtype=np.float64)
        for i, v in enumerate(voicings_a):
            for p in v:
                if (tuning[p.string] + p.fret) in sustain_pitches:
                    sa[i, p.string] = 1.0
        if sa.any():
            for j, v in enumerate(voicings_b):
                for p in v:
                    ub[j, p.string] = 1.0
            # Si même corde ET même case, la note est ré-attaquée (pas coupée) : on corrige
            cuts = sa @ ub.T
            if any((tuning[p.string] + p.fret) in sustain_pitches for v in voicings_b for p in v):
                for i, va in enumerate(voicings_a):
                    ring_pos = [p for p in va if (tuning[p.string] + p.fret) in sustain_pitches]
                    if not ring_pos:
                        continue
                    for j, vb in enumerate(voicings_b):
                        b_set = meta_b[j][5]
                        for p in ring_pos:
                            if p in b_set:
                                cuts[i, j] -= 1.0
            cost += w_sc * cuts

    if hand_model:
        invalid = (~has_f_b[None, :]) & (hand_a[:, None] != hand_b[None, :])
        cost[invalid] = np.inf

    return cost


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


def hand_transition_cost(
    state_A: tuple,
    state_B: tuple,
    weights: dict[str, float] | None = None,
    dt: float | None = None,
    sustain_pitches: frozenset[int] | set[int] | None = None,
    tuning: tuple[int, ...] | None = None,
) -> float:
    """Coût de transition entre états (voicing, main) ; infini si la main « sauterait » sur une corde à vide."""
    if not hand_transition_allowed(state_A, state_B):
        return float("inf")
    w = weights or TRANSITION_WEIGHTS
    f = transition_features(state_A[0], state_B[0], state_A[1], state_B[1], dt, sustain_pitches, tuning)
    return sum(w.get(k, 0.0) * v for k, v in f.items() if v)


def transition_cost(
    voicing_A: tuple[FretPosition, ...],
    voicing_B: tuple[FretPosition, ...],
    weights: dict[str, float] | None = None,
    dt: float | None = None,
    sustain_pitches: frozenset[int] | set[int] | None = None,
    tuning: tuple[int, ...] | None = None,
) -> float:
    """
    Calcule la difficulté biomécanique pour passer de l'accord A à l'accord B.
    Plus le score est bas, plus la transition est facile.
    """
    w = weights or TRANSITION_WEIGHTS
    return sum(
        w.get(k, 0.0) * v
        for k, v in transition_features(voicing_A, voicing_B, dt=dt, sustain_pitches=sustain_pitches, tuning=tuning).items()
        if v
    )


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
