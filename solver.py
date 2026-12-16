from dataclasses import dataclass
from typing import Callable

import numpy as np

from fretboard import FretPosition
from cost_model import (
    GUITAR_PROFILES,
    STATIC_WEIGHTS,
    TRANSITION_WEIGHTS,
    position_states,
    static_voicing_cost,
    transition_cost_matrix,
)

Voicing = tuple[FretPosition, ...]


@dataclass(frozen=True)
class ViterbiResult:
    """Résultat détaillé de la résolution par l'algorithme de Viterbi."""
    path: list[Voicing]
    total_cost: float


def _solve_vectorized(
    states: list[list],
    static_weights: dict[str, float],
    transition_weights: dict[str, float],
    hand_model: bool,
    step_cost_fn: Callable[[int, Voicing], float] | None,
    times_sec: list[float] | None,
    sustain_pitches: list[frozenset[int]] | None,
    tuning: tuple[int, ...] | None,
) -> ViterbiResult:
    """Marche en avant et backtracking de Viterbi vectorisés en NumPy."""
    num_steps = len(states)

    def step_static_vec(t: int) -> np.ndarray:
        st = states[t]
        voicings = [s[0] for s in st] if hand_model else st
        vec = np.fromiter(
            (static_voicing_cost(v, static_weights) for v in voicings),
            dtype=np.float64,
            count=len(voicings),
        )
        if step_cost_fn is not None:
            vec += np.fromiter(
                (step_cost_fn(t, v) for v in voicings),
                dtype=np.float64,
                count=len(voicings),
            )
        return vec

    cum = step_static_vec(0)
    if num_steps == 1:
        j = int(np.argmin(cum))
        best = states[0][j][0] if hand_model else states[0][j]
        return ViterbiResult(path=[best], total_cost=float(cum[j]))

    back: list[np.ndarray] = []
    for t in range(1, num_steps):
        dt = (times_sec[t] - times_sec[t - 1]) if times_sec is not None else None
        sust = sustain_pitches[t - 1] if sustain_pitches is not None else None
        trans = transition_cost_matrix(
            states[t - 1],
            states[t],
            weights=transition_weights,
            hand_model=hand_model,
            dt=dt,
            sustain_pitches=sust,
            tuning=tuning,
        )
        curr_static = step_static_vec(t)
        tot = cum[:, None] + trans + curr_static[None, :]
        idx = np.argmin(tot, axis=0)
        back.append(idx)
        cum = tot[idx, np.arange(tot.shape[1])]

    j = int(np.argmin(cum))
    total_min_cost = float(cum[j])
    optimal_path: list[Voicing] = [states[-1][j][0] if hand_model else states[-1][j]]
    for t in range(num_steps - 2, -1, -1):
        j = int(back[t][j])
        optimal_path.append(states[t][j][0] if hand_model else states[t][j])
    optimal_path.reverse()
    return ViterbiResult(path=optimal_path, total_cost=total_min_cost)


def solve_with_details(
    song_candidates: list[list[Voicing]],
    step_cost_fn: Callable[[int, Voicing], float] | None = None,
    hand_model: bool | str = False,
    guitar: str | None = None,
    times_sec: list[float] | None = None,
    sustain_pitches: list[frozenset[int]] | None = None,
    tuning: tuple[int, ...] | None = None,
) -> ViterbiResult:
    """
    Exécute l'algorithme de Viterbi vectorisé (Programmation Dynamique) pour trouver la séquence
    de voicings qui minimise le coût biomécanique cumulé (statique + transitions)
    sur toute la chanson.

    `step_cost_fn(t, voicing)` : coût supplémentaire propre à l'étape t (ex. : le son indique
    plutôt une autre corde, voir string_model.string_cost).
    `hand_model` : la main peut rester posée sous la note la plus basse (cost_model.position_states)
    et conserve sa position pendant les cordes à vide.
    `guitar` : profil de cost_model.GUITAR_PROFILES ("classical", "folk") qui fixe les poids et
    le modèle de la main.
    `times_sec` : instants d'attaque (s) des étapes, pour pondérer les déplacements rapides (`dt`).
    `sustain_pitches` + `tuning` : notes encore tenues entre `t-1` et `t` (pénalité `sustain_cut`).
    """
    if not song_candidates:
        return ViterbiResult(path=[], total_cost=0.0)

    # Vérification qu'aucune étape temporelle n'est dépourvue de candidats
    for t, candidates in enumerate(song_candidates):
        if not candidates:
            raise ValueError(
                f"Aucun voicing jouable trouvé à l'étape temporelle t={t}."
            )

    static_weights = STATIC_WEIGHTS
    transition_weights = TRANSITION_WEIGHTS
    if guitar is not None:
        prof = GUITAR_PROFILES[guitar]
        static_weights = prof["static"]
        transition_weights = prof["transition"]
        hand_model = prof["hand_model"]

    if hand_model:
        states = position_states(song_candidates)
        return _solve_vectorized(
            states, static_weights, transition_weights, True, step_cost_fn,
            times_sec, sustain_pitches, tuning,
        )
    return _solve_vectorized(
        song_candidates, static_weights, transition_weights, False, step_cost_fn,
        times_sec, sustain_pitches, tuning,
    )
