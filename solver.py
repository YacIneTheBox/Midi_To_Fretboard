from dataclasses import dataclass
from typing import Callable

import numpy as np

from fretboard import FretPosition
from cost_model import (
    GUITAR_PROFILES,
    STATIC_WEIGHTS,
    TRANSITION_WEIGHTS,
    hand_states,
    hand_transition_cost,
    position_states,
    static_voicing_cost,
    transition_cost,
    transition_cost_matrix,
)

Voicing = tuple[FretPosition, ...]


@dataclass(frozen=True)
class ViterbiNode:
    """Représente un état dans le treillis de Viterbi à un instant t."""
    cumulative_cost: float
    prev_candidate_idx: int | None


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
    cost_fn: Callable[[Voicing, Voicing], float] = transition_cost,
    static_cost_fn: Callable[[Voicing], float] = static_voicing_cost,
    step_cost_fn: Callable[[int, Voicing], float] | None = None,
    hand_model: bool | str = False,
    guitar: str | None = None,
    detailed: bool = False,
    times_sec: list[float] | None = None,
    sustain_pitches: list[frozenset[int]] | None = None,
    tuning: tuple[int, ...] | None = None,
) -> ViterbiResult:
    """
    Exécute l'algorithme de Viterbi (Programmation Dynamique) pour trouver la séquence
    de voicings qui minimise le coût biomécanique cumulé (statique + transitions)
    sur toute la chanson.

    `step_cost_fn(t, voicing)` : coût supplémentaire propre à l'étape t (ex. : le son indique
    plutôt une autre corde, voir string_model.string_cost).
    `hand_model` : suit aussi la position de la main (une corde à vide ne la déplace pas) ;
    "position" : la main peut rester sous la note la plus basse (cost_model.position_states, plus lent).
    `guitar` : profil de cost_model.GUITAR_PROFILES ("classical", "folk") qui fixe les poids et
    le modèle de la main (remplace cost_fn / static_cost_fn / hand_model).
    `detailed` : avec `guitar`, utilise la variante « détaillée » du profil si elle existe
    (ex. classique : position réelle de la main, plus lent).
    `times_sec` : instants d'attaque (s) des étapes, pour pondérer les déplacements rapides (`dt`).
    `sustain_pitches` + `tuning` : notes encore tenues entre `t-1` et `t` (pénalité `sustain_cut`).

    Complexité temporelle : O(T * N^2) où T est le nombre d'accords et N le nombre
    moyen de voicings candidats par accord.
    """
    if not song_candidates:
        return ViterbiResult(path=[], total_cost=0.0)

    # Vérification qu'aucune étape temporelle n'est dépourvue de candidats
    for t, candidates in enumerate(song_candidates):
        if not candidates:
            raise ValueError(
                f"Aucun voicing jouable trouvé à l'étape temporelle t={t}."
            )

    use_vectorized = False
    static_weights = STATIC_WEIGHTS
    transition_weights = TRANSITION_WEIGHTS
    if guitar is not None:
        prof = GUITAR_PROFILES[guitar]
        if detailed and "detailed" in prof:
            prof = {**prof, **prof["detailed"]}
        static_weights = prof["static"]
        transition_weights = prof["transition"]
        hand_model = prof["hand_model"]
        use_vectorized = True
    elif cost_fn is transition_cost and static_cost_fn is static_voicing_cost:
        use_vectorized = True

    if use_vectorized:
        if hand_model:
            states = position_states(song_candidates) if hand_model == "position" else hand_states(song_candidates)
            return _solve_vectorized(
                states, static_weights, transition_weights, True, step_cost_fn,
                times_sec, sustain_pitches, tuning,
            )
        return _solve_vectorized(
            song_candidates, static_weights, transition_weights, False, step_cost_fn,
            times_sec, sustain_pitches, tuning,
        )

    if hand_model:
        states = position_states(song_candidates) if hand_model == "position" else hand_states(song_candidates)
        res = solve_with_details(
            states,
            cost_fn=lambda a, b: hand_transition_cost(a, b, transition_weights),
            static_cost_fn=lambda st: static_cost_fn(st[0]),
            step_cost_fn=(lambda t, st: step_cost_fn(t, st[0])) if step_cost_fn else None,
            hand_model=False,
        )
        return ViterbiResult(path=[st[0] for st in res.path], total_cost=res.total_cost)

    num_steps = len(song_candidates)

    def node_cost(t: int, v: Voicing) -> float:
        """Coût d'un voicing à l'étape t : statique + coût propre à l'étape éventuel."""
        return static_cost_fn(v) + (step_cost_fn(t, v) if step_cost_fn is not None else 0.0)

    # Cas d'un seul accord dans la séquence : choisir celui au coût statique minimal
    if num_steps == 1:
        best_voicing = min(song_candidates[0], key=lambda v: node_cost(0, v))
        return ViterbiResult(
            path=[best_voicing],
            total_cost=node_cost(0, best_voicing),
        )

    # --- 1. MARCHE EN AVANT (Forward Pass) ---
    # lattice[t][j] stocke le ViterbiNode du candidat j à l'instant t
    lattice: list[list[ViterbiNode]] = []

    # Initialisation à t = 0 : coût statique initial de chaque voicing et aucun parent (None)
    lattice.append([
        ViterbiNode(cumulative_cost=node_cost(0, v), prev_candidate_idx=None)
        for v in song_candidates[0]
    ])

    # Remplissage du treillis pour t = 1 .. T-1
    for t in range(1, num_steps):
        prev_candidates = song_candidates[t - 1]
        curr_candidates = song_candidates[t]
        prev_nodes = lattice[t - 1]

        curr_nodes: list[ViterbiNode] = []

        for curr_voicing in curr_candidates:
            v_static_cost = node_cost(t, curr_voicing)
            best_cost = float("inf")
            best_prev_idx = 0

            for i, prev_voicing in enumerate(prev_candidates):
                candidate_cost = (
                    prev_nodes[i].cumulative_cost
                    + cost_fn(prev_voicing, curr_voicing)
                    + v_static_cost
                )
                if candidate_cost < best_cost:
                    best_cost = candidate_cost
                    best_prev_idx = i

            curr_nodes.append(
                ViterbiNode(
                    cumulative_cost=best_cost,
                    prev_candidate_idx=best_prev_idx,
                )
            )

        lattice.append(curr_nodes)

    # --- 2. RECONSTRUCTION DU CHEMIN (Backtracking) ---
    # Trouver le meilleur candidat à la toute dernière étape (t = T - 1)
    last_step_nodes = lattice[-1]
    best_final_idx = min(
        range(len(last_step_nodes)),
        key=lambda j: last_step_nodes[j].cumulative_cost,
    )
    total_min_cost = last_step_nodes[best_final_idx].cumulative_cost

    # Remonter le fil d'Ariane de t = T - 1 jusqu'à t = 0
    optimal_path: list[Voicing] = []
    curr_idx: int | None = best_final_idx

    for t in range(num_steps - 1, -1, -1):
        assert curr_idx is not None
        optimal_path.append(song_candidates[t][curr_idx])
        curr_idx = lattice[t][curr_idx].prev_candidate_idx

    # Remettre le chemin dans l'ordre chronologique (t = 0 -> T - 1)
    optimal_path.reverse()

    return ViterbiResult(path=optimal_path, total_cost=total_min_cost)


def solve(
    song_candidates: list[list[Voicing]],
    cost_fn: Callable[[Voicing, Voicing], float] = transition_cost,
    static_cost_fn: Callable[[Voicing], float] = static_voicing_cost,
) -> list[Voicing]:
    """
    Interface principale : retourne directement la liste optimale de voicings
    pour une séquence de candidats.
    """
    return solve_with_details(
        song_candidates,
        cost_fn=cost_fn,
        static_cost_fn=static_cost_fn,
    ).path
