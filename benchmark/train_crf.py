"""
Apprentissage structuré des poids du solveur par CRF linéaire (Clamped Forward-Backward + L-BFGS-B + L2).

    .venv/bin/python -m benchmark.train_crf --profile folk
    .venv/bin/python -m benchmark.train_crf --profile classical [--hand hand|position]

Principe :
  Le coût d'un chemin y = (y_0, ..., y_{T-1}) définit une distribution de Gibbs :
      P(y | x; w) = exp(-cost(y; w)) / Z(x; w)
  On minimise la log-vraisemblance négative conditionnelle (marginalisée sur les variables
  latentes telles que la position de main `h` via Forward-Backward clampé sur les états
  d'exactitude maximale) avec régularisation L2 et contraintes de signe (`cost_model.WEIGHT_SIGNS`).

  L'hyperparamètre de régularisation L2 `alpha` est choisi sur `dev` (jamais sur `test`).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy.optimize import minimize

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from arrangement import group_notes  # noqa: E402
from benchmark.datasets import load_guitarset  # noqa: E402
from constraints import generate_valid_voicings  # noqa: E402
from cost_model import (  # noqa: E402
    CLASSICAL_POSITION_STATIC_WEIGHTS,
    CLASSICAL_POSITION_TRANSITION_WEIGHTS,
    CLASSICAL_STATIC_WEIGHTS,
    CLASSICAL_TRANSITION_WEIGHTS,
    STATIC_WEIGHTS,
    TRANSITION_WEIGHTS,
    WEIGHT_SIGNS,
    ringing_pitches_per_step,
    static_features,
    transition_features,
)
from fretboard import Fretboard, FretPosition  # noqa: E402
from midi_parser import Note, TimeSlice  # noqa: E402

S_KEYS = list(STATIC_WEIGHTS)
T_KEYS = list(TRANSITION_WEIGHTS)
CACHE_DIR = os.path.join(PROJECT_DIR, "data", "cache")
RESULTS_DIR = os.path.join(PROJECT_DIR, "benchmark", "results")


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(a - m_safe), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        res = np.where(s > 0.0, m_safe + np.log(s), -np.inf)
    return np.squeeze(res, axis=axis)


def forward_backward(
    S: list[np.ndarray],
    T: list[np.ndarray],
    ws: np.ndarray,
    wt: np.ndarray,
    M: list[np.ndarray] | None = None,
    clamp_mask: list[np.ndarray] | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Forward-Backward exact en log-espace sur un treillis linéaire.
    Retourne (log_Z, E[S], E[T]) sous P(y) ∝ exp(-cost(y)).
    Si `clamp_mask` est donné, masque à -inf les états non autorisés à chaque étape t.
    """
    n_steps = len(S)
    ks, kt = len(ws), len(wt)

    # Potentiels unaires u_t(j) = -S_t[j] · ws (+ 0 ou -inf si clampé)
    unaries = []
    for t in range(n_steps):
        u = -(S[t].astype(np.float64) @ ws)
        if clamp_mask is not None:
            u = np.where(clamp_mask[t], u, -np.inf)
        unaries.append(u)

    # Potentiels binaires b_t(i, j) = -T_t[i, j] · wt - M_t[i, j]
    binaries = []
    for t in range(n_steps - 1):
        b = -(T[t].astype(np.float64) @ wt)
        if M is not None:
            b = b - M[t].astype(np.float64)
        binaries.append(b)

    # Forward
    alpha = [unaries[0]]
    for t in range(1, n_steps):
        # alpha[t][j] = u_t[j] + logsumexp_i (alpha[t-1][i] + b_{t-1}[i, j])
        scores = alpha[t - 1][:, None] + binaries[t - 1]
        alpha.append(unaries[t] + _logsumexp(scores, axis=0))

    log_z = float(_logsumexp(alpha[-1], axis=0))
    if not np.isfinite(log_z):
        return -np.inf, np.zeros(ks, np.float64), np.zeros(kt, np.float64)

    # Backward
    beta = [None] * n_steps
    beta[-1] = np.zeros_like(unaries[-1])
    for t in range(n_steps - 2, -1, -1):
        scores = binaries[t] + (unaries[t + 1] + beta[t + 1])[None, :]
        beta[t] = _logsumexp(scores, axis=1)

    # Espérances marginales des features statiques et de transition
    exp_s = np.zeros(ks, np.float64)
    for t in range(n_steps):
        log_p = alpha[t] + beta[t] - log_z
        p = np.where(np.isfinite(log_p), np.exp(log_p), 0.0)
        exp_s += p @ S[t].astype(np.float64)

    exp_t = np.zeros(kt, np.float64)
    for t in range(n_steps - 1):
        log_xi = alpha[t][:, None] + binaries[t] + (unaries[t + 1] + beta[t + 1])[None, :] - log_z
        xi = np.where(np.isfinite(log_xi), np.exp(log_xi), 0.0)
        exp_t += np.tensordot(xi, T[t].astype(np.float64), axes=([0, 1], [0, 1]))

    return log_z, exp_s, exp_t


def _clamp_masks(d: dict) -> list[np.ndarray]:
    """États compatibles avec la vérité terrain (match maximal à chaque étape)."""
    return [m >= (m.max() - 1e-6) for m in d["match"]]


def crf_loss_and_grad(
    theta: np.ndarray,
    pieces: list[dict],
    ks: int,
    alpha_l2: float,
    masks_by_piece: list[list[np.ndarray]],
) -> tuple[float, np.ndarray]:
    ws, wt = theta[:ks], theta[ks:]
    total_nll = 0.0
    grad_s = np.zeros(ks, np.float64)
    grad_t = np.zeros(len(wt), np.float64)
    n_used = 0

    for d, cmask in zip(pieces, masks_by_piece):
        M = d.get("M")
        lz_c, es_c, et_c = forward_backward(d["S"], d["T"], ws, wt, M=M, clamp_mask=cmask)
        if not np.isfinite(lz_c):
            continue
        lz_f, es_f, et_f = forward_backward(d["S"], d["T"], ws, wt, M=M, clamp_mask=None)
        if not np.isfinite(lz_f):
            continue
        # Pondération uniforme par morceau (évite que les accompagnements 3× plus denses dominent les solos)
        inv_ref = 1.0 / max(1.0, d["n_ref"])
        total_nll += (lz_f - lz_c) * inv_ref
        grad_s += (es_c - es_f) * inv_ref
        grad_t += (et_c - et_f) * inv_ref
        n_used += 1

    scale = 1.0 / max(1, n_used)
    loss = total_nll * scale + 0.5 * alpha_l2 * float(np.dot(theta, theta))
    grad = np.concatenate([grad_s, grad_t]) * scale + alpha_l2 * theta
    return loss, grad


def sign_bounds(s_keys: list[str], t_keys: list[str]) -> list[tuple[float | None, float | None]]:
    bounds = []
    for k in s_keys + t_keys:
        sign = WEIGHT_SIGNS.get(k, "±")
        if sign == "+":
            bounds.append((0.0, None))
        elif sign == "-":
            bounds.append((None, 0.0))
        else:
            bounds.append((None, None))
    return bounds


def _pack_piece(d: dict, clamped: bool) -> dict | None:
    """Pré-convertit en float64 et restreint aux états clampés si `clamped=True`."""
    M = d.get("M")
    if clamped:
        idxs = [np.flatnonzero(m >= (m.max() - 1e-6)) for m in d["match"]]
        S = [s[ix].astype(np.float64, copy=False) for s, ix in zip(d["S"], idxs)]
        T_flat, shapes, Ms = [], [], []
        for t, arr in enumerate(d["T"]):
            sub = arr[np.ix_(idxs[t], idxs[t + 1])].astype(np.float64, copy=False)
            shapes.append((sub.shape[0], sub.shape[1]))
            T_flat.append(sub.reshape(-1, sub.shape[2]))
            Ms.append(M[t][np.ix_(idxs[t], idxs[t + 1])].astype(np.float64, copy=False) if M is not None else None)
    else:
        S = [s.astype(np.float64, copy=False) for s in d["S"]]
        T_flat, shapes, Ms = [], [], []
        for t, arr in enumerate(d["T"]):
            arr64 = arr.astype(np.float64, copy=False)
            shapes.append((arr64.shape[0], arr64.shape[1]))
            T_flat.append(arr64.reshape(-1, arr64.shape[2]))
            Ms.append(M[t].astype(np.float64, copy=False) if M is not None else None)
    return {"S": S, "T_flat": T_flat, "shapes": shapes, "M": Ms, "inv_ref": 1.0 / max(1.0, d["n_ref"])}


def _fb_packed(packed: dict, ws: np.ndarray, wt: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Forward-Backward exact en log-espace sur un morceau pré-empaqueté (BLAS gemv)."""
    S, T_flat, shapes, Ms = packed["S"], packed["T_flat"], packed["shapes"], packed["M"]
    n_steps = len(S)
    ks, kt = len(ws), len(wt)

    unaries = [-(s @ ws) for s in S]
    binaries = []
    for t in range(n_steps - 1):
        b = -(T_flat[t] @ wt).reshape(shapes[t])
        if Ms[t] is not None:
            b = b - Ms[t]
        binaries.append(b)

    alpha = [unaries[0]]
    for t in range(1, n_steps):
        alpha.append(unaries[t] + _logsumexp(alpha[t - 1][:, None] + binaries[t - 1], axis=0))

    log_z = float(_logsumexp(alpha[-1], axis=0))
    if not np.isfinite(log_z):
        return -np.inf, np.zeros(ks, np.float64), np.zeros(kt, np.float64)

    beta = [None] * n_steps
    beta[-1] = np.zeros_like(unaries[-1])
    for t in range(n_steps - 2, -1, -1):
        beta[t] = _logsumexp(binaries[t] + (unaries[t + 1] + beta[t + 1])[None, :], axis=1)

    exp_s = np.zeros(ks, np.float64)
    for t in range(n_steps):
        log_p = alpha[t] + beta[t] - log_z
        p = np.where(np.isfinite(log_p), np.exp(log_p), 0.0)
        exp_s += p @ S[t]

    exp_t = np.zeros(kt, np.float64)
    for t in range(n_steps - 1):
        log_xi = alpha[t][:, None] + binaries[t] + (unaries[t + 1] + beta[t + 1])[None, :] - log_z
        xi = np.where(np.isfinite(log_xi), np.exp(log_xi), 0.0)
        exp_t += xi.ravel() @ T_flat[t]

    return log_z, exp_s, exp_t


def _crf_loss_and_grad_packed(
    theta: np.ndarray,
    packed_pairs: list[tuple[dict, dict]],
    ks: int,
    alpha_l2: float,
) -> tuple[float, np.ndarray]:
    ws, wt = theta[:ks], theta[ks:]
    total_nll = 0.0
    grad_s = np.zeros(ks, np.float64)
    grad_t = np.zeros(len(wt), np.float64)
    n_used = 0
    for pf, pc in packed_pairs:
        lz_c, es_c, et_c = _fb_packed(pc, ws, wt)
        if not np.isfinite(lz_c):
            continue
        lz_f, es_f, et_f = _fb_packed(pf, ws, wt)
        if not np.isfinite(lz_f):
            continue
        w_p = pf["inv_ref"]
        total_nll += (lz_f - lz_c) * w_p
        grad_s += (es_c - es_f) * w_p
        grad_t += (et_c - et_f) * w_p
        n_used += 1
    scale = 1.0 / max(1, n_used)
    loss = total_nll * scale + 0.5 * alpha_l2 * float(np.dot(theta, theta))
    grad = np.concatenate([grad_s, grad_t]) * scale + alpha_l2 * theta
    return loss, grad


def fit_crf(
    pieces: list[dict],
    s_keys: list[str],
    t_keys: list[str],
    alpha_l2: float = 1e-3,
    init_weights: dict[str, float] | None = None,
    maxiter: int = 80,
    packed_pairs: list[tuple[dict, dict]] | None = None,
) -> dict[str, float]:
    ks = len(s_keys)
    if init_weights is not None:
        x0 = np.array([init_weights.get(k, 0.0) for k in s_keys + t_keys], dtype=np.float64)
    else:
        x0 = np.zeros(ks + len(t_keys), dtype=np.float64)
    bounds = sign_bounds(s_keys, t_keys)
    for i, (lo, hi) in enumerate(bounds):
        if lo is not None and x0[i] < lo:
            x0[i] = lo
        if hi is not None and x0[i] > hi:
            x0[i] = hi
    if packed_pairs is None:
        packed_pairs = [(_pack_piece(d, False), _pack_piece(d, True)) for d in pieces]
    res = minimize(
        _crf_loss_and_grad_packed,
        x0,
        args=(packed_pairs, ks, alpha_l2),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-6},
    )
    return {k: round(float(v), 4) for k, v in zip(s_keys + t_keys, res.x)}


def viterbi_accuracy(d: dict, ws: np.ndarray, wt: np.ndarray) -> float:
    M = d.get("M")
    cum = d["S"][0].astype(np.float64) @ ws
    back = []
    for t in range(1, len(d["S"])):
        tot = cum[:, None] + d["T"][t - 1].astype(np.float64) @ wt + (d["S"][t].astype(np.float64) @ ws)[None, :]
        if M is not None:
            tot = tot + M[t - 1].astype(np.float64)
        idx = np.argmin(tot, axis=0)
        back.append(idx)
        cum = tot[idx, np.arange(tot.shape[1])]
    j = int(np.argmin(cum))
    matched = float(d["match"][-1][j])
    for t in range(len(back) - 1, -1, -1):
        j = int(back[t][j])
        matched += float(d["match"][t][j])
    return matched / max(1.0, d["n_ref"])


def eval_pieces(pieces: list[dict], w: dict[str, float], s_keys: list[str], t_keys: list[str]) -> float:
    ws = np.array([w.get(k, 0.0) for k in s_keys], np.float64)
    wt = np.array([w.get(k, 0.0) for k in t_keys], np.float64)
    return float(np.mean([viterbi_accuracy(d, ws, wt) for d in pieces]))


# --- Préparation GuitarSet avec dt + sustain_cut --------------------------------------------

def prepare_guitarset_v2(split: str, subset: str = "full") -> list[dict]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"solver_feats_v2_{split}_{subset}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    fb = Fretboard()
    out = []
    for tr in load_guitarset(split, subset):
        notes = [Note(n.start, n.end, n.pitch) for n in tr.notes]
        ref = {(n.start, n.pitch): FretPosition(n.string, n.fret) for n in tr.notes}
        slices, cands_list, ref_list = [], [], []
        for g in group_notes(notes):
            pitches = sorted({n.pitch for n in g})
            cands = generate_valid_voicings(pitches, fb, difficulty="hard")
            if not cands:
                continue
            dur = max(n.end for n in g) - g[0].start
            slices.append(TimeSlice(g[0].start, pitches, duration_sec=max(0.05, dur)))
            cands_list.append(cands)
            ref_list.append({ref[(n.start, n.pitch)] for n in g})
        if len(slices) < 2:
            continue
        ringing = ringing_pitches_per_step(slices, notes)
        S, T, match, n_ref = [], [], [], []
        for idx_s, (sl, cands, rpos) in enumerate(zip(slices, cands_list, ref_list)):
            S.append(np.array([[static_features(v)[k] for k in S_KEYS] for v in cands], np.float32))
            match.append(np.array([len(rpos & set(v)) for v in cands], np.float32))
            n_ref.append(len(rpos))
            if idx_s > 0:
                prev_c = cands_list[idx_s - 1]
                dt = sl.time_sec - slices[idx_s - 1].time_sec
                sust = ringing[idx_s - 1]
                tt = np.zeros((len(prev_c), len(cands), len(T_KEYS)), np.float32)
                for i, a in enumerate(prev_c):
                    for j, b in enumerate(cands):
                        f = transition_features(a, b, dt=dt, sustain_pitches=sust, tuning=fb.tuning)
                        tt[i, j] = [f[k] for k in T_KEYS]
                T.append(tt)
        out.append({"id": tr.track_id, "kind": tr.meta["kind"], "S": S, "T": T,
                    "match": match, "n_ref": float(sum(n_ref))})
    with open(path + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(path + ".tmp", path)
    return out


def run_folk(alphas: tuple[float, ...]):
    t0 = time.time()
    dev = prepare_guitarset_v2("dev", "full")
    test = prepare_guitarset_v2("test", "full")
    # Validation interne sur joueur 02 (entraîné sur 00-01) pour choisir alpha sans toucher à test
    p01 = [d for d in dev if d["id"].startswith(("00_", "01_"))]
    p02 = [d for d in dev if d["id"].startswith("02_")]

    cur = {**STATIC_WEIGHTS, **TRANSITION_WEIGHTS}
    print(f"[folk] Données prêtes ({len(dev)} dev, {len(test)} test) en {time.time() - t0:.1f}s")
    print(f"  Actuel (coord. descent) : dev={eval_pieces(dev, cur, S_KEYS, T_KEYS):.4f} "
          f"| p02={eval_pieces(p02, cur, S_KEYS, T_KEYS):.4f} "
          f"| test={eval_pieces(test, cur, S_KEYS, T_KEYS):.4f}")

    best_alpha, best_p02 = alphas[0], -1.0
    cv_scores = {}
    packed_p01 = [(_pack_piece(d, False), _pack_piece(d, True)) for d in p01]
    w_prev = None
    for a in sorted(alphas, reverse=True):
        w_cv = fit_crf(p01, S_KEYS, T_KEYS, alpha_l2=a, init_weights=w_prev, packed_pairs=packed_p01)
        w_prev = w_cv
        sc = eval_pieces(p02, w_cv, S_KEYS, T_KEYS)
        cv_scores[str(a)] = round(sc, 4)
        print(f"  CV alpha={a:<8g} → p02={sc:.4f}", flush=True)
        if sc > best_p02:
            best_p02, best_alpha = sc, a

    w_crf = fit_crf(dev, S_KEYS, T_KEYS, alpha_l2=best_alpha, init_weights=w_prev)
    res = {
        "best_alpha": best_alpha,
        "cv_player02": cv_scores,
        "current": {
            "dev": round(eval_pieces(dev, cur, S_KEYS, T_KEYS), 4),
            "test": round(eval_pieces(test, cur, S_KEYS, T_KEYS), 4),
            "test_solo": round(eval_pieces([d for d in test if d["kind"] == "solo"], cur, S_KEYS, T_KEYS), 4),
            "test_comp": round(eval_pieces([d for d in test if d["kind"] == "comp"], cur, S_KEYS, T_KEYS), 4),
        },
        "crf": {
            "dev": round(eval_pieces(dev, w_crf, S_KEYS, T_KEYS), 4),
            "test": round(eval_pieces(test, w_crf, S_KEYS, T_KEYS), 4),
            "test_solo": round(eval_pieces([d for d in test if d["kind"] == "solo"], w_crf, S_KEYS, T_KEYS), 4),
            "test_comp": round(eval_pieces([d for d in test if d["kind"] == "comp"], w_crf, S_KEYS, T_KEYS), 4),
        },
        "weights": w_crf,
    }
    print(f"  CRF (alpha={best_alpha})  : dev={res['crf']['dev']:.4f} | test={res['crf']['test']:.4f} "
          f"(solo {res['crf']['test_solo']:.4f}, comp {res['crf']['test_comp']:.4f})")
    print("  Poids CRF :", w_crf)
    out_path = os.path.join(RESULTS_DIR, "crf_folk.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"Enregistré : {out_path}")


def run_classical(hand: str, alphas: tuple[float, ...]):
    from benchmark.tune_solver_classtab import classtab_pieces
    from benchmark.tune_solver_classical import load as load_real

    t0 = time.time()
    train = classtab_pieces("train", 400, hand=hand)
    dev = classtab_pieces("dev", None, hand=hand)
    test = classtab_pieces("test", None, hand=hand)
    real_dir = os.path.join(PROJECT_DIR, "classicalGuitarAudioPdf")
    real = load_real(real_dir, "position" if hand == "position" else True) if os.path.isdir(real_dir) else {}

    # Les caches classtab existants ont 9 features de transition (sans dt/sustain)
    kt = train[0]["T"][0].shape[-1]
    t_keys = T_KEYS[:kt]

    cur = ({**CLASSICAL_POSITION_STATIC_WEIGHTS, **CLASSICAL_POSITION_TRANSITION_WEIGHTS}
           if hand == "position" else {**CLASSICAL_STATIC_WEIGHTS, **CLASSICAL_TRANSITION_WEIGHTS})

    def real_avg(w):
        if not real:
            return {}, float("nan")
        per = {n: round(eval_pieces([d], w, S_KEYS, t_keys), 4) for n, d in real.items()}
        tot = sum(d["n_ref"] for d in real.values())
        avg = sum(per[n] * real[n]["n_ref"] for n in real) / max(1.0, tot)
        return per, round(avg, 4)

    print(f"[classical/{hand}] Données prêtes ({len(train)} train, {len(dev)} dev, {len(test)} test) en {time.time() - t0:.1f}s")
    cur_r_per, cur_r_avg = real_avg(cur)
    print(f"  Actuel : dev={eval_pieces(dev, cur, S_KEYS, t_keys):.4f} | test={eval_pieces(test, cur, S_KEYS, t_keys):.4f} "
          f"| réels={cur_r_avg:.4f} {cur_r_per}")

    best_alpha, best_dev, best_w = alphas[0], -1.0, None
    cv_scores = {}
    packed_train = [(_pack_piece(d, False), _pack_piece(d, True)) for d in train]
    w_prev = None
    for a in sorted(alphas, reverse=True):
        w = fit_crf(train, S_KEYS, t_keys, alpha_l2=a, init_weights=w_prev, packed_pairs=packed_train)
        w_prev = w
        sc = eval_pieces(dev, w, S_KEYS, t_keys)
        cv_scores[str(a)] = round(sc, 4)
        print(f"  CRF alpha={a:<8g} → dev={sc:.4f}", flush=True)
        if sc > best_dev:
            best_dev, best_alpha, best_w = sc, a, w

    crf_r_per, crf_r_avg = real_avg(best_w)
    res = {
        "hand": hand,
        "best_alpha": best_alpha,
        "cv_dev": cv_scores,
        "current": {
            "train": round(eval_pieces(train, cur, S_KEYS, t_keys), 4),
            "dev": round(eval_pieces(dev, cur, S_KEYS, t_keys), 4),
            "test": round(eval_pieces(test, cur, S_KEYS, t_keys), 4),
            "real_per_piece": cur_r_per,
            "real_per_note": cur_r_avg,
        },
        "crf": {
            "train": round(eval_pieces(train, best_w, S_KEYS, t_keys), 4),
            "dev": round(eval_pieces(dev, best_w, S_KEYS, t_keys), 4),
            "test": round(eval_pieces(test, best_w, S_KEYS, t_keys), 4),
            "real_per_piece": crf_r_per,
            "real_per_note": crf_r_avg,
        },
        "weights": best_w,
    }
    print(f"  CRF (alpha={best_alpha}) : dev={res['crf']['dev']:.4f} | test={res['crf']['test']:.4f} "
          f"| réels={crf_r_avg:.4f} {crf_r_per}")
    print("  Poids CRF :", best_w)
    out_path = os.path.join(RESULTS_DIR, f"crf_classical_{hand}.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"Enregistré : {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Apprentissage CRF linéaire des poids du solveur")
    ap.add_argument("--profile", choices=["folk", "classical"], required=True)
    ap.add_argument("--hand", choices=["hand", "position"], default="hand")
    ap.add_argument("--alphas", default="1e-4,1e-3,1e-2,5e-2,1e-1")
    args = ap.parse_args()
    alphas = tuple(float(x) for x in args.alphas.split(","))
    if args.profile == "folk":
        run_folk(alphas)
    else:
        run_classical(args.hand, alphas)


if __name__ == "__main__":
    main()
