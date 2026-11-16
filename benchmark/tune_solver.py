"""
Réglage des poids du solveur (cost_model.py) sur les tablatures réelles de GuitarSet.

  .venv/bin/python -m benchmark.tune_solver

Le solveur reçoit les VRAIES notes (pas la transcription) : on mesure uniquement le choix
corde/case. Objectif : part des notes placées exactement comme le guitariste (corde + case),
moyenne par morceau. Réglage sur `dev` (joueurs 00-02), vérification sur `test` (03-05).

Résultat : benchmark/results/solver_weights.json (à reporter dans cost_model.py).
"""
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from arrangement import group_notes  # noqa: E402
from benchmark.datasets import load_guitarset  # noqa: E402
from constraints import generate_valid_voicings  # noqa: E402
from cost_model import (  # noqa: E402
    STATIC_WEIGHTS,
    TRANSITION_WEIGHTS,
    static_features,
    transition_features,
    weight_allowed,
)
from fretboard import Fretboard, FretPosition  # noqa: E402
from midi_parser import Note  # noqa: E402

CACHE_DIR = os.path.join(PROJECT_DIR, "data", "cache")
RESULTS_PATH = os.path.join(PROJECT_DIR, "benchmark", "results", "solver_weights.json")

S_KEYS = list(STATIC_WEIGHTS)
# Caractéristiques supplémentaires dépendant du temps (réglage uniquement pour l'instant)
T_KEYS = list(TRANSITION_WEIGHTS) + ["centroid_fast", "jump_fast"]
FAST_TAU = 0.3  # s : un déplacement compte pleinement s'il doit se faire en moins de ~0,3 s


def prepare_track(track, fb: Fretboard) -> dict | None:
    notes = [Note(n.start, n.end, n.pitch) for n in track.notes]
    ref = {(n.start, n.pitch): FretPosition(n.string, n.fret) for n in track.notes}
    steps = []
    for g in group_notes(notes):
        pitches = sorted({n.pitch for n in g})
        cands = generate_valid_voicings(pitches, fb, difficulty="hard")
        if not cands:
            continue
        ref_pos = {ref[(n.start, n.pitch)] for n in g}
        steps.append((g[0].start, cands, ref_pos))
    if len(steps) < 2:
        return None

    S, T, match, n_ref = [], [], [], []
    prev_t, prev_c = None, None
    for t, cands, ref_pos in steps:
        S.append(np.array([[static_features(v)[k] for k in S_KEYS] for v in cands], np.float32))
        match.append(np.array([len(ref_pos & set(v)) for v in cands], np.float32))
        n_ref.append(len(ref_pos))
        if prev_c is not None:
            decay = math.exp(-max(0.0, t - prev_t) / FAST_TAU)
            tt = np.zeros((len(prev_c), len(cands), len(T_KEYS)), np.float32)
            for i, a in enumerate(prev_c):
                for j, b in enumerate(cands):
                    f = transition_features(a, b)
                    row = [f[k] for k in TRANSITION_WEIGHTS]
                    tt[i, j] = row + [f["centroid"] * decay, f["jump"] * decay]
            T.append(tt)
        prev_t, prev_c = t, cands
    return {"id": track.track_id, "kind": track.meta["kind"], "S": S, "T": T,
            "match": match, "n_ref": float(sum(n_ref))}


def prepare(split: str, subset: str) -> list[dict]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"solver_feats_{split}_{subset}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    fb = Fretboard()
    data = [d for d in (prepare_track(tr, fb) for tr in load_guitarset(split, subset)) if d]
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data


def viterbi_accuracy(d: dict, ws: np.ndarray, wt: np.ndarray) -> float:
    cum = d["S"][0] @ ws
    back = []
    for t in range(1, len(d["S"])):
        tot = cum[:, None] + d["T"][t - 1] @ wt + (d["S"][t] @ ws)[None, :]
        idx = np.argmin(tot, axis=0)
        back.append(idx)
        cum = tot[idx, np.arange(tot.shape[1])]
    j = int(np.argmin(cum))
    matched = d["match"][-1][j]
    for t in range(len(back) - 1, -1, -1):
        j = int(back[t][j])
        matched += d["match"][t][j]
    return float(matched) / d["n_ref"]


def score(data, w: dict, by_kind: bool = False):
    ws = np.array([w[k] for k in S_KEYS], np.float32)
    wt = np.array([w[k] for k in T_KEYS], np.float32)
    accs = [viterbi_accuracy(d, ws, wt) for d in data]
    if not by_kind:
        return float(np.mean(accs))
    out = {"all": float(np.mean(accs))}
    for kind in ("solo", "comp"):
        sel = [a for a, d in zip(accs, data) if d["kind"] == kind]
        if sel:
            out[kind] = float(np.mean(sel))
    return out


def coordinate_descent(data, w0: dict, rounds: int = 3) -> tuple[dict, float]:
    w = dict(w0)
    best = score(data, w)
    print(f"  départ : {best:.4f}")
    for r in range(rounds):
        improved = False
        for k in S_KEYS + T_KEYS:
            cur = w[k]
            cands = {cur * m for m in (0.0, 0.25, 0.5, 0.75, 1.5, 2.0, 3.0)}
            cands |= {s * a for s in (1, -1) for a in (0.05, 0.15, 0.4, 1.0, 2.5)}
            for v in sorted(cands):
                if v == cur or not weight_allowed(k, v):
                    continue
                trial = {**w, k: round(v, 4)}
                sc = score(data, trial)
                if sc > best + 1e-4:
                    best, w, improved = sc, trial, True
            print(f"  tour {r + 1} · {k:<16} = {w[k]:>7.3f}  → {best:.4f}", flush=True)
        if not improved:
            break
    return w, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["small", "full"], default="full")
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    dev = prepare("dev", args.subset)
    test = prepare("test", args.subset)
    print(f"dev={len(dev)} morceaux, test={len(test)} morceaux ({time.time() - t0:.0f}s de préparation)")

    w0 = {**STATIC_WEIGHTS, **TRANSITION_WEIGHTS, "centroid_fast": 0.0, "jump_fast": 0.0}
    before_dev, before_test = score(dev, w0, True), score(test, w0, True)
    print(f"Poids actuels : dev={before_dev}  test={before_test}")

    w, best = coordinate_descent(dev, w0, args.rounds)
    after_test = score(test, w, True)
    print(f"Poids réglés  : dev={score(dev, w, True)}  test={after_test}")

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"weights": w, "before": {"dev": before_dev, "test": before_test},
                   "after": {"dev": best, "test": after_test}, "subset": args.subset}, f, indent=1)
    print(f"Enregistré : {RESULTS_PATH}")


if __name__ == "__main__":
    main()
