"""
Réglage du solveur sur de vrais morceaux de guitare classique (mp3 + tablature PDF).

  .venv/bin/python -m benchmark.tune_solver_classical [classicalGuitarAudioPdf]

Pour chaque morceau : transcription → arrangement Expert → candidats ; la tablature PDF, calée
sur l'audio (tab_pdf_eval.align), donne la vraie corde d'une partie des notes.

Compare deux modèles de la main :
  - « ancien » : un voicing tout à vide place la main en case 0 ;
  - « main »   : la main reste en place pendant les cordes à vide (cost_model.hand_states).
Réglage des poids en « un morceau mis de côté » : chaque morceau est mesuré avec des poids
réglés sur les autres (chiffre honnête), puis réglage final sur tous les morceaux.
Objectif = moitié morceaux classiques, moitié GuitarSet dev (vraies notes) : avec si peu de
morceaux classiques, les poids réglés sur eux seuls se transfèrent mal (sur-apprentissage).

Résultat : benchmark/results/solver_weights_classical.json (à reporter dans cost_model.py).
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from arrangement import arrange_notes, group_notes  # noqa: E402
from benchmark.score_pdf import read_tab  # noqa: E402
from benchmark.tab_pdf_eval import align  # noqa: E402
from constraints import generate_valid_voicings  # noqa: E402
from cost_model import (  # noqa: E402
    STATIC_WEIGHTS, TRANSITION_WEIGHTS, hand_states, hand_transition_allowed, position_states,
    static_features, transition_features, weight_allowed,
)
from fretboard import Fretboard  # noqa: E402

S_KEYS = list(STATIC_WEIGHTS)
T_KEYS = list(TRANSITION_WEIGHTS)
CACHE_DIR = os.path.join(PROJECT_DIR, "data", "cache")
RESULTS_PATH = os.path.join(PROJECT_DIR, "benchmark", "results", "solver_weights_classical.json")


def labelled_slices(folder: str):
    """Tranches arrangées + {hauteur: vraie corde} pour les notes calées sur la tablature."""
    from audio_transcriber import transcribe_notes

    tab = read_tab(glob.glob(os.path.join(folder, "*.pdf"))[0])
    attacks: dict[int, list] = {}
    for t in tab:
        attacks.setdefault(t.order, []).append(t)
    score = [attacks[k] for k in sorted(attacks)]
    tr = transcribe_notes(glob.glob(os.path.join(folder, "*.mp3"))[0], source="solo")
    groups = group_notes(tr.notes)
    al = align([frozenset(n.pitch for n in g) for g in groups], [frozenset(t.pitch for t in a) for a in score])
    truth = {}  # (début de note arrondi, hauteur) → corde
    for g, k in zip(groups, al.score_idx):
        if k is None:
            continue
        ref = {t.pitch: t.string for t in score[k]}
        for n in g:
            if n.pitch in ref:
                truth[(round(n.start, 3), n.pitch)] = ref[n.pitch]
    slices = arrange_notes(tr.notes, difficulty="hard", mode="full")
    by_time = {}
    for (t, p), s in truth.items():
        by_time.setdefault(p, []).append((t, s))
    labels = []
    for sl in slices:
        lab = {}
        for p in sl.pitches:
            near = [s for t, s in by_time.get(p, []) if abs(t - sl.time_sec) < 0.06]
            if near:
                lab[p] = near[0]
        labels.append(lab)
    return slices, labels


def _mode_key(hand_model) -> str:
    return "position" if hand_model == "position" else ("hand" if hand_model else "old")


def build(slices, labels, hand_model: bool | str) -> dict:
    fb = Fretboard()
    cands, labs = [], []
    for s, lab in zip(slices, labels):
        c = generate_valid_voicings(s.pitches, fb, difficulty="hard")
        if c:
            cands.append(c)
            labs.append(lab)
    if hand_model == "position":
        states = position_states(cands)
    else:
        states = hand_states(cands) if hand_model else [[(v, None) for v in c] for c in cands]
    S, T, M, match = [], [], [], []
    for t, st in enumerate(states):
        S.append(np.array([[static_features(v)[k] for k in S_KEYS] for v, _ in st], np.float32))
        match.append(np.array([sum(1 for p in v if labs[t].get(fb.tuning[p.string] + p.fret) == p.string)
                               for v, _ in st], np.float32))
        if t:
            prev = states[t - 1]
            tt = np.zeros((len(prev), len(st), len(T_KEYS)), np.float32)
            mask = np.zeros((len(prev), len(st)), np.float32)
            for i, a in enumerate(prev):
                for j, b in enumerate(st):
                    if hand_model and not hand_transition_allowed(a, b):
                        mask[i, j] = np.inf
                        continue
                    f = transition_features(a[0], b[0], a[1], b[1]) if hand_model else transition_features(a[0], b[0])
                    tt[i, j] = [f[k] for k in T_KEYS]
            T.append(tt)
            M.append(mask)
    return {"S": S, "T": T, "M": M, "match": match, "n_ref": float(sum(len(l) for l in labs))}


def accuracy(d: dict, ws: np.ndarray, wt: np.ndarray) -> float:
    cum = d["S"][0] @ ws
    back = []
    for t in range(1, len(d["S"])):
        tot = cum[:, None] + d["T"][t - 1] @ wt + d["M"][t - 1] + (d["S"][t] @ ws)[None, :]
        idx = np.argmin(tot, axis=0)
        back.append(idx)
        cum = tot[idx, np.arange(tot.shape[1])]
    j = int(np.argmin(cum))
    matched = d["match"][-1][j]
    for t in range(len(back) - 1, -1, -1):
        j = int(back[t][j])
        matched += d["match"][t][j]
    return float(matched) / max(1.0, d["n_ref"])


def score(pieces: list[dict], w: dict, guard: list[dict] | None = None, guard_share: float = 0.5) -> float:
    """Moyenne par morceau ; avec `guard` (GuitarSet), mélange des deux objectifs."""
    ws = np.array([w[k] for k in S_KEYS], np.float32)
    wt = np.array([w[k] for k in T_KEYS], np.float32)
    main = float(np.mean([accuracy(d, ws, wt) for d in pieces]))
    if not guard:
        return main
    return (1 - guard_share) * main + guard_share * float(np.mean([accuracy(d, ws, wt) for d in guard]))


def guitarset_pieces(split: str, subset: str, hand_model: bool) -> list[dict]:
    """GuitarSet, vraies notes : chaque tranche = un groupe de notes, étiquettes = vraies cordes."""
    from benchmark.datasets import load_guitarset
    from midi_parser import Note, TimeSlice

    path = os.path.join(CACHE_DIR, f"classical_guard_{split}_{subset}_{_mode_key(hand_model)}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    out = []
    for tr in load_guitarset(split, subset):
        ref = {(n.start, n.pitch): n.string for n in tr.notes}
        slices, labels = [], []
        for g in group_notes([Note(n.start, n.end, n.pitch) for n in tr.notes]):
            slices.append(TimeSlice(g[0].start, sorted({n.pitch for n in g})))
            labels.append({n.pitch: ref[(n.start, n.pitch)] for n in g})
        d = build(slices, labels, hand_model)
        if len(d["S"]) >= 2:
            out.append(d)
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out


def coordinate_descent(pieces, w0: dict, rounds: int = 3, verbose: bool = False, guard=None) -> dict:
    w, best = dict(w0), score(pieces, w0, guard)
    for _ in range(rounds):
        improved = False
        for k in S_KEYS + T_KEYS:
            cur = w[k]
            cands = {cur * m for m in (0.0, 0.25, 0.5, 0.75, 1.5, 2.0, 3.0)}
            cands |= {sg * a for sg in (1, -1) for a in (0.05, 0.15, 0.4, 1.0, 2.5, 6.0)}
            for v in sorted(cands):
                if v == cur or not weight_allowed(k, v):
                    continue
                trial = {**w, k: round(v, 4)}
                sc = score(pieces, trial, guard)
                if sc > best + 1e-4:
                    best, w, improved = sc, trial, True
            if verbose:
                print(f"    {k:<16} = {w[k]:>8.3f} → {best:.4f}", flush=True)
        if not improved:
            break
    return w


def load(root: str, hand_model: bool) -> dict[str, dict]:
    # seuls les dossiers avec un mp3 ET sa tablature PDF servent à mesurer
    folders = sorted(d for d in glob.glob(os.path.join(root, "*"))
                     if os.path.isdir(d) and glob.glob(os.path.join(d, "*.pdf")) and glob.glob(os.path.join(d, "*.mp3")))
    out = {}
    for f in folders:
        name = os.path.basename(f)
        path = os.path.join(CACHE_DIR, f"classical_{name}_{_mode_key(hand_model)}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                out[name] = pickle.load(fh)
            continue
        slices, labels = labelled_slices(f)
        out[name] = build(slices, labels, hand_model)
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(out[name], fh)
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJECT_DIR, "classicalGuitarAudioPdf")
    w0 = {**STATIC_WEIGHTS, **TRANSITION_WEIGHTS}
    report = {}
    for model in ("old", "hand"):
        t0 = time.time()
        pieces = load(root, model == "hand")
        guard = guitarset_pieces("dev", "small", model == "hand")
        gs_test = guitarset_pieces("test", "small", model == "hand")
        names = list(pieces)
        current = {n: score([pieces[n]], w0) for n in names}
        lopo = {}
        for held in names:
            w = coordinate_descent([pieces[n] for n in names if n != held], w0, guard=guard)
            lopo[held] = score([pieces[held]], w)
        w_all = coordinate_descent(list(pieces.values()), w0, guard=guard)
        print(f"  GuitarSet test (vraies notes) : poids actuels {score(gs_test, w0):.1%}, "
              f"réglés classique+GuitarSet {score(gs_test, w_all):.1%}")
        report[model + "_weights"] = w_all
        print(f"\nModèle « {model} » ({time.time() - t0:.0f}s)")
        print("  poids actuels           :", {n: f"{v:.1%}" for n, v in current.items()},
              f"moyenne {np.mean(list(current.values())):.1%}")
        print("  réglé sans ce morceau   :", {n: f"{v:.1%}" for n, v in lopo.items()},
              f"moyenne {np.mean(list(lopo.values())):.1%}")
        report[model] = {"current": current, "lopo": lopo}
    report["final_weights"] = report["hand_weights"]
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"Enregistré : {RESULTS_PATH}")


if __name__ == "__main__":
    main()
