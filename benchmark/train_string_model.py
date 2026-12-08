"""
Étape D : entraînement et mesure du modèle « quelle corde ? » (string_model.py).

  .venv/bin/python -m benchmark.train_string_model

1. Caractéristiques de chaque note de GuitarSet (spectre aligné sur la hauteur, mis en cache).
2. Réglage du poids du coût audio dans le solveur SANS toucher aux joueurs de test :
   modèle entraîné sur les joueurs 00-01, poids choisi sur le joueur 02 (vraies notes).
3. Modèle final entraîné sur les joueurs 00-02 → models/string_classifier.pt.
4. Mesure sur les joueurs 03-05 (jamais vus) : part des notes placées exactement comme le
   guitariste (corde + case), solveur seul / son seul / solveur + son.

Le poids retenu est à reporter dans string_model.STRING_COST_WEIGHT.
"""
import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

import string_model as sm  # noqa: E402
from arrangement import group_notes  # noqa: E402
from benchmark.datasets import load_guitarset  # noqa: E402
from benchmark import tune_solver as ts  # noqa: E402
from constraints import generate_valid_voicings  # noqa: E402
from cost_model import STATIC_WEIGHTS, TRANSITION_WEIGHTS  # noqa: E402
from fretboard import Fretboard  # noqa: E402
from midi_parser import Note  # noqa: E402

CACHE_PATH = os.path.join(PROJECT_DIR, "data", "cache", "string_feats_v2_tuned.pkl")
RESULTS_PATH = os.path.join(PROJECT_DIR, "benchmark", "results", "string_model.json")
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


# --- 1. Caractéristiques --------------------------------------------------------------------

def _track_features(track):
    cqt = sm.compute_cqt_db(track.audio_path)
    keys, feats, strings, pitches = [], [], [], []
    for n in track.notes:
        f = sm.note_features(cqt, n.start, n.pitch)
        if f is None:
            continue
        keys.append((n.start, n.pitch))
        feats.append(f)
        strings.append(n.string)
        pitches.append(n.pitch)
    return {"id": track.track_id, "player": int(track.track_id[:2]), "keys": keys,
            "X": np.array(feats, np.float32).reshape(-1, *sm.FEATURE_SHAPE),
            "y": np.array(strings), "pitch": np.array(pitches)}


def load_features() -> list[dict]:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)
    tracks = load_guitarset("all", "full")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        data = list(ex.map(_track_features, tracks, chunksize=4))
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(data, f)
    return data


# --- 2. Entraînement ------------------------------------------------------------------------

def train(data: list[dict], players: set[int], epochs: int = 25, seed: int = 0):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    sel = [d for d in data if d["player"] in players and len(d["y"])]
    X = np.concatenate([d["X"] for d in sel])
    y = np.concatenate([d["y"] for d in sel])
    p = np.concatenate([d["pitch"] for d in sel])
    mask = np.stack([sm.playable_strings(int(q)) for q in p])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = sm.build_network()
    net.mu.copy_(torch.from_numpy(X.mean(0)))
    net.sd.copy_(torch.from_numpy(X.std(0) + 1e-3))
    net.to(dev)
    xt, pt = torch.from_numpy(X).to(dev), torch.from_numpy(p).long().to(dev)
    mt, yt = torch.from_numpy(mask).to(dev), torch.from_numpy(y).long().to(dev)
    noise = 0.1 * net.sd
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(yt), device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            x = xt[b] + noise * torch.randn_like(xt[b])  # bruit : robustesse aux enregistrements
            loss = F.cross_entropy(net(x, pt[b], mt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net.cpu()


def predict_tracks(net, data: list[dict], players: set[int]) -> dict[str, dict]:
    """{id: {(début, hauteur): probabilités}} pour les morceaux des joueurs donnés."""
    import torch

    out = {}
    for d in data:
        if d["player"] not in players or not len(d["y"]):
            continue
        mask = np.stack([sm.playable_strings(int(q)) for q in d["pitch"]])
        with torch.no_grad():
            pr = net(torch.from_numpy(d["X"]), torch.from_numpy(d["pitch"]).long(),
                     torch.from_numpy(mask)).softmax(1).numpy()
        out[d["id"]] = {k: tuple(map(float, row)) for k, row in zip(d["keys"], pr)}
    return out


# --- 3. Solveur + son, sur les vraies notes -------------------------------------------------

def audio_costs(track, fb: Fretboard, probs: dict) -> list[np.ndarray]:
    """Coût audio (poids 1) de chaque candidat, étapes alignées sur tune_solver.prepare_track."""
    notes = [Note(n.start, n.end, n.pitch) for n in track.notes]
    out = []
    for g in group_notes(notes):
        pitches = sorted({n.pitch for n in g})
        cands = generate_valid_voicings(pitches, fb, difficulty="hard")
        if not cands:
            continue
        pr = {n.pitch: probs[(n.start, n.pitch)] for n in g if (n.start, n.pitch) in probs}
        out.append(np.array([sm.string_cost(v, pr, fb.tuning, weight=1.0) for v in cands], np.float32))
    return out


def solver_accuracy(solver_data, costs, lam: float) -> float:
    ws = np.array([STATIC_WEIGHTS[k] for k in ts.S_KEYS], np.float32)
    wt = np.array([TRANSITION_WEIGHTS[k] for k in ts.T_KEYS], np.float32)
    accs = []
    for d in solver_data:
        a = costs.get(d["id"])
        if a is None or len(a) != len(d["S"]):
            continue
        dd = dict(d, S=[s for s in d["S"]])
        # Le coût audio s'ajoute au coût statique : on l'injecte via une colonne de plus
        dd["S"] = [np.column_stack([s, ai]) for s, ai in zip(d["S"], a)]
        accs.append(ts.viterbi_accuracy(dd, np.append(ws, lam), wt))
    return float(np.mean(accs))


def audio_only_accuracy(data, probs_by_track, players) -> float:
    ok = tot = 0
    for d in data:
        if d["player"] not in players:
            continue
        pr = probs_by_track.get(d["id"], {})
        for k, s in zip(d["keys"], d["y"]):
            if k in pr:
                ok += int(np.argmax(pr[k]) == s)
                tot += 1
    return ok / max(1, tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    t0 = time.time()
    data = load_features()
    print(f"{sum(len(d['y']) for d in data)} notes, {len(data)} morceaux ({time.time() - t0:.0f}s)")

    from benchmark.train_crf import prepare_guitarset_v2

    fb = Fretboard()
    tracks = {t.track_id: t for t in load_guitarset("all", "full")}
    dev_solver = prepare_guitarset_v2("dev", "full")
    test_solver = prepare_guitarset_v2("test", "full")

    # Réglage du poids : modèle 00-01 → joueur 02
    net = train(data, {0, 1}, args.epochs)
    probs = predict_tracks(net, data, {2})
    costs = {i: audio_costs(tracks[i], fb, p) for i, p in probs.items()}
    p2 = [d for d in dev_solver if d["id"].startswith("02_")]
    tuning = {lam: solver_accuracy(p2, costs, lam) for lam in LAMBDAS}
    # Plus petit poids à moins de 0,5 point du meilleur : prudence hors de GuitarSet (nylon),
    # où le modèle est moins sûr ; le confort de la main garde alors plus d'influence.
    top = max(tuning.values())
    best = min(lam for lam, acc in tuning.items() if acc >= top - 0.005)
    print("Réglage (joueur 02) :", {k: round(v, 4) for k, v in tuning.items()}, "→ poids", best)

    # Modèle final 00-02 → mesure sur 03-05
    net = train(data, {0, 1, 2}, args.epochs)
    os.makedirs(os.path.dirname(sm.MODEL_PATH), exist_ok=True)
    import torch
    torch.save(net.state_dict(), sm.MODEL_PATH)
    sm.export_npz(sm.MODEL_PATH, sm.NPZ_MODEL_PATH)
    probs = predict_tracks(net, data, {3, 4, 5})
    costs = {i: audio_costs(tracks[i], fb, p) for i, p in probs.items()}
    res = {
        "solver_only": solver_accuracy(test_solver, costs, 0.0),
        "audio_only_per_note": audio_only_accuracy(data, probs, {3, 4, 5}),
        "solver_plus_audio": solver_accuracy(test_solver, costs, best),
    }
    for kind in ("solo", "comp"):
        sub = [d for d in test_solver if d["kind"] == kind]
        res[f"{kind}_solver_only"] = solver_accuracy(sub, costs, 0.0)
        res[f"{kind}_solver_plus_audio"] = solver_accuracy(sub, costs, best)
    print("Test (joueurs 03-05, vraies notes) :", {k: round(v, 4) for k, v in res.items()})
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"weight": best, "tuning_player02": tuning, "test": res, "epochs": args.epochs}, f, indent=1)
    print(f"Modèle : {sm.MODEL_PATH} · résultats : {RESULTS_PATH} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
