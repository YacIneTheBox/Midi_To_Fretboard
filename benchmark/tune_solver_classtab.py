"""
Réglage du profil classique sur les tablatures de classtab.org (voir benchmark/classtab.py).

    .venv/bin/python -m benchmark.tune_solver_classtab [--train 400] [--rounds 3]

- Entraînement : morceaux « train » (compositeurs jamais vus en dev / test).
- Choix entre poids actuels et poids réglés : partie « dev ».
- Mesure finale, jamais utilisée pour régler :
    * partie « test » de classtab (autres compositeurs) ;
    * les vrais enregistrements de classicalGuitarAudioPdf/ (mp3 + tablature PDF), transcrits ;
    * GuitarSet test (vraies notes, guitare folk) pour voir ce que le profil classique y perd.
Les poids respectent cost_model.WEIGHT_SIGNS. Résultat : benchmark/results/solver_weights_classtab.json
(à reporter dans cost_model.CLASSICAL_*_WEIGHTS).
"""
import argparse
import json
import os
import pickle
import random
import sys
import time

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from benchmark.classtab import load_classtab, split_of  # noqa: E402
from benchmark.tune_solver_classical import (  # noqa: E402
    CACHE_DIR, build, coordinate_descent, guitarset_pieces, load, score,
)
from cost_model import (  # noqa: E402
    CLASSICAL_STATIC_WEIGHTS, CLASSICAL_TRANSITION_WEIGHTS, STATIC_WEIGHTS, TRANSITION_WEIGHTS,
)
from midi_parser import TimeSlice  # noqa: E402

RESULTS_PATH = os.path.join(PROJECT_DIR, "benchmark", "results", "solver_weights_classtab.json")


def classtab_pieces(split: str, n: int | None, seed: int = 0, hand="hand") -> list[dict]:
    """
    Caractéristiques des morceaux d'une partie, échantillon fixe de `n` morceaux.
    `hand` : "hand" (main sur la case la plus basse) ou "position" (cost_model.position_states).
    """
    suffix = "" if hand == "hand" else f"_{hand}"
    path = os.path.join(CACHE_DIR, f"classtab_{split}_{n or 'all'}_{seed}{suffix}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    pieces = [p for p in load_classtab() if split_of(p.composer) == split]
    if n and n < len(pieces):
        pieces = random.Random(seed).sample(pieces, n)
    out = []
    for p in pieces:
        pl = p.pitches_and_labels()
        d = build([TimeSlice(i * 0.3, pitches) for i, (pitches, _) in enumerate(pl)], [lab for _, lab in pl],
                  "position" if hand == "position" else True)
        if len(d["S"]) >= 2:
            d["name"] = p.name
            out.append(d)
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path + ".tmp", "wb") as fh:  # écriture atomique : un arrêt brutal ne laisse pas de cache tronqué
        pickle.dump(out, fh)
    os.replace(path + ".tmp", path)
    return out


def per_note(pieces: dict[str, dict], w: dict) -> tuple[dict, float]:
    """Bonne corde par morceau réel + moyenne pondérée par le nombre de notes calées."""
    per = {n: score([d], w) for n, d in pieces.items()}
    tot = sum(d["n_ref"] for d in pieces.values())
    return per, sum(per[n] * pieces[n]["n_ref"] for n in pieces) / max(1.0, tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=400, help="nombre de morceaux d'entraînement")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--real", default=os.path.join(PROJECT_DIR, "classicalGuitarAudioPdf"))
    ap.add_argument("--hand", choices=["hand", "position"], default="hand",
                    help="modèle de la main : case la plus basse (hand) ou position réelle (position, plus lent)")
    args = ap.parse_args()

    t0 = time.time()
    hand_arg = "position" if args.hand == "position" else True
    train = classtab_pieces("train", args.train, hand=args.hand)
    dev = classtab_pieces("dev", None, hand=args.hand)
    test = classtab_pieces("test", None, hand=args.hand)
    real = load(args.real, hand_arg) if os.path.isdir(args.real) else {}
    gs_test = guitarset_pieces("test", "small", hand_arg)
    print(f"Données : train {len(train)}, dev {len(dev)}, test {len(test)} morceaux classtab, "
          f"{len(real)} enregistrements réels ({time.time() - t0:.0f}s)", flush=True)

    candidates = {
        "actuel (classique)": {**CLASSICAL_STATIC_WEIGHTS, **CLASSICAL_TRANSITION_WEIGHTS},
        "folk": {**STATIC_WEIGHTS, **TRANSITION_WEIGHTS},
    }
    t0 = time.time()
    candidates["réglé classtab"] = coordinate_descent(train, candidates["actuel (classique)"],
                                                      rounds=args.rounds, verbose=True)
    print(f"Réglage : {time.time() - t0:.0f}s", flush=True)

    report = {}
    for name, w in candidates.items():
        per, avg = per_note(real, w) if real else ({}, float("nan"))
        row = {"train": score(train, w), "dev": score(dev, w), "test": score(test, w),
               "real_per_piece": per, "real_per_note": avg, "guitarset_test": score(gs_test, w), "weights": w}
        report[name] = row
        print(f"{name:<20} train {row['train']:.3f} | dev {row['dev']:.3f} | test {row['test']:.3f} | "
              f"réels {avg:.3f} {({k: round(v, 3) for k, v in per.items()})} | GuitarSet {row['guitarset_test']:.3f}",
              flush=True)
    path = RESULTS_PATH if args.hand == "hand" else RESULTS_PATH.replace(".json", f"_{args.hand}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(f"Enregistré : {path}")


if __name__ == "__main__":
    main()
