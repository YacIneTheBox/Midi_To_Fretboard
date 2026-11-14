"""
Réglage des seuils de Basic Pitch sur GuitarSet.

À lancer avec l'environnement de transcription :
  ~/Documents/GuitarJamAi/.venv/bin/python -m benchmark.tune_basic_pitch

1. Inférence du réseau une seule fois par morceau (cache .npz dans data/cache/basic_pitch/).
2. Recherche des seuils sur le split `dev` (joueurs 00-02).
3. Vérification sur le split `test` (joueurs 03-05), jamais utilisé pour choisir.
Résultat : benchmark/results/basic_pitch_params.json (lu par audio_transcriber.py).
"""
import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from benchmark.datasets import load_guitarset  # noqa: E402
from benchmark.metrics import EstNote, evaluate  # noqa: E402
import transcription_worker as tw  # noqa: E402

CACHE_DIR = os.path.join(PROJECT_DIR, "data", "cache", "basic_pitch")
RESULTS_DIR = os.path.join(PROJECT_DIR, "benchmark", "results")
PARAMS_PATH = os.path.join(RESULTS_DIR, "basic_pitch_params.json")

def ensure_model_outputs(tracks) -> None:
    """Inférence une seule fois par morceau ; on ne garde que `note` et `onset` (float16)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    model = None
    for i, tr in enumerate(tracks, 1):
        path = os.path.join(CACHE_DIR, f"{tr.track_id}.npz")
        if os.path.exists(path):
            continue
        from basic_pitch.inference import run_inference

        model = model or tw.load_model()
        out = run_inference(tr.audio_path, model)
        np.savez_compressed(path, note=out["note"].astype(np.float16), onset=out["onset"].astype(np.float16))
        print(f"  inférence {i}/{len(tracks)} {tr.track_id}", flush=True)


def load_model_output(track_id: str) -> dict:
    with np.load(os.path.join(CACHE_DIR, f"{track_id}.npz")) as z:
        note = z["note"].astype(np.float32)
        onset = z["onset"].astype(np.float32)
    # `contour` ne sert qu'à connaître le nombre de trames (pas de pitch bends)
    return {"note": note, "onset": onset, "contour": np.zeros((note.shape[0], 1), np.float32)}


def _score_track(task) -> list[tuple[float, float]]:
    """Évalue toutes les combinaisons de la grille sur UN morceau (mémoire minimale)."""
    track, grid = task
    out = load_model_output(track.track_id)
    scores = []
    for params in grid:
        notes = tw.model_output_to_notes(out, {**tw.DEFAULT_PARAMS, **params})
        m = evaluate(track.notes, [EstNote(n["start"], n["end"], n["pitch"]) for n in notes])
        scores.append((m["note_f1"], m["note_off_f1"]))
    return scores


def grid_search(grid: list[dict], tracks, workers: int):
    with Pool(workers) as pool:
        per_track = pool.map(_score_track, [(t, grid) for t in tracks], chunksize=1)
    arr = np.array(per_track)  # (morceaux, combinaisons, 2)
    means = arr.mean(axis=0)
    results = [(grid[i], float(means[i, 0]), {"note_off_f1": float(means[i, 1])}) for i in range(len(grid))]
    results.sort(key=lambda r: r[1], reverse=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["small", "full"], default="full")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    dev = load_guitarset("dev", args.subset)
    test = load_guitarset("test", args.subset)
    print(f"dev={len(dev)} morceaux, test={len(test)} morceaux")
    print("Inférence Basic Pitch (mise en cache)…")
    ensure_model_outputs(dev + test)

    # Étape 1 : seuils onset / frame
    grid1 = [
        {"onset": o, "frame": f, "min_len_ms": 58.0, "melodia": False}
        for o, f in itertools.product([0.3, 0.4, 0.5, 0.6, 0.7], [0.2, 0.25, 0.3, 0.35, 0.4, 0.5])
    ]
    r1 = grid_search(grid1, dev, args.workers)
    best1 = r1[0][0]
    print(f"Étape 1 : meilleur {best1} F1={r1[0][1]:.4f}")

    # Étape 2 : affinage autour du meilleur + durée minimale + astuce melodia
    o, f = best1["onset"], best1["frame"]
    grid2 = [
        {"onset": round(oo, 3), "frame": round(ff, 3), "min_len_ms": ml, "melodia": mel}
        for oo, ff, ml, mel in itertools.product(
            [o - 0.05, o, o + 0.05], [f - 0.05, f, f + 0.05], [30.0, 45.0, 58.0, 80.0, 110.0], [False, True]
        )
        if 0 < oo < 1 and 0 < ff < 1
    ]
    r2 = grid_search(grid2, dev, args.workers)
    best, dev_f1, dev_extra = r2[0]
    print(f"Étape 2 : meilleur {best} F1 dev={dev_f1:.4f}")

    # Vérification sur le split test : défauts Basic Pitch vs anciens réglages vs réglage
    candidates = {
        "basic_pitch_defaut": {"onset": 0.5, "frame": 0.3, "min_len_ms": 127.7, "melodia": True},
        "ancien_pipeline": {"onset": 0.52, "frame": 0.32, "min_len_ms": 55.0, "melodia": False},
        "regle": best,
    }
    test_scores = {}
    names = list(candidates)
    by_params = {json.dumps(p, sort_keys=True): (p, f1, ex)
                 for p, f1, ex in grid_search(list(candidates.values()), test, args.workers)}
    for name in names:
        params = candidates[name]
        _, f1, extra = by_params[json.dumps(params, sort_keys=True)]
        test_scores[name] = {"params": params, "note_f1": round(f1, 4), **{k: round(v, 4) for k, v in extra.items()}}
        print(f"  test {name:<20} note_f1={f1:.4f}  note_off_f1={extra['note_off_f1']:.4f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(PARAMS_PATH, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "params": best,
                "dev_note_f1": round(dev_f1, 4),
                "dev_note_off_f1": round(dev_extra["note_off_f1"], 4),
                "test": test_scores,
                "subset": args.subset,
                "top10_dev": [{"params": p, "note_f1": round(s, 4)} for p, s, _ in r2[:10]],
            },
            fh,
            indent=1,
        )
    print(f"Paramètres enregistrés : {PARAMS_PATH}")


if __name__ == "__main__":
    main()
