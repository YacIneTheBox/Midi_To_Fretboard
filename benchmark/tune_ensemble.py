"""
Analyse « détaillée » : combien gagne-t-on en combinant plusieurs passes de transcription ?

    .venv/bin/python -m benchmark.tune_ensemble [--gs-subset small]

Passes possibles (voir hr_transcriber.ensemble_outputs) : modèle guitar_gaps / guitar_fl,
découpage normal ou décalé de 5 s. Mesure : F1 des notes (hauteur + attaque ±50 ms), moyenne par
morceau, sur GAPS test (guitare classique) et GuitarSet test (folk).

Seuils du post-traitement : réglés en validation croisée à 2 plis sur GAPS test (réglés sur une
moitié des morceaux, mesurés sur l'autre, puis l'inverse) — aucun morceau n'est mesuré avec des
seuils réglés sur lui. Résultat : benchmark/results/ensemble.json.

Conclusion (2026-11-16) : gaps + fl 0.9406 contre 0.9382 pour gaps seul sur GAPS, passes décalées
sans effet ; mais sur les 3 vrais enregistrements classiques, bout en bout, moins de notes et
choix des cordes moins bon (67,2 % contre 68,7 %). Non utilisé dans le programme.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

import hr_transcriber as hr  # noqa: E402
from benchmark.datasets import load_gaps, load_guitarset  # noqa: E402
from benchmark.metrics import EstNote, evaluate  # noqa: E402

RESULTS_PATH = os.path.join(PROJECT_DIR, "benchmark", "results", "ensemble.json")
PASSES = [("guitar_gaps", 0.0), ("guitar_gaps", 5.0), ("guitar_fl", 0.0), ("guitar_fl", 5.0)]
CONFIGS = {
    "gaps": [("guitar_gaps", 0.0)],
    "fl": [("guitar_fl", 0.0)],
    "gaps x2 (décalé)": [("guitar_gaps", 0.0), ("guitar_gaps", 5.0)],
    "gaps + fl": [("guitar_gaps", 0.0), ("guitar_fl", 0.0)],
    "gaps + fl x2": PASSES,
}
GRID = {"onset": (0.2, 0.3, 0.4), "frame": (0.05, 0.1, 0.2), "offset": (0.3,)}


def track_outputs(tracks, log) -> list[dict]:
    out = []
    for i, tr in enumerate(tracks):
        out.append({p: hr.model_outputs(tr.audio_path, p[0], offset_sec=p[1]) for p in PASSES})
        log(f"  sorties {i + 1}/{len(tracks)}")
    return out


def combine(outs: dict, passes, w_fl: float = 1.0) -> dict:
    weights = [w_fl if m == "guitar_fl" else 1.0 for m, _ in passes]
    n = min(len(outs[p]["frame_output"]) for p in passes)
    return {k: sum(w * outs[p][k][:n] for w, p in zip(weights, passes)) / sum(weights) for k in hr._OUTPUT_KEYS}


def f1s(tracks, outs, passes, params, w_fl=1.0) -> list[float]:
    res = []
    for tr, o in zip(tracks, outs):
        notes = hr.outputs_to_notes(combine(o, passes, w_fl), params)
        est = [EstNote(n["start"], n["end"], n["pitch"]) for n in notes]
        res.append(evaluate(tr.notes, est, has_offsets=True)["note_f1"])
    return res


def best_params(tracks, outs, passes, w_fl=1.0) -> dict:
    best, best_p = -1.0, None
    for vals in itertools.product(*GRID.values()):
        p = dict(zip(GRID, vals))
        sc = float(np.mean(f1s(tracks, outs, passes, p, w_fl)))
        if sc > best:
            best, best_p = sc, p
    return best_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gs-subset", default="small")
    args = ap.parse_args()
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    gaps = load_gaps("test")
    gs = load_guitarset("test", args.gs_subset)
    log(f"GAPS test {len(gaps)} morceaux, GuitarSet test {len(gs)} morceaux")
    gaps_out = track_outputs(gaps, log)
    gs_out = track_outputs(gs, log)

    folds = [list(range(0, len(gaps), 2)), list(range(1, len(gaps), 2))]
    report = {}
    for name, passes in CONFIGS.items():
        for w_fl in ((1.0,) if len({m for m, _ in passes}) < 2 else (1.0, 0.5)):
            label = name + (f" (poids fl {w_fl:g})" if w_fl != 1.0 else "")
            default = {**hr.DEFAULT_PARAMS}
            gaps_default = float(np.mean(f1s(gaps, gaps_out, passes, default, w_fl)))
            cv = np.zeros(len(gaps))
            chosen = []
            for k in range(2):
                train_idx, test_idx = folds[k], folds[1 - k]
                p = best_params([gaps[i] for i in train_idx], [gaps_out[i] for i in train_idx], passes, w_fl)
                chosen.append(p)
                cv[test_idx] = f1s([gaps[i] for i in test_idx], [gaps_out[i] for i in test_idx], passes, p, w_fl)
            p_all = best_params(gaps, gaps_out, passes, w_fl)
            gs_default = float(np.mean(f1s(gs, gs_out, passes, default, w_fl)))
            gs_tuned = float(np.mean(f1s(gs, gs_out, passes, p_all, w_fl)))
            report[label] = {"passes": passes, "w_fl": w_fl, "gaps_default": gaps_default,
                             "gaps_cv": float(cv.mean()), "fold_params": chosen, "params": p_all,
                             "gs_default": gs_default, "gs_tuned": gs_tuned}
            log(f"{label:<28} GAPS seuils auteur {gaps_default:.4f} | réglés (CV) {cv.mean():.4f} {chosen} "
                f"| GuitarSet {gs_default:.4f} / {gs_tuned:.4f}")
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    log(f"Enregistré : {RESULTS_PATH}")


if __name__ == "__main__":
    main()
