"""
Évaluation de la détection des temps / mesures sur GAPS test (guitare classique).

Référence : `data/gaps/syncpoints/<id>.json` = instant de chaque début de mesure dans
l'enregistrement ; les temps sont répartis régulièrement dans chaque mesure selon la signature.

  .venv/bin/python -m benchmark.beats                       # librosa (pipeline actuel)
  .venv/bin/python -m benchmark.beats --pred preds.json     # + prédictions externes
     preds.json = {id: {"beats": [...], "downbeats": [...]}}
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import mir_eval

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)
GAPS_DIR = os.path.join(PROJECT_DIR, "data", "gaps")


def beats_per_bar(timesig: str) -> int | None:
    try:
        num, den = (int(x) for x in timesig.split("/"))
    except ValueError:
        return None
    if den == 8 and num in (6, 9, 12):
        return num // 3  # mesures composées : temps = noire pointée
    if den in (2, 4):
        return num
    return None


def reference(row: dict) -> tuple[np.ndarray, np.ndarray | None]:
    with open(os.path.join(GAPS_DIR, "syncpoints", f"{row['id']}.json"), encoding="utf-8") as f:
        sp = json.load(f)
    # [mesure, temps] = début de mesure ; [mesure, temps, tick] = point intermédiaire (ignoré)
    downbeats = {}
    for entry in sp:
        if len(entry) == 2 and entry[1] > 0:
            downbeats.setdefault(int(entry[0]), float(entry[1]))
    db = np.array(sorted(downbeats.values()))
    bpb = beats_per_bar(row["timesig"])
    if bpb is None or len(db) < 2:
        return db, None
    beats = [t0 + (t1 - t0) * k / bpb for t0, t1 in zip(db[:-1], db[1:]) for k in range(bpb)]
    return db, np.array(beats + [db[-1]])


def scores(ref_db, ref_b, est_b, est_db) -> dict:
    out = {}
    if ref_b is not None and len(est_b):
        out["beat_f1"] = mir_eval.beat.f_measure(ref_b, np.asarray(est_b))
        # AMLt : juste « à un niveau métrique près » (double/moitié du tempo acceptés)
        out["beat_amlt"] = mir_eval.beat.continuity(ref_b, np.asarray(est_b))[3]
    if est_db is not None and len(est_db):
        out["downbeat_f1"] = mir_eval.beat.f_measure(ref_db, np.asarray(est_db))
    return out


def librosa_beats(audio_path: str) -> dict:
    from transcription_worker import analyze_harmony

    h = analyze_harmony(audio_path, None)
    beats = h["beat_times"]
    return {"beats": beats, "downbeats": beats[::4]}  # pas de mesures : hypothèse 4 temps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", default=[], help="name=preds.json")
    ap.add_argument("--no-librosa", action="store_true")
    args = ap.parse_args()

    with open(os.path.join(GAPS_DIR, "gaps_metadata_with_splits.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]

    systems = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            systems[name] = json.load(f)
    if not args.no_librosa:
        systems["librosa"] = {
            r["id"]: librosa_beats(os.path.join(GAPS_DIR, r["audio_path"])) for r in rows
        }

    print(f"{'système':<10} {'F1 temps':>9} {'AMLt':>6} {'F1 mesures':>11}  (moyenne sur {len(rows)} morceaux)")
    for name, preds in systems.items():
        per = []
        for r in rows:
            ref_db, ref_b = reference(r)
            p = preds.get(r["id"])
            if p:
                per.append(scores(ref_db, ref_b, p["beats"], p.get("downbeats")))
        mean = {k: float(np.mean([d[k] for d in per if k in d])) for k in ("beat_f1", "beat_amlt", "downbeat_f1")}
        print(f"{name:<10} {mean['beat_f1']:>9.3f} {mean['beat_amlt']:>6.3f} {mean['downbeat_f1']:>11.3f}")


if __name__ == "__main__":
    main()
