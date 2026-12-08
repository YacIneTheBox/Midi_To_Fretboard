"""
Deux guitares en même temps : retrouver la partie solo et la partie accompagnement.

    .venv/bin/python -m benchmark.duo            # mesure
    .venv/bin/python -m benchmark.duo --save     # + modèle du programme (models/parts_classifier.joblib)

Banc de test : GuitarSet contient, pour chaque extrait, une version solo et une version
accompagnement jouées séparément par le même guitariste. On les mixe (data/cache/duo/) : on
obtient un enregistrement « deux guitares » dont on connaît les notes de chaque partie.

Pour chaque mixage : transcription (profil folk) → tri des notes (parts.py) → F1 des notes de la
partie solo contre les vraies notes du solo, idem pour l'accompagnement (hauteur + attaque ±50 ms).
Les classifieurs sont entraînés sur les joueurs 00-02 et mesurés sur les joueurs 03-05.
Résultat : benchmark/results/duo.json.
"""
import json
import os
import pickle
import sys
import time

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from benchmark.datasets import load_guitarset  # noqa: E402
from benchmark.metrics import EstNote, evaluate  # noqa: E402
from parts import note_features  # noqa: E402

MIX_DIR = os.path.join(PROJECT_DIR, "data", "cache", "duo")
RESULTS_PATH = os.path.join(PROJECT_DIR, "benchmark", "results", "duo.json")
MATCH_TOL = 0.05


def pairs(split: str):
    by_base: dict[str, dict] = {}
    for tr in load_guitarset(split, "full"):
        base, kind = tr.track_id.rsplit("_", 1)
        by_base.setdefault(base, {})[kind] = tr
    return [(b, d["solo"], d["comp"]) for b, d in sorted(by_base.items()) if {"solo", "comp"} <= set(d)]


def mix_path(base: str, solo, comp) -> str:
    import soundfile as sf

    path = os.path.join(MIX_DIR, f"{base}.wav")
    if not os.path.exists(path):
        a, sr = sf.read(solo.audio_path, dtype="float32")
        b, sr_b = sf.read(comp.audio_path, dtype="float32")
        assert sr == sr_b
        n = max(len(a), len(b))
        mix = (np.pad(a, (0, n - len(a))) + np.pad(b, (0, n - len(b)))) / 2
        os.makedirs(MIX_DIR, exist_ok=True)
        sf.write(path, mix, sr)
    return path


def label(notes, solo_ref, comp_ref) -> np.ndarray:
    """1 = note du solo, 0 = de l'accompagnement, -1 = fausse note (aucune vraie note proche)."""
    out = np.full(len(notes), -1, np.int8)
    for i, n in enumerate(notes):
        best, best_d = -1, MATCH_TOL
        for lab, ref in ((1, solo_ref), (0, comp_ref)):
            for r in ref:
                d = abs(r.start - n.start)
                if r.pitch == n.pitch and d <= best_d:
                    best, best_d = lab, d
        out[i] = best
    return out


def build(split: str, log) -> list[dict]:
    cache = os.path.join(MIX_DIR, f"duo_{split}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    from audio_transcriber import transcribe_notes

    items = []
    plist = pairs(split)
    for k, (base, solo, comp) in enumerate(plist):
        tr = transcribe_notes(mix_path(base, solo, comp), source="solo", guitar="folk")
        notes = sorted(tr.notes, key=lambda n: (n.start, n.pitch))
        items.append({"base": base, "notes": notes, "X": note_features(notes),
                      "y": label(notes, solo.notes, comp.notes),
                      "solo_ref": solo.notes, "comp_ref": comp.notes})
        if (k + 1) % 20 == 0:
            log(f"  {split} : {k + 1}/{len(plist)} mixages transcrits")
    with open(cache + ".tmp", "wb") as f:
        pickle.dump(items, f)
    os.replace(cache + ".tmp", cache)
    return items


def part_scores(items, predict) -> dict:
    """F1 moyen (par mixage) des parties solo et accompagnement ; `predict(item)` → bool solo par note."""
    solo_f, comp_f = [], []
    for it in items:
        is_solo = predict(it)
        est_s = [EstNote(n.start, n.end, n.pitch) for n, s in zip(it["notes"], is_solo) if s]
        est_c = [EstNote(n.start, n.end, n.pitch) for n, s in zip(it["notes"], is_solo) if not s]
        solo_f.append(evaluate(it["solo_ref"], est_s, has_offsets=False)["note_f1"])
        comp_f.append(evaluate(it["comp_ref"], est_c, has_offsets=False)["note_f1"])
    return {"solo_f1": float(np.mean(solo_f)), "comp_f1": float(np.mean(comp_f)),
            "mean_f1": float(np.mean(solo_f) + np.mean(comp_f)) / 2}


def lead_mode_solo(items) -> float:
    """Mode « lead » existant (mélodie + doubles-cordes, arrangement.py) pris comme partie solo."""
    from arrangement import arrange_notes

    f = []
    for it in items:
        slices = arrange_notes(it["notes"], difficulty="hard", mode="lead")
        est = [EstNote(s.time_sec, None, p) for s in slices for p in s.pitches]
        f.append(evaluate(it["solo_ref"], est, has_offsets=False)["note_f1"])
    return float(np.mean(f))


def save_model(items, log) -> None:
    """Modèle du programme : mêmes réglages, entraîné sur tous les mixages (dev + test)."""
    import joblib
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier

    from parts import FEATURE_NAMES, MODEL_PATH, NPZ_MODEL_PATH, export_npz

    X = np.concatenate([it["X"] for it in items])
    y = np.concatenate([it["y"] for it in items])
    keep = y >= 0
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1).fit(X[keep], y[keep])
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "sklearn": sklearn.__version__,
                 "trained_on": f"{len(items)} mixages GuitarSet solo + accompagnement"}, MODEL_PATH, compress=3)
    export_npz(MODEL_PATH, NPZ_MODEL_PATH)
    log(f"Modèle enregistré : {MODEL_PATH} ({os.path.getsize(MODEL_PATH) // 1024} Ko) + {NPZ_MODEL_PATH} ({os.path.getsize(NPZ_MODEL_PATH) // 1024} Ko)")


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    dev, test = build("dev", log), build("test", log)
    log(f"{len(dev)} mixages dev (joueurs 00-02), {len(test)} mixages test (joueurs 03-05)")
    union = [evaluate(it["solo_ref"] + it["comp_ref"], [EstNote(n.start, n.end, n.pitch) for n in it["notes"]],
                      has_offsets=False)["note_f1"] for it in test]
    lab = np.concatenate([it["y"] for it in test])
    log(f"Transcription du mixage (toutes les notes) : F1 {np.mean(union):.3f} ; notes transcrites : "
        f"{np.mean(lab == 1):.0%} solo, {np.mean(lab == 0):.0%} accompagnement, {np.mean(lab == -1):.0%} fausses")

    Xd = np.concatenate([it["X"] for it in dev])
    yd = np.concatenate([it["y"] for it in dev])
    keep = yd >= 0
    models = {
        "logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xd[keep], yd[keep]),
        "arbres (HGB)": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1).fit(Xd[keep], yd[keep]),
    }
    everything = {"solo_f1": part_scores(test, lambda it: np.ones(len(it["notes"]), bool))["solo_f1"],
                  "comp_f1": part_scores(test, lambda it: np.zeros(len(it["notes"]), bool))["comp_f1"]}
    log(f"{'tout garder (chaque partie)':<34} solo {everything['solo_f1']:.3f} | accompagnement {everything['comp_f1']:.3f}")
    strategies = {
        "note du haut de chaque attaque": lambda it: it["X"][:, 6] > 0,
        "oracle (tri parfait)": lambda it: it["y"] == 1,
    }
    for name, m in models.items():
        strategies[f"appris : {name}"] = (lambda mm: (lambda it: mm.predict_proba(it["X"])[:, 1] >= 0.5))(m)

    report = {"mix_transcription_f1": float(np.mean(union)), "lead_mode_solo_f1": lead_mode_solo(test),
              "keep_everything": everything}
    log(f"{'mode « lead » existant':<34} solo {report['lead_mode_solo_f1']:.3f}")
    for name, fn in strategies.items():
        sc = part_scores(test, fn)
        report[name] = sc
        log(f"{name:<34} solo {sc['solo_f1']:.3f} | accompagnement {sc['comp_f1']:.3f} | moyenne {sc['mean_f1']:.3f}")
    for name, m in models.items():
        Xt = np.concatenate([it["X"] for it in test])
        yt = np.concatenate([it["y"] for it in test])
        k = yt >= 0
        report[f"accuracy {name}"] = float(np.mean(m.predict(Xt[k]) == yt[k]))
        log(f"  {name} : notes bien triées (vraies notes) {report[f'accuracy {name}']:.3f}")
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    log(f"Enregistré : {RESULTS_PATH}")
    if "--save" in sys.argv:
        save_model(dev + test, log)


if __name__ == "__main__":
    main()
