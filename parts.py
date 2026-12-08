"""
Partie solo / partie accompagnement : tri des notes transcrites quand deux guitares jouent ensemble
(rythmique + solo), à partir de la seule liste de notes (aucun audio).

`note_features(notes)` décrit chaque note par son contexte (hauteur, durée, place dans l'accord,
voisinage mélodique, densité…). Un classifieur (benchmark/duo.py) prédit la probabilité qu'une
note appartienne au solo ; `split_parts` coupe la liste en deux parties.
"""
import functools
import os

import numpy as np

from midi_parser import Note

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "parts_classifier.joblib")
NPZ_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "parts_classifier.npz")
PARTS = ("all", "solo", "comp")

CHORD_WINDOW = 0.05     # notes attaquées ensemble (même fenêtre que arrangement.CHORD_WINDOW_SEC)
CONTEXT_SEC = 1.0       # voisinage pour la hauteur moyenne et la densité
MELODY_SEC = 0.6        # recherche de la note précédente / suivante d'une ligne mélodique

FEATURE_NAMES = (
    "pitch", "duration", "velocity", "group_size", "rank_top", "rank_bottom", "is_top", "is_bottom",
    "pitch_minus_local_mean", "local_pitch_pct", "local_density", "prev_interval", "next_interval",
    "gap_prev", "gap_next", "n_sounding", "pitch_minus_group_mean", "local_pitch_range",
)


def note_features(notes: list[Note]) -> np.ndarray:
    """Matrice (n_notes, len(FEATURE_NAMES)) dans l'ordre de `notes`."""
    n = len(notes)
    out = np.zeros((n, len(FEATURE_NAMES)), np.float32)
    if not n:
        return out
    start = np.array([x.start for x in notes])
    end = np.array([x.end for x in notes])
    pitch = np.array([x.pitch for x in notes], np.float32)
    vel = np.array([x.velocity for x in notes], np.float32)
    order = np.argsort(start, kind="stable")
    s_sorted = start[order]
    onsets = np.unique(np.round(start, 2))
    for i in range(n):
        s, p = start[i], pitch[i]
        lo, hi = np.searchsorted(s_sorted, [s - CHORD_WINDOW, s + CHORD_WINDOW])
        group = pitch[order[lo:hi]]
        lo_c, hi_c = np.searchsorted(s_sorted, [s - CONTEXT_SEC, s + CONTEXT_SEC])
        ctx = pitch[order[lo_c:hi_c]]
        lo_m, hi_m = np.searchsorted(s_sorted, [s - MELODY_SEC, s - CHORD_WINDOW])
        prev = pitch[order[lo_m:hi_m]]
        lo_n, hi_n = np.searchsorted(s_sorted, [s + CHORD_WINDOW, s + MELODY_SEC])
        nxt = pitch[order[lo_n:hi_n]]
        before = s_sorted[s_sorted < s - CHORD_WINDOW]
        after = s_sorted[s_sorted > s + CHORD_WINDOW]
        n_onsets = np.count_nonzero(np.abs(onsets - s) <= CONTEXT_SEC)
        out[i] = (
            p, end[i] - s, vel[i], len(group),
            np.count_nonzero(group > p), np.count_nonzero(group < p),
            float(p >= group.max()), float(p <= group.min()),
            p - ctx.mean(), np.mean(ctx <= p), n_onsets / (2 * CONTEXT_SEC),
            np.abs(prev - p).min() if len(prev) else 24.0,
            np.abs(nxt - p).min() if len(nxt) else 24.0,
            min(s - before[-1], 2.0) if len(before) else 2.0,
            min(after[0] - s, 2.0) if len(after) else 2.0,
            np.count_nonzero((start < s - CHORD_WINDOW) & (end > s)),
            p - group.mean(), ctx.max() - ctx.min(),
        )
    return out


class _NumpyGBDT:
    """Évaluateur NumPy pur d'un HistGradientBoostingClassifier binaire (sans pickle ni sklearn)."""

    def __init__(self, data: dict[str, np.ndarray]):
        self.baseline = float(data["baseline"].ravel()[0])
        self.tree_offsets = data["tree_offsets"]
        self.feature_idx = data["feature_idx"]
        self.threshold = data["threshold"]
        self.missing_left = data["missing_left"]
        self.left = data["left"]
        self.right = data["right"]
        self.is_leaf = data["is_leaf"]
        self.value = data["value"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=np.float64)
        n = len(x)
        raw = np.full(n, self.baseline, dtype=np.float64)
        if not n:
            return np.zeros((0, 2), dtype=np.float64)
        rows = np.arange(n)
        for off in self.tree_offsets:
            idx = np.full(n, int(off), dtype=np.int64)
            while True:
                active = ~self.is_leaf[idx]
                if not np.any(active):
                    break
                act_rows = rows[active]
                act_idx = idx[active]
                vals = x[act_rows, self.feature_idx[act_idx]]
                go_left = np.where(
                    np.isnan(vals),
                    self.missing_left[act_idx],
                    vals <= self.threshold[act_idx],
                )
                idx[active] = np.where(go_left, off + self.left[act_idx], off + self.right[act_idx])
            raw += self.value[idx]
        p1 = 1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))
        return np.column_stack([1.0 - p1, p1])


def export_npz(joblib_path: str = MODEL_PATH, npz_path: str = NPZ_MODEL_PATH) -> str:
    """Exporte le modèle scikit-learn (.joblib) en archive NumPy portable (.npz, sans pickle)."""
    import joblib

    model = joblib.load(joblib_path)["model"]
    offsets, feat, thresh, miss_l, left, right, leaf, val = [], [], [], [], [], [], [], []
    cur = 0
    for pred_row in model._predictors:
        nodes = pred_row[0].nodes
        offsets.append(cur)
        feat.append(nodes["feature_idx"].astype(np.int32))
        thresh.append(nodes["num_threshold"].astype(np.float64))
        miss_l.append(nodes["missing_go_to_left"].astype(bool))
        left.append(nodes["left"].astype(np.int32))
        right.append(nodes["right"].astype(np.int32))
        leaf.append(nodes["is_leaf"].astype(bool))
        val.append(nodes["value"].astype(np.float64))
        cur += len(nodes)
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    np.savez_compressed(
        npz_path,
        baseline=np.asarray(model._baseline_prediction, dtype=np.float64),
        tree_offsets=np.asarray(offsets, dtype=np.int32),
        feature_idx=np.concatenate(feat),
        threshold=np.concatenate(thresh),
        missing_left=np.concatenate(miss_l),
        left=np.concatenate(left),
        right=np.concatenate(right),
        is_leaf=np.concatenate(leaf),
        value=np.concatenate(val),
    )
    return npz_path


@functools.lru_cache(maxsize=1)
def load_model():
    """Classifieur entraîné par `benchmark/duo.py --save` : préfère .npz (NumPy pur), repli .joblib."""
    if os.path.exists(NPZ_MODEL_PATH):
        with np.load(NPZ_MODEL_PATH, allow_pickle=False) as z:
            return _NumpyGBDT({k: z[k] for k in z.files})
    import joblib

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Modèle de tri solo / accompagnement absent : {MODEL_PATH}")
    return joblib.load(MODEL_PATH)["model"]


def solo_probabilities(notes: list[Note]) -> np.ndarray:
    if not notes:
        return np.zeros(0)
    return load_model().predict_proba(note_features(notes))[:, 1]


def select_part(notes: list[Note], part: str = "all") -> list[Note]:
    """Garde la partie demandée : "all" (tout), "solo" ou "comp" (accompagnement)."""
    if part not in PARTS:
        raise ValueError(f"Partie inconnue : {part} ({', '.join(PARTS)})")
    if part == "all" or not notes:
        return notes
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    solo, comp = split_parts(ordered, solo_probabilities(ordered))
    return solo if part == "solo" else comp


def split_parts(notes: list[Note], solo_prob: np.ndarray, threshold: float = 0.5) -> tuple[list[Note], list[Note]]:
    """(notes du solo, notes de l'accompagnement) selon la probabilité « solo » de chaque note."""
    solo = [x for x, pr in zip(notes, solo_prob) if pr >= threshold]
    comp = [x for x, pr in zip(notes, solo_prob) if pr < threshold]
    return solo, comp
