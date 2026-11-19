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


@functools.lru_cache(maxsize=1)
def load_model():
    """Classifieur entraîné par `benchmark/duo.py --save` (scikit-learn, installé avec librosa)."""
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
