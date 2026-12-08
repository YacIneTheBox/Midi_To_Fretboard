"""
Étape D : deviner la corde jouée à partir du son.

Une même note peut se jouer à plusieurs endroits du manche (Mi4 : 1re corde à vide, 2e corde
case 5, 3e corde case 9…), mais elle ne sonne pas pareil : les cordes graves jouées haut sur
le manche ont un timbre plus sourd, une corde à vide résonne plus longtemps, etc.

Pour chaque note transcrite, on prend le spectre (CQT) juste après l'attaque, aligné sur la
hauteur de la note (fondamental + 4 octaves d'harmoniques, à 5 instants), et un petit réseau
donne la probabilité de chaque corde. Le solveur de Viterbi l'utilise comme un coût en plus
du confort de la main (`string_cost`), ce qui garde des positions jouables.

Modèle entraîné sur GuitarSet, guitaristes 00-02 seulement (benchmark/train_string_model.py) ;
les guitaristes 03-05 servent à la mesure. GuitarSet = guitare acoustique à cordes métal.

DÉSACTIVÉ PAR DÉFAUT : sur de vrais enregistrements de guitare classique (nylon, tablatures
PDF, benchmark/tab_pdf_eval.py), il fait passer la bonne corde de 61,6 % à 47,7 % ; même
ré-entraîné avec 2 morceaux nylon, il ne bat pas le solveur seul sur le 3e. À activer pour
une guitare folk à cordes métal (GuitarSet : 69 % → 90 %).
"""
import math
import os

import numpy as np

from fretboard import STANDARD_TUNING

PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "string_classifier.pt")
NPZ_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "string_classifier.npz")

SR, HOP, BPO = 22050, 256, 36           # 3 cases de CQT par demi-ton
LOWEST_MIDI = 40                         # Mi2, 6e corde à vide (accordage standard)
N_OCTAVES = 7
SPAN = BPO * 4                           # 4 octaves au-dessus du fondamental
FRAMES = (0, 2, 4, 8, 16)                # trames après l'attaque (~0, 23, 46, 93, 186 ms)
MAX_FRET = 19
N_STRINGS = 6
FEATURE_SHAPE = (len(FRAMES), SPAN + 1)

# Poids du coût « le son préfère une autre corde » dans le solveur.
# Calibré à 1.0 avec les poids CRF (en unités de log-probabilité) : GuitarSet test = 0.9023.
STRING_COST_WEIGHT = 1.0
_PROB_FLOOR = 0.02  # une erreur du modèle ne peut pas imposer une position absurde


def _fmin() -> float:
    import librosa
    return librosa.midi_to_hz(LOWEST_MIDI) / 2 ** (2 / BPO)  # 2 cases sous le Mi grave


def compute_cqt_db(audio_path: str, estimate_tuning: bool = True) -> np.ndarray:
    """
    CQT en dB (bins × trames) de l'enregistrement, mono 22,05 kHz.
    Si `estimate_tuning` est vrai, estime le désaccordage global (par rapport à A4 = 440 Hz,
    modulo 1 demi-ton) et recale la grille CQT dessus.
    """
    import librosa

    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    tuning_bins = 0.0
    if estimate_tuning and y.size:
        # Estimation modulo 1 demi-ton (bpo=12) puis conversion en bins CQT (BPO=36 → ×3)
        tuning_bins = float(librosa.estimate_tuning(y=y, sr=SR, bins_per_octave=12)) * (BPO / 12.0)
    c = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=_fmin(), n_bins=BPO * N_OCTAVES,
                           bins_per_octave=BPO, tuning=tuning_bins))
    return librosa.amplitude_to_db(c, ref=np.max)


def note_features(cqt_db: np.ndarray, start: float, pitch: int) -> np.ndarray | None:
    """Spectre aligné sur la hauteur de la note (relatif au fondamental à l'attaque)."""
    f0 = (pitch - LOWEST_MIDI) * 3 + 2
    if f0 < 1 or f0 + SPAN > cqt_db.shape[0]:
        return None
    t = int(round(start * SR / HOP))
    last = cqt_db.shape[1] - 1
    rows = [cqt_db[f0 - 1:f0 + SPAN, min(last, max(0, t + d))] for d in FRAMES]
    v = np.stack(rows)
    return (v - v[0, 1]).astype(np.float32)


def playable_strings(pitch: int, tuning=STANDARD_TUNING) -> np.ndarray:
    frets = pitch - np.asarray(tuning)
    return (frets >= 0) & (frets <= MAX_FRET)


def build_network():
    import torch.nn as nn
    import torch

    class StringNet(nn.Module):
        """Spectre + hauteur → score par corde (cordes impossibles masquées)."""

        def __init__(self):
            super().__init__()
            self.pitch_emb = nn.Embedding(60, 16)
            n_in = FEATURE_SHAPE[0] * FEATURE_SHAPE[1] + 16
            self.mlp = nn.Sequential(
                nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, N_STRINGS),
            )
            self.register_buffer("mu", torch.zeros(FEATURE_SHAPE))
            self.register_buffer("sd", torch.ones(FEATURE_SHAPE))

        def forward(self, x, pitch, mask):
            x = (x - self.mu) / self.sd
            p = (pitch - LOWEST_MIDI).clamp(0, 59)
            z = self.mlp(torch.cat([x.flatten(1), self.pitch_emb(p)], 1))
            return z.masked_fill(~mask, -1e9)

    return StringNet()


class _NumpyStringNet:
    """Inférence pure NumPy de StringNet (zéro dépendance PyTorch, zéro pickle)."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.mu = weights["mu"].astype(np.float32)
        self.sd = weights["sd"].astype(np.float32)
        self.pitch_emb = weights["pitch_emb"].astype(np.float32)
        self.layers = [
            (weights["w0"].astype(np.float32), weights["b0"].astype(np.float32)),
            (weights["w1"].astype(np.float32), weights["b1"].astype(np.float32)),
            (weights["w2"].astype(np.float32), weights["b2"].astype(np.float32)),
        ]

    def predict_proba(self, x: np.ndarray, pitch: np.ndarray, mask: np.ndarray) -> np.ndarray:
        xn = ((x - self.mu) / self.sd).reshape(len(x), -1)
        p = np.clip(pitch - LOWEST_MIDI, 0, len(self.pitch_emb) - 1)
        h = np.concatenate([xn, self.pitch_emb[p]], axis=1)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(0.0, h)
        z = np.where(mask, h, -1e9)
        z = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=1, keepdims=True)


def export_npz(pt_path: str = MODEL_PATH, npz_path: str = NPZ_MODEL_PATH) -> str:
    """Exporte le modèle PyTorch (.pt) en archive NumPy portable (.npz, sans pickle)."""
    import torch

    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    arrays = {
        "mu": sd["mu"].numpy(),
        "sd": sd["sd"].numpy(),
        "pitch_emb": sd["pitch_emb.weight"].numpy(),
        "w0": sd["mlp.0.weight"].numpy(),
        "b0": sd["mlp.0.bias"].numpy(),
        "w1": sd["mlp.3.weight"].numpy(),
        "b1": sd["mlp.3.bias"].numpy(),
        "w2": sd["mlp.6.weight"].numpy(),
        "b2": sd["mlp.6.bias"].numpy(),
    }
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    return npz_path


_MODEL = None


def load_model():
    """Modèle chargé une fois : préfère le format portable .npz (NumPy pur), repli sur .pt."""
    global _MODEL
    if _MODEL is None:
        if os.path.exists(NPZ_MODEL_PATH):
            with np.load(NPZ_MODEL_PATH, allow_pickle=False) as z:
                _MODEL = _NumpyStringNet({k: z[k] for k in z.files})
            return _MODEL
        if not os.path.exists(MODEL_PATH):
            return None
        try:
            import torch
        except ImportError:
            return None
        net = build_network()
        net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        net.eval()
        _MODEL = net
    return _MODEL


def predict_probs(cqt_db: np.ndarray, notes, model=None) -> list[tuple[float, ...] | None]:
    """Probabilité de chaque corde (0 = Mi grave) pour chaque note ; None si hors de portée."""
    model = model or load_model()
    if model is None:
        return [None] * len(notes)
    feats, idx = [], []
    for i, n in enumerate(notes):
        f = note_features(cqt_db, n.start, n.pitch)
        if f is not None and playable_strings(n.pitch).sum() > 1:
            feats.append(f)
            idx.append(i)
    out: list[tuple[float, ...] | None] = [None] * len(notes)
    if not feats:
        return out
    x_np = np.stack(feats)
    p_np = np.array([notes[i].pitch for i in idx], dtype=np.int64)
    m_np = np.stack([playable_strings(notes[i].pitch) for i in idx])
    if isinstance(model, _NumpyStringNet):
        probs = model.predict_proba(x_np, p_np, m_np)
    else:
        import torch

        with torch.no_grad():
            probs = model(torch.from_numpy(x_np), torch.from_numpy(p_np),
                          torch.from_numpy(m_np)).softmax(1).numpy()
    for k, i in enumerate(idx):
        out[i] = tuple(round(float(p), 4) for p in probs[k])
    return out


def predict_for_audio(audio_path: str, notes) -> list[tuple[float, ...] | None]:
    """Raccourci : CQT de l'enregistrement + prédiction (None partout si pas de modèle)."""
    if load_model() is None or not notes:
        return [None] * len(notes)
    return predict_probs(compute_cqt_db(audio_path), notes)


# --- Utilisation dans le solveur ------------------------------------------------------------

def slice_probs(slices, notes, tolerance: float = 0.12) -> list[dict[int, tuple[float, ...]]]:
    """
    Pour chaque tranche arrangée : {hauteur: probabilités des cordes}, d'après la note
    transcrite de même hauteur la plus proche dans le temps. Une note déplacée d'une octave
    par l'arrangement n'a pas de prédiction (pas de coût audio pour elle).
    """
    by_pitch: dict[int, list[tuple[float, tuple]]] = {}
    for n in notes:
        if getattr(n, "string_probs", None):
            by_pitch.setdefault(n.pitch, []).append((n.start, n.string_probs))
    for lst in by_pitch.values():
        lst.sort()
    out = []
    for s in slices:
        d = {}
        for p in s.pitches:
            cands = by_pitch.get(p)
            if not cands:
                continue
            starts = [c[0] for c in cands]
            j = int(np.searchsorted(starts, s.time_sec))
            best = min((c for c in cands[max(0, j - 1):j + 1]), key=lambda c: abs(c[0] - s.time_sec))
            if abs(best[0] - s.time_sec) <= tolerance:
                d[p] = best[1]
        out.append(d)
    return out


def string_cost(voicing, probs: dict[int, tuple[float, ...]], tuning,
                weight: float = STRING_COST_WEIGHT) -> float:
    """Coût d'un voicing : −log P(corde | son) pour chaque note dont le son a été analysé."""
    if not probs:
        return 0.0
    cost = 0.0
    for pos in voicing:
        pr = probs.get(tuning[pos.string] + pos.fret)
        if pr is not None:
            cost -= math.log(max(pr[pos.string], _PROB_FLOOR))
    return weight * cost


def step_cost_for(slices, notes, tuning, enabled: bool = False):
    """
    Fonction `step_cost_fn(t, voicing)` pour solver.solve_with_details, ou None si l'option est
    désactivée (défaut : nuit sur la guitare classique), si les notes n'ont pas de prédiction
    (MIDI, modèle absent) ou si l'accordage n'est pas le standard sans capodastre.
    """
    if not enabled or tuple(tuning) != tuple(STANDARD_TUNING) or not any(getattr(n, "string_probs", None) for n in notes):
        return None
    per_step = slice_probs(slices, notes)
    return lambda t, v: string_cost(v, per_step[t], tuning)
