"""
Calage rythmique : instants en secondes → positions musicales (mesure, temps, durée).

La grille vient des temps détectés dans l'enregistrement (elle suit le rubato : un temps
n'a pas une durée fixe). Chaque attaque est calée, temps par temps, sur une subdivision
binaire (1/4 de temps) ou ternaire (1/3 de temps), selon celle qui colle le mieux.

Unité interne : DIVISIONS par noire (12 → représente 1/4 et 1/3 de temps exactement).
Un temps de la grille vaut toujours une noire ; la signature (6/8, 7/8…) fixe la longueur des mesures.
"""
from dataclasses import dataclass

import numpy as np

DIVISIONS = 12  # par temps
SUBDIVISIONS = (4, 3)  # doubles croches ou triolets de croches (temps = noire)


@dataclass
class BeatGrid:
    beats: np.ndarray            # instants des temps (s), croissants ; un temps = une noire
    beats_per_bar: int = 4       # numérateur de la signature
    first_downbeat_index: int = 0  # indice du premier temps fort dans `beats`
    beat_type: int = 4           # dénominateur de la signature (4 = noire, 8 = croche…)
    # Position (en temps) de chaque instant de `beats` ; None = 0, 1, 2… Sert aux points
    # intermédiaires exacts d'un MIDI (changement de tempo au milieu d'un temps).
    positions: np.ndarray | None = None

    def _pos(self) -> np.ndarray:
        return np.arange(len(self.beats), dtype=float) if self.positions is None else self.positions

    @property
    def bar_divs(self) -> int:
        """Longueur d'une mesure en divisions (noire = DIVISIONS)."""
        return self.beats_per_bar * DIVISIONS * 4 // self.beat_type

    def to_dict(self) -> dict:
        d = {"beats": [round(float(t), 4) for t in self.beats], "beats_per_bar": self.beats_per_bar,
             "beat_type": self.beat_type, "first_downbeat_index": self.first_downbeat_index}
        if self.positions is not None:
            d["positions"] = [round(float(p), 6) for p in self.positions]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BeatGrid":
        """Grille renvoyée par l'interface (valeurs non fiables → ValueError)."""
        beats = np.asarray([float(t) for t in d["beats"]], dtype=float)
        num, den = int(d.get("beats_per_bar", 4)), int(d.get("beat_type", 4))
        first = int(d.get("first_downbeat_index", 0))
        if len(beats) < 2 or np.any(np.diff(beats) <= 0) or not np.all(np.isfinite(beats)):
            raise ValueError("grille de temps invalide")
        positions = None
        if d.get("positions") is not None:
            positions = np.asarray([float(p) for p in d["positions"]], dtype=float)
            if len(positions) != len(beats) or np.any(np.diff(positions) <= 0) or not np.all(np.isfinite(positions)):
                raise ValueError("positions de la grille invalides")
        check_time_signature(num, den)
        return cls(beats=beats, beats_per_bar=num, first_downbeat_index=max(0, first), beat_type=den,
                   positions=positions)

    @classmethod
    def build(cls, beats, downbeats=None, default_bpb: int = 4) -> "BeatGrid":
        b = np.asarray(sorted(beats), dtype=float)
        if len(b) < 2:
            b = np.arange(0.0, 2.0, 0.5)  # pas de pulsation : 120 BPM par défaut
        bpb, first = default_bpb, 0
        if downbeats is not None and len(downbeats) >= 2:
            idx = [int(np.argmin(np.abs(b - d))) for d in downbeats]
            gaps = np.diff(idx)
            gaps = gaps[gaps > 0]
            if len(gaps):
                bpb = int(np.bincount(gaps).argmax())
            first = idx[0] % max(1, bpb)
        return cls(beats=b, beats_per_bar=max(1, bpb), first_downbeat_index=first)

    def time_to_beat(self, t: float) -> float:
        """Position fractionnaire (en temps) d'un instant, avec extrapolation aux bords."""
        b, p = self.beats, self._pos()
        if t <= b[0]:
            return p[0] + (t - b[0]) * (p[1] - p[0]) / (b[1] - b[0])
        if t >= b[-1]:
            return p[-1] + (t - b[-1]) * (p[-1] - p[-2]) / (b[-1] - b[-2])
        return float(np.interp(t, b, p))

    @property
    def bpm(self) -> float:
        """Tempo médian en noires/min."""
        return float(60.0 / np.median(np.diff(self.beats) / np.diff(self._pos())))


def check_time_signature(num: int, den: int) -> None:
    if den not in (2, 4, 8, 16) or not 1 <= num <= 32:
        raise ValueError(f"signature non gérée : {num}/{den}")


def parse_time_signature(text: str) -> tuple[int, int]:
    """« 3/4 » → (3, 4)."""
    try:
        num, den = (int(x) for x in str(text).split("/"))
    except ValueError as exc:
        raise ValueError(f"signature invalide : {text!r} (attendu par ex. 4/4)") from exc
    check_time_signature(num, den)
    return num, den


def grid_from_onsets(times: list[float], weights: list[float], bpm: float,
                     time_signature: tuple[int, int] = (4, 4)) -> BeatGrid:
    """
    Grille de temps d'un enregistrement dont on connaît le tempo approximatif (noires/min) :
    suivi des temps (programmation dynamique d'Ellis, librosa) sur les attaques des notes,
    qui suit le rubato autour de ce tempo. Le premier temps fort est la phase de la mesure
    où les attaques pèsent le plus (accords et basses tombent surtout sur les temps forts).
    Fiabilité limitée sur un jeu très libre : voir benchmark/beats.py.
    """
    import librosa

    if not 20 <= bpm <= 300:
        raise ValueError("le tempo doit être entre 20 et 300 BPM")
    num, den = time_signature
    check_time_signature(num, den)
    fps = 100
    t = np.asarray(times, dtype=float)
    w = np.asarray(weights, dtype=float)
    env = np.zeros(int((t.max() if len(t) else 0) * fps) + 2 * fps)
    np.add.at(env, np.round(t * fps).astype(int), w)
    kernel = np.hanning(5)
    env = np.convolve(env, kernel / kernel.sum(), mode="same")
    _, frames = librosa.beat.beat_track(onset_envelope=env, sr=fps, hop_length=1, start_bpm=bpm,
                                        bpm=bpm, tightness=100, trim=False)
    beats = np.asarray(frames, dtype=float) / fps
    if len(beats) < 2:
        beats = np.arange(t.min() if len(t) else 0.0, env.size / fps, 60.0 / bpm)
    # Phase de la mesure (en noires) : seulement pour les mesures à nombre entier de noires
    quarters_per_bar = num * 4 / den
    first = 0
    if quarters_per_bar == int(quarters_per_bar) and quarters_per_bar > 1:
        q = int(quarters_per_bar)
        strength = np.array([env[min(env.size - 1, int(round(b * fps)))] for b in beats])
        first = int(np.argmax([strength[k::q].mean() if len(strength[k::q]) else 0 for k in range(q)]))
    return BeatGrid(beats=beats, beats_per_bar=num, first_downbeat_index=first, beat_type=den)


@dataclass(frozen=True)
class RhythmicEvent:
    index: int           # indice de la tranche d'origine
    start_div: int       # position depuis le premier temps fort, en divisions
    duration_div: int    # jusqu'à l'attaque suivante (au moins une subdivision)


def quantize_onsets(times: list[float], grid: BeatGrid) -> list[int]:
    """Instants → positions entières (divisions), grille binaire ou ternaire choisie par temps."""
    pos = np.array([grid.time_to_beat(t) - grid.first_downbeat_index for t in times])
    if not len(pos):
        return []
    out = np.zeros(len(pos), dtype=int)
    beat_of = np.floor(pos).astype(int)
    for beat in np.unique(beat_of):
        sel = np.where(beat_of == beat)[0]
        frac = pos[sel] - beat
        best = None
        for sub in SUBDIVISIONS:
            snapped = np.round(frac * sub) / sub
            err = float(np.sum((frac - snapped) ** 2))
            # Légère préférence pour le binaire (plus fréquent) à erreur égale
            err *= 1.0 if sub == 4 else 1.15
            if best is None or err < best[0]:
                best = (err, snapped)
        out[sel] = np.round((beat + best[1]) * DIVISIONS).astype(int)
    return out.tolist()


def quantize(times: list[float], grid: BeatGrid, last_duration_sec: float = 1.0,
             durations_sec: list[float | None] | None = None) -> list[RhythmicEvent]:
    """
    Tranches (instants d'attaque) → événements rythmiques sans chevauchement (une voix).
    Sans `durations_sec`, chaque tranche dure jusqu'à la suivante (jeu lié). Avec, une tranche
    qui s'arrête au moins une croche avant la suivante est raccourcie (un silence suit).
    """
    starts = quantize_onsets(times, grid)
    min_div = DIVISIONS // 4
    events: list[RhythmicEvent] = []
    prev = None
    for i, s in enumerate(starts):
        if prev is not None and s <= prev:
            s = prev + min_div  # deux attaques sur la même case : on décale d'une subdivision
        starts[i] = s
        prev = s
    end_last = quantize_onsets([times[-1] + last_duration_sec], grid)[0] if times else 0
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else max(end_last, s + min_div)
        dur = max(min_div, nxt - s)
        d_sec = durations_sec[i] if durations_sec and i < len(durations_sec) else None
        if d_sec:
            end = quantize_onsets([times[i] + d_sec], grid)[0]
            if nxt - end >= DIVISIONS // 2:
                dur = max(min_div, end - s)
        events.append(RhythmicEvent(index=i, start_div=s, duration_div=dur))
    return events


# Valeurs de notes représentables, en divisions (temps = noire = 12)
NOTE_VALUES = [
    # (divisions, type MusicXML, points, triolet)
    (48, "whole", 0, False), (36, "half", 1, False), (24, "half", 0, False),
    (18, "quarter", 1, False), (12, "quarter", 0, False), (9, "eighth", 1, False),
    (8, "quarter", 0, True), (6, "eighth", 0, False), (4, "eighth", 0, True),
    (3, "16th", 0, False), (2, "16th", 0, True), (1, "32nd", 0, True),
]


def split_duration(div: int) -> list[tuple[int, str, int, bool]]:
    """Décompose une durée en valeurs écrivables (liées entre elles)."""
    parts = []
    rest = div
    while rest > 0:
        for v in NOTE_VALUES:
            if v[0] <= rest:
                parts.append(v)
                rest -= v[0]
                break
    return parts
