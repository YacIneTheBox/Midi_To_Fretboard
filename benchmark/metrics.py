"""
Métriques de transcription.

- note_f1        : F1 note par note (onset à ±50 ms, hauteur exacte), standard MIREX via mir_eval.
- note_off_f1    : idem + fin de note correcte (offset à ±20 % de la durée ou 50 ms).
- chroma_f1      : comme note_f1 mais en ignorant l'octave (diagnostique les erreurs d'octave).
- string_acc     : parmi les notes justes, part jouée sur la bonne corde (qualité du solveur).
- tab_f1         : F1 sur (onset, hauteur, corde) : la tablature finale est-elle celle du guitariste ?
"""
from dataclasses import dataclass

import numpy as np
import mir_eval

ONSET_TOL = 0.05


@dataclass(frozen=True)
class EstNote:
    start: float
    end: float | None
    pitch: int
    string: int | None = None


def _to_mir(notes, default_dur: float = 0.1):
    if not notes:
        return np.zeros((0, 2)), np.zeros(0)
    intervals = np.array(
        [[n.start, max(n.start + 0.01, n.end if n.end is not None else n.start + default_dur)]
         for n in notes]
    )
    pitches = mir_eval.util.midi_to_hz(np.array([n.pitch for n in notes], dtype=float))
    return intervals, pitches


def _greedy_match(ref, est, key) -> list[tuple[int, int]]:
    """Appariement glouton par onset le plus proche, à clé égale (hauteur, chroma…)."""
    used = set()
    pairs = []
    est_sorted = sorted(range(len(est)), key=lambda j: est[j].start)
    for i, r in enumerate(ref):
        best_j, best_dt = None, ONSET_TOL + 1e-9
        for j in est_sorted:
            dt = est[j].start - r.start
            if dt < -ONSET_TOL:
                continue
            if dt > ONSET_TOL:
                break
            if j in used or key(est[j]) != key(r):
                continue
            if abs(dt) < best_dt:
                best_j, best_dt = j, abs(dt)
        if best_j is not None:
            used.add(best_j)
            pairs.append((i, best_j))
    return pairs


def _prf(n_match: int, n_ref: int, n_est: int) -> tuple[float, float, float]:
    p = n_match / n_est if n_est else 0.0
    r = n_match / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(ref_notes, est_notes, has_offsets: bool = True) -> dict:
    ref_i, ref_p = _to_mir(ref_notes)
    est_i, est_p = _to_mir(est_notes)

    out = {"n_ref": len(ref_notes), "n_est": len(est_notes)}
    if len(ref_notes) and len(est_notes):
        p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_i, ref_p, est_i, est_p, onset_tolerance=ONSET_TOL, offset_ratio=None
        )
        out.update(note_p=p, note_r=r, note_f1=f)
        if has_offsets:
            p2, r2, f2, _ = mir_eval.transcription.precision_recall_f1_overlap(
                ref_i, ref_p, est_i, est_p, onset_tolerance=ONSET_TOL
            )
            out.update(note_off_f1=f2)
    else:
        out.update(note_p=0.0, note_r=0.0, note_f1=0.0)
        if has_offsets:
            out.update(note_off_f1=0.0)

    chroma_pairs = _greedy_match(ref_notes, est_notes, key=lambda n: n.pitch % 12)
    out["chroma_f1"] = _prf(len(chroma_pairs), len(ref_notes), len(est_notes))[2]

    if any(getattr(n, "string", None) is not None for n in est_notes) and any(
        n.string is not None for n in ref_notes
    ):
        pitch_pairs = _greedy_match(ref_notes, est_notes, key=lambda n: n.pitch)
        same_string = sum(1 for i, j in pitch_pairs if ref_notes[i].string == est_notes[j].string)
        out["string_acc"] = same_string / len(pitch_pairs) if pitch_pairs else 0.0
        tab_pairs = _greedy_match(ref_notes, est_notes, key=lambda n: (n.pitch, n.string))
        out["tab_f1"] = _prf(len(tab_pairs), len(ref_notes), len(est_notes))[2]
    return out


def aggregate(per_track: list[dict]) -> dict:
    """Moyenne par morceau de chaque métrique numérique."""
    keys = sorted({k for d in per_track for k, v in d.items() if isinstance(v, (int, float))})
    return {
        k: round(float(np.mean([d[k] for d in per_track if k in d])), 4)
        for k in keys
        if any(k in d for d in per_track)
    }
