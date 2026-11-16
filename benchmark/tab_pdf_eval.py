"""
Mesure sur de vrais morceaux de guitare classique : enregistrement mp3 + tablature PDF.

  .venv/bin/python -m benchmark.tab_pdf_eval classicalGuitarAudioPdf

Chaque sous-dossier contient un .mp3 et un .pdf (tablature vectorielle, voir score_pdf.py).

1. L'audio est transcrit et arrangé par le pipeline (niveau Expert, mode complet).
2. La partition est calée sur l'audio par programmation dynamique avec sauts (« JumpDTW ») :
   l'enregistrement peut rejouer des passages (reprises), en sauter, ou contenir des sons
   absents de la partition (bruits, paroles, autre version) → état « hors partition ».
3. Sur les notes calées, de même hauteur dans la partition et dans la transcription, on compare
   la corde choisie à celle de la tablature : solveur seul, solveur + son, son seul.

Les chiffres dépendent de l'alignement : une version différente de la partition donne des
notes « hors partition », exclues de la mesure (la part alignée est affichée).
"""
import glob
import os
import sys
from dataclasses import dataclass

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from arrangement import arrange_notes, group_notes  # noqa: E402
from benchmark.score_pdf import read_tab  # noqa: E402
from constraints import generate_valid_voicings  # noqa: E402
from fretboard import Fretboard  # noqa: E402
from solver import solve_with_details  # noqa: E402
import string_model as sm  # noqa: E402

# Pénalités de l'alignement (coût d'une correspondance : 0 = mêmes notes, 1 = rien en commun)
PEN_OUTSIDE = 0.65   # événement audio absent de la partition
PEN_JUMP = 4.0       # saut ailleurs dans la partition (reprise, début, coupure)
PEN_EXTRA = 0.35     # deux événements audio pour une même attaque écrite
PEN_SKIP = 0.4       # attaque écrite non entendue (par attaque sautée)
MAX_SKIP = 3


@dataclass
class Alignment:
    score_idx: list[int | None]   # attaque de la partition pour chaque événement audio (None = hors partition)
    cost: list[float]


def _match_cost(audio: list[frozenset], score: list[frozenset]) -> np.ndarray:
    c = np.ones((len(audio), len(score)), np.float32)
    for i, a in enumerate(audio):
        for j, s in enumerate(score):
            inter = len(a & s)
            if inter:
                c[i, j] = 1.0 - inter / len(a | s)
    return c


def align(audio: list[frozenset], score: list[frozenset]) -> Alignment:
    C = _match_cost(audio, score)
    n, m = C.shape
    D = np.full((n, m), np.inf, np.float32)
    G = np.zeros(n, np.float32)           # meilleur coût en finissant « hors partition »
    back = np.zeros((n, m), np.int32)     # précédent : j' ≥ 0, -1 = depuis hors partition
    back_g = np.zeros(n, np.int32)        # précédent de G : -1 = G, sinon j'
    D[0] = C[0] + PEN_JUMP
    back[0] = -2                          # début
    G[0] = PEN_OUTSIDE
    back_g[0] = -2
    for i in range(1, n):
        prev = D[i - 1]
        jbest = int(np.argmin(prev))
        enter = min(prev[jbest], G[i - 1]) + PEN_JUMP
        enter_from = jbest if prev[jbest] <= G[i - 1] else -1
        cand = np.full(m, enter, np.float32)
        src = np.full(m, enter_from, np.int32)
        stay = prev + PEN_EXTRA                       # même attaque écrite
        better = stay < cand
        cand[better], src[better] = stay[better], np.arange(m)[better]
        for k in range(1, MAX_SKIP + 2):              # attaque suivante (k=1) ou quelques sautées
            step = np.full(m, np.inf, np.float32)
            step[k:] = prev[:-k] + PEN_SKIP * (k - 1)
            better = step < cand
            cand[better], src[better] = step[better], (np.arange(m) - k)[better]
        D[i] = cand + C[i]
        back[i] = src
        if G[i - 1] <= prev[jbest]:
            G[i], back_g[i] = G[i - 1] + PEN_OUTSIDE, -1
        else:
            G[i], back_g[i] = prev[jbest] + PEN_OUTSIDE, jbest
    # Retour en arrière
    idx: list[int | None] = [None] * n
    j = int(np.argmin(D[-1]))
    in_g = G[-1] < D[-1, j]
    for i in range(n - 1, -1, -1):
        if in_g:
            idx[i] = None
            pb = back_g[i]
            in_g, j = (pb == -1), (pb if pb >= 0 else j)
        else:
            idx[i] = j
            pb = back[i, j]
            if pb == -1:
                in_g = True
            elif pb >= 0:
                j = pb
    cost = [float(C[i, k]) if k is not None else 1.0 for i, k in enumerate(idx)]
    return Alignment(idx, cost)


def pipeline_strings(notes, guitar: str, use_sound: bool | None = None) -> dict[tuple[float, int], int]:
    """Arrangement Expert + solveur → {(début de tranche, hauteur): corde}."""
    fb = Fretboard()
    slices = arrange_notes(notes, difficulty="hard", mode="full")
    kept, cands = [], []
    for s in slices:
        c = generate_valid_voicings(s.pitches, fb, difficulty="hard")
        if c:
            kept.append(s)
            cands.append(c)
    from cost_model import GUITAR_PROFILES
    if use_sound is None:
        use_sound = GUITAR_PROFILES[guitar]["sound_strings"]
    step = sm.step_cost_for(kept, notes, fb.tuning, enabled=use_sound)
    path = solve_with_details(cands, guitar=guitar, step_cost_fn=step).path
    return {(round(s.time_sec, 3), fb.tuning[p.string] + p.fret): p.string
            for s, v in zip(kept, path) for p in v}


def evaluate_piece(folder: str) -> dict:
    from audio_transcriber import transcribe_notes

    pdf = glob.glob(os.path.join(folder, "*.pdf"))[0]
    mp3 = glob.glob(os.path.join(folder, "*.mp3"))[0]
    tab = read_tab(pdf)
    attacks: dict[int, list] = {}
    for t in tab:
        attacks.setdefault(t.order, []).append(t)
    score = [attacks[k] for k in sorted(attacks)]
    score_sets = [frozenset(t.pitch for t in a) for a in score]

    tr = transcribe_notes(mp3, source="solo")
    groups = group_notes(tr.notes)
    audio_sets = [frozenset(n.pitch for n in g) for g in groups]
    al = align(audio_sets, score_sets)

    with_sound = pipeline_strings(tr.notes, "folk")        # profil folk (poids GuitarSet + son)
    without = pipeline_strings(tr.notes, "folk", use_sound=False)
    classical = pipeline_strings(tr.notes, "classical")  # profil classique (défaut)

    def lookup(table, t, p):
        for dt in (0.0, 0.001, -0.001, 0.002, -0.002):
            v = table.get((round(t + dt, 3), p))
            if v is not None:
                return v
        return None

    res = {"n_audio_events": len(groups), "n_score_attacks": len(score), "pairs": 0,
           "classical": 0, "solver": 0, "solver_sound": 0, "sound_only": 0, "sound_n": 0}
    aligned = sum(1 for k in al.score_idx if k is not None)
    res["aligned_share"] = aligned / max(1, len(groups))
    res["mean_match_cost"] = float(np.mean([c for c, k in zip(al.cost, al.score_idx) if k is not None])) if aligned else 1.0
    visited = sorted({k for k in al.score_idx if k is not None})
    res["score_coverage"] = len(visited) / max(1, len(score))
    for g, k in zip(groups, al.score_idx):
        if k is None:
            continue
        ref = {t.pitch: t.string for t in score[k]}
        t0 = round(g[0].start, 3)
        for n in g:
            if n.pitch not in ref:
                continue
            a, b = lookup(without, t0, n.pitch), lookup(with_sound, t0, n.pitch)
            c = lookup(classical, t0, n.pitch)
            if a is None or b is None or c is None:
                continue
            res["pairs"] += 1
            res["classical"] += int(c == ref[n.pitch])
            res["solver"] += int(a == ref[n.pitch])
            res["solver_sound"] += int(b == ref[n.pitch])
            if n.string_probs:
                res["sound_n"] += 1
                res["sound_only"] += int(int(np.argmax(n.string_probs)) == ref[n.pitch])
    # Parcours de la partition au fil du temps (vérification visuelle de l'alignement)
    track = []
    for g, k in zip(groups, al.score_idx):
        if not track or g[0].start - track[-1][0] >= 10:
            track.append((g[0].start, k))
    res["timeline"] = track
    return res


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJECT_DIR, "classicalGuitarAudioPdf")
    tot = {"pairs": 0, "classical": 0, "solver": 0, "solver_sound": 0, "sound_only": 0, "sound_n": 0}
    for folder in sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)):
        if not (glob.glob(os.path.join(folder, "*.pdf")) and glob.glob(os.path.join(folder, "*.mp3"))):
            continue  # morceau sans tablature : rien à comparer
        r = evaluate_piece(folder)
        name = os.path.basename(folder)
        p = max(1, r["pairs"])
        print(f"\n== {name} : {r['n_audio_events']} événements audio, {r['n_score_attacks']} attaques écrites")
        print(f"   alignement : {r['aligned_share']:.0%} des événements audio calés sur la partition, "
              f"{r['score_coverage']:.0%} de la partition retrouvée, coût moyen {r['mean_match_cost']:.2f}")
        print(f"   parcours (temps → attaque écrite) : "
              + "  ".join(f"{t:.0f}s→{'—' if k is None else k}" for t, k in r["timeline"]))
        print(f"   bonne corde sur {r['pairs']} notes comparées : profil classique {r['classical'] / p:.1%} ; "
              f"profil folk : solveur seul {r['solver'] / p:.1%}, solveur + son {r['solver_sound'] / p:.1%} ; "
              f"son seul {r['sound_only'] / max(1, r['sound_n']):.1%}")
        for k in tot:
            tot[k] += r[k]
    p = max(1, tot["pairs"])
    print(f"\n== Total ({tot['pairs']} notes) : profil classique {tot['classical'] / p:.1%} ; profil folk : "
          f"solveur seul {tot['solver'] / p:.1%}, solveur + son {tot['solver_sound'] / p:.1%} ; "
          f"son seul {tot['sound_only'] / max(1, tot['sound_n']):.1%}")
    print("   (le profil classique a été réglé sur ces morceaux : chiffre optimiste, voir "
          "tune_solver_classical.py pour la mesure « morceau mis de côté »)")


if __name__ == "__main__":
    main()
