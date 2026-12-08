"""
Banc de mesure de la transcription audio.

Exemples :
  .venv/bin/python -m benchmark.run --name baseline
  .venv/bin/python -m benchmark.run --name v4 --split test --subset full
  .venv/bin/python -m benchmark.run --compare baseline v4

Systèmes évalués pour chaque morceau :
  notes  : notes brutes du transcripteur, avant toute simplification (si disponible)
  slices : tranches temporelles après arrangement (difficulté / mode)
  tab    : tablature finale après solveur (hauteur + corde)
"""
import argparse
import inspect
import json
import os
import subprocess
import sys
import time
import traceback

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from benchmark.datasets import load_custom, load_gaps, load_guitarset  # noqa: E402
from benchmark.metrics import EstNote, aggregate, evaluate  # noqa: E402

RESULTS_DIR = os.path.join(PROJECT_DIR, "benchmark", "results")
SUMMARY_KEYS = ["note_f1", "note_p", "note_r", "note_off_f1", "chroma_f1", "string_acc", "tab_f1"]


def _git_rev() -> str:
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=PROJECT_DIR, capture_output=True, text=True
        ).stdout.strip()
        return rev + ("+modifs" if dirty else "")
    except OSError:
        return "?"


def _solve_tab(slices, notes=(), guitar: str = "classical") -> list[EstNote]:
    from constraints import generate_valid_voicings
    from fretboard import Fretboard
    from solver import solve_with_details
    from string_model import step_cost_for

    fb = Fretboard()
    cands, times, kept = [], [], []
    for s in slices:
        c = generate_valid_voicings(s.pitches, fb, difficulty="hard")
        if c:
            cands.append(c)
            times.append(s.time_sec)
            kept.append(s)
    if not cands:
        return []
    # Profil de guitare comme dans l'application (folk : cordes devinées au son en plus)
    from cost_model import GUITAR_PROFILES, ringing_pitches_per_step
    step_cost = step_cost_for(kept, notes, fb.tuning, enabled=GUITAR_PROFILES[guitar]["sound_strings"])
    path = solve_with_details(
        cands, guitar=guitar, step_cost_fn=step_cost,
        times_sec=times, sustain_pitches=ringing_pitches_per_step(kept, notes), tuning=fb.tuning,
    ).path
    return [
        EstNote(t, None, fb.tuning[p.string] + p.fret, p.string)
        for t, voicing in zip(times, path)
        for p in voicing
    ]


def evaluate_track(track, difficulty: str, mode: str, source: str, force: bool,
                   backend: str | None = None, guitar: str = "classical") -> dict:
    import audio_transcriber as at

    res: dict = {"track_id": track.track_id, **track.meta}
    t0 = time.time()

    if hasattr(at, "transcribe_notes"):
        tr = at.transcribe_notes(track.audio_path, source=source, force_recompute=force,
                                 backend=backend, guitar=guitar)
        est = [EstNote(n.start, n.end, n.pitch) for n in tr.notes]
        res["notes"] = evaluate(track.notes, est, has_offsets=True)
        slices = at.arrange_transcription(tr, difficulty=difficulty, mode=mode)
        notes = tr.notes
    else:
        notes = ()
        kwargs = {"difficulty": difficulty, "mode": mode}
        if "source" in inspect.signature(at.transcribe_audio_to_slices).parameters:
            kwargs["source"] = source
        slices = at.transcribe_audio_to_slices(track.audio_path, **kwargs)

    est_slices = [EstNote(s.time_sec, None, p) for s in slices for p in s.pitches]
    res["slices"] = evaluate(track.notes, est_slices, has_offsets=False)
    res["tab"] = evaluate(track.notes, _solve_tab(slices, notes, guitar), has_offsets=False)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if "error" not in r]
    summary = {}
    groups = {"all": ok}
    for kind in sorted({r.get("kind", "?") for r in ok}):
        groups[kind] = [r for r in ok if r.get("kind") == kind]
    for gname, items in groups.items():
        summary[gname] = {
            stage: aggregate([r[stage] for r in items if stage in r])
            for stage in ("notes", "slices", "tab")
            if any(stage in r for r in items)
        }
        summary[gname]["n_tracks"] = len(items)
    summary["errors"] = len(results) - len(ok)
    return summary


def print_summary(name: str, summary: dict) -> None:
    print(f"\n=== {name} ===")
    for gname, stages in summary.items():
        if not isinstance(stages, dict):
            continue
        print(f"[{gname}] {stages.get('n_tracks', 0)} morceaux")
        for stage, m in stages.items():
            if not isinstance(m, dict):
                continue
            cells = "  ".join(f"{k}={m[k]:.3f}" for k in SUMMARY_KEYS if k in m)
            print(f"  {stage:<7} {cells}")
    if summary.get("errors"):
        print(f"⚠️  {summary['errors']} morceau(x) en erreur")


def compare(name_a: str, name_b: str) -> None:
    def load(n):
        with open(os.path.join(RESULTS_DIR, f"{n}.json"), encoding="utf-8") as f:
            return json.load(f)["summary"]

    a, b = load(name_a), load(name_b)
    print(f"\n=== {name_a} → {name_b} ===")
    for gname in b:
        if not isinstance(b[gname], dict) or gname not in a:
            continue
        print(f"[{gname}]")
        for stage in ("notes", "slices", "tab"):
            if stage not in b[gname]:
                continue
            cells = []
            for k in SUMMARY_KEYS:
                if k not in b[gname][stage]:
                    continue
                vb = b[gname][stage][k]
                va = a[gname].get(stage, {}).get(k)
                cells.append(f"{k}={vb:.3f}" + (f" ({vb - va:+.3f})" if va is not None else ""))
            print(f"  {stage:<7} " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser(description="Banc de mesure de la transcription")
    ap.add_argument("--name", default="run", help="nom du résultat (benchmark/results/<name>.json)")
    ap.add_argument("--dataset", choices=["guitarset", "gaps", "custom", "all"], default="guitarset")
    ap.add_argument("--backend", default=None, help="basic_pitch | guitar_gaps | guitar_fl")
    ap.add_argument("--guitar", choices=["classical", "folk"], default="classical",
                    help="profil du solveur (folk = poids GuitarSet + cordes devinées au son)")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--subset", choices=["small", "full"], default="small")
    ap.add_argument("--limit", type=int, default=0, help="nombre max de morceaux (0 = tous)")
    ap.add_argument("--difficulty", default="hard")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--source", default="auto", help="auto | solo | band")
    ap.add_argument("--force", action="store_true", help="ignorer le cache d'analyse")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()

    if args.compare:
        compare(*args.compare)
        return

    tracks = []
    if args.dataset in ("guitarset", "all"):
        tracks += load_guitarset(split=args.split, subset=args.subset)
    if args.dataset in ("gaps", "all"):
        tracks += load_gaps("test")
    if args.dataset in ("custom", "all"):
        tracks += load_custom()
    if args.limit:
        tracks = tracks[: args.limit]
    print(f"{len(tracks)} morceaux à évaluer (révision {_git_rev()})")

    results = []
    for i, tr in enumerate(tracks, 1):
        try:
            r = evaluate_track(tr, args.difficulty, args.mode, args.source, args.force, args.backend,
                               args.guitar)
            stage = "notes" if "notes" in r else "slices"
            print(f"[{i}/{len(tracks)}] {tr.track_id:<28} {stage} F1={r[stage]['note_f1']:.3f} "
                  f"tab F1={r['tab'].get('tab_f1', 0):.3f} ({r['seconds']}s)", flush=True)
        except Exception as exc:  # un morceau en échec ne doit pas arrêter le banc
            r = {"track_id": tr.track_id, **tr.meta, "error": f"{type(exc).__name__}: {exc}",
                 "trace": traceback.format_exc()[-2000:]}
            print(f"[{i}/{len(tracks)}] {tr.track_id:<28} ERREUR {r['error'][:120]}", flush=True)
        results.append(r)

    summary = summarize(results)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{args.name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"name": args.name, "revision": _git_rev(), "args": vars(args),
                   "summary": summary, "tracks": results}, f, indent=1, ensure_ascii=False)
    print_summary(args.name, summary)
    print(f"\nRésultats : {out_path}")


if __name__ == "__main__":
    main()
