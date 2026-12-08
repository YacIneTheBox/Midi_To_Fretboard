"""
Pipeline audio → notes → tranches jouables.

1. `transcribe_notes`      : transcription FIDÈLE (aucune notion de difficulté), mise en cache.
   - source="solo" : l'audio est transcrit directement (guitare seule, recommandé).
   - source="band" : Demucs isole la guitare avant transcription (morceau avec groupe).
   - source="auto" : Demucs détecte s'il y a batterie/chant ; sinon transcrit l'original.
   Le réseau (Basic Pitch) tourne dans un autre environnement Python via
   `transcription_worker.py`.
2. `arrange_transcription` : simplification selon difficulté / mode (voir arrangement.py).
"""
import dataclasses
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Callable

from arrangement import arrange_notes, find_active_chord_name  # noqa: F401 (réexport)
from midi_parser import Note, TimeSlice

PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
WORKER_PATH = os.path.join(PROJECT_DIR, "transcription_worker.py")
CACHE_DIR = os.path.join(tempfile.gettempdir(), "bf_demucs_stems_cache")
ANALYSIS_ENGINE_VERSION = "v4_basicpitch_tuned"

# Intervalles consonants naturels à la guitare (en demi-tons)
CONSONANT_GUITAR_INTERVALS = {3, 4, 5, 7, 8, 9, 12, 15, 16}


@dataclass
class Transcription:
    notes: list[Note]
    bpm: float = 120.0
    beat_times: list[float] = field(default_factory=list)
    beat_chords: list[dict] = field(default_factory=list)
    key_root: str = ""
    source: str = "solo"
    backend: str = "basic_pitch"


@functools.lru_cache(maxsize=1)
def find_python_with_basic_pitch() -> str | None:
    """
    Trouve un interpréteur Python possédant `basic_pitch` et `librosa`.
    Ordre : variable d'environnement BF_TRANSCRIBE_PYTHON, venv GuitarJamAi, Python courant.
    """
    candidate_paths = [
        os.environ.get("BF_TRANSCRIBE_PYTHON", ""),
        os.path.expanduser("~/Documents/GuitarJamAi/.venv/bin/python"),
        sys.executable,
        shutil.which("python3") or "",
    ]
    for py_path in candidate_paths:
        if py_path and os.path.exists(py_path):
            res = subprocess.run(
                [py_path, "-c", "import basic_pitch, librosa; print('OK')"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and "OK" in res.stdout:
                return py_path
    return None


def _file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _run_worker(py_exec: str, audio: str, harmonic: str, bass: str | None,
                params: dict | None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "out.json")
        cmd = [py_exec, WORKER_PATH, "--audio", audio, "--harmonic", harmonic, "--out", out_path]
        if bass:
            cmd += ["--bass", bass]
        if params:
            cmd += ["--params", json.dumps(params)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(out_path):
            raise RuntimeError(f"Échec de l'analyse audio :\n{res.stderr[-2000:]}")
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)


BACKENDS = ("basic_pitch", "guitar_gaps", "guitar_fl")


def _default_backend() -> str:
    """
    Modèle guitare classique (GAPS) par défaut : F1 notes 0.938 sur GAPS test contre 0.806
    pour Basic Pitch (benchmark du 2026-11-14). Basic Pitch si le module n'est pas installé.
    """
    import importlib.util

    if importlib.util.find_spec("piano_transcription_inference") and importlib.util.find_spec("librosa"):
        return "guitar_gaps"
    return "basic_pitch"


DEFAULT_BACKEND = _default_backend()


def backend_for(guitar: str | None) -> str:
    """Moteur par défaut selon le type de guitare (cost_model.GUITAR_PROFILES[…]["backend"])."""
    if DEFAULT_BACKEND == "basic_pitch" or guitar is None:
        return DEFAULT_BACKEND  # modèles guitare non installés, ou type de guitare inconnu
    from cost_model import GUITAR_PROFILES
    return GUITAR_PROFILES[guitar].get("backend", DEFAULT_BACKEND)


def transcribe_notes(
    audio_path: str,
    source: str = "auto",
    force_recompute: bool = False,
    params: dict | None = None,
    backend: str | None = None,
    progress: "Callable[[str], None] | None" = None,
    guitar: str | None = None,
) -> Transcription:
    """
    `progress(message)` est appelé au début de chaque étape (affichage de l'avancement).
    `guitar` : type de guitare ("classical", "folk") ; sans `backend`, choisit le moteur adapté.

    Transcrit fidèlement un fichier audio en notes (début, fin, hauteur, intensité).
    backend : "basic_pitch" (générique) ou "guitar_gaps" / "guitar_fl" (spécialisés guitare,
    voir hr_transcriber.py).
    """
    backend = backend or backend_for(guitar)
    report = progress or (lambda _msg: None)
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Fichier audio introuvable : {audio_path}")
    if source not in ("auto", "solo", "band"):
        raise ValueError(f"source inconnue : {source} (auto, solo ou band)")
    if backend not in BACKENDS:
        raise ValueError(f"backend inconnu : {backend} ({', '.join(BACKENDS)})")

    py_exec = find_python_with_basic_pitch() if backend == "basic_pitch" else None
    if backend == "basic_pitch" and not py_exec:
        raise RuntimeError(
            "Le moteur 'basic-pitch' / 'librosa' est introuvable. "
            "Définissez BF_TRANSCRIBE_PYTHON ou voir README (Installation)."
        )

    report("Lecture du fichier")
    file_hash = _file_sha1(audio_path)[:16]
    work_dir = os.path.join(CACHE_DIR, file_hash)
    os.makedirs(work_dir, exist_ok=True)

    # 1. Choix de l'audio à transcrire (float32, sans double rééchantillonnage pour hr_transcriber)
    bass = None
    if source == "solo":
        audio = os.path.join(work_dir, "mix_22k.wav")
        audio_16k = os.path.join(work_dir, "mix_16k.wav")
        if not os.path.exists(audio):
            report("Décodage de l'audio")
            from demucs_separator import decode_to_wav
            decode_to_wav(audio_path, audio, 22050, 1)
        if backend != "basic_pitch" and not os.path.exists(audio_16k):
            from demucs_separator import decode_to_wav
            decode_to_wav(audio_path, audio_16k, 16000, 1)
        harmonic = audio
        used = "solo"
    else:
        from demucs_separator import separate_guitar_stems
        report("Séparation des instruments (Demucs)")
        stems = separate_guitar_stems(audio_path)
        if source == "auto" and stems.get("is_solo") == "true":
            audio, audio_16k, harmonic, used = stems["mix"], stems.get("mix_16k", stems["mix"]), stems["mix"], "solo"
        else:
            audio = stems["guitar"]
            audio_16k = stems.get("guitar_16k", stems["guitar"])
            harmonic, bass, used = stems["harmonic"], stems["bass"], "band"

    # 2. Transcription (cache par fichier + source + version du worker + paramètres)
    with open(WORKER_PATH, "rb") as f:
        worker_hash = hashlib.sha1(f.read()).hexdigest()[:10]
    params_key = hashlib.sha1(json.dumps(params or {}, sort_keys=True).encode()).hexdigest()[:8]
    cache_path = os.path.join(
        work_dir,
        f"analysis_{ANALYSIS_ENGINE_VERSION}_{backend}_{used}_{worker_hash}_{params_key}.json",
    )
    if os.path.exists(cache_path) and not force_recompute:
        with open(cache_path, encoding="utf-8") as f:
            analysis = json.load(f)
    else:
        report(f"Transcription des notes ({backend})")
        if backend == "basic_pitch":
            analysis = _run_worker(py_exec, audio, harmonic, bass, params)
        else:
            # Modèle guitare haute résolution + tempo/accords, dans ce processus
            import hr_transcriber
            from transcription_worker import analyze_harmony

            analysis = {"notes": hr_transcriber.transcribe(audio_16k, backend, params)}
            analysis.update(analyze_harmony(harmonic, bass))
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f)

    notes = [
        Note(start=n["start"], end=n["end"], pitch=n["pitch"], velocity=n.get("amp", 1.0))
        for n in analysis.get("notes", [])
    ]
    report("Analyse du son de chaque corde")
    notes = _with_string_probs(audio, notes)
    return Transcription(
        notes=notes,
        bpm=analysis.get("bpm", 120.0),
        beat_times=analysis.get("beat_times", []),
        beat_chords=analysis.get("beat_chords", []),
        key_root=analysis.get("key_root", ""),
        source=used,
        backend=backend,
    )


def _with_string_probs(audio: str, notes: list[Note]) -> list[Note]:
    """Ajoute à chaque note la probabilité de chaque corde (étape D) ; inchangé si pas de modèle."""
    try:
        import string_model
        probs = string_model.predict_for_audio(audio, notes)
    except Exception as exc:  # le modèle de cordes est un plus : jamais bloquant
        print(f"⚠️ Prédiction des cordes indisponible : {exc}", file=sys.stderr)
        return notes
    return [dataclasses.replace(n, string_probs=p) if p else n for n, p in zip(notes, probs)]


def arrange_transcription(
    tr: Transcription,
    difficulty: str = "medium",
    mode: str = "full",
    time_window_sec: float | None = None,
) -> list[TimeSlice]:
    """Applique difficulté et mode à une transcription (aucun accord inventé)."""
    kwargs = {}
    if time_window_sec is not None:
        kwargs["chord_window_sec"] = time_window_sec
    return arrange_notes(tr.notes, difficulty=difficulty, mode=mode,
                         beat_chords=tr.beat_chords, **kwargs)


def transcribe_audio_to_slices(
    audio_path: str,
    difficulty: str = "medium",
    time_window_sec: float | None = None,
    mode: str = "full",
    force_recompute: bool = False,
    source: str = "auto",
    backend: str | None = None,
) -> list[TimeSlice]:
    """
    Interface historique : audio → tranches jouables.
    Modes : `full` (toutes les notes), `lead` (mélodie + doubles-cordes), `chords` (grille d'accords).
    """
    tr = transcribe_notes(audio_path, source=source, force_recompute=force_recompute, backend=backend)
    return arrange_transcription(tr, difficulty=difficulty, mode=mode, time_window_sec=time_window_sec)


def fold_to_guitar_sweet_spot(pitch: int, min_pitch: int = 40, max_pitch: int = 84) -> int:
    """Ramène une note dans la tessiture de la guitare (E2=40 à C6=84)."""
    while pitch < min_pitch:
        pitch += 12
    while pitch > max_pitch:
        pitch -= 12
    return pitch


# --- Fonctions historiques conservées pour isolation_tests/test3_slicing.py ---

def quantize_to_beat_grid(t_sec: float, beat_times: list[float], subdivisions: int = 4) -> float:
    """Aligne un instant `t_sec` sur la grille rythmique des temps détectés."""
    if not beat_times or len(beat_times) < 2:
        return round(t_sec, 3)

    idx = min(range(len(beat_times)), key=lambda i: abs(beat_times[i] - t_sec))
    b_time = beat_times[idx]
    beat_dur = (
        beat_times[idx + 1] - b_time
        if idx + 1 < len(beat_times)
        else (b_time - beat_times[idx - 1] if idx > 0 else 0.5)
    )
    if beat_dur <= 0.1 or beat_dur > 1.5:
        beat_dur = 0.5

    sub_dur = beat_dur / subdivisions
    offset_steps = round((t_sec - b_time) / sub_dur)
    snapped = max(0.0, b_time + offset_steps * sub_dur)
    return round(snapped, 3)


def build_lead_slice_pitches(
    note_group: list[dict],
    max_notes: int,
    allow_double_stops: bool = True,
) -> list[int]:
    """
    Sélectionne la note principale ou les notes polyphoniques jouées simultanément
    à partir du groupe de notes vérifiées par l'ensemble multi-modèles.
    """
    if not note_group:
        return []

    scored = []
    for n in note_group:
        dur = max(0.05, n["end"] - n["start"])
        cqt_e = float(n.get("cqt_e", n["amp"]))
        pyin_bonus = 1.20 if n.get("pyin", False) else 1.0
        score = float(n["amp"]) * (cqt_e ** 0.5) * (dur ** 0.25) * pyin_bonus
        p = fold_to_guitar_sweet_spot(int(n["pitch"]))
        scored.append((score, float(n["amp"]), p))

    scored.sort(key=lambda x: x[0], reverse=True)

    unique_scored = []
    seen = set()
    for sc, amp, p in scored:
        if p not in seen:
            seen.add(p)
            unique_scored.append((sc, amp, p))

    # Filtrer les harmoniques d'octave (+12) résiduelles
    cleaned = [
        (sc, amp, p)
        for sc, amp, p in unique_scored
        if not any((p - op) == 12 and oamp >= amp * 0.85 for _, oamp, op in unique_scored)
    ] or unique_scored

    p0_score, p0_amp, p0_pitch = cleaned[0]
    if not allow_double_stops or max_notes <= 1 or len(cleaned) < 2:
        return [p0_pitch]

    selected = [p0_pitch]
    for sc, amp, cand_p in cleaned[1:]:
        if len(selected) >= max_notes:
            break
        # Éviter les collisions de demi-ton dissonantes (bruit de frettes)
        if any(abs(cand_p - ex) <= 1 for ex in selected):
            continue
        if sc >= p0_score * 0.58 and abs(cand_p - p0_pitch) in CONSONANT_GUITAR_INTERVALS:
            selected.append(cand_p)

    return sorted(selected)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Transcrit un fichier audio et affiche les premières tranches")
    ap.add_argument("audio")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--difficulty", default="hard")
    ap.add_argument("--mode", default="full")
    a = ap.parse_args()
    tr = transcribe_notes(a.audio, source=a.source)
    print(f"{len(tr.notes)} notes transcrites (source={tr.source}, {tr.bpm} BPM, tonalité {tr.key_root})")
    for s in arrange_transcription(tr, a.difficulty, a.mode)[:20]:
        print(f"  t={s.time_sec:6.2f}s [{s.label}] -> {s.pitches}")
