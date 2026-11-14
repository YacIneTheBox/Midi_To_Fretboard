import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from midi_parser import TimeSlice
from constraints import DIFFICULTY_PROFILES, simplify_chord_pitches
from demucs_separator import separate_guitar_stems

# Intervalles consonants naturels à la guitare (en demi-tons)
CONSONANT_GUITAR_INTERVALS = {3, 4, 5, 7, 8, 9, 12, 15, 16}

# Degrés d'une gamme majeure (et de sa relative mineure naturelle)
DIATONIC_SCALE_OFFSETS = (0, 2, 4, 5, 7, 9, 11)

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Voicings guitaristiques canoniques (Fondamentale, Quinte/Tierce, Octave/Tierce)
CANONICAL_GUITAR_CHORDS: dict[str, list[int]] = {
    "C":   [48, 52, 55, 60],  # C3, E3, G3, C4 (x3201x — cordes 5,4,3,2)
    "Cm":  [48, 55, 60, 63],  # C3, G3, C4, Eb4 (x3554x — cordes 5,4,3,2)
    "C#":  [49, 56, 61, 65],  # C#3, G#3, C#4, F4 (x4666x — cordes 5,4,3,2)
    "C#m": [49, 56, 61, 64],  # C#3, G#3, C#4, E4 (x4665x — cordes 5,4,3,2)
    "D":   [50, 57, 62, 66],  # D3, A3, D4, F#4 (xx0232 — cordes 4,3,2,1)
    "Dm":  [50, 57, 62, 65],  # D3, A3, D4, F4  (xx0231 — cordes 4,3,2,1)
    "Eb":  [51, 58, 63, 67],  # Eb3, Bb3, Eb4, G4 (xx1343 — cordes 4,3,2,1)
    "Ebm": [51, 58, 63, 66],  # Eb3, Bb3, Eb4, Gb4 (xx1342 — cordes 4,3,2,1)
    "E":   [47, 52, 56, 59],  # B2, E3, G#3, B3 (x2210x — cordes 5,4,3,2)
    "Em":  [47, 52, 55, 59],  # B2, E3, G3, B3  (x2200x — cordes 5,4,3,2)
    "F":   [48, 53, 57, 60],  # C3, F3, A3, C4  (x3321x — cordes 5,4,3,2)
    "Fm":  [48, 53, 56, 60],  # C3, F3, Ab3, C4 (x3311x — cordes 5,4,3,2)
    "F#":  [49, 54, 58, 61],  # C#3, F#3, A#3, C#4 (x4432x — cordes 5,4,3,2)
    "F#m": [49, 54, 57, 61],  # C#3, F#3, A3, C#4 (x4422x — cordes 5,4,3,2)
    "G":   [47, 50, 55, 59],  # B2, D3, G3, B3  (x2000x — cordes 5,4,3,2)
    "Gm":  [50, 55, 58, 62],  # D3, G3, Bb3, D4 (xx033x — cordes 4,3,2,1)
    "Ab":  [44, 51, 56, 60],  # Ab2, Eb3, Ab3, C4 (4665xx — cordes 6,5,4,3)
    "Abm": [44, 51, 56, 59],  # Ab2, Eb3, Ab3, B3 (4664xx — cordes 6,5,4,3)
    "A":   [45, 52, 57, 61],  # A2, E3, A3, C#4 (x0222x — cordes 5,4,3,2)
    "Am":  [45, 52, 57, 60],  # A2, E3, A3, C4  (x0221x — cordes 5,4,3,2)
    "Bb":  [46, 53, 58, 62],  # Bb2, F3, Bb3, D4 (x1333x — cordes 5,4,3,2)
    "Bbm": [46, 53, 58, 61],  # Bb2, F3, Bb3, Db4 (x1332x — cordes 5,4,3,2)
    "B":   [47, 54, 59, 63],  # B2, F#3, B3, D#4 (x2444x — cordes 5,4,3,2)
    "Bm":  [47, 54, 59, 62],  # B2, F#3, B3, D4  (x2443x — cordes 5,4,3,2)
}


def get_chord_pitches_for_difficulty(chord_name: str, difficulty: str) -> list[int]:
    """Sélectionne les notes idéales d'un accord canonique selon le niveau de difficulté."""
    base = CANONICAL_GUITAR_CHORDS.get(chord_name, CANONICAL_GUITAR_CHORDS["Dm"])
    if difficulty == "easy":
        return base[:2]
    if difficulty == "medium":
        return base[1:4]
    return base[:4]


def find_python_with_basic_pitch() -> str | None:
    """Trouve l'interpréteur Python disponible sur le système possédant `basic_pitch` et `librosa`."""
    candidate_paths = [
        "/home/yacine/Documents/GuitarJamAi/.venv/bin/python",
        sys.executable,
        os.path.expanduser("~/.venv/bin/python"),
        shutil.which("python3") or "python3",
    ]

    for py_path in candidate_paths:
        if os.path.exists(py_path):
            res = subprocess.run(
                [py_path, "-c", "import basic_pitch, librosa; print('OK')"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and "OK" in res.stdout:
                return py_path

    return None


# Version du moteur d'analyse pour invalider automatiquement tout ancien cache périmé
ANALYSIS_ENGINE_VERSION = "v3_multimodel_cqt_pyin"

_WORKER_SCRIPT = """
import sys
import json
import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import librosa
import numpy as np
from basic_pitch.inference import predict

guitar_wav = sys.argv[1]
harmonic_wav = sys.argv[2]
bass_wav = sys.argv[3]
mode = sys.argv[4]

# 1. Chargement des pistes séparées par Demucs (22050 Hz mono)
y_guit, sr = librosa.load(guitar_wav, sr=22050, mono=True)
y_harm, _ = librosa.load(harmonic_wav, sr=22050, mono=True)
y_bass, _ = librosa.load(bass_wav, sr=22050, mono=True)

# 2. Détection du Tempo (BPM) et de la Grille de Battements (Beat Tracking)
tempo, beat_frames = librosa.beat.beat_track(y=y_harm, sr=sr)
bpm = float(np.atleast_1d(tempo)[0]) if len(np.atleast_1d(tempo)) > 0 else 120.0
beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

if len(beat_times) < 4:
    duration = float(len(y_harm)) / sr
    beat_times = list(np.arange(0.2, duration, 0.5))

# 3. Analyse Harmonique par Chroma CQT + Basse sur les Stems Demucs
chroma_h = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
chroma_b = librosa.feature.chroma_cqt(y=y_bass, sr=sr, fmin=librosa.note_to_hz("E1"), n_octaves=3)

global_c = np.mean(chroma_h, axis=1) + 0.45 * np.mean(chroma_b, axis=1)
DIATONIC = (0, 2, 4, 5, 7, 9, 11)
best_root = max(range(12), key=lambda r: sum(global_c[(r + o) % 12] for o in DIATONIC))
diatonic_pcs = {(best_root + o) % 12 for o in DIATONIC}

NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
rel_minor_root = (best_root + 9) % 12
v_major_chord_name = NOTES[(rel_minor_root + 7) % 12]

templates = {}
chord_tones = {}
for r in range(12):
    v_maj = np.zeros(12)
    v_maj[[r, (r + 4) % 12, (r + 7) % 12]] = [1.0, 0.80, 0.90]
    v_min = np.zeros(12)
    v_min[[r, (r + 3) % 12, (r + 7) % 12]] = [1.0, 0.85, 0.90]
    templates[NOTES[r]] = v_maj / np.linalg.norm(v_maj)
    chord_tones[NOTES[r]] = (r, (r + 4) % 12, (r + 7) % 12)
    templates[NOTES[r] + "m"] = v_min / np.linalg.norm(v_min)
    chord_tones[NOTES[r] + "m"] = (r, (r + 3) % 12, (r + 7) % 12)

beat_chords = []
step_beats = 2
for i in range(0, max(1, len(beat_frames) - step_beats), step_beats):
    f0 = beat_frames[i]
    f1 = beat_frames[min(len(beat_frames) - 1, i + step_beats)]
    if f1 <= f0:
        continue
    ch = np.mean(chroma_h[:, f0:f1], axis=1)
    cb = np.mean(chroma_b[:, f0:f1], axis=1)
    comb = ch + 0.45 * cb
    norm = float(np.linalg.norm(comb))
    if norm < 1e-4:
        continue
    comb = comb / norm

    def score_chord(name):
        base = float(np.dot(comb, templates[name]))
        in_scale = sum(1 for pc in chord_tones[name] if pc in diatonic_pcs)
        is_diatonic = (in_scale == 3) or (name == v_major_chord_name)
        return base + (0.09 if is_diatonic else -0.06)

    best_c = max(templates.keys(), key=score_chord)
    t_sec = float(librosa.frames_to_time(f0, sr=sr))
    beat_chords.append({"time": round(t_sec, 3), "chord": best_c})

# 4. Transcription Multi-Modèles Haute Précision (Basic Pitch + CQT Spectral Flux + pYIN HMM)
note_data = []
if mode in ("lead", "full") or not beat_chords:
    hop = 256
    # Modèle A : Spectrogramme Constant-Q haute résolution (E2=40 à E6=88) + Flux Spectral d'attaque
    cqt = np.abs(
        librosa.cqt(
            y=y_guit,
            sr=sr,
            hop_length=hop,
            fmin=librosa.note_to_hz("E2"),
            n_bins=49,
            bins_per_octave=12,
        )
    )
    cqt_max = float(np.max(cqt)) + 1e-8
    cqt_norm = cqt / cqt_max * 1.5
    cqt_times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop)

    cqt_diff = np.maximum(0.0, cqt_norm[:, 1:] - cqt_norm[:, :-1])
    cqt_diff = np.pad(cqt_diff, ((0, 0), (1, 0)))

    # Modèle B : Suivi de fondamentale monophonique probabiliste pYIN (Viterbi HMM)
    f0_hz, voiced_flag, voiced_prob = librosa.pyin(
        y_guit,
        fmin=librosa.note_to_hz("E2"),
        fmax=librosa.note_to_hz("E6"),
        sr=sr,
        hop_length=hop,
    )
    pyin_midi = np.round(librosa.hz_to_midi(f0_hz))

    # Modèle C : Réseau de neurones convolutif Basic Pitch (sans melodia_trick qui crée des notes fantômes)
    _, _, note_events = predict(
        guitar_wav,
        onset_threshold=0.52,
        frame_threshold=0.32,
        minimum_note_length=55.0,
        minimum_frequency=80.0,
        maximum_frequency=1320.0,
        melodia_trick=False,
    )

    raw_candidates = sorted(
        [
            {
                "start": float(n[0]),
                "end": float(n[1]),
                "pitch": int(n[2]),
                "amp": float(n[3]),
            }
            for n in note_events
        ],
        key=lambda x: (x["start"], -x["amp"]),
    )

    # Validation croisée multi-modèles & filtrage physique des résonances sympathiques
    verified = []
    for n in raw_candidates:
        p = n["pitch"]
        if not (40 <= p <= 88):
            continue
        b = p - 40
        f0_idx = int(np.searchsorted(cqt_times, n["start"]))
        w_pre = slice(max(0, f0_idx - 3), max(1, f0_idx))
        w_atk = slice(max(0, f0_idx - 1), min(cqt_norm.shape[1], f0_idx + 5))

        pre_e = float(np.mean(cqt_norm[b, w_pre])) if w_pre.stop > w_pre.start else 0.0
        post_e = float(np.max(cqt_norm[b, w_atk])) if w_atk.stop > w_atk.start else 0.0
        flux_e = float(np.max(cqt_diff[b, w_atk])) if w_atk.stop > w_atk.start else 0.0
        atk_ratio = (post_e + 1e-4) / (pre_e + 1e-4)

        pyin_seg = pyin_midi[w_atk]
        pyin_match = bool(np.any(np.abs(pyin_seg - p) <= 0.5))

        # Éliminer les cordes à vide qui résonnent par sympathie sans attaque réelle du médiator/doigt
        is_valid_pluck = (
            pyin_match
            or (flux_e >= 0.075 and post_e >= 0.18)
            or (n["amp"] >= 0.65 and post_e >= 0.22 and atk_ratio >= 1.8)
        )
        if not is_valid_pluck:
            continue

        n["cqt_e"] = round(post_e, 3)
        n["flux_e"] = round(flux_e, 3)
        n["atk_ratio"] = round(atk_ratio, 2)
        n["pyin"] = pyin_match

        # Fusionner les doubles-pics de transitoires (< 85ms sur la même corde sans nouvelle attaque franche)
        merged_into_prev = False
        for prev in reversed(verified[-4:]):
            if prev["pitch"] == p:
                gap = n["start"] - prev["end"]
                dt_onset = n["start"] - prev["start"]
                if (gap < 0.085 and atk_ratio < 1.85) or dt_onset < 0.085:
                    prev["end"] = max(prev["end"], n["end"])
                    prev["amp"] = max(prev["amp"], n["amp"])
                    prev["cqt_e"] = max(prev["cqt_e"], n["cqt_e"])
                    merged_into_prev = True
                break

        if not merged_into_prev:
            verified.append(n)

    # Filtrer les harmoniques (+12, -12, +19 demi-tons) simultanées beaucoup plus faibles que la fondamentale
    for n in verified:
        p = n["pitch"]
        t0 = n["start"]
        is_harmonic_ghost = False
        for other in verified:
            if other is n:
                continue
            if abs(other["start"] - t0) <= 0.045:
                dp = p - other["pitch"]
                if dp in (12, 19, -12) and other["cqt_e"] >= n["cqt_e"] * 1.85 and not n["pyin"]:
                    is_harmonic_ghost = True
                    break
        if not is_harmonic_ghost:
            note_data.append(
                {
                    "start": round(n["start"], 3),
                    "end": round(n["end"], 3),
                    "pitch": int(n["pitch"]),
                    "amp": round(float(n["amp"]), 3),
                    "cqt_e": n["cqt_e"],
                    "pyin": n["pyin"],
                }
            )

scale_pcs = set(diatonic_pcs)
scale_pcs.add((rel_minor_root + 11) % 12)  # sensible mineure harmonique

payload = {
    "bpm": round(bpm, 1),
    "key_root": NOTES[best_root],
    "rel_minor": NOTES[rel_minor_root] + "m",
    "scale_pcs": sorted(list(scale_pcs)),
    "beat_times": [round(float(t), 3) for t in beat_times],
    "beat_chords": beat_chords,
    "notes": note_data,
}
print("__JSON_START__" + json.dumps(payload) + "__JSON_END__")
"""


def fold_to_guitar_sweet_spot(pitch: int, min_pitch: int = 40, max_pitch: int = 84) -> int:
    """
    Maintient une note dans la tessiture physique réelle de la guitare
    (E2=40 à C6=84, soit de la 6e corde à vide jusqu'à la 20e case de la 1re corde),
    sans écraser les solos aigus ni transposer les basses.
    """
    while pitch < min_pitch:
        pitch += 12
    while pitch > max_pitch:
        pitch -= 12
    return pitch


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


def find_active_chord_name(t_sec: float, beat_chords: list[dict]) -> str:
    """Retourne le nom de l'accord actif à l'instant `t_sec`."""
    if not beat_chords:
        return ""
    active = beat_chords[0]["chord"]
    for bc in beat_chords:
        if bc["time"] <= t_sec + 0.08:
            active = bc["chord"]
        else:
            break
    return active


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


def transcribe_audio_to_slices(
    audio_path: str,
    difficulty: str = "medium",
    time_window_sec: float | None = None,
    mode: str = "full",
    force_recompute: bool = False,
) -> list[TimeSlice]:
    """
    Pipeline IA de transcription Audio -> Tablature Guitare de 3e génération (Multi-Modèles) :
    1. Démixage IA 6-stems haute précision par Demucs v4 (`htdemucs_6s`, shifts=2, anti-aliasing) sur GPU.
    2. Fusion Multi-Modèles : Basic Pitch (CNN) + CQT Spectral Flux (attaque physique) + pYIN (HMM fondamental).
    3. Fenêtre de clustering resserrée (40-90 ms) préservant les doubles-croches, arpèges et notes répétées.
    4. Trois modes spécialisés :
       - `chords` (🎸 Accords / Rythmique) : Grille d'accords authentiques calée sur les temps.
       - `lead`   (⚡ Solo / Riffs) : Phrasés mélodiques & double-stops sur toute la tessiture du manche.
       - `full`   (🎼 Arrangement Complet) : Transcription polyphonique complète enrichie du contexte harmonique.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Fichier audio introuvable : {audio_path}")

    py_exec = find_python_with_basic_pitch()
    if not py_exec:
        raise RuntimeError(
            "Le moteur 'basic-pitch' / 'librosa' est introuvable. Vérifiez GuitarJamAi/.venv."
        )

    # 1. Séparation des stems via Demucs v4 (GPU RTX 3070)
    stems = separate_guitar_stems(audio_path, max_duration_sec=90.0)
    stem_dir = os.path.dirname(stems["guitar"])

    # Cache dynamique basé sur le hash du code du worker pour invalider automatiquement tout ancien cache
    worker_hash = hashlib.sha1(
        f"{ANALYSIS_ENGINE_VERSION}:{_WORKER_SCRIPT}".encode("utf-8")
    ).hexdigest()[:10]
    analysis_cache_path = os.path.join(stem_dir, f"analysis_{ANALYSIS_ENGINE_VERSION}_{worker_hash}.json")

    if os.path.exists(analysis_cache_path) and not force_recompute:
        with open(analysis_cache_path, "r", encoding="utf-8") as f:
            analysis = json.load(f)
    else:
        cmd = [
            py_exec,
            "-c",
            _WORKER_SCRIPT,
            stems["guitar"],
            stems["harmonic"],
            stems["bass"],
            "full",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Échec de l'analyse audio :\n{res.stderr}")

        stdout = res.stdout
        start_tag = "__JSON_START__"
        end_tag = "__JSON_END__"
        if start_tag not in stdout or end_tag not in stdout:
            raise RuntimeError(f"Sortie inattendue du transcripteur :\n{stdout}")

        analysis = json.loads(stdout.split(start_tag)[1].split(end_tag)[0])
        with open(analysis_cache_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f)

    beat_times: list[float] = analysis.get("beat_times", [])
    beat_chords: list[dict] = analysis.get("beat_chords", [])
    scale_pcs: set[int] = set(analysis.get("scale_pcs", range(12)))
    raw_notes: list[dict] = analysis.get("notes", [])

    profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["medium"])
    max_notes = profile["max_notes_per_chord"]

    # =========================================================================
    # MODE 1 : 🎸 ACCORDS & RYTHMIQUE (`mode == "chords"`)
    # =========================================================================
    if mode == "chords" and beat_chords:
        slices: list[TimeSlice] = []
        repeat_count = 0
        max_consecutive_repeats = 1 if difficulty == "easy" else 2

        for bc in beat_chords:
            c_name = bc["chord"]
            t_sec = bc["time"]
            pitches = get_chord_pitches_for_difficulty(c_name, difficulty)

            if slices and slices[-1].label == c_name:
                repeat_count += 1
                if repeat_count >= max_consecutive_repeats:
                    continue
            else:
                repeat_count = 0

            slices.append(
                TimeSlice(
                    time_sec=round(t_sec, 3),
                    pitches=pitches,
                    label=c_name,
                )
            )
        return slices

    # =========================================================================
    # FILTRAGE & REGROUPEMENT HAUTE PRÉCISION (MODES `lead` ET `full`)
    # =========================================================================
    # Filtre souple respectant les chromatismes, notes de blues et notes vérifiées par pYIN/CQT
    confident_notes = [
        n for n in raw_notes
        if (n["end"] - n["start"]) >= 0.05
        and (
            n.get("pyin", False)
            or n["amp"] >= 0.44
            or ((n["pitch"] % 12) in scale_pcs and n["amp"] >= 0.36)
        )
    ]
    if not confident_notes and raw_notes:
        confident_notes = list(raw_notes)

    # Fenêtres de clustering conformes au protocole IsolationTest (38 ms à 95 ms)
    audio_windows = {"easy": 0.095, "medium": 0.055, "hard": 0.038}
    window = time_window_sec if time_window_sec is not None else audio_windows.get(difficulty, 0.055)

    transcribed_slices: list[TimeSlice] = []
    if confident_notes:
        confident_notes.sort(key=lambda n: (n["start"], -n["amp"]))
        grouped: list[tuple[float, list[dict]]] = []
        curr_t = confident_notes[0]["start"]
        curr_g = [confident_notes[0]]

        for n in confident_notes[1:]:
            if n["start"] - curr_t <= window:
                curr_g.append(n)
            else:
                grouped.append((curr_t, curr_g))
                curr_t = n["start"]
                curr_g = [n]
        grouped.append((curr_t, curr_g))

        from converteur import midi_to_note

        for idx, (t_raw, grp) in enumerate(grouped):
            t_slice = round(t_raw, 3)
            next_dt = grouped[idx + 1][0] - t_raw if idx + 1 < len(grouped) else 0.5
            allow_poly = (max_notes >= 2) and (mode == "full" or next_dt >= 0.16)
            slice_max_notes = max_notes if mode == "full" else min(2, max_notes)

            pitches = build_lead_slice_pitches(
                grp,
                max_notes=slice_max_notes,
                allow_double_stops=allow_poly,
            )
            if not pitches:
                continue

            # Ne supprimer que les micro-rebonds physiques (< 85ms) de la même note
            if (
                transcribed_slices
                and transcribed_slices[-1].pitches == pitches
                and (t_slice - transcribed_slices[-1].time_sec) < 0.085
            ):
                continue

            c_ctx = find_active_chord_name(t_slice, beat_chords)
            note_lbl = "+".join(midi_to_note(p) for p in pitches)
            lbl = f"{c_ctx} · {note_lbl}" if (c_ctx and mode == "full") else note_lbl

            transcribed_slices.append(
                TimeSlice(
                    time_sec=t_slice,
                    pitches=pitches,
                    label=lbl,
                )
            )

    if mode == "lead" or not beat_chords:
        return transcribed_slices

    # =========================================================================
    # MODE 3 : 🎼 ARRANGEMENT COMPLET (`mode == "full"`)
    # =========================================================================
    # Conserve 100% des notes/accords réellement joués par la guitare, et n'insère un accord
    # d'accompagnement harmonique que dans les longs silences (> 1.2s sans note de guitare).
    merged: list[TimeSlice] = list(transcribed_slices)
    prev_chord = None
    for bc in beat_chords:
        c_name = bc["chord"]
        t_bc = bc["time"]
        if c_name != prev_chord:
            if all(abs(ts.time_sec - t_bc) >= 0.65 for ts in transcribed_slices):
                merged.append(
                    TimeSlice(
                        time_sec=round(t_bc, 3),
                        pitches=get_chord_pitches_for_difficulty(c_name, difficulty),
                        label=c_name,
                    )
                )
            prev_chord = c_name

    merged.sort(key=lambda s: s.time_sec)
    return merged


if __name__ == "__main__":
    test_audio = "/home/yacine/Downloads/Asturias.mp3"
    if not os.path.exists(test_audio):
        test_audio = "/home/yacine/Downloads/Dire Straits - Sultans Of Swing.mp3"
    if os.path.exists(test_audio):
        for m in ("chords", "lead", "full"):
            print(f"\n🎸 Test mode='{m}' sur {os.path.basename(test_audio)}...")
            sl = transcribe_audio_to_slices(test_audio, difficulty="medium", mode=m)
            print(f"✅ {len(sl)} étapes extraites :")
            for s in sl[:12]:
                print(f"  t={s.time_sec:5.2f}s [{s.label}] -> {s.pitches}")
