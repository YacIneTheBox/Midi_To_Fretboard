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
CONSONANT_GUITAR_INTERVALS = {3, 4, 5, 7, 8, 9, 12}

# Degrés d'une gamme majeure (et de sa relative mineure naturelle)
DIATONIC_SCALE_OFFSETS = (0, 2, 4, 5, 7, 9, 11)

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Voicings guitaristiques canoniques (Fondamentale, Quinte/Tierce, Octave/Tierce)
# ordonnés du grave vers l'aigu pour que [:2] donne un Power Chord/Dyade (Facile),
# [:3] ou [1:4] une Triade 3 cordes (Normal), et [:4] l'accord complet (Expert).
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
        # Power chord / Dyade sur 2 cordes adjacentes (2 doigts max)
        return base[:2]
    if difficulty == "medium":
        # Triade compacte sur 3 cordes adjacentes (D, G, B)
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
y_harm, sr = librosa.load(harmonic_wav, sr=22050, mono=True)
y_bass, _ = librosa.load(bass_wav, sr=22050, mono=True)

# 2. Détection du Tempo (BPM) et de la Grille de Battements (Beat Tracking)
tempo, beat_frames = librosa.beat.beat_track(y=y_harm, sr=sr)
bpm = float(np.atleast_1d(tempo)[0]) if len(np.atleast_1d(tempo)) > 0 else 120.0
beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

# Si le morceau a très peu de battements détectés, créer une grille régulière à 120 BPM
if len(beat_times) < 4:
    duration = float(len(y_harm)) / sr
    beat_times = list(np.arange(0.2, duration, 0.5))

# 3. Analyse Harmonique par Chroma CQT + Basse sur les Stems Demucs
chroma_h = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
chroma_b = librosa.feature.chroma_cqt(y=y_bass, sr=sr, fmin=librosa.note_to_hz("E1"), n_octaves=3)

# Détection automatique de la tonalité diatonique globale
global_c = np.mean(chroma_h, axis=1) + 0.45 * np.mean(chroma_b, axis=1)
DIATONIC = (0, 2, 4, 5, 7, 9, 11)
best_root = max(range(12), key=lambda r: sum(global_c[(r + o) % 12] for o in DIATONIC))
diatonic_pcs = {(best_root + o) % 12 for o in DIATONIC}

NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
rel_minor_root = (best_root + 9) % 12
v_major_chord_name = NOTES[(rel_minor_root + 7) % 12]  # ex: "A" en Ré mineur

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
step_beats = 2  # Évaluation harmonique tous les 2 temps (demi-mesure)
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

# 4. Transcription Neuronale Basic Pitch sur le Stem Guitare Isolé (si mode lead ou full)
note_data = []
if mode in ("lead", "full") or not beat_chords:
    _, _, note_events = predict(
        guitar_wav,
        onset_threshold=0.56,
        frame_threshold=0.36,
        minimum_note_length=75.0,
        minimum_frequency=82.0,
        maximum_frequency=1000.0,
    )
    note_data = [
        {"start": float(n[0]), "end": float(n[1]), "pitch": int(n[2]), "amp": float(n[3])}
        for n in note_events
    ]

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


def fold_to_guitar_sweet_spot(pitch: int, min_pitch: int = 45, max_pitch: int = 69) -> int:
    """
    Ramène une note dans la tessiture centrale ergonomique de la guitare
    (A2=45 à A4=69, jouable intégralement dans les cases 0 à 7 sans sauts extrêmes).
    """
    while pitch < min_pitch:
        pitch += 12
    while pitch > max_pitch:
        pitch -= 12
    return pitch


def quantize_to_beat_grid(t_sec: float, beat_times: list[float], subdivisions: int = 2) -> float:
    """Aligne un instant `t_sec` sur la grille rythmique des temps détectés (croches ou doubles-croches)."""
    if not beat_times or len(beat_times) < 2:
        return round(t_sec, 3)

    # Trouver le battement le plus proche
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
    Extrait la note de solo/riff principale (ou un double-stop consonant de 2 notes
    en tierce/quarte/quinte si deux cordes sont pincées franchement ensemble)
    à partir du stem guitare isolé par Demucs.
    """
    if not note_group:
        return []

    scored = []
    for n in note_group:
        dur = max(0.05, n["end"] - n["start"])
        score = n["amp"] * (dur ** 0.35)
        p = fold_to_guitar_sweet_spot(int(n["pitch"]))
        scored.append((score, float(n["amp"]), p))

    scored.sort(key=lambda x: x[0], reverse=True)

    unique_scored = []
    seen = set()
    for sc, amp, p in scored:
        if p not in seen:
            seen.add(p)
            unique_scored.append((sc, amp, p))

    # Filtrer les harmoniques d'octave (+12)
    cleaned = [
        (sc, amp, p)
        for sc, amp, p in unique_scored
        if not any((p - op) == 12 and oamp >= amp * 0.80 for _, oamp, op in unique_scored)
    ] or unique_scored

    p0_score, p0_amp, p0_pitch = cleaned[0]
    if not allow_double_stops or max_notes <= 1 or len(cleaned) < 2:
        return [p0_pitch]

    # N'autoriser une 2e note (double-stop) que si elle est très franche (>= 72% du score principal)
    # et forme une tierce (3, 4), quarte (5) ou quinte (7)
    for sc, amp, cand_p in cleaned[1:]:
        if sc >= p0_score * 0.72 and abs(cand_p - p0_pitch) in (3, 4, 5, 7):
            return sorted([p0_pitch, cand_p])

    return [p0_pitch]


def transcribe_audio_to_slices(
    audio_path: str,
    difficulty: str = "medium",
    time_window_sec: float | None = None,
    mode: str = "full",
) -> list[TimeSlice]:
    """
    Pipeline IA de transcription Audio -> Tablature Guitare de 2e génération :
    1. Démixage IA 6-stems par Demucs v4 (`htdemucs_6s`) sur GPU RTX 3070 (isole la guitare et la basse).
    2. Beat Tracking (détection BPM & temps) + Analyse Harmonique Chroma CQT pondérée par la tonalité.
    3. Trois modes spécialisés :
       - `chords` (🎸 Accords / Rythmique) : Grille d'accords authentiques calée sur les temps.
       - `lead`   (⚡ Solo / Riffs) : Phrasés mélodiques & double-stops extraits du stem guitare isolé.
       - `full`   (🎼 Arrangement Complet) : Accords sur les temps forts + riffs/solos intercalés.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Fichier audio introuvable : {audio_path}")

    py_exec = find_python_with_basic_pitch()
    if not py_exec:
        raise RuntimeError(
            "Le moteur 'basic-pitch' / 'librosa' est introuvable. Vérifiez GuitarJamAi/.venv."
        )

    # 1. Séparation des stems (Guitare pure, Harmonie, Basse) via Demucs v4 (GPU RTX 3070)
    stems = separate_guitar_stems(audio_path, max_duration_sec=90.0)
    stem_dir = os.path.dirname(stems["guitar"])
    analysis_cache_path = os.path.join(stem_dir, "analysis_v2.json")

    if os.path.exists(analysis_cache_path):
        with open(analysis_cache_path, "r", encoding="utf-8") as f:
            analysis = json.load(f)
    else:
        # 2. Exécution du worker d'analyse rythmique, harmonique et neuronale (toujours en mode 'full' pour tout mettre en cache)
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
        # En mode facile, on ne joue l'accord qu'aux changements ou toutes les 2 demi-mesures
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
    # FILTRAGE DES NOTES DU STEM GUITARE ISOLÉ (POUR MODES `lead` ET `full`)
    # =========================================================================
    confident_notes = [
        n for n in raw_notes
        if n["amp"] >= 0.40 and (n["end"] - n["start"]) >= 0.07
        and ((n["pitch"] % 12) in scale_pcs or n["amp"] >= 0.64)
    ]
    if not confident_notes and raw_notes:
        confident_notes = [n for n in raw_notes if n["amp"] >= 0.35]

    audio_windows = {"easy": 0.38, "medium": 0.24, "hard": 0.14}
    window = time_window_sec if time_window_sec is not None else audio_windows.get(difficulty, 0.24)
    subdivisions = 2 if difficulty in ("easy", "medium") else 4

    lead_slices: list[TimeSlice] = []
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
            t_q = quantize_to_beat_grid(t_raw, beat_times, subdivisions=subdivisions)
            next_dt = grouped[idx + 1][0] - t_raw if idx + 1 < len(grouped) else 0.5
            allow_ds = (next_dt >= 0.28) and (mode == "lead") and (max_notes >= 2)
            pitches = build_lead_slice_pitches(grp, max_notes=max_notes, allow_double_stops=allow_ds)
            if not pitches:
                continue

            if lead_slices and lead_slices[-1].pitches == pitches and (t_q - lead_slices[-1].time_sec) < 0.42:
                continue

            c_ctx = find_active_chord_name(t_q, beat_chords)
            note_lbl = "+".join(midi_to_note(p) for p in pitches)
            lbl = f"{c_ctx} · {note_lbl}" if c_ctx else note_lbl

            lead_slices.append(
                TimeSlice(
                    time_sec=t_q,
                    pitches=pitches,
                    label=lbl,
                )
            )

    if mode == "lead" or not beat_chords:
        return lead_slices

    # =========================================================================
    # MODE 3 : 🎼 ARRANGEMENT COMPLET (`mode == "full"` : ACCORDS + RIFFS)
    # =========================================================================
    # Insère les accords canoniques sur les changements d'accords / temps forts,
    # et tisse les riffs/fills de la guitare isolée entre les accords !
    chord_anchors: list[TimeSlice] = []
    prev_chord = None
    for idx, bc in enumerate(beat_chords):
        c_name = bc["chord"]
        # Poser l'accord à chaque changement d'accord ou toutes les 2 mesures (4 demi-mesures)
        if c_name != prev_chord or (idx % 4 == 0):
            chord_anchors.append(
                TimeSlice(
                    time_sec=bc["time"],
                    pitches=get_chord_pitches_for_difficulty(c_name, difficulty),
                    label=c_name,
                )
            )
            prev_chord = c_name

    merged: list[TimeSlice] = list(chord_anchors)
    for ls in lead_slices:
        # N'insérer le riff mélodique que s'il ne tombe pas en collision immédiate (< 0.24s) avec un accord posé
        if all(abs(ls.time_sec - ca.time_sec) >= 0.24 for ca in chord_anchors):
            merged.append(ls)

    merged.sort(key=lambda s: s.time_sec)
    return merged


if __name__ == "__main__":
    test_audio = "/home/yacine/Downloads/Dire Straits - Sultans Of Swing.mp3"
    if not os.path.exists(test_audio):
        test_audio = "/home/yacine/Documents/GuitarJamAi/guitar_capture.wav"
    if os.path.exists(test_audio):
        for m in ("chords", "lead", "full"):
            print(f"\n🎸 Test mode='{m}' sur {os.path.basename(test_audio)}...")
            sl = transcribe_audio_to_slices(test_audio, difficulty="medium", mode=m)
            print(f"✅ {len(sl)} étapes extraites :")
            for s in sl[:8]:
                print(f"  t={s.time_sec:5.2f}s [{s.label}] -> {s.pitches}")
