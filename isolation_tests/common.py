import math
import os
import struct
import subprocess
import sys
import numpy as np
import soundfile as sf

GUITAR_AI_PYTHON = "/home/yacine/Documents/GuitarJamAi/.venv/bin/python"


def find_python_with_tools() -> str:
    """Trouve l'interpréteur Python ayant basic_pitch, pretty_midi et mir_eval."""
    candidates = [
        GUITAR_AI_PYTHON,
        sys.executable,
        os.path.expanduser("~/.venv/bin/python"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return sys.executable


def _write_varlen(value: int) -> bytes:
    """Encode un entier en longueur variable MIDI (VLV)."""
    buf = bytearray([value & 0x7F])
    value >>= 7
    while value > 0:
        buf.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(buf))


def write_notes_to_midi(
    notes: list[dict],
    output_path: str,
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> None:
    """
    Écrit une liste de notes [{'start': float, 'end': float, 'pitch': int, 'amp'/'vel': float/int}]
    dans un fichier MIDI standard (.mid, format 0) en pur Python sans dépendance externe.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    seconds_per_tick = 60.0 / (bpm * ticks_per_beat)

    events: list[tuple[int, int, int, int]] = []
    # (tick, priority, type, pitch, vel)
    # Type: 0x80 (Note Off) = priority 0, 0x90 (Note On) = priority 1
    for n in notes:
        start_tick = max(0, int(round(n["start"] / seconds_per_tick)))
        end_tick = max(start_tick + 1, int(round(n["end"] / seconds_per_tick)))
        pitch = int(n["pitch"])
        if not (0 <= pitch <= 127):
            continue
        vel = int(n.get("vel", round(n.get("amp", 0.8) * 100)))
        vel = max(1, min(127, vel))
        events.append((start_tick, 1, 0x90, pitch, vel))
        events.append((end_tick, 0, 0x80, pitch, 0))

    events.sort(key=lambda e: (e[0], e[1]))

    track_bytes = bytearray()
    # Tempo meta event (120 BPM = 500,000 micros/quarter)
    micros = int(round(60_000_000.0 / bpm))
    track_bytes.extend(_write_varlen(0))
    track_bytes.extend(bytes([0xFF, 0x51, 0x03, (micros >> 16) & 0xFF, (micros >> 8) & 0xFF, micros & 0xFF]))

    last_tick = 0
    for tick, _, status, pitch, vel in events:
        delta = tick - last_tick
        track_bytes.extend(_write_varlen(delta))
        track_bytes.extend(bytes([status, pitch, vel]))
        last_tick = tick

    # End of Track
    track_bytes.extend(_write_varlen(0))
    track_bytes.extend(bytes([0xFF, 0x2F, 0x00]))

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    track_chunk = b"MTrk" + struct.pack(">I", len(track_bytes)) + bytes(track_bytes)

    with open(output_path, "wb") as f:
        f.write(header + track_chunk)


def midi_to_freq(pitch: int) -> float:
    """Convertit un numéro de note MIDI en fréquence en Hertz."""
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def render_notes_to_wav(
    notes: list[dict],
    output_path: str,
    sr: int = 22050,
    total_duration: float | None = None,
) -> np.ndarray:
    """
    Synthétiseur physique de corde de guitare (Karplus-Strong) en pur NumPy.
    Génère un son de guitare acoustique / classique naturel sans besoin de soundfont ni de DAW.
    """
    if not notes:
        dur = total_duration or 1.0
        wave = np.zeros(int(round(dur * sr)), dtype=np.float32)
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            sf.write(output_path, wave, sr)
        return wave

    max_end = max(n["end"] for n in notes) + 0.8
    if total_duration is not None:
        max_end = max(max_end, total_duration)

    num_samples = int(math.ceil(max_end * sr))
    audio = np.zeros(num_samples, dtype=np.float32)

    for n in notes:
        start_idx = int(round(n["start"] * sr))
        dur_sec = max(0.08, n["end"] - n["start"] + 0.3)
        note_len = int(round(dur_sec * sr))
        if start_idx >= num_samples:
            continue

        freq = midi_to_freq(int(n["pitch"]))
        if freq < 20.0 or freq > sr / 2.2:
            continue

        period = int(round(sr / freq))
        if period < 2:
            continue

        amp = float(n.get("amp", 0.75))
        amp = max(0.1, min(1.0, amp))

        # Algorithme Karplus-Strong
        # Excitation initiale : bruit blanc filtré simulant l'attaque du médiator
        noise = np.random.uniform(-0.5, 0.5, period).astype(np.float32)
        # Filtre passe-bas doux sur l'excitation
        noise = 0.5 * (noise + np.roll(noise, 1))

        string_sound = np.zeros(note_len, dtype=np.float32)
        string_sound[:period] = noise

        # Facteur d'amortissement de la corde (decay)
        decay = 0.992 - (freq / 8000.0) * 0.015
        decay = max(0.965, min(0.996, decay))

        # Boucle de récursion Karplus-Strong
        for i in range(period, note_len):
            string_sound[i] = decay * 0.5 * (string_sound[i - period] + string_sound[i - period - 1])

        # Enveloppe d'extinction douce en fin de note
        fade_len = min(int(0.05 * sr), note_len)
        if fade_len > 0:
            string_sound[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

        actual_len = min(note_len, num_samples - start_idx)
        audio[start_idx : start_idx + actual_len] += amp * string_sound[:actual_len]

    # Normalisation douce pour éviter le clipping
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        audio = (audio / peak) * 0.85

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, audio, sr)

    return audio


def make_ab_stereo(
    audio_ref_path: str,
    notes: list[dict],
    output_path: str,
    sr: int = 22050,
) -> None:
    """
    Génère un fichier stéréo A/B pour écoute au casque :
    - Canal GAUCHE = Audio de référence (ou stem guitare isolé)
    - Canal DROIT  = Notes MIDI détectées et resynthétisées (Karplus-Strong)
    Permet à l'oreille de repérer instantanément toute note hallucinée ou manquante !
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    ref_audio, in_sr = sf.read(audio_ref_path, dtype="float32")
    if ref_audio.ndim > 1:
        ref_mono = np.mean(ref_audio, axis=-1)
    else:
        ref_mono = ref_audio

    # Ré-échantillonnage simple si nécessaire
    if in_sr != sr:
        from scipy.signal import resample
        target_len = int(len(ref_mono) * sr / in_sr)
        ref_mono = resample(ref_mono, target_len).astype(np.float32)

    total_duration = len(ref_mono) / sr
    synth_audio = render_notes_to_wav(notes, output_path=None, sr=sr, total_duration=total_duration)

    min_len = min(len(ref_mono), len(synth_audio))
    ref_norm = ref_mono[:min_len]
    synth_norm = synth_audio[:min_len]

    p_ref = float(np.max(np.abs(ref_norm)))
    if p_ref > 1e-4:
        ref_norm = (ref_norm / p_ref) * 0.80

    p_syn = float(np.max(np.abs(synth_norm)))
    if p_syn > 1e-4:
        synth_norm = (synth_norm / p_syn) * 0.80

    stereo = np.column_stack([ref_norm, synth_norm])
    sf.write(output_path, stereo, sr)


def calculate_note_f1(
    reference_notes: list[dict],
    estimated_notes: list[dict],
    onset_tolerance: float = 0.05,
    eval_octave: bool = True,
) -> dict:
    """
    Calcule Précision, Rappel et F-mesure (F1) objectifs entre deux listes de notes.
    Algorithme d'appariement glouton biparti respectant les standards MIR (mir_eval).
    Évalue également la précision modulo 12 (Chroma) pour détecter les erreurs d'octave !
    """
    n_ref = len(reference_notes)
    n_est = len(estimated_notes)

    if n_ref == 0:
        return {
            "ref_count": 0,
            "est_count": n_est,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "chroma_f1": 0.0,
            "mean_jitter_ms": 0.0,
        }
    if n_est == 0:
        return {
            "ref_count": n_ref,
            "est_count": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "chroma_f1": 0.0,
            "mean_jitter_ms": 0.0,
        }

    # 1. Appariement exact (hauteur exacte + attaque <= onset_tolerance)
    matched_ref = set()
    matched_est = set()
    jitters_ms = []

    # Tri par temps de départ
    sorted_ref = sorted(enumerate(reference_notes), key=lambda x: x[1]["start"])
    sorted_est = sorted(enumerate(estimated_notes), key=lambda x: x[1]["start"])

    for i_est, est in sorted_est:
        best_ref_idx = None
        best_dt = float("inf")
        for i_ref, ref in sorted_ref:
            if i_ref in matched_ref:
                continue
            dt = abs(est["start"] - ref["start"])
            if dt > onset_tolerance:
                if ref["start"] > est["start"] + onset_tolerance:
                    break
                continue
            if est["pitch"] == ref["pitch"] and dt < best_dt:
                best_dt = dt
                best_ref_idx = i_ref

        if best_ref_idx is not None:
            matched_ref.add(best_ref_idx)
            matched_est.add(i_est)
            jitters_ms.append(best_dt * 1000.0)

    correct_exact = len(matched_est)
    prec_exact = correct_exact / n_est if n_est > 0 else 0.0
    rec_exact = correct_exact / n_ref if n_ref > 0 else 0.0
    f1_exact = (
        (2.0 * prec_exact * rec_exact) / (prec_exact + rec_exact)
        if (prec_exact + rec_exact) > 0
        else 0.0
    )

    # 2. Appariement Chroma (Modulo 12) pour diagnostiquer le repliement d'octave
    chroma_f1 = f1_exact
    if eval_octave:
        matched_ref_c = set()
        matched_est_c = set()
        for i_est, est in sorted_est:
            best_ref_idx = None
            best_dt = float("inf")
            for i_ref, ref in sorted_ref:
                if i_ref in matched_ref_c:
                    continue
                dt = abs(est["start"] - ref["start"])
                if dt > onset_tolerance:
                    if ref["start"] > est["start"] + onset_tolerance:
                        break
                    continue
                if (est["pitch"] % 12) == (ref["pitch"] % 12) and dt < best_dt:
                    best_dt = dt
                    best_ref_idx = i_ref

            if best_ref_idx is not None:
                matched_ref_c.add(best_ref_idx)
                matched_est_c.add(i_est)

        c_corr = len(matched_est_c)
        c_prec = c_corr / n_est if n_est > 0 else 0.0
        c_rec = c_corr / n_ref if n_ref > 0 else 0.0
        chroma_f1 = (
            (2.0 * c_prec * c_rec) / (c_prec + c_rec)
            if (c_prec + c_rec) > 0
            else 0.0
        )

    return {
        "ref_count": n_ref,
        "est_count": n_est,
        "correct": correct_exact,
        "precision": round(prec_exact, 4),
        "recall": round(rec_exact, 4),
        "f1": round(f1_exact, 4),
        "chroma_f1": round(chroma_f1, 4),
        "mean_jitter_ms": round(float(np.mean(jitters_ms)), 2) if jitters_ms else 0.0,
    }
