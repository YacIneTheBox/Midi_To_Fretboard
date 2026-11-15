import struct

import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Note:
    """Une note transcrite ou lue dans un MIDI : début/fin en secondes, vélocité 0..1."""
    start: float
    end: float
    pitch: int
    velocity: float = 1.0
    # Audio seulement : probabilité de chaque corde d'après le son (string_model.py), 0 = Mi grave
    string_probs: tuple[float, ...] | None = None


@dataclass(frozen=True)
class TimeSlice:
    """Représente un instant temporel (accord ou note isolée) extrait d'un fichier MIDI."""
    time_sec: float
    pitches: list[int]
    label: str = ""
    duration_sec: float = 0.0  # durée de la note la plus longue de la tranche (0 = inconnue)


def _read_varlen(data: bytes, offset: int) -> tuple[int, int]:
    """Lit un entier à longueur variable (Variable-Length Quantity) de la norme MIDI."""
    value = 0
    while offset < len(data):
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            break
    return value, offset


def _write_varlen(value: int) -> bytes:
    """Encode un entier en Variable-Length Quantity (VLQ) pour un fichier MIDI."""
    buffer = [value & 0x7F]
    value >>= 7
    while value > 0:
        buffer.append((value & 0x7F) | 0x80)
        value >>= 7
    buffer.reverse()
    return bytes(buffer)


def _ticks_to_seconds(
    tick: int,
    tempo_changes: list[tuple[int, int]],
    ticks_per_beat: int,
) -> float:
    """Convertit un tick MIDI absolu en secondes en tenant compte de la Tempo Map complète."""
    total_sec = 0.0
    prev_tick = 0
    current_tempo = 500_000  # 120 BPM par défaut

    for change_tick, new_tempo in tempo_changes:
        if tick <= change_tick:
            break
        delta = change_tick - prev_tick
        total_sec += (delta / ticks_per_beat) * (current_tempo / 1_000_000.0)
        prev_tick = change_tick
        current_tempo = new_tempo

    remaining_ticks = tick - prev_tick
    total_sec += (remaining_ticks / ticks_per_beat) * (current_tempo / 1_000_000.0)
    return total_sec


def parse_midi_notes(filepath: str, ignore_drums: bool = True) -> list[Note]:
    """
    Lit un fichier MIDI standard (.mid/.midi, Format 0 ou 1 multi-pistes) et retourne
    toutes les notes avec leur début, leur fin (Note Off) et leur vélocité, en secondes.
    """
    return read_midi(filepath, ignore_drums)[0]


def read_midi(filepath: str, ignore_drums: bool = True):
    """
    Notes + grille de temps exacte (rhythm.BeatGrid) du fichier : une noire par temps, d'après
    la carte des tempos et la première signature rythmique. Grille None si le fichier est en
    division SMPTE (pas de notion de noire) ou s'il n'a aucune note.
    """
    with open(filepath, "rb") as f:
        data = f.read()

    if data[:4] != b"MThd":
        raise ValueError(f"Fichier MIDI invalide : en-tête MThd manquant dans {filepath}")

    header_len = struct.unpack(">I", data[4:8])[0]
    _fmt, num_tracks, division = struct.unpack(">HHH", data[8:14])
    offset = 8 + header_len

    if division & 0x8000:
        # Division SMPTE : -fps (octet haut signé) × ticks par image
        fps = 256 - (division >> 8)
        ticks_per_frame = division & 0xFF
        ticks_per_beat = None
        smpte_tick_sec = 1.0 / (fps * ticks_per_frame)
    else:
        ticks_per_beat = division
        smpte_tick_sec = None

    tempo_changes: list[tuple[int, int]] = [(0, 500_000)]
    time_signatures: list[tuple[int, int, int]] = []  # (tick, numérateur, dénominateur)
    raw_notes: list[tuple[int, int, int, int]] = []  # (start_tick, end_tick, pitch, velocity)

    for _ in range(num_tracks):
        if offset + 8 > len(data):
            break
        chunk_type = data[offset : offset + 4]
        chunk_len = struct.unpack(">I", data[offset + 4 : offset + 8])[0]
        track_data = data[offset + 8 : offset + 8 + chunk_len]
        offset += 8 + chunk_len

        if chunk_type != b"MTrk":
            continue

        t_offset = 0
        current_tick = 0
        running_status = 0
        active: dict[tuple[int, int], list[tuple[int, int]]] = {}

        def note_off(channel: int, pitch: int, tick: int) -> None:
            stack = active.get((channel, pitch))
            if stack:
                start_tick, vel = stack.pop(0)
                raw_notes.append((start_tick, max(tick, start_tick), pitch, vel))

        while t_offset < len(track_data):
            delta_ticks, t_offset = _read_varlen(track_data, t_offset)
            current_tick += delta_ticks

            if t_offset >= len(track_data):
                break

            peek_byte = track_data[t_offset]

            if peek_byte == 0xFF:  # Meta Event
                t_offset += 1
                if t_offset >= len(track_data):
                    break
                meta_type = track_data[t_offset]
                t_offset += 1
                meta_len, t_offset = _read_varlen(track_data, t_offset)
                meta_bytes = track_data[t_offset : t_offset + meta_len]
                t_offset += meta_len
                if meta_type == 0x51 and len(meta_bytes) == 3:
                    tempo_us = (meta_bytes[0] << 16) | (meta_bytes[1] << 8) | meta_bytes[2]
                    tempo_changes.append((current_tick, tempo_us))
                elif meta_type == 0x58 and len(meta_bytes) >= 2:
                    time_signatures.append((current_tick, meta_bytes[0], 2 ** meta_bytes[1]))
                continue

            if peek_byte in (0xF0, 0xF7):  # SysEx Event
                t_offset += 1
                sysex_len, t_offset = _read_varlen(track_data, t_offset)
                t_offset += sysex_len
                continue

            if peek_byte >= 0x80:
                status = peek_byte
                running_status = status
                t_offset += 1
            else:
                status = running_status

            msg_type = status & 0xF0
            channel = status & 0x0F

            if msg_type in (0x80, 0x90):
                if t_offset + 2 > len(track_data):
                    break
                pitch = track_data[t_offset]
                velocity = track_data[t_offset + 1]
                t_offset += 2
                if ignore_drums and channel == 9:
                    continue
                if msg_type == 0x90 and velocity > 0:
                    active.setdefault((channel, pitch), []).append((current_tick, velocity))
                else:
                    note_off(channel, pitch, current_tick)
            elif msg_type in (0xA0, 0xB0, 0xE0):
                t_offset += 2
            elif msg_type in (0xC0, 0xD0):
                t_offset += 1
            else:
                break

        # Notes jamais relâchées : fermées en fin de piste
        for (channel, pitch), stack in active.items():
            for start_tick, vel in stack:
                raw_notes.append((start_tick, max(current_tick, start_tick), pitch, vel))

    tempo_changes.sort(key=lambda x: x[0])

    def to_sec(tick: int) -> float:
        if smpte_tick_sec is not None:
            return tick * smpte_tick_sec
        return _ticks_to_seconds(tick, tempo_changes, ticks_per_beat)

    notes = [
        Note(start=to_sec(s), end=to_sec(e), pitch=p, velocity=v / 127.0)
        for s, e, p, v in raw_notes
    ]
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes, _beat_grid(raw_notes, time_signatures, tempo_changes, ticks_per_beat, to_sec)


def _beat_grid(raw_notes, time_signatures, tempo_changes, ticks_per_beat, to_sec):
    from rhythm import BeatGrid, check_time_signature

    if not raw_notes or not ticks_per_beat:
        return None
    num, den = 4, 4
    if time_signatures:
        _, n, d = min(time_signatures)  # première signature ; les changements ne sont pas gérés
        try:
            check_time_signature(n, d)
            num, den = n, d
        except ValueError:
            pass
    last_tick = max(e for _, e, _, _ in raw_notes)
    end_tick = (last_tick // ticks_per_beat + 2) * ticks_per_beat
    # Chaque temps + chaque changement de tempo : la conversion temps → position reste exacte
    ticks = sorted({k * ticks_per_beat for k in range(end_tick // ticks_per_beat)}
                   | {t for t, _ in tempo_changes if 0 < t < end_tick})
    beats = np.asarray([to_sec(t) for t in ticks])
    keep = np.concatenate(([True], np.diff(beats) > 0))  # tempos en double au même tick
    ticks = np.asarray(ticks)[keep]
    return BeatGrid(beats=beats[keep], beats_per_bar=num, first_downbeat_index=0, beat_type=den,
                    positions=ticks / ticks_per_beat)


def parse_midi_file(
    filepath: str,
    time_window_sec: float | None = None,
    ignore_drums: bool = True,
    difficulty: str = "hard",
    mode: str = "full",
) -> list[TimeSlice]:
    """
    Lit un fichier MIDI et le convertit en tranches jouables (TimeSlice).

    `time_window_sec` : fenêtre de regroupement des notes en accord (défaut 50 ms).
    La difficulté ne fusionne plus les notes rapides : elle en retire (voir arrangement.py).
    """
    from arrangement import CHORD_WINDOW_SEC, arrange_notes

    notes = parse_midi_notes(filepath, ignore_drums=ignore_drums)
    return arrange_notes(
        notes,
        difficulty=difficulty,
        mode=mode,
        chord_window_sec=time_window_sec if time_window_sec is not None else CHORD_WINDOW_SEC,
    )


def create_sample_midi(
    filepath: str,
    chords_pitches: list[list[int]],
    ticks_per_beat: int = 480,
) -> None:
    """Génère un fichier MIDI standard (.mid) à partir d'une séquence d'accords."""
    track_events = bytearray()

    for chord in chords_pitches:
        if not chord:
            continue
        for pitch in chord:
            track_events.extend(_write_varlen(0))
            track_events.extend(bytes([0x90, pitch, 90]))

        for idx, pitch in enumerate(chord):
            delta = ticks_per_beat if idx == 0 else 0
            track_events.extend(_write_varlen(delta))
            track_events.extend(bytes([0x80, pitch, 0]))

    track_events.extend(_write_varlen(0))
    track_events.extend(bytes([0xFF, 0x2F, 0x00]))

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    track_chunk = b"MTrk" + struct.pack(">I", len(track_events)) + bytes(track_events)

    with open(filepath, "wb") as f:
        f.write(header + track_chunk)
