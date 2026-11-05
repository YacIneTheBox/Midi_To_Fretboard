import struct
from dataclasses import dataclass
from constraints import DIFFICULTY_PROFILES, simplify_chord_pitches


@dataclass(frozen=True)
class TimeSlice:
    """Représente un instant temporel (accord ou note isolée) extrait d'un fichier MIDI."""
    time_sec: float
    pitches: list[int]
    label: str = ""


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


def parse_midi_file(
    filepath: str,
    time_window_sec: float | None = None,
    ignore_drums: bool = True,
    difficulty: str = "hard",
) -> list[TimeSlice]:
    """
    Lit un fichier MIDI standard (.mid/.midi, Format 0 ou Format 1 multi-pistes)
    et regroupe les notes jouées simultanément sous forme de liste de TimeSlice.

    Si `difficulty` est 'easy' ou 'medium', réduit automatiquement la densité
    de notes par seconde (via `min_step_interval_sec`) et conserve la mélodie
    (Skyline) + la basse pour éviter les passages injouables trop rapides.
    """
    profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["hard"])
    window = time_window_sec if time_window_sec is not None else profile["min_step_interval_sec"]
    max_notes = profile["max_notes_per_chord"]

    with open(filepath, "rb") as f:
        data = f.read()

    if data[:4] != b"MThd":
        raise ValueError(f"Fichier MIDI invalide : en-tête MThd manquant dans {filepath}")

    header_len = struct.unpack(">I", data[4:8])[0]
    fmt, num_tracks, division = struct.unpack(">HHH", data[8:14])
    offset = 8 + header_len

    ticks_per_beat = division if not (division & 0x8000) else 480

    tempo_changes: list[tuple[int, int]] = [(0, 500_000)]
    raw_note_events: list[tuple[int, int]] = []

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
                    tempo_us = (
                        (meta_bytes[0] << 16) | (meta_bytes[1] << 8) | meta_bytes[2]
                    )
                    tempo_changes.append((current_tick, tempo_us))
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

            if msg_type == 0x90:  # Note On
                if t_offset + 2 > len(track_data):
                    break
                pitch = track_data[t_offset]
                velocity = track_data[t_offset + 1]
                t_offset += 2
                if velocity > 0 and not (ignore_drums and channel == 9):
                    raw_note_events.append((current_tick, pitch))
            elif msg_type in (0x80, 0xA0, 0xB0, 0xE0):
                t_offset += 2
            elif msg_type in (0xC0, 0xD0):
                t_offset += 1
            else:
                break

    if not raw_note_events:
        return []

    tempo_changes.sort(key=lambda x: x[0])

    note_on_events: list[tuple[float, int]] = [
        (_ticks_to_seconds(tick, tempo_changes, ticks_per_beat), pitch)
        for tick, pitch in raw_note_events
    ]
    note_on_events.sort(key=lambda x: (x[0], x[1]))

    slices: list[TimeSlice] = []
    current_group_start = note_on_events[0][0]
    current_pitches: list[int] = [note_on_events[0][1]]

    for time_sec, pitch in note_on_events[1:]:
        if time_sec - current_group_start <= window:
            current_pitches.append(pitch)
        else:
            slices.append(
                TimeSlice(
                    time_sec=round(current_group_start, 3),
                    pitches=simplify_chord_pitches(current_pitches, max_notes),
                )
            )
            current_group_start = time_sec
            current_pitches = [pitch]

    slices.append(
        TimeSlice(
            time_sec=round(current_group_start, 3),
            pitches=simplify_chord_pitches(current_pitches, max_notes),
        )
    )

    return slices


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
