import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class TimeSlice:
    """Représente un instant temporel (accord ou note isolée) extrait d'un fichier MIDI."""
    time_sec: float
    pitches: list[int]
    label: str = ""


def _read_varlen(data: bytes, offset: int) -> tuple[int, int]:
    """Lit un entier à longueur variable (Variable-Length Quantity) de la norme MIDI."""
    value = 0
    while True:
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


def parse_midi_file(filepath: str, time_window_sec: float = 0.05) -> list[TimeSlice]:
    """
    Lit un fichier MIDI standard (.mid) et regroupe les notes jouées simultanément
    (dans une fenêtre de `time_window_sec` secondes) sous forme de liste de TimeSlice.
    """
    with open(filepath, "rb") as f:
        data = f.read()

    if data[:4] != b"MThd":
        raise ValueError(f"Fichier MIDI invalide : en-tête MThd manquant dans {filepath}")

    header_len = struct.unpack(">I", data[4:8])[0]
    fmt, num_tracks, division = struct.unpack(">HHH", data[8:14])
    offset = 8 + header_len

    ticks_per_beat = division
    tempo_us_per_beat = 500_000  # 120 BPM par défaut

    # Liste des événements (time_sec, midi_pitch)
    note_on_events: list[tuple[float, int]] = []

    for _ in range(num_tracks):
        if offset >= len(data):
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

            status = track_data[t_offset]
            if status >= 0x80:
                running_status = status
                t_offset += 1
            else:
                status = running_status

            msg_type = status & 0xF0

            if msg_type == 0x90:  # Note On
                pitch = track_data[t_offset]
                velocity = track_data[t_offset + 1]
                t_offset += 2
                if velocity > 0:
                    time_sec = (current_tick / ticks_per_beat) * (tempo_us_per_beat / 1_000_000.0)
                    note_on_events.append((time_sec, pitch))
            elif msg_type in (0x80, 0xA0, 0xB0, 0xE0):
                t_offset += 2
            elif msg_type in (0xC0, 0xD0):
                t_offset += 1
            elif status == 0xFF:  # Meta Event
                meta_type = track_data[t_offset]
                t_offset += 1
                meta_len, t_offset = _read_varlen(track_data, t_offset)
                meta_bytes = track_data[t_offset : t_offset + meta_len]
                t_offset += meta_len
                if meta_type == 0x51 and len(meta_bytes) == 3:  # Set Tempo
                    tempo_us_per_beat = (
                        (meta_bytes[0] << 16) | (meta_bytes[1] << 8) | meta_bytes[2]
                    )
            elif status in (0xF0, 0xF7):  # SysEx
                sysex_len, t_offset = _read_varlen(track_data, t_offset)
                t_offset += sysex_len
            else:
                break

    if not note_on_events:
        return []

    # Trier tous les événements Note-On par ordre chronologique
    note_on_events.sort(key=lambda x: x[0])

    # Regrouper les notes simultanées dans des tranches temporelles (TimeSlices)
    slices: list[TimeSlice] = []
    current_group_start = note_on_events[0][0]
    current_pitches: list[int] = [note_on_events[0][1]]

    for time_sec, pitch in note_on_events[1:]:
        if time_sec - current_group_start <= time_window_sec:
            current_pitches.append(pitch)
        else:
            slices.append(
                TimeSlice(
                    time_sec=round(current_group_start, 3),
                    pitches=sorted(set(current_pitches)),
                )
            )
            current_group_start = time_sec
            current_pitches = [pitch]

    slices.append(
        TimeSlice(
            time_sec=round(current_group_start, 3),
            pitches=sorted(set(current_pitches)),
        )
    )

    return slices


def create_sample_midi(
    filepath: str,
    chords_pitches: list[list[int]],
    ticks_per_beat: int = 480,
) -> None:
    """
    Génère un fichier MIDI standard (.mid) à partir d'une séquence d'accords
    (1 accord par noire / beat) pour tester le pipeline complet de bout en bout.
    """
    track_events = bytearray()

    for chord in chords_pitches:
        if not chord:
            continue
        # Note On à delta = 0 pour toutes les notes de l'accord
        for pitch in chord:
            track_events.extend(_write_varlen(0))
            track_events.extend(bytes([0x90, pitch, 90]))

        # Note Off après 1 temps (ticks_per_beat) pour la première note, puis 0 pour les suivantes
        for idx, pitch in enumerate(chord):
            delta = ticks_per_beat if idx == 0 else 0
            track_events.extend(_write_varlen(delta))
            track_events.extend(bytes([0x80, pitch, 0]))

    # Fin de piste (End of Track Meta Event)
    track_events.extend(_write_varlen(0))
    track_events.extend(bytes([0xFF, 0x2F, 0x00]))

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    track_chunk = b"MTrk" + struct.pack(">I", len(track_events)) + bytes(track_events)

    with open(filepath, "wb") as f:
        f.write(header + track_chunk)
