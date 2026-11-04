def note_to_midi(note_name, octave):
    """
    Convertit une note (ex: 'C', 'C#', 'D') + octave en numéro MIDI.
    C4 = 60 par convention.
    """
    notes = {
        'C': 0, 'C#': 1, 'Db': 1,
        'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4, 'Fb': 4, 'E#': 5,
        'F': 5, 'F#': 6, 'Gb': 6,
        'G': 7, 'G#': 8, 'Ab': 8,
        'A': 9, 'A#': 10, 'Bb': 10,
        'B': 11, 'Cb': 11, 'B#': 0
    }
    return notes[note_name] + (octave + 1) * 12


def midi_to_note(midi_num):
    """Convertit un numéro MIDI en nom de note + octave."""
    names = ['C', 'C#', 'D', 'D#', 'E', 'F',
             'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = (midi_num // 12) - 1
    note = names[midi_num % 12]
    return f"{note}{octave}"


if __name__ == "__main__":
    print(note_to_midi('F', 4))
    print(note_to_midi('A', 4))
    print(note_to_midi('C', 4))
    print(note_to_midi('E', 4))
