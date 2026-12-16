def midi_to_note(midi_num):
    """Convertit un numéro MIDI en nom de note + octave."""
    names = ['C', 'C#', 'D', 'D#', 'E', 'F',
             'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = (midi_num // 12) - 1
    note = names[midi_num % 12]
    return f"{note}{octave}"
