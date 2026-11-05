from fretboard import FretPosition, STANDARD_TUNING
from fingering import assign_fingers

Voicing = tuple[FretPosition, ...]

_STEP_ALTER = [
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
]


def _midi_to_xml_pitch(midi_num: int) -> tuple[str, int, int]:
    """Retourne (step, alter, octave) pour une note MIDI donnée."""
    octave = (midi_num // 12) - 1
    step, alter = _STEP_ALTER[midi_num % 12]
    return step, alter, octave


def export_to_musicxml(
    voicings: list[Voicing],
    filepath: str,
    title: str = "Biomechanical Fretboard Arrangement",
    tuning: tuple[int, ...] = STANDARD_TUNING,
    capo: int = 0,
) -> str:
    """
    Génère un fichier MusicXML 3.1 (.musicxml) contenant la tablature guitare 6 cordes
    avec les numéros de cordes, de cases et de doigts (1..4), compatible avec
    MuseScore, Guitar Pro et TuxGuitar.
    """
    effective_tuning = tuple(p + capo for p in tuning)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="3.1">',
        f'  <work><work-title>{title}</work-title></work>',
        '  <part-list>',
        '    <score-part id="P1">',
        '      <part-name>Guitare (Tablature)</part-name>',
        '    </score-part>',
        '  </part-list>',
        '  <part id="P1">',
    ]

    chords_per_measure = 4
    total_measures = max(1, (len(voicings) + chords_per_measure - 1) // chords_per_measure)

    for m_idx in range(total_measures):
        measure_num = m_idx + 1
        lines.append(f'    <measure number="{measure_num}">')

        if measure_num == 1:
            lines.extend([
                '      <attributes>',
                '        <divisions>1</divisions>',
                '        <key><fifths>0</fifths></key>',
                '        <time><beats>4</beats><beat-type>4</beat-type></time>',
                '        <clef><sign>TAB</sign><line>5</line></clef>',
                '        <staff-details>',
                '          <staff-lines>6</staff-lines>',
            ])
            for s_idx, open_midi in enumerate(effective_tuning):
                step, alter, octave = _midi_to_xml_pitch(open_midi)
                line_num = s_idx + 1
                lines.append(f'          <staff-tuning line="{line_num}">')
                lines.append(f'            <tuning-step>{step}</tuning-step>')
                if alter:
                    lines.append(f'            <tuning-alter>{alter}</tuning-alter>')
                lines.append(f'            <tuning-octave>{octave}</tuning-octave>')
                lines.append('          </staff-tuning>')
            if capo > 0:
                lines.append(f'          <capo>{capo}</capo>')
            lines.extend([
                '        </staff-details>',
                '      </attributes>',
            ])

        chunk = voicings[m_idx * chords_per_measure : (m_idx + 1) * chords_per_measure]
        for voicing in chunk:
            finger_map = assign_fingers(voicing)
            sorted_pos = sorted(voicing, key=lambda p: p.string)
            for note_idx, pos in enumerate(sorted_pos):
                midi_pitch = effective_tuning[pos.string] + pos.fret
                step, alter, octave = _midi_to_xml_pitch(midi_pitch)
                guitar_string = 6 - pos.string
                finger = finger_map.get(pos, 0)

                lines.append('      <note>')
                if note_idx > 0:
                    lines.append('        <chord/>')
                lines.append('        <pitch>')
                lines.append(f'          <step>{step}</step>')
                if alter:
                    lines.append(f'          <alter>{alter}</alter>')
                lines.append(f'          <octave>{octave}</octave>')
                lines.append('        </pitch>')
                lines.append('        <duration>1</duration>')
                lines.append('        <type>quarter</type>')
                lines.append('        <notations>')
                lines.append('          <technical>')
                lines.append(f'            <string>{guitar_string}</string>')
                lines.append(f'            <fret>{pos.fret}</fret>')
                if finger > 0:
                    lines.append(f'            <fingering>{finger}</fingering>')
                lines.append('          </technical>')
                lines.append('        </notations>')
                lines.append('      </note>')

        lines.append('    </measure>')

    lines.extend([
        '  </part>',
        '</score-partwise>',
    ])

    xml_content = "\n".join(lines)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(xml_content)
    return xml_content
