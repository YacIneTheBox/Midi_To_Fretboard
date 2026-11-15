"""
Export MusicXML 3.1 : tablature guitare 6 cordes (corde, case, doigté) avec le rythme.

Si une grille de temps (`rhythm.BeatGrid`) et les instants des tranches sont fournis, les
notes sont calées en mesures avec leurs vraies valeurs (croches, triolets, liaisons…).
Sinon, repli historique : une noire par tranche, 4 par mesure.
"""
from xml.sax.saxutils import escape

from fingering import assign_fingers
from fretboard import FretPosition, STANDARD_TUNING
from rhythm import DIVISIONS, BeatGrid, quantize, split_duration

Voicing = tuple[FretPosition, ...]

_STEP_ALTER = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]


def _midi_to_xml_pitch(midi_num: int) -> tuple[str, int, int]:
    """Retourne (step, alter, octave) pour une note MIDI donnée."""
    octave = (midi_num // 12) - 1
    step, alter = _STEP_ALTER[midi_num % 12]
    return step, alter, octave


def _attributes(tuning, capo: int, beats_per_bar: int, beat_type: int = 4) -> list[str]:
    lines = [
        '      <attributes>',
        f'        <divisions>{DIVISIONS}</divisions>',
        '        <key><fifths>0</fifths></key>',
        f'        <time><beats>{beats_per_bar}</beats><beat-type>{beat_type}</beat-type></time>',
        '        <clef><sign>TAB</sign><line>5</line></clef>',
        '        <staff-details>',
        '          <staff-lines>6</staff-lines>',
    ]
    for s_idx, open_midi in enumerate(tuning):
        step, alter, octave = _midi_to_xml_pitch(open_midi)
        lines.append(f'          <staff-tuning line="{s_idx + 1}">')
        lines.append(f'            <tuning-step>{step}</tuning-step>')
        if alter:
            lines.append(f'            <tuning-alter>{alter}</tuning-alter>')
        lines.append(f'            <tuning-octave>{octave}</tuning-octave>')
        lines.append('          </staff-tuning>')
    if capo > 0:
        lines.append(f'          <capo>{capo}</capo>')
    lines += ['        </staff-details>', '      </attributes>']
    return lines


def _note_xml(pos, finger, tuning, value, chord: bool, tie_start: bool, tie_stop: bool) -> list[str]:
    div, typ, dots, triplet = value
    step, alter, octave = _midi_to_xml_pitch(tuning[pos.string] + pos.fret)
    x = ['      <note>']
    if chord:
        x.append('        <chord/>')
    x += ['        <pitch>', f'          <step>{step}</step>']
    if alter:
        x.append(f'          <alter>{alter}</alter>')
    x += [f'          <octave>{octave}</octave>', '        </pitch>', f'        <duration>{div}</duration>']
    if tie_stop:
        x.append('        <tie type="stop"/>')
    if tie_start:
        x.append('        <tie type="start"/>')
    x.append(f'        <type>{typ}</type>')
    x += ['        <dot/>'] * dots
    if triplet:
        x.append('        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>')
    x += ['        <notations>']
    if tie_stop:
        x.append('          <tied type="stop"/>')
    if tie_start:
        x.append('          <tied type="start"/>')
    x += ['          <technical>', f'            <string>{6 - pos.string}</string>', f'            <fret>{pos.fret}</fret>']
    if finger > 0:
        x.append(f'            <fingering>{finger}</fingering>')
    x += ['          </technical>', '        </notations>', '      </note>']
    return x


def _rest_xml(value) -> list[str]:
    div, typ, dots, triplet = value
    x = ['      <note>', '        <rest/>', f'        <duration>{div}</duration>', f'        <type>{typ}</type>']
    x += ['        <dot/>'] * dots
    if triplet:
        x.append('        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>')
    x.append('      </note>')
    return x


def _measures_with_rhythm(voicings, times_sec, grid: BeatGrid, tuning, capo, last_duration_sec, durations_sec):
    events = quantize(list(times_sec), grid, last_duration_sec, durations_sec)
    bar = grid.bar_divs
    shift = 0
    if events and events[0].start_div < 0:  # anacrouse avant le premier temps fort
        shift = -(events[0].start_div // bar) * bar
    total_end = max(e.start_div + e.duration_div for e in events) + shift
    n_bars = max(1, -(-total_end // bar))

    # Contenu par mesure : liste de (début dans la mesure, voicing ou None, durée, liaison entrante)
    per_bar: list[list] = [[] for _ in range(n_bars)]
    for e in events:
        start, remaining, tied = e.start_div + shift, e.duration_div, False
        while remaining > 0:
            b = start // bar
            room = (b + 1) * bar - start
            take = min(room, remaining)
            per_bar[b].append((start - b * bar, voicings[e.index], take, tied, remaining > take))
            start, remaining, tied = start + take, remaining - take, True

    lines = []
    for b, items in enumerate(per_bar):
        lines.append(f'    <measure number="{b + 1}">')
        if b == 0:
            lines += _attributes(tuning, capo, grid.beats_per_bar, grid.beat_type)
            lines += ['      <direction placement="above"><direction-type><metronome>',
                      f'        <beat-unit>quarter</beat-unit><per-minute>{round(grid.bpm)}</per-minute>',
                      '      </metronome></direction-type></direction>']
        cursor = 0
        for offset, voicing, dur, tied_in, tied_out in sorted(items, key=lambda it: it[0]):
            if offset > cursor:
                for v in split_duration(offset - cursor):
                    lines += _rest_xml(v)
            fingers = assign_fingers(voicing)
            parts = split_duration(dur)
            for k, value in enumerate(parts):
                t_stop = tied_in or k > 0
                t_start = tied_out or k < len(parts) - 1
                for n_idx, pos in enumerate(sorted(voicing, key=lambda p: p.string)):
                    lines += _note_xml(pos, fingers.get(pos, 0), tuning, value, n_idx > 0, t_start, t_stop)
            cursor = offset + dur
        if cursor < bar:
            for v in split_duration(bar - cursor):
                lines += _rest_xml(v)
        lines.append('    </measure>')
    return lines


def _measures_legacy(voicings, tuning, capo):
    lines = []
    per_measure = 4
    q = (DIVISIONS, "quarter", 0, False)
    for m_idx in range(max(1, -(-len(voicings) // per_measure))):
        lines.append(f'    <measure number="{m_idx + 1}">')
        if m_idx == 0:
            lines += _attributes(tuning, capo, 4)
        for voicing in voicings[m_idx * per_measure:(m_idx + 1) * per_measure]:
            fingers = assign_fingers(voicing)
            for n_idx, pos in enumerate(sorted(voicing, key=lambda p: p.string)):
                lines += _note_xml(pos, fingers.get(pos, 0), tuning, q, n_idx > 0, False, False)
        lines.append('    </measure>')
    return lines


def export_to_musicxml(
    voicings: list[Voicing],
    filepath: str | None,
    title: str = "Biomechanical Fretboard Arrangement",
    tuning: tuple[int, ...] = STANDARD_TUNING,
    capo: int = 0,
    times_sec: list[float] | None = None,
    grid: BeatGrid | None = None,
    last_duration_sec: float = 1.0,
    durations_sec: list[float | None] | None = None,
) -> str:
    """
    Génère un fichier MusicXML (MuseScore, Guitar Pro, TuxGuitar) : tablature avec cordes,
    cases, doigtés et, si `times_sec` + `grid` sont fournis, le rythme réel en mesures.
    `durations_sec` (durées exactes, MIDI) fait apparaître les silences ; sinon jeu lié.
    """
    effective_tuning = tuple(p + capo for p in tuning)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="3.1">',
        f'  <work><work-title>{escape(title)}</work-title></work>',
        '  <part-list>',
        '    <score-part id="P1">',
        '      <part-name>Guitare (Tablature)</part-name>',
        '    </score-part>',
        '  </part-list>',
        '  <part id="P1">',
    ]
    if voicings and times_sec is not None and grid is not None and len(times_sec) == len(voicings):
        lines += _measures_with_rhythm(voicings, times_sec, grid, effective_tuning, capo, last_duration_sec,
                                       durations_sec)
    else:
        lines += _measures_legacy(voicings, effective_tuning, capo)
    lines += ['  </part>', '</score-partwise>']

    xml_content = "\n".join(lines)
    if filepath:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(xml_content)
    return xml_content
