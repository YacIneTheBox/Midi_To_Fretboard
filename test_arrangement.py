import os
import tempfile
import unittest

from arrangement import arrange_notes, chord_chart, group_notes, thin_density
from constraints import simplify_chord_pitches
from midi_parser import Note, create_sample_midi, parse_midi_notes, parse_midi_file


def run(pitches_times, dur=0.1):
    return [Note(t, t + dur, p) for t, p in pitches_times]


class TestArrangement(unittest.TestCase):
    def test_fast_melody_is_not_merged_into_a_chord(self):
        # Gamme Do-Ré-Mi-Fa en doubles-croches (0,12 s d'écart)
        notes = run([(0.0, 60), (0.12, 62), (0.24, 64), (0.36, 65)])
        for diff in ("easy", "medium", "hard"):
            for s in arrange_notes(notes, difficulty=diff):
                self.assertEqual(len(s.pitches), 1, f"{diff}: {s}")

    def test_hard_keeps_every_note(self):
        notes = run([(i * 0.06, 60 + i) for i in range(10)])
        slices = arrange_notes(notes, difficulty="hard")
        self.assertEqual([p for s in slices for p in s.pitches], list(range(60, 70)))

    def test_easy_thins_density_keeping_strongest(self):
        notes = [Note(0.0, 1.0, 60, 1.0), Note(0.1, 0.15, 62, 0.2), Note(0.5, 1.0, 64, 1.0)]
        slices = arrange_notes(notes, difficulty="easy")
        self.assertEqual([s.pitches for s in slices], [[60], [64]])

    def test_strummed_chord_is_grouped(self):
        notes = run([(0.0, 40), (0.01, 47), (0.02, 52), (0.03, 56), (0.04, 59), (0.045, 64)])
        self.assertEqual(len(group_notes(notes)), 1)

    def test_thin_density_disabled_when_zero(self):
        groups = [[n] for n in run([(0.0, 60), (0.01, 61)])]
        self.assertEqual(len(thin_density(groups, 0.0)), 2)

    def test_chord_chart_skips_unknown_and_repeats(self):
        chart = chord_chart(
            [{"time": 0, "chord": "G"}, {"time": 1, "chord": "G"}, {"time": 2, "chord": "Xyz"},
             {"time": 3, "chord": "C"}],
            "hard",
        )
        self.assertEqual([s.label for s in chart], ["G", "C"])
        self.assertEqual(chart[0].pitches[0], 43)  # Sol grave à la basse (plus de G/B)


class TestSimplify(unittest.TestCase):
    def test_semitones_are_kept(self):
        self.assertEqual(simplify_chord_pitches([48, 52, 55, 59, 60], 6), [48, 52, 55, 59, 60])

    def test_inner_notes_are_spread(self):
        # basse 40, mélodie 64, internes 45 50 55 59 → on en garde 2 réparties (50, 59)
        self.assertEqual(simplify_chord_pitches([40, 45, 50, 55, 59, 64], 4), [40, 50, 59, 64])


class TestMidiNotes(unittest.TestCase):
    def test_note_offs_and_durations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.mid")
            create_sample_midi(path, [[60, 64], [62]])
            notes = parse_midi_notes(path)
            self.assertEqual([(n.pitch, round(n.start, 3), round(n.end, 3)) for n in notes],
                             [(60, 0.0, 0.5), (64, 0.0, 0.5), (62, 0.5, 1.0)])
            self.assertEqual([s.pitches for s in parse_midi_file(path, difficulty="easy")],
                             [[60, 64], [62]])


if __name__ == "__main__":
    unittest.main()
