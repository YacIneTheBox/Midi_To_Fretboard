import itertools
import os
import tempfile
import unittest
from fretboard import Fretboard, FretPosition
from constraints import is_playable, generate_valid_voicings
from cost_model import transition_cost, static_voicing_cost
from solver import solve, solve_with_details
from midi_parser import create_sample_midi, parse_midi_file
from tab_exporter import format_ascii_tab, export_to_json


class TestConstraints(unittest.TestCase):
    def test_string_collision_rejected(self):
        voicing = (FretPosition(0, 1), FretPosition(0, 3))
        self.assertFalse(is_playable(voicing))

    def test_excessive_stretch_rejected(self):
        voicing = (FretPosition(0, 1), FretPosition(1, 7))
        self.assertFalse(is_playable(voicing))

    def test_valid_barre_chord_accepted(self):
        f_major_barre = (
            FretPosition(0, 1),
            FretPosition(1, 3),
            FretPosition(2, 3),
            FretPosition(3, 2),
            FretPosition(4, 1),
            FretPosition(5, 1),
        )
        self.assertTrue(is_playable(f_major_barre))

    def test_invalid_five_independent_fingers_rejected(self):
        impossible_barre = (
            FretPosition(0, 1),
            FretPosition(1, 2),
            FretPosition(2, 3),
            FretPosition(3, 4),
            FretPosition(4, 5),
        )
        self.assertFalse(is_playable(impossible_barre))

    def test_barre_blocking_higher_open_string_rejected(self):
        # 5 notes frettées avec un barré commençant corde 0 case 1, mais corde 5 à vide (0)
        blocked_open = (
            FretPosition(0, 1),
            FretPosition(1, 3),
            FretPosition(2, 3),
            FretPosition(3, 2),
            FretPosition(4, 1),
            FretPosition(5, 0),
        )
        self.assertFalse(is_playable(blocked_open))


class TestViterbiSolver(unittest.TestCase):
    def setUp(self):
        self.fb = Fretboard()

    def test_empty_song(self):
        self.assertEqual(solve([]), [])

    def test_single_chord_picks_lowest_static_cost(self):
        v_open = (FretPosition(3, 2), FretPosition(4, 1), FretPosition(5, 0))
        v_high = (FretPosition(1, 12), FretPosition(2, 10), FretPosition(3, 9))
        res = solve([[v_high, v_open]])
        self.assertEqual(res, [v_open])

    def test_impossible_step_raises_value_error(self):
        v1 = (FretPosition(3, 2), FretPosition(4, 1), FretPosition(5, 0))
        with self.assertRaises(ValueError):
            solve([[v1], []])

    def test_two_chords_prefers_open_am_with_open_a_string(self):
        c_voicings = generate_valid_voicings([48, 52, 55, 60, 64], self.fb)
        am_voicings = generate_valid_voicings([45, 52, 57, 60, 64], self.fb)
        path = solve([c_voicings, am_voicings])
        expected_am = (
            FretPosition(1, 0),
            FretPosition(2, 2),
            FretPosition(3, 2),
            FretPosition(4, 1),
            FretPosition(5, 0),
        )
        self.assertEqual(path[1], expected_am)

    def test_viterbi_matches_brute_force_global_optimum(self):
        chords_midi = [
            [48, 52, 55],  # C
            [45, 52, 57],  # Am
            [50, 53, 57],  # Dm
            [43, 47, 55],  # G
        ]

        song_candidates = [
            generate_valid_voicings(pitches, self.fb) for pitches in chords_midi
        ]

        viterbi_res = solve_with_details(song_candidates)

        min_brute_cost = float("inf")
        for candidate_path in itertools.product(*song_candidates):
            cost = sum(static_voicing_cost(v) for v in candidate_path) + sum(
                transition_cost(candidate_path[t], candidate_path[t + 1])
                for t in range(len(candidate_path) - 1)
            )
            if cost < min_brute_cost:
                min_brute_cost = cost

        self.assertAlmostEqual(viterbi_res.total_cost, min_brute_cost)
        self.assertEqual(len(viterbi_res.path), 4)


class TestPhase4MidiAndExporter(unittest.TestCase):
    def test_midi_roundtrip_and_export(self):
        chords = [
            [48, 52, 55, 60, 64],
            [45, 52, 57, 60, 64],
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            mid_file = os.path.join(tmpdir, "test.mid")
            json_file = os.path.join(tmpdir, "out.json")

            create_sample_midi(mid_file, chords)
            slices = parse_midi_file(mid_file)

            self.assertEqual(len(slices), 2)
            self.assertEqual(slices[0].pitches, chords[0])
            self.assertEqual(slices[1].pitches, chords[1])

            fb = Fretboard()
            candidates = [generate_valid_voicings(s.pitches, fb) for s in slices]
            solved = solve(candidates)

            tab = format_ascii_tab(solved, labels=["C", "Am"])
            self.assertIn("e|", tab)
            self.assertIn("E|", tab)

            payload = export_to_json(solved, json_file, labels=["C", "Am"])
            self.assertEqual(payload["num_steps"], 2)
            self.assertTrue(os.path.exists(json_file))


if __name__ == "__main__":
    unittest.main()
