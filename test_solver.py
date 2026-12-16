import itertools
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from fretboard import Fretboard, FretPosition
from constraints import is_playable, generate_valid_voicings
from cost_model import transition_cost, static_voicing_cost
from fingering import assign_fingers
from solver import solve_with_details
from arrangement import arrange_notes
from midi_parser import create_sample_midi, parse_midi_notes
from tab_exporter import format_ascii_tab, export_to_json
from musicxml_exporter import export_to_musicxml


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
        blocked_open = (
            FretPosition(0, 1),
            FretPosition(1, 3),
            FretPosition(2, 3),
            FretPosition(3, 2),
            FretPosition(4, 1),
            FretPosition(5, 0),
        )
        self.assertFalse(is_playable(blocked_open))

    def test_difficulty_medium_limits_notes_per_chord(self):
        fb = Fretboard()
        voicings = generate_valid_voicings([48, 52, 55, 60, 64], fb, difficulty="medium")
        self.assertTrue(len(voicings) > 0)
        for v in voicings:
            self.assertLessEqual(len(v), 3)


class TestFingeringAndTunings(unittest.TestCase):
    def test_open_c_major_fingering(self):
        c_open = (
            FretPosition(1, 3),
            FretPosition(2, 2),
            FretPosition(3, 0),
            FretPosition(4, 1),
            FretPosition(5, 0),
        )
        f_map = assign_fingers(c_open)
        self.assertEqual(f_map[FretPosition(4, 1)], 1)  # Index
        self.assertEqual(f_map[FretPosition(2, 2)], 2)  # Majeur
        self.assertEqual(f_map[FretPosition(1, 3)], 3)  # Annulaire
        self.assertEqual(f_map[FretPosition(3, 0)], 0)  # Vide

    def test_f_barre_fingering(self):
        f_barre = (
            FretPosition(0, 1),
            FretPosition(1, 3),
            FretPosition(2, 3),
            FretPosition(3, 2),
            FretPosition(4, 1),
            FretPosition(5, 1),
        )
        f_map = assign_fingers(f_barre)
        self.assertEqual(f_map[FretPosition(0, 1)], 1)
        self.assertEqual(f_map[FretPosition(4, 1)], 1)
        self.assertEqual(f_map[FretPosition(5, 1)], 1)
        self.assertEqual(f_map[FretPosition(3, 2)], 2)

    def test_drop_d_and_capo(self):
        fb_drop_d = Fretboard(tuning="drop_d")
        self.assertIn(FretPosition(0, 0), fb_drop_d.get_positions(38))

        fb_capo2 = Fretboard(tuning="standard", capo=2)
        self.assertIn(FretPosition(0, 0), fb_capo2.get_positions(42))


class TestViterbiSolver(unittest.TestCase):
    def setUp(self):
        self.fb = Fretboard()

    def test_empty_song(self):
        self.assertEqual(solve_with_details([]).path, [])

    def test_single_chord_picks_lowest_static_cost(self):
        v_open = (FretPosition(3, 2), FretPosition(4, 1), FretPosition(5, 0))
        v_high = (FretPosition(1, 12), FretPosition(2, 10), FretPosition(3, 9))
        res = solve_with_details([[v_high, v_open]]).path
        self.assertEqual(res, [v_open])

    def test_impossible_step_raises_value_error(self):
        v1 = (FretPosition(3, 2), FretPosition(4, 1), FretPosition(5, 0))
        with self.assertRaises(ValueError):
            solve_with_details([[v1], []])

    def test_two_chords_prefers_open_am_with_open_a_string(self):
        c_voicings = generate_valid_voicings([48, 52, 55, 60, 64], self.fb)
        am_voicings = generate_valid_voicings([45, 52, 57, 60, 64], self.fb)
        path = solve_with_details([c_voicings, am_voicings]).path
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
            [48, 52, 55],
            [45, 52, 57],
            [50, 53, 57],
            [43, 47, 55],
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

    def test_vectorized_viterbi_matches_reference_across_profiles(self):
        from cost_model import GUITAR_PROFILES, hand_transition_cost, position_states
        chords = [[48, 52, 55], [59], [43, 47, 55]]
        cands = [generate_valid_voicings(ch, self.fb, difficulty="hard")[:6] for ch in chords]

        # Folk : sans modèle de position de main
        prof_folk = GUITAR_PROFILES["folk"]
        r_folk = solve_with_details(cands, guitar="folk")
        min_folk = min(
            sum(static_voicing_cost(v, prof_folk["static"]) for v in path)
            + sum(transition_cost(path[t], path[t + 1], prof_folk["transition"]) for t in range(len(path) - 1))
            for path in itertools.product(*cands)
        )
        self.assertAlmostEqual(r_folk.total_cost, min_folk, places=6)

        # Classique : modèle complet de position de main (position_states + hand_transition_cost)
        prof_cls = GUITAR_PROFILES["classical"]
        r_cls = solve_with_details(cands, guitar="classical")
        states = position_states(cands)
        min_cls = min(
            sum(static_voicing_cost(st[0], prof_cls["static"]) for st in path)
            + sum(hand_transition_cost(path[t], path[t + 1], prof_cls["transition"]) for t in range(len(path) - 1))
            for path in itertools.product(*states)
        )
        self.assertAlmostEqual(r_cls.total_cost, min_cls, places=6)
        self.assertEqual(len(r_cls.path), 3)

    def test_time_dependent_transition_penalizes_fast_jumps(self):
        from cost_model import transition_features
        a = (FretPosition(5, 1),)
        b = (FretPosition(5, 10),)
        f_fast = transition_features(a, b, dt=0.05)
        f_slow = transition_features(a, b, dt=2.0)
        self.assertGreater(f_fast["jump_fast"], f_slow["jump_fast"] * 10)
        self.assertGreater(f_fast["centroid_fast"], f_slow["centroid_fast"] * 10)

    def test_sustain_cut_detects_and_avoids_choking_ringing_string(self):
        from cost_model import ringing_pitches_per_step, transition_features
        from midi_parser import Note, TimeSlice
        # Mi2 (40) tenu 1.0s, suivi à t=0.2s par La2 (45 : corde 0 case 5 coupe Mi2, corde 1 case 0 le laisse sonner)
        notes = [Note(0.0, 1.0, 40), Note(0.2, 0.6, 45)]
        slices = [TimeSlice(0.0, [40], duration_sec=1.0), TimeSlice(0.2, [45], duration_sec=0.4)]
        ringing = ringing_pitches_per_step(slices, notes)
        self.assertEqual(ringing, [frozenset({40})])
        f_cut = transition_features((FretPosition(0, 0),), (FretPosition(0, 5),),
                                    sustain_pitches=ringing[0], tuning=self.fb.tuning)
        f_keep = transition_features((FretPosition(0, 0),), (FretPosition(1, 0),),
                                     sustain_pitches=ringing[0], tuning=self.fb.tuning)
        self.assertEqual(f_cut["sustain_cut"], 1.0)
        self.assertEqual(f_keep["sustain_cut"], 0.0)


class TestPhase4MidiAndExporter(unittest.TestCase):
    def test_midi_roundtrip_and_exports_json_and_musicxml(self):
        chords = [
            [48, 52, 55, 60, 64],
            [45, 52, 57, 60, 64],
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            mid_file = os.path.join(tmpdir, "test.mid")
            json_file = os.path.join(tmpdir, "out.json")
            xml_file = os.path.join(tmpdir, "out.musicxml")

            create_sample_midi(mid_file, chords)
            slices = arrange_notes(parse_midi_notes(mid_file), difficulty="hard")

            self.assertEqual(len(slices), 2)
            self.assertEqual(slices[0].pitches, chords[0])
            self.assertEqual(slices[1].pitches, chords[1])

            fb = Fretboard()
            candidates = [generate_valid_voicings(s.pitches, fb, difficulty="hard") for s in slices]
            solved = solve_with_details(candidates).path

            tab = format_ascii_tab(solved, labels=["C", "Am"])
            self.assertIn("e|", tab)
            self.assertIn("E|", tab)

            payload = export_to_json(solved, json_file, labels=["C", "Am"])
            self.assertEqual(payload["num_steps"], 2)
            self.assertIn("finger", payload["sequence"][0]["positions"][0])

            xml_str = export_to_musicxml(solved, xml_file)
            root = ET.fromstring(xml_str)
            self.assertEqual(root.tag, "score-partwise")
            self.assertTrue(len(root.findall(".//fret")) > 0)
            self.assertTrue(len(root.findall(".//fingering")) > 0)


if __name__ == "__main__":
    unittest.main()
