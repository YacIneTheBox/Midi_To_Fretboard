import itertools
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from fretboard import Fretboard, FretPosition, TUNING_PRESETS
from constraints import is_playable, generate_valid_voicings, simplify_chord_pitches
from cost_model import transition_cost, static_voicing_cost
from fingering import assign_fingers
from solver import solve, solve_with_details
from midi_parser import create_sample_midi, parse_midi_file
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

    def test_difficulty_easy_limits_notes_per_chord(self):
        fb = Fretboard()
        voicings = generate_valid_voicings([48, 52, 55, 60, 64], fb, difficulty="easy")
        self.assertTrue(len(voicings) > 0)
        for v in voicings:
            self.assertLessEqual(len(v), 2)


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
        from cost_model import GUITAR_PROFILES
        chords = [[48, 52, 55], [45, 52, 57], [50, 53, 57], [43, 47, 55], [64]]
        cands = [generate_valid_voicings(ch, self.fb, difficulty="hard") for ch in chords]
        for guitar in ("folk", "classical"):
            prof = GUITAR_PROFILES[guitar]
            r_vec = solve_with_details(cands, guitar=guitar)
            r_ref = solve_with_details(
                cands,
                cost_fn=lambda a, b, w=prof["transition"]: transition_cost(a, b, w),
                static_cost_fn=lambda v, w=prof["static"]: static_voicing_cost(v, w),
                hand_model=prof["hand_model"],
            )
            if not prof["hand_model"]:
                self.assertAlmostEqual(r_vec.total_cost, r_ref.total_cost, places=6)
                self.assertEqual(r_vec.path, r_ref.path)
            else:
                self.assertEqual(len(r_vec.path), len(chords))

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

    def test_crf_gradient_matches_finite_differences(self):
        try:
            from scipy.optimize import check_grad
        except ImportError:
            self.skipTest("scipy non installé")
        import numpy as np
        from benchmark.train_crf import _clamp_masks, crf_loss_and_grad

        rng = np.random.default_rng(123)
        ks, kt = 4, 3
        ns = [3, 4, 2, 3]
        piece = {
            "S": [rng.normal(size=(n, ks)) for n in ns],
            "T": [rng.normal(size=(ns[t], ns[t + 1], kt)) for t in range(len(ns) - 1)],
            "M": [np.zeros((ns[t], ns[t + 1])) for t in range(len(ns) - 1)],
            "match": [rng.integers(0, 3, size=n).astype(float) for n in ns],
            "n_ref": 8.0,
        }
        masks = [_clamp_masks(piece)]
        theta = rng.normal(scale=0.3, size=ks + kt)
        err = check_grad(
            lambda x: crf_loss_and_grad(x, [piece], ks, 0.05, masks)[0],
            lambda x: crf_loss_and_grad(x, [piece], ks, 0.05, masks)[1],
            theta,
        )
        self.assertLess(err, 1e-6)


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
            slices = parse_midi_file(mid_file, difficulty="hard")

            self.assertEqual(len(slices), 2)
            self.assertEqual(slices[0].pitches, chords[0])
            self.assertEqual(slices[1].pitches, chords[1])

            fb = Fretboard()
            candidates = [generate_valid_voicings(s.pitches, fb, difficulty="hard") for s in slices]
            solved = solve(candidates)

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


class TestAudioTranscription(unittest.TestCase):
    def test_find_python_with_basic_pitch(self):
        from audio_transcriber import find_python_with_basic_pitch
        py_exec = find_python_with_basic_pitch()
        self.assertIsNotNone(py_exec)
        self.assertTrue(os.path.exists(py_exec))

    def test_transcribe_audio_file_if_available(self):
        test_wav = "/home/yacine/Documents/GuitarJamAi/guitar_capture.wav"
        if os.path.exists(test_wav):
            from audio_transcriber import transcribe_audio_to_slices
            slices = transcribe_audio_to_slices(test_wav, difficulty="easy")
            self.assertTrue(len(slices) > 0)
            for s in slices:
                self.assertLessEqual(len(s.pitches), 2)


if __name__ == "__main__":
    unittest.main()
