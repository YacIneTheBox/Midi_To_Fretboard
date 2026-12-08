import os
import unittest

import numpy as np

import string_model as sm
from constraints import generate_valid_voicings
from fretboard import Fretboard, FretPosition, STANDARD_TUNING, TUNING_PRESETS
from midi_parser import Note, TimeSlice
from solver import solve_with_details

# Mi4 (64) : corde 5 (1re corde) à vide, corde 4 case 5, corde 3 case 9, corde 2 case 14
ON_3RD_STRING = (0.0, 0.0, 0.0, 0.9, 0.05, 0.05)


class TestStringCost(unittest.TestCase):
    def test_slice_probs_matches_nearest_note_of_same_pitch(self):
        notes = [Note(1.0, 1.5, 64, 1.0, ON_3RD_STRING), Note(1.02, 1.5, 60)]
        slices = [TimeSlice(1.01, [60, 64]), TimeSlice(3.0, [64])]
        per = sm.slice_probs(slices, notes)
        self.assertEqual(per[0], {64: ON_3RD_STRING})  # 60 n'a pas de prédiction
        self.assertEqual(per[1], {})  # trop loin dans le temps

    def test_cost_prefers_predicted_string(self):
        probs = {64: ON_3RD_STRING}
        on_g = sm.string_cost((FretPosition(3, 9),), probs, STANDARD_TUNING)
        open_e = sm.string_cost((FretPosition(5, 0),), probs, STANDARD_TUNING)
        self.assertLess(on_g, open_e)
        self.assertEqual(sm.string_cost((FretPosition(5, 0),), {}, STANDARD_TUNING), 0.0)

    def test_disabled_without_probs_or_with_other_tuning(self):
        slices = [TimeSlice(0.0, [64])]
        self.assertIsNone(sm.step_cost_for(slices, [Note(0.0, 1.0, 64)], STANDARD_TUNING, enabled=True))
        with_probs = [Note(0.0, 1.0, 64, 1.0, ON_3RD_STRING)]
        self.assertIsNotNone(sm.step_cost_for(slices, with_probs, STANDARD_TUNING, enabled=True))
        self.assertIsNone(sm.step_cost_for(slices, with_probs, TUNING_PRESETS["drop_d"], enabled=True))
        # Désactivé par défaut (moins juste que le solveur seul sur la guitare classique)
        self.assertIsNone(sm.step_cost_for(slices, with_probs, STANDARD_TUNING))

    def test_solver_follows_the_sound(self):
        fb = Fretboard()
        slices = [TimeSlice(0.0, [64]), TimeSlice(0.5, [64])]
        cands = [generate_valid_voicings(s.pitches, fb, difficulty="hard") for s in slices]
        plain_string = solve_with_details(cands).path[0][0].string
        # Le son indique une autre corde jouable que celle choisie par le confort seul
        target = next(s for s in (5, 4, 3) if s != plain_string)
        probs = tuple(0.9 if s == target else 0.1 / 5 for s in range(6))
        notes = [Note(s.time_sec, s.time_sec + 0.4, 64, 1.0, probs) for s in slices]
        guided = solve_with_details(cands, step_cost_fn=sm.step_cost_for(slices, notes, fb.tuning, enabled=True)).path
        self.assertEqual({v[0].string for v in guided}, {target})


@unittest.skipUnless(os.path.exists(sm.MODEL_PATH) or os.path.exists(sm.NPZ_MODEL_PATH), "modèle de cordes non entraîné")
class TestStringModelFile(unittest.TestCase):
    def test_predictions_are_valid_distributions(self):
        rng = np.random.default_rng(0)
        cqt = rng.normal(-60, 10, (sm.BPO * sm.N_OCTAVES, 400)).astype(np.float32)
        notes = [Note(0.5, 1.0, 64), Note(1.0, 1.5, 40), Note(1.5, 2.0, 55)]
        probs = sm.predict_probs(cqt, notes)
        self.assertIsNone(probs[1])  # Mi grave : une seule corde possible
        for pr, n in ((probs[0], notes[0]), (probs[2], notes[2])):
            self.assertAlmostEqual(sum(pr), 1.0, places=2)
            impossible = ~sm.playable_strings(n.pitch)
            self.assertTrue(all(p < 1e-6 for p, bad in zip(pr, impossible) if bad))

    @unittest.skipUnless(os.path.exists(sm.MODEL_PATH) and os.path.exists(sm.NPZ_MODEL_PATH), "fichiers .pt/.npz requis")
    def test_npz_inference_matches_pytorch(self):
        import torch

        rng = np.random.default_rng(1)
        cqt = rng.normal(-60, 10, (sm.BPO * sm.N_OCTAVES, 400)).astype(np.float32)
        notes = [Note(0.5, 1.0, 64), Note(1.0, 1.5, 55), Note(1.5, 2.0, 60)]
        net_pt = sm.build_network()
        net_pt.load_state_dict(torch.load(sm.MODEL_PATH, map_location="cpu", weights_only=True))
        net_pt.eval()
        p_pt = sm.predict_probs(cqt, notes, model=net_pt)
        sm._MODEL = None
        p_npz = sm.predict_probs(cqt, notes)
        for a, b in zip(p_pt, p_npz):
            self.assertTrue(np.allclose(a, b, atol=1e-4))

    def test_tuning_estimation_aligns_detuned_signal(self):
        import tempfile
        try:
            import librosa  # noqa: F401
            import soundfile as sf
        except ImportError:
            self.skipTest("librosa/soundfile non installés")
        t = np.arange(sm.SR * 2) / sm.SR
        f_det = 440.0 * (2 ** (0.35 / 12.0))  # La4 (MIDI 69) désaccordé de +35 cents
        y = (np.sin(2 * np.pi * f_det * t) + 0.5 * np.sin(2 * np.pi * 2 * f_det * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "detuned.wav")
            sf.write(wav, y, sm.SR, subtype="FLOAT")
            expected_bin = (69 - sm.LOWEST_MIDI) * 3 + 2
            c_no = sm.compute_cqt_db(wav, estimate_tuning=False).mean(axis=1)
            c_yes = sm.compute_cqt_db(wav, estimate_tuning=True).mean(axis=1)
            self.assertNotEqual(int(np.argmax(c_no)), expected_bin)
            self.assertEqual(int(np.argmax(c_yes)), expected_bin)


if __name__ == "__main__":
    unittest.main()
