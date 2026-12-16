import unittest

from constraints import generate_valid_voicings, is_playable
from fretboard import Fretboard, FretPosition
from solver import solve_with_details


def pitches_of(voicing, fb):
    return sorted(fb.tuning[p.string] + p.fret for p in voicing)


class TestExpertRules(unittest.TestCase):
    def setUp(self):
        self.fb = Fretboard()

    def test_open_bass_under_high_melody(self):
        # Mi grave à vide + Si4 (case 7 de la 1re corde) : courant en classique
        v = (FretPosition(0, 0), FretPosition(5, 7))
        self.assertTrue(is_playable(v, max_span=5, fingerstyle=True))
        self.assertFalse(is_playable(v, max_span=4, fingerstyle=False))

    def test_thumb_and_finger_skip_strings(self):
        # Basse sur la 6e corde (case 3) + 2e corde (case 1) : pouce + doigt
        v = (FretPosition(0, 3), FretPosition(4, 1))
        self.assertTrue(is_playable(v, max_span=5, fingerstyle=True))
        self.assertFalse(is_playable(v, max_span=4, fingerstyle=False))

    def test_never_two_notes_on_one_string(self):
        self.assertFalse(is_playable((FretPosition(2, 1), FretPosition(2, 3)), 5, fingerstyle=True))

    def test_exact_notes_kept_when_playable(self):
        # Mi2 + Sol#4 + Mi5 : jouable tel quel → aucune variante déplacée d'une octave
        pitches = [40, 68, 76]
        for v in generate_valid_voicings(pitches, self.fb, difficulty="hard"):
            self.assertEqual(pitches_of(v, self.fb), pitches)

    def test_octave_fallback_when_impossible(self):
        # Mi2 + Mi6 (case 24 n'existe pas) → replié dans la tessiture
        cands = generate_valid_voicings([40, 88], self.fb, difficulty="hard")
        self.assertTrue(cands)
        self.assertTrue(all(max(pitches_of(v, self.fb)) <= 83 for v in cands))

    def test_medium_level_keeps_simple_rules(self):
        cands = generate_valid_voicings([40, 71], self.fb, difficulty="medium")
        self.assertNotIn((FretPosition(0, 0), FretPosition(5, 7)), cands)


class TestPositionStates(unittest.TestCase):
    def test_hand_can_stay_below_lowest_note(self):
        from cost_model import position_states, transition_features
        v7 = (FretPosition(3, 7),)
        v9 = (FretPosition(4, 9),)
        states = position_states([[v7], [v9]])
        self.assertEqual({h for _, h in states[0]}, {4, 5, 6, 7})   # 7 tient dans [h, h+3]
        self.assertEqual({h for _, h in states[1]}, {6, 7, 8, 9})
        # Rester en position VII : aucun déplacement, l'index est 2 cases sous la note
        f = transition_features(v7, v9, 7, 7)
        self.assertEqual(f["jump"], 0.0)
        self.assertEqual(f["hand_offset"], 2.0)

    def test_open_strings_keep_hand(self):
        from cost_model import position_states
        states = position_states([[(FretPosition(3, 5),)], [(FretPosition(5, 0),)]])
        self.assertEqual({h for _, h in states[1]}, {h for _, h in states[0]})

    def test_classical_uses_position_model_by_default(self):
        from cost_model import GUITAR_PROFILES
        self.assertEqual(GUITAR_PROFILES["classical"]["hand_model"], "position")
        fb = Fretboard()
        cands = [generate_valid_voicings(ch, fb, difficulty="hard") for ch in ([55, 59], [57, 60], [59, 62])]
        self.assertEqual(len(solve_with_details(cands, guitar="classical").path), 3)


if __name__ == "__main__":
    unittest.main()
