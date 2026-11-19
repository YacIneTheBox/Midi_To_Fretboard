import unittest

import numpy as np

from midi_parser import Note
from parts import FEATURE_NAMES, note_features, split_parts


def col(name):
    return FEATURE_NAMES.index(name)


class TestParts(unittest.TestCase):
    def setUp(self):
        # Accord Do-Mi tenu + mélodie Sol-La au-dessus
        self.notes = [Note(0.0, 1.0, 48), Note(0.0, 1.0, 52), Note(0.0, 0.4, 67), Note(0.5, 0.9, 69)]
        self.X = note_features(self.notes)

    def test_shape_and_empty(self):
        self.assertEqual(self.X.shape, (4, len(FEATURE_NAMES)))
        self.assertEqual(note_features([]).shape, (0, len(FEATURE_NAMES)))

    def test_chord_position(self):
        self.assertEqual(self.X[2, col("group_size")], 3)
        self.assertEqual(self.X[2, col("is_top")], 1)
        self.assertEqual(self.X[0, col("is_bottom")], 1)
        self.assertEqual(self.X[0, col("rank_top")], 2)

    def test_melodic_neighbours(self):
        self.assertEqual(self.X[3, col("prev_interval")], 2)   # La après Sol : seconde
        self.assertEqual(self.X[3, col("n_sounding")], 2)      # Do et Mi tiennent encore

    def test_split(self):
        solo, comp = split_parts(self.notes, np.array([0.1, 0.2, 0.9, 0.8]))
        self.assertEqual([n.pitch for n in solo], [67, 69])
        self.assertEqual([n.pitch for n in comp], [48, 52])


if __name__ == "__main__":
    unittest.main()
