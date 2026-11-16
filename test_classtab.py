import unittest

from benchmark.classtab import Piece, parse_tab, split_of

TAB = """\
Test piece
tuning: E A D G B E                    Time: 3/8

1   |   .   |   .
E|----------0-------|-12----|
B|--------2---------|-------|
G|*-2---------------|-------|
D|*-----------------|-------|
A|--0===============|-3h5---|
E|------------------|-------|
"""


class TestClasstabParser(unittest.TestCase):
    def test_columns_strings_and_frets(self):
        p = parse_tab(TAB, "anon_test")
        self.assertIsInstance(p, Piece)
        self.assertEqual(p.composer, "anon")
        # corde du code : 0 = Mi grave ; G = 3, A = 1, B = 4, E aigu = 5
        self.assertEqual(p.groups, [[(1, 0), (3, 2)], [(4, 2)], [(5, 0)], [(1, 3), (5, 12)]])  # 3 et 12 : même colonne

    def test_legato_target_dropped(self):
        p = parse_tab(TAB, "x")
        self.assertNotIn((1, 5), [pos for g in p.groups for pos in g])  # 5 après « h »

    def test_pitches_and_labels(self):
        p = parse_tab(TAB, "x")
        pitches, labels = p.pitches_and_labels()[0]
        self.assertEqual(pitches, [45, 57])        # La grave à vide, Sol case 2
        self.assertEqual(labels, {45: 1, 57: 3})

    def test_non_standard_tuning_and_capo_rejected(self):
        self.assertIsNone(parse_tab(TAB.replace("tuning: E A D G B E", "tuning: D A D G B E"), "x"))
        self.assertIsNone(parse_tab(TAB.replace("Time: 3/8", "Capo II"), "x"))
        drop_d = TAB.replace("tuning: E A D G B E                    ", "").replace("E|------------------|", "D|------------------|")
        self.assertIsNone(parse_tab(drop_d, "x"))

    def test_harmonics_and_parentheses_ignored(self):
        tab = TAB.replace("E|----------0-------|-12----|", "E|----------0-------|<12>---|").replace(
            "B|--------2---------|", "B|--------(2)-------|")
        p = parse_tab(tab, "x")
        flat = [pos for g in p.groups for pos in g]
        self.assertNotIn((5, 12), flat)
        self.assertNotIn((4, 2), flat)

    def test_split_is_per_composer(self):
        self.assertEqual(split_of("sor"), split_of("sor"))
        self.assertIn(split_of("giuliani"), ("train", "dev", "test"))


if __name__ == "__main__":
    unittest.main()
