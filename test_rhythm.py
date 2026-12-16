import os
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from fretboard import FretPosition
from musicxml_exporter import export_to_musicxml
from midi_parser import read_midi
from rhythm import DIVISIONS, BeatGrid, grid_from_onsets, parse_time_signature, quantize, split_duration


def _write_midi(path, events, tpb=480):
    """events : (delta_ticks, octets) ; une seule piste."""
    def vlq(v):
        out = [v & 0x7F]
        v >>= 7
        while v:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        return bytes(reversed(out))
    track = b"".join(vlq(d) + bytes(e) for d, e in events) + vlq(0) + bytes([0xFF, 0x2F, 0])
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpb) + b"MTrk" + struct.pack(">I", len(track)) + track)


class TestRhythm(unittest.TestCase):
    def setUp(self):
        # Temps de durée variable (rubato)
        self.beats = np.insert(np.cumsum([0.5, 0.55, 0.6, 0.5, 0.45, 0.5, 0.5, 0.5]), 0, 0.0)
        self.grid = BeatGrid(beats=self.beats, beats_per_bar=4, first_downbeat_index=0)
        self.at = lambda x: float(np.interp(x, np.arange(len(self.beats)), self.beats))

    def test_eighths_and_triplets_under_rubato(self):
        pos = [0, 0.5, 1, 1 + 1 / 3, 1 + 2 / 3, 2, 3.02, 4]
        ev = quantize([self.at(p) for p in pos], self.grid)
        self.assertEqual([e.start_div for e in ev], [round(p * DIVISIONS) for p in [0, 0.5, 1, 1 + 1 / 3, 1 + 2 / 3, 2, 3, 4]])
        self.assertEqual([e.duration_div for e in ev][:5], [6, 6, 4, 4, 4])

    def test_same_slot_onsets_are_separated(self):
        ev = quantize([self.at(0), self.at(0.01)], self.grid)
        self.assertLess(ev[0].start_div, ev[1].start_div)

    def test_rest_after_short_note(self):
        times = [self.at(0), self.at(2)]
        legato = quantize(times, self.grid)
        self.assertEqual(legato[0].duration_div, 2 * DIVISIONS)
        detached = quantize(times, self.grid, durations_sec=[self.at(0.5) - self.at(0), None])
        self.assertEqual(detached[0].duration_div, DIVISIONS // 2)
        xml = export_to_musicxml([(FretPosition(5, 0),)] * 2, None, times_sec=times, grid=self.grid,
                                 durations_sec=[self.at(0.5) - self.at(0), None])
        self.assertIn("<rest/>", xml)
        self.assertEqual(set(_bar_totals(xml)), {4 * DIVISIONS})

    def test_split_duration_sums(self):
        for d in (1, 5, 7, 13, 30, 50):
            self.assertEqual(sum(v[0] for v in split_duration(d)), d)

    def test_musicxml_with_rhythm_is_valid_and_measured(self):
        v = (FretPosition(5, 0),)
        times = [self.at(p) for p in (0, 1, 2, 3.5, 5)]
        xml = export_to_musicxml([v] * len(times), None, title="A & B <test>", times_sec=times, grid=self.grid)
        root = ET.fromstring(xml)
        measures = root.findall(".//measure")
        self.assertGreaterEqual(len(measures), 2)
        for m in measures:  # chaque mesure fait exactement 4 temps
            total = sum(int(n.find("duration").text) for n in m.findall("note") if n.find("chord") is None)
            self.assertEqual(total, 4 * DIVISIONS)

    def test_legacy_musicxml_without_grid(self):
        xml = export_to_musicxml([(FretPosition(5, 0),)] * 3, None)
        self.assertEqual(len(ET.fromstring(xml).findall(".//note")), 3)


def _bar_totals(xml):
    return [sum(int(n.find("duration").text) for n in m.findall("note") if n.find("chord") is None)
            for m in ET.fromstring(xml).findall(".//measure")]


class TestMidiRhythm(unittest.TestCase):
    def test_tempo_map_and_6_8(self):
        # 6/8, 90 BPM (666 666 µs/noire), puis 60 BPM au 2e temps ; croches = 240 ticks
        ev = [(0, [0xFF, 0x58, 4, 6, 3, 24, 8]), (0, [0xFF, 0x51, 3, 0x0A, 0x2C, 0x2A])]
        ev += [(0, [0x90, 60, 90]), (240, [0x80, 60, 0])] * 3
        ev += [(0, [0xFF, 0x51, 3, 0x0F, 0x42, 0x40])]
        ev += [(0, [0x90, 62, 90]), (240, [0x80, 62, 0])] * 3
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.mid")
            _write_midi(path, ev)
            notes, grid = read_midi(path)
        self.assertEqual((grid.beats_per_bar, grid.beat_type, grid.bar_divs), (6, 8, 3 * DIVISIONS))
        self.assertAlmostEqual(grid.time_to_beat(2 / 3), 1.0, places=4)
        self.assertAlmostEqual(grid.time_to_beat(1.0), 1.5, places=4)  # changement de tempo à 1,5 temps
        self.assertAlmostEqual(grid.time_to_beat(1.5), 2.0, places=4)
        times = [n.start for n in notes]
        events = quantize(times, grid)
        self.assertEqual([e.start_div for e in events], [k * DIVISIONS // 2 for k in range(6)])
        xml = export_to_musicxml([(FretPosition(5, 0),)] * len(times), None, times_sec=times, grid=grid,
                                 last_duration_sec=notes[-1].end - notes[-1].start)
        self.assertIn("<beats>6</beats><beat-type>8</beat-type>", xml)
        self.assertEqual(_bar_totals(xml), [3 * DIVISIONS])  # 6 croches = une mesure de 6/8
        self.assertNotIn("<rest/>", xml)

    def test_grid_round_trip_and_validation(self):
        g = BeatGrid(beats=np.array([0.0, 0.5, 1.0]), beats_per_bar=3, beat_type=4)
        self.assertEqual(BeatGrid.from_dict(g.to_dict()).bar_divs, 3 * DIVISIONS)
        for bad in ({"beats": [0, 0]}, {"beats": [0, 1], "beat_type": 5}, {"beats": ["x", 1]}):
            with self.assertRaises(ValueError):
                BeatGrid.from_dict(bad)
        with self.assertRaises(ValueError):
            parse_time_signature("4-4")


class TestOnsetGrid(unittest.TestCase):
    def test_steady_waltz(self):
        # Valse à 100 BPM : accord fort au 1er temps, notes seules aux 2e et 3e, léger décalage
        rng = np.random.default_rng(0)
        times, weights = [], []
        for k in range(48):
            times.append(2.0 + k * 0.6 + rng.normal(0, 0.01))
            weights.append(4 if k % 3 == 0 else 1)
        grid = grid_from_onsets(times, weights, bpm=100, time_signature=(3, 4))
        self.assertAlmostEqual(grid.bpm, 100, delta=3)
        events = quantize(times, grid)
        bar = grid.bar_divs
        # Les accords forts tombent sur les débuts de mesure
        self.assertTrue(all(events[k].start_div % bar == 0 for k in range(0, 48, 3)))

    def test_bpm_out_of_range(self):
        with self.assertRaises(ValueError):
            grid_from_onsets([0, 1], [1, 1], bpm=5)


if __name__ == "__main__":
    unittest.main()
