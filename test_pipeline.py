import contextlib
import io
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

import main
import pipeline
import server
from midi_parser import Note, create_sample_midi, read_midi

C_AM = [[48, 52, 55, 60, 64], [45, 52, 57, 60, 64], [41, 48, 53, 57, 60], [43, 47, 50, 55, 59]]


def _notes(chords, step=0.5):
    return [Note(i * step, (i + 1) * step, p) for i, ch in enumerate(chords) for p in ch]


class TestPipeline(unittest.TestCase):
    def test_arrange_gives_one_voicing_per_slice(self):
        arr = pipeline.arrange(_notes(C_AM), difficulty="hard")
        self.assertEqual(len(arr.path), len(arr.slices))
        self.assertEqual(len(arr.labels), len(arr.path))
        self.assertEqual(arr.times_sec, sorted(arr.times_sec))
        for v in arr.path:
            self.assertEqual(len({p.string for p in v}), len(v))  # une note par corde

    def test_empty_input_raises(self):
        with self.assertRaises(pipeline.ArrangementError):
            pipeline.arrange([])

    def test_unknown_guitar_rejected(self):
        with self.assertRaises(ValueError):
            pipeline.arrange(_notes(C_AM), guitar="banjo")

    def test_server_and_pipeline_agree(self):
        """L'interface et le CLI passent par le même code : même tablature pour les mêmes réglages."""
        notes = _notes(C_AM)
        settings = {"difficulty": "medium", "tuning": "drop_d", "mode": "full", "capo": 2, "guitar": "folk"}
        payload = server.build_payload(notes, [], settings, project="t")
        arr = pipeline.arrange(notes, tuning="drop_d", capo=2, difficulty="medium", guitar="folk")
        self.assertEqual(payload["sequence"], pipeline.to_json(arr)["sequence"])
        ET.fromstring(payload["musicxml"].split("\n", 2)[2])  # MusicXML bien formé

    def test_detailed_quality(self):
        arr = pipeline.arrange(_notes(C_AM), difficulty="hard", quality="detailed")
        self.assertEqual(len(arr.path), len(arr.slices))
        with self.assertRaises(ValueError):
            pipeline.arrange(_notes(C_AM), quality="ultra")

    def test_server_rejects_unknown_quality(self):
        with self.assertRaises(server.RequestError):
            server.parse_settings({"quality": ["ultra"]})
        self.assertEqual(server.parse_settings({})["quality"], "fast")

    def test_part_selection(self):
        import parts
        if not os.path.exists(parts.MODEL_PATH):
            self.skipTest("modèle de tri absent")
        # Accords graves tenus + ligne mélodique aiguë rapide
        notes = [Note(t, t + 1.0, p) for t in (0.0, 1.0, 2.0, 3.0) for p in (40, 47, 52)]
        notes += [Note(t / 4, t / 4 + 0.2, 76 + (t % 5)) for t in range(16)]
        solo = pipeline.arrange(notes, difficulty="hard", part="solo")
        comp = pipeline.arrange(notes, difficulty="hard", part="comp")
        self.assertEqual(len(solo.notes) + len(comp.notes), len(notes))
        self.assertGreater(sum(n.pitch for n in solo.notes) / len(solo.notes),
                           sum(n.pitch for n in comp.notes) / len(comp.notes))
        with self.assertRaises(ValueError):
            pipeline.arrange(notes, part="basse")

    def test_midi_rhythm_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.mid")
            create_sample_midi(path, C_AM)
            notes, grid = read_midi(path)
        arr = pipeline.arrange(notes, difficulty="hard")
        xml = pipeline.to_musicxml(arr, pipeline.beat_grid_for(arr, {"grid": grid}), "t", exact_durations=True)
        self.assertIn("<measure", xml)
        self.assertIn("<time>", xml)


class TestBackendByGuitar(unittest.TestCase):
    def test_backend_follows_profile(self):
        import audio_transcriber as at
        if at.DEFAULT_BACKEND == "basic_pitch":
            self.skipTest("modèles guitare non installés")
        self.assertEqual(at.backend_for("classical"), "guitar_gaps")
        self.assertEqual(at.backend_for("folk"), "guitar_fl")
        self.assertEqual(at.backend_for(None), at.DEFAULT_BACKEND)


class TestCli(unittest.TestCase):
    def test_main_writes_outputs_in_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            midi = os.path.join(tmp, "p.mid")
            create_sample_midi(midi, C_AM)
            out = os.path.join(tmp, "out")
            with contextlib.redirect_stdout(io.StringIO()):
                code = main.main([midi, "-d", "easy", "-o", out])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.getsize(os.path.join(out, "solved_progression.json")))
            self.assertTrue(os.path.getsize(os.path.join(out, "solved_progression.musicxml")))

    def test_main_rejects_unknown_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "notes.txt")
            open(path, "w").close()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main.main([path, "-o", tmp]), 1)


class TestProgressBoard(unittest.TestCase):
    def test_progress_lifecycle(self):
        board = server.ProgressBoard()
        self.assertIsNone(board.get("job1"))
        board.update("job1", "Transcription")
        self.assertEqual(board.get("job1")["stage"], "Transcription")
        self.assertFalse(board.get("job1")["done"])
        board.update("job1", "Terminé", done=True)
        self.assertTrue(board.get("job1")["done"])
        board.update(None, "ignoré")  # pas d'identifiant : rien n'est suivi

    def test_job_id_format(self):
        self.assertTrue(server.ProgressBoard.JOB_ID.match("lx3k-ab12cd34"))
        self.assertFalse(server.ProgressBoard.JOB_ID.match("../etc"))
        self.assertFalse(server.ProgressBoard.JOB_ID.match("x" * 65))


if __name__ == "__main__":
    unittest.main()
