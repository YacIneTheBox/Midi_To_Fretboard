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
        settings = {"difficulty": "medium", "tuning": "drop_d", "capo": 2, "guitar": "folk"}
        payload = server.build_payload(notes, [], settings, project="t")
        arr = pipeline.arrange(notes, tuning="drop_d", capo=2, difficulty="medium", guitar="folk")
        self.assertEqual(payload["sequence"], pipeline.to_json(arr)["sequence"])
        ET.fromstring(payload["musicxml"].split("\n", 2)[2])  # MusicXML bien formé

    def test_defaults_use_expert_and_classical_position_model(self):
        from cost_model import GUITAR_PROFILES
        self.assertEqual(
            server.parse_settings({}),
            {"difficulty": "hard", "tuning": "standard", "capo": 0, "guitar": "classical"},
        )
        with self.assertRaises(server.RequestError):
            server.parse_settings({"difficulty": ["easy"]})
        arr = pipeline.arrange(_notes(C_AM))
        self.assertEqual(arr.difficulty, "hard")
        self.assertEqual(arr.guitar, "classical")
        self.assertEqual(GUITAR_PROFILES[arr.guitar]["hand_model"], "position")
        self.assertEqual(len(arr.path), len(arr.slices))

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
                code = main.main([midi, "-o", out])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.getsize(os.path.join(out, "solved_progression.json")))
            self.assertTrue(os.path.getsize(os.path.join(out, "solved_progression.musicxml")))
            out_med = os.path.join(tmp, "out_med")
            with contextlib.redirect_stdout(io.StringIO()):
                code_med = main.main([midi, "-d", "medium", "-o", out_med])
            self.assertEqual(code_med, 0)
            self.assertTrue(os.path.getsize(os.path.join(out_med, "solved_progression.json")))

    def test_main_rejects_unknown_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "notes.txt")
            open(path, "w").close()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main.main([path, "-o", tmp]), 1)


class TestRecordedWavPipeline(unittest.TestCase):
    def test_safe_upload_name_handles_recorded_wav_titles(self):
        self.assertEqual(server.safe_upload_name("Riff_en_La_mineur.wav"), "Riff_en_La_mineur.wav")
        self.assertEqual(server.safe_upload_name("../../evil.wav"), "evil.wav")
        self.assertEqual(server.safe_upload_name("bad.exe"), server.DEFAULT_UPLOAD_NAME)

    def test_pcm16_wav_decodes_and_builds_solo_arrangement_payload(self):
        import shutil
        import struct
        import math
        from demucs_separator import decode_to_wav

        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg absent")

        sr = 44100
        n = int(sr * 0.3)
        samples = [
            int(0.4 * 32767 * math.sin(2 * math.pi * 329.63 * i / sr))
            for i in range(n)
        ]
        data_bytes = struct.pack(f"<{n}h", *samples)
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36 + len(data_bytes), b"WAVE",
            b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16,
            b"data", len(data_bytes),
        )
        with tempfile.TemporaryDirectory() as tmp:
            src_wav = os.path.join(tmp, "Enregistrement_1.wav")
            out_wav = os.path.join(tmp, "decoded_16k.wav")
            with open(src_wav, "wb") as f:
                f.write(header + data_bytes)
            decode_to_wav(src_wav, out_wav, 16000, 1)
            self.assertGreater(os.path.getsize(out_wav), 44)

        settings = {"difficulty": "medium", "tuning": "standard", "capo": 0, "guitar": "classical"}
        payload = server.build_payload(
            _notes([[64], [67], [69]]), [], settings, project="Enregistrement 1",
            rhythm={"bpm": 90.0, "time_signature": (4, 4)},
        )
        self.assertEqual(payload["project"], "Enregistrement 1")
        self.assertEqual(len(payload["sequence"]), 3)
        self.assertIsNotNone(payload["beat_grid"])
        self.assertIn("<measure", payload["musicxml"])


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
