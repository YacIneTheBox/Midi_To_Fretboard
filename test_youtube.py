import contextlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from unittest import mock

import main
import server
import youtube_downloader as ytd
from audio_transcriber import Transcription
from midi_parser import Note

SAMPLE_ID = "dQw4w9WgXcQ"
SAMPLE_NOTES = [
    Note(0.0, 0.5, 48, 0.9),
    Note(0.0, 0.5, 52, 0.9),
    Note(0.0, 0.5, 55, 0.9),
    Note(0.5, 1.0, 50, 0.9),
    Note(0.5, 1.0, 55, 0.9),
    Note(0.5, 1.0, 59, 0.9),
]


class TestYouTubeUrlValidation(unittest.TestCase):
    def test_valid_youtube_and_youtube_music_urls(self):
        cases = [
            (
                f"https://www.youtube.com/watch?v={SAMPLE_ID}&t=30s",
                f"https://www.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"https://youtube.com/watch?v={SAMPLE_ID}",
                f"https://www.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"https://m.youtube.com/watch?v={SAMPLE_ID}",
                f"https://www.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"https://music.youtube.com/watch?v={SAMPLE_ID}&list=RDAMVM{SAMPLE_ID}&si=xyz123",
                f"https://music.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"https://youtu.be/{SAMPLE_ID}?si=abc",
                f"https://www.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"https://www.youtube.com/shorts/{SAMPLE_ID}?feature=share",
                f"https://www.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"https://www.youtube.com/embed/{SAMPLE_ID}",
                f"https://www.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"https://www.youtube.com/live/{SAMPLE_ID}",
                f"https://www.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"youtu.be/{SAMPLE_ID}",
                f"https://www.youtube.com/watch?v={SAMPLE_ID}",
            ),
            (
                f"music.youtube.com/watch?v={SAMPLE_ID}",
                f"https://music.youtube.com/watch?v={SAMPLE_ID}",
            ),
        ]
        for raw, expected_url in cases:
            with self.subTest(raw=raw):
                self.assertTrue(ytd.is_youtube_url(raw))
                canonical, vid = ytd.normalize_youtube_url(raw)
                self.assertEqual(vid, SAMPLE_ID)
                self.assertEqual(canonical, expected_url)
                self.assertEqual(ytd.extract_video_id(raw), SAMPLE_ID)

    def test_invalid_or_unsafe_urls_rejected(self):
        bad_urls = [
            "",
            "   ",
            f"https://www.youtube.com/playlist?list=PL1234567890",
            f"https://music.youtube.com/playlist?list=RDCLAK5uy_12345",
            f"https://example.com/watch?v={SAMPLE_ID}",
            f"http://127.0.0.1:8000/watch?v={SAMPLE_ID}",
            f"https://youtube.com.evil.com/watch?v={SAMPLE_ID}",
            f"https://evil-youtube.com/watch?v={SAMPLE_ID}",
            f"https://youtube.com@evil.com/watch?v={SAMPLE_ID}",
            f"file:///tmp/{SAMPLE_ID}.mp3",
            f"ftp://youtube.com/watch?v={SAMPLE_ID}",
            "javascript:alert(1)",
            "https://www.youtube.com/watch?v=short",
            "https://youtu.be/",
        ]
        for raw in bad_urls:
            with self.subTest(raw=raw):
                with self.assertRaises(ytd.InvalidYouTubeUrlError):
                    ytd.normalize_youtube_url(raw)
                self.assertIsNone(ytd.extract_video_id(raw))


class TestYouTubeDownloadAndCache(unittest.TestCase):
    def test_download_youtube_music_title_progress_and_cache(self):
        seen_opts: list[dict] = []
        created_instances: list[object] = []

        class FakeYDL:
            def __init__(self, opts):
                self.opts = opts
                seen_opts.append(opts)
                created_instances.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                self.url = url
                return {
                    "id": SAMPLE_ID,
                    "title": "Official Video",
                    "artist": "Gustavo Santaolalla",
                    "track": "The Last of Us",
                    "duration": 185,
                    "ext": "m4a",
                }

            def prepare_filename(self, info):
                return self.opts["outtmpl"].replace("%(ext)s", info.get("ext", "m4a"))

            def process_ie_result(self, info, download=True):
                target = self.prepare_filename(info)
                for hook in self.opts.get("progress_hooks", []):
                    hook({"status": "downloading", "downloaded_bytes": 500, "total_bytes": 1000})
                with open(target, "wb") as f:
                    f.write(b"fake-m4a-audio-data")
                for hook in self.opts.get("progress_hooks", []):
                    hook({"status": "finished"})
                return {**info, "requested_downloads": [{"filepath": target}]}

        progress_msgs: list[str] = []
        with tempfile.TemporaryDirectory() as cache_dir:
            with mock.patch("yt_dlp.YoutubeDL", FakeYDL):
                dl1 = ytd.download_youtube_audio(
                    f"https://music.youtube.com/watch?v={SAMPLE_ID}&list=RDAMVM{SAMPLE_ID}",
                    progress=progress_msgs.append,
                    cache_dir=cache_dir,
                )
            self.assertFalse(dl1.cached)
            self.assertEqual(dl1.video_id, SAMPLE_ID)
            self.assertEqual(dl1.title, "Gustavo Santaolalla — The Last of Us")
            self.assertEqual(dl1.url, f"https://music.youtube.com/watch?v={SAMPLE_ID}")
            self.assertTrue(os.path.isfile(dl1.audio_path))
            self.assertTrue(seen_opts[0]["noplaylist"])
            self.assertTrue(any("50 %" in m for m in progress_msgs))
            self.assertTrue(any("Téléchargement terminé" in m for m in progress_msgs))

            with mock.patch("yt_dlp.YoutubeDL", side_effect=AssertionError("cache non utilisé")):
                dl2 = ytd.download_youtube_audio(
                    f"https://www.youtube.com/watch?v={SAMPLE_ID}",
                    cache_dir=cache_dir,
                )
            self.assertTrue(dl2.cached)
            self.assertEqual(dl2.audio_path, dl1.audio_path)
            self.assertEqual(dl2.title, dl1.title)

    def test_download_fallback_title_when_no_artist_track(self):
        class FakeYDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                return {"id": SAMPLE_ID, "title": "  Acoustic Fingerstyle Study  ", "duration": 60, "ext": "webm"}

            def prepare_filename(self, info):
                return self.opts["outtmpl"].replace("%(ext)s", "webm")

            def process_ie_result(self, info, download=True):
                target = self.prepare_filename(info)
                with open(target, "wb") as f:
                    f.write(b"fake-webm")
                return {**info, "requested_downloads": [{"filepath": target}]}

        with tempfile.TemporaryDirectory() as cache_dir, mock.patch("yt_dlp.YoutubeDL", FakeYDL):
            dl = ytd.download_youtube_audio(f"https://youtu.be/{SAMPLE_ID}", cache_dir=cache_dir)
        self.assertEqual(dl.title, "Acoustic Fingerstyle Study")
        self.assertTrue(dl.audio_path.endswith(".webm"))

    def test_rejects_live_and_too_long_before_download(self):
        for bad_info in (
            {"id": SAMPLE_ID, "title": "Live", "is_live": True},
            {"id": SAMPLE_ID, "title": "Marathon", "duration": ytd.MAX_DURATION_SEC + 60},
        ):
            process_mock = mock.Mock(side_effect=AssertionError("ne doit pas télécharger"))

            class FakeYDL:
                def __init__(self, opts):
                    self.opts = opts

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def extract_info(self, url, download=True):
                    return bad_info

                process_ie_result = process_mock

            with tempfile.TemporaryDirectory() as cache_dir, mock.patch("yt_dlp.YoutubeDL", FakeYDL):
                with self.assertRaises(ytd.YouTubeDownloadError):
                    ytd.download_youtube_audio(f"https://youtu.be/{SAMPLE_ID}", cache_dir=cache_dir)
                process_mock.assert_not_called()

    def test_missing_yt_dlp_raises_503(self):
        with tempfile.TemporaryDirectory() as cache_dir, mock.patch.dict(sys.modules, {"yt_dlp": None}):
            with self.assertRaises(ytd.YouTubeDownloadError) as ctx:
                ytd.download_youtube_audio(f"https://youtu.be/{SAMPLE_ID}", cache_dir=cache_dir)
            self.assertEqual(ctx.exception.http_status, 503)


class TestServerYouTubeRoute(unittest.TestCase):
    def _start_test_server(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), server.StudioServerHandler)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        return port, tmp.name

    def _post_json(self, port: int, path: str, body: bytes, origin: str | None = None):
        host = f"127.0.0.1:{port}"
        req = urllib.request.Request(
            f"http://{host}{path}",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Origin": origin if origin is not None else f"http://{host}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_youtube_endpoint_validation_and_transcription(self):
        port, tmp_dir = self._start_test_server()
        host = f"127.0.0.1:{port}"
        with mock.patch.object(server, "ALLOWED_HOSTS", {host}), \
             mock.patch.object(server, "ALLOWED_ORIGINS", {f"http://{host}"}), \
             mock.patch.object(server, "PROJECT_DIR", tmp_dir):
            code, err = self._post_json(port, "/api/youtube", b"{bad-json")
            self.assertEqual(code, 400)
            self.assertIn("error", err)

            code, _ = self._post_json(port, "/api/youtube", json.dumps({}).encode("utf-8"))
            self.assertEqual(code, 400)

            code, _ = self._post_json(
                port,
                "/api/youtube",
                json.dumps({"url": "https://example.com/audio.mp3"}).encode("utf-8"),
            )
            self.assertEqual(code, 400)

            code, _ = self._post_json(
                port,
                "/api/youtube",
                json.dumps({"url": f"https://youtu.be/{SAMPLE_ID}"}).encode("utf-8"),
                origin="https://evil.example",
            )
            self.assertEqual(code, 403)

            fake_audio = os.path.join(tmp_dir, "yt_track.m4a")
            with open(fake_audio, "wb") as f:
                f.write(b"fake")
            fake_dl = ytd.YouTubeDownload(
                audio_path=fake_audio,
                title="Artiste — Morceau Test",
                video_id=SAMPLE_ID,
                url=f"https://music.youtube.com/watch?v={SAMPLE_ID}",
                duration_sec=12.0,
            )
            fake_transcription = Transcription(notes=SAMPLE_NOTES, beat_chords=[], source="band", backend="guitar_gaps")
            job = "yt_test_job_1"

            with mock.patch("server.youtube_downloader.download_youtube_audio", return_value=fake_dl) as dl_mock, \
                 mock.patch("server.transcribe_notes", return_value=fake_transcription) as tr_mock:
                code, payload = self._post_json(
                    port,
                    f"/api/youtube?difficulty=hard&tuning=standard&capo=0&guitar=classical&source=auto&job={job}",
                    json.dumps({"url": f"https://music.youtube.com/watch?v={SAMPLE_ID}&list=RD1"}).encode("utf-8"),
                )

            self.assertEqual(code, 200)
            dl_mock.assert_called_once()
            tr_mock.assert_called_once()
            self.assertEqual(payload["project"], "Artiste — Morceau Test")
            self.assertEqual(payload["youtube_id"], SAMPLE_ID)
            self.assertEqual(payload["youtube_url"], f"https://music.youtube.com/watch?v={SAMPLE_ID}")
            self.assertGreater(len(payload["sequence"]), 0)
            ET.fromstring(payload["musicxml"].split("\n", 2)[2])
            self.assertTrue(server.PROGRESS.get(job)["done"])
            self.assertTrue(os.path.isfile(os.path.join(tmp_dir, "solved_progression.json")))


class TestCliYouTube(unittest.TestCase):
    def test_cli_playlist_error_is_explicit(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main.main(["https://www.youtube.com/playlist?list=PL123456"])
        self.assertEqual(code, 1)
        self.assertIn("playlists", out.getvalue().lower())
        self.assertNotIn("fichier introuvable", out.getvalue().lower())

    def test_cli_downloads_youtube_music_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_audio = os.path.join(tmp, "track.m4a")
            with open(fake_audio, "wb") as f:
                f.write(b"fake")
            fake_dl = ytd.YouTubeDownload(
                audio_path=fake_audio,
                title="YTM Test Track",
                video_id=SAMPLE_ID,
                url=f"https://music.youtube.com/watch?v={SAMPLE_ID}",
            )
            fake_tr = Transcription(notes=SAMPLE_NOTES, beat_chords=[], source="solo", backend="guitar_gaps")
            out_dir = os.path.join(tmp, "out")
            with mock.patch("youtube_downloader.download_youtube_audio", return_value=fake_dl), \
                 mock.patch("audio_transcriber.transcribe_notes", return_value=fake_tr), \
                 contextlib.redirect_stdout(io.StringIO()):
                code = main.main([f"https://music.youtube.com/watch?v={SAMPLE_ID}&list=RD1", "-o", out_dir])

            self.assertEqual(code, 0)
            json_path = os.path.join(out_dir, "solved_progression.json")
            xml_path = os.path.join(out_dir, "solved_progression.musicxml")
            self.assertTrue(os.path.getsize(json_path))
            self.assertTrue(os.path.getsize(xml_path))
            with open(xml_path, encoding="utf-8") as f:
                self.assertIn("YTM Test Track", f.read())


if __name__ == "__main__":
    unittest.main()
