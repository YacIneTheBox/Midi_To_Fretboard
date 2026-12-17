import http.server
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from fretboard import TUNING_PRESETS
from constraints import DIFFICULTY_PROFILES
from audio_transcriber import transcribe_notes
from midi_parser import Note, read_midi
from cost_model import DEFAULT_GUITAR, GUITAR_PROFILES
from rhythm import BeatGrid, parse_time_signature
import pipeline
import youtube_downloader

HOST = "127.0.0.1"  # S3 : écoute locale uniquement (pas d'exposition au réseau)
PORT = 8000
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
# S3 : seul le dossier de l'interface web est servi (plus le dépôt entier ni .git)
WEB_DIR = os.path.join(PROJECT_DIR, "guitarFretVisu")
LEGACY_PREFIX = "/guitarFretVisu"

# S2 : origines et hôtes autorisés (bloque les POST venant d'autres sites et le DNS rebinding)
ALLOWED_HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
ALLOWED_ORIGINS = {f"http://{h}" for h in ALLOWED_HOSTS}

# S1 : extensions acceptées pour le fichier envoyé
ALLOWED_UPLOAD_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".flac")
DEFAULT_UPLOAD_NAME = "uploaded_audio.wav"
MAX_UPLOAD_BYTES = 300 * 2**20  # S4 : taille maximale d'un envoi

# Une seule analyse audio à la fois (GPU / mémoire) ; les autres requêtes restent servies.
TRANSCRIBE_LOCK = threading.Lock()


class ProgressBoard:
    """
    Avancement des analyses en cours, lu par l'interface (GET /api/progress?job=…).
    L'identifiant est choisi par le navigateur et envoyé avec la requête d'analyse.
    """
    JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
    KEEP_SEC = 120  # durée de conservation d'une analyse terminée

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def update(self, job: str | None, stage: str, done: bool = False) -> None:
        if not job:
            return
        now = time.monotonic()
        with self._lock:
            entry = self._jobs.setdefault(job, {"started": now})
            entry.update(stage=stage, done=done, updated=now)
            for key in [k for k, v in self._jobs.items() if v["done"] and now - v["updated"] > self.KEEP_SEC]:
                del self._jobs[key]

    def get(self, job: str) -> dict | None:
        with self._lock:
            entry = self._jobs.get(job)
            if entry is None:
                return None
            return {"stage": entry["stage"], "done": entry["done"],
                    "elapsed_sec": round(time.monotonic() - entry["started"], 1)}


PROGRESS = ProgressBoard()


def safe_upload_name(
    raw_name: str,
    allowed_ext: tuple[str, ...] = ALLOWED_UPLOAD_EXTENSIONS,
    default: str = DEFAULT_UPLOAD_NAME,
) -> str:
    """S1 : réduit le nom envoyé par le client à un nom de fichier simple et sûr."""
    name = raw_name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    if not name or not name.lower().endswith(allowed_ext):
        return default
    return name[:120]


class StudioServerHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def _host_allowed(self) -> bool:
        return self.headers.get("Host", "") in ALLOWED_HOSTS

    def end_headers(self):
        # Le navigateur revérifie la page à chaque chargement : une mise à jour de
        # l'interface est visible dès le redémarrage du serveur (pas de vieille version en cache).
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if not self._host_allowed():
            self.send_error(403, "Hôte non autorisé.")
            return
        # Compatibilité avec l'ancienne URL /guitarFretVisu/index.html
        if self.path == LEGACY_PREFIX or self.path.startswith(LEGACY_PREFIX + "/"):
            self.send_response(301)
            self.send_header("Location", self.path[len(LEGACY_PREFIX):] or "/")
            self.end_headers()
            return
        parsed_url = urllib.parse.urlparse(self.path)
        if parsed_url.path == "/api/progress":
            job = urllib.parse.parse_qs(parsed_url.query).get("job", [""])[0]
            state = PROGRESS.get(job) if ProgressBoard.JOB_ID.match(job) else None
            if state is None:
                self._send_json_error(404, "Analyse inconnue.")
            else:
                self._send_json(state)
            return
        super().do_GET()

    def do_HEAD(self):
        if not self._host_allowed():
            self.send_error(403, "Hôte non autorisé.")
            return
        super().do_HEAD()

    def _send_json_error(self, code: int, message: str):
        data = json.dumps({"error": message}).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        # S2 : un formulaire multipart part sans pré-vérification CORS, donc on contrôle
        # nous-mêmes l'hôte et l'origine avant d'exécuter quoi que ce soit.
        origin = self.headers.get("Origin")
        if not self._host_allowed() or (origin is not None and origin not in ALLOWED_ORIGINS):
            self.log_message(
                "Requête refusée : Origin=%r Host=%r", origin, self.headers.get("Host")
            )
            self._send_json_error(
                403,
                f"Requête refusée (origine {origin!r}). Ouvrez l'interface via "
                f"http://localhost:{PORT}/index.html et non en ouvrant le fichier directement.",
            )
            return
        parsed_url = urllib.parse.urlparse(self.path)
        routes = {
            "/api/transcribe": self.handle_transcribe,
            "/api/youtube": self.handle_youtube,
            "/api/midi": self.handle_midi,
            "/api/arrange": self.handle_arrange,
        }
        handler = routes.get(parsed_url.path)
        if handler is None:
            self.send_error(404, "Not Found")
            return
        try:
            handler(urllib.parse.parse_qs(parsed_url.query))
        except RequestError as exc:
            self._send_json_error(exc.code, exc.message)
        except Exception as exc:  # erreur interne : message court, détail dans le terminal
            self.log_error("Erreur interne : %r", exc)
            self._send_json_error(500, str(exc)[:500])

    # --- Lecture de la requête -------------------------------------------------

    def _read_body(self) -> bytes:
        content_length = int(self.headers.get("Content-Length", 0) or 0)
        if content_length <= 0:
            raise RequestError(400, "Corps de requête vide.")
        if content_length > MAX_UPLOAD_BYTES:
            raise RequestError(413, f"Fichier trop volumineux (max {MAX_UPLOAD_BYTES // 2**20} Mo).")
        return self.rfile.read(content_length)

    def _save_upload(self, tmpdir: str, default_name: str, allowed_ext: tuple[str, ...]) -> str:
        """Écrit le fichier envoyé (multipart ou brut) dans `tmpdir` et retourne son chemin."""
        body = self._read_body()
        content_type = self.headers.get("Content-Type", "")
        file_path = os.path.join(tmpdir, default_name)
        if "multipart/form-data" in content_type:
            boundary = content_type.split("boundary=")[-1].strip('"').encode()
            payload = None
            for part in body.split(b"--" + boundary):
                if b"filename=" not in part:
                    continue
                header_end = part.find(b"\r\n\r\n")
                if header_end == -1:
                    continue
                payload = part[header_end + 4:]
                if payload.endswith(b"\r\n"):
                    payload = payload[:-2]  # seul le CRLF qui précède la frontière
                header_text = part[:header_end].decode("latin-1")
                for line in header_text.splitlines():
                    if "filename=" in line:
                        extracted = line.split("filename=")[1].strip('"\' ')
                        file_path = os.path.join(tmpdir, safe_upload_name(extracted, allowed_ext, default_name))
                break
            if payload is None:
                raise RequestError(400, "Fichier manquant dans le formulaire multipart.")
            body = payload
        with open(file_path, "wb") as f:
            f.write(body)
        return file_path

    # --- Routes ----------------------------------------------------------------

    def _transcribe_and_respond(
        self,
        file_path: str,
        *,
        project: str,
        settings: dict,
        source: str,
        rhythm: dict | None,
        report,
        extra: dict | None = None,
    ) -> None:
        if not TRANSCRIBE_LOCK.acquire(blocking=False):
            report("En attente de la fin d'une autre analyse")
            TRANSCRIBE_LOCK.acquire()
        try:
            transcription = transcribe_notes(file_path, source=source, progress=report,
                                             guitar=settings["guitar"])
        finally:
            TRANSCRIBE_LOCK.release()

        report("Choix des positions sur le manche")
        payload = build_payload(transcription.notes, transcription.beat_chords, settings,
                                project=project, rhythm=rhythm)
        payload["source"] = transcription.source
        payload["backend"] = transcription.backend
        if extra:
            payload.update(extra)
        write_last_result(payload)
        self._send_json(payload)

    def handle_transcribe(self, query: dict):
        """Audio → transcription fidèle → arrangement + tablature."""
        settings = parse_settings(query)
        rhythm = parse_rhythm(query)  # réglages invalides refusés avant l'analyse
        source = query.get("source", ["auto"])[0]
        if source not in ("auto", "solo", "band"):
            source = "auto"
        job = query.get("job", [""])[0]
        job = job if ProgressBoard.JOB_ID.match(job) else None

        def report(stage: str) -> None:
            PROGRESS.update(job, stage)

        try:
            report("Réception du fichier")
            with tempfile.TemporaryDirectory() as tmpdir:
                file_path = self._save_upload(tmpdir, DEFAULT_UPLOAD_NAME, ALLOWED_UPLOAD_EXTENSIONS)
                self._transcribe_and_respond(
                    file_path,
                    project=os.path.basename(file_path),
                    settings=settings,
                    source=source,
                    rhythm=rhythm,
                    report=report,
                )
        finally:
            PROGRESS.update(job, "Terminé", done=True)

    def handle_youtube(self, query: dict):
        """Lien YouTube / YouTube Music → téléchargement audio → transcription + tablature."""
        settings = parse_settings(query)
        rhythm = parse_rhythm(query)
        source = query.get("source", ["auto"])[0]
        if source not in ("auto", "solo", "band"):
            source = "auto"
        job = query.get("job", [""])[0]
        job = job if ProgressBoard.JOB_ID.match(job) else None

        try:
            data = json.loads(self._read_body().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RequestError(400, f"JSON invalide : {exc}") from exc
        if not isinstance(data, dict):
            raise RequestError(400, "JSON invalide : objet attendu.")

        raw_url = data.get("url")
        if not isinstance(raw_url, str) or not raw_url.strip():
            raise RequestError(400, "Lien YouTube ou YouTube Music manquant.")

        try:
            youtube_downloader.normalize_youtube_url(raw_url)
        except youtube_downloader.InvalidYouTubeUrlError as exc:
            raise RequestError(400, str(exc)) from exc

        def report(stage: str) -> None:
            PROGRESS.update(job, stage)

        try:
            report("Connexion à YouTube")
            try:
                dl = youtube_downloader.download_youtube_audio(raw_url, progress=report)
            except youtube_downloader.YouTubeError as exc:
                raise RequestError(exc.http_status, str(exc)) from exc
            self._transcribe_and_respond(
                dl.audio_path,
                project=dl.title,
                settings=settings,
                source=source,
                rhythm=rhythm,
                report=report,
                extra={"youtube_url": dl.url, "youtube_id": dl.video_id},
            )
        finally:
            PROGRESS.update(job, "Terminé", done=True)

    def handle_midi(self, query: dict):
        """Fichier MIDI → notes → arrangement + tablature (même code que le CLI)."""
        settings = parse_settings(query)
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = self._save_upload(tmpdir, "uploaded.mid", (".mid", ".midi"))
            try:
                notes, grid = read_midi(file_path)
            except ValueError as exc:
                raise RequestError(422, str(exc)) from exc
        payload = build_payload(notes, [], settings, project=os.path.basename(file_path),
                                rhythm={"grid": grid} if grid else None)
        write_last_result(payload)
        self._send_json(payload)

    def handle_arrange(self, query: dict):
        """Notes déjà connues (JSON) → arrangement + tablature avec de nouveaux réglages."""
        settings = parse_settings(query)
        try:
            data = json.loads(self._read_body())
            notes = [
                Note(float(n["start"]), float(n["end"]), int(n["pitch"]), float(n.get("velocity", 1.0)),
                     _parse_string_probs(n.get("string_probs")))
                for n in data["notes"]
            ]
        except (ValueError, KeyError, TypeError) as exc:
            raise RequestError(400, f"JSON invalide : {exc}") from exc
        beat_chords = [
            {"time": float(c["time"]), "chord": str(c["chord"])}
            for c in data.get("beat_chords", []) if isinstance(c, dict)
        ]
        rhythm = parse_rhythm(query)
        if rhythm is None and isinstance(data.get("beat_grid"), dict):
            try:
                rhythm = {"grid": BeatGrid.from_dict(data["beat_grid"])}
            except (ValueError, KeyError, TypeError) as exc:
                raise RequestError(400, f"beat_grid invalide : {exc}") from exc
        payload = build_payload(notes, beat_chords, settings, project=str(data.get("project", ""))[:200],
                                rhythm=rhythm)
        if data.get("source") in ("solo", "band"):
            payload["source"] = data["source"]
        self._send_json(payload)

    def _send_json(self, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class RequestError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def parse_settings(query: dict) -> dict:
    """Valide les réglages envoyés par l'interface (valeurs inconnues → erreur 400)."""
    difficulty = query.get("difficulty", ["hard"])[0]
    tuning = query.get("tuning", ["standard"])[0]
    try:
        capo = int(query.get("capo", ["0"])[0])
    except ValueError:
        raise RequestError(400, "capo doit être un entier.")
    if difficulty not in DIFFICULTY_PROFILES:
        raise RequestError(400, f"Difficulté inconnue : {difficulty}")
    if tuning not in TUNING_PRESETS:
        raise RequestError(400, f"Accordage inconnu : {tuning}")
    if not 0 <= capo <= 12:
        raise RequestError(400, "capo doit être entre 0 et 12.")
    # Type de guitare : poids du solveur, modèle de la main, cordes devinées au son (folk)
    guitar = query.get("guitar", [DEFAULT_GUITAR])[0]
    if guitar not in GUITAR_PROFILES:
        raise RequestError(400, f"Type de guitare inconnu : {guitar}")
    return {"difficulty": difficulty, "tuning": tuning, "capo": capo, "guitar": guitar}


def parse_rhythm(query: dict) -> dict | None:
    """Tempo saisi (audio) → réglages du rythme écrit ; None si aucun tempo n'est donné."""
    raw = query.get("bpm", [""])[0].strip()
    if not raw:
        return None
    try:
        bpm = float(raw)
        time_signature = parse_time_signature(query.get("time_signature", ["4/4"])[0])
    except ValueError as exc:
        raise RequestError(400, f"Rythme : {exc}") from exc
    if not 20 <= bpm <= 300:
        raise RequestError(400, "Le tempo doit être entre 20 et 300 BPM.")
    return {"bpm": bpm, "time_signature": time_signature}


def _note_json(n: Note) -> dict:
    d = {"start": round(n.start, 4), "end": round(n.end, 4), "pitch": n.pitch,
         "velocity": round(n.velocity, 3)}
    if n.string_probs:
        d["string_probs"] = [round(p, 3) for p in n.string_probs]
    return d


def _parse_string_probs(raw) -> tuple[float, ...] | None:
    """Probabilités des cordes renvoyées par l'interface : 6 nombres entre 0 et 1, sinon ignorées."""
    if not isinstance(raw, list) or len(raw) != 6:
        return None
    try:
        probs = tuple(float(p) for p in raw)
    except (TypeError, ValueError):
        return None
    return probs if all(0.0 <= p <= 1.0 for p in probs) else None


def build_payload(notes: list[Note], beat_chords: list[dict], settings: dict, project: str,
                  rhythm: dict | None = None) -> dict:
    """
    Notes fidèles → arrangement (pipeline.arrange, même code que le CLI) → réponse JSON de l'interface.
    `rhythm` = {"grid": BeatGrid} (MIDI : grille exacte) ou {"bpm", "time_signature"} (audio :
    grille suivie sur les attaques). Sans lui, le MusicXML met une noire par accord.
    """
    difficulty = settings["difficulty"]
    try:
        arr = pipeline.arrange(notes, tuning=settings["tuning"], capo=settings["capo"], difficulty=difficulty,
                               guitar=settings.get("guitar", DEFAULT_GUITAR), beat_chords=beat_chords)
    except pipeline.ArrangementError as exc:
        raise RequestError(422, str(exc)) from exc
    payload = pipeline.to_json(arr)
    grid = pipeline.beat_grid_for(arr, rhythm)
    payload.update(
        project=project,
        beat_grid=grid.to_dict() if grid else None,
        # Durées exactes seulement pour un MIDI (grille du fichier) : silences écrits
        musicxml=pipeline.to_musicxml(arr, grid, title=f"Arrangement ({project})" if project else "Arrangement",
                                      exact_durations=bool(rhythm and rhythm.get("grid"))),
        tuning_key=settings["tuning"],
        # Notes fidèles : l'interface les renvoie à /api/arrange quand un réglage change
        notes=[_note_json(n) for n in notes],
        beat_chords=beat_chords,
    )
    return payload


_LAST_RESULT_LOCK = threading.Lock()


def write_last_result(payload: dict) -> None:
    """Garde une copie du dernier résultat (solved_progression.json) comme le CLI."""
    with _LAST_RESULT_LOCK, open(os.path.join(PROJECT_DIR, "solved_progression.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def start_server():
    # Un fil par requête : la page, les réarrangements et le suivi de progression restent
    # disponibles pendant une longue analyse audio.
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    http.server.ThreadingHTTPServer.daemon_threads = True
    open_presentation = "--presentation" in sys.argv
    target_path = "index.html?presentation=1" if open_presentation else "index.html"
    with http.server.ThreadingHTTPServer((HOST, PORT), StudioServerHandler) as httpd:
        print("=" * 76)
        print(f"🚀 FretSense Studio running at: http://localhost:{PORT}/index.html")
        print(f"🎤 Presentation Slides mode:   http://localhost:{PORT}/index.html?presentation=1")
        print("🎸 Drag & drop Audio (.mp3, .wav), MIDI (.mid), or YouTube / YouTube Music links!")
        print("=" * 76)
        if "--no-browser" not in sys.argv:
            webbrowser.open(f"http://localhost:{PORT}/{target_path}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    start_server()
