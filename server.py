import http.server
import json
import os
import re
import socketserver
import sys
import tempfile
import urllib.parse
import webbrowser
from fretboard import Fretboard, TUNING_PRESETS
from constraints import generate_valid_voicings, DIFFICULTY_PROFILES
from solver import solve_with_details
from tab_exporter import export_to_json
from audio_transcriber import arrange_transcription, transcribe_notes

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


def safe_upload_name(raw_name: str) -> str:
    """S1 : réduit le nom envoyé par le client à un nom de fichier simple et sûr."""
    name = raw_name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    if not name or not name.lower().endswith(ALLOWED_UPLOAD_EXTENSIONS):
        return DEFAULT_UPLOAD_NAME
    return name[:120]


class StudioServerHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def _host_allowed(self) -> bool:
        return self.headers.get("Host", "") in ALLOWED_HOSTS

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
        if parsed_url.path == "/api/transcribe":
            self.handle_transcribe(parsed_url)
        else:
            self.send_error(404, "Not Found")

    def handle_transcribe(self, parsed_url):
        query_params = urllib.parse.parse_qs(parsed_url.query)
        difficulty = query_params.get("difficulty", ["medium"])[0]
        tuning_key = query_params.get("tuning", ["standard"])[0]
        capo = int(query_params.get("capo", [0])[0])
        mode = query_params.get("mode", ["full"])[0]
        source = query_params.get("source", ["auto"])[0]
        if source not in ("auto", "solo", "band"):
            source = "auto"
        force_reload = query_params.get("force_reload", ["0"])[0] in ("1", "true", "yes")

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            self.send_error(400, "Corps de requête vide.")
            return

        body = self.rfile.read(content_length)

        # Extraction du fichier audio
        content_type = self.headers.get("Content-Type", "")
        filename = DEFAULT_UPLOAD_NAME

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, filename)

            if "multipart/form-data" in content_type:
                # Découpage basique de multipart pour extraire le binaire
                boundary = content_type.split("boundary=")[1].encode()
                parts = body.split(b"--" + boundary)
                payload = None
                for part in parts:
                    if b"filename=" in part:
                        header_end = part.find(b"\r\n\r\n")
                        if header_end != -1:
                            payload = part[header_end + 4 :].rstrip(b"\r\n")
                            # Tenter d'extraire le vrai nom de fichier
                            header_text = part[:header_end].decode("latin-1")
                            for line in header_text.splitlines():
                                if "filename=" in line:
                                    extracted = line.split("filename=")[1].strip('"\' ')
                                    file_path = os.path.join(tmpdir, safe_upload_name(extracted))
                            break
                if payload is None:
                    self.send_error(400, "Fichier manquant dans le formulaire multipart.")
                    return
                with open(file_path, "wb") as f:
                    f.write(payload)
            else:
                with open(file_path, "wb") as f:
                    f.write(body)

            try:
                # 1. Transcription fidèle (une seule fois), puis arrangement selon difficulté / mode
                transcription = transcribe_notes(
                    file_path, source=source, force_recompute=force_reload
                )
                slices = arrange_transcription(transcription, difficulty=difficulty, mode=mode)
                if not slices:
                    self.send_error(422, "Aucune note détectée dans ce fichier audio.")
                    return

                # Les 3 modes sont dérivés de la même transcription (pas de nouvelle analyse)
                modes_slices = {}
                for m_key in ("full", "chords", "lead"):
                    m_sl = slices if m_key == mode else arrange_transcription(
                        transcription, difficulty=difficulty, mode=m_key
                    )
                    modes_slices[m_key] = [
                        {"timeSec": s.time_sec, "pitches": s.pitches, "label": s.label}
                        for s in m_sl
                    ]

                # 2. Modélisation Fretboard & Candidats
                fb = Fretboard(tuning=tuning_key, capo=capo)
                song_candidates = []
                times_sec = []
                slice_labels = []
                valid_raw_slices = []

                from converteur import midi_to_note

                for s in slices:
                    cands = generate_valid_voicings(s.pitches, fb, difficulty=difficulty)
                    if cands:
                        song_candidates.append(cands)
                        times_sec.append(s.time_sec)
                        slice_labels.append(s.label)
                        valid_raw_slices.append({"timeSec": s.time_sec, "pitches": s.pitches, "label": s.label})

                if not song_candidates:
                    self.send_error(422, "Impossible d'arranger ces notes sur la guitare.")
                    return

                # 3. Résolution optimale via Viterbi
                result = solve_with_details(song_candidates)
                chord_labels = [
                    lbl if lbl else "+".join(
                        midi_to_note(fb.tuning[pos.string] + pos.fret)
                        for pos in sorted(voicing, key=lambda p: p.string)
                    )
                    for lbl, voicing in zip(slice_labels, result.path)
                ]

                # 4. Génération de la réponse JSON
                json_path = os.path.join(PROJECT_DIR, "solved_progression.json")
                payload = export_to_json(
                    result.path,
                    json_path,
                    labels=chord_labels,
                    times_sec=times_sec,
                    total_cost=result.total_cost,
                    tuning=fb.base_tuning,
                    capo=fb.capo,
                    difficulty=difficulty,
                )
                payload["project"] = os.path.basename(file_path)
                payload["mode"] = mode
                payload["source"] = transcription.source
                payload["raw_slices"] = valid_raw_slices
                payload["modes_slices"] = modes_slices

                response_data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(response_data)))
                self.end_headers()
                self.wfile.write(response_data)

            except Exception as exc:
                err_msg = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_msg)))
                self.end_headers()
                self.wfile.write(err_msg)


def start_server():
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((HOST, PORT), StudioServerHandler) as httpd:
        print("=" * 76)
        print(f"🚀 Studio Workstation démarré sur : http://localhost:{PORT}/index.html")
        print("🎙️ Glisser-déposer de fichiers Audio (.mp3, .wav) et MIDI (.mid) actif !")
        print("=" * 76)
        if "--no-browser" not in sys.argv:
            webbrowser.open(f"http://localhost:{PORT}/index.html")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nArrêt du serveur.")


if __name__ == "__main__":
    start_server()
