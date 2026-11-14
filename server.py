import http.server
import json
import os
import socketserver
import tempfile
import urllib.parse
from fretboard import Fretboard, TUNING_PRESETS
from constraints import generate_valid_voicings, DIFFICULTY_PROFILES
from solver import solve_with_details
from tab_exporter import export_to_json
from audio_transcriber import transcribe_audio_to_slices

PORT = 8000
DIRECTORY = os.path.abspath(os.path.dirname(__file__))


class StudioServerHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        # Permettre les requêtes CORS même si index.html est ouvert via file:// ou un autre port
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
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
        force_reload = query_params.get("force_reload", ["0"])[0] in ("1", "true", "yes")

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            self.send_error(400, "Corps de requête vide.")
            return

        body = self.rfile.read(content_length)

        # Extraction du fichier audio
        content_type = self.headers.get("Content-Type", "")
        filename = "uploaded_audio.wav"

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
                                    if extracted:
                                        file_path = os.path.join(tmpdir, extracted)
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
                # 1. Transcription Audio -> TimeSlices (Demucs v4 + Multi-Modèles + Beat Tracking + Mode)
                slices = transcribe_audio_to_slices(
                    file_path, difficulty=difficulty, mode=mode, force_recompute=force_reload
                )
                if not slices:
                    self.send_error(422, "Aucune note détectée dans ce fichier audio.")
                    return

                # Pré-générer les 3 modes (instantané grâce au cache disque Demucs/Analyse)
                modes_slices = {}
                for m_key in ("full", "chords", "lead"):
                    m_sl = slices if m_key == mode else transcribe_audio_to_slices(file_path, difficulty=difficulty, mode=m_key)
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
                json_path = os.path.join(DIRECTORY, "solved_progression.json")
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
    with socketserver.TCPServer(("", PORT), StudioServerHandler) as httpd:
        print("=" * 76)
        print(f"🚀 Studio Workstation démarré sur : http://localhost:{PORT}/guitarFretVisu/index.html")
        print("🎙️ Glisser-déposer de fichiers Audio (.mp3, .wav) et MIDI (.mid) actif !")
        print("=" * 76)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nArrêt du serveur.")


if __name__ == "__main__":
    start_server()
