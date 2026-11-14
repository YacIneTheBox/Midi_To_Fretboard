# Journal des modifications

## 2026-11-14 — Sécurité du serveur (`server.py`)
- **S1** : le nom de fichier envoyé est nettoyé (`safe_upload_name`) : basename seul, caractères filtrés, extensions audio autorisées uniquement → plus d'écriture hors du dossier temporaire.
- **S2** : suppression du CORS `*` et de `do_OPTIONS` ; les POST sont refusés (403) si l'en-tête `Origin` n'est pas `http://localhost:8000` / `http://127.0.0.1:8000`.
- **S2** : contrôle de l'en-tête `Host` sur GET/HEAD/POST (protection DNS rebinding).
- **S3** : écoute sur `127.0.0.1` au lieu de toutes les interfaces.
- **S3** : seul `guitarFretVisu/` est servi (plus le dépôt ni `.git`) ; `/guitarFretVisu/...` redirige vers `/...`. Nouvelle URL : `http://localhost:8000/index.html`.
- `solved_progression.json` reste écrit à la racine du projet (`PROJECT_DIR`).
- Effet de bord : ouvrir `index.html` en `file://` ne peut plus envoyer d'audio au serveur ; passer par `http://localhost:8000/`.

## 2026-11-14 — Documentation
- Ajout de `README.md` : installation (2 venvs + ffmpeg), commandes `main.py` / `server.py` / tests, fonctionnement du pipeline, rôle des fichiers, limites connues.

## 2026-11-14 — Erreur 403 à l'import audio
- Cause : interface ouverte en `file://` (Origin `null`), refusée par la protection S2.
- `server.py` : le 403 renvoie un message JSON clair (affiché dans l'interface) et loggue l'Origin/Host refusés.
- `server.py` : ouvre automatiquement `http://localhost:8000/index.html` au démarrage (désactivable avec `--no-browser`).
- `index.html` : si la page n'est pas servie en http, message explicite au lieu d'envoyer la requête.
- README : mention de l'ouverture automatique / `--no-browser`.

## 2026-11-14 — Phase 0 : banc de mesure de précision
- Ajout de `benchmark/` : `datasets.py` (GuitarSet + morceaux perso `benchmark/custom/`), `metrics.py` (note F1, chroma F1, corde juste, tab F1 via mir_eval), `run.py` (mesure + `--compare`), `tune_basic_pitch.py` (réglage des seuils sur split dev, vérif sur split test).
- GuitarSet téléchargé dans `data/guitarset/` ; `data/` et `benchmark/results/` ajoutés au `.gitignore`.
- `mir_eval` installé dans `.venv`. Ajout de `requirements.txt` et `requirements-transcription.txt`.

## 2026-11-14 — Phase 1 : transcription fidèle puis arrangement
- Nouveau `transcription_worker.py` (remplace le script en chaîne) : Basic Pitch seul, seuils réglés (onset 0.55, frame 0.5, durée min 58 ms) ; plus de pYIN/CQT/filtres d'amplitude ; accords = étiquettes seulement ; bug des temps vides corrigé, dernier segment analysé.
- `audio_transcriber.py` réécrit : `transcribe_notes` (source auto/solo/band, cache) + `arrange_transcription` ; plus de limite à 90 s ; plus d'accords inventés en mode full ; Python de transcription configurable (`BF_TRANSCRIBE_PYTHON`).
- `demucs_separator.py` : morceau entier par défaut, détection guitare seule (`is_solo`), sortie `mix_22k.wav`, `decode_to_wav`.
- Nouveau `arrangement.py` : regroupement 50 ms, réduction de densité sans fusion, mode chords (accords types corrigés : G avec Sol grave, accords inconnus ignorés).
- `midi_parser.py` : classe `Note`, `parse_midi_notes` (note-offs, SMPTE) ; `parse_midi_file` passe par `arrangement.py` (fin des mélodies fusionnées en faux accords).
- `constraints.py` : `simplify_chord_pitches` ne supprime plus les demi-tons, notes internes réparties ; profil `hard` sans réduction de densité (0.0 s).
- `server.py` : une seule transcription pour les 3 modes, paramètre `source`. `main.py` : option `--source`.
- Ajout de `test_arrangement.py` (9 tests). 26 tests OK.
- README mis à jour (installation, `--source`, section benchmark).
- Incident : réglage tué une fois par manque de mémoire (script corrigé : un morceau à la fois) ; cache d'inférence supprimé inutilement puis recalculé.
- Mesure (72 extraits GuitarSet, F1 notes après arrangement) : 0.652 → 0.805 (solos 0.845 → 0.884, accompagnements 0.459 → 0.726). Tab F1 0.297 → 0.407. Temps moyen 26.6 s → 8.0 s/extrait.

## 2026-11-14 — Étape 2 : réglage du solveur sur GuitarSet
- `cost_model.py` : coûts réécrits en somme pondérée de caractéristiques (`STATIC_WEIGHTS`, `TRANSITION_WEIGHTS`, `static_features`, `transition_features`), cache des doigtés ; résultats identiques aux anciens vérifiés avant réglage.
- Ajout de `benchmark/tune_solver.py` : solveur alimenté par les vraies notes GuitarSet, Viterbi vectorisé, descente coordonnée sur split dev, vérif sur split test.
- Diagnostic avant réglage : position du guitariste parmi les candidats dans 98 % des cas ; solveur trop bas sur le manche (case moy. 4.1 vs 5.6) et trop de cordes à vide.
- Nouveaux poids reportés dans `cost_model.py` (sans les caractéristiques liées au temps : aucun gain mesuré ; `string_holes` gardé à 1.1 : sans effet).
- Notes placées comme le guitariste (vraies notes, split test) : 0.571 → 0.695 (solos 0.439 → 0.622).
- Pipeline complet, joueurs test : tab F1 0.302 (ancien) → 0.393 (phase 1) → 0.540 ; corde juste 0.460 → 0.670.
- 26 tests OK. Le solveur JavaScript de l'interface (MIDI déposé dans le navigateur) garde les anciens poids.

## 2026-11-14 — Correctif : « CUDA out of memory » pendant l'analyse audio
- Cause : depuis la suppression de la limite de 90 s, le morceau entier et les 6 pistes séparées étaient stockés sur le GPU (8 Go saturés sur un morceau long).
- `demucs_separator.py` : l'audio reste en mémoire CPU, Demucs n'envoie que des segments au GPU ; `torch.cuda.empty_cache()` après chaque séparation ; repli automatique sur le CPU en cas de mémoire GPU insuffisante.
- Vérifié : Sultans of Swing (5 min 47) séparé en 20 s, pic GPU 0,57 Go (avec 5,9 Go déjà pris par le serveur).

## 2026-11-14 — Interface web : un seul moteur (Python) pour tout
- `server.py` : nouvelles routes `POST /api/midi` (fichier MIDI → tablature, même code que le CLI) et `POST /api/arrange` (notes JSON + réglages → tablature) ; `/api/transcribe` renvoie aussi les notes fidèles (`notes`) et les accords (`beat_chords`).
- `server.py` : réglages validés (`parse_settings`, erreur 400 claire), taille d'envoi limitée à 300 Mo (S4), erreurs JSON uniformes (`RequestError`), multipart : seul le CRLF final est retiré (fin des octets binaires coupés, S5).
- `tab_exporter.py` : `export_to_json(filepath=None)` n'écrit plus de fichier.
- `index.html` : difficulté / mode / accordage / capo recalculés par le serveur à partir des notes fidèles (plus de nouvelle analyse audio en changeant de difficulté) ; MIDI envoyé à `/api/midi` ; démos intégrées arrangées par le serveur ; ancien solveur JS gardé seulement en secours (serveur injoignable ou page en file://) ; réponses périmées ignorées.
- Vérifié : routes MIDI / arrange / transcribe et erreurs 400/422 sur serveur de test ; syntaxe JS OK ; 26 tests OK.
