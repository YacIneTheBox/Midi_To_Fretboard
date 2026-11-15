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

## 2026-11-14 — Étapes A et B : benchmark classique + modèle guitare spécialisé
- Benchmark : ajout de GAPS (guitare classique réelle, split officiel `test`, 30 morceaux) dans `data/gaps/` ; `benchmark/datasets.py` : `load_gaps` ; `benchmark/run.py` : `--dataset gaps`, `--backend`.
- Nouveau `hr_transcriber.py` : modèles guitare haute résolution de Riley et al. (`guitar_gaps`, `guitar_fl`, poids MIT xavriley/midi-transcription-models), GPU, sortie du réseau mise en cache (`/tmp/bf_hr_outputs_cache`).
- `audio_transcriber.py` : paramètre `backend` (`guitar_gaps` par défaut, repli `basic_pitch` si le module manque) ; tempo/accords calculés dans le même processus pour ces modèles.
- `main.py` : option `--backend` ; `server.py` : paramètre `backend` validé, renvoyé dans la réponse.
- `transcription_worker.py` : config des avertissements déplacée dans `main()` (n'affecte plus le serveur à l'import).
- Installé dans `.venv` : `piano-transcription-inference` (git), `librosa`, `huggingface-hub` ; ajoutés à `requirements.txt`.
- Mesures (F1 notes) — GAPS test : Basic Pitch 0.806, guitar_fl 0.925, guitar_gaps 0.938 (précision 0.809 → 0.941). GuitarSet test (180) : 0.823 / 0.904 / 0.876. Seuils non re-réglés (défauts de l'auteur).
- Vérifié : 26 tests OK ; Asturias.mp3 complet transcrit en 36 s (source solo détectée).

## 2026-11-14 — Étape C (en cours) : rythme
- Cause principale des « notes à des temps aléatoires » trouvée dans la lecture de l'interface : écarts < 80 ms ou > 2,2 s remplacés par 0,42 s, dérive des `setTimeout`, chaque note sonnait 1,85 s et ne coupait pas la précédente sur la même corde.
- `index.html` : lecture réécrite sur l'horloge audio (planification avec anticipation de 0,35 s) aux instants réels ; durée réelle de chaque note ; une note coupe la précédente sur la même corde ; arrêt immédiat de tous les sons ; changement de vitesse pris en compte pendant la lecture.
- `midi_parser.py` : `TimeSlice.duration_sec` ; `arrangement.py` : durée = fin de la note la plus longue (mode chords : jusqu'au prochain accord) ; `tab_exporter.py` / `server.py` / `main.py` : `duration_sec` dans chaque étape du JSON.
- Nouveau `rhythm.py` : grille de temps (suit le rubato), calage binaire/ternaire par temps, décomposition en valeurs de notes.
- `musicxml_exporter.py` réécrit : avec grille → mesures, vraies valeurs (croches, triolets, pointées, liaisons, silences, tempo) ; sans grille → ancien format. Titre échappé (bug XML corrigé).
- Nouveau `benchmark/beats.py` : F1 temps / mesures sur GAPS test (référence = syncpoints). Résultats : F1 mesures librosa 0.11, madmom 0.30 ; temps ≈ 0.3 pour les deux (référence des temps approximative). Détection automatique jugée insuffisante pour la guitare classique.
- beat_this non utilisable : serveur des poids (cloud.cp.jku.at) en erreur 500 ; copies tierces non utilisées. madmom testé dans un environnement jetable (scratchpad) ; installation dans `.venv` refusée par les permissions → non installé.
- Ajout de `test_rhythm.py` (5 tests). 31 tests OK.

## 2026-11-15 — Étape C (suite) : rythme écrit dans le MusicXML
- beat_this toujours indisponible (serveur des poids en erreur 500) ; madmom non installé (permissions). Décision : rythme exact pour les MIDI, tempo saisi pour l'audio, ancien export (noires) sinon.
- Mesure : suivi des temps sur les attaques (DP d'Ellis, librosa) à partir des notes de référence GAPS — vrai tempo donné : ~60 % des débuts de mesure retrouvés (auto : nettement moins). D'où l'audio en option seulement.
- `rhythm.py` : signature complète (`beat_type`, `bar_divs` : 6/8, 7/8…), points intermédiaires exacts (`positions`, changement de tempo au milieu d'un temps), `to_dict`/`from_dict` validé, `parse_time_signature`, `grid_from_onsets` (tempo saisi + phase de la mesure), silences quand une note s'arrête ≥ une croche avant la suivante (`durations_sec`).
- `midi_parser.py` : `read_midi` → notes + grille exacte (carte des tempos, signature 0x58) ; `parse_midi_notes` inchangé pour les appelants.
- Bug corrigé : un changement de tempo au milieu d'un temps faisait lire une croche comme un triolet.
- `musicxml_exporter.py` : longueur de mesure et signature réelles, paramètre `durations_sec`.
- `main.py` : MusicXML rythmé pour les MIDI ; `--bpm` et `--time-signature` pour l'audio.
- `server.py` : réponses avec `musicxml` et `beat_grid` ; `/api/midi` grille exacte ; `/api/transcribe` et `/api/arrange` acceptent `bpm` + `time_signature` ; `/api/arrange` réutilise la `beat_grid` renvoyée ; valeurs invalides → 400.
- `index.html` : MusicXML téléchargé depuis le serveur ; champ tempo + mesure dans le menu Exporter (audio) ; grille conservée lors des réarrangements ; ancien export JS gardé en secours.
- `test_rhythm.py` : +5 tests (MIDI 6/8 avec changement de tempo, aller-retour/validation de grille, valse suivie, tempo hors limites, silences). 36 tests OK. Routes vérifiées sur serveur de test ; syntaxe JS OK.

## 2026-11-15 — Interface : fin des vieilles versions en cache
- Symptôme : le champ tempo du menu Exporter n'apparaissait pas après redémarrage du serveur (page en cache dans le navigateur).
- `server.py` : en-tête `Cache-Control: no-cache` sur toutes les réponses → le navigateur revérifie la page à chaque chargement.

## 2026-11-15 — Étape D : la corde devinée à partir du son
- Constat : avec les vraies notes, le solveur seul ne place que ~70 % des notes sur la bonne corde (le confort de la main ne suffit pas à savoir où le guitariste a joué).
- Nouveau `string_model.py` : spectre (CQT) de chaque note aligné sur sa hauteur, 5 instants après l'attaque → petit réseau (PyTorch) → probabilité de chaque corde (cordes impossibles exclues). Coût −log P ajouté au Viterbi (`STRING_COST_WEIGHT = 5`, plancher de probabilité 0,02). Désactivé hors accordage standard / avec capodastre.
- Nouveau `benchmark/train_string_model.py` : entraînement sur GuitarSet joueurs 00-02 uniquement ; poids réglé sur le joueur 02 avec un modèle 00-01 (plateau 5–10, plus petit poids à 0,5 point du meilleur retenu par prudence pour le nylon) ; modèle final `models/string_classifier.pt` (0,9 Mo).
- `solver.py` : paramètre `step_cost_fn(t, voicing)` (coût propre à chaque étape) ; comportement inchangé sans lui.
- `midi_parser.Note.string_probs` ; `audio_transcriber.transcribe_notes` ajoute les probabilités (≈6 s pour Asturias complet, jamais bloquant) ; `server.py` les renvoie dans `notes` et les relit dans `/api/arrange` (validées) ; `main.py` (audio : `transcribe_notes` + arrangement) et `benchmark/run.py` (désactivable : `BF_NO_STRING_MODEL=1`) utilisent le coût.
- Mesures, GuitarSet test (joueurs jamais vus) : vraies notes 0.695 → 0.890 (son seul 0.822) ; pipeline complet `guitar_gaps` : bonne corde 0.689 → 0.897, tab F1 0.600 → 0.783 (solos 0.560 → 0.775, accompagnements 0.639 → 0.791) ; notes inchangées.
- Nouveau `test_string_model.py` (5 tests). 41 tests OK.
