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

## 2026-11-15 — Étape 2 : ne plus déformer les notes justes au choix des positions
- Constat (GAPS) : notes justes 0.938 après transcription, 0.936 après arrangement, mais 0.908 après le choix des positions, avec seulement −0,3 point « à l'octave près » → des notes étaient déplacées d'une octave.
- Cause 1 : `constraints.generate_valid_voicings` ajoutait toujours des variantes repliées / compactées (basse remontée d'une octave) même quand l'accord exact était jouable ; le solveur les choisissait si elles étaient plus confortables. Désormais : variantes seulement si l'accord exact est injouable.
- Cause 2 : règles pensées pour le médiator. Sur les vraies positions de GuitarSet, 4,1 % des accords joués étaient déclarés injouables (cordes sautées 1,6 %, corde à vide + case > 4 1,0 %, écart > 4 0,8 %, barré 0,7 %). Niveau Expert : profil `fingerstyle` (règles B et C levées, remplacées par le coût), `max_span` 5. Facile / Normal inchangés.
- `cost_model.py` : poids re-réglés sur GuitarSet dev (`benchmark/tune_solver.py`) ; solveur seul, test, vraies notes : 0.676 → 0.704. Anciennes caractéristiques en cache déplacées dans `data/cache/old_rules/`.
- Poids du son re-réglé : inchangé (5). Vraies notes, solveur + son : 0.890 → 0.900.
- Mesures de bout en bout : GAPS notes justes après positions 0.908 → 0.933 ; GuitarSet test tab F1 0.783 → 0.789, bonne corde 0.897 → 0.899.
- Nouveau `test_constraints.py` (6 tests). Temps d'arrangement d'Asturias complet : 1,2 s.

## 2026-11-15 — Mesure sur de vrais morceaux classiques (mp3 + tablature PDF)
- Données : `classicalGuitarAudioPdf/` (Asturias, Écossaise de Giuliani, Gymnopédie n°1 ; PDF Classical Guitar Shed).
- Nouveau `benchmark/score_pdf.py` : lit la tablature d'un PDF vectoriel sans OCR (portées de 6 lignes dessinées → corde, chiffres Arial → case, petites notes = ornements). Vérifié à la main sur la 1re ligne de l'Écossaise.
- Nouveau `benchmark/tab_pdf_eval.py` : calage partition ↔ transcription par programmation dynamique avec sauts (reprises, D.C., sons hors partition). Alignement : coût moyen 0,02–0,27 ; structure retrouvée (retour au début et coda d'Asturias, reprises de l'Écossaise).
- Résultats (3 104 notes, bonne corde) : solveur seul 61,6 % (Asturias 57,7, Écossaise 70,5, Gymnopédie 80,8) ; solveur + son 47,7 % ; son seul 40,9 %. Le modèle de cordes (cordes métal) ne se transpose pas au nylon. Ré-entraîné avec 2 morceaux nylon et testé sur le 3e : toujours pas mieux que le solveur seul (sauf Écossaise, isolé).
- Décision : « cordes devinées au son » désactivé par défaut. `string_model.step_cost_for(enabled=False)` ; `server.py` : paramètre `sound_strings` ; interface : interrupteur dans Réglages ; `main.py` : `--cordes-son` ; `benchmark/run.py` : `BF_STRING_MODEL=1` pour mesurer l'option (remplace `BF_NO_STRING_MODEL`).
- Étape 2 vérifiée sur ces morceaux : solveur seul 61,0 % (anciennes règles et poids) → 61,6 %.
- Analyse des erreurs : le solveur joue trop haut et évite les cordes à vide (Asturias : 796 des 1 019 erreurs sont des notes jouées à vide dans la tablature ; Écossaise : tablature en 1re position, nous en cases 5–9). Cause probable : poids réglés sur GuitarSet (folk) et coût de transition qui traite une corde à vide comme un déplacement de la main vers la case 0.
- 47 tests OK.

## 2026-11-15 — .gitignore
- `classicalGuitarAudioPdf/` exclu de Git (mp3 et PDF sous droits d'auteur).

## 2026-11-15 — Choix des cordes en classique : modèle de la main + profils de guitare
- Cause des erreurs en classique : un voicing tout à vide « téléportait » la main en case 0 (coût de transition), le solveur évitait donc les cordes à vide (Asturias : note répétée sur le Si à vide).
- `cost_model.py` : `transition_features(..., hand_A, hand_B)`, `hand_states`, `hand_transition_allowed`, `hand_transition_cost` : la main garde sa position pendant les cordes à vide ; les sauts cachés (case 9 → vide → case 2) restent comptés (état = voicing + position de la main).
- `solver.py` : paramètres `hand_model` et `guitar` (profil).
- Nouveau `benchmark/tune_solver_classical.py` : réglage sur les morceaux mp3 + PDF, mesure « un morceau mis de côté ». Régler sur 2 morceaux seuls sur-apprend (87 % en interne, 72 % hors échantillon, poids extrêmes) → objectif moitié classique, moitié GuitarSet dev.
- Mesures, bonne corde, morceau mis de côté (par note) : actuel 61,6 % ; ancien modèle re-réglé ~64,6 % ; modèle de la main re-réglé **~72,7 %** (Asturias 57,7 → 73,0 ; Écossaise 70,5 → 65,9 ; Gymnopédie 80,8 → 78,9).
- Ces poids font moins bien sur la folk (GuitarSet) → deux profils `cost_model.GUITAR_PROFILES` : `classical` (défaut : modèle de la main, poids classiques, sans le son) et `folk` (poids GuitarSet, cordes devinées au son).
- `server.py` : paramètre `guitar` (remplace `sound_strings`) ; interface : liste « Type de guitare » dans Réglages (remplace l'interrupteur) ; `main.py` : `--guitare classique|folk` (remplace `--cordes-son`) ; `benchmark/run.py` : `--guitar` (remplace `BF_STRING_MODEL`) ; `benchmark/tab_pdf_eval.py` : affiche aussi le profil classique.
- Vérifié : GuitarSet test profil folk tab F1 0.789 (inchangé) ; profil classique 0.546 (attendu) ; GAPS notes justes après positions 0.933 (inchangé) ; Asturias : 41 % de cordes à vide (folk 19 %), 0,6 s.
- `test_constraints.py` : +3 tests (modèle de la main). 50 tests OK.

## 2026-11-16 — Nettoyage, serveur non bloquant, pipeline commun, bornes des poids, CI
- **Dépôt** : `isolation_tests/out/` (15 `.wav` dont des extraits sous droits d'auteur, MIDI/JSON bruts) et `solved_progression.json/.musicxml` retirés du suivi Git (fichiers locaux conservés) et ajoutés au `.gitignore`. L'historique Git n'a pas été réécrit : ces fichiers restent dans les anciens commits. Notes de conception déplacées dans `docs/` (`IsolationTest.txt`, `resumeProjet.txt`, `rapport_de_projet.md`).
- **Serveur** : `ThreadingHTTPServer` (un fil par requête) → la page et les réarrangements restent disponibles pendant une analyse audio (vérifié : page servie en ~1 ms pendant une transcription de 22 s). Une seule analyse audio à la fois (`TRANSCRIBE_LOCK`, GPU). Nouveau `GET /api/progress?job=…` (`ProgressBoard`) ; `audio_transcriber.transcribe_notes(progress=…)` publie l'étape en cours (décodage, Demucs, transcription, cordes). Interface : bannière « Analyse : <étape>… (N s) ».
- **Pipeline commun** : nouveau `pipeline.py` (`arrange`, `beat_grid_for`, `to_json`, `to_musicxml`) utilisé par `main.py` et `server.py` (même tablature pour les mêmes réglages). `main.py` : fonction `main(argv)`, option `-o/--output-dir`, sans argument → démo (plus de choix du premier fichier du dossier), `--mode` appliqué aussi aux MIDI, `--capo` validé (0–12), format inconnu refusé.
- **Interface** : ancien solveur JavaScript retiré (~600 lignes : voicings, coûts, Viterbi, lecteur MIDI, doigtés JS). En `file://`, message demandant de lancer `server.py`.
- **Poids** : `cost_model.WEIGHT_SIGNS`, `weight_allowed`, `clamp_weights` ; bornes appliquées dans `benchmark/tune_solver.py` et `tune_solver_classical.py`. Profil classique : `string_holes` −0.4 → 0 et `open_switch` −3.75 → 0 (effet mesuré : bonne corde par note 82,4 → 82,1 % sur les morceaux de réglage ; GuitarSet test 0.606 → 0.608). `string_centroid` (−6) gardé et laissé libre : le retirer coûte 10 points (Asturias 80 → 68 %), changer de corde étant le travail de la main droite en classique. Réglage borné, morceau mis de côté : 68,4 % par note (sans bornes ~72,7 %).
- **Installation / CI** : `pyproject.toml` (extras `audio`, `bench`, commandes `fretboard-arranger` / `fretboard-studio`, config ruff) ; un seul environnement suffit (Basic Pitch = environnement séparé facultatif, documenté). `.github/workflows/tests.yml` : tests unitaires + CLI démo sur CPU.
- **Tests** : `test_pipeline.py` (9 tests : pipeline, accord serveur/CLI, CLI `-o`, suivi de progression) ; `test_constraints.py` +2 (signes des poids). 61 tests OK.

## 2026-11-16 — Phase 1 : régler le choix des cordes sur les tablatures de classtab.org
- Données : archive officielle `classtab.zip` (3 977 tablatures texte, 2 341 MIDI) dans `data/classtab/` (ignoré par Git). Aucune licence sur le site ; les fichiers indiquent « private study, scholarship, or research » → usage local uniquement, rien de redistribué.
- Nouveau `benchmark/classtab.py` : lecture des tablatures texte (portées de 6 lignes, colonnes alignées, cases à 2 chiffres) ; notes liées (h, p, /, \, s, g), harmoniques (<>, []) et notes entre parenthèses ignorées ; accordage standard seulement, capodastre et duos exclus. 1 903 morceaux lisibles (574 000 attaques). Découpage par compositeur (train 1 414 / dev 225 / test 264 morceaux, 261 / 51 / 60 compositeurs). Sur 120 morceaux tirés au hasard, la position réelle figure toujours parmi les voicings générés.
- Nouveau `benchmark/tune_solver_classtab.py` : réglage (bornes de signe) sur 400 morceaux train, mesure sur dev, test, les 3 enregistrements réels (désormais jamais utilisés pour régler) et GuitarSet.
- Résultats (bonne corde) :
  | | classtab dev | classtab test | Asturias | Écossaise | Gymnopédie | réels (par note) |
  |---|---|---|---|---|---|---|
  | poids classiques actuels | 0.736 | 0.756 | 0.803* | 0.956* | 0.795* | 0.821* (~0.727 honnête) |
  | réglés sur classtab | 0.859 | **0.860** | 0.620 | 0.997 | 0.821 | 0.687 |
  (* morceaux qui ont servi à régler ces poids : chiffres optimistes.)
- Analyse d'Asturias : les poids classtab préfèrent la 1re position (cases 2–4) là où la tablature professionnelle joue en position VII–X (choix de timbre) ; les tablatures classtab, souvent amateurs, n'apprennent pas ce choix.
- Nouveau `test_classtab.py` (6 tests du lecteur, sans dépendre des données téléchargées).
- Décision : poids réglés sur classtab adoptés comme profil classique par défaut (`cost_model.CLASSICAL_*_WEIGHTS`). Vérifié avec le solveur du programme : Asturias 0.620, Écossaise 0.997, Gymnopédie 0.821. `string_centroid` réglé sur classtab redevient une pénalité (+6). README : tableau des résultats et limites mis à jour. 67 tests OK.

## 2026-11-16 — Analyse « détaillée » (option rapide / détaillée)
- Option `--qualite rapide|detaille` (CLI), paramètre `quality=fast|detailed` (serveur), liste « Analyse » dans Réglages (interface). `pipeline.arrange(quality=…)`, `solver.solve_with_details(detailed=…)`.
- **Retenu** — modèle « position » de la main (`cost_model.position_states`) : la main (case de l'index) peut rester sous la note la plus basse tant que les notes tiennent dans 4 cases ; nouvelle caractéristique `hand_offset`. Constat préalable : 43 % des notes mal placées (classtab dev) le sont dans des séries de ≥ 5 attaques (passages joués dans une autre position). Poids réglés sur classtab (`benchmark/tune_solver_classtab.py --hand position`) → `cost_model.CLASSICAL_POSITION_*_WEIGHTS`, profil `GUITAR_PROFILES["classical"]["detailed"]`. Bonne corde : classtab test 86,0 → 86,2 % ; vrais enregistrements, bout en bout : 68,7 → 70,1 % (Asturias 62,0 → 63,4 ; Écossaise 99,7 → 100 ; Gymnopédie 82,1 → 84,7). Arrangement ~0,1 s → 0,5–2 s.
- **Essayé, non retenu** — transcription combinée (`hr_transcriber.model_outputs(offset_sec=…)`, `benchmark/tune_ensemble.py`) : F1 notes GAPS test (seuils réglés en validation croisée) gaps 0.9382 → gaps + fl 0.9406 ; passes à découpage décalé sans effet ; GuitarSet test 0.870 → 0.891 (mais guitar_fl seul 0.899). Bout en bout sur les 3 vrais morceaux : moins de notes calées (3 104 → 3 045) et bonne corde 68,7 → 67,2 % (solveur rapide) / 70,1 → 68,0 % (position). Code retiré du programme, expérience conservée.
- `benchmark/tune_solver_classical.py`, `benchmark/tab_pdf_eval.py` : dossiers sans tablature PDF (ex. « Audio without tabs ») ignorés. Caches classtab écrits de façon atomique (un arrêt brutal laissait un cache tronqué).
- Tests : `test_constraints.py` +3 (modèle position), `test_pipeline.py` +2 (qualité). 72 tests OK. Interface vérifiée (liste Analyse → réarrangement détaillé, pas d'erreur console).

## 2026-11-18 — Folk : transcription par guitar_fl
- Le modèle de transcription par défaut dépend du type de guitare (`cost_model.GUITAR_PROFILES[…]["backend"]`, `audio_transcriber.backend_for`, paramètre `guitar` de `transcribe_notes`) : `guitar_gaps` en classique (inchangé), `guitar_fl` en folk. `--backend` / `backend=` restent prioritaires.
- `main.py`, `server.py` et `benchmark/run.py` transmettent le type de guitare. Interface : changer le type de guitare avec un audio chargé réanalyse le morceau (le modèle change).
- Mesure, GuitarSet test complet (180 morceaux, joueurs jamais vus), profil folk : notes justes 0.876 → 0.904 ; bonne corde 0.899 → 0.902 ; tablature juste 0.789 → **0.816** (solos 0.780 → 0.794, accompagnements 0.798 → 0.838). Résultat : `benchmark/results/gs_test_prof_folk_fl.json`.
- `test_pipeline.py` +1 (moteur selon la guitare). 73 tests OK.

## 2026-11-18 — Deux guitares : séparer la partie solo de l'accompagnement
- Idée : dans beaucoup de morceaux, une guitare rythmique accompagne une guitare solo ; la transcription mélange les deux (accords injouables pour un seul guitariste).
- Nouveau banc `benchmark/duo.py` : GuitarSet contient pour chaque extrait une version solo et une version accompagnement (même guitariste, enregistrées séparément) → 180 mixages « deux guitares » (`data/cache/duo/`, ignoré par Git) dont on connaît les notes de chaque partie. Transcription du mixage (profil folk, guitar_fl) puis F1 des notes de chaque partie (hauteur + attaque ±50 ms). Entraînement joueurs 00-02 (90 mixages), mesure joueurs 03-05 (90 mixages).
- Constat : sur le mixage, transcription F1 0.848 ; notes transcrites = 24 % solo, 64 % accompagnement, 12 % fausses.
- Nouveau `parts.py` : 18 caractéristiques par note (hauteur, durée, intensité, taille et rang dans l'accord, hauteur relative au voisinage ±1 s, densité, intervalle avec la note précédente / suivante, notes encore tenues…), `select_part(notes, "all"|"solo"|"comp")`.
- Résultats (F1 solo / accompagnement, joueurs jamais vus) : tout garder 0.410 / 0.716 ; mode « lead » existant 0.472 / — ; note du haut de chaque attaque 0.564 / 0.640 ; régression logistique 0.625 / 0.755 ; **arbres (HistGradientBoosting) 0.660 / 0.772** (notes bien triées 87 %) ; plafond (tri parfait des notes transcrites) 0.919 / 0.819.
- Essayé, non retenu : seconde passe utilisant les prédictions des notes voisines (continuité de la ligne solo) : solo 0.663 → 0.672, accompagnement 0.772 → 0.779 ; gain trop faible pour la complexité.
- Modèle du programme : mêmes réglages, entraîné sur les 180 mixages (`benchmark/duo.py --save` → `models/parts_classifier.joblib`, 400 Ko). scikit-learn ajouté explicitement aux dépendances (déjà installé avec librosa).
- Intégration (option, défaut « tout ») : `pipeline.arrange(part=…)`, `Arrangement.notes` ; `server.py` paramètre `part=all|solo|comp` (refus 400 sinon), réponses `part`, autres modes calculés sur la partie choisie, notes complètes toujours renvoyées ; `main.py --partie tout|solo|accompagnement` ; interface : liste « Partie (deux guitares) » dans Réglages (réarrangement sans retranscrire). Vérifié : CLI sur un mixage test (82 étapes tout, 36 solo, 74 accompagnement), réponses serveur.
- Limites : appris sur deux guitares acoustiques du même guitariste ; non vérifié sur de vrais enregistrements de groupe (guitares électriques, après Demucs) ; sur une guitare seule, laisser « Tout ».
- Tests : `test_parts.py` (4 tests), `test_pipeline.py` +1. 78 tests OK. Interface non testée dans le navigateur (port 8000 occupé par un serveur déjà lancé, avec l'ancien code : le redémarrer).

## 2026-12-08 — Mode entraînement interactif (« Guitar Hero » / mode Attente)
- Idée : ajouter un entraînement ludique 100 % côté navigateur dans `guitarFretVisu/` sans modifier `server.py` ni le pipeline Python : une piste horizontale à 6 cordes avance dès que la guitare (via le microphone Web Audio ou un clic sur le manche) joue la bonne note ou le bon accord.
- Nouveaux modules ES sous `guitarFretVisu/` (sans dépendance externe) :
  - `pitch-detector.js` : détection monophonique YIN (`65–1600 Hz`, CMNDF + interpolation parabolique) ; analyse polyphonique FFT radix-2 fenêtrée Hann (harmoniques `h = 1..4` pondérées, suppression de repisse sub-harmonique aux octaves/quintes et rejet d'accords étrangers) ; `OnsetTracker` (détection de ré-attaque) ; `buildCoachingHint` (indications en français du type *« 1 case trop haut/bas »*, écart en cents).
  - `mic-input.js` : capture `getUserMedia` avec `echoCancellation`, `noiseSuppression` et `autoGainControl` désactivés (sinon le navigateur coupe les notes tenues de guitare) ; `AnalyserNode` (`fftSize = 8192`) isolé de `destination` ; coupure temporaire automatique (`suppressFor`) pendant l'aperçu synthé Karplus-Strong (**Écouter**) ou les clics virtuels sur le manche.
  - `practice-engine.js` : machine à états `PracticeEngine` et persistance `ScoreStore` (`localStorage`, étoiles `0–3★`, précision, meilleure série par morceau/réglages). Deux modes : **Attente** (stabilité sur 2 trames + garde de ré-attaque empêchant une note tenue de sauter les étapes répétées comme le début de *Super Mario Bros*) et **Rythme** (décompte `3-2-1`, défilement calé sur `speedSlider`, compensation de latence audio, fenêtres `Parfait ±120 ms` / `Bien ±260 ms` / `Raté`). Validation des accords en mode **Accord** (simultané) ou **Arpège** (corde par corde). Boucle **A–B**, **Passer**, et clics virtuels sur le manche pour jouer/tester sans micro.
  - `highway-view.js` : rendu `<canvas>` haute résolution (6 cordes `e B G D A E` alignées avec le manche et la tablature, capsules case + doigt `D1–D4`, tiges d'accords, barres de tenue, repères de boucle `A` / `B`, anneaux d'impact et décompte `3-2-1`).
  - `practice.css` & `practice-controller.js` : barre d'outils dédiée, vumètre micro, bandeau de télémétrie + coach en direct, surbrillance émeraude `.note-matched` / `.hit-burst` sur le manche, écran récapitulatif de fin de morceau et raccourcis clavier (`R` écouter, `S` passer, `Espace` pause/écouter, `Échap` quitter).
- `guitarFretVisu/index.html` : ajout du bouton **« S'entraîner »** (avec badge des meilleurs scores), du panneau `#practicePanel` (masqué par défaut) et du pont léger `window.FretboardApp` (`getState`, `goToStep`, `previewCurrentStep`, `setMatchedPositions`, `flashHitPositions`, `subscribe`, garde `Espace`).
- Tests & vérifications :
  - Nouveau `guitarFretVisu/tests/practice.test.mjs` (9 tests Node avec formes d'onde synthétiques guitare : YIN sur les 6 cordes + notes aiguës, rejet du bruit/silence, accords dont basse atténuée, rejet d'accords erronés, garde de ré-attaque sur notes répétées, arpège, clics virtuels, fenêtres de timing du mode Rythme + décalage de latence, boucle A–B, `ScoreStore`) : **9/9 OK** (`node --test guitarFretVisu/tests/practice.test.mjs`).
  - Syntaxe de tous les modules ES vérifiée (`node --input-type=module --check`).
  - Interface vérifiée en direct dans le navigateur sur serveur statique local (`http://127.0.0.1:8765/index.html`, 0 erreur console) : ouverture/fermeture, masquage de `Pause` en mode Attente, retour coach sur fausse note, validation émeraude note par note, **Écouter** / **Passer** / **Boucle A–B**, fin de morceau `Do, La mineur, Fa, Sol` (`★★★ 100%`) et persistance après rechargement, décompte du mode **Rythme**.
  - Limite : la capture micro réelle (`getUserMedia` avec vraie guitare acoustique/électrique) reste à tester manuellement côté utilisateur dans le navigateur.

## 2026-12-08 — Correctifs mode entraînement : détection micro réelle et suppression du défilement automatique
- **Suppression du saut de page automatique (`guitarFretVisu/index.html`)** :
  - Cause : `col.scrollIntoView(...)` dans `renderSequenceStep` faisait défiler toute la fenêtre vers le panneau Tablature au chargement, au lancement d'un morceau et à chaque changement d'étape.
  - Correctif : remplacé par un défilement horizontal strictement interne à `#tabScrollWrapper` (`scrollLeft`) ; `.fretboard-scroll` ne défile horizontalement que si la case active sort de la zone visible, sans jamais déplacer la page verticalement.
- **Détection micro réelle & réglages guitare (`mic-input.js`, `pitch-detector.js`, `practice-engine.js`, `practice-controller.js`, `practice.css`)** :
  - `mic-input.js` : raccordement `source → analyser → GainNode(0) → destination` pour garantir que Chromium/Linux (PipeWire/PulseAudio) tire en continu les trames audio sans rien sortir dans les haut-parleurs ; ajout de `listDevices()` / sélection d'entrée (`#practiceMicSelect` dans Options).
  - `pitch-detector.js` & `practice-engine.js` : suppression de la composante continue (offset DC) dans `computeRms` et `detectMonophonicPitch` ; seuil par défaut abaissé (`rmsGate` `0.014` → `0.004`, curseur `0.001..0.040`), seuils YIN assouplis (`0.20 / 0.30`, tolérance `±50 cents`) ; compression `Math.sqrt` dans `scoreChordMatch` avec garde d'accords étrangers sur les 2 principales notes parasites (tolère une corde grave qui résonne sans fausse validation).
  - Interface micro (`index.html`, `practice.css`, `practice-controller.js`) : vumètre logarithmique en dBFS avec repère visuel du seuil (`#practiceGateMarker`), pastille de note détectée en direct (`#practiceLiveNote`, même en pause), et diagnostic explicite si le micro ne reçoit aucun signal pendant > 3 s.
- **Vérifications** :
  - `node --test guitarFretVisu/tests/practice.test.mjs` : **10/10 OK** (ajout de tests pour signal acoustique faible, offset DC, accords déséquilibrés et rejet d'accords voisins).
  - Syntaxe ES Modules (`node --input-type=module --check`) : **5/5 OK**.
  - Navigateur en direct (`http://127.0.0.1:8765/index.html`, 0 erreur console) : `body.y === 0` vérifié au chargement, lors du changement de morceau, des clics `Étape suivante`, à l'ouverture de **S'entraîner** et au bouton **Passer** ; présence confirmée du repère de seuil, du sélecteur **Entrée micro** et du seuil `0.004`.

## 2026-12-08 — Amélioration de la précision de détection guitare (mesurée sur GuitarSet)
- **Diagnostic sur GuitarSet (mono-micro réel, split `dev`)** : l'ancien détecteur d'accords ne validait que **39,6 %** des accords (avec **13,2 %** de faux positifs) à cause des lobes latéraux de la fenêtre Hann sur les demi-tons voisins (`peakNearHz`), de faux sous-harmoniques et d'une fenêtre trop longue (`8192` échantillons = 186 ms). En monophonique, YIN décrochait sur le sous-harmonique GCD (`D2`, `F3`, `A#2`) dès qu'une corde précédente résonnait encore.
- **Améliorations DSP (`guitarFretVisu/pitch-detector.js` & `practice-engine.js`)** :
  - `computeZeroPaddedSpectrum` : FFT radix-2 avec fenêtrage Hann + zero-padding et tables pré-calculées en cache (`winLen = 4096 → fftSize = 8192`, ~93 ms pour les accords, divisant la latence de moitié).
  - `extractSpectralPeaks` : extraction stricte des maxima locaux avec interpolation parabolique logarithmique (`±10 cents`) et plancher dynamique `max(noiseFloor * 2.5, maxMag * 0.015)` éliminant les lobes de fenêtre.
  - `estimatePolyphonicPitches` & `scoreChordMatch` : poursuite harmonique itérative (*Matching Pursuit*, jusqu'à 6 voix, harmoniques `1..6`, soustraction des harmoniques résiduelles) et rejet des accords erronés (`strongForeign <= 1`, `targetEnergy / totalEnergy >= 0.65`) ; tolérance `±45 cents` et `minClarity = 0.78` sur les notes seules dans `PracticeEngine`.
  - `detectMonophonicPitch` : contre-vérification spectrale `2048 → 4096` sur la même fenêtre courte (`46 ms`) pour corriger les décrochages sous-harmoniques fantômes tout en préservant les cordes graves dont la fondamentale est atténuée (`isBassSeries` via `2*f0` + `3*f0`).
- **Mesures sur GuitarSet (enregistrements micro réels)** :
  - `dev` comparatif (6 solo / 6 comp : 106 notes, 53 accords) : accords **`39,6 % → 88,7 %`** (faux positifs `13,2 % → 3,8 %`, latence médiane `150 → 117 ms`) ; notes seules `90,6 %` (faux positifs sur la note précédente `9,2 % → 5,7 %`, latence `83 ms`).
  - `dev` large (18 solo / 18 comp : 513 notes, 266 accords) : notes seules **`88,7 %`** (`87,5 %` image par image), accords **`86,8 %`** (`4,1 %` faux positifs).
  - `test` jamais vu (joueurs 03–05, 18 solo / 18 comp : 574 notes, 268 accords) : notes seules **`97,0 %`** (`92,5 %` image par image, `4,7 %` faux positifs, `83 ms`), accords **`77,2 %`** (`4,5 %` faux positifs, `100 ms`).
- **Tests** : `guitarFretVisu/tests/practice.test.mjs` complété (sous-harmonique GCD `A3+D4`, basse `E2` atténuée, sinusoïde pure `C3` vs `[C3, C4]`, dyades, `estimatePolyphonicPitches`) — **10/10 OK**, syntaxe ES Modules **5/5 OK**.
