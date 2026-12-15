# Midi_To_Fretboard — Biomechanical Fretboard Arranger

Convertit un fichier **MIDI** ou **audio** (mp3, wav…) en **tablature de guitare jouable** :
pour chaque note ou accord, l'outil choisit *où* le jouer sur le manche en minimisant
l'effort de la main gauche (déplacements, écartement, doigts conservés).

Sorties : tablature ASCII dans le terminal, `solved_progression.json` (visualiseur web)
et `solved_progression.musicxml` (MuseScore, Guitar Pro, TuxGuitar).

---

## Démarrage rapide

```bash
cd ~/Documents/GitHub/Midi_To_Fretboard

# 1. Un fichier MIDI → tablature dans le terminal
.venv/bin/python main.py demo_progression.mid

# 2. Interface web (glisser-déposer audio / MIDI / JSON)
.venv/bin/python server.py
# la page http://localhost:8000/index.html s'ouvre automatiquement (--no-browser pour désactiver)
```

---

## Installation

Un seul environnement Python (3.11) suffit pour tout le projet, MIDI et audio :

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt     # versions exactes testées
# ou, équivalent avec des versions minimales : .venv/bin/pip install -e ".[audio,bench]"
```

- **MIDI seul** : `numpy` suffit (`pip install -e .`).
- **Audio** : il faut aussi **`ffmpeg`** installé sur le système. Le moteur par défaut
  (`guitar_gaps`), Demucs et le modèle des cordes tournent dans cet environnement.
  Demucs et le modèle de transcription utilisent le GPU (CUDA) s'il est disponible, sinon le
  CPU (beaucoup plus lent). Le premier lancement télécharge les modèles.
- **Basic Pitch** (moteur facultatif `-b basic_pitch`) : il impose TensorFlow et numpy < 2,
  incompatibles avec l'environnement principal. Il tourne donc dans un second environnement,
  appelé en sous-processus :

  ```bash
  python3.11 -m venv ~/.venvs/basic-pitch
  ~/.venvs/basic-pitch/bin/pip install -r requirements-transcription.txt
  export BF_TRANSCRIBE_PYTHON=~/.venvs/basic-pitch/bin/python
  ```
  Sans `BF_TRANSCRIBE_PYTHON`, le programme essaie `~/Documents/GuitarJamAi/.venv/bin/python`
  (ancien emplacement), puis le Python courant.

## Utilisation

### 1. En ligne de commande — `main.py`

```bash
.venv/bin/python main.py <fichier> [options]
```

| Option | Valeurs | Défaut | Rôle |
|---|---|---|---|
| `-d`, `--difficulty` | `easy`, `medium`, `hard` | `medium` | notes max par accord (2 / 3 / 6), écartement, densité |
| `-t`, `--tuning` | `standard`, `drop_d`, `dadgad`, `open_g`, `half_step_down` | `standard` | accordage |
| `-c`, `--capo` | entier | `0` | case du capodastre |
| `-m`, `--mode` | `full`, `chords`, `lead` | `full` | arrangement complet / grille d'accords (audio) / mélodie + doubles-cordes |
| `-b`, `--backend` | `guitar_gaps`, `guitar_fl`, `basic_pitch` | selon `--guitare` | audio : modèle de transcription ; par défaut `guitar_gaps` en classique (le plus précis sur nylon), `guitar_fl` en folk (le plus précis sur cordes métal) |
| `--bpm` | nombre (20–300) | aucun | audio : tempo approximatif en noires/min ; active le rythme écrit dans le MusicXML |
| `--time-signature` | `4/4`, `3/4`, `6/8`… | `4/4` | audio, avec `--bpm` : signature rythmique |
| `--guitare` | `classique`, `folk` | `classique` | façon de choisir cordes et cases : classique (nylon, cordes à vide, 1re position) ou folk (cordes métal, cordes aussi devinées au son) |
| `-s`, `--source` | `auto`, `solo`, `band` | `auto` | audio : `solo` = guitare seule (pas de séparation, le plus précis), `band` = morceau avec groupe (Demucs isole la guitare), `auto` = détection |
| `--partie` | `tout`, `solo`, `accompagnement` | `tout` | deux guitares en même temps (rythmique + solo) : ne garder qu'une partie (voir « Deux guitares ») |
| `--qualite` | `rapide`, `detaille` | `rapide` | `detaille` : choix des cordes plus long et un peu plus précis (guitare classique : position réelle de la main) |
| `-o`, `--output-dir` | dossier | `.` | où écrire `solved_progression.json` et `.musicxml` |

Exemples :

```bash
.venv/bin/python main.py morceau.mid -d hard -t drop_d
.venv/bin/python main.py chanson.mp3 -m chords -d easy -c 2
.venv/bin/python main.py lecon_guitare.mp3 -s solo -d hard
.venv/bin/python main.py valse.mp3 --bpm 90 --time-signature 3/4   # partition avec le rythme
```

- Sans argument, `main.py` arrange la progression de démonstration `demo_progression.mid`.
- Les fichiers `solved_progression.json` et `solved_progression.musicxml` sont écrits dans le
  dossier donné par `-o` (par défaut le dossier courant). Ils ne sont pas suivis par Git.
- Le CLI et l'interface web passent par le même code (`pipeline.py`) : mêmes réglages, même
  tablature. `--mode` s'applique aussi aux MIDI.
- Audio : le morceau entier est analysé ; les résultats sont mis en cache
  (`/tmp/bf_demucs_stems_cache`), le 2e lancement est instantané.
- **Rythme du MusicXML** : pour un MIDI, il vient du fichier (carte des tempos, signature,
  durées → mesures, croches, triolets, liaisons, silences). Pour un audio, il faut donner le
  tempo (`--bpm`) : les temps sont suivis autour de ce tempo à partir des attaques des notes.
  Sans `--bpm`, une noire par accord (la détection automatique du tempo n'est pas fiable sur
  la guitare classique, voir `benchmark/beats.py`).
- La difficulté est appliquée **après** la transcription : `hard` garde toutes les notes,
  `medium` / `easy` retirent les notes trop rapprochées et limitent la taille des accords.

### 2. Interface web — `server.py`

```bash
.venv/bin/python server.py
```

Ouvrir **http://localhost:8000/index.html** puis glisser-déposer :

- un **MIDI** (`.mid`) → envoyé au serveur, arrangé par le même moteur que le CLI ;
- un **audio** (`.mp3`, `.wav`, `.ogg`, `.m4a`, `.flac`) → envoyé au serveur, transcrit, arrangé ;
- un **JSON** (`solved_progression.json`) → rechargé tel quel.

Le serveur traite chaque requête dans son propre fil : la page reste utilisable pendant une
analyse audio, dont l'étape en cours (décodage, séparation, transcription…) s'affiche avec le
temps écoulé. Une seule analyse audio tourne à la fois (GPU), les suivantes attendent leur tour.

L'interface affiche le manche, les doigtés, la tablature, joue les accords et permet
d'exporter JSON / MusicXML. Le MusicXML vient du serveur : rythme exact pour un MIDI ; pour
un audio, indiquer le tempo (et la mesure) dans le menu **Exporter** avant de télécharger.

Le bouton **S'entraîner** ouvre un mode interactif façon *Guitar Hero* directement dans le navigateur
(piste horizontale à 6 cordes, **Mode Attente** pas à pas ou **Mode Rythme** au tempo,
écoute du microphone Web Audio ou clic sur le manche, mode **Accord / Arpège**, boucle **A–B**,
et étoiles sauvegardées localement).

> Sécurité : le serveur n'écoute que sur `127.0.0.1` et refuse les requêtes venant d'autres
> sites. L'interface a besoin du serveur : ouverte directement (`file://`), elle indique de
> lancer `server.py` (l'ancien solveur JavaScript, moins précis, a été retiré).

### 3. Tests

```bash
# Tous les tests unitaires (solveur, contraintes, doigtés, exports, arrangement, rythme,
# modèle des cordes, pipeline commun, CLI, suivi de progression du serveur)
.venv/bin/python -m unittest discover -p "test_*.py"

# Tests unitaires de l'entraînement interactif navigateur (DSP micro + moteur de jeu, Node)
node --test guitarFretVisu/tests/practice.test.mjs

# Banc de diagnostic audio étape par étape (Demucs → Basic Pitch → découpage → solveur)
.venv/bin/python -m isolation_tests.run_all "chemin/vers/morceau.mp3" --duration 45 --difficulty medium
```

Le banc écrit ses résultats dans `isolation_tests/out/<morceau>/` (stems, MIDI brut,
`REPORT.md`). Chaque étape peut aussi être lancée seule (`test1_demucs.py` … `test4_solver.py`).
Le protocole est décrit dans `docs/IsolationTest.txt`. Ces sorties ne sont pas suivies par Git.

Les tests unitaires tournent aussi sur GitHub à chaque push / pull request
(`.github/workflows/tests.yml`, CPU uniquement).

### 4. Benchmark de précision — `benchmark/`

Mesure objective de la transcription sur **GuitarSet** (360 extraits de guitare seule annotés
note par note avec corde et case) et sur tes propres morceaux.

```bash
# Télécharger GuitarSet (~700 Mo) dans data/guitarset/ (ignoré par Git)
mkdir -p data/guitarset && cd data/guitarset
curl -L -o a.zip https://zenodo.org/api/records/3371780/files/annotation.zip/content
curl -L -o m.zip https://zenodo.org/api/records/3371780/files/audio_mono-mic.zip/content
unzip -q a.zip -d annotation && unzip -q m.zip -d audio_mono-mic && rm *.zip && cd ../..

# Télécharger le split test de GAPS (guitare classique, ~1,2 Go) dans data/gaps/
mkdir -p data/gaps/audio data/gaps/midi && cd data/gaps
curl -sL -o gaps_metadata_with_splits.csv https://huggingface.co/datasets/xavriley/GAPS/resolve/main/gaps_metadata_with_splits.csv
python3 -c "import csv;[print(r['audio_path']+'\n'+r['midi_path']) for r in csv.DictReader(open('gaps_metadata_with_splits.csv')) if r['split']=='test']" \
  | while read p; do curl -sfL -o "$p" "https://huggingface.co/datasets/xavriley/GAPS/resolve/main/$p"; done
cd ../..

# Mesurer le pipeline actuel (72 extraits ; --subset full pour les 360)
.venv/bin/python -m benchmark.run --name essai --source solo

# Guitare classique (GAPS test) avec un moteur donné
.venv/bin/python -m benchmark.run --name classique --dataset gaps --source solo --backend guitar_gaps

# Comparer deux mesures
.venv/bin/python -m benchmark.run --compare baseline essai

# Régler les seuils de Basic Pitch (environnement Basic Pitch, voir Installation)
"$BF_TRANSCRIBE_PYTHON" -m benchmark.tune_basic_pitch

# Régler les poids du solveur, profil folk (tablatures de GuitarSet)
.venv/bin/python -m benchmark.tune_solver

# Ancien réglage du profil classique (3 morceaux mp3 + PDF et GuitarSet dev) — remplacé par
# benchmark.tune_solver_classtab (voir plus bas)
.venv/bin/python -m benchmark.tune_solver_classical classicalGuitarAudioPdf

# Entraîner le modèle « quelle corde ? » (joueurs 00-02) et le mesurer (03-05), ~1 min sur GPU
.venv/bin/python -m benchmark.train_string_model

# Mesurer le pipeline avec le profil folk (défaut : --guitar classical)
.venv/bin/python -m benchmark.run --name folk --split test --subset full --backend guitar_gaps --source solo --guitar folk

# Tablatures classtab.org (~4 000 tablatures texte de guitare classique, usage privé / recherche
# uniquement, ne rien redistribuer) dans data/classtab/ (ignoré par Git)
mkdir -p data/classtab && curl -sSfL -o data/classtab/classtab.zip https://www.classtab.org/zip/classtab.zip
unzip -q data/classtab/classtab.zip -d data/classtab/site
.venv/bin/python -m benchmark.classtab                       # morceaux lisibles par partie
.venv/bin/python -m benchmark.tune_solver_classtab --train 400   # réglage du profil classique (~15 min)

# Vrais morceaux classiques : un dossier par morceau avec un .mp3 et sa tablature .pdf (vectorielle)
.venv/bin/python -m benchmark.tab_pdf_eval classicalGuitarAudioPdf
```

Tablatures PDF : `benchmark/score_pdf.py` lit les chiffres d'une tablature gravée (PDF
vectoriel, pas scanné) sans OCR ; `benchmark/tab_pdf_eval.py` cale la partition sur
l'enregistrement (reprises, sauts et sons hors partition gérés) puis compare les cordes.

Les réglages trouvés sont reportés à la main dans `transcription_worker.py` (`DEFAULT_PARAMS`)
et `cost_model.py` (`STATIC_WEIGHTS`, `TRANSITION_WEIGHTS`).

Moteurs de transcription comparés (F1 notes) :

| | Basic Pitch | guitar_fl | **guitar_gaps** (défaut) |
|---|---|---|---|
| GAPS test (guitare classique) | 0.806 | 0.925 | **0.938** |
| GuitarSet test (acoustique) | 0.823 | 0.904 | 0.876 |

Choix de la corde, **profil folk** (cordes métal ; étape D = cordes devinées au son ; GuitarSet
test = joueurs jamais vus, `guitar_gaps`) :

| | Solveur seul | Solveur + son | Solveur + son, transcription `guitar_fl` (défaut folk) |
|---|---|---|---|
| Notes justes (`note_f1`) | 0.876 | 0.876 | **0.904** |
| Notes sur la bonne corde (`string_acc`) | 0.689 | 0.899 | **0.902** |
| Tablature juste (`tab_f1`) | 0.600 | 0.789 | **0.816** |
| — solos | 0.560 | 0.780 | **0.794** |
| — accompagnements | 0.639 | 0.798 | **0.838** |

Avec les vraies notes (choix corde + case seul) : 0.704 → 0.900. Le son seul, sans le solveur :
0.822.

Choix de la corde, **profil classique** (défaut). Poids réglés sur 400 tablatures de
classtab.org (`benchmark.tune_solver_classtab`), mesurés sur des données jamais utilisées pour
régler : 264 tablatures de compositeurs absents de l'entraînement, et 3 vrais enregistrements
de guitare classique (nylon, tablatures PDF Classical Guitar Shed, 3 104 notes comparées) :

| Bonne corde | classtab test | Asturias | Écossaise | Gymnopédie |
|---|---|---|---|---|
| Profil folk, solveur seul | 61,4 % | 60,1 % | 45,0 % | 75,3 % |
| Ancien profil classique (réglé sur les 3 morceaux, mesuré sans chacun) | 75,6 % | ~73 % | ~66 % | ~79 % |
| **Profil classique actuel** (réglé sur classtab) | **86,0 %** | 62,0 % | **99,7 %** | **82,1 %** |
| **Analyse détaillée** (position réelle de la main) | **86,2 %** | **63,4 %** | **100 %** | **84,7 %** |

**Analyse détaillée** (`--qualite detaille`, ou Réglages → Analyse dans l'interface) : la main
peut rester posée en position (index sur une case, les autres doigts sur les 3 suivantes) au lieu
d'être supposée sur la note la plus basse de chaque accord (`cost_model.position_states`). Environ
4 fois plus d'états à explorer : l'arrangement passe de ~0,1 s à ~0,5–2 s par morceau. Sans effet
pour le profil folk. Une transcription combinant deux modèles (`guitar_gaps` + `guitar_fl`) a
aussi été essayée (`benchmark/tune_ensemble.py`) : +0,24 point de F1 sur GAPS, mais moins bonne de
bout en bout sur les vrais enregistrements → non retenue.

Profil classique = la main reste en place pendant les cordes à vide + poids réglés sur
classtab. Asturias recule : la tablature professionnelle joue un passage en position VII–X
(choix de timbre) alors que ces poids préfèrent la 1re position, majoritaire dans classtab.
Les poids ont un sens imposé au réglage (`cost_model.WEIGHT_SIGNS` : une pénalité reste ≥ 0,
un bonus ≤ 0). Sur GuitarSet (folk), ce profil fait nettement moins bien (vraies notes, solveur
seul : 45,7 % contre 70,2 % pour le profil folk) : choisir le bon type de guitare dans Réglages.

**Deux guitares** (`--partie solo|accompagnement`, ou Réglages → Partie dans l'interface) :
quand une guitare rythmique et une guitare solo jouent ensemble, la transcription mélange les deux
(accords injouables pour un seul guitariste). `parts.py` trie chaque note transcrite d'après son
contexte (hauteur, place dans l'accord, voisins mélodiques, densité…) avec un classifieur
(`models/parts_classifier.joblib`, scikit-learn). Banc `benchmark/duo.py` : les versions solo et
accompagnement de chaque extrait GuitarSet, mixées (vérité connue pour chaque partie) ; entraîné
sur les joueurs 00-02, mesuré sur 03-05 (F1 des notes de chaque partie) :

| | Solo | Accompagnement |
|---|---|---|
| Tout garder | 0.410 | 0.716 |
| Mode « lead » existant | 0.472 | — |
| Note du haut de chaque attaque | 0.564 | 0.640 |
| **Tri appris** | **0.660** | **0.772** |
| Plafond (tri parfait des notes transcrites) | 0.919 | 0.819 |

Limites : appris sur deux guitares acoustiques du même guitariste (GuitarSet) ; non vérifié sur
de vrais enregistrements de groupe (guitares électriques, après Demucs). Sur une guitare seule,
laisser « Tout » (le tri retirerait des notes à tort).

Résultats avec Basic Pitch (GuitarSet, joueurs non utilisés pour le réglage) :

| | Ancien pipeline | Actuel |
|---|---|---|
| Notes justes (F1) | 0.655 | 0.801 |
| Notes sur la bonne corde | 0.460 | 0.670 |
| Tablature juste (F1) | 0.302 | 0.540 |

Métriques (moyenne par morceau) :

| Métrique | Sens |
|---|---|
| `note_f1` | notes justes (hauteur exacte, attaque à ±50 ms) — **la métrique principale** |
| `note_p` / `note_r` | précision (pas de fausses notes) / rappel (pas de notes oubliées) |
| `note_off_f1` | idem + durée correcte |
| `chroma_f1` | idem en ignorant l'octave (repère les erreurs d'octave) |
| `string_acc` | parmi les notes justes, part jouée sur la même corde que le guitariste |
| `tab_f1` | tablature finale : hauteur + corde justes |

Étapes mesurées : `notes` (sortie brute du transcripteur), `slices` (après arrangement),
`tab` (après solveur). Le split `dev` (joueurs 00-02) sert à régler, `test` (03-05) à vérifier.

Morceaux personnels : déposer `benchmark/custom/<nom>.mp3` + `<nom>.mid` (référence exportée
depuis Guitar Pro / MuseScore), puis `--dataset custom`.

---

## Comment ça marche

```
 Audio ─► [Demucs si groupe] ─► Basic Pitch ─┐ notes fidèles  ┌─► TimeSlices ─► voicings ─► Viterbi ─► exports
 MIDI ───────────────────────► midi_parser ──┘ (début, fin,   │   (arrangement   (constraints) (solver)
                                               hauteur)  ─────┘    difficulté/mode)
```

1. **Transcription fidèle** : liste de notes (début, fin, hauteur, intensité), sans aucune
   simplification. Audio : modèle guitare `guitar_gaps` (ou Basic Pitch), après séparation
   Demucs seulement s'il y a un groupe.
2. **Arrangement** (`arrangement.py`) : regroupement en accords (fenêtre 50 ms), puis selon la
   difficulté, retrait des notes trop rapprochées et réduction des accords (mélodie + basse +
   notes internes réparties).
3. **Voicings** : toutes les façons de jouer la tranche sur le manche, filtrées par des règles
   physiques (une note par corde, écartement max, 4 doigts + barré…). En Expert, jeu au doigt :
   cordes sautées et basse à vide sous une case haute autorisées, écart jusqu'à 5 cases. Les
   notes ne sont déplacées d'une octave que si elles sont impossibles à jouer telles quelles.
4. **Viterbi** : choisit la suite de voicings qui minimise le coût total =
   coût statique (écartement, hauteur sur le manche) + coût de transition (déplacement de la main,
   doigts conservés). Deux profils (Réglages → Type de guitare) : **classique** (la main reste en
   place pendant les cordes à vide, poids réglés sur de vrais morceaux classiques) et **folk**
   (poids GuitarSet + coût « le son indique une autre corde », `string_model.py`).
5. **Doigtés** : attribution index / majeur / annulaire / auriculaire, puis export.

### Fichiers

| Fichier | Rôle |
|---|---|
| `main.py` | point d'entrée en ligne de commande |
| `pipeline.py` | notes → tranches → voicings → Viterbi → exports : code commun au CLI et au serveur |
| `server.py` | serveur web local (un fil par requête) + API `POST /api/transcribe` (audio), `/api/midi`, `/api/arrange` (nouveaux réglages), `GET /api/progress` (avancement d'une analyse) |
| `fretboard.py` | modèle du manche, accordages, capodastre |
| `constraints.py` | profils de difficulté, règles de jouabilité, génération des voicings |
| `cost_model.py` | coûts biomécaniques (statique et transition) |
| `solver.py` | algorithme de Viterbi |
| `fingering.py` | attribution des doigts |
| `midi_parser.py` | lecteur/écrivain MIDI sans dépendance |
| `audio_transcriber.py` | pipeline audio : choix de la source, cache, appel du worker |
| `transcription_worker.py` | Basic Pitch + tempo/accords (tourne dans l'environnement de transcription) |
| `hr_transcriber.py` | modèles guitare haute résolution `guitar_gaps` / `guitar_fl` (moteur par défaut, GPU) |
| `parts.py` | deux guitares : tri des notes entre partie solo et accompagnement (`models/parts_classifier.joblib`) |
| `string_model.py` | étape D : probabilité de chaque corde d'après le son, coût ajouté au solveur (`models/string_classifier.pt`) |
| `arrangement.py` | notes fidèles → tranches jouables selon difficulté et mode |
| `benchmark/` | banc de mesure de précision (GuitarSet, morceaux personnels) |
| `demucs_separator.py` | séparation des instruments (cache dans `/tmp/bf_demucs_stems_cache`) |
| `tab_exporter.py` | tablature ASCII + export JSON |
| `musicxml_exporter.py` | export MusicXML (avec le rythme si une grille de temps est fournie) |
| `rhythm.py` | grille de temps, calage des notes sur les temps, valeurs de notes |
| `converteur.py` | conversions nom de note ↔ numéro MIDI |
| `guitarFretVisu/index.html` | interface web (affichage, lecture, exports ; l'arrangement vient du serveur) |
| `guitarFretVisu/practice-*.js`, `pitch-detector.js`, `mic-input.js`, `highway-view.js`, `practice.css` | mode entraînement interactif côté navigateur (piste 6 cordes, détection micro YIN/FFT, modes Attente/Rythme, boucle A–B, tests `guitarFretVisu/tests/practice.test.mjs`) |
| `test_*.py` | tests unitaires |
| `pyproject.toml` | dépendances (`.[audio]`, `.[bench]`), commandes `fretboard-arranger` / `fretboard-studio` |
| `docs/` | notes de conception (rapport, résumé, protocole des tests d'isolation) |
| `isolation_tests/` | banc de diagnostic audio |
| `CHANGES_LOG.md` | journal des modifications |

### Rappels sur les conventions

- Corde **0** dans le code = **6e corde** (Mi grave) ; l'affichage utilise la numérotation guitare (1 = Mi aigu).
- Case **0** = corde à vide (ou capodastre).
- Numéros MIDI : Do4 = 60, Mi2 (6e corde à vide) = 40.

---

## Limites connues

- Rythme écrit, audio : seulement si le tempo est donné, et approximatif sur un jeu libre
  (rubato) : même avec des notes parfaites et le vrai tempo, ~60 % des débuts de mesure de
  GAPS tombent sur un temps suivi. Les fins de note transcrites étant imprécises, l'audio est
  écrit lié (pas de silences).
- Rythme écrit, MIDI : exact pour un MIDI issu d'une partition ; un MIDI joué sans métronome
  donne de fausses mesures. Seule la première signature du fichier est utilisée.
- Cordes devinées au son (profil folk) : entraîné sur cordes métal ; ne reconnaît pas le nylon,
  d'où son absence du profil classique. Sans effet en accordage non standard, avec capodastre
  ou pour un MIDI.
- Profil classique réglé sur des tablatures classtab (souvent amateurs, 1re position privilégiée) :
  les choix de timbre des interprètes (passage joué haut sur le manche, comme dans Asturias) ne
  sont pas appris. Seulement 3 vrais enregistrements pour vérifier : en ajouter (mp3 + PDF)
  dans `classicalGuitarAudioPdf/`.
- Une seule voix rythmique : la basse tenue sous une mélodie n'est pas écrite séparément.
- Une note est déplacée d'une octave seulement si elle (ou l'accord) est injouable telle quelle
  (hors tessiture, accord trop étendu). Sur GAPS, le choix des positions ne coûte plus que
  0,5 point de notes justes (0.938 → 0.933).
