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

Le projet utilise **deux environnements Python** (historique, à unifier un jour) :

| Environnement | Sert à | Paquets nécessaires |
|---|---|---|
| `.venv/` (dans ce dépôt, Python 3.11) | programme principal, Demucs | `numpy torch demucs soundfile scipy` |
| `~/Documents/GuitarJamAi/.venv/` | transcription (lancée en sous-processus) | `basic-pitch librosa` (+ `mir_eval` pour le réglage) |

Pour un **MIDI**, seul le Python standard suffit (aucune dépendance externe).
Pour un **fichier audio**, il faut les deux environnements **et `ffmpeg`** installé sur le système.

Recréer les environnements sur une nouvelle machine :

```bash
# Environnement principal
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Environnement de transcription
python3.11 -m venv ~/Documents/GuitarJamAi/.venv
~/Documents/GuitarJamAi/.venv/bin/pip install -r requirements-transcription.txt
```

> Pour utiliser un autre environnement de transcription :
> `export BF_TRANSCRIBE_PYTHON=/chemin/vers/python`. Par défaut le programme essaie
> `~/Documents/GuitarJamAi/.venv/bin/python`, puis le Python courant.
>
> Demucs utilise le GPU (CUDA) s'il est disponible, sinon le CPU (beaucoup plus lent).
> Le premier lancement télécharge le modèle `htdemucs_6s`.

---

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
| `-b`, `--backend` | `guitar_gaps`, `guitar_fl`, `basic_pitch` | `guitar_gaps` | audio : modèle de transcription (`guitar_gaps` = spécialisé guitare classique, le plus précis) |
| `--bpm` | nombre (20–300) | aucun | audio : tempo approximatif en noires/min ; active le rythme écrit dans le MusicXML |
| `--time-signature` | `4/4`, `3/4`, `6/8`… | `4/4` | audio, avec `--bpm` : signature rythmique |
| `--guitare` | `classique`, `folk` | `classique` | façon de choisir cordes et cases : classique (nylon, cordes à vide, 1re position) ou folk (cordes métal, cordes aussi devinées au son) |
| `-s`, `--source` | `auto`, `solo`, `band` | `auto` | audio : `solo` = guitare seule (pas de séparation, le plus précis), `band` = morceau avec groupe (Demucs isole la guitare), `auto` = détection |

Exemples :

```bash
.venv/bin/python main.py morceau.mid -d hard -t drop_d
.venv/bin/python main.py chanson.mp3 -m chords -d easy -c 2
.venv/bin/python main.py lecon_guitare.mp3 -s solo -d hard
.venv/bin/python main.py valse.mp3 --bpm 90 --time-signature 3/4   # partition avec le rythme
```

- Sans argument, `main.py` prend **le premier fichier audio/MIDI trouvé dans le dossier courant**
  (attention : `testmar.mid` etc.), sinon génère et utilise `demo_progression.mid`.
- Les fichiers `solved_progression.json` et `solved_progression.musicxml` sont écrits
  **dans le dossier courant**.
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

L'interface affiche le manche, les doigtés, la tablature, joue les accords et permet
d'exporter JSON / MusicXML. Le MusicXML vient du serveur : rythme exact pour un MIDI ; pour
un audio, indiquer le tempo (et la mesure) dans le menu **Exporter** avant de télécharger.

> Sécurité : le serveur n'écoute que sur `127.0.0.1` et refuse les requêtes venant d'autres
> sites. Ouvrir `index.html` directement (en `file://`) ne permet plus d'envoyer de l'audio :
> passer par `http://localhost:8000/`.

### 3. Tests

```bash
# Tests unitaires (solveur, contraintes, doigtés, exports, arrangement)
.venv/bin/python -m unittest test_solver test_arrangement

# Banc de diagnostic audio étape par étape (Demucs → Basic Pitch → découpage → solveur)
.venv/bin/python -m isolation_tests.run_all "chemin/vers/morceau.mp3" --duration 45 --difficulty medium
```

Le banc écrit ses résultats dans `isolation_tests/out/<morceau>/` (stems, MIDI brut,
`REPORT.md`). Chaque étape peut aussi être lancée seule (`test1_demucs.py` … `test4_solver.py`).
Le protocole est décrit dans `IsolationTest.txt`.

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

# Régler les seuils de Basic Pitch (environnement de transcription)
~/Documents/GuitarJamAi/.venv/bin/python -m benchmark.tune_basic_pitch

# Régler les poids du solveur, profil folk (tablatures de GuitarSet)
.venv/bin/python -m benchmark.tune_solver

# Régler les poids du solveur, profil classique (morceaux mp3 + PDF, et GuitarSet dev)
.venv/bin/python -m benchmark.tune_solver_classical classicalGuitarAudioPdf

# Entraîner le modèle « quelle corde ? » (joueurs 00-02) et le mesurer (03-05), ~1 min sur GPU
.venv/bin/python -m benchmark.train_string_model

# Mesurer le pipeline avec le profil folk (défaut : --guitar classical)
.venv/bin/python -m benchmark.run --name folk --split test --subset full --backend guitar_gaps --source solo --guitar folk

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

| | Solveur seul | Solveur + son |
|---|---|---|
| Notes sur la bonne corde (`string_acc`) | 0.689 | **0.899** |
| Tablature juste (`tab_f1`) | 0.600 | **0.789** |
| — solos | 0.560 | 0.780 |
| — accompagnements | 0.639 | 0.798 |

Avec les vraies notes (choix corde + case seul) : 0.704 → 0.900. Le son seul, sans le solveur :
0.822.

Choix de la corde, **profil classique** (défaut) — 3 vrais morceaux de guitare classique
(nylon, tablatures PDF Classical Guitar Shed, 3 104 notes comparées) :

| | Bonne corde |
|---|---|
| Profil folk, solveur seul | 61,6 % |
| Profil folk + son (le modèle de cordes ne reconnaît pas le nylon) | 47,7 % |
| **Profil classique** (chaque morceau mesuré avec des poids réglés sans lui) | **~72,7 %** |

Profil classique = la main reste en place pendant les cordes à vide + poids réglés à parts
égales sur les morceaux classiques et GuitarSet. Sur ces mêmes morceaux (poids réglés dessus) :
82,4 %, chiffre optimiste. Sur GuitarSet (folk), ce profil fait moins bien (tab F1 0.546 contre
0.789 pour le profil folk) : choisir le bon type de guitare dans Réglages.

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
| `server.py` | serveur web local + API `POST /api/transcribe` (audio), `/api/midi`, `/api/arrange` (nouveaux réglages) |
| `fretboard.py` | modèle du manche, accordages, capodastre |
| `constraints.py` | profils de difficulté, règles de jouabilité, génération des voicings |
| `cost_model.py` | coûts biomécaniques (statique et transition) |
| `solver.py` | algorithme de Viterbi |
| `fingering.py` | attribution des doigts |
| `midi_parser.py` | lecteur/écrivain MIDI sans dépendance |
| `audio_transcriber.py` | pipeline audio : choix de la source, cache, appel du worker |
| `transcription_worker.py` | Basic Pitch + tempo/accords (tourne dans l'environnement de transcription) |
| `hr_transcriber.py` | modèles guitare haute résolution `guitar_gaps` / `guitar_fl` (moteur par défaut, GPU) |
| `string_model.py` | étape D : probabilité de chaque corde d'après le son, coût ajouté au solveur (`models/string_classifier.pt`) |
| `arrangement.py` | notes fidèles → tranches jouables selon difficulté et mode |
| `benchmark/` | banc de mesure de précision (GuitarSet, morceaux personnels) |
| `demucs_separator.py` | séparation des instruments (cache dans `/tmp/bf_demucs_stems_cache`) |
| `tab_exporter.py` | tablature ASCII + export JSON |
| `musicxml_exporter.py` | export MusicXML (avec le rythme si une grille de temps est fournie) |
| `rhythm.py` | grille de temps, calage des notes sur les temps, valeurs de notes |
| `converteur.py` | conversions nom de note ↔ numéro MIDI |
| `guitarFretVisu/index.html` | interface web (contient aussi un solveur JS pour les MIDI) |
| `test_solver.py`, `test_arrangement.py`, `test_rhythm.py`, `test_string_model.py`, `test_constraints.py` | tests unitaires |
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
- Profil classique réglé sur seulement 3 morceaux (dont Asturias = 78 % des notes) : chiffres
  encore fragiles ; ajouter des morceaux (mp3 + PDF) dans `classicalGuitarAudioPdf/` et relancer
  `benchmark.tune_solver_classical`.
- Une seule voix rythmique : la basse tenue sous une mélodie n'est pas écrite séparément.
- Sans serveur (page ouverte en `file://`), l'interface retombe sur l'ancien solveur JavaScript, moins précis.
- Une note est déplacée d'une octave seulement si elle (ou l'accord) est injouable telle quelle
  (hors tessiture, accord trop étendu). Sur GAPS, le choix des positions ne coûte plus que
  0,5 point de notes justes (0.938 → 0.933).
