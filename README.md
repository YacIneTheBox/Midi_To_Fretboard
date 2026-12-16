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

# 2. Interface web (glisser-déposer audio / MIDI / JSON ou lien YouTube / YouTube Music)
.venv/bin/python server.py
# la page http://localhost:8000/index.html s'ouvre automatiquement (--no-browser pour désactiver)
```

---

## Installation

Un seul environnement Python (3.11) suffit pour tout le projet, MIDI et audio :

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt     # versions exactes testées
# ou, équivalent avec des versions minimales : .venv/bin/pip install -e ".[audio]"
```

- **MIDI seul** : `numpy` suffit (`pip install -e .`).
- **Audio** : il faut aussi **`ffmpeg`** installé sur le système (`yt-dlp` gère en plus les liens
  YouTube / YouTube Music). La transcription haute résolution (`guitar_gaps` en classique,
  `guitar_fl` en folk), Demucs et le modèle des cordes tournent dans ce seul environnement.
  Demucs et les modèles de transcription utilisent le GPU (CUDA) s'il est disponible, sinon le CPU
  (plus lent). Le premier lancement télécharge les modèles.

---

## Utilisation

### 1. En ligne de commande — `main.py`

```bash
.venv/bin/python main.py <fichier_ou_lien_youtube> [options]
```

| Option | Valeurs | Défaut | Rôle |
|---|---|---|---|
| `-d`, `--difficulty` | `hard`, `medium` | `hard` | `hard` (Expert, toutes les notes sur 6 cordes, jeu aux doigts) ou `medium` (Normal, max 3 notes/accord) |
| `-t`, `--tuning` | `standard`, `drop_d`, `dadgad`, `open_g`, `half_step_down` | `standard` | accordage |
| `-c`, `--capo` | entier (`0–12`) | `0` | case du capodastre |
| `--bpm` | nombre (`20–300`) | aucun | audio : tempo approximatif en noires/min ; active le rythme écrit dans le MusicXML |
| `--time-signature` | `4/4`, `3/4`, `6/8`… | `4/4` | audio, avec `--bpm` : signature rythmique |
| `--guitare` | `classique`, `folk` | `classique` | type de guitare : classique (nylon, modèle complet de position de main, transcription `guitar_gaps`) ou folk (cordes métal, transcription `guitar_fl` + cordes devinées au son) |
| `-s`, `--source` | `auto`, `solo`, `band` | `auto` | audio : `solo` = guitare seule (pas de séparation), `band` = morceau avec groupe (Demucs isole la guitare), `auto` = détection |
| `-o`, `--output-dir` | dossier | `.` | où écrire `solved_progression.json` et `.musicxml` |

Exemples :

```bash
.venv/bin/python main.py morceau.mid -t drop_d
.venv/bin/python main.py chanson.mp3 -d medium -c 2
.venv/bin/python main.py lecon_guitare.mp3 -s solo
.venv/bin/python main.py valse.mp3 --bpm 90 --time-signature 3/4   # partition avec le rythme
.venv/bin/python main.py "https://music.youtube.com/watch?v=..."    # YouTube / YouTube Music
```

- Sans argument, `main.py` arrange la progression de démonstration `demo_progression.mid`.
- Les fichiers `solved_progression.json` et `solved_progression.musicxml` sont écrits dans le
  dossier donné par `-o` (par défaut le dossier courant). Ils ne sont pas suivis par Git.
- Le CLI et l'interface web passent par le même code (`pipeline.py`) : mêmes réglages, même tablature.
- Audio : le morceau entier est analysé ; les résultats sont mis en cache
  (`/tmp/bf_demucs_stems_cache`), le 2e lancement est instantané.
- **Rythme du MusicXML** : pour un MIDI, il vient du fichier (carte des tempos, signature,
  durées → mesures, croches, triolets, liaisons, silences). Pour un audio, il faut donner le
  tempo (`--bpm`) : les temps sont suivis autour de ce tempo à partir des attaques des notes.
  Sans `--bpm`, une noire par accord.

### 2. Interface web — `server.py`

```bash
.venv/bin/python server.py
```

Ouvrir **http://localhost:8000/index.html** puis glisser-déposer :

- un **MIDI** (`.mid`) → envoyé au serveur, arrangé par le même moteur que le CLI ;
- un **audio** (`.mp3`, `.wav`, `.ogg`, `.m4a`, `.flac`) → envoyé au serveur, transcrit, arrangé ;
- un **lien YouTube ou YouTube Music** (bouton **YouTube**) → audio téléchargé en cache puis transcrit et arrangé directement ;
- un **JSON** (`solved_progression.json`) → rechargé tel quel.

Le serveur traite chaque requête dans son propre fil : la page reste utilisable pendant une
analyse audio, dont l'étape en cours (décodage, séparation, transcription…) s'affiche avec le
temps écoulé. Une seule analyse audio tourne à la fois (GPU), les suivantes attendent leur tour.

L'interface affiche le manche, les doigtés, la tablature, joue les accords, permet d'enregistrer
directement sa guitare au micro et d'exporter JSON / MusicXML. Le bouton **S'entraîner** ouvre
un mode interactif façon *Guitar Hero* directement dans le navigateur (piste horizontale à 6 cordes,
**Mode Attente** pas à pas ou **Mode Rythme** au tempo, écoute du microphone Web Audio ou clic sur
le manche, mode **Accord / Arpège**, boucle **A–B**, et étoiles sauvegardées localement).

> Sécurité : le serveur n'écoute que sur `127.0.0.1` et refuse les requêtes venant d'autres
> sites. L'interface a besoin du serveur : ouverte directement (`file://`), elle indique de
> lancer `server.py`.

### 3. Tests

```bash
# Tous les tests unitaires Python
.venv/bin/python -m unittest discover -p "test_*.py" -v

# Tests unitaires navigateur (DSP micro + moteur d'entraînement + enregistreur WAV, Node)
node --test guitarFretVisu/tests/practice.test.mjs guitarFretVisu/tests/recorder.test.mjs
```

Les tests unitaires tournent aussi sur GitHub à chaque push / pull request
(`.github/workflows/tests.yml`, CPU uniquement).

---

## Comment ça marche

```
 Audio ─► [Demucs si groupe] ─► hr_transcriber ─┐ notes fidèles ┌─► TimeSlices ─► voicings ─► Viterbi ─► exports
 MIDI  ───────────────────────► midi_parser    ─┘               │  (arrangement  (constraints) (solver)
                                                                └─  Expert/Normal)
```

1. **Transcription fidèle** : liste de notes (début, fin, hauteur, intensité), sans aucune
   simplification. Audio : modèle guitare haute résolution (`guitar_gaps` en classique, `guitar_fl`
   en folk), après séparation Demucs seulement s'il y a un groupe.
2. **Arrangement** (`arrangement.py`) : regroupement en accords (fenêtre 50 ms) ; en `Expert`
   (défaut), toutes les notes sont conservées.
3. **Voicings** (`constraints.py`) : toutes les façons de jouer la tranche sur le manche, filtrées
   par des règles physiques (une note par corde, écartement max, 4 doigts + barré…). En `Expert`,
   jeu au doigt (cordes sautées et basse à vide sous une case haute autorisées, écart jusqu'à 5 cases).
4. **Viterbi** (`solver.py` + `cost_model.py`) : solveur vectorisé NumPy choisissant la suite de
   voicings qui minimise le coût biomécanique (statique + transition). En profil **classique**, le
   modèle détaillé de position de main (`position_states`) garde l'index en place pendant les cordes
   à vide et les passages en position ; en **folk**, le modèle acoustique des cordes (`string_model.py`)
   guide le placement d'après le spectre CQT.
5. **Doigtés et exports** : attribution index / majeur / annulaire / auriculaire (`fingering.py`),
   export JSON, tablature ASCII (`tab_exporter.py`) et MusicXML rythmé (`musicxml_exporter.py` + `rhythm.py`).

### Fichiers

| Fichier | Rôle |
|---|---|
| `main.py` | point d'entrée en ligne de commande |
| `pipeline.py` | notes → tranches → voicings → Viterbi → exports : code commun au CLI et au serveur |
| `server.py` | serveur web local (un fil par requête) + API `POST /api/transcribe`, `/api/youtube`, `/api/midi`, `/api/arrange`, `GET /api/progress` |
| `youtube_downloader.py` | validation et téléchargement audio sécurisé depuis YouTube / YouTube Music (cache dans `/tmp/bf_youtube_audio_cache`) |
| `fretboard.py` | modèle du manche, accordages, capodastre |
| `constraints.py` | profils de difficulté (`hard`, `medium`), règles de jouabilité, génération des voicings |
| `cost_model.py` | coûts biomécaniques (statique, transition et modèle de position de main) |
| `solver.py` | algorithme de Viterbi vectorisé NumPy |
| `fingering.py` | attribution des doigts |
| `midi_parser.py` | lecteur/écrivain MIDI sans dépendance |
| `audio_transcriber.py` | pipeline audio : choix de la source, cache, étiquettes d'accords, probabilités de cordes |
| `hr_transcriber.py` | modèles guitare haute résolution `guitar_gaps` / `guitar_fl` |
| `string_model.py` | probabilité de chaque corde d'après le son (`models/string_classifier.npz`, NumPy pur) |
| `arrangement.py` | notes fidèles → tranches jouables |
| `demucs_separator.py` | séparation des instruments (cache dans `/tmp/bf_demucs_stems_cache`) |
| `tab_exporter.py` | tablature ASCII + export JSON |
| `musicxml_exporter.py` | export MusicXML (avec le rythme si une grille de temps est fournie) |
| `rhythm.py` | grille de temps, calage des notes sur les temps, valeurs de notes |
| `converteur.py` | conversion numéro MIDI → nom de note |
| `guitarFretVisu/index.html` | interface web (affichage, lecture, exports ; l'arrangement vient du serveur) |
| `guitarFretVisu/practice-*.js`, `pitch-detector.js`, `mic-input.js`, `highway-view.js`, `practice.css` | mode entraînement interactif côté navigateur |
| `guitarFretVisu/audio-recorder.js`, `recorder-controller.js` | enregistrement guitare micro → WAV 16 bits + historique local |
| `test_*.py`, `guitarFretVisu/tests/*.test.mjs` | tests unitaires Python et Node |
| `pyproject.toml` | dépendances (`.[audio]`), commandes `fretboard-arranger` / `fretboard-studio` |
| `docs/` | notes de conception (`rapport_de_projet.md`, `resumeProjet.txt`) |
| `CHANGES_LOG.md` | journal des modifications |

### Conventions

- Corde **0** dans le code = **6e corde** (Mi grave) ; l'affichage utilise la numérotation guitare (1 = Mi aigu).
- Case **0** = corde à vide (ou capodastre).
- Numéros MIDI : Do4 = 60, Mi2 (6e corde à vide) = 40.
