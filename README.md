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
| `~/Documents/GuitarJamAi/.venv/` | transcription (lancée en sous-processus) | `basic-pitch librosa` (+ `pretty_midi mir_eval` pour le banc de test) |

Pour un **MIDI**, seul le Python standard suffit (aucune dépendance externe).
Pour un **fichier audio**, il faut les deux environnements **et `ffmpeg`** installé sur le système.

Recréer les environnements sur une nouvelle machine :

```bash
# Environnement principal
python3.11 -m venv .venv
.venv/bin/pip install numpy torch demucs soundfile scipy

# Environnement de transcription (chemin attendu par audio_transcriber.py)
python3.11 -m venv ~/Documents/GuitarJamAi/.venv
~/Documents/GuitarJamAi/.venv/bin/pip install basic-pitch librosa pretty_midi mir_eval
```

> Le chemin `~/Documents/GuitarJamAi/.venv` est écrit en dur dans `audio_transcriber.py`
> et `isolation_tests/common.py`. À défaut, le programme cherche `basic_pitch` dans le
> Python courant.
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
| `-m`, `--mode` | `full`, `chords`, `lead` | `full` | audio uniquement : arrangement complet / grille d'accords / solo-riffs |

Exemples :

```bash
.venv/bin/python main.py morceau.mid -d hard -t drop_d
.venv/bin/python main.py chanson.mp3 -m chords -d easy -c 2
```

- Sans argument, `main.py` prend **le premier fichier audio/MIDI trouvé dans le dossier courant**
  (attention : `testmar.mid` etc.), sinon génère et utilise `demo_progression.mid`.
- Les fichiers `solved_progression.json` et `solved_progression.musicxml` sont écrits
  **dans le dossier courant**.
- Audio : seules les **90 premières secondes** sont analysées.

### 2. Interface web — `server.py`

```bash
.venv/bin/python server.py
```

Ouvrir **http://localhost:8000/index.html** puis glisser-déposer :

- un **MIDI** (`.mid`) → arrangé directement dans le navigateur (solveur JavaScript) ;
- un **audio** (`.mp3`, `.wav`, `.ogg`, `.m4a`, `.flac`) → envoyé au serveur, transcrit, arrangé ;
- un **JSON** (`solved_progression.json`) → rechargé tel quel.

L'interface affiche le manche, les doigtés, la tablature, joue les accords et permet
d'exporter JSON / MusicXML.

> Sécurité : le serveur n'écoute que sur `127.0.0.1` et refuse les requêtes venant d'autres
> sites. Ouvrir `index.html` directement (en `file://`) ne permet plus d'envoyer de l'audio :
> passer par `http://localhost:8000/`.

### 3. Tests

```bash
# Tests unitaires (solveur, contraintes, doigtés, exports)
.venv/bin/python -m unittest test_solver

# Banc de diagnostic audio étape par étape (Demucs → Basic Pitch → découpage → solveur)
.venv/bin/python -m isolation_tests.run_all "chemin/vers/morceau.mp3" --duration 45 --difficulty medium
```

Le banc écrit ses résultats dans `isolation_tests/out/<morceau>/` (stems, MIDI brut,
`REPORT.md`). Chaque étape peut aussi être lancée seule (`test1_demucs.py` … `test4_solver.py`).
Le protocole est décrit dans `IsolationTest.txt`.

---

## Comment ça marche

```
 Audio ──► Demucs ──► Basic Pitch + CQT + pYIN ──┐
                                                  ├──► TimeSlices ──► voicings jouables ──► Viterbi ──► exports
 MIDI ──────────────────► midi_parser ───────────┘     (notes simultanées)  (constraints)    (solver)
```

1. **Lecture** : les notes sont regroupées en *tranches temporelles* (`TimeSlice`) = notes jouées ensemble.
2. **Simplification** : selon la difficulté, on garde la mélodie + la basse (+ notes internes),
   et on ramène les notes hors tessiture dans la plage de la guitare.
3. **Voicings** : toutes les façons de jouer la tranche sur le manche, filtrées par des règles
   physiques (une note par corde, écartement max, 4 doigts + barré…).
4. **Viterbi** : choisit la suite de voicings qui minimise le coût total =
   coût statique (écartement, hauteur sur le manche) + coût de transition (déplacement de la main,
   doigts conservés).
5. **Doigtés** : attribution index / majeur / annulaire / auriculaire, puis export.

### Fichiers

| Fichier | Rôle |
|---|---|
| `main.py` | point d'entrée en ligne de commande |
| `server.py` | serveur web local + API `POST /api/transcribe` |
| `fretboard.py` | modèle du manche, accordages, capodastre |
| `constraints.py` | profils de difficulté, règles de jouabilité, génération des voicings |
| `cost_model.py` | coûts biomécaniques (statique et transition) |
| `solver.py` | algorithme de Viterbi |
| `fingering.py` | attribution des doigts |
| `midi_parser.py` | lecteur/écrivain MIDI sans dépendance |
| `audio_transcriber.py` | pipeline audio : Demucs, détection tempo/accords, transcription des notes |
| `demucs_separator.py` | séparation des instruments (cache dans `/tmp/bf_demucs_stems_cache`) |
| `tab_exporter.py` | tablature ASCII + export JSON |
| `musicxml_exporter.py` | export MusicXML |
| `converteur.py` | conversions nom de note ↔ numéro MIDI |
| `guitarFretVisu/index.html` | interface web (contient aussi un solveur JS pour les MIDI) |
| `test_solver.py` | tests unitaires |
| `isolation_tests/` | banc de diagnostic audio |
| `CHANGES_LOG.md` | journal des modifications |

### Rappels sur les conventions

- Corde **0** dans le code = **6e corde** (Mi grave) ; l'affichage utilise la numérotation guitare (1 = Mi aigu).
- Case **0** = corde à vide (ou capodastre).
- Numéros MIDI : Do4 = 60, Mi2 (6e corde à vide) = 40.

---

## Limites connues

- Audio limité aux 90 premières secondes.
- Le MusicXML ne conserve pas le rythme (toutes les notes en noires).
- Le solveur JavaScript (MIDI dans le navigateur) diffère légèrement du solveur Python.
- Les notes peuvent être déplacées d'octave pour tenir sur le manche.
