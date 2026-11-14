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
| `-s`, `--source` | `auto`, `solo`, `band` | `auto` | audio : `solo` = guitare seule (pas de séparation, le plus précis), `band` = morceau avec groupe (Demucs isole la guitare), `auto` = détection |

Exemples :

```bash
.venv/bin/python main.py morceau.mid -d hard -t drop_d
.venv/bin/python main.py chanson.mp3 -m chords -d easy -c 2
.venv/bin/python main.py lecon_guitare.mp3 -s solo -d hard
```

- Sans argument, `main.py` prend **le premier fichier audio/MIDI trouvé dans le dossier courant**
  (attention : `testmar.mid` etc.), sinon génère et utilise `demo_progression.mid`.
- Les fichiers `solved_progression.json` et `solved_progression.musicxml` sont écrits
  **dans le dossier courant**.
- Audio : le morceau entier est analysé ; les résultats sont mis en cache
  (`/tmp/bf_demucs_stems_cache`), le 2e lancement est instantané.
- La difficulté est appliquée **après** la transcription : `hard` garde toutes les notes,
  `medium` / `easy` retirent les notes trop rapprochées et limitent la taille des accords.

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

# Mesurer le pipeline actuel (72 extraits ; --subset full pour les 360)
.venv/bin/python -m benchmark.run --name essai --source solo

# Comparer deux mesures
.venv/bin/python -m benchmark.run --compare baseline essai

# Régler les seuils de Basic Pitch (environnement de transcription)
~/Documents/GuitarJamAi/.venv/bin/python -m benchmark.tune_basic_pitch

# Régler les poids du solveur (choix corde/case) sur les tablatures de GuitarSet
.venv/bin/python -m benchmark.tune_solver
```

Les réglages trouvés sont reportés à la main dans `transcription_worker.py` (`DEFAULT_PARAMS`)
et `cost_model.py` (`STATIC_WEIGHTS`, `TRANSITION_WEIGHTS`).

Résultats actuels (GuitarSet, joueurs non utilisés pour le réglage) :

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
   simplification. Audio : Basic Pitch, après séparation Demucs seulement s'il y a un groupe.
2. **Arrangement** (`arrangement.py`) : regroupement en accords (fenêtre 50 ms), puis selon la
   difficulté, retrait des notes trop rapprochées et réduction des accords (mélodie + basse +
   notes internes réparties).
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
| `audio_transcriber.py` | pipeline audio : choix de la source, cache, appel du worker |
| `transcription_worker.py` | Basic Pitch + tempo/accords (tourne dans l'environnement de transcription) |
| `arrangement.py` | notes fidèles → tranches jouables selon difficulté et mode |
| `benchmark/` | banc de mesure de précision (GuitarSet, morceaux personnels) |
| `demucs_separator.py` | séparation des instruments (cache dans `/tmp/bf_demucs_stems_cache`) |
| `tab_exporter.py` | tablature ASCII + export JSON |
| `musicxml_exporter.py` | export MusicXML |
| `converteur.py` | conversions nom de note ↔ numéro MIDI |
| `guitarFretVisu/index.html` | interface web (contient aussi un solveur JS pour les MIDI) |
| `test_solver.py`, `test_arrangement.py` | tests unitaires |
| `isolation_tests/` | banc de diagnostic audio |
| `CHANGES_LOG.md` | journal des modifications |

### Rappels sur les conventions

- Corde **0** dans le code = **6e corde** (Mi grave) ; l'affichage utilise la numérotation guitare (1 = Mi aigu).
- Case **0** = corde à vide (ou capodastre).
- Numéros MIDI : Do4 = 60, Mi2 (6e corde à vide) = 40.

---

## Limites connues

- Le MusicXML ne conserve pas le rythme (toutes les notes en noires).
- Le solveur JavaScript (MIDI déposé dans le navigateur) utilise encore les anciens poids et l'ancien arrangement.
- Les notes peuvent être déplacées d'octave pour tenir sur le manche.
- Un MIDI déposé dans l'interface web est encore arrangé par l'ancien code JavaScript (fusion des notes rapides en accords) ; le CLI utilise le nouvel arrangement.
