"""
Chargement des jeux de données de référence (vérité terrain) pour le banc de mesure.

- GuitarSet (Xi et al., 2018) : guitare acoustique seule, annotée note par note
  avec la corde et la case. Attendu dans `data/guitarset/annotation/*.jams`
  et `data/guitarset/audio_mono-mic/*_mic.wav`.
- Morceaux personnels : `benchmark/custom/<nom>.<mp3|wav|...>` + `<nom>.mid`
  (MIDI de référence, par exemple exporté depuis Guitar Pro / MuseScore).
"""
import json
import os
from dataclasses import dataclass, field

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GUITARSET_DIR = os.path.join(PROJECT_DIR, "data", "guitarset")
CUSTOM_DIR = os.path.join(PROJECT_DIR, "benchmark", "custom")

# Accordage standard de GuitarSet, de la 6e corde (index 0) à la 1re (index 5)
GUITARSET_TUNING = (40, 45, 50, 55, 59, 64)
AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".ogg", ".m4a")


@dataclass(frozen=True)
class RefNote:
    start: float
    end: float
    pitch: int
    string: int | None = None  # 0 = 6e corde (convention du projet)
    fret: int | None = None


@dataclass
class Track:
    track_id: str
    audio_path: str
    notes: list[RefNote]
    meta: dict = field(default_factory=dict)


def _load_guitarset_jams(jams_path: str) -> list[RefNote]:
    with open(jams_path, "r", encoding="utf-8") as f:
        jam = json.load(f)

    notes: list[RefNote] = []
    for ann in jam["annotations"]:
        if ann["namespace"] != "note_midi":
            continue
        string_idx = int(ann["annotation_metadata"]["data_source"])
        open_pitch = GUITARSET_TUNING[string_idx]
        for obs in ann["data"]:
            pitch = int(round(float(obs["value"])))
            start = float(obs["time"])
            notes.append(
                RefNote(
                    start=start,
                    end=start + float(obs["duration"]),
                    pitch=pitch,
                    string=string_idx,
                    fret=pitch - open_pitch,
                )
            )
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def load_guitarset(split: str = "all", subset: str = "small") -> list[Track]:
    """
    split  : 'dev' (joueurs 00-02, pour régler les paramètres), 'test' (joueurs 03-05,
             pour mesurer sans biais) ou 'all'.
    subset : 'small' (1 extrait sur 5, ~72 sur 360) ou 'full'.
    """
    ann_dir = os.path.join(GUITARSET_DIR, "annotation")
    audio_dir = os.path.join(GUITARSET_DIR, "audio_mono-mic")
    if not os.path.isdir(ann_dir):
        raise FileNotFoundError(
            f"GuitarSet introuvable dans {GUITARSET_DIR}. Voir README (section Benchmark)."
        )

    tracks: list[Track] = []
    for idx, fname in enumerate(sorted(f for f in os.listdir(ann_dir) if f.endswith(".jams"))):
        track_id = fname[: -len(".jams")]
        player = int(track_id[:2])
        if split == "dev" and player > 2:
            continue
        if split == "test" and player <= 2:
            continue
        if subset == "small" and idx % 5 != 0:
            continue
        audio_path = os.path.join(audio_dir, f"{track_id}_mic.wav")
        if not os.path.exists(audio_path):
            continue
        style = track_id.split("_")[1].split("-")[0]
        tracks.append(
            Track(
                track_id=track_id,
                audio_path=audio_path,
                notes=_load_guitarset_jams(os.path.join(ann_dir, fname)),
                meta={
                    "dataset": "guitarset",
                    "player": player,
                    "style": style.rstrip("0123456789"),
                    "kind": "solo" if track_id.endswith("_solo") else "comp",
                },
            )
        )
    return tracks


def load_custom() -> list[Track]:
    """Morceaux personnels : paires audio + MIDI de référence dans benchmark/custom/."""
    from midi_parser import parse_midi_notes

    if not os.path.isdir(CUSTOM_DIR):
        return []
    tracks = []
    for fname in sorted(os.listdir(CUSTOM_DIR)):
        base, ext = os.path.splitext(fname)
        if ext.lower() not in AUDIO_EXTENSIONS:
            continue
        mid = next(
            (os.path.join(CUSTOM_DIR, base + e) for e in (".mid", ".midi")
             if os.path.exists(os.path.join(CUSTOM_DIR, base + e))),
            None,
        )
        if not mid:
            continue
        notes = [RefNote(n.start, n.end, n.pitch) for n in parse_midi_notes(mid)]
        tracks.append(
            Track(base, os.path.join(CUSTOM_DIR, fname), notes, {"dataset": "custom", "kind": "custom"})
        )
    return tracks


GAPS_DIR = os.path.join(PROJECT_DIR, "data", "gaps")


def load_gaps(split: str = "test") -> list[Track]:
    """
    GAPS (Riley et al., ISMIR 2024) : guitare classique réelle (enregistrements YouTube),
    MIDI aligné note par note, sans corde/case. Seul le split officiel `test` est téléchargé :
    le modèle `guitar_gaps` a été entraîné sur `train`.
    """
    import csv

    from midi_parser import parse_midi_notes

    meta_path = os.path.join(GAPS_DIR, "gaps_metadata_with_splits.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"GAPS introuvable dans {GAPS_DIR}. Voir README (section Benchmark).")
    tracks = []
    with open(meta_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            audio = os.path.join(GAPS_DIR, row["audio_path"])
            midi = os.path.join(GAPS_DIR, row["midi_path"])
            if not (os.path.exists(audio) and os.path.exists(midi)):
                continue
            notes = [RefNote(n.start, n.end, n.pitch) for n in parse_midi_notes(midi)]
            tracks.append(Track(row["id"], audio, notes, {
                "dataset": "gaps", "kind": "classique",
                "title": row["title"], "composer": row.get("composer_name_normalized", ""),
            }))
    return tracks
