"""
Transcription « haute résolution » spécialisée guitare (Riley et al., ICASSP 2024 / ISMIR 2024).

Modèle CRNN qui prédit pour chaque note son attaque, sa fin et son intensité (architecture
de Kong et al. pour le piano, adaptée à la guitare). Poids publiés sous licence MIT :
https://huggingface.co/xavriley/midi-transcription-models

- `guitar_gaps` : entraîné sur GAPS (guitare classique réelle, split train)
- `guitar_fl`   : entraîné sur des données synthétiques (François Leduc)

Tourne dans l'environnement principal (.venv, PyTorch + GPU si disponible).
"""
import hashlib
import os
import tempfile
from functools import lru_cache

import numpy as np

CHECKPOINTS = {
    "guitar_gaps": "guitar-gaps.pth",
    "guitar_fl": "guitar-fl.pth",
}
HF_REPO = "xavriley/midi-transcription-models"
SAMPLE_RATE = 16000
CACHE_DIR = os.path.join(tempfile.gettempdir(), "bf_hr_outputs_cache")

# Seuils par défaut du post-traitement (valeurs de l'auteur ; réglables, voir benchmark/)
DEFAULT_PARAMS = {"onset": 0.3, "offset": 0.3, "frame": 0.1}

_OUTPUT_KEYS = ("reg_onset_output", "reg_offset_output", "frame_output", "velocity_output")


@lru_cache(maxsize=2)
def load_transcriptor(model: str = "guitar_gaps"):
    """Charge le modèle une seule fois par processus (GPU si disponible)."""
    import torch
    from huggingface_hub import hf_hub_download
    from piano_transcription_inference import PianoTranscription

    if model not in CHECKPOINTS:
        raise ValueError(f"Modèle inconnu : {model} ({', '.join(CHECKPOINTS)})")
    ckpt = hf_hub_download(HF_REPO, CHECKPOINTS[model])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return PianoTranscription(
        "Regress_onset_offset_frame_velocity_CRNN",
        device=torch.device(device),
        checkpoint_path=ckpt,
        segment_samples=10 * SAMPLE_RATE,
        batch_size=4,
    )


def _file_key(audio_path: str, model: str) -> str:
    h = hashlib.sha1(model.encode())
    with open(audio_path, "rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()[:20]


def model_outputs(audio_path: str, model: str = "guitar_gaps", use_cache: bool = True,
                  offset_sec: float = 0.0) -> dict:
    """
    Sortie brute du réseau (probabilités par trame), mise en cache sur disque.
    `offset_sec` : silence ajouté au début avant l'analyse puis retiré, pour que les coupures
    entre segments de 10 s tombent ailleurs (analyse « détaillée » : plusieurs découpages moyennés).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    suffix = f"_off{offset_sec:g}" if offset_sec else ""
    cache = os.path.join(CACHE_DIR, f"{_file_key(audio_path, model)}{suffix}.npz")
    if use_cache and os.path.exists(cache):
        with np.load(cache) as z:
            return {k: z[k].astype(np.float32) for k in z.files}

    import torch
    from librosa import load
    from piano_transcription_inference.inference import forward

    audio, _ = load(audio_path, sr=SAMPLE_RATE, mono=True)
    tr = load_transcriptor(model)
    audio_len = audio.shape[0]
    pad_front = int(round(offset_sec * SAMPLE_RATE))
    audio = np.concatenate((np.zeros(pad_front, dtype=audio.dtype), audio))[None, :]
    padded_len = audio.shape[1]
    pad = int(np.ceil(padded_len / tr.segment_samples)) * tr.segment_samples - padded_len
    audio = np.concatenate((audio, np.zeros((1, pad), dtype=audio.dtype)), axis=1)
    with torch.no_grad():
        out = forward(tr.model, tr.enframe(audio, tr.segment_samples), batch_size=tr.batch_size)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n_frames = int(np.ceil(audio_len / SAMPLE_RATE * tr.frames_per_second))
    skip = int(round(offset_sec * tr.frames_per_second))
    result = {k: tr.deframe(out[k])[skip:skip + n_frames].astype(np.float32) for k in _OUTPUT_KEYS}
    np.savez_compressed(cache, **{k: v.astype(np.float16) for k, v in result.items()})
    return result


def outputs_to_notes(outputs: dict, params: dict | None = None) -> list[dict]:
    """Probabilités → notes {start, end, pitch, amp} avec les seuils donnés."""
    from piano_transcription_inference import config
    from piano_transcription_inference.utilities import RegressionPostProcessor

    p = {**DEFAULT_PARAMS, **(params or {})}
    post = RegressionPostProcessor(
        config.frames_per_second, classes_num=config.classes_num, onset_threshold=p["onset"],
        offset_threshold=p["offset"], frame_threshold=p["frame"], pedal_offset_threshold=0.2,
    )
    events, _ = post.output_dict_to_midi_events(dict(outputs))
    notes = [
        {"start": round(float(e["onset_time"]), 4), "end": round(float(e["offset_time"]), 4),
         "pitch": int(e["midi_note"]), "amp": round(float(e["velocity"]) / 127.0, 4)}
        for e in events
        if e["offset_time"] > e["onset_time"]
    ]
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    return notes


def transcribe(audio_path: str, model: str = "guitar_gaps", params: dict | None = None) -> list[dict]:
    return outputs_to_notes(model_outputs(audio_path, model), params)
