import argparse
import json
import os
import shutil
import sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Importer Demucs depuis le projet
from demucs_separator import separate_guitar_stems


def analyze_stem_health(wav_path: str) -> dict:
    """Calcule des métriques audio objectives pour évaluer la qualité d'un stem isolé."""
    if not os.path.exists(wav_path):
        return {"error": "Fichier introuvable"}

    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=-1)

    duration = len(data) / sr
    rms = float(np.sqrt(np.mean(data**2)))
    peak = float(np.max(np.abs(data)))

    # Analyse spectrale via FFT
    # On regarde si des fréquences de cymbales (> 5000 Hz) ou de grosse caisse (< 80 Hz) polluent le stem
    n_fft = min(len(data), 65536)
    if n_fft > 0:
        fft_vals = np.abs(np.fft.rfft(data[:n_fft]))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

        total_energy = float(np.sum(fft_vals**2)) + 1e-9
        sub_bass_energy = float(np.sum(fft_vals[freqs < 80] ** 2))
        guitar_band_energy = float(np.sum(fft_vals[(freqs >= 80) & (freqs <= 3500)] ** 2))
        cymbal_band_energy = float(np.sum(fft_vals[freqs > 5000] ** 2))

        sub_bass_ratio = sub_bass_energy / total_energy
        guitar_ratio = guitar_band_energy / total_energy
        cymbal_ratio = cymbal_band_energy / total_energy
    else:
        sub_bass_ratio = 0.0
        guitar_ratio = 0.0
        cymbal_ratio = 0.0

    return {
        "duration_sec": round(duration, 2),
        "sample_rate": sr,
        "rms_energy": round(rms, 4),
        "peak": round(peak, 4),
        "guitar_band_ratio": round(guitar_ratio, 3),
        "sub_bass_bleed_ratio": round(sub_bass_ratio, 3),
        "high_freq_bleed_ratio": round(cymbal_ratio, 3),
    }


def run_stage1_demucs(
    audio_path: str,
    output_dir: str = "isolation_tests/out",
    max_duration_sec: float = 90.0,
) -> dict:
    """Exécute l'isolation de l'Étage 1 (Demucs) et génère le rapport d'intégrité audio."""
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    safe_slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in base_name)[:40]
    stage1_dir = os.path.join(output_dir, safe_slug, "stage1")
    os.makedirs(stage1_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"🔬 TEST 1 : ISOLATION AUDIO DEMUCS v4 (htdemucs_6s)")
    print(f"🎵 Fichier source : {os.path.basename(audio_path)}")
    print(f"📂 Dossier de sortie : {stage1_dir}")
    print(f"=======================================================")

    stems = separate_guitar_stems(audio_path, max_duration_sec=max_duration_sec)

    # Copier les stems dans le dossier de test d'isolation
    dest_guitar = os.path.join(stage1_dir, "guitar.wav")
    dest_harmonic = os.path.join(stage1_dir, "harmonic.wav")
    dest_bass = os.path.join(stage1_dir, "bass.wav")

    shutil.copyfile(stems["guitar"], dest_guitar)
    shutil.copyfile(stems["harmonic"], dest_harmonic)
    shutil.copyfile(stems["bass"], dest_bass)

    metrics_guitar = analyze_stem_health(dest_guitar)
    metrics_harmonic = analyze_stem_health(dest_harmonic)
    metrics_bass = analyze_stem_health(dest_bass)

    # Diagnostiquer l'état
    warnings = []
    if metrics_guitar["rms_energy"] < 0.01:
        warnings.append("⚠️ Stem guitare très faible (quasi-silence ou absence de guitare détectée).")
    if metrics_guitar["high_freq_bleed_ratio"] > 0.20:
        warnings.append("⚠️ Fuite importante de hautes fréquences (> 5 kHz) : résidus possibles de caisse claire/cymbales.")
    if metrics_guitar["sub_bass_bleed_ratio"] > 0.20:
        warnings.append("⚠️ Fuite de basses profondes (< 80 Hz) : résidus possibles de kick drum ou basse.")

    report = {
        "audio_path": audio_path,
        "stage1_dir": stage1_dir,
        "is_cached": stems.get("cached") == "true",
        "guitar_stem": dest_guitar,
        "harmonic_stem": dest_harmonic,
        "bass_stem": dest_bass,
        "metrics": {
            "guitar": metrics_guitar,
            "harmonic": metrics_harmonic,
            "bass": metrics_bass,
        },
        "warnings": warnings,
        "status": "PASS" if not warnings else "WARNING",
    }

    report_path = os.path.join(stage1_dir, "demucs_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"✅ Stem Guitare  : RMS={metrics_guitar['rms_energy']:.4f} | Bande Guitare={metrics_guitar['guitar_band_ratio']*100:.1f}%")
    print(f"✅ Stem Harmonie : RMS={metrics_harmonic['rms_energy']:.4f}")
    print(f"✅ Stem Basse    : RMS={metrics_bass['rms_energy']:.4f}")

    if warnings:
        print("\nAlertes détectées à l'Étage 1 :")
        for w in warnings:
            print(f"  {w}")
    else:
        print("\n✨ Étage 1 Sain : Le signal guitare est propre et bien centré dans la tessiture.")

    print(f"\n🎧 Écoutez le fichier au casque pour vérifier l'attaque du médiator :\n   {dest_guitar}\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test d'isolation Étage 1 : Meta Demucs")
    parser.add_argument("audio_path", nargs="?", default="/home/yacine/Downloads/Asturias - Guitar Lesson + TAB.mp3")
    parser.add_argument("--duration", type=float, default=60.0, help="Durée maximale en secondes")
    args = parser.parse_args()

    if not os.path.exists(args.audio_path):
        print(f"❌ Fichier audio introuvable : {args.audio_path}")
        sys.exit(1)

    run_stage1_demucs(args.audio_path, max_duration_sec=args.duration)
