# 📋 Rapport de Diagnostic d'Isolation

- **Morceau analysé** : `Asturias - Guitar Lesson + TAB.mp3`
- **Durée analysée** : 30.0 secondes
- **Date du test** : 2026-11-11 15:22:19
- **Temps total d'exécution du banc** : 7.4s

---

## 🎯 Verdict : Qui est le fautif ?

🟢 **Chaîne Fonctionnelle** : Aucun blocage fatal, ajustements de réglages requis sur la sensibilité.

---

## 🔍 Bilan Étage par Étage

### Étage 1 : Isolation Audio (Demucs v4 6-stems)
- **Stem Guitare** : RMS = `0.0979` | Bande Guitare = `47.0%`
- **Fuite Cymbales / Aigus (>5kHz)** : `1.7%`
- **Fuite Sub-Bass (<80Hz)** : `49.5%`
- **Fichier audio à écouter** : [`guitar.wav`](/home/yacine/Documents/GitHub/Midi_To_Fretboard/isolation_tests/out/Asturias_-_Guitar_Lesson___TAB/stage1/guitar.wav)
- **Statut** : `WARNING`

### Étage 2 : Transcription Neuronale (Basic Pitch)
- **Notes détectées** : `139` notes
- **Ghost notes (< 80ms)** : `0` notes (0.0%)
- **Durée moyenne des notes** : `0.347s`
- **Fichier A/B Stéréo (Casque)** : [`ab_stereo.wav`](/home/yacine/Documents/GitHub/Midi_To_Fretboard/isolation_tests/out/Asturias_-_Guitar_Lesson___TAB/stage2/ab_stereo.wav)
  *(Oreille gauche = audio original, Oreille droite = notes détectées synthétisées)*
- **Fichier MIDI brut** : [`raw_notes.mid`](/home/yacine/Documents/GitHub/Midi_To_Fretboard/isolation_tests/out/Asturias_-_Guitar_Lesson___TAB/stage2/raw_notes.mid)

### Étage 3 : Découpage & TimeSlices
- **Notes brutes en entrée** : `139`
- **Notes perdues (trop courtes <70ms)** : `-0`
- **Notes perdues (amplitude < 0.40)** : `-3`
- **Notes détruites par le filtre de gamme** : `-0`
- **Tranches avec fenêtre 240ms (Nominale)** : `95` tranches
- **Tranches avec fenêtre 60ms (IsolationTest)** : `113` tranches (+18 notes préservées !)

### Étage 4 : Moteur Biomécanique (Viterbi)
- **Statut de résolution** : `OK`
- **Nombre d'accords arrangés** : `113`
- **Coût biomécanique cumulé** : `256.15`
- **Tablature interactive Web** : [`stage4/solved.json`](/home/yacine/Documents/GitHub/Midi_To_Fretboard/isolation_tests/out/Asturias_-_Guitar_Lesson___TAB/stage4/solved.json)

```
e|------------------------------------------------------------------------|
B|-------- 0---- 1---------- 0---------------- 0---- 1---------- 0--------|
G|-------------------- 2---------- 0---------------------- 2---------- 0--|
D|-- 2---------------------------------- 2--------------------------------|
A|------------------------------------------------------------------------|
E|------------------------------------------------------------------------|
    E3    B3    C4    A3    B3    G3    E3    B3    C4    A3    B3    G3  
```

---

## 🛠️ Actions Correctives Conseillées

1. **Supprimer ou assouplir le filtre de gamme diatonique** dans `audio_transcriber.py` : il supprime des notes légitimes si le morceau module ou utilise des chromatismes.
2. **Réduire la fenêtre de regroupement temporel** : passer de 240ms à **50-80ms** pour ne pas écraser les notes rapides en un seul bloc.
3. **Mettre à jour les seuils de Basic Pitch** avec les valeurs optimales trouvées par le benchmark (`onset=0.65`, `min_note_length=80ms`).
