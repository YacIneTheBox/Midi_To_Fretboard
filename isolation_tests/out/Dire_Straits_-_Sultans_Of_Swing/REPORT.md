# 📋 Rapport de Diagnostic d'Isolation

- **Morceau analysé** : `Dire Straits - Sultans Of Swing.mp3`
- **Durée analysée** : 30.0 secondes
- **Date du test** : 2026-11-11 15:22:55
- **Temps total d'exécution du banc** : 11.8s

---

## 🎯 Verdict : Qui est le fautif ?

🟢 **Chaîne Fonctionnelle** : Aucun blocage fatal, ajustements de réglages requis sur la sensibilité.

---

## 🔍 Bilan Étage par Étage

### Étage 1 : Isolation Audio (Demucs v4 6-stems)
- **Stem Guitare** : RMS = `0.0928` | Bande Guitare = `98.3%`
- **Fuite Cymbales / Aigus (>5kHz)** : `0.2%`
- **Fuite Sub-Bass (<80Hz)** : `0.3%`
- **Fichier audio à écouter** : [`guitar.wav`](/home/yacine/Documents/GitHub/Midi_To_Fretboard/isolation_tests/out/Dire_Straits_-_Sultans_Of_Swing/stage1/guitar.wav)
- **Statut** : `PASS`

### Étage 2 : Transcription Neuronale (Basic Pitch)
- **Notes détectées** : `249` notes
- **Ghost notes (< 80ms)** : `0` notes (0.0%)
- **Durée moyenne des notes** : `0.319s`
- **Fichier A/B Stéréo (Casque)** : [`ab_stereo.wav`](/home/yacine/Documents/GitHub/Midi_To_Fretboard/isolation_tests/out/Dire_Straits_-_Sultans_Of_Swing/stage2/ab_stereo.wav)
  *(Oreille gauche = audio original, Oreille droite = notes détectées synthétisées)*
- **Fichier MIDI brut** : [`raw_notes.mid`](/home/yacine/Documents/GitHub/Midi_To_Fretboard/isolation_tests/out/Dire_Straits_-_Sultans_Of_Swing/stage2/raw_notes.mid)

### Étage 3 : Découpage & TimeSlices
- **Notes brutes en entrée** : `249`
- **Notes perdues (trop courtes <70ms)** : `-0`
- **Notes perdues (amplitude < 0.40)** : `-25`
- **Notes détruites par le filtre de gamme** : `-0`
- **Tranches avec fenêtre 240ms (Nominale)** : `66` tranches
- **Tranches avec fenêtre 60ms (IsolationTest)** : `108` tranches (+42 notes préservées !)

### Étage 4 : Moteur Biomécanique (Viterbi)
- **Statut de résolution** : `OK`
- **Nombre d'accords arrangés** : `108`
- **Coût biomécanique cumulé** : `224.73`
- **Tablature interactive Web** : [`stage4/solved.json`](/home/yacine/Documents/GitHub/Midi_To_Fretboard/isolation_tests/out/Dire_Straits_-_Sultans_Of_Swing/stage4/solved.json)

```
e|-------------------- 1--------------------------------------------------|
B|-------------------- 3---------------- 1---------- 1---------- 1--------|
G|-------------------------------- 2---------------------------------- 2--|
D|-------- 0---- 0---------- 0---------------- 0---------- 0--------------|
A|-- 0---- 0--------------------------------------------------------------|
E|------------------------------------------------------------------------|
    A2  A2+D3   D3  D4+F4   D3    A3    C4    D3    C4    D3    C4    A3  
```

---

## 🛠️ Actions Correctives Conseillées

1. **Supprimer ou assouplir le filtre de gamme diatonique** dans `audio_transcriber.py` : il supprime des notes légitimes si le morceau module ou utilise des chromatismes.
2. **Réduire la fenêtre de regroupement temporel** : passer de 240ms à **50-80ms** pour ne pas écraser les notes rapides en un seul bloc.
3. **Mettre à jour les seuils de Basic Pitch** avec les valeurs optimales trouvées par le benchmark (`onset=0.65`, `min_note_length=80ms`).
