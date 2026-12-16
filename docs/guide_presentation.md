# Guide de présentation — *L'Instrument-Scène & Démo Live*

La présentation web (`guitarFretVisu/presentation.html`) repose sur un principe minimaliste :
- Sur l'**accueil**, un grand manche tactile à **6 cordes** (`E A D G B e`) ouvre directement les chapitres en sonnant en synthèse Karplus-Strong.
- Dans les **chapitres**, un seul rail vertical discret à gauche (`64 px`) remplace les barres et menus, laissant toute la place aux démonstrateurs interactifs.
- Sur la **dernière corde (`e` — Démo live)**, le vrai Studio ([index.html](file:///home/yacine/Documents/GitHub/Midi_To_Fretboard/guitarFretVisu/index.html)) occupe toute la hauteur de l'écran sans barre superflue.

---

## 1. Lancement

```bash
.venv/bin/python server.py --presentation
```

Le navigateur s'ouvre sur `http://localhost:8000/presentation.html`.

---

## 2. Checklist avant de monter sur scène

- [ ] **Son** : cliquez sur une corde de la page d'accueil pour vérifier le volume de la salle (`M` coupe ou réactive le synthé).
- [ ] **Plein écran** : appuyez sur `F` (ou sur l'icône plein écran).
- [ ] **Cache audio** (recommandé si vous importez un MP3 en live) : glissez-déposez une fois votre morceau dans `http://localhost:8000/index.html` avant l'oral pour remplir `/tmp/bf_demucs_stems_cache`.
- [ ] **Notes présentateur** : appuyez sur `N` pour consulter les repères oraux synchronisés à chaque corde.

---

## 3. Déroulé minuté (8–10 minutes)

| Temps | Corde | Titre à l'écran | Geste interactif | Idée clé |
|---|---|---|---|---|
| **0:00 – 0:45** | Accueil | *Midi_To_Fretboard* | Grattez 2 ou 3 cordes, puis cliquez **Gratter et commencer**. | Le support est lui-même un instrument jouable. |
| **0:45 – 2:00** | `E` | *Une note. Cinq endroits.* | Basculez `Mi4`, `Sol3` et `Accord Do`, cliquez sur deux cases. | Piano univoque contre explosion combinatoire (`> 10⁶⁰`) sur guitare. |
| **2:00 – 3:30** | `A` | *Écouter avant de placer les doigts.* | Parcourez les 4 étapes et basculez `Audio` / `MIDI`. | Notes fidèles séparées du solveur (`0,938 F1` GAPS, `87 %` tri deux guitares). |
| **3:30 – 5:15** | `D` | *La main qui ne se téléporte plus.* | Sur *Asturias*, basculez `Sans modèle de main` → `Viterbi + main fixe`, puis cliquez **Écouter**. | Les cordes à vide gardent la main ancrée en position VII (`0 case` au lieu de `57`). |
| **5:15 – 6:45** | `G` | *Le son devine la corde — sauf sur nylon.* | Basculez `Folk (métal)` (`90,2 %`) vers `Classique (nylon)` (`47,7 %` rejeté). | Le classifieur CQT booste l'acier mais dégrade le nylon : deux profils séparés. |
| **6:45 – 8:00** | `B` | *Mesuré sur des guitaristes jamais vus.* | Basculez `Pipeline IA` et `Micro temps réel`. | `81,6 %` `tab_f1` folk, `100 %` Écossaise, `97 %` micro notes seules en `83 ms`. |
| **8:00 – 10:00** | `e` | *Démo live* | Utilisez directement le Studio plein écran. | Boucle complète en direct : lecture, import/micro et mode **S'entraîner**. |

---

## 4. Démo Live (Corde `e`) et Plan B

Vous pilotez directement les commandes natives du Studio :
1. **Lire** (*Super Mario Bros* déjà prêt) pour montrer le manche et la tablature en mouvement.
2. **Importer** (bouton ambre en haut) ou **Enregistrer** (bouton rouge micro) pour traiter un vrai morceau.
3. **S'entraîner** (en bas à droite) pour ouvrir le mode *Guitar Hero* avec détection micro en direct.

**Plan B sans guitare ni micro :** dans **S'entraîner**, validez les notes directement en **cliquant sur les cases du manche**.

---

## 5. Raccourcis clavier

| Touche | Action |
|---|---|
| `←` / `→` | Chapitre précédent / suivant |
| `0` | Retour à l'accueil |
| `1` à `6` | Accès direct à une corde (`1` = `E` … `6` = Démo live `e`) |
| `N` | Notes présentateur |
| `M` | Son actif / coupé |
| `F` | Plein écran |
| `Échap` | Fermer le tiroir de notes |
