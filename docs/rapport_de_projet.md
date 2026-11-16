# Rapport de Projet : Biomechanical Fretboard Arranger (AI Tablature Generator)

## 1. Contexte et Objectif Global
Le projet initial était un "AI Jam Companion" en temps réel. En raison des contraintes techniques insurmontables liées à la latence du traitement audio (Guitare -> Micro -> Audio-to-MIDI -> Inférence IA -> Synthèse Audio), le projet a pivoté vers un outil de **Music Information Retrieval (MIR)** et d'arrangement assisté par ordinateur.

**L'Objectif :** Créer un modèle algorithmique (puis IA) capable de traduire un fichier MIDI standard (piano/générique) en une tablature de guitare hautement optimisée et **physiquement jouable**. 
Le problème fondamental est la redondance des notes sur une guitare (un même "Mi" peut être joué à 4 endroits différents). L'algorithme doit trouver la séquence de positions qui minimise l'effort biomécanique humain.

---

## 2. Architecture du Projet
Le projet est découpé en 5 phases, selon une architecture modulaire stricte (Single Responsibility Principle).

- **Phase 1 (Terminée) :** Modélisation physique du manche et filtrage des combinaisons impossibles.
- **Phase 2 (Terminée) :** Ingénierie des coûts biomécaniques (statiques et dynamiques).
- **Phase 3 (À faire) :** Solveur algorithmique (Programmation Dynamique / Algorithme de Viterbi).
- **Phase 4 (À faire) :** Formatage et export (Tablature ASCII / GuitarPro).
- **Phase 5 (À faire) :** Remplacement/Amélioration par un réseau de neurones Seq2Seq (Transformer) entraîné sur des datasets de tablatures humaines (ex: DadaGP).

---

## 3. État d'Avancement et Code Validé

### Module 1 : `fretboard.py` (Terminé)
**Rôle :** Gérer la carte physique du manche de guitare.
**Concepts clés :** 
- Utilisation d'un `@dataclass(frozen=True)` pour `FretPosition(string, fret)`.
- Dictionnaire inversé (`dict[int, list[FretPosition]]`) généré à l'initialisation pour des requêtes de type `get_positions(midi_pitch)` en $O(1)$.

### Module 2 : `constraints.py` (Terminé)
**Rôle :** Filtrer les positions physiquement impossibles pour un accord donné (Time-Slice).
**Logique validée (`is_playable`) :**
1. *Collision de cordes* : Rejet si deux notes partagent la même corde (`len(set(strings)) < len(voicing)`).
2. *Écartement maximal* : Rejet si `max(frets) - min(frets) > max_span` (en ignorant les cordes à vide).
3. *Contrainte des doigts & Barré* : Validation si `len(fretted_notes) <= 4`. Si $>4$, validation uniquement si les doigts supplémentaires nécessaires (hors index faisant le barré sur la note la plus grave) sont $\le 3$.

### Module 3 : `cost_model.py` (Terminé)
**Rôle :** Attribuer un score de difficulté à la transition entre deux accords. Plus le score est bas, meilleure est la transition.
**Logique validée (`transition_cost`) :**
1. *Déplacement de la main* : Détection de "l'ancre" (case frettée la plus basse). Le coût augmente avec la distance absolue entre l'ancre de l'accord A et celle de l'accord B (`abs(anchor_A - anchor_B)`).
2. *Pivot (Conservation des doigts)* : Bonus (réduction du coût) pour chaque `FretPosition` strictement identique entre les deux accords, favorisant l'économie de mouvement (`cost -= len(set(voicing_A) & set(voicing_B))`).

---

## 4. Ce qu'il reste à faire avec Agy (Prochaine étape immédiate)

### Phase 3 : Le Solveur (Algorithme de Viterbi)
Le projet est actuellement en pause avant l'implémentation de `solver.py`. 

**Le problème actuel :**
Nous avons une liste temporelle d'accords. Chaque accord possède $N$ candidats (voicings valides). Tester toutes les combinaisons du début à la fin de la chanson provoque une explosion combinatoire.

**La mission pour Agy :**
Aider l'utilisateur à implémenter **l'algorithme de Viterbi** (Programmation Dynamique) pour trouver le chemin au coût cumulé le plus bas à travers ce graphe orienté.

**Points de discussion pour la reprise :**
1. Choisir la structure de données pour mémoriser le "fil d'Ariane" lors de la marche en avant de Viterbi. (Suggestion discutée avec l'utilisateur : comment stocker le `cout_cumulé_total` et le `parent_voicing` pour chaque candidat à chaque étape temporelle $t$ ?).
2. Implémenter la fonction `solve(song_candidates: list[list[tuple[FretPosition, ...]]]) -> list[tuple[FretPosition, ...]]`.
3. Reconstruire le chemin optimal en partant de la fin (backtracking).

Une fois le solveur fonctionnel, l'utilisateur et Agy pourront passer au parsing de vrais fichiers MIDI (`pretty_midi`) et à l'export visuel.