import itertools
from fretboard import FretPosition, Fretboard

def is_playable(voicing: tuple[FretPosition, ...], max_span: int = 4) -> bool:
    """Vérifie si une combinaison de notes est physiquement jouable par une main humaine."""

    # RÈGLE A : Pas de collision de cordes
    # On extrait toutes les cordes utilisées. S'il y a des doublons, le set() sera
    # plus petit que le tuple d'origine.
    strings_used = set(pos.string for pos in voicing)
    if len(strings_used) < len(voicing):
        return False # Impossible : deux notes sur la même corde

    # On isole uniquement les cases pressées par un doigt (on ignore les cordes à vide)
    fretted_notes = [pos.fret for pos in voicing if pos.fret > 0]

    # S'il y a 0 ou 1 doigt utilisé, c'est forcément jouable niveau écartement !
    if len(fretted_notes) < 2:
        return True

    # --- À TOI DE JOUER ICI ---

    # RÈGLE B : L'écartement maximal
    # TODO 1: Calcule la différence entre le max et le min de la liste `fretted_notes`.
    # Si cette différence est strictement supérieure à `max_span`, retourne False.
    if max(fretted_notes) - min(fretted_notes) > max_span:
        return False


    # RÈGLE C : La limite des 4 doigts et le Barré
    # TODO 2: Si la longueur de `fretted_notes` est > 4 (donc 5 ou 6 doigts requis) :
    # Calcule combien de notes dans `fretted_notes` sont strictement supérieures au min(fretted_notes).
    # Si ce compte est supérieur à 3 (ce qui signifie que les 3 autres doigts ne suffisent pas), retourne False.
    if len(fretted_notes) <= 4:
            return True
    doigts_supplementaires = sum(1 for fret in fretted_notes if fret > min(fretted_notes))


    return doigts_supplementaires > 3


    return True # Si toutes les épreuves sont passées, l'accord est jouable !

def generate_valid_voicings(pitches: list[int], fretboard: Fretboard) -> list[tuple[FretPosition, ...]]:
    """Génère toutes les combinaisons jouables pour une liste de notes MIDI."""

    # 1. Dédoublonner les notes
    unique_pitches = sorted(set(pitches))

    # 2. Récupérer les positions possibles sur le manche pour chaque note
    position_lists = [fretboard.get_positions(p) for p in unique_pitches]

    # Si une des notes n'existe pas sur la guitare, l'accord entier est impossible
    if any(len(lst) == 0 for lst in position_lists):
        return []

    # 3. Générer le produit cartésien (toutes les combinaisons brutes)
    all_combinations = list(itertools.product(*position_lists))

    # 4. Filtrer avec notre fonction biomécanique
    valid_voicings = [voicing for voicing in all_combinations if is_playable(voicing)]

    return valid_voicings
