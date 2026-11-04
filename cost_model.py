from fretboard import FretPosition

def get_anchor_fret(voicing: tuple[FretPosition, ...]) -> int:
    """
    Trouve la case de référence (l'ancre) de la main pour un accord.
    C'est la case la plus basse jouée, en ignorant les cordes à vide.
    """
    fretted_notes = [pos.fret for pos in voicing if pos.fret > 0]

    # TODO 1 : Logique de l'ancre
    # Si la liste `fretted_notes` est vide (l'accord n'utilise que des cordes à vide), retourne 0.
    # Sinon, retourne la valeur minimale de `fretted_notes`.
    if len(fretted_notes) == 0:
        return 0
    else:
        return min(fretted_notes)


def transition_cost(voicing_A: tuple[FretPosition, ...], voicing_B: tuple[FretPosition, ...]) -> float:
    """
    Calcule la difficulté biomécanique pour passer de l'accord A à l'accord B.
    Plus le score est bas, plus la transition est facile.
    """
    cost = 0.0

    # --- 1. Le déplacement de la main ---
    anchor_A = get_anchor_fret(voicing_A)
    anchor_B = get_anchor_fret(voicing_B)

    # TODO 2 : Le coût de saut
    # Calcule la distance absolue (valeur toujours positive) entre anchor_A et anchor_B.
    # Ajoute cette distance à la variable `cost`.
    # (Indice Python : la fonction native abs() est ton amie)
    cost += abs(anchor_A - anchor_B)

    # --- 2. La conservation des doigts (Le pivot) ---
    # Un guitariste adore garder un doigt posé sur la même corde/case entre deux accords.
    # Cela sert de "pivot" et rend la transition beaucoup plus fluide.

    # TODO 3 : Le bonus de notes communes
    # Compte combien de `FretPosition` sont strictement identiques entre `voicing_A` et `voicing_B`.
    # Pour chaque position commune, soustrais un bonus (par exemple -1.0) au `cost`.
    # (Indice : Tu peux convertir les tuples en set() et chercher leur intersection,
    # ou utiliser une boucle avec 'in').
    nb_commun = len(set(voicing_A) & set(voicing_B))
    cost -= nb_commun
    return cost


def static_voicing_cost(voicing: tuple[FretPosition, ...]) -> float:
    """
    Calcule le coût biomécanique intrinsèque (statique) d'un voicing isolé.
    Favorise :
    - Un faible écartement interne des doigts (stretch réduit)
    - Les positions proches du sillet (bas du manche) et les cordes à vide
    """
    fretted_notes = [pos.fret for pos in voicing if pos.fret > 0]
    if not fretted_notes:
        return 0.0

    # 1. Coût d'écartement interne de la main (stretch entre la case min et max)
    span = max(fretted_notes) - min(fretted_notes) if len(fretted_notes) >= 2 else 0
    span_cost = span * 0.5

    # 2. Légère préférence pour le bas du manche et les cordes à vide
    height_cost = min(fretted_notes) * 0.05
    fretted_count_cost = len(fretted_notes) * 0.1

    return span_cost + height_cost + fretted_count_cost

