from fretboard import Fretboard
from constraints import generate_valid_voicings
from fretboard import FretPosition
from cost_model import transition_cost

if __name__ == "__main__":
    # On initialise la guitare (le dictionnaire se crée tout seul)
    fb = Fretboard()

    print("🎸 Test 1 : Accord de La mineur (A3, C4, E4)")
    am_pitches = [57, 60, 64]
    am_voicings = generate_valid_voicings(am_pitches, fb)

    print(f"-> {len(am_voicings)} positions jouables trouvées :")
    for v in am_voicings:
        print(v)

    print("//////////////////////////////////////////////////////////////////////////////")


    # Voicing 1 : Do Majeur classique (C) en bas du manche
    c_major = (FretPosition(1, 0), FretPosition(2, 1), FretPosition(3, 0), FretPosition(4, 2), FretPosition(5, 3))

    # Voicing 2 : La mineur classique (Am) en bas du manche
    am_open = (FretPosition(1, 0), FretPosition(2, 1), FretPosition(3, 2), FretPosition(4, 2), FretPosition(5, 0))

    # Voicing 3 : La mineur (Am) en barré à la 5ème case
    am_barre = (FretPosition(1, 5), FretPosition(2, 5), FretPosition(3, 5), FretPosition(4, 7), FretPosition(5, 7), FretPosition(0, 5))

    print("C -> Am (Ouvert) : Coût =", transition_cost(c_major, am_open))
    print("C -> Am (Barré 5) : Coût =", transition_cost(c_major, am_barre))
