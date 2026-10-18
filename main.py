from fretboard import Fretboard
from constraints import generate_valid_voicings

if __name__ == "__main__":
    # On initialise la guitare (le dictionnaire se crée tout seul)
    fb = Fretboard()

    print("🎸 Test 1 : Accord de La mineur (A3, C4, E4)")
    am_pitches = [57, 60, 64]
    am_voicings = generate_valid_voicings(am_pitches, fb)

    print(f"-> {len(am_voicings)} positions jouables trouvées :")
    for v in am_voicings:
        print(v)

    print("\n🎸 Test 2 : Accord de Fa Majeur Barré (F2, C3, F3, A3, C4, F4)")
    f_major_pitches = [65,69,60,64]
    f_voicings = generate_valid_voicings(f_major_pitches, fb)

    print(f"-> {len(f_voicings)} positions jouables trouvées :")
    for v in f_voicings:
        print(v)
