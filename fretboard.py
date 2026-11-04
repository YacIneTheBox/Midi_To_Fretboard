from dataclasses import dataclass
from collections import defaultdict

# Standard tuning MIDI pitches (Low E2 to High E4)
STANDARD_TUNING = (40, 45, 50, 55, 59, 64)

@dataclass(frozen=True)
class FretPosition:
    string: int  # 0 = E2 (6th string), 5 = E4 (1st string)
    fret: int    # 0 = Open string, 1..num_frets

class Fretboard:
    def __init__(self, tuning=STANDARD_TUNING, num_frets: int = 19):
        self.tuning = tuning
        self.num_frets = num_frets
        # Pre-compute the lookup dictionary on initialization
        self.pitch_to_positions = self._build_pitch_map()

    def _build_pitch_map(self) -> dict[int, list[FretPosition]]:
        # defaultdict automatically creates an empty list for new MIDI pitches
        pitch_map = defaultdict(list)

        for string_idx, open_pitch in enumerate(self.tuning):
            for fret in range(self.num_frets + 1):  # +1 to include the last fret!
                midi_pitch = open_pitch + fret
                pos = FretPosition(string=string_idx, fret=fret)
                pitch_map[midi_pitch].append(pos)

        return dict(pitch_map)

    def get_positions(self, midi_pitch: int) -> list[FretPosition]:
        """Returns all (string, fret) positions for a given MIDI note, or [] if out of range."""
        return self.pitch_to_positions.get(midi_pitch, [])

if __name__ == "__main__":
    fb = Fretboard()
    print(fb.get_positions(64))
