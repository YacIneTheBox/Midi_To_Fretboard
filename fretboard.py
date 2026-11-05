from dataclasses import dataclass
from collections import defaultdict

# Accordages standards et alternatifs (de la 6ème corde grave à la 1ère corde aiguë)
STANDARD_TUNING = (40, 45, 50, 55, 59, 64)  # E2, A2, D3, G3, B3, E4

TUNING_PRESETS: dict[str, tuple[int, ...]] = {
    "standard":       (40, 45, 50, 55, 59, 64),  # E A D G B e
    "drop_d":         (38, 45, 50, 55, 59, 64),  # D A D G B e
    "dadgad":         (38, 45, 50, 55, 57, 62),  # D A D G A d
    "open_g":         (38, 43, 50, 55, 59, 62),  # D G D G B d
    "half_step_down": (39, 44, 49, 54, 58, 63),  # Eb Ab Db Gb Bb eb
}


@dataclass(frozen=True)
class FretPosition:
    string: int  # 0 = 6ème corde (grave), 5 = 1ère corde (aiguë)
    fret: int    # 0 = Corde à vide (ou capodastre), 1..num_frets


class Fretboard:
    def __init__(
        self,
        tuning: tuple[int, ...] | str = STANDARD_TUNING,
        num_frets: int = 19,
        capo: int = 0,
    ):
        if isinstance(tuning, str):
            if tuning not in TUNING_PRESETS:
                raise ValueError(f"Accordage inconnu : {tuning}. Choix : {list(TUNING_PRESETS.keys())}")
            base_tuning = TUNING_PRESETS[tuning]
        else:
            base_tuning = tuple(tuning)

        self.base_tuning = base_tuning
        self.capo = max(0, int(capo))
        # Le capodastre décale toutes les cordes à vide de +capo demi-tons
        self.tuning = tuple(pitch + self.capo for pitch in base_tuning)
        self.num_frets = num_frets
        self.pitch_to_positions = self._build_pitch_map()

    def _build_pitch_map(self) -> dict[int, list[FretPosition]]:
        pitch_map = defaultdict(list)

        for string_idx, open_pitch in enumerate(self.tuning):
            for fret in range(self.num_frets + 1):
                midi_pitch = open_pitch + fret
                pos = FretPosition(string=string_idx, fret=fret)
                pitch_map[midi_pitch].append(pos)

        return dict(pitch_map)

    def get_positions(self, midi_pitch: int) -> list[FretPosition]:
        """Retourne toutes les positions (string, fret) pour une note MIDI donnée."""
        return self.pitch_to_positions.get(midi_pitch, [])


if __name__ == "__main__":
    fb = Fretboard()
    print(fb.get_positions(64))
