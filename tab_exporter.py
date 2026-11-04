import json
from fretboard import FretPosition, STANDARD_TUNING
from converteur import midi_to_note

Voicing = tuple[FretPosition, ...]


def format_ascii_tab(
    voicings: list[Voicing],
    labels: list[str] | None = None,
    chords_per_row: int = 12,
) -> str:
    """
    Formate une séquence de voicings en tablature ASCII à 6 cordes,
    avec découpage automatique en plusieurs lignes si le morceau est long.
    """
    if not voicings:
        return "(Tablature vide)"

    string_names = ["e", "B", "G", "D", "A", "E"]  # De la corde 5 (1ère, aiguë) à 0 (6ème, grave)
    blocks: list[str] = []

    for start_idx in range(0, len(voicings), chords_per_row):
        chunk_voicings = voicings[start_idx : start_idx + chords_per_row]
        chunk_labels = (
            labels[start_idx : start_idx + chords_per_row] if labels else None
        )

        lines = {s: f"{string_names[5 - s]}|" for s in range(6)}

        for voicing in chunk_voicings:
            fret_by_string = {pos.string: pos.fret for pos in voicing}
            for s in range(6):
                if s in fret_by_string:
                    fret_str = str(fret_by_string[s])
                    lines[s] += f"--{fret_str:>2}--"
                else:
                    lines[s] += "------"

        for s in range(6):
            lines[s] += "|"

        tab_rows = [lines[s] for s in range(5, -1, -1)]
        if chunk_labels:
            label_row = "  " + "".join(f"{lbl:^6}" for lbl in chunk_labels)
            tab_rows.append(label_row)

        blocks.append("\n".join(tab_rows))

    return "\n\n".join(blocks)


def voicing_to_dict(
    voicing: Voicing,
    step_index: int,
    label: str = "",
    time_sec: float | None = None,
    tuning: tuple[int, ...] = STANDARD_TUNING,
) -> dict:
    """
    Convertit un Voicing Python en dictionnaire structuré prêt pour l'export JSON
    et le visualiseur web (`guitarFretVisu/index.html`).
    """
    notes_data = []
    for pos in sorted(voicing, key=lambda p: p.string):
        midi_pitch = tuning[pos.string] + pos.fret
        pitch_name = midi_to_note(midi_pitch)
        notes_data.append(
            {
                "python_string": pos.string,      # 0 = E2 (6th), 5 = E4 (1st)
                "guitar_string": 6 - pos.string,  # 6 = 6th string (E2), 1 = 1st string (E4)
                "fret": pos.fret,
                "midi": midi_pitch,
                "pitch": pitch_name,
            }
        )

    return {
        "step": step_index,
        "label": label or f"Step {step_index + 1}",
        "time_sec": time_sec if time_sec is not None else float(step_index),
        "positions": notes_data,
    }


def export_to_json(
    voicings: list[Voicing],
    filepath: str,
    labels: list[str] | None = None,
    times_sec: list[float] | None = None,
    total_cost: float | None = None,
) -> dict:
    """
    Exporte la séquence de voicings résolue dans un fichier JSON compatible
    avec le visualiseur web.
    """
    steps = []
    for idx, voicing in enumerate(voicings):
        lbl = labels[idx] if labels and idx < len(labels) else f"Accord {idx + 1}"
        t_sec = times_sec[idx] if times_sec and idx < len(times_sec) else float(idx)
        steps.append(voicing_to_dict(voicing, step_index=idx, label=lbl, time_sec=t_sec))

    payload = {
        "project": "Biomechanical Fretboard Arranger",
        "num_steps": len(steps),
        "total_biomechanical_cost": round(total_cost, 3) if total_cost is not None else None,
        "sequence": steps,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload
