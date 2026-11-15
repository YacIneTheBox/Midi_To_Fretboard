"""
Lecture de la tablature d'une partition PDF vectorielle (gravée par un logiciel, pas scannée).

Les chiffres de tablature y sont du texte positionné : la portée de tablature (6 lignes
horizontales dessinées) donne la corde, la position horizontale l'ordre de jeu. Aucun OCR.
Testé sur les PDF Classical Guitar Shed (Sibelius). Un PDF scanné (image) n'est pas lisible.

Limites : les reprises / D.C. / Fine ne sont pas dépliées (la tablature est lue une fois, dans
l'ordre des pages) ; les notes tenues (liées) écrites entre parenthèses sont ignorées.

  .venv/bin/python -m benchmark.score_pdf partition.pdf      # aperçu des notes lues
"""
import sys
from dataclasses import dataclass

from fretboard import STANDARD_TUNING


@dataclass(frozen=True)
class TabNote:
    order: int        # rang de l'attaque dans la partition (notes simultanées : même rang)
    string: int       # 0 = Mi grave (convention du projet)
    fret: int
    pitch: int
    grace: bool       # petite note d'ornement
    page: int
    system: int       # numéro de ligne de tablature dans tout le document
    x: float


def _tab_staves(page) -> list[tuple[float, float, float, float]]:
    """Portées de tablature : groupes de 6 lignes horizontales régulièrement espacées.
    Retourne (y de la 1re ligne, espacement, x début, x fin)."""
    lines = []
    for dr in page.get_drawings():
        for it in dr["items"]:
            if it[0] == "l" and abs(it[1].y - it[2].y) < 0.3 and abs(it[1].x - it[2].x) > 40:
                lines.append((it[1].y, min(it[1].x, it[2].x), max(it[1].x, it[2].x)))
            elif it[0] == "re" and it[1].height < 1.2 and it[1].width > 40:
                r = it[1]
                lines.append(((r.y0 + r.y1) / 2, r.x0, r.x1))
    # Une même ligne de portée peut être dessinée en plusieurs segments (une par mesure)
    ys: dict[float, list] = {}
    for y, x0, x1 in lines:
        key = next((k for k in ys if abs(k - y) < 0.4), y)
        ys.setdefault(key, []).append((x0, x1))
    rows = sorted((y, min(a for a, _ in seg), max(b for _, b in seg)) for y, seg in ys.items())
    staves, i = [], 0
    while i + 5 < len(rows):
        grp = rows[i:i + 6]
        gaps = [grp[k + 1][0] - grp[k][0] for k in range(5)]
        if max(gaps) - min(gaps) < 0.6 and 4 < gaps[0] < 15:
            staves.append((grp[0][0], sum(gaps) / 5, min(g[1] for g in grp), max(g[2] for g in grp)))
            i += 6
        else:
            i += 1
    return staves


def read_tab(pdf_path: str, tuning=STANDARD_TUNING) -> list[TabNote]:
    import pymupdf

    raw = []  # (page, système, x, corde, case, ornement)
    system = 0
    with pymupdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc):
            staves = _tab_staves(page)
            spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines", [])
                     for s in l["spans"]]
            for top, gap, x0, x1 in staves:
                sizes = []
                found = []
                for s in spans:
                    txt = s["text"].strip()
                    if not txt.isdigit():
                        continue
                    bx0, by0, bx1, by1 = s["bbox"]
                    cy, cx = (by0 + by1) / 2, (bx0 + bx1) / 2
                    k = (cy - top) / gap
                    if not (x0 - 2 <= cx <= x1 + 2) or not (-0.35 <= k <= 5.35):
                        continue
                    line = round(k)
                    if abs(k - line) > 0.35:
                        continue
                    found.append((cx, 5 - line, int(txt), s["size"]))  # ligne du haut = Mi aigu
                    sizes.append(s["size"])
                if found:
                    main = max(set(sizes), key=sizes.count)
                    raw += [(page_no, system, cx, st, fr, size < main - 0.5) for cx, st, fr, size in found]
                system += 1
    raw.sort(key=lambda r: (r[1], r[2]))
    notes, order, last = [], -1, None
    for page_no, sysno, x, string, fret, grace in raw:
        if last is None or sysno != last[0] or x - last[1] > 2.0:
            order += 1
            last = (sysno, x)
        notes.append(TabNote(order, string, fret, tuning[string] + fret, grace, page_no, sysno, round(x, 1)))
    return notes


def main():
    notes = read_tab(sys.argv[1])
    systems = sorted({n.system for n in notes})
    print(f"{len(notes)} notes, {notes[-1].order + 1 if notes else 0} attaques, {len(systems)} lignes de tablature,"
          f" {sum(n.grace for n in notes)} ornements")
    for s in systems[:2]:
        row = [n for n in notes if n.system == s]
        print(f"ligne {s} :", " ".join(f"{6 - n.string}/{n.fret}{'g' if n.grace else ''}" for n in row[:30]))


if __name__ == "__main__":
    main()
