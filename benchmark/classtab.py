"""
Tablatures texte de classtab.org → (hauteurs, vraie corde) pour régler le solveur.

    .venv/bin/python -m benchmark.classtab [data/classtab/site/classtab]   # statistiques

Données : archive officielle https://www.classtab.org/zip/classtab.zip (≈4 000 tablatures de
guitare classique), à décompresser dans data/classtab/site/ (ignoré par Git). Aucune licence
n'est indiquée sur le site : usage local de recherche uniquement, ne rien redistribuer.

Lecture d'une tablature :
- portées de 6 lignes « E|---0--- » (de la chanterelle au Mi grave), colonnes alignées ;
- un nombre = une note attaquée sur cette corde ; même colonne = notes simultanées ;
- notes liées (après h, p, /, \\, s, g), harmoniques (<12>, [12]) et notes entre parenthèses :
  ignorées (corde imposée par le geste ou hauteur différente de la case) ;
- seul l'accordage standard sans capodastre est gardé (le solveur suppose EADGBE).
"""
import os
import re
import sys
import zlib
from dataclasses import dataclass, field

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fretboard import STANDARD_TUNING  # noqa: E402

DEFAULT_DIR = os.path.join(PROJECT_DIR, "data", "classtab", "site", "classtab")
STANDARD_NAMES = ("E", "B", "G", "D", "A", "E")  # de la ligne du haut (Mi aigu) au Mi grave
STAFF_LINE = re.compile(r"^\s{0,4}([A-Ga-g][#b]?)\s?\|(.*)$")
TUNING_LINE = re.compile(r"tuning\s*[:\-]?\s*(?:standard\s*)?\(?\s*((?:[A-Ga-g][#b]?\s*){6})", re.I)
CAPO = re.compile(r"\bcapo\b", re.I)
LEGATO_BEFORE = set("hpsg/\\~")
MAX_FRET = 19


@dataclass
class Piece:
    name: str
    composer: str
    # Chaque attaque = positions (corde du code, case) : corde 0 = Mi grave
    groups: list[list[tuple[int, int]]] = field(default_factory=list)

    def pitches_and_labels(self) -> list[tuple[list[int], dict[int, int]]]:
        """Pour chaque attaque : hauteurs (sans doublon) et {hauteur: vraie corde} (unissons exclus)."""
        out = []
        for g in self.groups:
            by_pitch: dict[int, list[int]] = {}
            for s, f in g:
                by_pitch.setdefault(STANDARD_TUNING[s] + f, []).append(s)
            out.append((sorted(by_pitch), {p: ss[0] for p, ss in by_pitch.items() if len(ss) == 1}))
        return out


def _tokens(content: str) -> list[tuple[int, int, int]]:
    """Nombres d'une ligne de portée → (colonne de début, colonne de fin, case) des notes gardées."""
    out = []
    depth_angle = depth_square = depth_paren = 0
    i = 0
    while i < len(content):
        ch = content[i]
        if ch == "<":
            depth_angle += 1
        elif ch == ">":
            depth_angle = max(0, depth_angle - 1)
        elif ch == "[":
            depth_square += 1
        elif ch == "]":
            depth_square = max(0, depth_square - 1)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch.isdigit():
            j = i
            while j < len(content) and content[j].isdigit():
                j += 1
            prev = content[i - 1] if i else "-"
            fret = int(content[i:j])
            if (not (depth_angle or depth_square or depth_paren) and prev not in LEGATO_BEFORE
                    and fret <= MAX_FRET):
                out.append((i, j - 1, fret))
            i = j
            continue
        i += 1
    return out


def _standard_tuning(text: str, staff_names: list[tuple[str, ...]]) -> bool:
    m = TUNING_LINE.search(text)
    if m:
        names = tuple(n.upper() for n in re.findall(r"[A-Ga-g][#b]?", m.group(1)))
        # notée du grave à l'aigu (E A D G B E) : on compare à l'envers
        return names[::-1] == STANDARD_NAMES or names == STANDARD_NAMES
    return all(tuple(n.upper() for n in names) == STANDARD_NAMES for names in staff_names)


def parse_tab(text: str, name: str = "") -> Piece | None:
    """Lit une tablature ; None si accordage non standard, capodastre ou aucune portée lisible."""
    if CAPO.search(text):
        return None
    lines = text.splitlines()
    staves, i = [], 0
    while i <= len(lines) - 6:
        block = [STAFF_LINE.match(line) for line in lines[i:i + 6]]
        if all(block):
            staves.append(block)
            i += 6
        else:
            i += 1
    if not staves or not _standard_tuning(text, [tuple(m.group(1) for m in b) for b in staves]):
        return None

    piece = Piece(name=name, composer=name.split("_", 1)[0])
    for block in staves:
        toks = []  # (début, fin, corde du code, case)
        for row, m in enumerate(block):
            string = 5 - row  # ligne du haut = Mi aigu = corde 5 du code
            toks += [(a, b, string, f) for a, b, f in _tokens(m.group(2))]
        toks.sort()
        group, end = [], -1
        for a, b, s, f in toks:
            if group and a > end:
                piece.groups.append(group)
                group = []
            if any(gs == s for gs, _ in group):  # deux nombres sur la même corde : illisible
                continue
            group.append((s, f))
            end = max(end, b) if len(group) > 1 else b
        if group:
            piece.groups.append(group)
    return piece if piece.groups else None


def load_classtab(folder: str = DEFAULT_DIR, min_groups: int = 40) -> list[Piece]:
    pieces = []
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(folder, fname), encoding="latin-1") as f:
            text = f.read()
        if re.search(r"\bduet\b|guitar\s*(2|II)\b", text, re.I):
            continue
        p = parse_tab(text, fname[:-4])
        if p and len(p.groups) >= min_groups:
            pieces.append(p)
    return pieces


def split_of(composer: str) -> str:
    """Découpage stable par compositeur (un auteur n'est jamais dans deux parties)."""
    h = zlib.crc32(composer.encode()) % 100
    return "train" if h < 70 else ("dev" if h < 85 else "test")


def reachable_share(piece: Piece, difficulty: str = "hard") -> float:
    """Part des attaques dont la position réelle figure parmi les voicings du générateur."""
    from constraints import generate_valid_voicings
    from fretboard import Fretboard, FretPosition

    fb = Fretboard()
    ok = n = 0
    for g in piece.groups:
        pitches = sorted({STANDARD_TUNING[s] + f for s, f in g})
        if len(pitches) != len(g):
            continue
        n += 1
        truth = frozenset(FretPosition(s, f) for s, f in g)
        ok += any(frozenset(v) == truth for v in generate_valid_voicings(pitches, fb, difficulty=difficulty))
    return ok / max(1, n)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
    pieces = load_classtab(folder)
    by_split: dict[str, list[Piece]] = {}
    for p in pieces:
        by_split.setdefault(split_of(p.composer), []).append(p)
    print(f"{len(pieces)} morceaux lisibles (accordage standard, sans capodastre, ≥ 40 attaques)")
    for k, v in sorted(by_split.items()):
        print(f"  {k:<5} : {len(v):>4} morceaux, {sum(len(p.groups) for p in v):>7} attaques, "
              f"{len({p.composer for p in v})} compositeurs")


if __name__ == "__main__":
    main()
