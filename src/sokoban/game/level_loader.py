from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import textwrap
import warnings
from collections import deque


@dataclass(frozen=True)
class SokobanLevel:
    name: str
    source: str
    rows: tuple[str, ...]
    height: int
    width: int
    player: tuple[int, int]
    boxes: frozenset[tuple[int, int]]
    goals: frozenset[tuple[int, int]]
    walls: frozenset[tuple[int, int]]

    @property
    def difficulty(self):
        return Path(self.source).parent.name.lower()


def _prepare_rows(text: str, source: str) -> list[str]:

    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    while lines and not lines[0].strip():
        lines.pop(0)

    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        raise ValueError(f"Empty level: {source}")

    lines = textwrap.dedent("\n".join(lines)).split("\n")
    lines = [line.rstrip("\t ") for line in lines]

    if not any(line for line in lines):
        raise ValueError(f"No tiles found in {source}")

    return lines


def parse_level_text(text: str, source: str = "<string>") -> SokobanLevel:
    
    rows = _prepare_rows(text, source)
    allowed = set("#Xx @$ .+*")
    player_positions: list[tuple[int, int]] = []
    boxes: set[tuple[int, int]] = set()
    goals: set[tuple[int, int]] = set()
    walls: set[tuple[int, int]] = set()
    width = max(len(row) for row in rows)

    for r, row in enumerate(rows):
        for c, char in enumerate(row):
            
            if char not in allowed:
                raise ValueError(
                    f"Unknown character {char!r} in {source} at row {r + 1}, column {c + 1}. "
                    "Allowed characters: #, X, x, space, @, $, ., +, *."
                )
            
            pos = (r, c)
            
            if char in "#Xx":
                walls.add(pos)
            
            elif char == "@":
                player_positions.append(pos)
            
            elif char == "$":
                boxes.add(pos)
            
            elif char == ".":
                goals.add(pos)
            
            elif char == "+":
                player_positions.append(pos)
                goals.add(pos)
            
            elif char == "*":
                boxes.add(pos)
                goals.add(pos)

    # Sokoban maps often use spaces to draw the irregular outside of a level.
    # Flood-fill blank cells from a padded exterior border; those blanks are
    # void, not walkable floor. Enclosed spaces remain ordinary floor.
    padded_h, padded_w = len(rows) + 2, width + 2
    blank = set()
    for pr in range(padded_h):
        for pc in range(padded_w):
            r, c = pr - 1, pc - 1
            if not (0 <= r < len(rows) and 0 <= c < len(rows[r])):
                blank.add((pr, pc))
            elif rows[r][c] == " ":
                blank.add((pr, pc))

    exterior = set()
    queue = deque([(0, 0)])
    exterior.add((0, 0))
    while queue:
        pr, pc = queue.popleft()
        for nr, nc in ((pr - 1, pc), (pr + 1, pc), (pr, pc - 1), (pr, pc + 1)):
            if (nr, nc) in blank and (nr, nc) not in exterior:
                exterior.add((nr, nc))
                queue.append((nr, nc))

    for pr, pc in exterior:
        r, c = pr - 1, pc - 1
        if 0 <= r < len(rows) and 0 <= c < width:
            # Only blank cells are added; walls/entities are never overwritten.
            if c >= len(rows[r]) or rows[r][c] == " ":
                walls.add((r, c))

    if len(player_positions) != 1:
        raise ValueError(f"{source} must contain exactly one player (@ or +). Found: {len(player_positions)}")
    
    if not boxes:
        raise ValueError(f"{source} contains no crates ($ or *).")
    
    if len(boxes) != len(goals):
        raise ValueError(f"{source} has {len(boxes)} crates and {len(goals)} goals. The counts must match.")

    path = Path(source)

    return SokobanLevel(
        name=path.stem,
        source=str(path),
        rows=tuple(rows),
        height=len(rows),
        width=width,
        player=player_positions[0],
        boxes=frozenset(boxes),
        goals=frozenset(goals),
        walls=frozenset(walls),
    )


def load_level_file(path: str | Path) -> SokobanLevel:
    path = Path(path)
    return parse_level_text(path.read_text(encoding="utf-8-sig"), str(path))


def load_levels(levels_dir: str | Path) -> list[SokobanLevel]:
    """
    Load every .txt level in a folder and its subfolders.
    """

    root = Path(levels_dir).expanduser()

    if not root.exists():
        return []

    if root.is_file():
        if root.suffix.lower() != ".txt":
            raise ValueError(f"Expected a .txt level file: {root}")
        return [load_level_file(root)]

    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".txt"
    )
    
    levels = []
    for path in files:
        try:
            levels.append(load_level_file(path))
        except ValueError as exc:
            warnings.warn(f"Skipping invalid level: {exc}", stacklevel=2)

    if not levels:
        raise FileNotFoundError(f"No valid .txt levels found in {root}.")

    return levels
