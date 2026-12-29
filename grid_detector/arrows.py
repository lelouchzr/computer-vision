"""Detection of the arrows, and of the words they introduce.

An arrow is printed in the first cell of its word, against the clue cell it comes from. Each word of
two cells or more is introduced by one arrow: a straight one, or a bent one coming from the other side.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import cv2
import numpy as np

from .cells import CLUE, noise_level

Cell = tuple[int, int]  # (row, column)
SKIP = 0.04  # start of the cell, hidden by the grid line
DEPTH = 0.38  # how far an arrow goes into the cell
MIN_SCORE = 0.2  # no arrow is reported below. Low, because a letter often hides a part of the arrow
SCALES = (0.8, 1.0, 1.2)
TEMPLATE_MARGIN = 0.03  # blank around the drawings of arrows


@dataclass
class Match:
    score: float  # correlation with the drawing of an arrow, 0 to 1
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in the cell, as shares of its side


@dataclass
class Arrow:
    clue_cell: Cell
    exit: str  # side of the clue cell the arrow leaves from: "right" or "down"
    reading: str  # reading direction of the word: "right" or "down"
    cells: list[Cell]  # cells of the word
    match: Match
    confidence: float

    @property
    def bent(self) -> bool:
        return self.exit != self.reading

    @property
    def type(self) -> str:
        return f"{self.exit}_{self.reading}" if self.bent else self.exit


def find_arrows(ink: np.ndarray, types: list[list[str]], cell_size: int, level: float) -> list[Arrow]:
    """Choose the arrow which introduces each word of the grid."""
    words_by_start: dict[Cell, list[tuple[list[Cell], str]]] = {}
    for cells, reading in find_words(types):
        words_by_start.setdefault(cells[0], []).append((cells, reading))

    arrows = []
    for (r, c), words in words_by_start.items():
        clue_cells = {"right": (r, c - 1), "down": (r - 1, c)}
        exits = [e for e, (i, j) in clue_cells.items() if i >= 0 and j >= 0 and types[i][j] == CLUE]
        if not exits:
            continue
        window = ink[r * cell_size : (r + 1) * cell_size, c * cell_size : (c + 1) * cell_size]
        # Pale arrows count as ink in a clean cell, but not the grain of a dark photo.
        faintest = float(np.clip(6 * noise_level(window), 0.05, level))
        sides = {e: _Side(window, e, faintest) for e in exits}
        # The two words which may start here are decided together: one drawing cannot serve twice.
        choices = []
        for chosen in product(exits, repeat=len(words)):
            bends = [e != reading for e, (_, reading) in zip(chosen, words)]
            if len(words) == 2 and chosen[0] == chosen[1]:
                matches = sides[chosen[0]].both(bends)
            else:
                matches = [sides[e].best(bent) for e, bent in zip(chosen, bends)]
            choices.append((sum(m.score for m in matches), chosen, matches))
        choices.sort(key=lambda choice: -choice[0])
        total, chosen, matches = choices[0]
        for k, (cells, reading) in enumerate(words):
            if matches[k].score < MIN_SCORE:
                continue
            # Lead over the best choice which gives another origin to this word.
            lead = min((total - other for other, exits_, _ in choices if exits_[k] != chosen[k]), default=1.0)
            confidence = float(np.clip(matches[k].score, 0, 1) * np.clip(lead / 0.3, 0.1, 1))
            arrows.append(Arrow(clue_cells[chosen[k]], chosen[k], reading, cells, matches[k], confidence))
    arrows.sort(key=lambda a: (a.clue_cell, a.exit == "down", a.bent))
    return arrows


def find_words(types: list[list[str]]) -> list[tuple[list[Cell], str]]:
    """All runs of 2 cells or more between the clue cells, with their reading direction."""
    rows, cols = len(types), len(types[0])
    lines = [([(r, c) for c in range(cols)], "right") for r in range(rows)]
    lines += [([(r, c) for r in range(rows)], "down") for c in range(cols)]
    words = []
    for line, reading in lines:
        run: list[Cell] = []
        for cell in [*line, None]:
            if cell is not None and types[cell[0]][cell[1]] != CLUE:
                run.append(cell)
                continue
            if len(run) >= 2:
                words.append((run, reading))
            run = []
    return words


class _Side:
    """Search for arrows along the left side of a cell, or along its top side by transposing it."""

    def __init__(self, window: np.ndarray, exit: str, level: float):
        self.level = level  # darkness under which there is no ink
        self.window = window if exit == "right" else window.T
        self.exit = exit
        self._found = {bent: _match(self.window, bent, level) for bent in (False, True)}

    def best(self, bent: bool) -> Match:
        match, other = self._found[bent], self._found[not bent]
        overlap = match.box[1] < other.box[3] and other.box[1] < match.box[3]
        if overlap and other.score > match.score:  # the same ink looks more like the other arrow
            match = Match(max(0.0, 2 * match.score - other.score), match.box)
        return self._oriented(match)

    def both(self, bends: list[bool]) -> list[Match]:
        """Two different arrows: the clearest one is erased before looking for the other."""
        first = max(self._found, key=lambda bent: self._found[bent].score)
        _, y0, _, y1 = self._found[first].box
        n = self.window.shape[0]
        rest = self.window.copy()
        rest[max(0, round((y0 - TEMPLATE_MARGIN) * n)) : round((y1 + TEMPLATE_MARGIN) * n)] = 0
        found = {first: self._found[first], (not first): _match(rest, not first, self.level)}
        return [self._oriented(found[bent]) for bent in bends]

    def _oriented(self, match: Match) -> Match:
        x0, y0, x1, y1 = match.box
        return match if self.exit == "right" else Match(match.score, (y0, x0, y1, x1))


def _match(window: np.ndarray, bent: bool, level: float) -> Match:
    """Best straight or bent arrow along the left side of a cell."""
    n = window.shape[0]
    x0, y0 = round(SKIP * n), round(0.03 * n)
    strip = window[y0 : n - y0, x0 : round((SKIP + DEPTH) * n)].astype(np.float32)
    # Blank margin, for the arrows close to the corners of the cell.
    strip = cv2.copyMakeBorder(strip, y0, y0, 0, 0, cv2.BORDER_CONSTANT, value=0)
    margin = round(TEMPLATE_MARGIN * n)
    best = Match(0.0, (0.0, 0.0, 0.0, 0.0))
    for template in _templates(n, bent):
        scores = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores[:, : max(1, round(0.05 * n))])
        h, w = template.shape
        # The correlation ignores the contrast: check that there is real ink under the drawing.
        darkest = np.quantile(strip[y : y + h, x : x + w][template > 0.8], 0.5)
        score *= min(1.0, float(darkest) / level)
        if score > best.score:
            best = Match(float(score), (0.0, (y + margin) / n, (x + x0 + w - margin) / n, (y + h - margin) / n))
    return best


@lru_cache(maxsize=8)
def _templates(n: int, bent: bool) -> list[np.ndarray]:
    """Slightly blurred drawings of the usual arrows leaving to the right, cropped after the grid line."""
    drawings = []
    for scale in SCALES:
        head = 0.13 * scale * n
        half = head / 2
        middle = 0.5 * n
        if bent:
            for shaft, drop in ((0.10, 0.17), (0.15, 0.17), (0.15, 0.08)):
                x, turn = shaft * n, middle + drop * scale * n
                path = [(0, middle), (x, middle), (x, turn)]
                drawings.append((path, [(x - half, turn), (x + half, turn), (x, turn + head)]))
        else:
            for shaft in (0.0, 0.07, 0.13):
                x = shaft * n
                path = [(0, middle), (x, middle)]
                drawings.append((path, [(x, middle - half), (x, middle + half), (x + head, middle)]))
    templates = []
    for path, triangle in drawings:
        image = np.zeros((n, n), np.uint8)
        cv2.polylines(image, [np.int32(np.round(path))], False, 255, max(2, round(0.025 * n)), cv2.LINE_AA)
        cv2.fillPoly(image, [np.int32(np.round(triangle))], 255, cv2.LINE_AA)
        ys, xs = np.nonzero(image)
        image = cv2.GaussianBlur(image, (0, 0), 0.012 * n)
        margin = round(TEMPLATE_MARGIN * n)
        crop = image[ys.min() - margin : ys.max() + margin + 1, round(SKIP * n) : xs.max() + margin + 1]
        templates.append(crop.astype(np.float32) / 255)
    return templates
