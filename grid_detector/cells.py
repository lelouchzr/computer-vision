"""Classification of the straightened cells: empty, letter or clue."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .locate import darkness

EMPTY, LETTER, CLUE = "empty", "letter", "clue"
EDGE = 0.07  # part of the cell, on each side, where the grid lines are
ARROW_ZONE = 0.30  # part of the cell, along the left and top sides, where arrows are printed
MIN_CONTRAST = 0.075  # contrast under which a cell is empty
MIN_LETTER_HEIGHT = 0.32  # as a share of the cell: handwriting is taller than printed clues
SURE_LETTER_HEIGHT = 0.42  # under this height, lines of text which touch each other look like a letter
MAX_CROSSINGS = 4  # strokes met along a row: up to 4 for a "M", more for a text


@dataclass
class Marks:
    """Shape of the ink of a cell, arrows excluded."""

    tallest: float  # height of the tallest mark, words excluded, as a share of the cell
    main_share: float  # share of the ink which belongs to the largest mark
    crossings: float  # number of strokes met along a row
    density: float  # share of its box that the largest mark fills


@dataclass
class CellFeatures:
    contrast: float  # darkness of the writing once blurred, which cancels the grain of the paper
    sharp: Marks
    soft: Marks  # after a slight blur, which joins the grains of a pencil stroke


def ink_map(flat: np.ndarray, cell_size: int) -> np.ndarray:
    """Darkness of the marks of a straightened BGR grid."""
    gray = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), (0, 0), 0.008 * cell_size)  # softens the grain
    return darkness(gray, int(0.28 * cell_size) | 1)


def ink_level(ink: np.ndarray) -> float:
    """Threshold between paper and ink, which depends on the sharpness and contrast of the photo."""
    values = np.uint8(np.clip(ink[::3, ::3], 0, 1) * 255)
    marks = values[values > 10]
    if marks.size < 100:
        return 0.12
    return float(np.clip(cv2.threshold(marks, 0, 255, cv2.THRESH_OTSU)[0] / 255 * 0.7, 0.08, 0.35))


def measure_cells(ink: np.ndarray, cell_size: int, level: float) -> list[list[CellFeatures]]:
    rows, cols = ink.shape[0] // cell_size, ink.shape[1] // cell_size
    cells = ink.reshape(rows, cell_size, cols, cell_size).transpose(0, 2, 1, 3)
    return [[_measure(cell, level) for cell in line] for line in cells]


def classify(cell: CellFeatures) -> tuple[str, float]:
    """Type of a cell and confidence between 0 and 1."""
    written = min(1, 2 * abs(cell.contrast - MIN_CONTRAST) / MIN_CONTRAST)
    if cell.contrast < MIN_CONTRAST:
        return EMPTY, float(written)
    sharp, soft = cell.sharp, cell.soft
    stuck_text = sharp.tallest < SURE_LETTER_HEIGHT and sharp.main_share < 0.7
    pen = sharp.tallest >= MIN_LETTER_HEIGHT and not stuck_text
    pencil = sharp.main_share < 0.9 and soft.main_share > 0.95 and soft.tallest >= 0.36 and soft.crossings <= 3 and soft.density < 0.5
    if (pen or pencil) and soft.crossings <= MAX_CROSSINGS:
        return LETTER, float(min(written, 0.5 + 2 * abs(max(sharp.tallest, soft.tallest) - MIN_LETTER_HEIGHT)))
    return CLUE, float(min(written, 1 if sharp.tallest < 0.25 else 0.6))


def _measure(window: np.ndarray, level: float) -> CellFeatures:
    n = window.shape[0]
    edge, start = int(EDGE * n), int(ARROW_ZONE * n)
    blurred = cv2.GaussianBlur(window, (0, 0), 0.012 * n)
    soft_level = 0.35 * np.quantile(blurred[start : n - edge, start : n - edge], 0.98)
    return CellFeatures(_contrast(window), _measure_marks(window > level), _measure_marks(blurred > soft_level))


def _contrast(window: np.ndarray) -> float:
    n = window.shape[0]
    start, end = int(ARROW_ZONE * n), int((1 - EDGE) * n)
    blurred = cv2.GaussianBlur(window, (0, 0), 0.0235 * n)[start:end, start:end]
    low, high = np.quantile(blurred, (0.1, 0.97))
    return float(high - low)


def _measure_marks(ink: np.ndarray) -> Marks:
    n = ink.shape[0]
    edge, start = int(EDGE * n), int(ARROW_ZONE * n)
    inner = ink[edge : n - edge, edge : n - edge].astype(np.uint8)
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(inner, connectivity=8)
    tallest, total, largest, density = 0, 0, 0, 0.0
    for i, (x, y, w, h, area) in enumerate(boxes[1:count].tolist(), 1):
        in_arrow_zone = x + w + edge < start or y + h + edge < start
        if in_arrow_zone and max(w, h) < 0.4 * n:
            inner[labels == i] = 0
            continue
        total += area
        if area > largest:
            largest, density = area, area / (w * h)
        word = h < 0.4 * n and w > 1.4 * h  # letters or lines which touch each other
        if not word:
            tallest = max(tallest, h)
    written = inner[inner.any(axis=1)].astype(int)
    crossings = (np.diff(written, axis=1, prepend=0) == 1).sum(axis=1)
    return Marks(tallest / n, largest / max(1, total), float(np.quantile(crossings, 0.8)) if len(crossings) else 0.0, density)
