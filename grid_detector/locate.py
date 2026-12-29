"""Location of the grid in the photo and straightening of its cells."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK_SIZE = 2000  # long side of the image the detection works on, in pixels
CELL_SIZE = 128  # side of a straightened cell, in pixels
MIN_CELLS, MAX_CELLS = 4, 30  # rows or columns
MIN_CLOSED_CELLS = 12  # needed to recognise a grid
BORDER = 2  # cells kept around those already found, to look for the missing ones
INK_LEVEL = 0.10  # share of light absorbed by the ink, compared with the paper around it
INK_LEVELS = (0.05, 0.065, 0.08, 0.10, 0.14, 0.20)  # tried in turn: pale blurred lines, then noisy paper


class GridNotFound(ValueError):
    """The image contains no recognisable grid."""


@dataclass
class Mesh:
    """Position in the photo of every line crossing: (rows + 1, cols + 1, 2)."""

    nodes: np.ndarray
    line_score: float  # share of the grid lines which were really seen, 0 to 1

    @property
    def rows(self) -> int:
        return self.nodes.shape[0] - 1

    @property
    def cols(self) -> int:
        return self.nodes.shape[1] - 1

    def at(self, u, v) -> np.ndarray:
        """Photo position of the point at `u` columns and `v` rows from the top-left corner."""
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        c = np.clip(np.floor(u).astype(int), 0, self.cols - 1)
        r = np.clip(np.floor(v).astype(int), 0, self.rows - 1)
        s, t = (u - c)[..., None], (v - r)[..., None]
        n = self.nodes
        return (n[r, c] * (1 - s) + n[r, c + 1] * s) * (1 - t) + (n[r + 1, c] * (1 - s) + n[r + 1, c + 1] * s) * t


def darkness(gray: np.ndarray, kernel: int) -> np.ndarray:
    """Share of light absorbed by thin dark marks. Shadows and coloured backgrounds cancel out."""
    gray = gray.astype(np.float32)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    paper = cv2.GaussianBlur(paper, (0, 0), kernel / 6)
    return np.clip(1 - gray / np.maximum(paper, 8), 0, 1)


def locate_grid(image: np.ndarray) -> Mesh:
    """Find the grid lines of a BGR image. Raise GridNotFound if there are none."""
    if image is None or image.ndim != 3 or min(image.shape[:2]) < 100:
        raise GridNotFound("The image is missing or too small.")
    zoom = WORK_SIZE / max(image.shape[:2])
    small = cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC)
    pad = 20  # a screenshot may be cropped right on the outline
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=float(np.median(gray)))
    dark = darkness(gray, 31)
    centers, side = _find_cells(dark)
    places, centers = _number_cells(centers, side)
    flat, to_photo = _flatten(dark, places, centers, side)
    vertical, horizontal = _line_maps(flat, side)
    top, bottom, left, right = _find_extent(vertical, horizontal, side)
    rows, cols = bottom - top, right - left
    if not (MIN_CELLS <= rows <= MAX_CELLS and MIN_CELLS <= cols <= MAX_CELLS):
        raise GridNotFound(f"A {rows}x{cols} grid is not plausible.")
    nodes, seen = _fit_nodes(vertical, horizontal, (top, bottom, left, right), side)
    nodes = cv2.perspectiveTransform(nodes.reshape(1, -1, 2), to_photo).reshape(nodes.shape)
    return Mesh((nodes - pad + 0.5) / zoom, seen)  # pixel i covers i to i + 1, like in the generator


def straighten(image: np.ndarray, mesh: Mesh, cell_size: int = CELL_SIZE) -> np.ndarray:
    """Straight view of the grid, where every cell is a square of `cell_size` pixels."""
    v, u = np.mgrid[0 : mesh.rows * cell_size, 0 : mesh.cols * cell_size]
    position = (mesh.at((u + 0.5) / cell_size, (v + 0.5) / cell_size) - 0.5).astype(np.float32)
    return cv2.remap(image, position[..., 0], position[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _find_cells(dark: np.ndarray) -> tuple[np.ndarray, int]:
    """Centers of the closed cells of the largest network of lines, and their usual side."""
    best: list[np.ndarray] = []
    for level in INK_LEVELS:
        ink = cv2.dilate((dark > level).astype(np.uint8), np.ones((3, 3), np.uint8))
        contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        groups: dict[int, list[np.ndarray]] = {}
        for i, contour in enumerate(contours):
            if hierarchy[0][i][3] >= 0 and _is_cell(contour):
                groups.setdefault(hierarchy[0][i][3], []).append(contour)
        best = max([best, *groups.values()], key=len)
    if len(best) < MIN_CLOSED_CELLS:
        raise GridNotFound("No grid was found in the image.")
    areas = np.array([cv2.contourArea(c) for c in best])
    usual = np.median(areas)
    centers = [cv2.minAreaRect(c)[0] for c, a in zip(best, areas) if 0.5 * usual < a < 1.7 * usual]
    return np.array(centers), round(float(usual**0.5))


def _is_cell(contour: np.ndarray) -> bool:
    if len(contour) < 4:
        return False
    (_, (w, h), _) = cv2.minAreaRect(contour)
    if min(w, h) < WORK_SIZE / 80 or max(w, h) > WORK_SIZE / 4 or max(w, h) > 1.6 * min(w, h):
        return False
    return cv2.contourArea(contour) > 0.75 * w * h


def _number_cells(centers: np.ndarray, side: float) -> tuple[np.ndarray, np.ndarray]:
    """Give a (column, row) to each cell, from neighbour to neighbour. Return the cells which have one."""
    gaps = centers[None] - centers[:, None]
    distances = np.linalg.norm(gaps, axis=-1)
    near = (distances > 0.6 * side) & (distances < 1.5 * side)
    rightwards = near & (gaps[..., 0] > 1.4 * np.abs(gaps[..., 1]))
    downwards = near & (gaps[..., 1] > 1.4 * np.abs(gaps[..., 0]))
    if not rightwards.any() or not downwards.any():
        raise GridNotFound("The cells found are not next to each other.")
    axes = np.array([np.median(gaps[rightwards], 0), np.median(gaps[downwards], 0)])

    best: dict[int, tuple[int, int]] = {}
    remaining = set(range(len(centers)))
    while remaining:
        start = min(remaining)
        places, steps, queue = {start: (0, 0)}, {start: axes}, [start]
        while queue:
            i = queue.pop(0)
            for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
                offset = sign * steps[i][axis]
                error = np.linalg.norm(centers - centers[i] - offset, axis=1)
                j = int(error.argmin())
                if error[j] > 0.25 * side or j in places:
                    continue
                places[j] = (places[i][0] + sign * (axis == 0), places[i][1] + sign * (axis == 1))
                steps[j] = steps[i].copy()  # follow the perspective progressively
                steps[j][axis] = 0.5 * steps[i][axis] + 0.5 * sign * (centers[j] - centers[i])
                queue.append(j)
        remaining -= set(places)
        best = max(best, places, key=len)
    if len(best) < MIN_CLOSED_CELLS // 2:
        raise GridNotFound("The cells found are not next to each other.")

    known = np.array(list(best))
    numbers = np.array([best[i] for i in known], float)
    # The cells isolated by a letter or a missing line are added from the perspective of the others.
    for _ in range(3):
        matrix, _ = cv2.findHomography(centers[known], numbers, cv2.RANSAC, 0.25)
        if matrix is None:
            raise GridNotFound("The cells found do not form a grid.")
        exact = cv2.perspectiveTransform(centers[None], matrix)[0]
        known = np.flatnonzero(np.abs(exact - np.round(exact)).max(1) < 0.25)
        numbers = np.round(exact[known])
    return numbers - numbers.min(0), centers[known]


def _flatten(dark: np.ndarray, places: np.ndarray, centers: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Perspective correction: line k is at (k + BORDER) * side. Also return the matrix back to the photo."""
    matrix, _ = cv2.findHomography(centers, (places + 0.5 + BORDER) * side, cv2.RANSAC, 0.25 * side)
    cols, rows = places.max(0).astype(int) + 1 + 2 * BORDER
    if max(rows, cols) > MAX_CELLS + 2 * BORDER:
        raise GridNotFound(f"A {rows}x{cols} grid is not plausible.")
    return cv2.warpPerspective(dark, matrix, (int(cols * side) + 1, int(rows * side) + 1)), np.linalg.inv(matrix)


def _line_maps(flat: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep only what continues over a good part of a cell, vertically then horizontally."""
    length = max(15, int(0.35 * side))
    soft = cv2.GaussianBlur(flat, (0, 0), 1.0)
    # The dilation across the line tolerates a slight slope.
    vertical = cv2.erode(cv2.dilate(soft, np.ones((1, 3), np.uint8)), np.ones((length, 1), np.uint8))
    horizontal = cv2.erode(cv2.dilate(soft, np.ones((3, 1), np.uint8)), np.ones((1, length), np.uint8))
    return vertical, horizontal


def _find_extent(vertical: np.ndarray, horizontal: np.ndarray, side: int) -> tuple[int, int, int, int]:
    """First and last lines of the grid: rows, then columns."""
    # rungs[i, j]: strength of the horizontal side between the crossings (i, j) and (i, j + 1).
    rungs, posts = _side_strengths(horizontal, side), _side_strengths(vertical.T, side).T
    top, bottom = BORDER, rungs.shape[0] - BORDER - 1
    left, right = BORDER, posts.shape[1] - BORDER - 1
    # Lines are compared with those between the cells already found.
    found = slice(top, bottom), slice(left, right)
    rungs = rungs > 0.5 * np.quantile(rungs[found], 0.6)
    posts = posts > 0.5 * np.quantile(posts[found], 0.6)

    def is_row(r: int, outer: int) -> bool:
        """Row `r` belongs to the grid if its separations and its outer line are visible."""
        inside = 0 <= r < posts.shape[0] and 0 <= outer < rungs.shape[0]
        return inside and min(posts[r, left : right + 1].mean(), rungs[outer, left:right].mean()) > 0.5

    def is_col(c: int, outer: int) -> bool:
        inside = 0 <= c < rungs.shape[1] and 0 <= outer < posts.shape[1]
        return inside and min(rungs[top : bottom + 1, c].mean(), posts[top:bottom, outer].mean()) > 0.5

    for _ in range(2):  # rows and columns depend on each other
        while bottom - top > MIN_CELLS and not is_row(top, top):
            top += 1
        while bottom - top > MIN_CELLS and not is_row(bottom - 1, bottom):
            bottom -= 1
        while right - left > MIN_CELLS and not is_col(left, left):
            left += 1
        while right - left > MIN_CELLS and not is_col(right - 1, right):
            right -= 1
        while is_row(top - 1, top - 1):
            top -= 1
        while is_row(bottom, bottom + 1):
            bottom += 1
        while is_col(left - 1, left - 1):
            left -= 1
        while is_col(right, right + 1):
            right += 1
    return top, bottom, left, right


def _side_strengths(lines: np.ndarray, side: int) -> np.ndarray:
    """Darkness of each horizontal cell side: one row per grid line, one column per cell."""
    reach = int(0.15 * side)
    spread = cv2.dilate(lines, np.ones((2 * reach + 1, 1), np.uint8))
    rows, cols = lines.shape[0] // side, lines.shape[1] // side
    strengths = np.zeros((rows + 1, cols))
    for i in range(rows + 1):
        profile = spread[min(i * side, lines.shape[0] - 1)]
        for j in range(cols):
            strengths[i, j] = np.quantile(profile[int((j + 0.2) * side) : int((j + 0.8) * side)], 0.3)
    return strengths


def _fit_nodes(vertical: np.ndarray, horizontal: np.ndarray, extent, side: int) -> tuple[np.ndarray, float]:
    """Crossings of smooth curves fitted on the lines, in flattened pixels, and share of the lines seen."""
    top, bottom, left, right = extent
    # In cells: x = f(y) for the vertical lines, y = g(x) for the horizontal ones.
    f, seen_f = _fit_curves(vertical.T, range(left, right + 1), (top, bottom), side)
    g, seen_g = _fit_curves(horizontal, range(top, bottom + 1), (left, right), side)
    nodes = np.empty((len(g), len(f), 2))
    for i, row in enumerate(g):
        for j, col in enumerate(f):
            x, y = float(left + j), float(top + i)
            for _ in range(5):
                x, y = np.polyval(col, y), np.polyval(row, x)
            nodes[i, j] = x * side, y * side
    return nodes, min(seen_f, seen_g)


def _fit_curves(lines: np.ndarray, numbers: range, span: tuple[int, int], side: int) -> tuple[list[np.ndarray], float]:
    """Polynomial giving the position of each horizontal line of a line map."""
    samples = np.linspace(span[0] + 0.05, span[1] - 0.05, 6 * (span[1] - span[0]))
    window = max(3, int(0.1 * side))
    offsets = np.arange(-int(0.22 * side), int(0.22 * side) + 1)
    measured = np.full((len(numbers), len(samples)), np.nan)
    for k, s in enumerate(samples):
        x = int(s * side)
        profile = lines[:, max(0, x - window) : x + window + 1].mean(1)
        for i, number in enumerate(numbers):
            rows = np.clip(number * side + offsets, 0, len(profile) - 1)
            values = profile[rows]
            if values.max() < 0.4 * INK_LEVEL:
                continue
            peak = int(values.argmax())
            near = slice(max(0, peak - 3), peak + 4)
            weights = values[near] ** 2
            measured[i, k] = (rows[near] * weights).sum() / weights.sum() / side
    curves = [_robust_polynomial(samples, m, number, 1.5 / side) for m, number in zip(measured, numbers)]
    return curves, float((~np.isnan(measured)).mean())


def _robust_polynomial(x: np.ndarray, y: np.ndarray, default: float, scale: float) -> np.ndarray:
    """Fit which ignores the outliers (letters, text, missing pieces of line)."""
    known = ~np.isnan(y)
    if known.sum() < 12:
        return np.array([default])
    x, y = x[known], y[known]
    weights = np.ones_like(x)
    for step in range(12):
        degree = (1, 1, 1, 3, 3, 3)[step] if step < 6 else 5
        curve = np.polyfit(x, y, degree, w=weights)
        error = np.abs(np.polyval(curve, x) - y)
        spread = max(scale, 1.5 * np.median(error))
        weights = 1 / (1 + (error / spread) ** 2)
    return curve
