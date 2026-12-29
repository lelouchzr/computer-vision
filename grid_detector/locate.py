"""Location of the grid in the photo and straightening of its cells."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK_SIZE = 2000  # long side of the image the detection works on, in pixels
CELL_SIZE = 128  # side of a straightened cell, in pixels
MIN_CELLS, MAX_CELLS = 4, 30  # rows or columns
MIN_CLOSED_CELLS = 12  # needed to recognise a grid
BORDER = 4  # cells kept around those already found, to look for the missing ones
INK_LEVEL = 0.10  # share of light absorbed by the ink, compared with the paper around it
INK_LEVELS = (0.05, 0.065, 0.08, 0.10, 0.14, 0.20)  # tried in turn: pale blurred lines, then noisy paper
DENOISING = (0.0, 2.0, 3.5)  # blurs tried in turn, in pixels: the grain of dark photos cuts the lines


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
    dark, cells = _find_cells(gray)
    places, cells = _number_cells(cells)
    centers = cells.mean(1)
    side = round(float(np.sqrt(np.quantile(_areas(cells), 0.6))))
    flat, to_photo = _flatten(dark, places, centers, side)
    straight, sloping = _line_maps(flat, side, 0.35, 3), _line_maps(flat, side, 0.16, 5)
    row_lines, col_lines = _find_lines(straight, sloping, side)
    rows, cols = len(row_lines) - 1, len(col_lines) - 1
    if not (MIN_CELLS <= rows <= MAX_CELLS and MIN_CELLS <= cols <= MAX_CELLS):
        raise GridNotFound(f"A {rows}x{cols} grid is not plausible.")
    nodes, seen = _fit_nodes(*sloping, row_lines, col_lines, side)
    nodes = cv2.perspectiveTransform(nodes.reshape(1, -1, 2), to_photo).reshape(nodes.shape)
    return Mesh((nodes - pad + 0.5) / zoom, seen)  # pixel i covers i to i + 1, like in the generator


def straighten(image: np.ndarray, mesh: Mesh, cell_size: int = CELL_SIZE) -> np.ndarray:
    """Straight view of the grid, where every cell is a square of `cell_size` pixels."""
    # Same result as mesh.at() on every pixel, but along the columns then along the rows: much faster.
    t = ((np.arange(cell_size) + 0.5) / cell_size)[:, None]
    n = mesh.nodes[:, :, None]
    wide = (n[:, :-1] * (1 - t) + n[:, 1:] * t).reshape(mesh.rows + 1, 1, -1, 2)
    t = t[:, None]
    position = (wide[:-1] * (1 - t) + wide[1:] * t).reshape(mesh.rows * cell_size, -1, 2).astype(np.float32) - 0.5
    return cv2.remap(image, position[..., 0], position[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _find_cells(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Darkness map which shows the most closed cells, and the corners of these cells: (count, 4, 2)."""
    best_dark, best = gray, []
    for blur in DENOISING:
        dark = darkness(cv2.GaussianBlur(gray, (0, 0), blur) if blur else gray, 31)
        found = max((_closed_cells(dark > level) for level in INK_LEVELS), key=len)
        # The sharpest map is preferred, unless a blurred one shows clearly more.
        if len(found) > 1.3 * len(best):
            best_dark, best = dark, found
    if len(best) < MIN_CLOSED_CELLS:
        raise GridNotFound("No grid was found in the image.")
    return best_dark, np.array(best)


def _closed_cells(ink: np.ndarray) -> list[np.ndarray]:
    """Corners of the cells enclosed by the largest network of lines."""
    ink = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    networks: dict[int, list[np.ndarray]] = {}
    for i, contour in enumerate(contours):
        parent = hierarchy[0][i][3]
        cell = _cell_corners(contour) if parent >= 0 else None
        if cell is not None:
            networks.setdefault(parent, []).append(cell)
    return max(networks.values(), key=len, default=[])


def _cell_corners(contour: np.ndarray) -> np.ndarray | None:
    """Corners of a contour which has the shape of a cell, even seen from the side."""
    _, _, w, h = cv2.boundingRect(contour)
    if len(contour) < 4 or min(w, h) < WORK_SIZE / 130 or max(w, h) > WORK_SIZE / 4:
        return None
    hull = cv2.convexHull(contour)
    area = cv2.contourArea(hull)
    if cv2.contourArea(contour) < 0.75 * area:
        return None
    for tolerance in (0.02, 0.035, 0.05, 0.08):
        corners = cv2.approxPolyDP(hull, tolerance * cv2.arcLength(hull, True), True)
        if len(corners) <= 4:
            break
    if len(corners) != 4 or not 0.85 * area < cv2.contourArea(corners) < 1.15 * area:
        return None
    corners = corners.reshape(4, 2).astype(float)
    sides = np.linalg.norm(np.roll(corners, -1, 0) - corners, axis=1)
    return corners if sides.max() < 3 * sides.min() else None


def _areas(cells: np.ndarray) -> np.ndarray:
    return np.array([cv2.contourArea(cell.astype(np.float32)) for cell in cells])


def _cell_axes(cells: np.ndarray) -> np.ndarray:
    """Vectors along the width and the height of each cell: (count, 2, 2)."""
    a, b, c, d = cells.transpose(1, 0, 2)
    axes = np.stack([(b - a + c - d) / 2, (d - a + c - b) / 2], 1)
    # Rotation from the first vector to the second always clockwise on the screen.
    mirrored = axes[:, 0, 0] * axes[:, 1, 1] - axes[:, 0, 1] * axes[:, 1, 0] < 0
    axes[mirrored, 1] *= -1
    return axes


def _turned(axes: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The quarter turn of the axes of a cell which is the closest to those of its neighbour."""
    x, y = axes
    return max(([x, y], [y, -x], [-x, -y], [-y, x]), key=lambda k: float((np.array(k) * reference).sum()))


def _number_cells(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give a (column, row) to each cell, from neighbour to neighbour. Return the cells which have one."""
    centers, axes = cells.mean(1), _cell_axes(cells)
    areas = _areas(cells)
    best: dict[int, tuple[int, int]] = {}
    remaining = set(range(len(cells)))
    while remaining:
        start = min(remaining)
        places, queue = {start: (0, 0)}, [start]
        frames = {start: np.array(_turned(axes[start], np.eye(2)))}
        while queue:
            i = queue.pop(0)
            similar = (areas > areas[i] / 1.7) & (areas < areas[i] * 1.7)  # not a half cell
            for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
                # 1.07: the thickness of the line is not part of the cell.
                offsets = centers - centers[i] - 1.07 * sign * frames[i][axis]
                # Distance measured in the frame of the cell, which may be flattened by the angle.
                errors = np.abs(offsets @ np.linalg.inv(frames[i])).max(1)
                errors[~similar] = np.inf
                j = int(errors.argmin())
                if errors[j] > 0.25 or j in places:
                    continue
                places[j] = (places[i][0] + sign * (axis == 0), places[i][1] + sign * (axis == 1))
                frames[j] = np.array(_turned(axes[j], frames[i]))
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
    return numbers - numbers.min(0), cells[known]


def _flatten(dark: np.ndarray, places: np.ndarray, centers: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Perspective correction: line k is at (k + BORDER) * side. Also return the matrix back to the photo."""
    matrix, _ = cv2.findHomography(centers, (places + 0.5 + BORDER) * side, cv2.RANSAC, 0.25 * side)
    cols, rows = places.max(0).astype(int) + 1 + 2 * BORDER
    if max(rows, cols) > MAX_CELLS + 2 * BORDER:
        raise GridNotFound(f"A {rows}x{cols} grid is not plausible.")
    return cv2.warpPerspective(dark, matrix, (int(cols * side) + 1, int(rows * side) + 1)), np.linalg.inv(matrix)


def _line_maps(flat: np.ndarray, side: int, share: float, tolerance: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep only what continues over a share of a cell, vertically then horizontally.

    The tolerance is the drift accepted over this length, in pixels.
    """
    length = max(9, int(share * side))
    soft = cv2.GaussianBlur(flat, (0, 0), 1.0)
    across, along = np.ones((1, tolerance), np.uint8), np.ones((length, 1), np.uint8)
    smooth = max(3, length // 4)  # average along the line, so that the grain does not cut it
    vertical = cv2.erode(cv2.dilate(cv2.blur(soft, (1, smooth)), across), along)
    horizontal = cv2.erode(cv2.dilate(cv2.blur(soft, (smooth, 1)), across.T), along.T)
    return vertical, horizontal


def _find_lines(straight, sloping, side: int) -> tuple[list[float], list[float]]:
    """Approximate position, in cells, of the horizontal then of the vertical lines of the grid."""
    vertical, horizontal = straight
    # rungs[i, j]: strength of the horizontal side between the crossings (i, j) and (i, j + 1).
    rungs, posts = _side_strengths(horizontal, side), _side_strengths(vertical.T, side).T
    top, bottom = BORDER, rungs.shape[0] - BORDER - 1
    left, right = BORDER, posts.shape[1] - BORDER - 1
    found = slice(top, bottom), slice(left, right)
    usual_rung, usual_post = np.quantile(rungs[found], 0.6), np.quantile(posts[found], 0.6)

    def level(inner: np.ndarray, usual: float) -> float:
        """Lines fade progressively with the distance: compare each one with its neighbour inside the grid."""
        return max(0.5 * min(float(np.median(inner)), usual), 0.2 * usual)

    def is_row(r: int, outer: int) -> bool:
        """Row `r` belongs to the grid if its separations and its outer line are visible."""
        if not (0 <= r < posts.shape[0] and 0 <= outer < rungs.shape[0]):
            return False
        inward = 1 if outer == r else -1  # the outer line is above the row, or below
        separations = posts[r, left : right + 1] > level(posts[r + inward, left : right + 1], usual_post)
        line = rungs[outer, left:right] > level(rungs[outer + inward, left:right], usual_rung)
        return min(separations.mean(), line.mean()) > 0.5

    def is_col(c: int, outer: int) -> bool:
        if not (0 <= c < rungs.shape[1] and 0 <= outer < posts.shape[1]):
            return False
        inward = 1 if outer == c else -1
        separations = rungs[top : bottom + 1, c] > level(rungs[top : bottom + 1, c + inward], usual_rung)
        line = posts[top:bottom, outer] > level(posts[top:bottom, outer + inward], usual_post)
        return min(separations.mean(), line.mean()) > 0.5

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
    rows, cols = [float(k) for k in range(top, bottom + 1)], [float(k) for k in range(left, right + 1)]
    vertical, horizontal = sloping
    rung_levels = [level(rungs[k, left:right], usual_rung) for k in (top, bottom)]
    post_levels = [level(posts[top:bottom, k], usual_post) for k in (left, right)]
    rows = _add_narrow_cells(horizontal, vertical, rows, cols, rung_levels, 0.5 * usual_post, side)
    cols = _add_narrow_cells(vertical.T, horizontal.T, cols, rows, post_levels, 0.5 * usual_rung, side)
    return rows, cols


def _add_narrow_cells(lines, separations, numbers, others, line_levels, separation_level, side) -> list[float]:
    """Look for one more row at the top and at the bottom, narrower than the others.

    Near the fold of a magazine seen from the side, the page turns away from the camera.
    """
    result = list(numbers)
    middles = [int((a + b) / 2 * side) for a, b in zip(others, others[1:])]
    distances = np.arange(int(0.45 * side), int(1.25 * side))
    reach, window = int(0.35 * side), int(0.2 * side)
    for outer, sign, line_level in ((numbers[0], -1, line_levels[0]), (numbers[-1], 1, line_levels[1])):
        places = np.round(outer * side + sign * distances).astype(int)
        inside = (places >= 0) & (places < lines.shape[0])
        if inside.sum() < 0.5 * side:
            continue
        places, reachable = places[inside], distances[inside]
        # Strongest line in front of each cell. Most of them must be on a same straight line.
        profiles = np.stack([lines[places, x - window : x + window].mean(1) for x in middles])
        found = reachable[profiles.argmax(1)] / side
        visible = profiles.max(1) > line_level
        ranks = np.arange(len(found)) - (len(found) - 1) / 2
        slopes = [(found[j] - found[i]) / (j - i) for i in range(len(found)) for j in range(i + 1, len(found))]
        slope = float(np.clip(np.median(slopes), -0.04, 0.04))
        distance = float(np.median(found - slope * ranks))
        aligned = visible & (np.abs(found - slope * ranks - distance) < 0.08)
        if aligned.mean() < 0.6:
            continue
        # The separations between the cells must continue up to this line.
        halfway = int((outer + sign * distance / 2) * side)
        band = separations[max(0, halfway - window // 2) : halfway + window // 2].mean(0)
        crossed = [band[max(0, int(o * side) - reach) : int(o * side) + reach].max() > separation_level for o in others]
        if np.mean(crossed) > 0.7:
            result.append(outer + sign * distance)
    return sorted(result)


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


def _fit_nodes(vertical, horizontal, rows: list[float], cols: list[float], side: int) -> tuple[np.ndarray, float]:
    """Crossings of smooth curves fitted on the lines, in flattened pixels, and share of the lines seen."""
    # In cells: x = f(y) for the vertical lines, y = g(x) for the horizontal ones.
    f, seen_f = _fit_curves(vertical.T, cols, (rows[0], rows[-1]), side)
    g, seen_g = _fit_curves(horizontal, rows, (cols[0], cols[-1]), side)
    nodes = np.empty((len(g), len(f), 2))
    for i, row in enumerate(g):
        for j, col in enumerate(f):
            x, y = cols[j], rows[i]
            for _ in range(5):
                x, y = np.polyval(col, y), np.polyval(row, x)
            nodes[i, j] = x * side, y * side
    return nodes, min(seen_f, seen_g)


def _fit_curves(lines: np.ndarray, positions: list[float], span: tuple[float, float], side: int) -> tuple[list[np.ndarray], float]:
    """Polynomial giving the position of each horizontal line of a line map, near the expected ones."""
    samples = np.linspace(span[0] + 0.05, span[1] - 0.05, round(6 * (span[1] - span[0])))
    window = max(3, int(0.1 * side))
    offsets = np.arange(-int(0.2 * side), int(0.2 * side) + 1)
    columns = [int(s * side) for s in samples]
    profiles = [lines[:, max(0, x - window) : x + window + 1].mean(1) for x in columns]
    measured = np.full((len(positions), len(samples)), np.nan)
    middle = len(samples) // 2
    for i, position in enumerate(positions):
        # Follow the line from the middle of the grid to each side.
        for order in (range(middle, len(samples)), range(middle - 1, -1, -1)):
            expected = position
            for k in order:
                rows = np.clip(round(expected * side) + offsets, 0, len(profiles[k]) - 1)
                values = profiles[k][rows]
                if values.max() < 0.4 * INK_LEVEL:
                    continue
                peak = int(values.argmax())
                near = slice(max(0, peak - 3), peak + 4)
                weights = values[near] ** 2
                measured[i, k] = (rows[near] * weights).sum() / weights.sum() / side
                step = np.clip(0.4 * (measured[i, k] - expected), -0.04, 0.04)
                expected = float(np.clip(expected + step, position - 0.4, position + 0.4))
    curves = [_robust_polynomial(samples, m, position, 1.5 / side) for m, position in zip(measured, positions)]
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
