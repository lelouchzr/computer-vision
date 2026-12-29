"""Complete detection: from a photo to the structure of the grid."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .arrows import Arrow, find_arrows, find_words
from .cells import classify, ink_level, ink_map, measure_cells
from .locate import CELL_SIZE, Mesh, locate_grid, straighten

COLORS = {"empty": (190, 190, 190), "letter": (60, 170, 60), "clue": (210, 110, 30)}  # BGR
ARROW_COLOR = (40, 40, 230)
SURE_ARROW_SCORE = 0.7  # average score of the arrows above which the photo is surely upright


@dataclass
class Detection:
    mesh: Mesh
    flat: np.ndarray  # straightened grid, BGR
    types: list[list[str]]
    confidences: list[list[float]]
    arrows: list[Arrow]

    def cell_image(self, row: int, col: int) -> np.ndarray:
        """Straightened image of a cell, for the OCR."""
        n = CELL_SIZE
        return self.flat[row * n : (row + 1) * n, col * n : (col + 1) * n]


def detect(image: np.ndarray) -> Detection:
    """Analyse a BGR image, in any orientation. Raise GridNotFound if it shows no grid."""
    mesh = locate_grid(image)
    flat = straighten(image, mesh)
    ink = ink_map(flat, CELL_SIZE)
    level = ink_level(ink)
    # The lines look the same in the four orientations: only the right one explains the arrows.
    readings = [_read(ink, level)]
    if readings[0][0] < SURE_ARROW_SCORE:
        readings += [_read(np.rot90(ink, turn), level) for turn in (1, 2, 3)]
    turn = max(range(len(readings)), key=lambda k: readings[k][0])
    _, types, confidences, arrows = readings[turn]
    upright = Mesh(np.rot90(mesh.nodes, turn).copy(), mesh.line_score)
    return Detection(upright, np.rot90(flat, turn).copy(), types, confidences, arrows)


def _read(ink: np.ndarray, level: float) -> tuple[float, list[list[str]], list[list[float]], list[Arrow]]:
    """Cells and arrows, preceded by the average score of the arrows over all the words."""
    ink = np.ascontiguousarray(ink)
    results = [[classify(cell) for cell in line] for line in measure_cells(ink, CELL_SIZE, level)]
    types = [[kind for kind, _ in line] for line in results]
    confidences = [[confidence for _, confidence in line] for line in results]
    arrows = find_arrows(ink, types, CELL_SIZE, level)
    score = sum(arrow.match.score for arrow in arrows) / max(1, len(find_words(types)))
    return score, types, confidences, arrows


def to_json(detection: Detection, image: np.ndarray, name: str) -> dict:
    """Same field names as the annotations of the generator. `None` is left to the OCR and the solver."""
    mesh = detection.mesh
    cells = [
        {
            "row": r,
            "col": c,
            "type": kind,
            "confidence": round(detection.confidences[r][c], 3),
            "letter": None,
        }
        | _shape(mesh, c, r, c + 1, r + 1)
        for r, line in enumerate(detection.types)
        for c, kind in enumerate(line)
    ]
    clues = []
    for arrow in detection.arrows:
        r, c = arrow.cells[0]
        x0, y0, x1, y1 = arrow.match.box
        clues.append(
            {
                "cell": list(arrow.clue_cell),
                "text": None,
                "arrow": {
                    "type": arrow.type,
                    "bent": arrow.bent,
                    "exit": arrow.exit,
                    "reading": arrow.reading,
                    "confidence": round(arrow.confidence, 3),
                }
                | _shape(mesh, c + x0, r + y0, c + x1, r + y1),
                "word": {"answer": None, "cells": [list(cell) for cell in arrow.cells]},
            }
        )
    return {
        "image": name,
        "width": image.shape[1],
        "height": image.shape[0],
        "grid": {"rows": mesh.rows, "cols": mesh.cols, "confidence": round(mesh.line_score, 3)}
        | _shape(mesh, 0, 0, mesh.cols, mesh.rows),
        "cells": cells,
        "clues": clues,
    }


def _shape(mesh: Mesh, u0: float, v0: float, u1: float, v1: float) -> dict:
    """Corners and straight box, in the photo, of a rectangle given in cells."""
    t = np.linspace(0, 1, max(2, round(4 * max(u1 - u0, v1 - v0))))
    u, v = u0 + t * (u1 - u0), v0 + t * (v1 - v0)
    outline = np.vstack([mesh.at(u, v0), mesh.at(u, v1), mesh.at(u0, v), mesh.at(u1, v)])
    return {
        "quad": np.round(mesh.at([u0, u1, u1, u0], [v0, v0, v1, v1]), 2).tolist(),
        "box": np.round([*outline.min(0), *outline.max(0)], 2).tolist(),
    }


def draw_overlay(image: np.ndarray, result: dict) -> np.ndarray:
    """Photo with the cells coloured by type and the reading directions, for a visual check."""
    tint = image.copy()
    for cell in result["cells"]:
        cv2.fillPoly(tint, [np.int32(np.round(cell["quad"]))], COLORS[cell["type"]])
    drawing = cv2.addWeighted(image, 0.65, tint, 0.35, 0)
    thickness = max(1, round(max(image.shape[:2]) / 900))
    for cell in result["cells"]:
        cv2.polylines(drawing, [np.int32(np.round(cell["quad"]))], True, COLORS[cell["type"]], thickness, cv2.LINE_AA)
    quads = {(cell["row"], cell["col"]): np.array(cell["quad"]) for cell in result["cells"]}
    for clue in result["clues"]:
        x0, y0, x1, y1 = (round(v) for v in clue["arrow"]["box"])
        cv2.rectangle(drawing, (x0, y0), (x1, y1), ARROW_COLOR, thickness)
        first, second = (quads[tuple(cell)].mean(0) for cell in clue["word"]["cells"][:2])
        start, end = first + 0.12 * (second - first), first + 0.42 * (second - first)
        cv2.arrowedLine(drawing, np.int32(start).tolist(), np.int32(end).tolist(), ARROW_COLOR, thickness + 1, cv2.LINE_AA, 0, 0.4)
    return drawing
