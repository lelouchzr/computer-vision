"""Writing of the images, of the YOLO labels and of the JSON annotations."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .grid import Grid
from .photo import Camera, densify
from .render import Page, rectangle

CLASSES = ["letter_cell", "clue_cell", "arrow"]
COLORS = [(60, 170, 60), (210, 110, 30), (40, 40, 230)]  # BGR, for the previews
CREDIT = "Clues: La Petite Case (https://www.lapetitecase.fr), CC BY 4.0"


def _shape(camera: Camera, polygon: np.ndarray) -> dict:
    """Quadrilateral and straight box, in the photo, of a rectangle of the page."""
    outline = camera.project(densify(polygon))
    return {
        "quad": np.round(camera.project(polygon), 2).tolist(),
        "box": np.round([*outline.min(0), *outline.max(0)], 2).tolist(),
    }


def annotate(grid: Grid, page: Page, camera: Camera, name: str, split: str, seed: list[int], output_size) -> dict:
    """Project every position of the page into the photo."""
    x0, y0 = page.origin
    outline = rectangle(x0, y0, x0 + grid.cols * page.cell_size, y0 + grid.rows * page.cell_size)
    cells = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            letter = grid.solution[r][c]
            cell = {"row": r, "col": c, "type": "clue" if letter is None else "letter"}
            if letter is not None:
                cell |= {"solution": letter, "visible_letter": page.letters.get((r, c))}
            cells.append(cell | _shape(camera, page.cell(r, c)))
    clues = []
    for area in page.areas:
        word, clue = area.word, area.word.clue
        clues.append(
            {
                "cell": list(word.clue_cell),
                "text": clue.text,
                "printed_text": area.text,
                "text_lines": [{"text": t} | _shape(camera, p) for t, p in area.lines],
                "arrow": {
                    "type": word.arrow.value,
                    "bent": word.arrow.bent,
                    "exit": "right" if word.arrow.exit == (0, 1) else "down",
                    "reading": "right" if word.arrow.reading == (0, 1) else "down",
                }
                | _shape(camera, area.arrow),
                "word": {"answer": clue.answer, "display": clue.display, "cells": [list(k) for k in word.cells]},
                "source": {"id": clue.id, "split": clue.split, "url": clue.url},
            }
        )
    return {
        "image": f"{name}.jpg",
        "width": output_size[0],
        "height": output_size[1],
        "split": split,
        "seed": seed,
        "fill": page.fill,
        "grid": {"rows": grid.rows, "cols": grid.cols} | _shape(camera, outline),
        "cells": cells,
        "clues": clues,
        "solution": ["".join(letter or "#" for letter in line) for line in grid.solution],
        "credit": CREDIT,
    }


def yolo_boxes(annotation: dict) -> list[tuple[int, list[float]]]:
    boxes = [(0 if cell["type"] == "letter" else 1, cell["box"]) for cell in annotation["cells"]]
    return boxes + [(2, clue["arrow"]["box"]) for clue in annotation["clues"]]


def yolo_lines(annotation: dict) -> str:
    """One line per object: class, center x, center y, width, height (between 0 and 1)."""
    w, h = annotation["width"], annotation["height"]
    return "".join(
        f"{label} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n"
        for label, (x0, y0, x1, y1) in yolo_boxes(annotation)
    )


def write_sample(folder: Path, annotation: dict, jpeg: bytes, preview: bool) -> None:
    split, name = annotation["split"], Path(annotation["image"]).stem
    files = {
        folder / "images" / split / f"{name}.jpg": jpeg,
        folder / "labels" / split / f"{name}.txt": yolo_lines(annotation).encode(),
        folder / "annotations" / split / f"{name}.json": json.dumps(annotation, ensure_ascii=False, indent=1).encode(),
    }
    if preview:
        files[folder / "previews" / f"{name}.jpg"] = draw_preview(annotation, jpeg)
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def write_config(folder: Path) -> None:
    names = "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    text = f"# {CREDIT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "data.yaml").write_bytes(text.encode())


def draw_preview(annotation: dict, jpeg: bytes) -> bytes:
    """Draw the annotations on the photo, for a visual check."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    # Clue cells last, so that their outlines stay visible.
    for cell in sorted(annotation["cells"], key=lambda k: k["type"], reverse=True):
        color = COLORS[0 if cell["type"] == "letter" else 1]
        cv2.polylines(image, [np.round(cell["quad"]).astype(int)], True, color, 2, cv2.LINE_AA)
    for clue in annotation["clues"]:
        x0, y0, x1, y1 = (int(round(v)) for v in clue["arrow"]["box"])
        cv2.rectangle(image, (x0, y0), (x1, y1), COLORS[2], 2)
        for line in clue["text_lines"]:
            cv2.polylines(image, [np.round(line["quad"]).astype(int)], True, (200, 60, 200), 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
