"""Comparison with the annotations of the generator: python -m grid_detector.evaluate --split val"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .detector import detect, to_json
from .image import read_image
from .locate import GridNotFound

TYPES = ("empty", "letter", "clue")
ARROWS = ("right", "down", "right_down", "down_right")


def true_type(cell: dict) -> str:
    if cell["type"] == "clue":
        return "clue"
    return "letter" if cell["visible_letter"] else "empty"


def compare(found: dict | None, truth: dict) -> dict:
    """Measures of one image. A grid which is missed or has wrong dimensions counts as entirely wrong."""
    size = truth["grid"]["rows"], truth["grid"]["cols"]
    located = found is not None and (found["grid"]["rows"], found["grid"]["cols"]) == size
    expected_types = {(c["row"], c["col"]): true_type(c) for c in truth["cells"]}
    expected_arrows = {_arrow_key(clue) for clue in truth["clues"]}
    types: dict = {}
    arrows: set = set()
    corner_error = None
    if located:
        types = {(c["row"], c["col"]): c["type"] for c in found["cells"]}
        arrows = {_arrow_key(clue) for clue in found["clues"]}
        quads = [np.array([c["quad"] for c in side["cells"]]) for side in (found, truth)]
        cell_side = np.linalg.norm(quads[1][:, 1] - quads[1][:, 0], axis=1).mean()
        corner_error = float(np.linalg.norm(quads[0] - quads[1], axis=2).mean() / cell_side)
    return {
        "image": truth["image"],
        "scenario": truth.get("scenario", "usual"),
        "located": located,
        "corner_error": corner_error,
        "cells": Counter((kind, types.get(cell, "missed")) for cell, kind in expected_types.items()),
        "arrows_expected": Counter(kind for _, kind, _ in expected_arrows),
        "arrows_found": Counter(kind for _, kind, _ in arrows),
        "arrows_right": Counter(kind for _, kind, _ in arrows & expected_arrows),
        "perfect": located and types == expected_types and arrows == expected_arrows,
    }


def _arrow_key(clue: dict) -> tuple:
    """An arrow is right if its clue cell, its type and the cells of its word are all right."""
    return tuple(clue["cell"]), clue["arrow"]["type"], tuple(map(tuple, clue["word"]["cells"]))


def evaluate_image(annotation: Path) -> dict:
    truth = json.loads(annotation.read_text(encoding="utf-8"))
    folder = annotation.parents[2]
    image = read_image(folder / "images" / annotation.parent.name / truth["image"])
    try:
        found = to_json(detect(image), image, truth["image"])
    except GridNotFound:
        found = None
    return compare(found, truth)


def ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def _summarize_scenario(results: list[dict]) -> dict:
    """Main measures for one kind of photo. A missed grid counts as entirely wrong."""
    cells = sum((r["cells"] for r in results), Counter())
    return {
        "images": len(results),
        "right_dimensions": ratio(sum(r["located"] for r in results), len(results)),
        "right_cells": ratio(sum(n for (expected, found), n in cells.items() if expected == found), sum(cells.values())),
        "right_arrows": ratio(*(sum(sum(r[k].values()) for r in results) for k in ("arrows_right", "arrows_expected"))),
        "perfect_grids": ratio(sum(r["perfect"] for r in results), len(results)),
    }


def summarize(results: list[dict]) -> dict:
    def total(key: str) -> Counter:
        return sum((r[key] for r in results), Counter())

    cells, expected, found, right = (total(k) for k in ("cells", "arrows_expected", "arrows_found", "arrows_right"))
    errors = [r["corner_error"] for r in results if r["corner_error"] is not None]

    names = list(dict.fromkeys(r["scenario"] for r in results))

    return {
        "images": len(results),
        "right_dimensions": ratio(sum(r["located"] for r in results), len(results)),
        "corner_error_in_cells": round(float(np.mean(errors)), 4) if errors else None,
        "cells": {
            t: {
                "precision": ratio(cells[t, t], sum(n for (_, f), n in cells.items() if f == t)),
                "recall": ratio(cells[t, t], sum(n for (e, _), n in cells.items() if e == t)),
            }
            for t in TYPES
        },
        "arrows": {
            t: {"precision": ratio(right[t], found[t]), "recall": ratio(right[t], expected[t]), "count": expected[t]}
            for t in ARROWS
        },
        "perfect_grids": ratio(sum(r["perfect"] for r in results), len(results)),
        "scenarios": {name: _summarize_scenario([r for r in results if r["scenario"] == name]) for name in names},
        "imperfect_images": [r["image"] for r in results if not r["perfect"]],
    }


def main(arguments: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m grid_detector.evaluate", description="Measure the detection on annotated photos.")
    p.add_argument("--data", type=Path, default=Path("data/generated"), help="folder written by the generator")
    p.add_argument("--split", choices=("train", "val", "test"), default="val", help="images to use (default: val)")
    p.add_argument("--workers", type=int, default=4, help="number of parallel processes (default: 4)")
    options = p.parse_args(arguments)
    annotations = sorted((options.data / "annotations" / options.split).glob("*.json"))
    if not annotations:
        raise SystemExit(f'No annotations in "{options.data / "annotations" / options.split}".')
    with ProcessPoolExecutor(options.workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        results = list(pool.map(evaluate_image, annotations))
    print(json.dumps(summarize(results), indent=1))


if __name__ == "__main__":
    main()
