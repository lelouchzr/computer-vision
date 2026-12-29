"""Command line: python -m grid_detector photo.jpg --output data/detected"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .detector import detect, draw_overlay, to_json
from .image import read_image, write_image
from .locate import GridNotFound


def main(arguments: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m grid_detector", description="Find the structure of an arrowword grid in a photo.")
    p.add_argument("image", type=Path, help="photo or screenshot of a grid")
    p.add_argument("--output", type=Path, default=Path("data/detected"), help="output folder (default: data/detected)")
    options = p.parse_args(arguments)
    try:
        image = read_image(options.image)
        detection = detect(image)
    except (OSError, ValueError) as error:  # GridNotFound is a ValueError
        reason = "no grid found" if isinstance(error, GridNotFound) else "unreadable image"
        raise SystemExit(f"{options.image}: {reason}. {error}") from error

    result = to_json(detection, image, options.image.name)
    folder = options.output / options.image.stem
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "grid.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    write_image(folder / "grid.png", detection.flat)
    write_image(folder / "overlay.jpg", draw_overlay(image, result))
    for old in (folder / "cells").glob("[0-9][0-9]_[0-9][0-9]_*.png"):  # a cell may have changed type since the last run
        old.unlink()
    for cell in result["cells"]:
        r, c = cell["row"], cell["col"]
        write_image(folder / "cells" / f"{r:02d}_{c:02d}_{cell['type']}.png", detection.cell_image(r, c))
    print(f"{result['grid']['rows']}x{result['grid']['cols']} grid, {len(result['clues'])} arrows: {folder}")
