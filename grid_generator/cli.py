"""Command line: python -m grid_generator --count 100 --seed 42"""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .data import CACHE, OUTPUT, fetch_csv, fetch_fonts, read_clues
from .export import annotate, write_config, write_sample
from .grid import Lexicon, generate_grid
from .photo import take_photo
from .render import draw_page, rectangle
from .scenario import SCENARIOS, draw_shot

SPLITS = ("train", "val", "test")


def size_range(text: str) -> tuple[int, int]:
    """Parse `12` or `10-15`."""
    try:
        bounds = [int(v) for v in text.split("-")]
    except ValueError:
        bounds = []
    if len(bounds) not in (1, 2) or bounds[0] > bounds[-1] or not all(5 <= b <= 25 for b in bounds):
        raise argparse.ArgumentTypeError('expected an integer or "min-max", between 5 and 25')
    return bounds[0], bounds[-1]


def split_ratios(text: str) -> tuple[float, ...]:
    """Parse `80/10/10`: shares of train, val and test."""
    try:
        shares = [float(v) for v in text.split("/")]
    except ValueError:
        shares = []
    if len(shares) != 3 or min(shares) < 0 or sum(shares) <= 0:
        raise argparse.ArgumentTypeError("expected three positive shares, for example 80/10/10")
    return tuple(s / sum(shares) for s in shares)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than or equal to 1")
    return value


def assign_splits(count: int, ratios: tuple[float, ...], seed: int) -> list[str]:
    """Give a split to each image, as close as possible to the requested shares."""
    exact = [count * r for r in ratios]
    sizes = [int(e) for e in exact]
    remainders = sorted(range(3), key=lambda i: sizes[i] - exact[i])
    for i in remainders[: count - sum(sizes)]:
        sizes[i] += 1
    splits = [s for s, n in zip(SPLITS, sizes) for _ in range(n)]
    np.random.default_rng([seed, 0]).shuffle(splits)
    return splits


@lru_cache(maxsize=4)
def _lexicon(cache: Path, test: bool) -> Lexicon:
    """The "test" clues of the CSV only appear in test images."""
    clues = read_clues(fetch_csv(cache))
    if not test:
        return Lexicon([c for c in clues if c.split == "train"])
    return Lexicon(clues, {c.answer for c in clues if c.split == "test"})


@lru_cache(maxsize=1)
def _fonts(cache: Path):
    return fetch_fonts(cache)


def generate_image(index: int, split: str, options: argparse.Namespace) -> str:
    """Produce one image. Its content only depends on the seed, on its index and on the options."""
    seed = [options.seed, 1, index]
    rng = np.random.default_rng(seed)
    rows = int(rng.integers(options.rows[0], options.rows[1] + 1))
    cols = int(rng.integers(options.cols[0], options.cols[1] + 1))
    lexicon = _lexicon(options.cache, split == "test")
    grid = generate_grid(rows, cols, lexicon, random.Random(int(rng.integers(2**62))))

    # Landscape framing only if the grid suits it: otherwise the texts would be unreadable.
    portrait = rows > 1.15 * cols or rng.random() < 0.5
    ratio = float(rng.choice([3 / 4, 3 / 4, 9 / 16])) if portrait else 3 / 4
    long_side, short_side = options.image_size, round(options.image_size * ratio)
    output_size = (short_side, long_side) if portrait else (long_side, short_side)
    # The page is drawn slightly finer than the photo, to avoid artificial blur.
    cell_size = int(np.clip(1.1 * min(output_size[0] / cols, output_size[1] / rows), 40, 170))
    page = draw_page(grid, _fonts(options.cache), cell_size, rng)
    x0, y0 = page.origin
    area = rectangle(x0, y0, x0 + cols * cell_size, y0 + rows * cell_size)
    scenario = SCENARIOS[index % len(SCENARIOS)] if options.scenario == "all" else options.scenario
    shot = draw_shot(scenario, np.random.default_rng([options.seed, 2, index]))
    jpeg, camera = take_photo(page.image, page.spine, page.glossy, area, output_size, rng, shot)
    name = f"grid_{index:05d}"
    annotation = annotate(grid, page, camera, name, split, seed, output_size) | {"scenario": scenario}
    write_sample(options.output, annotation, jpeg, options.preview)
    return name


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m grid_generator", description="Generate annotated synthetic photos of French arrowword grids.")
    p.add_argument("-n", "--count", type=positive_int, default=20, help="number of images (default: 20)")
    p.add_argument("--rows", type=size_range, default=(10, 15), help='number of rows, fixed or "min-max" (default: 10-15)')
    p.add_argument("--cols", type=size_range, default=(8, 12), help='number of columns, fixed or "min-max" (default: 8-12)')
    p.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    p.add_argument("--output", type=Path, default=OUTPUT, help="output folder (default: data/generated)")
    p.add_argument("--split", type=split_ratios, default=(0.8, 0.1, 0.1), help="train/val/test shares (default: 80/10/10)")
    p.add_argument("--image-size", type=positive_int, default=2000, help="long side of the photos, in pixels (default: 2000)")
    p.add_argument(
        "--scenario",
        choices=(*SCENARIOS, "all"),
        default="usual",
        help='quality of the photos: "usual", one exaggerated defect, or "all" in turn (default: usual)',
    )
    p.add_argument("--preview", action="store_true", help="also write a copy with the annotations drawn on it")
    p.add_argument("--workers", type=positive_int, default=1, help="number of parallel processes (default: 1)")
    p.add_argument("--cache", type=Path, default=CACHE, help="folder of the downloaded CSV and fonts (default: data/raw)")
    options = p.parse_args(arguments)
    if options.seed < 0:
        p.error("the seed must be zero or positive")
    if options.image_size < 400:
        p.error("--image-size must be at least 400")
    return options


def main(arguments: list[str] | None = None) -> None:
    options = parse_arguments(arguments)
    # Download before starting the workers, so that they do not get in each other's way.
    fetch_csv(options.cache)
    fetch_fonts(options.cache)
    if options.output.exists() and any(options.output.iterdir()):
        raise SystemExit(f'The folder "{options.output}" is not empty: choose another one or empty it.')
    write_config(options.output)
    splits = assign_splits(options.count, options.split, options.seed)
    for split in SPLITS:
        for kind in ("images", "labels", "annotations"):
            (options.output / kind / split).mkdir(parents=True, exist_ok=True)
    tasks = (range(options.count), splits, [options] * options.count)
    if options.workers == 1:
        _report(map(generate_image, *tasks), options)
    else:
        with ProcessPoolExecutor(options.workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            _report(pool.map(generate_image, *tasks), options)


def _report(names, options) -> None:
    for i, name in enumerate(names, 1):
        print(f"[{i}/{options.count}] {name}", flush=True)
    print(f"Done: {options.output}")
