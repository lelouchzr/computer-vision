import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from grid_generator.data import fetch_csv, fetch_fonts, read_clues  # noqa: E402
from grid_generator.export import annotate  # noqa: E402
from grid_generator.grid import Lexicon, generate_grid  # noqa: E402
from grid_generator.photo import take_photo  # noqa: E402
from grid_generator.render import draw_page, rectangle  # noqa: E402
from grid_generator.scenario import Shot  # noqa: E402


@pytest.fixture(scope="session")
def make_page():
    """Draw a page with a grid: make_page(rows, cols, cell_size, seed) -> (grid, page)."""
    lexicon = Lexicon([c for c in read_clues(fetch_csv()) if c.split == "train"])
    fonts = fetch_fonts()

    def make(rows, cols, cell_size, seed):
        grid = generate_grid(rows, cols, lexicon, random.Random(seed))
        return grid, draw_page(grid, fonts, cell_size, np.random.default_rng(seed))

    return make


@pytest.fixture(scope="session")
def take(make_page):
    """Photograph a same grid in given conditions: take(shot) -> (jpeg, annotation)."""
    grid, page = make_page(11, 9, 110, 3)
    x, y = page.origin
    area = rectangle(x, y, x + 9 * 110, y + 11 * 110)

    def shoot(shot=Shot()):
        rng = np.random.default_rng(3)
        jpeg, camera = take_photo(page.image, page.spine, page.glossy, area, (1200, 1600), rng, shot)
        return jpeg, annotate(grid, page, camera, "photo", "test", [3], (1200, 1600))

    return shoot


@pytest.fixture(scope="session")
def photo(take):
    """JPEG photo of a grid and its annotation."""
    return take()
