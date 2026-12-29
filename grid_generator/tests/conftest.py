import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from grid_generator.data import fetch_csv, fetch_fonts, read_clues  # noqa: E402
from grid_generator.grid import Lexicon  # noqa: E402


@pytest.fixture(scope="session")
def clues():
    return read_clues(fetch_csv())


@pytest.fixture(scope="session")
def lexicon(clues):
    return Lexicon([c for c in clues if c.split == "train"])


@pytest.fixture(scope="session")
def fonts():
    return fetch_fonts()
