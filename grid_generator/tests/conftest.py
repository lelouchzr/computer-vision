import pytest

from grid_generator.data import fetch_csv, fetch_fonts, read_clues
from grid_generator.grid import Lexicon


@pytest.fixture(scope="session")
def clues():
    return read_clues(fetch_csv())


@pytest.fixture(scope="session")
def lexicon(clues):
    return Lexicon([c for c in clues if c.split == "train"])


@pytest.fixture(scope="session")
def fonts():
    return fetch_fonts()
