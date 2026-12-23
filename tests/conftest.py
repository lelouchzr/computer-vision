import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from motsfleches.donnees import lire_definitions, obtenir_csv, obtenir_polices  # noqa: E402
from motsfleches.grille import Lexique  # noqa: E402


@pytest.fixture(scope="session")
def definitions():
    return lire_definitions(obtenir_csv())


@pytest.fixture(scope="session")
def lexique(definitions):
    return Lexique([d for d in definitions if d.split == "train"])


@pytest.fixture(scope="session")
def polices():
    return obtenir_polices()
