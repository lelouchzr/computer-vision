"""Download (with a cache) of the clue CSV and of the open-licensed fonts."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "raw"
OUTPUT = DATA / "generated"

CSV_REVISION = "bcbb88898442c592c003dc9f9e38b0333cdf6e7c"
CSV_URL = (
    "https://huggingface.co/datasets/lapetitecase/mots-fleches-definitions/"
    f"resolve/{CSV_REVISION}/french_crossword_clues.csv"
)
CSV_SHA256 = "c60a151dee8f08dc049572bcc6a11d6d3b81d93a70b8eb40727a053c85b52e14"

# Pinned google/fonts revision: same fonts, hence same images, on every machine.
FONTS_REVISION = "ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9"
FONTS_URL = f"https://raw.githubusercontent.com/google/fonts/{FONTS_REVISION}/ofl/"

FONTS: dict[str, dict[str, str]] = {
    "clue": {
        "ptsansnarrow/PT_Sans-Narrow-Web-Regular.ttf": "4102edda03059163771869d258df54ac8563c408fa6e9ef75b2ddc85eabea6f4",
        "barlowcondensed/BarlowCondensed-Medium.ttf": "262bd143292ce479ee0cd09a42b47ab173fca8e9c6eb5ed0b5c8a845bc371d17",
        "firasanscondensed/FiraSansCondensed-Regular.ttf": "c67609f14fc9d328442bfffcc31988b0f76e5575cf460fcc1f3dd8e4912fe257",
        "sairacondensed/SairaCondensed-Medium.ttf": "a02d8fe45b8b7d952cb0dd341683b02ddc1b55dbd0ed89d9d438868be614b66f",
        "ibmplexsanscondensed/IBMPlexSansCondensed-Regular.ttf": "e7437c072eef2ef592ae6f2beb0000446287385907abb57ac1cf07bcbaa2aa33",
    },
    "title": {
        "ptserif/PT_Serif-Web-Bold.ttf": "038ba7336bd7ea14f12ad155bed51a4345cac5153275d521dec3ba04021c526e",
        "lato/Lato-Black.ttf": "808c62839c62dbce7de689af7603666fc7f8b81e0df537d8a5212c87580d4337",
        "barlowcondensed/BarlowCondensed-Bold.ttf": "e476562ec9c1e16cf16475895b511f08c804f438cc9a9f80a44ea50a0eeb5b65",
    },
    "body": {
        "ptserif/PT_Serif-Web-Regular.ttf": "a4951fade06ff8f09b7673aa81ffb65a8cd409e24d3289a6dc670bc4dda2557a",
        "lato/Lato-Regular.ttf": "d636e4683231f931eda222d588e944d082bfd3bdba02f928bee461c0f185b251",
    },
    "handwriting": {
        "patrickhand/PatrickHand-Regular.ttf": "0f173b3e6cb6d1af25babf7f0057c5ac4ee11f9992b0469bb817e967ef4ad0fc",
        "kalam/Kalam-Regular.ttf": "57cecb63d4608019371954274ae1d8c397764debd5b19d4a33c1efa4dc923c0b",
        "reeniebeanie/ReenieBeanie.ttf": "0ea608aa325bf9e11c9590cc0b63dcf7cd215e270784f1ebbe6fad4927b31ff8",
        "indieflower/IndieFlower-Regular.ttf": "ccc94b22b156e9c5dfe50fd051f01b097600b252c24473e624bb43a143140a94",
        "coveredbyyourgrace/CoveredByYourGrace.ttf": "8a7e5687a4f9aad95243eb28cdc624009a335e0de5175113bc5f1348a4d67fd7",
        "nothingyoucoulddo/NothingYouCouldDo.ttf": "1daf8cf79076bf59c5a9117b5efd6ecea35e57a05ef127fe4f95b072b8a5245d",
        "architectsdaughter/ArchitectsDaughter-Regular.ttf": "6159718a08898e34bc1cb7354086141a5f9a70b73e54dbec27ead0d59a697359",
        "shadowsintolight/ShadowsIntoLight.ttf": "1347863151acdc00fa281daaba1a3543dbce5870b55f9cf7479a15bb84007681",
        "neucha/Neucha.ttf": "7927bd6ce090fa032857dcbc3ad0e8b765c462d0a72a8779068132496b4e087d",
    },
}


def _download(url: str, destination: Path, sha256: str) -> Path:
    """Download `url` if needed and reject a file whose checksum does not match."""
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(destination)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"Unexpected checksum for {destination} ({digest}). Delete this file and run the command again.")
    return destination


def fetch_csv(cache: Path = CACHE) -> Path:
    return _download(CSV_URL, cache / "french_crossword_clues.csv", CSV_SHA256)


def fetch_fonts(cache: Path = CACHE) -> dict[str, list[Path]]:
    """Return the font paths, grouped by usage."""
    return {
        usage: [_download(FONTS_URL + name, cache / "fonts" / Path(name).name, sha) for name, sha in files.items()]
        for usage, files in FONTS.items()
    }


@dataclass(frozen=True)
class Clue:
    """A clue/answer pair from the La Petite Case dataset. Its text is in French."""

    id: int
    text: str
    answer: str
    display: str
    split: str
    url: str


def read_clues(path: Path, max_text_length: int = 36) -> list[Clue]:
    """Read the CSV, leaving out clues too long to fit in a cell."""
    # keep_default_na=False: otherwise the answer "NA" would be read as a missing value.
    table = pd.read_csv(path, keep_default_na=False)
    return [
        Clue(int(row.clue_id), row.clue.strip(), row.answer, row.answer_display, row.split, row.url)
        for row in table.itertuples(index=False)
        if len(row.clue.strip()) <= max_text_length
    ]
