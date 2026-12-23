"""Téléchargement (avec cache) du CSV des définitions et des polices libres."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
CACHE = RACINE / ".donnees"

REVISION_CSV = "bcbb88898442c592c003dc9f9e38b0333cdf6e7c"
URL_CSV = (
    "https://huggingface.co/datasets/lapetitecase/mots-fleches-definitions/"
    f"resolve/{REVISION_CSV}/french_crossword_clues.csv"
)
SHA256_CSV = "c60a151dee8f08dc049572bcc6a11d6d3b81d93a70b8eb40727a053c85b52e14"

# Révision figée de google/fonts : les mêmes polices, donc les mêmes images, sur toutes les machines.
REVISION_POLICES = "ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9"
URL_POLICES = f"https://raw.githubusercontent.com/google/fonts/{REVISION_POLICES}/ofl/"

POLICES: dict[str, dict[str, str]] = {
    "definition": {
        "ptsansnarrow/PT_Sans-Narrow-Web-Regular.ttf": "4102edda03059163771869d258df54ac8563c408fa6e9ef75b2ddc85eabea6f4",
        "barlowcondensed/BarlowCondensed-Medium.ttf": "262bd143292ce479ee0cd09a42b47ab173fca8e9c6eb5ed0b5c8a845bc371d17",
        "firasanscondensed/FiraSansCondensed-Regular.ttf": "c67609f14fc9d328442bfffcc31988b0f76e5575cf460fcc1f3dd8e4912fe257",
        "sairacondensed/SairaCondensed-Medium.ttf": "a02d8fe45b8b7d952cb0dd341683b02ddc1b55dbd0ed89d9d438868be614b66f",
        "ibmplexsanscondensed/IBMPlexSansCondensed-Regular.ttf": "e7437c072eef2ef592ae6f2beb0000446287385907abb57ac1cf07bcbaa2aa33",
    },
    "titre": {
        "ptserif/PT_Serif-Web-Bold.ttf": "038ba7336bd7ea14f12ad155bed51a4345cac5153275d521dec3ba04021c526e",
        "lato/Lato-Black.ttf": "808c62839c62dbce7de689af7603666fc7f8b81e0df537d8a5212c87580d4337",
        "barlowcondensed/BarlowCondensed-Bold.ttf": "e476562ec9c1e16cf16475895b511f08c804f438cc9a9f80a44ea50a0eeb5b65",
    },
    "texte": {
        "ptserif/PT_Serif-Web-Regular.ttf": "a4951fade06ff8f09b7673aa81ffb65a8cd409e24d3289a6dc670bc4dda2557a",
        "lato/Lato-Regular.ttf": "d636e4683231f931eda222d588e944d082bfd3bdba02f928bee461c0f185b251",
    },
    "manuscrite": {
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


def _telecharger(url: str, destination: Path, sha256: str) -> Path:
    """Télécharge `url` si besoin et refuse un fichier dont l'empreinte ne correspond pas."""
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as reponse:
            contenu = reponse.read()
        temporaire = destination.with_suffix(destination.suffix + ".part")
        temporaire.write_bytes(contenu)
        temporaire.replace(destination)
    empreinte = hashlib.sha256(destination.read_bytes()).hexdigest()
    if empreinte != sha256:
        raise ValueError(
            f"Empreinte inattendue pour {destination} ({empreinte}). "
            "Supprimez ce fichier puis relancez la commande."
        )
    return destination


def obtenir_csv(cache: Path = CACHE) -> Path:
    return _telecharger(URL_CSV, cache / "french_crossword_clues.csv", SHA256_CSV)


def obtenir_polices(cache: Path = CACHE) -> dict[str, list[Path]]:
    """Renvoie les chemins des polices, groupés par usage."""
    return {
        usage: [
            _telecharger(URL_POLICES + nom, cache / "polices" / Path(nom).name, sha)
            for nom, sha in fichiers.items()
        ]
        for usage, fichiers in POLICES.items()
    }


@dataclass(frozen=True)
class Definition:
    """Une paire définition/réponse du jeu de La Petite Case."""

    id: int
    texte: str
    reponse: str
    affichage: str
    split: str
    url: str


def lire_definitions(chemin: Path, longueur_max_texte: int = 36) -> list[Definition]:
    """Lit le CSV en écartant les définitions trop longues pour tenir dans une case."""
    # keep_default_na=False : sans cela, la réponse « NA » serait lue comme une valeur vide.
    table = pd.read_csv(chemin, keep_default_na=False)
    return [
        Definition(int(l.clue_id), l.clue.strip(), l.answer, l.answer_display, l.split, l.url)
        for l in table.itertuples(index=False)
        if len(l.clue.strip()) <= longueur_max_texte
    ]
