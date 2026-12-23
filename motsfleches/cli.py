"""Ligne de commande : python -m motsfleches --nombre 100 --graine 42 --sortie sortie"""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .donnees import CACHE, lire_definitions, obtenir_csv, obtenir_polices
from .export import annoter, ecrire, ecrire_configuration
from .grille import Lexique, generer_grille
from .photo import photographier
from .rendu import dessiner_page, rectangle

SPLITS = ("train", "val", "test")


def intervalle(texte: str) -> tuple[int, int]:
    """« 12 » ou « 10-15 »."""
    try:
        bornes = [int(v) for v in texte.split("-")]
    except ValueError:
        bornes = []
    if len(bornes) not in (1, 2) or bornes[0] > bornes[-1] or not all(5 <= b <= 25 for b in bornes):
        raise argparse.ArgumentTypeError("attendu : un entier ou « min-max », entre 5 et 25")
    return bornes[0], bornes[-1]


def proportions(texte: str) -> tuple[float, ...]:
    """« 80/10/10 » : parts de train, val et test."""
    try:
        parts = [float(v) for v in texte.split("/")]
    except ValueError:
        parts = []
    if len(parts) != 3 or min(parts) < 0 or sum(parts) <= 0:
        raise argparse.ArgumentTypeError("attendu : trois parts positives, par exemple 80/10/10")
    return tuple(p / sum(parts) for p in parts)


def positif(texte: str) -> int:
    valeur = int(texte)
    if valeur < 1:
        raise argparse.ArgumentTypeError("attendu : un entier supérieur ou égal à 1")
    return valeur


def repartir(nombre: int, parts: tuple[float, ...], graine: int) -> list[str]:
    """Attribue un split à chaque image, au plus près des parts demandées."""
    exacts = [nombre * p for p in parts]
    effectifs = [int(e) for e in exacts]
    restes = sorted(range(3), key=lambda i: effectifs[i] - exacts[i])
    for i in restes[: nombre - sum(effectifs)]:
        effectifs[i] += 1
    splits = [s for s, n in zip(SPLITS, effectifs) for _ in range(n)]
    np.random.default_rng([graine, 0]).shuffle(splits)
    return splits


@lru_cache(maxsize=4)
def _lexique(cache: Path, test: bool) -> Lexique:
    """Les définitions « test » du CSV n'apparaissent que dans les images de test."""
    definitions = lire_definitions(obtenir_csv(cache))
    if not test:
        return Lexique([d for d in definitions if d.split == "train"])
    return Lexique(definitions, {d.reponse for d in definitions if d.split == "test"})


@lru_cache(maxsize=1)
def _polices(cache: Path):
    return obtenir_polices(cache)


def generer_image(indice: int, split: str, options: argparse.Namespace) -> str:
    """Produit une image. Son contenu ne dépend que de la graine, de son indice et des options."""
    graine = [options.graine, 1, indice]
    alea = np.random.default_rng(graine)
    lignes = int(alea.integers(options.lignes[0], options.lignes[1] + 1))
    colonnes = int(alea.integers(options.colonnes[0], options.colonnes[1] + 1))
    lexique = _lexique(options.cache, split == "test")
    grille = generer_grille(lignes, colonnes, lexique, random.Random(int(alea.integers(2**62))))

    # Cadrage en largeur seulement si la grille s'y prête : sinon les textes seraient illisibles.
    portrait = lignes > 1.15 * colonnes or alea.random() < 0.5
    ratio = float(alea.choice([3 / 4, 3 / 4, 9 / 16])) if portrait else 3 / 4
    grand, petit = options.taille_image, round(options.taille_image * ratio)
    sortie = (petit, grand) if portrait else (grand, petit)
    # La page est dessinée un peu plus fine que la photo, pour ne pas inventer de flou.
    cote = int(np.clip(1.1 * min(sortie[0] / colonnes, sortie[1] / lignes), 40, 170))
    page = dessiner_page(grille, _polices(options.cache), cote, alea)
    x0, y0 = page.origine
    zone = rectangle(x0, y0, x0 + colonnes * cote, y0 + lignes * cote)
    jpeg, appareil = photographier(page.image, page.reliure, page.brillant, zone, sortie, alea)
    nom = f"grille_{indice:05d}"
    ecrire(options.sortie, annoter(grille, page, appareil, nom, split, graine, sortie), jpeg, options.apercu)
    return nom


def analyser(arguments: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m motsfleches", description="Génère des photos synthétiques de grilles de mots fléchés, annotées.")
    p.add_argument("-n", "--nombre", type=positif, default=20, help="nombre d'images (défaut : 20)")
    p.add_argument("--lignes", type=intervalle, default=(10, 15), help="nombre de lignes, fixe ou « min-max » (défaut : 10-15)")
    p.add_argument("--colonnes", type=intervalle, default=(8, 12), help="nombre de colonnes, fixe ou « min-max » (défaut : 8-12)")
    p.add_argument("--graine", type=int, default=0, help="graine aléatoire (défaut : 0)")
    p.add_argument("--sortie", type=Path, default=Path("sortie"), help="dossier de sortie (défaut : sortie)")
    p.add_argument("--repartition", type=proportions, default=(0.8, 0.1, 0.1), help="parts train/val/test (défaut : 80/10/10)")
    p.add_argument("--taille-image", type=positif, default=2000, help="grand côté des photos, en pixels (défaut : 2000)")
    p.add_argument("--apercu", action="store_true", help="écrit aussi une copie avec les annotations dessinées")
    p.add_argument("--processus", type=positif, default=1, help="nombre de processus en parallèle (défaut : 1)")
    p.add_argument("--cache", type=Path, default=CACHE, help="dossier du CSV et des polices téléchargés")
    options = p.parse_args(arguments)
    if options.graine < 0:
        p.error("la graine doit être positive ou nulle")
    if options.taille_image < 400:
        p.error("--taille-image doit valoir au moins 400")
    return options


def main(arguments: list[str] | None = None) -> None:
    options = analyser(arguments)
    # Téléchargement avant de lancer les processus, pour qu'ils ne se gênent pas.
    obtenir_csv(options.cache)
    obtenir_polices(options.cache)
    if options.sortie.exists() and any(options.sortie.iterdir()):
        raise SystemExit(f"Le dossier « {options.sortie} » n'est pas vide : choisissez-en un autre ou videz-le.")
    ecrire_configuration(options.sortie)
    splits = repartir(options.nombre, options.repartition, options.graine)
    for split in SPLITS:
        for genre in ("images", "labels", "annotations"):
            (options.sortie / genre / split).mkdir(parents=True, exist_ok=True)
    taches = (range(options.nombre), splits, [options] * options.nombre)
    if options.processus == 1:
        noms = map(generer_image, *taches)
        _suivre(noms, options)
    else:
        with ProcessPoolExecutor(options.processus, initializer=cv2.setNumThreads, initargs=(1,)) as groupe:
            _suivre(groupe.map(generer_image, *taches), options)


def _suivre(noms, options) -> None:
    for i, nom in enumerate(noms, 1):
        print(f"[{i}/{options.nombre}] {nom}", flush=True)
    print(f"Terminé : {options.sortie}")
