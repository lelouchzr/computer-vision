"""Écriture des images, des étiquettes YOLO et des annotations JSON."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .grille import Grille
from .photo import Appareil, densifier
from .rendu import Page, rectangle

CLASSES = ["case_lettre", "case_definition", "fleche"]
COULEURS = [(60, 170, 60), (210, 110, 30), (40, 40, 230)]  # BGR, pour l'aperçu


def _forme(appareil: Appareil, polygone: np.ndarray) -> dict:
    """Quadrilatère et boîte droite, dans la photo, d'un rectangle de la page."""
    contour = appareil.projeter(densifier(polygone))
    return {
        "quadrilatere": np.round(appareil.projeter(polygone), 2).tolist(),
        "boite": np.round([*contour.min(0), *contour.max(0)], 2).tolist(),
    }


def annoter(grille: Grille, page: Page, appareil: Appareil, nom: str, split: str, graine: list[int], sortie) -> dict:
    """Projette toutes les positions de la page dans la photo."""
    x0, y0 = page.origine
    contour = rectangle(x0, y0, x0 + grille.colonnes * page.cote, y0 + grille.lignes * page.cote)
    cases = []
    for l in range(grille.lignes):
        for c in range(grille.colonnes):
            lettre = grille.solution[l][c]
            case = {"ligne": l, "colonne": c, "type": "definition" if lettre is None else "lettre"}
            if lettre is not None:
                case |= {"solution": lettre, "lettre_visible": page.lettres.get((l, c))}
            cases.append(case | _forme(appareil, page.case(l, c)))
    definitions = []
    for zone in page.zones:
        mot, d = zone.mot, zone.mot.definition
        definitions.append(
            {
                "case": list(mot.case_definition),
                "texte": d.texte,
                "texte_imprime": zone.texte,
                "lignes_texte": [{"texte": t} | _forme(appareil, p) for t, p in zone.lignes],
                "fleche": {
                    "type": mot.fleche.value,
                    "coudee": mot.fleche.coudee,
                    "sortie": "droite" if mot.fleche.sortie == (0, 1) else "bas",
                    "lecture": "droite" if mot.fleche.lecture == (0, 1) else "bas",
                }
                | _forme(appareil, zone.fleche),
                "mot": {"reponse": d.reponse, "affichage": d.affichage, "cases": [list(k) for k in mot.cases]},
                "source": {"id": d.id, "split": d.split, "url": d.url},
            }
        )
    return {
        "image": f"{nom}.jpg",
        "largeur": sortie[0],
        "hauteur": sortie[1],
        "split": split,
        "graine": graine,
        "remplissage": page.remplissage,
        "grille": {"lignes": grille.lignes, "colonnes": grille.colonnes} | _forme(appareil, contour),
        "cases": cases,
        "definitions": definitions,
        "solution": ["".join(lettre or "#" for lettre in rang) for rang in grille.solution],
        "credit": "Définitions : La Petite Case (https://www.lapetitecase.fr), CC BY 4.0",
    }


def boites_yolo(annotation: dict) -> list[tuple[int, list[float]]]:
    boites = [(0 if case["type"] == "lettre" else 1, case["boite"]) for case in annotation["cases"]]
    return boites + [(2, d["fleche"]["boite"]) for d in annotation["definitions"]]


def lignes_yolo(annotation: dict) -> str:
    """Une ligne par objet : classe, centre x, centre y, largeur, hauteur (entre 0 et 1)."""
    w, h = annotation["largeur"], annotation["hauteur"]
    return "".join(
        f"{classe} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n"
        for classe, (x0, y0, x1, y1) in boites_yolo(annotation)
    )


def ecrire(dossier: Path, annotation: dict, jpeg: bytes, apercu: bool) -> None:
    split, nom = annotation["split"], Path(annotation["image"]).stem
    fichiers = {
        dossier / "images" / split / f"{nom}.jpg": jpeg,
        dossier / "labels" / split / f"{nom}.txt": lignes_yolo(annotation).encode(),
        dossier / "annotations" / split / f"{nom}.json": json.dumps(annotation, ensure_ascii=False, indent=1).encode(),
    }
    if apercu:
        fichiers[dossier / "apercus" / f"{nom}.jpg"] = dessiner_apercu(annotation, jpeg)
    for chemin, contenu in fichiers.items():
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_bytes(contenu)


def ecrire_configuration(dossier: Path) -> None:
    noms = "".join(f"  {i}: {nom}\n" for i, nom in enumerate(CLASSES))
    texte = f"# Définitions : La Petite Case (https://www.lapetitecase.fr), CC BY 4.0\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{noms}"
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "data.yaml").write_bytes(texte.encode())


def dessiner_apercu(annotation: dict, jpeg: bytes) -> bytes:
    """Dessine les annotations sur la photo, pour un contrôle à l'œil."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    # Les définitions en dernier, pour que leurs cadres restent visibles.
    for case in sorted(annotation["cases"], key=lambda k: k["type"], reverse=True):
        couleur = COULEURS[0 if case["type"] == "lettre" else 1]
        cv2.polylines(image, [np.round(case["quadrilatere"]).astype(int)], True, couleur, 2, cv2.LINE_AA)
    for d in annotation["definitions"]:
        x0, y0, x1, y1 = (int(round(v)) for v in d["fleche"]["boite"])
        cv2.rectangle(image, (x0, y0), (x1, y1), COULEURS[2], 2)
        for ligne in d["lignes_texte"]:
            cv2.polylines(image, [np.round(ligne["quadrilatere"]).astype(int)], True, (200, 60, 200), 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
