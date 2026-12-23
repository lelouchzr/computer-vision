"""Dessin de la page imprimée (grille, titre, texte autour) et de l'écriture manuscrite."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .grille import Case, Fleche, Grille, Mot

VOYELLES = set("aeiouyàâäéèêëîïôöùûüœAEIOUYÀÂÄÉÈÊËÎÏÔÖÙÛÜŒ")
PHRASES = [
    "Le marché du village reprend ses quartiers dès les premiers beaux jours.",
    "Pensez à arroser les semis le matin, avant que la terre ne chauffe.",
    "Un sentier balisé relie désormais le moulin à la vieille chapelle.",
    "La recette demande peu d'ingrédients mais un peu de patience.",
    "Les horaires d'hiver s'appliquent jusqu'à la fin du mois de mars.",
    "On y découvre un atelier de reliure resté presque intact.",
    "Côté jardin, les rosiers se taillent juste au-dessus d'un bourgeon.",
    "Le train dessert la vallée trois fois par jour en semaine.",
    "Laissez reposer la pâte une heure sous un linge légèrement humide.",
    "La bibliothèque propose une lecture publique chaque premier samedi.",
    "Quelques gouttes de citron suffisent à raviver les couleurs.",
    "Au retour, la lumière du soir donne au lac des reflets cuivrés.",
]


@dataclass
class ZoneMot:
    """Position, sur la page, du texte et de la flèche d'une définition."""

    mot: Mot
    texte: str
    lignes: list[tuple[str, np.ndarray]]
    fleche: np.ndarray


@dataclass
class Page:
    image: np.ndarray  # RGB, uint8
    cote: int
    origine: tuple[int, int]
    reliure: float | None  # abscisse du pli central, None pour une feuille seule
    brillant: bool
    remplissage: str
    lettres: dict[Case, str]
    zones: list[ZoneMot] = field(default_factory=list)

    def case(self, ligne: int, colonne: int) -> np.ndarray:
        x = self.origine[0] + colonne * self.cote
        y = self.origine[1] + ligne * self.cote
        return rectangle(x, y, x + self.cote, y + self.cote)


def rectangle(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Coins dans l'ordre haut-gauche, haut-droit, bas-droit, bas-gauche."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


@lru_cache(maxsize=512)
def police(chemin: Path, taille: int) -> ImageFont.FreeTypeFont:
    # Moteur « basic » : même mise en page que libraqm soit installé ou non.
    return ImageFont.truetype(str(chemin), taille, layout_engine=ImageFont.Layout.BASIC)


# --------------------------------------------------------------------------- texte


def _couper(mot: str, largeur: float, fonte: ImageFont.FreeTypeFont) -> list[str] | None:
    """Coupe un mot trop large par des traits d'union, de préférence avant une consonne."""
    morceaux = []
    while fonte.getlength(mot) > largeur:
        limites = [i for i in range(2, len(mot) - 1) if fonte.getlength(mot[:i] + "-") <= largeur]
        if not limites:
            return None
        bonnes = [i for i in limites if mot[i - 1] in VOYELLES and mot[i] not in VOYELLES and mot[i + 1] in VOYELLES]
        i = max(bonnes or limites)
        morceaux.append(mot[:i] + ("" if mot[i - 1] == "-" else "-"))
        mot = mot[i:]
    return morceaux + [mot]


def _composer(texte: str, largeur: float, fonte, cesure: bool) -> list[str] | None:
    lignes: list[str] = []
    courante = ""
    for mot in texte.split():
        essai = f"{courante} {mot}".strip()
        if fonte.getlength(essai) <= largeur:
            courante = essai
            continue
        if courante:
            lignes.append(courante)
        if fonte.getlength(mot) <= largeur:
            courante = mot
            continue
        morceaux = _couper(mot, largeur, fonte) if cesure else None
        if morceaux is None:
            return None
        lignes.extend(morceaux[:-1])
        courante = morceaux[-1]
    return lignes + [courante]


def ajuster_texte(texte: str, chemin: Path, largeur: float, hauteur: float, taille_max: int, interligne: float = 1.0):
    """Plus grande taille où le texte tient dans la zone. Renvoie (lignes, police, pas vertical)."""

    def chercher(cesure: bool):
        for taille in range(taille_max, 4, -1):
            fonte = police(chemin, taille)
            pas = taille * interligne
            lignes = _composer(texte, largeur, fonte, cesure)
            if lignes and len(lignes) * pas <= hauteur:
                return lignes, fonte, pas
        return None

    entier, coupe = chercher(False), chercher(True)
    if entier and (not coupe or entier[1].size >= 0.72 * coupe[1].size):
        return entier
    if coupe:
        return coupe
    raise ValueError(f"Texte impossible à placer : {texte!r}")


# --------------------------------------------------------------------------- flèches


def _tracer_fleche(image, x0, y0, cote, fleche: Fleche, position: float, style: str, couleur, epaisseur) -> np.ndarray:
    """Dessine la flèche au bord de la case d'arrivée et renvoie son rectangle exact."""
    taille = cote * 0.105
    if fleche.coudee:
        trace = [(0.0, position), (0.15, position), (0.15, min(position + 0.17, 0.83))]
    elif style == "triangle":
        trace = [(0.0, position), (0.0, position)]
    else:
        trace = [(0.0, position), (0.13, position)]
    points = np.array(trace) * cote
    direction = np.array([0.0, 1.0]) if fleche.coudee else np.array([1.0, 0.0])
    normale = direction[::-1]
    base = points[-1]
    tete = np.array([base + normale * taille * 0.62, base + direction * taille * 1.25, base - normale * taille * 0.62])
    if fleche.sortie == (1, 0):  # sortie par le bas : figure symétrique par rapport à la diagonale
        points, tete = points[:, ::-1], tete[:, ::-1]
    decalage = np.array([x0, y0])
    points, tete = points + decalage, tete + decalage

    def fixe(p):  # coordonnées sous-pixel d'OpenCV (4 bits de fraction)
        return np.round(p * 16).astype(np.int32)

    if len(trace) > 2 or style != "triangle":
        cv2.polylines(image, [fixe(points)], False, couleur, epaisseur, cv2.LINE_AA, 4)
    cv2.fillPoly(image, [fixe(tete)], couleur, cv2.LINE_AA, 4)
    tous = np.vstack([points, tete])
    marge = epaisseur / 2
    (gx, gy), (dx, dy) = tous.min(0) - marge, tous.max(0) + marge
    return rectangle(max(gx, x0), max(gy, y0), dx, dy)


# --------------------------------------------------------------------------- écriture


def _choisir_lettres(grille: Grille, alea: np.random.Generator) -> tuple[str, dict[Case, str]]:
    """Grille vide, remplie en partie (mot par mot, comme un vrai joueur) ou en totalité."""
    mode = str(alea.choice(["vide", "partielle", "complete"], p=[0.3, 0.45, 0.25]))
    if mode == "vide":
        return mode, {}
    mots = grille.mots
    if mode == "partielle":
        nombre = max(1, int(len(mots) * alea.uniform(0.1, 0.7)))
        mots = [mots[i] for i in alea.choice(len(mots), nombre, replace=False)]
    cases = sorted({case for mot in mots for case in mot.cases})
    return mode, {(l, c): grille.solution[l][c] for l, c in cases}


def _ecrire_lettres(image: np.ndarray, page: Page, polices: list[Path], alea: np.random.Generator) -> None:
    """Écrit les lettres en variant la pression, l'angle, la taille et la position."""
    fonte = polices[alea.integers(len(polices))]
    crayon = alea.random() < 0.3
    encres = [(28, 44, 130), (20, 34, 96), (24, 24, 30), (40, 60, 160), (150, 28, 36)]
    encre = np.array((72, 72, 76) if crayon else encres[alea.choice(5, p=[0.35, 0.2, 0.3, 0.1, 0.05])], float) / 255
    cote = page.cote
    # Hauteur réelle des capitales : les polices n'ont pas toutes la même échelle.
    reference = police(fonte, 100).getbbox("H")
    echelle = cote * alea.uniform(0.5, 0.64) / (reference[3] - reference[1]) * 100
    graisse = 1 if crayon else max(1, round(cote * alea.uniform(0.008, 0.022)))
    penchant = alea.normal(0, 4)
    for (l, c), lettre in page.lettres.items():
        f = police(fonte, max(8, round(echelle * alea.normal(1, 0.06))))
        cadre = Image.new("L", (cote * 2, cote * 2))
        ImageDraw.Draw(cadre).text((cote, cote), lettre, 255, font=f, anchor="mm", stroke_width=graisse)
        boite = cadre.getbbox()
        centre = np.array([(boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2])
        cible = cote * (1 + alea.normal([0.02, 0.03], 0.045))
        angle = np.deg2rad(penchant + alea.normal(0, 4))
        cisaille = alea.normal(0, 0.06)
        lineaire = np.array([[np.cos(angle), -np.sin(angle) + cisaille], [np.sin(angle), np.cos(angle)]])
        matrice = np.column_stack([lineaire, cible - lineaire @ centre])
        # Légère ondulation du trait : deux « E » écrits à la main ne sont jamais identiques.
        yy, xx = np.mgrid[0 : 2 * cote, 0 : 2 * cote].astype(np.float32)
        phase = alea.uniform(0, 2 * np.pi, 2)
        amplitude = cote * 0.018
        masque = cv2.warpAffine(np.asarray(cadre), matrice, (2 * cote, 2 * cote), flags=cv2.INTER_LINEAR)
        masque = cv2.remap(
            masque,
            xx + amplitude * np.sin(yy / cote * 5 + phase[0]).astype(np.float32),
            yy + amplitude * np.sin(xx / cote * 5 + phase[1]).astype(np.float32),
            cv2.INTER_LINEAR,
        ).astype(np.float32) / 255
        if crayon:
            grain = cv2.GaussianBlur(alea.random(masque.shape, dtype=np.float32), (0, 0), 0.6)
            pression = np.clip((grain - 0.5) * 1.5 + alea.uniform(0.6, 0.85), 0.2, 1)
        else:
            grain = cv2.resize(alea.random((6, 6), dtype=np.float32), masque.shape[::-1], interpolation=cv2.INTER_CUBIC)
            pression = np.clip(0.8 + 0.25 * grain, 0, 1)
        opacite = (masque * pression)[..., None]
        x = page.origine[0] + c * cote - cote // 2
        y = page.origine[1] + l * cote - cote // 2
        zone = image[y : y + 2 * cote, x : x + 2 * cote]
        opacite = opacite[: zone.shape[0], : zone.shape[1]]
        zone[:] = np.round(zone * (1 - opacite) + zone * encre * opacite).astype(np.uint8)


# --------------------------------------------------------------------------- page


def _paragraphes(dessin, zone, chemin, taille, alea, couleur) -> None:
    """Remplit une zone de colonnes de texte ordinaire, comme un article voisin."""
    x0, y0, x1, y1 = zone
    fonte = police(chemin, taille)
    nombre = max(1, round((x1 - x0) / (taille * 19)))
    gouttiere = taille * 1.6
    largeur = (x1 - x0 - gouttiere * (nombre - 1)) / nombre
    if largeur < taille * 5:
        return
    for k in range(nombre):
        x, y = x0 + k * (largeur + gouttiere), y0
        while y + taille * 1.3 < y1:
            texte = " ".join(PHRASES[i] for i in alea.integers(len(PHRASES), size=5))
            for ligne in _composer(texte, largeur, fonte, True) or []:
                if y + taille * 1.3 >= y1:
                    break
                dessin.text((x, y), ligne, couleur, font=fonte)
                y += taille * 1.3
            y += taille * 0.8


def _paysage(largeur: int, hauteur: int, alea: np.random.Generator) -> np.ndarray:
    """Illustration de magazine : un ciel et des collines dans la brume (RGB, 0 à 1)."""
    ciels = [((0.45, 0.65, 0.85), (0.92, 0.93, 0.90)), ((0.55, 0.50, 0.68), (0.98, 0.80, 0.62)), ((0.70, 0.77, 0.80), (0.93, 0.94, 0.93))]
    haut, bas = (np.array(c) for c in ciels[alea.integers(len(ciels))])
    y = np.linspace(0, 1, hauteur)[:, None, None]
    image = np.repeat(haut * (1 - y) + bas * y, largeur, 1)
    colline = np.array([(0.13, 0.27, 0.16), (0.16, 0.22, 0.30), (0.33, 0.25, 0.13)][alea.integers(3)])
    x = np.linspace(0, 1, largeur)
    plans = int(alea.integers(3, 6))
    for k in range(plans):
        crete = 0.4 + 0.5 * k / plans
        for frequence, amplitude in ((3, 0.07), (8, 0.025), (31, 0.006), (90, 0.003)):
            crete = crete + amplitude * np.sin(frequence * x * alea.uniform(0.7, 1.3) + alea.uniform(0, 2 * np.pi))
        brume = 0.75 * (1 - (k + 1) / plans)
        masque = np.clip((y[..., 0] - crete) * hauteur, 0, 1)[..., None]
        image = image * (1 - masque) + (colline * (1 - brume) + bas * brume) * masque
    return np.clip(image + alea.normal(0, 0.015, (hauteur, largeur, 1)), 0, 1)


def _papier(image: np.ndarray, journal: bool, alea: np.random.Generator) -> np.ndarray:
    """Ajoute le grain du papier et la transparence du verso."""
    h, w = image.shape[:2]
    verso = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[:, ::-1], (0, 0), 2.5).astype(np.float32) / 255
    verso = np.roll(verso, (int(alea.integers(20, 90)), int(alea.integers(20, 90))), (0, 1))
    fond = 1 - (0.10 if journal else 0.035) * alea.uniform(0.3, 1) * (1 - verso)
    grain = alea.standard_normal((h, w), dtype=np.float32)
    fibres = cv2.GaussianBlur(grain, (0, 0), 2.2, sigmaY=0.8) * 2 + cv2.GaussianBlur(grain, (0, 0), 0.7)
    taches = cv2.resize(alea.standard_normal((h // 60 + 2, w // 60 + 2), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    fond *= 1 + fibres * (0.022 if journal else 0.007) + taches * (0.008 if journal else 0.003)
    return np.clip(image * fond[..., None], 0, 255).astype(np.uint8)


def dessiner_page(grille: Grille, polices: dict[str, list[Path]], cote: int, alea: np.random.Generator) -> Page:
    """Dessine la page complète. Toutes les positions renvoyées sont en pixels de la page."""

    def tirer(liste):
        return liste[alea.integers(len(liste))]

    journal = alea.random() < 0.4
    papier = np.array(tirer([(226, 221, 208), (218, 214, 204), (231, 224, 206)] if journal else [(250, 249, 246), (246, 245, 240), (252, 252, 252)]))
    encre = tuple(int(v) for v in ([42, 41, 42] if journal else [22, 22, 24]))
    accent = tirer([(178, 34, 44), (24, 88, 150), (30, 120, 92), (206, 98, 20), (96, 52, 128), encre])
    fonds = [(214, 216, 218), (206, 224, 238), (250, 236, 190), (244, 214, 214), (212, 232, 212), (232, 222, 240), None]
    fond_def = tirer(fonds)
    trait = tirer([encre, encre, (90, 90, 94), accent])

    largeur_grille, hauteur_grille = grille.colonnes * cote, grille.lignes * cote
    marge = int(cote * alea.uniform(0.5, 1.1))
    entete = int(cote * alea.uniform(1.0, 1.9))
    largeur = largeur_grille + 2 * marge
    hauteur = max(int(largeur * alea.uniform(1.2, 1.36)), hauteur_grille + entete + int(1.2 * cote))
    double = alea.random() < 0.6
    a_droite = double and alea.random() < 0.5
    decalage = largeur if a_droite else 0
    image = np.empty((hauteur, largeur * (2 if double else 1), 3), np.uint8)
    image[:] = papier
    libre = hauteur - entete - hauteur_grille - cote
    haut = entete + (int(libre) if libre > 3 * cote and alea.random() < 0.3 else 0)
    x0, y0 = decalage + marge, haut

    # Cases et traits
    cv2.rectangle(image, (x0, y0), (x0 + largeur_grille, y0 + hauteur_grille), tuple(int(v) for v in np.minimum(papier + 4, 255)), -1)
    epaisseur = max(1, round(cote * alea.uniform(0.012, 0.028)))
    groupes = grille.mots_par_case()
    for (l, c), mots in groupes.items():
        x, y = x0 + c * cote, y0 + l * cote
        if fond_def:
            teinte = np.array(fond_def) * papier / 255
            cv2.rectangle(image, (x, y), (x + cote, y + cote), tuple(int(v) for v in teinte), -1)
        if len(mots) == 2:
            cv2.line(image, (x, y + cote // 2), (x + cote, y + cote // 2), trait, max(1, epaisseur - 1))
    for l in range(grille.lignes + 1):
        cv2.line(image, (x0, y0 + l * cote), (x0 + largeur_grille, y0 + l * cote), trait, epaisseur)
    for c in range(grille.colonnes + 1):
        cv2.line(image, (x0 + c * cote, y0), (x0 + c * cote, y0 + hauteur_grille), trait, epaisseur)
    cv2.rectangle(image, (x0, y0), (x0 + largeur_grille, y0 + hauteur_grille), trait, epaisseur + int(alea.integers(0, 3)))

    mode, lettres = _choisir_lettres(grille, alea)
    page = Page(image, cote, (x0, y0), None, not journal and alea.random() < 0.6, mode, lettres)
    if double:
        page.reliure = float(largeur)

    # Flèches
    style = tirer(["triangle", "trait"])
    couleur_fleche = tirer([encre, encre, accent])
    fleches: dict[int, np.ndarray] = {}
    for (l, c), mots in groupes.items():
        for k, mot in enumerate(mots):
            meme_sortie = [m for m in mots if m.fleche.sortie == mot.fleche.sortie]
            if mot.fleche.sortie == (0, 1):
                position = 0.5 if len(mots) == 1 else (0.25, 0.75)[k]
            else:
                position = 0.5 if len(meme_sortie) == 1 else (0.25, 0.7)[meme_sortie.index(mot)]
            dl, dc = mot.fleche.sortie
            fleches[id(mot)] = _tracer_fleche(
                image, x0 + (c + dc) * cote, y0 + (l + dl) * cote, cote, mot.fleche, position, style, couleur_fleche, max(1, round(cote * 0.02))
            )

    # Textes
    toile = Image.fromarray(image)
    dessin = ImageDraw.Draw(toile)
    fonte_def = tirer(polices["definition"])
    capitales = alea.random() < 0.45
    taille_max = round(cote * alea.uniform(0.17, 0.205))
    retrait = max(2, round(cote * 0.04))
    for (l, c), mots in groupes.items():
        for k, mot in enumerate(mots):
            texte = mot.definition.texte.upper() if capitales else mot.definition.texte
            haut_zone = y0 + l * cote + k * cote / 2
            hauteur_zone = cote / len(mots)
            lignes, fonte, pas = ajuster_texte(texte, fonte_def, cote - 2 * retrait, hauteur_zone - 1.4 * retrait, taille_max)
            milieu = x0 + (c + 0.5) * cote
            y = haut_zone + (hauteur_zone - pas * len(lignes)) / 2 + pas / 2
            boites = []
            for ligne in lignes:
                dessin.text((milieu, y), ligne, encre, font=fonte, anchor="mm")
                boites.append((ligne, rectangle(*dessin.textbbox((milieu, y), ligne, font=fonte, anchor="mm"))))
                y += pas
            page.zones.append(ZoneMot(mot, texte, boites, fleches[id(mot)]))

    titre = police(tirer(polices["titre"]), round(entete * alea.uniform(0.34, 0.48)))
    intitule = tirer(["Mots fléchés", "MOTS FLÉCHÉS", "Les mots fléchés", "FLÉCHÉS", "Grille fléchée"])
    base = y0 - entete * 0.42
    dessin.text((x0, base), intitule, accent, font=titre, anchor="lm")
    fonte_texte = tirer(polices["texte"])
    petit = max(9, round(cote * 0.2))
    details = tirer([f"Grille n° {alea.integers(1, 400)}", f"Force {alea.integers(1, 6)}", f"Niveau {alea.integers(1, 5)}"])
    dessin.text((x0 + largeur_grille, base), details, encre, font=police(fonte_texte, petit + 3), anchor="rm")
    bas = y0 + hauteur_grille + cote * 0.45
    _paragraphes(dessin, (x0, bas, x0 + largeur_grille, hauteur - cote * 0.8), fonte_texte, petit, alea, encre)
    if haut > entete + cote * 2:
        _paragraphes(dessin, (x0, marge, x0 + largeur_grille, y0 - entete), fonte_texte, petit, alea, encre)
    numero = int(alea.integers(4, 60)) * 2 + int(a_droite)
    dessin.text((x0 + largeur_grille / 2, hauteur - cote * 0.4), str(numero), encre, font=police(fonte_texte, petit), anchor="mm")
    if double:
        voisin = 0 if a_droite else largeur
        dessin.text((voisin + marge, marge + cote * 0.4), tirer(["Au fil des saisons", "Carnet de voyage", "Côté cuisine", "Vie pratique"]), accent, font=titre, anchor="lm")
        haut_texte = marge + cote * 1.2
        if alea.random() < 0.6:  # une illustration dans la page voisine
            bas_photo = haut_texte + largeur * alea.uniform(0.35, 0.6)
            photo = _paysage(largeur - 2 * marge, int(bas_photo - haut_texte), alea) * papier
            toile.paste(Image.fromarray(photo.astype(np.uint8)), (voisin + marge, int(haut_texte)))
            haut_texte = bas_photo + cote * 0.3
        _paragraphes(dessin, (voisin + marge, haut_texte, voisin + largeur - marge, hauteur - cote * 0.8), fonte_texte, petit, alea, encre)

    image = _papier(np.array(toile), journal, alea)
    if lettres:
        _ecrire_lettres(image, page, polices["manuscrite"], alea)
    page.image = image
    return page
