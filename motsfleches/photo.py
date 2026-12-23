"""Simulation de la prise de vue : géométrie de l'appareil, décor, lumière et capteur."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# Unité de longueur du monde : la hauteur de la page (environ 28 cm). z monte vers l'appareil.


@dataclass
class Relief:
    """Hauteur de la feuille au-dessus de la table."""

    reliure: float | None
    bombe: float
    largeur_bombe: float
    onde: float
    phase: float
    direction: float

    def hauteur(self, x, y):
        k = np.cos(self.direction) * x + np.sin(self.direction) * y
        z = self.onde * (1 + np.sin(5 * k + self.phase))
        if self.reliure is not None:  # la page se soulève près du pli central
            d = np.abs(x - self.reliure) / self.largeur_bombe
            z = z + self.bombe * d * np.exp(1 - d)
        return z

    def pentes(self, x, y, pas: float = 1e-3):
        return (
            (self.hauteur(x + pas, y) - self.hauteur(x - pas, y)) / (2 * pas),
            (self.hauteur(x, y + pas) - self.hauteur(x, y - pas)) / (2 * pas),
        )


@dataclass
class Appareil:
    """Passage exact page → photo (annotations) et photo → page (image)."""

    echelle: float  # pixels de page par unité
    relief: Relief
    position: np.ndarray
    droite: np.ndarray
    bas: np.ndarray
    avant: np.ndarray
    distorsion: float
    focale: float = 1.0
    centre: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def projeter(self, points: np.ndarray) -> np.ndarray:
        """Pixels de la page → pixels de la photo."""
        p = np.asarray(points, np.float64) / self.echelle
        monde = np.stack([p[..., 0], p[..., 1], self.relief.hauteur(p[..., 0], p[..., 1])], -1)
        return self.projeter_monde(monde)

    def projeter_monde(self, monde: np.ndarray) -> np.ndarray:
        v = monde - self.position
        plan = np.stack([v @ self.droite, v @ self.bas], -1) / (v @ self.avant)[..., None]
        r2 = (plan**2).sum(-1, keepdims=True)
        return plan * (1 + self.distorsion * r2) * self.focale + self.centre

    def rayons(self, u: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
        dx, dy = (u - self.centre[0]) / self.focale, (v - self.centre[1]) / self.focale
        x, y = dx, dy
        for _ in range(8):
            facteur = 1 + self.distorsion * (x * x + y * y)
            x, y = dx / facteur, dy / facteur
        return [x * self.droite[i] + y * self.bas[i] + self.avant[i] for i in range(3)]

    def antecedent(self, u: np.ndarray, v: np.ndarray, sur_page: bool = True):
        """Pixels de la photo → position (x, y) et profondeur, sur la page ou sur la table."""
        rx, ry, rz = self.rayons(u, v)
        px, py, pz = self.position
        t = -pz / rz
        if sur_page:
            for _ in range(14):
                t = (self.relief.hauteur(px + t * rx, py + t * ry) - pz) / rz
        return px + t * rx, py + t * ry, t


def placer_appareil(taille_page, reliure, zone: np.ndarray, sortie: tuple[int, int], alea: np.random.Generator) -> Appareil:
    """Choisit un point de vue de photographe amateur qui garde toute la `zone` dans le cadre."""
    largeur_page, hauteur_page = taille_page
    echelle = float(hauteur_page)
    relief = Relief(
        None if reliure is None else reliure / echelle,
        alea.uniform(0.015, 0.05),
        alea.uniform(0.09, 0.2),
        alea.uniform(0.0, 0.007),
        alea.uniform(0, 2 * np.pi),
        alea.uniform(0, np.pi),
    )
    cible = np.append(zone.mean(0) / echelle, 0.0)
    inclinaison = np.deg2rad(min(abs(alea.normal(0, 14)), 32))
    # Le photographe se tient le plus souvent du côté du bas de la page.
    azimut = np.deg2rad(alea.normal(90, 50))
    distance = alea.uniform(1.25, 2.2)
    position = cible + distance * np.array([np.sin(inclinaison) * np.cos(azimut), np.sin(inclinaison) * np.sin(azimut), np.cos(inclinaison)])
    avant = (cible - position) / distance
    bas = np.array([0.0, 1.0, 0.0]) - avant[1] * avant
    bas /= np.linalg.norm(bas)
    droite = np.array([1.0, 0.0, 0.0]) - avant[0] * avant
    droite -= (droite @ bas) * bas
    droite /= np.linalg.norm(droite)
    roulis = np.deg2rad(alea.normal(0, 3.5) if alea.random() < 0.8 else alea.uniform(-18, 18))
    droite, bas = np.cos(roulis) * droite + np.sin(roulis) * bas, np.cos(roulis) * bas - np.sin(roulis) * droite

    appareil = Appareil(echelle, relief, position, droite, bas, avant, alea.uniform(-0.05, 0.03))
    contour = appareil.projeter(densifier(zone, 40))
    minimum, maximum = contour.min(0), contour.max(0)
    dimensions = np.array(sortie, float)
    occupation = alea.uniform(0.74, 0.96)
    appareil.focale = float((occupation * dimensions / (maximum - minimum)).min())
    jeu = dimensions - appareil.focale * (maximum - minimum)
    appareil.centre = jeu * alea.uniform(0.3, 0.7, 2) - appareil.focale * minimum
    return appareil


def densifier(polygone: np.ndarray, pas: int = 8) -> np.ndarray:
    """Ajoute des points sur les côtés : après déformation, ils ne sont plus droits."""
    t = np.linspace(0, 1, pas, endpoint=False)[:, None]
    return np.vstack([a + (b - a) * t for a, b in zip(polygone, np.roll(polygone, -1, 0))])


# --------------------------------------------------------------------------- décor


def _bruit(alea, forme, cellules) -> np.ndarray:
    grille = alea.standard_normal((max(2, int(cellules[0])), max(2, int(cellules[1]))), dtype=np.float32)
    return cv2.resize(grille, forme[::-1], interpolation=cv2.INTER_CUBIC)


def texture_table(alea: np.random.Generator, n: int = 2000) -> np.ndarray:
    """Texture carrée (RGB linéaire approché, 0 à 1) couvrant deux hauteurs de page."""
    genre = alea.choice(["bois", "bois", "tissu", "uni", "pierre"])
    if genre == "bois":
        clair, sombre = [((0.72, 0.53, 0.34), (0.50, 0.33, 0.19)), ((0.45, 0.29, 0.18), (0.24, 0.14, 0.09)), ((0.80, 0.70, 0.56), (0.63, 0.51, 0.38))][alea.integers(3)]
        largeur = int(alea.integers(260, 620))
        y, x = np.mgrid[0:n, 0:n].astype(np.float32)
        image = np.empty((n, n, 3), np.float32)
        for debut in range(0, n, largeur):
            fin = min(debut + largeur, n)
            forme = (n, fin - debut)
            veine = _bruit(alea, forme, (5, 4)) * 1.5
            motif = np.sin(x[:, debut:fin] * alea.uniform(0.03, 0.07) + veine * 4 + y[:, debut:fin] * 0.002)
            fibres = _bruit(alea, forme, (18, forme[1] / 3)) * 0.22 + _bruit(alea, forme, (70, forme[1] / 2)) * 0.12
            melange = np.clip(0.5 + 0.2 * motif + fibres + alea.normal(0, 0.1), 0, 1)[..., None]
            image[:, debut:fin] = np.array(sombre) * (1 - melange) + np.array(clair) * melange
            image[:, debut : debut + 3] *= 0.45
        if alea.random() < 0.5:
            image = image.transpose(1, 0, 2).copy()
    elif genre == "tissu":
        base = np.array([(0.80, 0.78, 0.72), (0.32, 0.38, 0.48), (0.62, 0.30, 0.28), (0.45, 0.50, 0.42)][alea.integers(4)])
        i = np.arange(n, dtype=np.float32)
        periode = alea.uniform(6, 10)
        trame = 0.5 + 0.25 * np.sin(2 * np.pi * i / periode)[None] * np.sign(np.sin(np.pi * i / periode))[:, None] + 0.25 * np.sin(2 * np.pi * i / periode)[:, None]
        relief = 0.84 + 0.24 * trame + 0.05 * _bruit(alea, (n, n), (n / 3, n / 3)) + 0.05 * _bruit(alea, (n, n), (6, 6))
        image = (base * relief[..., None]).astype(np.float32)
    elif genre == "uni":
        base = np.array([(0.90, 0.89, 0.87), (0.24, 0.24, 0.26), (0.58, 0.57, 0.55)][alea.integers(3)])
        relief = 1 + 0.015 * _bruit(alea, (n, n), (n / 2, n / 2)) + 0.03 * _bruit(alea, (n, n), (5, 5))
        image = (base * relief[..., None]).astype(np.float32)
    else:
        base = np.array([(0.80, 0.79, 0.77), (0.36, 0.35, 0.35), (0.70, 0.62, 0.54)][alea.integers(3)])
        grains = sum(_bruit(alea, (n, n), (k, k)) * p for k, p in ((8, 0.05), (60, 0.03), (500, 0.025), (1000, 0.025)))
        image = (base * (1 + grains)[..., None]).astype(np.float32)
    return np.clip(image, 0, 1) ** 2.2


def _distance_rectangle(x, y, x0, y0, x1, y1):
    """Distance signée à un rectangle (négative à l'intérieur)."""
    dx = np.maximum(x0 - x, x - x1)
    dy = np.maximum(y0 - y, y - y1)
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)


def _lisse(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _poser_stylo(image, x, y, appareil: Appareil, zone, sortie, lumiere, alea) -> None:
    """Pose un stylo sur la page ou la table, sans jamais recouvrir la grille."""
    longueur, rayon = 0.5, alea.uniform(0.0125, 0.0165)
    gx0, gy0 = zone.min(0) / appareil.echelle
    gx1, gy1 = zone.max(0) / appareil.echelle
    largeur, hauteur = sortie
    for _ in range(80):
        milieu = np.array([alea.uniform(gx0 - 0.35, gx1 + 0.35), alea.uniform(gy0 - 0.35, gy1 + 0.35)])
        angle = alea.uniform(0, 2 * np.pi)
        axe = np.array([np.cos(angle), np.sin(angle)])
        points = milieu + np.linspace(-0.5, 0.5, 40)[:, None] * longueur * axe
        ecart = _distance_rectangle(points[:, 0], points[:, 1], gx0, gy0, gx1, gy1).min()
        vus = appareil.projeter_monde(np.column_stack([points, np.zeros(40)]))
        dedans = ((vus > 0) & (vus < [largeur, hauteur])).all(1).mean()
        if ecart > rayon * 3.5 and dedans > 0.45:
            break
    else:
        return
    pointe = milieu - axe * longueur / 2
    normale = np.array([-axe[1], axe[0]])
    pixel = np.linalg.norm(appareil.position) / appareil.focale

    def silhouette(dx, dy, flou):
        s = ((x - pointe[0] - dx) * axe[0] + (y - pointe[1] - dy) * axe[1]) / longueur
        t = (x - pointe[0] - dx) * normale[0] + (y - pointe[1] - dy) * normale[1]
        r = rayon * np.interp(s, [0, 0.015, 0.075, 0.11, 0.97, 1], [0.12, 0.2, 0.8, 1, 1, 0.75])
        bord = np.minimum(r - np.abs(t), np.minimum(s, 1 - s) * longueur)
        return s, t / r, _lisse(bord / flou + 0.5)

    ombre = silhouette(-lumiere[0] * rayon * 1.2, -lumiere[1] * rayon * 1.2, rayon * 1.6)[2]
    image *= (1 - 0.55 * ombre)[..., None]
    s, t, opacite = silhouette(0, 0, pixel * 1.5)
    corps = np.array([(0.03, 0.08, 0.35), (0.02, 0.02, 0.025), (0.55, 0.03, 0.04), (0.75, 0.75, 0.76), (0.8, 0.45, 0.03)][alea.integers(5)])
    metal = np.array([0.55, 0.55, 0.57])
    couleur = np.where((s < 0.075)[..., None], metal, corps)
    couleur = np.where(((s > 0.62) & (s < 0.635))[..., None], metal, couleur)
    creux = np.clip(1 - t * t, 0, 1)
    volume = 0.3 + 0.7 * np.sqrt(creux)
    reflet = np.exp(-(((t + 0.35) / 0.13) ** 2)) * 0.45
    couleur = couleur * volume[..., None] + reflet[..., None]
    image[:] = image * (1 - opacite[..., None]) + couleur * opacite[..., None]


# --------------------------------------------------------------------------- prise de vue


PAS_GEOMETRIE = 4  # la géométrie varie lentement : on la calcule un pixel sur quatre


def _agrandir(carte: np.ndarray, sortie: tuple[int, int]) -> np.ndarray:
    """Interpole une carte calculée tous les PAS_GEOMETRIE pixels."""
    v, u = np.mgrid[0 : sortie[1], 0 : sortie[0]].astype(np.float32) / PAS_GEOMETRIE
    return cv2.remap(carte.astype(np.float32), u, v, cv2.INTER_LINEAR)


def photographier(page: np.ndarray, reliure, brillant: bool, zone: np.ndarray, sortie: tuple[int, int], alea: np.random.Generator):
    """Photographie la page. Renvoie l'image JPEG encodée et l'appareil, qui sert aussi aux annotations."""
    hauteur_page, largeur_page = page.shape[:2]
    appareil = placer_appareil((largeur_page, hauteur_page), reliure, zone, sortie, alea)
    largeur, hauteur = sortie
    v, u = np.mgrid[0 : hauteur + PAS_GEOMETRIE : PAS_GEOMETRIE, 0 : largeur + PAS_GEOMETRIE : PAS_GEOMETRIE].astype(np.float64)
    e = appareil.echelle
    lx, ly = largeur_page / e, hauteur_page / e

    # Sources de lumière (direction vers la lampe ou la fenêtre)
    angle, elevation = alea.uniform(0, 2 * np.pi), np.deg2rad(alea.uniform(35, 70))
    lumiere = np.array([np.cos(angle) * np.cos(elevation), np.sin(angle) * np.cos(elevation), np.sin(elevation)])

    # Table, tranche et ombre portée de la page
    tx, ty, _ = (_agrandir(a, sortie) for a in appareil.antecedent(u, v, sur_page=False))
    texture = texture_table(alea)
    densite = texture.shape[0] / 2.0
    ox, oy = map(float, alea.uniform(0, 2, 2))
    image = cv2.remap(texture.astype(np.float32), (tx + ox) * densite, (ty + oy) * densite, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    bord = _distance_rectangle(tx + lumiere[0] * 0.02, ty + lumiere[1] * 0.02, 0, 0, lx, ly)
    image *= (1 - 0.65 * np.exp(-np.maximum(bord, 0) / 0.022))[..., None]
    if reliure is not None:  # épaisseur des autres pages du magazine
        epaisseur = alea.uniform(0.004, 0.013)
        tranche = _distance_rectangle(tx, ty, 0, 0, lx, ly)
        dessus = _lisse((epaisseur - tranche) * appareil.focale / 3)
        stries = 0.5 + 0.12 * np.sin(tranche * 2600)
        image = image * (1 - dessus[..., None]) + stries[..., None] * dessus[..., None]

    # Page, avec anticrénelage de son contour
    gx, gy, gz = appareil.antecedent(u, v)
    px, py, profondeur = (_agrandir(a, sortie) for a in (gx, gy, gz))
    lineaire = (page.astype(np.float32) / 255) ** 2.2
    # Le centre du pixel i d'OpenCV est en i, alors que nos coordonnées mesurent des bords.
    feuille = cv2.remap(lineaire, px * e - 0.5, py * e - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pente_x, pente_y = appareil.relief.pentes(gx, gy)
    normale = np.sqrt(1 + pente_x**2 + pente_y**2)
    ombrage = (-pente_x * lumiere[0] - pente_y * lumiere[1] + lumiere[2]) / normale / lumiere[2]
    ombrage = _agrandir(np.clip(1 + 0.75 * (ombrage - 1), 0.25, 1.5), sortie)
    if reliure is not None:
        ombrage *= 1 - 0.5 * np.exp(-np.abs(px - reliure / e) / 0.018)
    feuille *= ombrage[..., None].astype(np.float32)
    couverture = _lisse(0.5 - _distance_rectangle(px, py, 0, 0, lx, ly) * appareil.focale / 2.5)[..., None]
    image = image * (1 - couverture) + feuille * couverture

    if alea.random() < 0.4:
        _poser_stylo(image, tx, ty, appareil, zone, sortie, lumiere, alea)

    image = _eclairer(image, tx, ty, zone / e, brillant, lumiere, alea)
    image = _optique(image, profondeur, alea)
    return _capteur(image, alea), appareil


def _eclairer(image, x, y, zone, brillant, lumiere, alea):
    """Éclairage inégal, ombre du photographe, rayon de soleil et reflet du papier glacé."""
    centre = zone.mean(0)
    pente = alea.uniform(0.05, 0.45)
    niveau = np.exp(pente * ((x - centre[0]) * lumiere[0] + (y - centre[1]) * lumiere[1]) / np.hypot(*lumiere[:2]))
    if alea.random() < 0.5:  # ombre du téléphone, de la main ou de la tête
        a = alea.uniform(0, 2 * np.pi)
        cote = np.array([np.cos(a), np.sin(a)])
        milieu = centre + cote * alea.uniform(0.35, 0.75)
        b = alea.normal(0, 0.5) + a
        rx = (x - milieu[0]) * np.cos(b) + (y - milieu[1]) * np.sin(b)
        ry = -(x - milieu[0]) * np.sin(b) + (y - milieu[1]) * np.cos(b)
        ex, ey, coin = alea.uniform(0.15, 0.4), alea.uniform(0.2, 0.5), 0.1
        distance = _distance_rectangle(rx, ry, -ex, -ey, ex, ey) - coin
        penombre = alea.uniform(0.04, 0.25)
        niveau = niveau * (1 - alea.uniform(0.2, 0.55) * _lisse(0.5 - distance / penombre))
    if alea.random() < 0.15:  # soleil à travers une fenêtre
        a = alea.uniform(0, np.pi)
        r = (x - centre[0]) * np.cos(a) + (y - centre[1]) * np.sin(a) + alea.uniform(-0.3, 0.3)
        bande = _lisse((alea.uniform(0.12, 0.3) - np.abs(r)) / 0.05 + 0.5)
        niveau = niveau * (0.72 + 0.5 * bande)
    image = image * niveau[..., None]
    if brillant and alea.random() < 0.55:
        p = centre + alea.uniform(-0.45, 0.45, 2)
        a, l1, l2 = alea.uniform(0, np.pi), alea.uniform(0.12, 0.35), alea.uniform(0.05, 0.14)
        rx = (x - p[0]) * np.cos(a) + (y - p[1]) * np.sin(a)
        ry = -(x - p[0]) * np.sin(a) + (y - p[1]) * np.cos(a)
        image = image + (alea.uniform(0.08, 0.3) * np.exp(-((rx / l1) ** 2) - (ry / l2) ** 2))[..., None]
    return image.astype(np.float32)


def _optique(image, profondeur, alea):
    """Profondeur de champ, léger bougé et assombrissement des coins."""
    h, w = image.shape[:2]
    unite = max(h, w) / 2000
    nettete = float(np.quantile(profondeur, alea.uniform(0.35, 0.65)))
    flou = np.abs(profondeur - nettete) * alea.uniform(1.0, 5.0) * unite + alea.uniform(0.45, 1.0) * unite
    if alea.random() < 0.12:  # mise au point un peu ratée
        flou = flou + alea.uniform(0.4, 0.8) * unite
    niveaux = [0.45 * unite, 1.2 * unite, 2.6 * unite, 5.0 * unite]
    versions = [cv2.GaussianBlur(image, (0, 0), max(s, 0.3)) for s in niveaux]
    flou = np.clip(flou, niveaux[0], niveaux[-1]).astype(np.float32)
    resultat = np.zeros_like(image)
    for k in range(len(niveaux)):
        poids = np.interp(flou, niveaux, np.eye(len(niveaux))[k]).astype(np.float32)
        resultat += versions[k] * poids[..., None]
    if alea.random() < 0.25:
        longueur = alea.uniform(2, 4) * unite
        n = int(np.ceil(longueur)) | 1
        n = max(n, 3)
        noyau = np.zeros((n, n), np.float32)
        a, c = alea.uniform(0, np.pi), (n - 1) / 2
        for t in np.linspace(-longueur / 2, longueur / 2, 40):
            noyau[int(round(np.clip(c + t * np.sin(a), 0, n - 1))), int(round(np.clip(c + t * np.cos(a), 0, n - 1)))] += 1
        resultat = cv2.filter2D(resultat, -1, noyau / noyau.sum(), borderType=cv2.BORDER_REFLECT_101)
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((u - w / 2) ** 2 + (v - h / 2) ** 2) / (w * w + h * h) * 4
    return resultat * (1 - alea.uniform(0.05, 0.3) * r2)[..., None]


def _capteur(image, alea) -> bytes:
    """Balance des blancs, exposition, bruit, traitement du téléphone et compression JPEG."""
    h, w = image.shape[:2]
    chaleur = alea.uniform(-1, 1)
    gains = np.array([1 + 0.09 * chaleur, 1.0, 1 - 0.17 * chaleur], np.float32)
    # Exposition automatique : le téléphone vise une luminosité moyenne.
    blanc = float(np.quantile(image[::8, ::8].mean(-1), 0.9))
    image = image * gains * (alea.uniform(0.55, 0.88) / max(blanc, 0.05))
    grain = 10 ** alea.uniform(-4.0, -2.7)
    bruit = alea.standard_normal((h, w, 3), dtype=np.float32)
    bruit = 0.6 * bruit + 0.9 * cv2.GaussianBlur(bruit, (0, 0), 0.8)
    couleur = cv2.resize(alea.standard_normal((h // 4 + 1, w // 4 + 1, 3), dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    image = image + (bruit + 0.35 * couleur) * np.sqrt(np.maximum(image, 0) * grain + grain * 0.02)
    image = np.clip(image, 0, None)
    image = np.where(image > 0.8, 0.8 + 0.2 * np.tanh((image - 0.8) / 0.2), image)  # hautes lumières douces
    image = np.clip(image, 0, 1) ** (1 / 2.2)
    contraste = alea.uniform(0, 0.35)
    image = image * (1 - contraste) + _lisse(image) * contraste
    image = image + alea.uniform(0.2, 0.8) * (image - cv2.GaussianBlur(image, (0, 0), 1.6))
    huit_bits = np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)
    qualite = int(alea.integers(62, 96))
    reussi, donnees = cv2.imencode(".jpg", huit_bits[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, qualite])
    if not reussi:
        raise RuntimeError("Encodage JPEG impossible.")
    return donnees.tobytes()
