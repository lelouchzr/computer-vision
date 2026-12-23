"""Alignement entre les pixels des photos et les annotations."""

import random

import cv2
import numpy as np
import pytest

from motsfleches.grille import Fleche, generer_grille
from motsfleches.photo import photographier
from motsfleches.rendu import _tracer_fleche, ajuster_texte, dessiner_page, rectangle


@pytest.mark.parametrize("graine", range(6))
def test_reperes_retrouves_a_la_position_annotee(graine):
    """Photographie des disques noirs et compare leur centre mesuré à leur position projetée."""
    page = np.full((1300, 1000, 3), 245, np.uint8)
    reperes = np.array([[x, y] for x in range(150, 901, 150) for y in range(150, 1151, 200)], float)
    for x, y in reperes:
        # -0.5 : OpenCV place le centre du pixel i en i, nos coordonnées en i + 0.5.
        cv2.circle(page, (round((x - 0.5) * 16), round((y - 0.5) * 16)), 14 * 16, (0, 0, 0), -1, cv2.LINE_AA, 4)
    zone = rectangle(100, 100, 950, 1200)
    reliure = 1000.0 if graine % 2 else None
    jpeg, appareil = photographier(page, reliure, False, zone, (900, 1200), np.random.default_rng(graine))
    photo = 255 - cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE).astype(float)
    ecarts = []
    for repere, (u, v) in zip(reperes, appareil.projeter(reperes)):
        x0, y0 = int(u) - 20, int(v) - 20
        zone_repere = photo[y0 : y0 + 41, x0 : x0 + 41]
        poids = np.clip(zone_repere - (zone_repere.min() + zone_repere.max()) / 2, 0, None)
        yy, xx = np.mgrid[0:41, 0:41]
        mesure = np.array([(xx * poids).sum(), (yy * poids).sum()]) / poids.sum() + [x0 + 0.5, y0 + 0.5]
        ecarts.append(np.hypot(*(mesure - [u, v])))
    assert np.median(ecarts) < 0.8
    assert max(ecarts) < 2.0


@pytest.mark.parametrize("graine", range(8))
def test_projection_et_antecedent_sont_reciproques(graine):
    page = np.full((650, 500, 3), 240, np.uint8)
    _, appareil = photographier(page, 500.0, False, rectangle(50, 50, 450, 600), (300, 400), np.random.default_rng(graine))
    points = np.random.default_rng(graine).uniform([50, 50], [450, 600], (200, 2))
    u, v = appareil.projeter(points).T
    x, y, _ = appareil.antecedent(u, v)
    assert np.abs(np.column_stack([x, y]) * appareil.echelle - points).max() < 0.05


@pytest.mark.parametrize("fleche", Fleche)
@pytest.mark.parametrize("style", ["trait", "triangle"])
@pytest.mark.parametrize("position", [0.25, 0.5, 0.75])
def test_boite_de_fleche_ajustee(fleche, style, position):
    image = np.full((200, 200, 3), 255, np.uint8)
    boite = _tracer_fleche(image, 50, 50, 100, fleche, position, style, (0, 0, 0), 2)
    y, x = np.nonzero(image[..., 0] < 128)
    vue = np.array([max(x.min(), 50), max(y.min(), 50), x.max() + 1, y.max() + 1])
    assert np.abs(vue - [*boite[0], *boite[2]]).max() <= 2.5


def test_textes_dans_leur_case(lexique, polices):
    grille = generer_grille(11, 9, lexique, random.Random(3))
    page = dessiner_page(grille, polices, 110, np.random.default_rng(3))
    assert len(page.zones) == len(grille.mots)
    for zone in page.zones:
        case = page.case(*zone.mot.case_definition)
        for _, boite in zone.lignes:
            assert (boite[0] >= case[0] - 1).all() and (boite[2] <= case[2] + 1).all()


def test_texte_accentue_conserve(polices):
    lignes, _, _ = ajuster_texte("Œuvre d'été à Nîmes", polices["definition"][0], 100, 100, 20)
    assert " ".join(lignes) == "Œuvre d'été à Nîmes"
