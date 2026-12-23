"""Alignment between the pixels of the photos and the annotations."""

import random

import cv2
import numpy as np
import pytest

from grid_generator.grid import Arrow, generate_grid
from grid_generator.photo import take_photo
from grid_generator.render import _draw_arrow, draw_page, fit_text, rectangle


@pytest.mark.parametrize("seed", range(6))
def test_markers_are_found_at_the_annotated_position(seed):
    """Photograph black disks and compare their measured center with their projected position."""
    page = np.full((1300, 1000, 3), 245, np.uint8)
    markers = np.array([[x, y] for x in range(150, 901, 150) for y in range(150, 1151, 200)], float)
    for x, y in markers:
        # -0.5: OpenCV puts the center of pixel i at i, our coordinates at i + 0.5.
        cv2.circle(page, (round((x - 0.5) * 16), round((y - 0.5) * 16)), 14 * 16, (0, 0, 0), -1, cv2.LINE_AA, 4)
    area = rectangle(100, 100, 950, 1200)
    spine = 1000.0 if seed % 2 else None
    jpeg, camera = take_photo(page, spine, False, area, (900, 1200), np.random.default_rng(seed))
    photo = 255 - cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE).astype(float)
    errors = []
    for u, v in camera.project(markers):
        x0, y0 = int(u) - 20, int(v) - 20
        window = photo[y0 : y0 + 41, x0 : x0 + 41]
        weights = np.clip(window - (window.min() + window.max()) / 2, 0, None)
        yy, xx = np.mgrid[0:41, 0:41]
        measured = np.array([(xx * weights).sum(), (yy * weights).sum()]) / weights.sum() + [x0 + 0.5, y0 + 0.5]
        errors.append(np.hypot(*(measured - [u, v])))
    assert np.median(errors) < 0.8
    assert max(errors) < 2.0


@pytest.mark.parametrize("seed", range(8))
def test_project_and_unproject_are_inverse(seed):
    page = np.full((650, 500, 3), 240, np.uint8)
    _, camera = take_photo(page, 500.0, False, rectangle(50, 50, 450, 600), (300, 400), np.random.default_rng(seed))
    points = np.random.default_rng(seed).uniform([50, 50], [450, 600], (200, 2))
    u, v = camera.project(points).T
    x, y, _ = camera.unproject(u, v)
    assert np.abs(np.column_stack([x, y]) * camera.scale - points).max() < 0.05


@pytest.mark.parametrize("arrow", Arrow)
@pytest.mark.parametrize("style", ["line", "triangle"])
@pytest.mark.parametrize("position", [0.25, 0.5, 0.75])
def test_arrow_box_is_tight(arrow, style, position):
    image = np.full((200, 200, 3), 255, np.uint8)
    box = _draw_arrow(image, 50, 50, 100, arrow, position, style, (0, 0, 0), 2)
    y, x = np.nonzero(image[..., 0] < 128)
    seen = np.array([max(x.min(), 50), max(y.min(), 50), x.max() + 1, y.max() + 1])
    assert np.abs(seen - [*box[0], *box[2]]).max() <= 2.5


def test_texts_stay_inside_their_cell(lexicon, fonts):
    grid = generate_grid(11, 9, lexicon, random.Random(3))
    page = draw_page(grid, fonts, 110, np.random.default_rng(3))
    assert len(page.areas) == len(grid.words)
    for area in page.areas:
        cell = page.cell(*area.word.clue_cell)
        for _, box in area.lines:
            assert (box[0] >= cell[0] - 1).all() and (box[2] <= cell[2] + 1).all()


def test_french_accents_are_kept(fonts):
    lines, _, _ = fit_text("Œuvre d'été à Nîmes", fonts["clue"][0], 100, 100, 20)
    assert " ".join(lines) == "Œuvre d'été à Nîmes"
