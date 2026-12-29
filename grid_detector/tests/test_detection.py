"""Detection on images whose content is known."""

import json

import cv2
import numpy as np
import pytest

from grid_detector.arrows import find_words
from grid_detector.cli import main
from grid_detector.detector import detect, to_json
from grid_detector.evaluate import compare, summarize
from grid_detector.locate import CELL_SIZE, GridNotFound


def test_photo_is_entirely_recognised(photo):
    jpeg, truth = photo
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    result = compare(to_json(detect(image), image, "photo.jpg"), truth)
    assert result["perfect"]
    assert result["corner_error"] < 0.03


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_cropped_screenshot_is_entirely_recognised(make_page, seed):
    grid, page = make_page(10, 8, 80, seed)
    x, y = page.origin
    image = page.image[y - 3 : y + 803, x - 3 : x + 643, ::-1].copy()
    found = detect(image)
    expected = [
        ["clue" if letter is None else "letter" if (r, c) in page.letters else "empty" for c, letter in enumerate(line)]
        for r, line in enumerate(grid.solution)
    ]
    assert found.types == expected
    assert {(a.clue_cell, a.type, tuple(a.cells)) for a in found.arrows} == {
        (w.clue_cell, w.arrow.value, w.cells) for w in grid.words
    }


def _text_image():
    image = np.full((900, 700, 3), 240, np.uint8)
    for i in range(27):
        cv2.putText(image, "Le marche du village reprend", (30, 60 + i * 30), 0, 0.8, (20, 20, 20), 2)
    return image


@pytest.mark.parametrize(
    "image",
    [
        np.full((900, 700, 3), 240, np.uint8),
        np.random.default_rng(0).integers(0, 255, (900, 700, 3), dtype=np.uint8),
        _text_image(),
        np.zeros((20, 20, 3), np.uint8),
    ],
    ids=["blank", "noise", "text", "tiny"],
)
def test_image_without_grid_is_rejected(image):
    with pytest.raises(GridNotFound):
        detect(image)


def test_find_words_ignores_single_cells():
    types = [["clue", "empty", "letter"], ["empty", "clue", "empty"]]
    assert find_words(types) == [([(0, 1), (0, 2)], "right"), ([(0, 2), (1, 2)], "down")]


def test_missed_grid_counts_as_wrong(photo):
    _, truth = photo
    summary = summarize([compare(None, truth)])
    assert summary["right_dimensions"] == 0 and summary["perfect_grids"] == 0
    assert all(cell["recall"] == 0 for cell in summary["cells"].values() if cell["recall"] is not None)


def test_command_writes_its_files(photo, tmp_path):
    jpeg, truth = photo
    source = tmp_path / "été.jpg"
    source.write_bytes(jpeg)
    main([str(source), "--output", str(tmp_path / "out"), "--cells"])
    folder = tmp_path / "out" / "été"
    result = json.loads((folder / "grid.json").read_text(encoding="utf-8"))
    assert result["grid"]["rows"] == 11 and result["grid"]["cols"] == 9
    assert all(cell["letter"] is None for cell in result["cells"])
    assert (folder / "overlay.jpg").exists()
    cells = list((folder / "cells").glob("*.png"))
    assert len(cells) == 99
    assert cv2.imdecode(np.frombuffer(cells[0].read_bytes(), np.uint8), 1).shape == (CELL_SIZE, CELL_SIZE, 3)


@pytest.mark.parametrize("content", [b"not an image", None])
def test_command_explains_unreadable_files(tmp_path, content):
    source = tmp_path / "broken.jpg"
    if content is not None:
        source.write_bytes(content)
    with pytest.raises(SystemExit, match="unreadable image"):
        main([str(source), "--output", str(tmp_path / "out")])
