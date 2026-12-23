import random

import pytest

from grid_generator.grid import Arrow, Word, find_runs, generate_grid, validate


@pytest.mark.parametrize("rows, cols", [(5, 5), (8, 8), (10, 13), (14, 11), (15, 12)])
@pytest.mark.parametrize("seed", range(4))
def test_generated_grid_is_valid(lexicon, rows, cols, seed):
    grid = generate_grid(rows, cols, lexicon, random.Random(seed))
    assert validate(grid) == []
    assert (len(grid.solution), len(grid.solution[0])) == (rows, cols)


def test_words_and_clues_come_from_the_csv(lexicon, clues):
    known = {(c.text, c.answer) for c in clues}
    grid = generate_grid(12, 10, lexicon, random.Random(0))
    assert all((w.clue.text, w.clue.answer) in known for w in grid.words)


def test_all_four_arrow_types_appear(lexicon):
    grid = generate_grid(12, 10, lexicon, random.Random(0))
    assert {w.arrow for w in grid.words} == set(Arrow)


def test_find_runs_ignores_isolated_letters():
    clue_mask = [[True, False, True], [False, False, False]]
    assert find_runs(clue_mask) == [((1, 0), (1, 1), (1, 2)), ((0, 1), (1, 1))]


def test_validation_detects_a_changed_letter(lexicon):
    grid = generate_grid(10, 9, lexicon, random.Random(1))
    r, c = grid.words[0].cells[0]
    grid.solution[r][c] = "Z" if grid.solution[r][c] != "Z" else "A"
    assert validate(grid)


def test_validation_detects_a_word_without_clue(lexicon):
    grid = generate_grid(10, 9, lexicon, random.Random(1))
    grid.words.pop()
    assert validate(grid)


def test_validation_detects_a_wrong_arrow(lexicon):
    grid = generate_grid(10, 9, lexicon, random.Random(1))
    w = grid.words[0]
    other = next(a for a in Arrow if a.exit != w.arrow.exit and a.reading == w.arrow.reading)
    grid.words[0] = Word(w.clue, other, w.clue_cell, w.cells)
    assert validate(grid)


def test_the_answer_na_is_kept(clues):
    assert any(c.answer == "NA" for c in clues)
