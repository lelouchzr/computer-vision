# Grid detector

Rebuilds the structure of an arrowword grid from a photo or a screenshot, with classical OpenCV. It does not read the clues or the letters, and does not solve the grid.

![Photo with the detected cells and arrows](examples/overlay.jpg)

Blue: clue, green: letter, grey: empty. Red arrows show the reading direction of each word.

## Usage

Python 3.12+, from the repository root:

```
pip install -r grid_detector/requirements.txt
python -m grid_detector photo.jpg --cells
```

Or from Python, with a BGR image: `detect(image)`, then `to_json(...)`. `GridNotFound` is raised if there is no grid.

## Output

Written to `data/detected/<photo name>/`, or to the folder given with `--output`:

| File | Content |
| --- | --- |
| `grid.json` | Cells, arrows and words |
| `straightened.png` | Straightened grid, 128 pixels per cell |
| `overlay.jpg` | Photo with the result drawn on it |
| `cells/` | One image per cell, with `--cells`: `row_col_type.png` |

`grid.json` uses the field names of the generator, with these differences:

- `cells[].type` is `empty`, `letter` or `clue`.
- `cells[].letter`, `clues[].text` and `clues[].word.answer` are `null`: the OCR and the solver fill them.
- `confidence`, from 0 to 1, tells what to check first. It is not a probability.

## How it works

1. **Locate**: number the closed cells from neighbour to neighbour, deduce the perspective, then fit a curve on each line to follow the curved page.
2. **Cells**: a cell without contrast is empty. One tall stroke is a letter, many small marks are a clue.
3. **Arrows**: compare the left and top sides of the first cell of each word with drawings of arrows.

## Results

On 100 generated photos never used for tuning:

| Measure | Result |
| --- | --- |
| Right number of rows and columns | 98 % |
| Cells: precision / recall, worst type | 99.9 % / 96.4 % |
| Arrows: precision / recall, worst type | 100 % / 97.5 % |
| Grids without any error | 93 % |

A grid with wrong dimensions counts as entirely wrong. To reproduce:

```
pip install -r grid_generator/requirements.txt
python -m grid_generator --count 100 --seed 777 --split 0/0/100 --output data/final_test
python -m grid_detector.evaluate --data data/final_test --split test
```

## Limits

- Not measured on real photos yet: real magazines may use other arrows or layouts.
- The grid must be upright, tested up to 18° of tilt.
- Only the four arrows of the generator are known, and each word of two cells or more is expected to have one.

## Tests

```
pip install -r grid_generator/requirements.txt
python -m pytest grid_detector
```
