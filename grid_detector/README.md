# Grid detector

Rebuilds the structure of an arrowword grid from a photo or a screenshot, with classical OpenCV. It does not read the clues or the letters, and does not solve the grid.

![Photo with the detected cells and arrows](examples/overlay.jpg)

Blue: clue, green: letter, grey: empty. Red arrows show the reading direction of each word.

## Usage

Python 3.12+, from the repository root:

```
pip install -r grid_detector/requirements.txt
python -m grid_detector photo.jpg
```

Or from Python, with a BGR image: `detect(image)`, then `to_json(...)`. `GridNotFound` is raised if there is no grid.

## Output

Written to `data/detected/<photo name>/`, or to the folder given with `--output`:

| File | Content |
| --- | --- |
| `grid.json` | Cells, arrows and words |
| `grid.png` | The grid alone, upright and flattened, 128 pixels per cell |
| `overlay.jpg` | Photo with the result drawn on it |
| `cells/` | One image per cell: `row_col_type.png` |

`grid.json` uses the field names of the generator, with these differences:

- `cells[].type` is `empty`, `letter` or `clue`.
- `cells[].letter`, `clues[].text` and `clues[].word.answer` are `null`: the OCR and the solver fill them.
- `confidence`, from 0 to 1, tells what to check first. It is not a probability.

## How it works

1. **Locate**: number the closed cells from neighbour to neighbour, deduce the perspective, then fit a curve on each line to follow the curved page.
2. **Cells**: a cell without contrast is empty. One tall stroke is a letter, many small marks are a clue.
3. **Arrows**: compare the left and top sides of the first cell of each word with drawings of arrows.
4. **Orientation**: if the arrows are not clear, try the grid in the four directions and keep the best one.

## Results

On generated photos never used for tuning, 100 usual ones and 150 difficult ones:

| Measure | Usual | Difficult |
| --- | --- | --- |
| Right number of rows and columns | 100 % | 98 % |
| Cells: precision / recall, worst type | 99.9 % / 99.9 % | 99.3 % / 97.0 % |
| Arrows: precision / recall, worst type | 99.9 % / 99.4 % | 98.3 % / 95.3 % |
| Grids without any error | 94 % | 83 % |

A grid with wrong dimensions counts as entirely wrong. Difficult photos by situation, 15 photos each, so one photo is worth 7 points:

| Situation | Grids without any error | Cells found with the right type |
| --- | --- | --- |
| Usual, rotated, dark, compressed | 100 % | 100 % |
| Several defects | 93 % | 99.9 % |
| Seen from the side | 87 % | 93 % |
| Shaken | 87 % | 99.9 % |
| Far away | 80 % | 99 % |
| Blurry | 60 % | 84 % |
| Hard shadow and reflection | 20 % | 98 % |

To reproduce:

```
pip install -r grid_generator/requirements.txt
python -m grid_generator --count 100 --seed 777 --split 0/0/100 --output data/final_test
python -m grid_detector.evaluate --data data/final_test --split test
python -m grid_generator --count 150 --seed 32 --split 0/0/100 --scenario all --output data/hard_final
python -m grid_detector.evaluate --data data/hard_final --split test
```

## Limits

- Not measured on real photos yet: real magazines may use other arrows or layouts.
- A reflection which erases the ink hides clues and arrows, and the edge of a hard shadow can look like writing.
- The photo can be turned in any direction, but the whole grid must be visible.
- Only the four arrows of the generator are known, and each word of two cells or more is expected to have one.

## Tests

```
pip install -r grid_generator/requirements.txt
python -m pytest grid_detector
```
