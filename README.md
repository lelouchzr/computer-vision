# Arrowword photo generator

*[Version française](README.fr.md)*

Generates images that look like phone photos of French arrowword puzzles (*mots fléchés*): a magazine or newspaper page lying on a table, pen or pencil handwriting, uneven lighting, perspective, blur and noise. Every image is annotated automatically.

The project does not solve puzzles. The solution is part of the annotations because the generator builds each grid itself.

**Language:** code, options and annotation keys are in English. The data stays in French: clues, answers and all text printed on the pages.

## What is an arrowword?

A crossword whose clues are written inside the grid. An arrow starts from each clue and shows where its answer begins and in which direction it reads. A clue cell holds one or two clues. There are four kinds of arrows:

| `type` | Leaves the clue cell | The answer reads |
| --- | --- | --- |
| `right` | to the right | to the right |
| `down` | downwards | downwards |
| `right_down` | to the right | downwards |
| `down_right` | downwards | to the right |

## Installation

Python 3.12 or later.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux, macOS
pip install -r requirements.txt
```

The first run downloads the clue CSV (2 MB) and the fonts (4 MB) into `.data/`. Their versions are pinned and their checksums verified.

## Usage

```
python -m arrowword --count 500 --seed 42 --output output --workers 4
```

| Option | Purpose | Default |
| --- | --- | --- |
| `-n`, `--count` | number of images | 20 |
| `--rows`, `--cols` | grid size, fixed (`12`) or drawn from a range (`10-15`), from 5 to 25 | `10-15`, `8-12` |
| `--seed` | random seed | 0 |
| `--output` | output folder, empty or missing | `output` |
| `--split` | train/val/test shares | `80/10/10` |
| `--image-size` | long side of the photos, in pixels | 2000 |
| `--preview` | also write a copy with the annotations drawn on it | off |
| `--workers` | images produced in parallel | 1 |
| `--cache` | folder of the downloaded files | `.data` |

The same seed and options give identical files, whatever the value of `--workers`, as long as the library versions do not change.

## Output

```
output/
  data.yaml                      YOLO configuration
  images/{train,val,test}/       JPEG photos
  labels/{train,val,test}/       YOLO boxes
  annotations/{train,val,test}/  one JSON per image
  previews/                      with --preview
```

YOLO classes: `0` `letter_cell`, `1` `clue_cell`, `2` `arrow`.

Each JSON contains:

- `grid`: number of rows and columns, and outline in the photo;
- `cells`: row, column, type (`letter` or `clue`), `solution` and `visible_letter` (`null` if the cell is empty in the photo);
- `clues`: original and printed text, position of each line of text, arrow (`type`, `exit`, `reading`, `bent`), answer and list of its cells;
- `solution`: the whole grid, with `#` for a clue cell;
- `fill`: `empty`, `partial` or `full`.

Every position is given in pixels in two forms: `quad` (top-left, top-right, bottom-right, bottom-left corners) and `box` (`x0, y0, x1, y1`). Positions go through the same camera model as the image: perspective, rotation, page curvature and lens distortion.

## How it works

| Module | Purpose |
| --- | --- |
| `data.py` | download and reading of the clues and fonts |
| `grid.py` | cell placement, backtracking fill, validation |
| `render.py` | drawing of the printed page and of the handwriting |
| `photo.py` | camera, table, pen, light, blur, noise, JPEG |
| `export.py` | YOLO, JSON and previews |
| `cli.py` | command line |

Clues from the `test` split of the CSV only appear in test images. There are too few of them to fill whole grids, so test images also contain clues from `train`. The `source.split` field of each clue tells them apart.

## Limitations

- The images are synthetic. Keep a few real photos, annotated by hand, to measure the results of a model.
- The handwriting comes from nine fonts, distorted letter by letter. It is less varied than that of real players.
- The grid is always entirely in the frame, and no object covers it.

## Contributing

Run the tests before opening a pull request:

```
python -m pytest
```

They check grid validity, annotation alignment (photographed markers are located in the pixels of the image), reproducibility and the command line.

Random draws happen in a fixed order: adding, removing or moving one changes the images produced by a given seed. Mention it in the pull request.

## Credits

- Clues: [La Petite Case](https://www.lapetitecase.fr), [mots-fleches-definitions](https://huggingface.co/datasets/lapetitecase/mots-fleches-definitions) dataset, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Clues longer than 36 characters are left out and some are printed in capitals. Keep this credit if you share the images.
- Fonts: [Google Fonts](https://github.com/google/fonts), SIL Open Font License.
