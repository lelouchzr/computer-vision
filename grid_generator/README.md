# Grid generator

Generates realistic photos of French arrowword grids, with their annotations. It does not solve them.

| Empty | Filled | With boxes |
| --- | --- | --- |
| ![Photo of an empty grid](examples/empty.jpg) | ![Photo of a filled grid](examples/filled.jpg) | ![Photo with its annotation boxes](examples/annotated.jpg) |

## Usage

Python 3.12+, from the repository root:

```
pip install -e ".[generator]"
python -m grid_generator --count 100 --seed 42 --preview
```

`--preview` also saves the photos with their boxes drawn. See `--help` for all options. The same seed gives the same images.

The first run downloads the clues and fonts to `data/raw/`.

## Difficult photos

`--scenario` exaggerates one defect of the photo, to test a detector in bad conditions:

![One photo per scenario](examples/scenarios.jpg)

```
python -m grid_generator --count 200 --seed 31 --scenario all --output data/hard
```

`mixed` combines two or three milder defects, `all` uses every scenario in turn, and `usual` is the default. The scenario is saved in the annotation.

## Output

Written to `data/generated/`, or to the empty folder given with `--output`:

| Path | Content |
| --- | --- |
| `images/` | JPEG photos |
| `labels/` | YOLO boxes: `letter_cell`, `clue_cell`, `arrow` |
| `annotations/` | JSON: cells, clues, arrows, solution |
| `previews/` | Photos with boxes, if requested |

Images, labels and annotations are split into `train`, `val` and `test`. JSON positions are in pixels: `quad` for the four corners, `box` for `x0, y0, x1, y1`.

## Tests

```
pip install -e ".[dev]"
python -m pytest grid_generator
```

## Credits

- Clues: [La Petite Case](https://www.lapetitecase.fr) ([dataset](https://huggingface.co/datasets/lapetitecase/mots-fleches-definitions)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), filtered by length. Keep this credit when sharing images.
- Fonts: [Google Fonts](https://github.com/google/fonts), SIL Open Font License.
