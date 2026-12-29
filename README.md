# Computer vision on arrowwords

Analyse photos of French arrowword puzzles (*mots fléchés*) with computer vision.

| Folder | Content |
| --- | --- |
| [`grid_generator/`](grid_generator/README.md) | Generates annotated synthetic photos of grids |
| [`grid_detector/`](grid_detector/README.md) | Rebuilds the structure of a grid from a photo |
| `data/` | Downloaded and generated data, not versioned |

Code is in English, data is in French.

## Installation

Python 3.12+, from the repository root:

```
pip install -e ".[dev]"
python -m pytest
```

`dev` installs everything. To use a single part, install only its dependencies: `.[detector]` or `.[generator]`. `-e` is needed: the generator keeps its data in the `data/` folder of the repository.
