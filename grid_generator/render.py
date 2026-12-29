"""Drawing of the printed page (grid, title, surrounding text) and of the handwriting.

Text drawn on the page is deliberately in French: the dataset imitates French magazines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .grid import Arrow, Cell, Grid, Word

VOWELS = set("aeiouyàâäéèêëîïôöùûüœAEIOUYÀÂÄÉÈÊËÎÏÔÖÙÛÜŒ")

# French content printed on the pages.
SENTENCES = [
    "Le marché du village reprend ses quartiers dès les premiers beaux jours.",
    "Pensez à arroser les semis le matin, avant que la terre ne chauffe.",
    "Un sentier balisé relie désormais le moulin à la vieille chapelle.",
    "La recette demande peu d'ingrédients mais un peu de patience.",
    "Les horaires d'hiver s'appliquent jusqu'à la fin du mois de mars.",
    "On y découvre un atelier de reliure resté presque intact.",
    "Côté jardin, les rosiers se taillent juste au-dessus d'un bourgeon.",
    "Le train dessert la vallée trois fois par jour en semaine.",
    "Laissez reposer la pâte une heure sous un linge légèrement humide.",
    "La bibliothèque propose une lecture publique chaque premier samedi.",
    "Quelques gouttes de citron suffisent à raviver les couleurs.",
    "Au retour, la lumière du soir donne au lac des reflets cuivrés.",
]
TITLES = ["Mots fléchés", "MOTS FLÉCHÉS", "Les mots fléchés", "FLÉCHÉS", "Grille fléchée"]
ARTICLE_TITLES = ["Au fil des saisons", "Carnet de voyage", "Côté cuisine", "Vie pratique"]


@dataclass
class ClueArea:
    """Position on the page of the text and of the arrow of a clue."""

    word: Word
    text: str
    lines: list[tuple[str, np.ndarray]]
    arrow: np.ndarray


@dataclass
class Page:
    image: np.ndarray  # RGB, uint8
    cell_size: int
    origin: tuple[int, int]
    spine: float | None  # x position of the central fold, None for a single sheet
    glossy: bool
    fill: str
    letters: dict[Cell, str]
    areas: list[ClueArea] = field(default_factory=list)

    def cell(self, row: int, col: int) -> np.ndarray:
        x = self.origin[0] + col * self.cell_size
        y = self.origin[1] + row * self.cell_size
        return rectangle(x, y, x + self.cell_size, y + self.cell_size)


def rectangle(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Corners in top-left, top-right, bottom-right, bottom-left order."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


@lru_cache(maxsize=512)
def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    # "Basic" engine: same layout whether or not libraqm is installed.
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)


# --------------------------------------------------------------------------- text


def _hyphenate(word: str, width: float, font: ImageFont.FreeTypeFont) -> list[str] | None:
    """Split a word that is too wide with hyphens, preferably before a consonant (French rule)."""
    pieces = []
    while font.getlength(word) > width:
        breaks = [i for i in range(2, len(word) - 1) if font.getlength(word[:i] + "-") <= width]
        if not breaks:
            return None
        good = [i for i in breaks if word[i - 1] in VOWELS and word[i] not in VOWELS and word[i + 1] in VOWELS]
        i = max(good or breaks)
        pieces.append(word[:i] + ("" if word[i - 1] == "-" else "-"))
        word = word[i:]
    return pieces + [word]


def _wrap(text: str, width: float, font, hyphens: bool) -> list[str] | None:
    lines: list[str] = []
    current = ""
    for word in text.split():
        attempt = f"{current} {word}".strip()
        if font.getlength(attempt) <= width:
            current = attempt
            continue
        if current:
            lines.append(current)
        if font.getlength(word) <= width:
            current = word
            continue
        pieces = _hyphenate(word, width, font) if hyphens else None
        if pieces is None:
            return None
        lines.extend(pieces[:-1])
        current = pieces[-1]
    return lines + [current]


def fit_text(text: str, path: Path, width: float, height: float, max_size: int, line_spacing: float = 1.0):
    """Largest size at which the text fits in the area. Return (lines, font, line height)."""

    def search(hyphens: bool):
        for size in range(max_size, 4, -1):
            font = load_font(path, size)
            line_height = size * line_spacing
            lines = _wrap(text, width, font, hyphens)
            if lines and len(lines) * line_height <= height:
                return lines, font, line_height
        return None

    whole, hyphenated = search(False), search(True)
    if whole and (not hyphenated or whole[1].size >= 0.72 * hyphenated[1].size):
        return whole
    if hyphenated:
        return hyphenated
    raise ValueError(f"Text cannot be placed: {text!r}")


# --------------------------------------------------------------------------- arrows


def _draw_arrow(image, x0, y0, cell_size, arrow: Arrow, position: float, style: str, color, thickness) -> np.ndarray:
    """Draw the arrow on the edge of the cell it leads to and return its exact rectangle."""
    size = cell_size * 0.105
    if arrow.bent:
        path = [(0.0, position), (0.15, position), (0.15, min(position + 0.17, 0.83))]
    elif style == "triangle":
        path = [(0.0, position), (0.0, position)]
    else:
        path = [(0.0, position), (0.13, position)]
    points = np.array(path) * cell_size
    direction = np.array([0.0, 1.0]) if arrow.bent else np.array([1.0, 0.0])
    normal = direction[::-1]
    base = points[-1]
    head = np.array([base + normal * size * 0.62, base + direction * size * 1.25, base - normal * size * 0.62])
    if arrow.exit == (1, 0):  # leaves downwards: same shape mirrored along the diagonal
        points, head = points[:, ::-1], head[:, ::-1]
    offset = np.array([x0, y0])
    points, head = points + offset, head + offset

    def fixed(p):  # OpenCV sub-pixel coordinates (4 fractional bits)
        return np.round(p * 16).astype(np.int32)

    if len(path) > 2 or style != "triangle":
        cv2.polylines(image, [fixed(points)], False, color, thickness, cv2.LINE_AA, 4)
    cv2.fillPoly(image, [fixed(head)], color, cv2.LINE_AA, 4)
    everything = np.vstack([points, head])
    margin = thickness / 2
    (left, top), (right, bottom) = everything.min(0) - margin, everything.max(0) + margin
    return rectangle(max(left, x0), max(top, y0), right, bottom)


# --------------------------------------------------------------------------- handwriting


def _choose_letters(grid: Grid, rng: np.random.Generator) -> tuple[str, dict[Cell, str]]:
    """Empty grid, partly filled (word by word, like a real player) or completely filled."""
    fill = str(rng.choice(["empty", "partial", "full"], p=[0.3, 0.45, 0.25]))
    if fill == "empty":
        return fill, {}
    words = grid.words
    if fill == "partial":
        count = max(1, int(len(words) * rng.uniform(0.1, 0.7)))
        words = [words[i] for i in rng.choice(len(words), count, replace=False)]
    cells = sorted({cell for word in words for cell in word.cells})
    return fill, {(r, c): grid.solution[r][c] for r, c in cells}


def _write_letters(image: np.ndarray, page: Page, fonts: list[Path], rng: np.random.Generator) -> None:
    """Write the letters with varying pressure, angle, size and position."""
    font_path = fonts[rng.integers(len(fonts))]
    pencil = rng.random() < 0.3
    inks = [(28, 44, 130), (20, 34, 96), (24, 24, 30), (40, 60, 160), (150, 28, 36)]
    ink = np.array((72, 72, 76) if pencil else inks[rng.choice(5, p=[0.35, 0.2, 0.3, 0.1, 0.05])], float) / 255
    size = page.cell_size
    # Actual height of capitals: fonts do not all share the same scale.
    reference = load_font(font_path, 100).getbbox("H")
    scale = size * rng.uniform(0.5, 0.64) / (reference[3] - reference[1]) * 100
    stroke = 1 if pencil else max(1, round(size * rng.uniform(0.008, 0.022)))
    slant = rng.normal(0, 4)
    for (r, c), letter in page.letters.items():
        font = load_font(font_path, max(8, round(scale * rng.normal(1, 0.06))))
        frame = Image.new("L", (size * 2, size * 2))
        ImageDraw.Draw(frame).text((size, size), letter, 255, font=font, anchor="mm", stroke_width=stroke)
        box = frame.getbbox()
        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        target = size * (1 + rng.normal([0.02, 0.03], 0.045))
        angle = np.deg2rad(slant + rng.normal(0, 4))
        shear = rng.normal(0, 0.06)
        linear = np.array([[np.cos(angle), -np.sin(angle) + shear], [np.sin(angle), np.cos(angle)]])
        matrix = np.column_stack([linear, target - linear @ center])
        # Slight wobble of the stroke: two handwritten "E" are never identical.
        yy, xx = np.mgrid[0 : 2 * size, 0 : 2 * size].astype(np.float32)
        phase = rng.uniform(0, 2 * np.pi, 2)
        amplitude = size * 0.018
        mask = cv2.warpAffine(np.asarray(frame), matrix, (2 * size, 2 * size), flags=cv2.INTER_LINEAR)
        mask = cv2.remap(
            mask,
            xx + amplitude * np.sin(yy / size * 5 + phase[0]).astype(np.float32),
            yy + amplitude * np.sin(xx / size * 5 + phase[1]).astype(np.float32),
            cv2.INTER_LINEAR,
        ).astype(np.float32) / 255
        if pencil:
            grain = cv2.GaussianBlur(rng.random(mask.shape, dtype=np.float32), (0, 0), 0.6)
            pressure = np.clip((grain - 0.5) * 1.5 + rng.uniform(0.6, 0.85), 0.2, 1)
        else:
            grain = cv2.resize(rng.random((6, 6), dtype=np.float32), mask.shape[::-1], interpolation=cv2.INTER_CUBIC)
            pressure = np.clip(0.8 + 0.25 * grain, 0, 1)
        opacity = (mask * pressure)[..., None]
        x = page.origin[0] + c * size - size // 2
        y = page.origin[1] + r * size - size // 2
        area = image[y : y + 2 * size, x : x + 2 * size]
        opacity = opacity[: area.shape[0], : area.shape[1]]
        area[:] = np.round(area * (1 - opacity) + area * ink * opacity).astype(np.uint8)


# --------------------------------------------------------------------------- page


def _draw_paragraphs(draw, area, path, size, rng, color) -> None:
    """Fill an area with columns of ordinary text, like a neighbouring article."""
    x0, y0, x1, y1 = area
    font = load_font(path, size)
    count = max(1, round((x1 - x0) / (size * 19)))
    gutter = size * 1.6
    width = (x1 - x0 - gutter * (count - 1)) / count
    if width < size * 5:
        return
    for k in range(count):
        x, y = x0 + k * (width + gutter), y0
        while y + size * 1.3 < y1:
            text = " ".join(SENTENCES[i] for i in rng.integers(len(SENTENCES), size=5))
            for line in _wrap(text, width, font, True) or []:
                if y + size * 1.3 >= y1:
                    break
                draw.text((x, y), line, color, font=font)
                y += size * 1.3
            y += size * 0.8


def _landscape(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Magazine picture: a sky and hills in the mist (RGB, 0 to 1)."""
    skies = [((0.45, 0.65, 0.85), (0.92, 0.93, 0.90)), ((0.55, 0.50, 0.68), (0.98, 0.80, 0.62)), ((0.70, 0.77, 0.80), (0.93, 0.94, 0.93))]
    top, bottom = (np.array(c) for c in skies[rng.integers(len(skies))])
    y = np.linspace(0, 1, height)[:, None, None]
    image = np.repeat(top * (1 - y) + bottom * y, width, 1)
    hill = np.array([(0.13, 0.27, 0.16), (0.16, 0.22, 0.30), (0.33, 0.25, 0.13)][rng.integers(3)])
    x = np.linspace(0, 1, width)
    layers = int(rng.integers(3, 6))
    for k in range(layers):
        ridge = 0.4 + 0.5 * k / layers
        for frequency, amplitude in ((3, 0.07), (8, 0.025), (31, 0.006), (90, 0.003)):
            ridge = ridge + amplitude * np.sin(frequency * x * rng.uniform(0.7, 1.3) + rng.uniform(0, 2 * np.pi))
        mist = 0.75 * (1 - (k + 1) / layers)
        mask = np.clip((y[..., 0] - ridge) * height, 0, 1)[..., None]
        image = image * (1 - mask) + (hill * (1 - mist) + bottom * mist) * mask
    return np.clip(image + rng.normal(0, 0.015, (height, width, 1)), 0, 1)


def _add_paper(image: np.ndarray, newsprint: bool, rng: np.random.Generator) -> np.ndarray:
    """Add the paper grain and the other side of the sheet showing through."""
    h, w = image.shape[:2]
    reverse = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[:, ::-1], (0, 0), 2.5).astype(np.float32) / 255
    reverse = np.roll(reverse, (int(rng.integers(20, 90)), int(rng.integers(20, 90))), (0, 1))
    background = 1 - (0.10 if newsprint else 0.035) * rng.uniform(0.3, 1) * (1 - reverse)
    grain = rng.standard_normal((h, w), dtype=np.float32)
    fibers = cv2.GaussianBlur(grain, (0, 0), 2.2, sigmaY=0.8) * 2 + cv2.GaussianBlur(grain, (0, 0), 0.7)
    stains = cv2.resize(rng.standard_normal((h // 60 + 2, w // 60 + 2), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    background *= 1 + fibers * (0.022 if newsprint else 0.007) + stains * (0.008 if newsprint else 0.003)
    return np.clip(image * background[..., None], 0, 255).astype(np.uint8)


def draw_page(grid: Grid, fonts: dict[str, list[Path]], cell_size: int, rng: np.random.Generator) -> Page:
    """Draw the whole page. All returned positions are in page pixels."""

    def pick(items):
        return items[rng.integers(len(items))]

    newsprint = rng.random() < 0.4
    paper = np.array(pick([(226, 221, 208), (218, 214, 204), (231, 224, 206)] if newsprint else [(250, 249, 246), (246, 245, 240), (252, 252, 252)]))
    ink = tuple(int(v) for v in ([42, 41, 42] if newsprint else [22, 22, 24]))
    accent = pick([(178, 34, 44), (24, 88, 150), (30, 120, 92), (206, 98, 20), (96, 52, 128), ink])
    clue_fills = [(214, 216, 218), (206, 224, 238), (250, 236, 190), (244, 214, 214), (212, 232, 212), (232, 222, 240), None]
    clue_fill = pick(clue_fills)
    line_color = pick([ink, ink, (90, 90, 94), accent])

    grid_width, grid_height = grid.cols * cell_size, grid.rows * cell_size
    margin = int(cell_size * rng.uniform(0.5, 1.1))
    header = int(cell_size * rng.uniform(1.0, 1.9))
    width = grid_width + 2 * margin
    height = max(int(width * rng.uniform(1.2, 1.36)), grid_height + header + int(1.2 * cell_size))
    double = rng.random() < 0.6
    on_right = double and rng.random() < 0.5
    offset = width if on_right else 0
    image = np.empty((height, width * (2 if double else 1), 3), np.uint8)
    image[:] = paper
    free = height - header - grid_height - cell_size
    top = header + (int(free) if free > 3 * cell_size and rng.random() < 0.3 else 0)
    x0, y0 = offset + margin, top

    # Cells and lines
    cv2.rectangle(image, (x0, y0), (x0 + grid_width, y0 + grid_height), tuple(int(v) for v in np.minimum(paper + 4, 255)), -1)
    thickness = max(1, round(cell_size * rng.uniform(0.012, 0.028)))
    groups = grid.words_by_clue_cell()
    for (r, c), words in groups.items():
        x, y = x0 + c * cell_size, y0 + r * cell_size
        if clue_fill:
            tint = np.array(clue_fill) * paper / 255
            cv2.rectangle(image, (x, y), (x + cell_size, y + cell_size), tuple(int(v) for v in tint), -1)
        if len(words) == 2:
            cv2.line(image, (x, y + cell_size // 2), (x + cell_size, y + cell_size // 2), line_color, max(1, thickness - 1))
    for r in range(grid.rows + 1):
        cv2.line(image, (x0, y0 + r * cell_size), (x0 + grid_width, y0 + r * cell_size), line_color, thickness)
    for c in range(grid.cols + 1):
        cv2.line(image, (x0 + c * cell_size, y0), (x0 + c * cell_size, y0 + grid_height), line_color, thickness)
    cv2.rectangle(image, (x0, y0), (x0 + grid_width, y0 + grid_height), line_color, thickness + int(rng.integers(0, 3)))

    fill, letters = _choose_letters(grid, rng)
    page = Page(image, cell_size, (x0, y0), None, not newsprint and rng.random() < 0.6, fill, letters)
    if double:
        page.spine = float(width)

    # Arrows
    style = pick(["triangle", "line"])
    arrow_color = pick([ink, ink, accent])
    arrows: dict[int, np.ndarray] = {}
    for (r, c), words in groups.items():
        for k, word in enumerate(words):
            same_exit = [w for w in words if w.arrow.exit == word.arrow.exit]
            if word.arrow.exit == (0, 1):
                position = 0.5 if len(words) == 1 else (0.25, 0.75)[k]
            else:
                position = 0.5 if len(same_exit) == 1 else (0.25, 0.7)[same_exit.index(word)]
            exit_r, exit_c = word.arrow.exit
            arrows[id(word)] = _draw_arrow(
                image,
                x0 + (c + exit_c) * cell_size,
                y0 + (r + exit_r) * cell_size,
                cell_size,
                word.arrow,
                position,
                style,
                arrow_color,
                max(1, round(cell_size * 0.02)),
            )

    # Texts
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    clue_font = pick(fonts["clue"])
    uppercase = rng.random() < 0.45
    max_size = round(cell_size * rng.uniform(0.17, 0.205))
    padding = max(2, round(cell_size * 0.04))
    for (r, c), words in groups.items():
        for k, word in enumerate(words):
            text = word.clue.text.upper() if uppercase else word.clue.text
            area_top = y0 + r * cell_size + k * cell_size / 2
            area_height = cell_size / len(words)
            lines, font, line_height = fit_text(text, clue_font, cell_size - 2 * padding, area_height - 1.4 * padding, max_size)
            middle = x0 + (c + 0.5) * cell_size
            y = area_top + (area_height - line_height * len(lines)) / 2 + line_height / 2
            boxes = []
            for line in lines:
                draw.text((middle, y), line, ink, font=font, anchor="mm")
                boxes.append((line, rectangle(*draw.textbbox((middle, y), line, font=font, anchor="mm"))))
                y += line_height
            page.areas.append(ClueArea(word, text, boxes, arrows[id(word)]))

    title_font = load_font(pick(fonts["title"]), round(header * rng.uniform(0.34, 0.48)))
    title = pick(TITLES)
    baseline = y0 - header * 0.42
    draw.text((x0, baseline), title, accent, font=title_font, anchor="lm")
    body_font = pick(fonts["body"])
    small = max(9, round(cell_size * 0.2))
    details = pick([f"Grille n° {rng.integers(1, 400)}", f"Force {rng.integers(1, 6)}", f"Niveau {rng.integers(1, 5)}"])
    draw.text((x0 + grid_width, baseline), details, ink, font=load_font(body_font, small + 3), anchor="rm")
    below = y0 + grid_height + cell_size * 0.45
    _draw_paragraphs(draw, (x0, below, x0 + grid_width, height - cell_size * 0.8), body_font, small, rng, ink)
    if top > header + cell_size * 2:
        _draw_paragraphs(draw, (x0, margin, x0 + grid_width, y0 - header), body_font, small, rng, ink)
    page_number = int(rng.integers(4, 60)) * 2 + int(on_right)
    draw.text((x0 + grid_width / 2, height - cell_size * 0.4), str(page_number), ink, font=load_font(body_font, small), anchor="mm")
    if double:
        neighbor = 0 if on_right else width
        draw.text((neighbor + margin, margin + cell_size * 0.4), pick(ARTICLE_TITLES), accent, font=title_font, anchor="lm")
        text_top = margin + cell_size * 1.2
        if rng.random() < 0.6:  # a picture on the neighbouring page
            picture_bottom = text_top + width * rng.uniform(0.35, 0.6)
            picture = _landscape(width - 2 * margin, int(picture_bottom - text_top), rng) * paper
            canvas.paste(Image.fromarray(picture.astype(np.uint8)), (neighbor + margin, int(text_top)))
            text_top = picture_bottom + cell_size * 0.3
        _draw_paragraphs(draw, (neighbor + margin, text_top, neighbor + width - margin, height - cell_size * 0.8), body_font, small, rng, ink)

    image = _add_paper(np.array(canvas), newsprint, rng)
    if letters:
        _write_letters(image, page, fonts["handwriting"], rng)
    page.image = image
    return page
