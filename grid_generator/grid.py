"""Construction and validation of arrowword grids."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum

from .data import Clue

Cell = tuple[int, int]  # (row, column)
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Arrow(str, Enum):
    """Path of an arrow: the side where it leaves the clue cell, then the reading direction."""

    RIGHT = "right"
    DOWN = "down"
    RIGHT_DOWN = "right_down"  # bent: leaves to the right, the word reads downwards
    DOWN_RIGHT = "down_right"  # bent: leaves downwards, the word reads to the right

    @property
    def exit(self) -> Cell:
        return (0, 1) if self in (Arrow.RIGHT, Arrow.RIGHT_DOWN) else (1, 0)

    @property
    def reading(self) -> Cell:
        return (0, 1) if self in (Arrow.RIGHT, Arrow.DOWN_RIGHT) else (1, 0)

    @property
    def bent(self) -> bool:
        return self in (Arrow.RIGHT_DOWN, Arrow.DOWN_RIGHT)


@dataclass(frozen=True)
class Word:
    clue: Clue
    arrow: Arrow
    clue_cell: Cell
    cells: tuple[Cell, ...]


@dataclass
class Grid:
    rows: int
    cols: int
    solution: list[list[str | None]]  # None for a clue cell
    words: list[Word] = field(default_factory=list)

    def words_by_clue_cell(self) -> dict[Cell, list[Word]]:
        """Words of each clue cell, the one leaving to the right first (drawn on top)."""
        groups: dict[Cell, list[Word]] = defaultdict(list)
        for word in self.words:
            groups[word.clue_cell].append(word)
        for group in groups.values():
            group.sort(key=lambda w: (w.arrow.exit[0], w.arrow.bent))
        return dict(groups)


class GridNotFound(RuntimeError):
    """No grid was found within the allowed number of attempts."""


# --------------------------------------------------------------------------- lexicon


class Lexicon:
    """Index of the answers by length and by letter, stored as bit fields."""

    def __init__(self, clues: list[Clue], preferred: set[str] = frozenset()):
        self.clues: dict[str, list[Clue]] = defaultdict(list)
        for clue in clues:
            self.clues[clue.answer].append(clue)
        by_length: dict[int, list[str]] = defaultdict(list)
        for answer in sorted(self.clues):
            by_length[len(answer)].append(answer)
        self.words = dict(by_length)
        self.index = {n: {w: i for i, w in enumerate(ws)} for n, ws in self.words.items()}
        self.masks: dict[int, list[dict[str, int]]] = {}
        self.preferred: dict[int, int] = {}
        for n, words in self.words.items():
            masks = [dict.fromkeys(ALPHABET, 0) for _ in range(n)]
            preferred_bits = 0
            for i, word in enumerate(words):
                bit = 1 << i
                for position, letter in enumerate(word):
                    masks[position][letter] |= bit
                if word in preferred:
                    preferred_bits |= bit
            self.masks[n] = masks
            self.preferred[n] = preferred_bits

    def all_words(self, length: int) -> int:
        return (1 << len(self.words.get(length, ()))) - 1


# --------------------------------------------------------------------------- layout


def find_runs(clue_mask: list[list[bool]]) -> list[tuple[Cell, ...]]:
    """All runs of 2 letter cells or more, horizontal ones first, then vertical ones."""
    rows, cols = len(clue_mask), len(clue_mask[0])
    runs = []
    lines = [[(r, c) for c in range(cols)] for r in range(rows)]
    lines += [[(r, c) for r in range(rows)] for c in range(cols)]
    for line in lines:
        current: list[Cell] = []
        for r, c in line:
            if clue_mask[r][c]:
                if len(current) >= 2:
                    runs.append(tuple(current))
                current = []
            else:
                current.append((r, c))
        if len(current) >= 2:
            runs.append(tuple(current))
    return runs


def _possible_arrows(run: tuple[Cell, ...], clue_mask: list[list[bool]]) -> list[tuple[Cell, Arrow]]:
    r, c = run[0]
    horizontal = run[1][0] == r
    options = []
    if c > 0 and clue_mask[r][c - 1]:
        options.append(((r, c - 1), Arrow.RIGHT if horizontal else Arrow.RIGHT_DOWN))
    if r > 0 and clue_mask[r - 1][c]:
        options.append(((r - 1, c), Arrow.DOWN_RIGHT if horizontal else Arrow.DOWN))
    # The straight arrow is the default option.
    options.sort(key=lambda option: option[1].bent)
    return options


def _assign(clue_mask: list[list[bool]], rng: random.Random | None = None):
    """Match each run with a clue cell (1 to 2 runs per cell), or return None if impossible."""
    load: dict[Cell, int] = {(r, c): 0 for r, line in enumerate(clue_mask) for c, is_clue in enumerate(line) if is_clue}
    assignment = []
    for run in find_runs(clue_mask):
        options = _possible_arrows(run, clue_mask)
        if not options:
            return None
        assignment.append((run, options, options[0]))
        load[options[0][0]] += 1
    if any(not 1 <= n <= 2 for n in load.values()):
        return None
    if rng is not None:
        for i, (run, options, choice) in enumerate(assignment):
            if len(options) == 2 and rng.random() < 0.35:
                other = options[1]
                if load[choice[0]] == 2 and load[other[0]] == 1:
                    load[choice[0]] -= 1
                    load[other[0]] += 1
                    assignment[i] = (run, options, other)
    return [(run, choice) for run, _, choice in assignment]


def create_layout(rows: int, cols: int, rng: random.Random) -> list[list[bool]] | None:
    """Place the clue cells: alternating on the edges, then inside the grid to split long runs."""
    clue_mask = [[(r == 0 and c % 2 == 0) or (c == 0 and r % 2 == 0) for c in range(cols)] for r in range(rows)]
    max_length = rng.choice([6, 7, 7, 8])
    density = rng.uniform(0.20, 0.25)
    interior = [(r, c) for r in range(1, rows) for c in range(1, cols)]

    def acceptable(r: int, c: int) -> bool:
        clue_mask[r][c] = True
        runs = find_runs(clue_mask)
        covered = {cell for run in runs for cell in run}
        valid = (
            _assign(clue_mask) is not None
            and all(clue_mask[i][j] or (i, j) in covered for i in range(rows) for j in range(cols))
            and sum(len(run) == 2 for run in runs) <= max(2, len(runs) // 7)
        )
        clue_mask[r][c] = False
        return valid

    for _ in range(rows * cols):
        long_runs = [run for run in find_runs(clue_mask) if len(run) > max_length]
        total = sum(map(sum, clue_mask))
        if long_runs:
            run = max(long_runs, key=len)
            candidates = [cell for cell in run if cell[0] > 0 and cell[1] > 0]
        elif total < density * rows * cols:
            candidates = [cell for cell in interior if not clue_mask[cell[0]][cell[1]]]
        else:
            return clue_mask
        rng.shuffle(candidates)
        choice = next((cell for cell in candidates if acceptable(*cell)), None)
        if choice is None:
            return None if long_runs else clue_mask
        clue_mask[choice[0]][choice[1]] = True
    return None


# --------------------------------------------------------------------------- filling


class _Filler:
    """Fill a layout by backtracking search with constraint propagation."""

    def __init__(self, slots: list[tuple[Cell, ...]], lexicon: Lexicon, rng: random.Random, budget: int):
        self.slots = slots
        self.lexicon = lexicon
        self.rng = rng
        self.budget = budget
        occupants: dict[Cell, list[tuple[int, int]]] = defaultdict(list)
        for i, cells in enumerate(slots):
            for position, cell in enumerate(cells):
                occupants[cell].append((i, position))
        # crossings[i] = [(position in i, other slot, position in the other slot)]
        self.crossings: list[list[tuple[int, int, int]]] = [[] for _ in slots]
        for pair in occupants.values():
            if len(pair) == 2:
                (a, pos_a), (b, pos_b) = pair
                self.crossings[a].append((pos_a, b, pos_b))
                self.crossings[b].append((pos_b, a, pos_a))

    def solve(self) -> list[str] | None:
        domains = [self.lexicon.all_words(len(slot)) for slot in self.slots]
        if not self._propagate(domains, list(range(len(domains)))):
            return None
        return self._search(domains, frozenset())

    def _propagate(self, domains: list[int], pending: list[int]) -> bool:
        while pending:
            i = pending.pop()
            domain = domains[i]
            if not domain:
                return False
            masks = self.lexicon.masks[len(self.slots[i])]
            for position, j, position_j in self.crossings[i]:
                masks_j = self.lexicon.masks[len(self.slots[j])][position_j]
                allowed = 0
                for letter, mask in masks[position].items():
                    if domain & mask:
                        allowed |= masks_j[letter]
                reduced = domains[j] & allowed
                if reduced != domains[j]:
                    if not reduced:
                        return False
                    domains[j] = reduced
                    if j not in pending:
                        pending.append(j)
        return True

    def _sample(self, domain: int, count: int) -> list[int]:
        """Draw at most `count` distinct indices from the domain."""
        drawn = []
        while domain and len(drawn) < count:
            shifted = domain >> self.rng.randrange(domain.bit_length())
            lowest = shifted & -shifted
            i = domain.bit_length() - shifted.bit_length() + lowest.bit_length() - 1
            drawn.append(i)
            domain &= ~(1 << i)
        return drawn

    def _search(self, domains: list[int], placed: frozenset[int]) -> list[str] | None:
        if len(placed) == len(domains):
            return [self.lexicon.words[len(slot)][d.bit_length() - 1] for slot, d in zip(self.slots, domains)]
        self.budget -= 1
        if self.budget < 0:
            return None
        i = min((k for k in range(len(domains)) if k not in placed), key=lambda k: (domains[k].bit_count(), k))
        length = len(self.slots[i])
        preferred = domains[i] & self.lexicon.preferred[length]
        candidates = self._sample(preferred, 6) + self._sample(domains[i] & ~preferred, 14)

        def flexibility(index: int) -> float:
            """Smallest number of words still possible in the crossing slots."""
            word = self.lexicon.words[length][index]
            remaining = [
                (domains[j] & self.lexicon.masks[len(self.slots[j])][pos_j][word[pos]]).bit_count()
                for pos, j, pos_j in self.crossings[i]
                if j not in placed
            ]
            bonus = 3.0 if preferred >> index & 1 else 1.0
            return bonus * min(remaining, default=1)

        candidates.sort(key=flexibility, reverse=True)
        for index in candidates[:8]:
            narrowed = list(domains)
            narrowed[i] = 1 << index
            changed = [i]
            # A word appears only once in a grid.
            for k, slot in enumerate(self.slots):
                if k != i and len(slot) == length and narrowed[k] >> index & 1:
                    narrowed[k] &= ~(1 << index)
                    changed.append(k)
            if self._propagate(narrowed, changed):
                result = self._search(narrowed, placed | {i})
                if result is not None:
                    return result
            if self.budget < 0:
                return None
        return None


def generate_grid(rows: int, cols: int, lexicon: Lexicon, rng: random.Random, attempts: int = 400, budget: int = 150) -> Grid:
    """Generate a valid grid. Limits count search nodes, not time, so that results are reproducible."""
    if rows < 5 or cols < 5:
        raise ValueError("A grid needs at least 5 rows and 5 columns.")
    for _ in range(attempts):
        clue_mask = create_layout(rows, cols, rng)
        assignment = clue_mask and _assign(clue_mask, rng)
        if not assignment:
            continue
        answers = _Filler([run for run, _ in assignment], lexicon, rng, budget).solve()
        if answers is None or len(set(answers)) != len(answers):
            continue
        return _assemble(clue_mask, assignment, answers, lexicon, rng)
    raise GridNotFound(f"No {rows}x{cols} grid after {attempts} attempts.")


def _assemble(clue_mask, assignment, answers, lexicon: Lexicon, rng: random.Random) -> Grid:
    rows, cols = len(clue_mask), len(clue_mask[0])
    solution: list[list[str | None]] = [[None] * cols for _ in range(rows)]
    load = Counter(cell for _, (cell, _) in assignment)
    words = []
    for (run, (cell, arrow)), answer in zip(assignment, answers):
        for (r, c), letter in zip(run, answer):
            solution[r][c] = letter
        options = lexicon.clues[answer]
        if lexicon.preferred[len(answer)] >> lexicon.index[len(answer)][answer] & 1:
            options = [clue for clue in options if clue.split == "test"] or options
        if load[cell] == 2:  # half cell: prefer a short clue, which stays readable
            options = [clue for clue in options if len(clue.text) <= 22] or [min(options, key=lambda clue: len(clue.text))]
        words.append(Word(rng.choice(options), arrow, cell, run))
    return Grid(rows, cols, solution, words)


# --------------------------------------------------------------------------- validation


def validate(grid: Grid) -> list[str]:
    """List the errors of a grid (empty if valid), re-reading everything from the solution."""
    errors = []
    clue_mask = [[letter is None for letter in line] for line in grid.solution]
    expected = set(find_runs(clue_mask))
    described = [word.cells for word in grid.words]
    if set(described) != expected or len(described) != len(expected):
        errors.append("the described words do not match the runs of letters")
    covered = {cell for run in expected for cell in run}
    load: dict[Cell, int] = defaultdict(int)
    for word in grid.words:
        found = "".join(grid.solution[r][c] or "?" for r, c in word.cells)
        if found != word.clue.answer:
            errors.append(f"{found} does not match {word.clue.answer}")
        (clue_r, clue_c), (exit_r, exit_c) = word.clue_cell, word.arrow.exit
        if (clue_r + exit_r, clue_c + exit_c) != word.cells[0]:
            errors.append(f"the arrow of {found} does not lead to its first letter")
        if (word.cells[1][0] - word.cells[0][0], word.cells[1][1] - word.cells[0][1]) != word.arrow.reading:
            errors.append(f"the reading direction of {found} is wrong")
        load[word.clue_cell] += 1
    for r, line in enumerate(clue_mask):
        for c, is_clue in enumerate(line):
            if is_clue and not 1 <= load[r, c] <= 2:
                errors.append(f"clue cell ({r}, {c}): {load[r, c]} clue(s)")
            if not is_clue and (r, c) not in covered:
                errors.append(f"letter cell ({r}, {c}) belongs to no word")
    answers = [word.clue.answer for word in grid.words]
    if len(set(answers)) != len(answers):
        errors.append("a word appears twice")
    return errors
