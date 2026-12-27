"""Cellular automata: rows or grids of cells that all change at once, each by looking at its neighbors."""

import re
from itertools import product

from .words import _count

__all__ = ["CellularAutomaton"]


class CellularAutomaton:
    """A cellular automaton: cells that all follow the same simple rule, over and over.

    Parameters
    ----------
    rule : int or str
        For a row of cells, Wolfram's number of the rule: from 0 to 255 for two colors and the nearest neighbors. For a grid, text
        like "B3/S23" says with how many of its 8 neighbors a cell is born, and with how many it survives. "life" is that one.
    colors : int, optional
        How many colors the cells of a row can have.
    reach : int, optional
        How many neighbors on each side a cell of a row looks at.

    Raises
    ------
    ValueError
        If there is no such rule.

    See Also
    --------
    FiniteAutomaton : What can come out of a step is a regular language.
    Plot.heatmap : Shows the rows or a grid.

    Notes
    -----
    To find the new color of a cell in a row, read the colors of its neighbors and its own, from left to right, as a number
    in base `colors`. That digit of the rule number, counted from the right and from 0, is the new color.

    Cells outside of what you give are 0 at the start, and follow the rule too. With wrap=True the ends are joined.

    Examples
    --------
    >>> for row in CellularAutomaton(90).run(steps=3):
    ...     print("".join("-#"[c] for c in row))
    ---#---
    --#-#--
    -#---#-
    #-#-#-#
    >>> CellularAutomaton(30).is_surjective(), CellularAutomaton(110).garden_of_eden()
    (True, '01010')
    >>> CellularAutomaton(170).is_reversible()              # it only moves everything to the left
    True
    >>> life = CellularAutomaton("life")
    >>> life.step([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
    """

    __slots__ = {"rule": "The number or text of the rule.", "colors": "How many colors there are.", "reach": "How far a cell looks.",
                 "dimensions": "1 for rows and 2 for grids.", "_new": ""}

    def __init__(self, rule, colors=2, reach=1):
        self.colors, self.reach = _count(colors, "colors", 2), _count(reach, "reach", 0)
        if isinstance(rule, str):
            text = "B3/S23" if rule.lower() == "life" else rule.upper().replace(" ", "")
            found = re.fullmatch(r"B([0-8]*)/?S([0-8]*)", text)
            if not found:
                raise ValueError(f"{rule!r} isn't a rule such as B3/S23")
            if (colors, reach) != (2, 1):
                raise ValueError("a grid always has 2 colors, and its cells look at the nearest ones")
            born, stay = ({int(c) for c in digits} for digits in found.groups())
            self.rule = f"B{''.join(map(str, sorted(born)))}/S{''.join(map(str, sorted(stay)))}"
            self.dimensions, self._new = 2, [[int(k in born) for k in range(9)], [int(k in stay) for k in range(9)]]
            return
        if colors ** (2 * reach + 1) > 100_000:
            raise ValueError("a cell can't look at that many neighbors with so many colors")
        count = colors ** (2 * reach + 1)
        if _count(rule, "rule") >= colors ** count:
            raise ValueError(f"there are only the rules from 0 to {colors}^{count} - 1")
        self.rule, self.dimensions, self._new = rule, 1, []
        for _ in range(count):
            rule, digit = divmod(rule, colors)
            self._new.append(digit)

    def table(self):
        """{colors of a cell and its neighbors: new color} for rows, and {(color, living neighbors): new color} for grids."""
        if self.dimensions == 2:
            return {(c, k): self._new[c][k] for c in (0, 1) for k in range(9)}
        return dict(zip(product(range(self.colors), repeat=2 * self.reach + 1), self._new))

    # ----- steps -----

    def _cells(self, cells):
        rows = [cells] if self.dimensions == 1 else list(cells)
        try:
            rows = [[int(c) for c in row] for row in rows]
        except (TypeError, ValueError):
            raise ValueError("cells must be a list of colors" if self.dimensions == 1 else "cells must be a list of rows") from None
        if any(not 0 <= c < self.colors for row in rows for c in row):
            raise ValueError(f"colors are numbers from 0 to {self.colors - 1}")
        if not rows or not rows[0] or len({len(row) for row in rows}) > 1:
            raise ValueError("there must be cells, and all rows must be equally long")
        return rows[0] if self.dimensions == 1 else rows

    def _row(self, cells, outside, wrap):
        r, n = self.reach, len(cells)
        wide = [cells[(k - r) % n] for k in range(r)] + cells + [cells[k % n] for k in range(r)] if wrap else \
            [outside] * r + cells + [outside] * r
        size, new, code, found = self.colors ** (2 * r + 1), self._new, 0, []
        for k, c in enumerate(wide):
            code = (code * self.colors + c) % size
            if k >= 2 * r:
                found.append(new[code])
        return found

    def _grid(self, cells, outside, wrap):
        high, wide = len(cells), len(cells[0])
        if wrap:
            big = [[row[-1]] + row + [row[0]] for row in [cells[-1]] + cells + [cells[0]]]
        else:
            edge = [outside] * (wide + 2)
            big = [edge] + [[outside] + row + [outside] for row in cells] + [edge]
        sums = [[row[k] + row[k + 1] + row[k + 2] for k in range(wide)] for row in big]
        return [[self._new[c][a + b + d - c] for c, a, b, d in zip(cells[i], sums[i], sums[i + 1], sums[i + 2])]
                for i in range(high)]

    def step(self, cells, wrap=False):
        """The cells after one step."""
        return (self._row if self.dimensions == 1 else self._grid)(self._cells(cells), 0, wrap)

    def run(self, cells=None, steps=20, wrap=False):
        """The cells at the start and after each step, as a list.

        Without cells, a row starts with a single 1 in the middle, and with enough room on both sides."""
        _count(steps, "steps")
        if cells is None:
            if self.dimensions == 2:
                raise ValueError("a grid needs cells to start with")
            side = [0] * (self.reach * steps)
            cells = side + [1] + side
        cells, outside = self._cells(cells), 0
        found = [cells]
        for _ in range(steps):
            cells = (self._row if self.dimensions == 1 else self._grid)(cells, outside, wrap)
            if self.dimensions == 1:
                outside = self._new[outside * (self.colors ** (2 * self.reach + 1) - 1) // (self.colors - 1)]
            else:
                outside = self._new[outside][8 * outside]
            found.append(cells)
        return found

    # ----- what can come out -----

    def _need_a_row(self):
        if self.dimensions == 2:
            raise ValueError("this works only for rows. For grids no method can decide it")

    def _steps(self):
        """The rule as arrows between neighborhoods without the last or first cell: (from, new color, to)."""
        size = self.colors ** (2 * self.reach)
        return size, [(code // self.colors, c, code % size) for code, c in enumerate(self._new)]

    def automaton(self):
        """A `FiniteAutomaton` for all rows that can come out of a step, as texts of digits. Only for rows of at most 10 colors."""
        from .finite import FiniteAutomaton
        self._need_a_row()
        if self.colors > 10:
            raise ValueError("this needs at most 10 colors")
        size, steps = self._steps()
        return FiniteAutomaton._of(size, [str(c) for c in range(self.colors)], [(i, str(c), j) for i, c, j in steps],
                                   range(size), range(size))

    def garden_of_eden(self):
        """The shortest row that no step can give, as a text of digits, or None if every row can come out."""
        return (~self.automaton()).shortest_word()

    def is_surjective(self):
        """Can every row come out of a step?"""
        return self.garden_of_eden() is None

    def is_reversible(self):
        """Do two different rows without ends always give different ones? Then another rule can take every step back."""
        self._need_a_row()
        size, steps = self._steps()
        ahead, back = {}, {}
        by_color = {}
        for i, c, j in steps:
            by_color.setdefault(c, []).append((i, j))
        for some in by_color.values():                      # two rows side by side that give the same
            for i, j in some:
                for k, m in some:
                    ahead.setdefault((i, k), set()).add((j, m))
                    back.setdefault((j, m), set()).add((i, k))
        # Take away the pairs that can't go on forever in both directions. No two different ones may be left.
        left = set(ahead) & set(back)
        while True:
            fewer = {x for x in left if ahead[x] & left and back[x] & left}
            if fewer == left:
                return all(i == k for i, k in left)
            left = fewer

    def __repr__(self):
        more = "" if (self.colors, self.reach) == (2, 1) else f", colors={self.colors}, reach={self.reach}"
        return f"CellularAutomaton({self.rule!r}{more})"
