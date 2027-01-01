"""Plot.tape: the tape of a Turing machine, all steps below each other or one at a time."""

import time
from array import array

from ..automata_theory.words import _count
from ..computability_theory.turing import TuringMachine
from ..core.float_functions import floor, log2
from ..core.state import _Live
from .axes import ORDINARY
from .layers import Layer
from .shapes import _Pieces, _vertex
from .sliders import _real

try:
    from .._native import Tape
except ImportError:            # not built, or built from older code
    Tape = None

__all__ = []

_TAPE = {"full": False, "cells": None, "color": None, "opacity": 1, "label": None, "visible": True}
_SOON = 1000                 # without a number of steps, a machine that halts this early is shown whole
_FIRST = 100                 # and of the others, so many steps are in the view at first
_FARTHEST = 2**62
_PATIENCE = 0.4              # seconds of work until the page gets what is there. It asks again for the rest
_WIDEST = 19                 # how many cells are shown at once if only one step is, unless cells says something else
_MOST = 100_000              # and what that can say
_LOWEST = 0.4                # how high small cells are at least, next to ordinary ones
_FULL = "the tape is too long to go on"
_WORDS = {"L": "move left", "R": "move right", "N": "stay"}


class _TapeLayer(Layer):
    """Rows of cells with a head. In the plot each cell is 1 wide and 1 high."""

    kind, graph, _defaults = "tape", False, _TAPE

    def _set(self, style):
        if style.get("cells") is not None:
            cells = style["cells"]
            if isinstance(cells, bool) or not isinstance(cells, (int, float)) or cells != int(cells) or not 1 <= cells <= _MOST:
                raise ValueError(f"cells must be a whole number from 1 to {_MOST}")
            style = dict(style, cells=int(cells))
        if "full" in style:
            style = dict(style, full=bool(style["full"]))
        super()._set(style)

    def __init__(self, machine, tape, steps, at, states, changed, style):
        if not isinstance(machine, TuringMachine):
            raise TypeError(f"tape needs a TuringMachine, not {type(machine).__name__}")
        super().__init__(changed, style)
        if at is not None and _real(at, "at") < 0:
            raise ValueError("at must be 0 or more")
        self.run = _Run(machine, tape, steps)
        self.machine, self.at, self.signs = machine, at, [_vertex(a) for a in self.run.signs]
        shown = _FIRST if self.run.last is None else self.run.last
        if isinstance(at, _Live) and not (self.run.halted or self.run.full):
            self.run.last = None                                 # the slider can go on after these steps
        _, _, _, self.low, self.high, *_ = self.run.go(shown)
        self.many = shown + 1                                    # how many rows are in the view at first
        self.known = steps is not None or self.run.last is not None                         # is that all of it, or as much as was asked for?
        self.wide = _WIDEST if self.run.last is None else max(9, min(_WIDEST, self.high - self.low + 3))
        self.uneven = at is None and self.many > 40              # square cells would be too small
        self.true_shape = not self.uneven
        self.diagram = self._diagram() if at is not None and states else None
        self._window, self._rows = None, {}                      # the rows that were shown last
        self._written = "Turing machine"

    def about(self):
        return dict(super().about(), signs=self.signs, all=self.at is None,
                    at=self.at.name if isinstance(self.at, _Live) and hasattr(self.at, "name") else None)

    # ---- one step ----

    def _wide(self):
        """How wide the view is if only one step is shown, in cells of the ordinary size."""
        return self.wide

    def _part(self, head, low, high):
        """The first of the cells to show if only one step is shown, and how many. The tape was used from low to high until now."""
        cells, base, many = self._style["cells"], self._wide(), self.high - self.low + 1
        if self._style["full"]:
            low, high = min(low, self.low) - 1, max(high, self.high) + 1
            if high - low < base:                          # there's room for more
                return (low + high - base + 1) // 2, base
            step = _power((high - low) / 8)                # so that it doesn't move at each step
            low, high = low // step * step, -(-high // step) * step
            return low, high - low + 1
        if self.known and many <= (cells or _WIDEST) and self.low <= low and high <= self.high:
            n = cells or base                              # a short tape stays where it is
            return (self.low + self.high - n + 1) // 2, n
        n = cells or _WIDEST
        return head - n // 2, n                            # of a long one, the part around the head is shown

    def _diagram(self):
        """The states above the tape: (state, place) for each, and (from, to, line, arrowhead, what is read, its place)."""
        found = _Pieces(2, None, True)
        found.machine(self.machine)
        graph, texts, _, _ = self.machine._diagram()
        places, n = found.dots, len(texts)
        seen = [p for line in found.lines[:2 * n] for p in line] + places + [w[0] for w in found.words[:n]]
        (x0, x1), (y0, y1) = [(min(c), max(c)) for c in zip(*seen)]
        wide, tall = 0.7 * self._wide(), 0.42 * self._wide()
        size = min(wide / max(x1 - x0, 1e-9), tall / max(y1 - y0, 1e-9))
        if max(x1 - x0, y1 - y0) < 1e-9:
            size = 1.0

        def put(p):
            return (p[0] - (x0 + x1) / 2) * size, 3.4 + (p[1] - y0) * size
        states = [(x, put(p)) for x, p in zip(graph.vertices, places)]
        names = {p: x for x, p in zip(graph.vertices, places)}
        reads = {}                                        # whole rules have no room here, and the next one is below the tape
        for (p, a), (_, _, q) in self.machine.rules.items():
            reads.setdefault((p, q), []).append(_vertex(a))
        edges = [(names[line[0]], names[line[-1]], [put(p) for p in line], [put(p) for p in head],
                  ", ".join(reads[names[line[0]], names[line[-1]]]), put(word[0]))
                 for line, head, word in zip(found.lines[:2 * n:2], found.lines[1:2 * n:2], found.words)]
        return states, edges, max(put(p)[1] for p in seen)

    def _one(self, now, wanted, place):
        """What to show apart from the tape. place turns places in the plot into those of the page."""
        k, state, _, _, _, n, halted, full = now
        state = self.machine.states[state]
        rule = self.machine.rules.get((state, self.run.signs[n]))
        name = _vertex(state)
        if rule is not None:
            text = f"In {name}, read {self.signs[n]}: write {_vertex(rule[0])}, {_WORDS[rule[1]]}, go to {_vertex(rule[2])}"
        else:
            text = f"Halted in {name}" + (", which accepts" if state in self.machine.accept else "")
        if full:
            text = _FULL
        elif k < wanted and not halted:
            text = f"On the way to step {wanted}"
        found = {"text": [f"Step {k}", text], "place": place((0, -1.1)), "last": k if halted or full else None}
        if self.diagram:
            states, edges, _ = self.diagram
            found["states"] = [[*place(p), _vertex(x), x == state, x in self.machine.accept] for x, p in states]
            found["edges"] = [[list(map(place, line)), list(map(place, head)), words, place(at),
                               rule is not None and (p, q) == (state, rule[2])] for p, q, line, head, words, at in edges]
        return found

    # ---- for the page ----

    def points(self, view, out):
        axes, ranges, size = view.get("axes", ORDINARY), view["ranges"], view["size"]
        if any(axes.axes):
            raise ValueError("a tape needs ordinary axes, without p.scale")
        center = [(a + b) / 2 for a, b in ranges]
        scale = [n / (b - a) for n, (a, b) in zip(size, ranges)]

        def place(p):
            return [(v - c) * s for v, c, s in zip(p, center, scale)]
        cells, rows, more = array("f"), [], {}
        patience = 60 if view.get("still") else _PATIENCE         # a saved page can't ask again

        def add(k, state, head, y, runs, a, b, several):
            """A row with the cells from a to b. Each run ends with a cell that stands for as many as several says."""
            for x0, x1, sign in zip(*[iter(runs)] * 3):
                x0, x1 = max(x0, a), min(x1 + several - 1, b)
                if x0 <= x1:
                    (left, up), (right, _) = place(((x0 - 0.5 - shift) * wide, y)), place(((x1 + 0.5 - shift) * wide, y))
                    cells.extend((left, right, up, sign))
            rows.append([*place(((head - shift) * wide, y)), _vertex(self.machine.states[state]), k])
        if self.at is None:
            shift, wide, every = 0, 1, _power(1 / scale[1])                # rows and columns of less than a pixel are left out
            last, low, high, done = self._visible(ranges, every, _power(1 / scale[0]), patience, add)
            total = self.run.last
            bottom = -last + 0.5 - every
            if not done:
                more.update(more=True, end="working on it")
            elif total is None or last + every <= total:          # it goes on below
                more["end"] = ""
            elif self.run.full:
                bottom, more["end"] = -total - 0.5, _FULL
            elif self.run.halted:
                bottom, more["end"] = -total - 0.5, f"halts after {total} step{'' if total == 1 else 's'}"
            else:
                bottom, more["end"] = -total - 0.5, "still running"
        else:
            every = 1
            wanted = min(_FARTHEST, floor(_real(self.at) + 0.5)) if _real(self.at) > 0 else 0
            now = self.run.go(wanted, patience)
            k, state, head = now[:3]
            wanted = wanted if self.run.last is None else min(wanted, self.run.last)
            low, n = self._part(head, *now[3:5])
            high, shift = low + n - 1, low + (n - 1) / 2
            wide = min(1.0, self._wide() / n)                       # many cells are smaller, so that all fit in the view
            tall = max(wide, _LOWEST)
            several = _power(1 / (scale[0] * wide))                 # cells of less than a pixel are left out
            add(k, state, head, 0.0, self.run.cells(low // several * several, high, several), low, high, several)
            shown = [place(((low - 0.5 - shift) * wide, tall / 2)), place(((high + 0.5 - shift) * wide, -tall / 2))]
            more.update(one=self._one(now, wanted, place), more=self.run.last is None and k < wanted, size=[wide, tall])
        if self.at is None:
            shown = [place((low - 0.5, 0.5)), place((high + 0.5, bottom))]
        return dict(more, center=center, scale=scale, cells=out.add(cells.tobytes()), rows=rows, every=every, area=shown)

    def _visible(self, ranges, every, wide, patience, add):
        """Add the rows in the view and around it. The answer is the last of them, the cells from where to where the tape was
        used until then, as far as they are in the view, and whether that is all."""
        (x0, x1), (y0, y1) = ranges
        room, block = (y1 - y0) / 2, wide * _power(2 * (x1 - x0) / wide + 1) * 2
        # The cells of a row are kept for a window that is wider than the view, so that moving a bit takes no work.
        window = (wide, floor(x0 / block) * block - block, floor(x1 / block) * block + 2 * block)
        if window != self._window:
            self._window, self._rows = window, {}
        _, a, b = window
        first, until = max(0, floor(-y1 - room)) // every * every, max(0, floor(-y0 + room) + 2)
        kept, start, done, last, low, high = {}, time.perf_counter(), True, 0, 0, 0
        for k in range(first, until, every):
            if self.run.last is not None and k > self.run.last:
                break
            if k not in self._rows:
                left = patience - (time.perf_counter() - start)
                now = self.run.go(k, max(0.0, left))
                if now[0] < k:
                    done = now[6] or now[7]                                 # it halted, or there is more to work out
                    break
                self._rows[k] = now[1:5] + (self.run.cells(a, b, wide),)
            state, head, low, high, runs = kept[k] = self._rows[k]
            last = k
            add(k, state, head, -k, runs, a, b, wide)
        if done or len(self._rows) > 20_000:
            self._rows = kept
        return last, max(low, a), max(min(high, b), max(low, a)), done

    def some_points(self, ranges, axes):
        if self.at is not None:
            half = self._wide() / 2
            top = self.diagram[2] + 0.8 if self.diagram else 2.6
            return [[-half, half], [-2.4, top]]
        wide = self.high - self.low + 1                   # with room for the numbers, the legend and how it ends
        return [[self.low - max(1.5, 0.12 * wide), self.high + max(0.5, 0.18 * wide * self.uneven)],
                [1.5 + 0.02 * self.many, -1.05 * self.many - 1]]


def _power(x):
    """The largest power of 2 up to x, and at least 1."""
    return 2**max(0, floor(log2(x))) if x > 1 else 1


class _Run:
    """A machine that runs in C++. It goes to any step, and keeps only a few moments of the past, so there is no limit."""

    def __init__(self, machine, tape, steps):
        if Tape is None:
            raise RuntimeError("tapes need a newer version of ashmath's C++ core. Run pip install -e . in ashmath's folder")
        self.signs, table, cells, state = machine._ready(tape)
        n, rules = len(self.signs), array("i")
        for rule in table:
            rules.extend((-1, 0, 0) if rule is None else (rule[0], rule[1], rule[2] // n))
        self._tape = Tape(rules.tobytes(), n, array("H", cells).tobytes(), state // n)
        self.last, self.halted, self.full = None, False, False              # the last step, if that is known, and if it halts there
        if steps is None:
            self.go(_SOON)
        else:
            self.last = self.go(min(_count(steps, "steps"), _FARTHEST))[0]

    def go(self, step, seconds=-1):
        """(step, state, head, low, high, what it reads, has it halted?, is the tape too long?) at a step, or as far as it gets in some seconds."""
        found = self._tape.go(step if self.last is None else min(step, self.last), seconds)
        if found[6] or found[7]:
            self.last, self.halted, self.full = found[0], *found[6:]
        return found

    def cells(self, a, b, every):
        """(from, to, sign) for equal cells in a row, one after the other. It looks at every so many of them."""
        found = array("d")
        found.frombytes(self._tape.runs(a, b, every))
        return found
