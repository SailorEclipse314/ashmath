"""Plot.tape: the tape of a Turing machine, all steps below each other or one at a time."""

from array import array
from math import floor, hypot

from ..computability_theory.turing import TuringMachine
from ..core.state import _Live
from .axes import ORDINARY
from .layers import Layer
from .shapes import _Pieces, _vertex
from .sliders import _real

__all__ = []

_TAPE = {"color": None, "opacity": 1, "label": None, "visible": True}
_MOST = 20_000
_WIDEST = 19                 # how many cells are shown at once if only one step is
_WORDS = {"L": "move left", "R": "move right", "N": "stay"}


class _TapeLayer(Layer):
    """Rows of cells with a head. In the plot each cell is 1 wide and 1 high."""

    kind, graph, _defaults = "tape", False, _TAPE

    def __init__(self, machine, tape, steps, at, states, changed, style):
        if not isinstance(machine, TuringMachine):
            raise TypeError(f"tape needs a TuringMachine, not {type(machine).__name__}")
        super().__init__(changed, style)
        signs, moments = machine._moments(tape, steps)
        if steps > _MOST:
            raise ValueError(f"steps must be {_MOST} or less")
        if at is not None and _real(at, "at") < 0:
            raise ValueError("at must be 0 or more")
        self.machine, self.at, self._signs, self.signs = machine, at, signs, [_vertex(a) for a in signs]
        self.rows = []                       # for each step the state, the head, and (from, to, sign) for equal cells in a row
        low = high = 0
        for state, head, now in moments:
            low, high = min(low, head, *(now if not self.rows else ())), max(high, head, *(now if not self.rows else ()))
            runs, start, last = [], low, 0
            for k in range(low, high + 2):
                sign = now.get(k, 0)
                if sign != last:
                    if last:
                        runs.append((start, k - 1, last))
                    start, last = k, sign
            self.rows.append((state, head, runs))
        self.low, self.high = low, high
        self.halted = (state, signs[now.get(head, 0)]) not in machine.rules
        self.uneven = at is None and len(self.rows) > 40         # square cells would be too small
        self.true_shape = not self.uneven
        self.diagram = self._diagram() if at is not None and states else None
        self._written = "Turing machine"

    def about(self):
        return dict(super().about(), signs=self.signs, all=self.at is None,
                    at=self.at.name if isinstance(self.at, _Live) and hasattr(self.at, "name") else None)

    # ---- one step ----

    def _wide(self):
        """How many cells to show if only one step is shown."""
        return max(9, min(_WIDEST, self.high - self.low + 3))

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

    def _step(self):
        return max(0, min(len(self.rows) - 1, floor(_real(self.at) + 0.5)))

    def _read_at(self, k):
        _, head, runs = self.rows[k]
        return next((sign for a, b, sign in runs if a <= head <= b), 0)

    def _one(self, k, place):
        """What to show apart from the tape. place turns places in the plot into those of the page."""
        state, _, _ = self.rows[k]
        n = self._read_at(k)
        rule = self.machine.rules.get((state, self._signs[n]))
        name = _vertex(state)
        if rule is not None:
            text = f"In {name}, read {self.signs[n]}: write {_vertex(rule[0])}, {_WORDS[rule[1]]}, go to {_vertex(rule[2])}"
        else:
            text = f"Halted in {name}" + (", which accepts" if state in self.machine.accept else "")
        found = {"text": [f"Step {k}", text], "place": place((0, -1.1))}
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
        cells, rows, every, more = array("f"), [], 1, {}
        if self.at is None:
            low, high, shift = self.low, self.high, 0
            every = max(1, floor(1 / scale[1]))               # rows that are less than a pixel high are left out
            (_, _), (y0, y1) = ranges
            room = (y1 - y0) / 2
            first = max(0, floor(-y1 - room)) // every * every
            chosen = range(first, max(first, min(len(self.rows), floor(-y0 + room) + 2)), every)
            bottom = -len(self.rows) + 0.5
            if self.halted:
                more["end"] = f"halts after {len(self.rows) - 1} step{'' if len(self.rows) == 2 else 's'}"
            else:
                more["end"] = "still running"
        else:
            k, n = self._step(), self._wide()
            head = self.rows[k][1]
            # A short tape stays where it is. Of a long one, the part around the head is shown.
            low = head - n // 2 if self.high - self.low + 1 > _WIDEST else (self.low + self.high - n + 1) // 2
            high, shift, chosen, bottom = low + n - 1, low + (n - 1) / 2, [k], -0.5
            more["one"] = self._one(k, place)
        for k in chosen:
            state, head, runs = self.rows[k]
            y = 0.0 if self.at is not None else -k
            for a, b, sign in runs:
                a, b = max(a, low), min(b, high)
                if a <= b:
                    (x0, y0), (x1, _) = place((a - 0.5 - shift, y)), place((b + 0.5 - shift, y))
                    cells.extend((x0, x1, y0, sign))
            rows.append([*place((head - shift, y)), _vertex(state), k])
        return dict(more, center=center, scale=scale, cells=out.add(cells.tobytes()), rows=rows, every=every,
                    area=[place((low - 0.5 - shift, 0.5)), place((high + 0.5 - shift, bottom))])

    def some_points(self, ranges, axes):
        if self.at is not None:
            half = self._wide() / 2
            top = self.diagram[2] + 0.8 if self.diagram else 2.6
            return [[-half, half], [-2.4, top]]
        wide = self.high - self.low + 1
        many = len(self.rows)                             # with room for the numbers, the legend and how it ends
        return [[self.low - max(1.5, 0.12 * wide), self.high + max(0.5, 0.18 * wide * self.uneven)], [1.5 + 0.02 * many, -1.05 * many - 1]]
