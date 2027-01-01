"""Layers for vector fields and for the solutions of differential equations."""

from array import array

from ..core.float_functions import ceil, floor
from ..core.num import Num
from ..core.state import _Live
from ..core.vector import Vector
from .axes import ORDINARY
from .drawing import _Function, _names_of, _parts
from .layers import _CURVE, _ends, _FIELD, _listed_all, _small_floats, Layer
from .sliders import _real

__all__ = []

_ACCURACY = 1e-9


def _names(f):
    """The names of f's variables. A VectorField has them in a list."""
    names = getattr(f, "names", None)
    return list(names) if isinstance(names, (list, tuple)) else _names_of(f)


class _ArrowLayer(Layer):
    """An arrow at each place of a grid, or with slopes=True short lines."""

    graph = False

    def __init__(self, f, ranges, slopes, dimensions, sliders, changed, follow, style):
        self.kind = "slopes" if slopes else "field"
        self._defaults = dict(_FIELD, density=20 if dimensions == 2 else 9)
        if slopes:
            self._defaults.update(normalize=True, head=0, colors=None, length=0.7)
        super().__init__(changed, style)
        self.dimensions, self.ranges, self.f, self.slopes = dimensions, ranges, f, slopes
        self._follow = follow
        self._grid = {}                     # for each axis how far the arrows are apart, and where they start
        self.paths = None                   # a layer for the solutions that add() starts
        names = _names(f)
        if len(names) != dimensions:
            raise ValueError(f"this needs a function of {dimensions} variables, not {len(names)}")
        self.written = _Function(f, dimensions, dimensions - slopes, sliders)
        self.written.names = names
        whole = f
        if slopes:                          # going 1 to the right, y changes by f(x, y)
            def whole(*x):
                y = f(*x)
                return [1] + (list(y) if isinstance(y, (Vector, list, tuple)) else [y])
            whole._names = names
        self.function = _Function(whole, dimensions, dimensions, sliders)
        middle = [0.5 if r is None else sum(_ends(r)) / 2 for r in ranges]
        self.function.try_at(*middle)

    def add(self, *start):
        """Draw the path from here along the arrows, or the solution through here."""
        if len(start) != self.dimensions:
            raise ValueError(f"a place needs {self.dimensions} coordinates")
        self._follow(self, start)
        return self

    def _takes_places(self):
        return self.dimensions == 2

    def _usual_text(self):
        text = self.written.text()
        return f"slopes {text}" if self.slopes else text

    def points(self, view, out):
        axes, flat = view.get("axes", ORDINARY), self.dimensions == 2
        size = view["size"] if flat else [2, 2, 2]
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [n / (b - a) for n, (a, b) in zip(size, view["ranges"])]
        frame = {"center": center, "scale": scale}
        # In 2D the arrows are as far apart up as across. They stay where they are when the plot moves.
        places, apart = [], []
        for d, (a, b) in enumerate(view["ranges"]):
            along = size[0] / self._style["density"] if flat else 2 / self._style["density"]
            step = along / scale[d]
            room = (b - a) * 0.15 if flat else 0
            low, high = a - room, b + room
            if self.ranges[d] is not None:
                ends = [axes.shown(d, v) for v in _ends(self.ranges[d])]
                low, high = max(low, ends[0]), min(high, ends[1])
            step, start = self._start(d, a, step)
            first = ceil((low - start) / step - 1e-6)
            last = floor((high - start) / step + 1e-6)
            places.append([start + k * step for k in range(first, min(last + 1, first + 500))])
            apart.append(step * scale[d])
        frame["apart"] = min(apart)
        spots = [[]]
        for some in places:
            spots = [spot + [v] for spot in spots for v in some]
        n, f = self.dimensions, self.function
        values = _listed_all(f.drawer.values(array("d", [v for s in spots for v in s]).tobytes(), n,
                                             f.slider_values(), axes.data, n, False))
        turns = [_slopes_of_axis(axes, d, places[d]) for d in range(n)]
        arrows = []
        for k, spot in enumerate(spots):
            v = values[k * n:(k + 1) * n]
            much = sum(x * x for x in v) ** 0.5
            if not 0 < much < float("inf"):
                continue
            # The direction as it looks on the screen, with a length of 1.
            way = [x * turn[place] * s for x, turn, place, s in zip(v, turns, spot, scale)]
            long = sum(x * x for x in way) ** 0.5
            if 0 < long < float("inf"):
                arrows += [(p - c) * s for p, c, s in zip(spot, center, scale)]
                arrows += [x / long for x in way]
                arrows.append(much)
        return dict(frame, arrows=out.add(_small_floats(arrows)))

    def _start(self, d, a, step):
        """How far the arrows are apart along axis d, and the place of one of them, for a view that begins at a."""
        old = self._grid.get(d)
        if old is None or abs(old[0] - step) > 1e-9 * step:      # else the view has only moved, so they stay
            # 0 is the place of one, or the middle between two if one would be right at the edge. So there are
            # exactly as many as density says.
            edge = abs(a / step - round(a / step)) < 1e-6
            old = self._grid[d] = step, step / 2 if edge else 0.0
        return old

    def some_points(self, ranges, axes):
        return [[] if r is None else list(axes.sight(d, *_ends(r))) for d, r in enumerate(self.ranges)]


def _slopes_of_axis(axes, d, places):
    """How fast axis d goes up at each of these places on it."""
    if not axes.axes[d]:
        return dict.fromkeys(places, 1.0)
    found = {}
    for place in places:
        x = axes.number(d, place)
        small = max(abs(x), 1e-3) * 1e-5 if x == x else x
        a, b = axes.places(d, [x - small, x + small])
        found[place] = (b - a) / (2 * small)
    return found


class _PathLayer(Layer):
    """Solutions of differential equations. A trajectory shows the unknowns against each other,
    and a solution shows one of them (or two in 3D) against t."""

    def __init__(self, f, starts, against_time, part, times, time, dimensions, sliders, changed, style,
                 others=None):
        self.kind = "solution" if against_time else "trajectory"
        self._defaults = dict(_CURVE, dots=True)
        super().__init__(changed, style)
        self.against_time, self.part, self.dimensions = against_time, part, dimensions
        self.f, self.times, self.time = f, times, time
        self.others = [self] if others is None else others     # the other unknowns, same starts
        # Without times, a solution goes on as far as the plot does.
        self.graph = against_time and times is None and dimensions == 2
        self.names, self.starts, self._known = _names(f), [], {}
        for start in starts:
            self._start(start)
        probe = [_real(v) for v in self.starts[0]]
        self.size = len(probe) - against_time
        self.timed = len(self.names) == self.size + 1
        if not self.timed and (len(self.names) != self.size or against_time):
            raise ValueError(f"f must have {self.size + 1} variables, t and then one for each starting "
                             f"value, not {len(self.names)}")
        self.unknowns = self._count(probe)
        if self.size % self.unknowns:
            raise ValueError(f"f returns {self.unknowns} values, so there must be {self.unknowns} "
                             f"starting values, or a multiple of that")
        self.function = _Function(f, len(self.names), self.unknowns, sliders)
        self.function.names = self.names
        self.function.try_at(*(probe if against_time or not self.timed
                               else [self._first(times)] + probe))
        if not against_time and self.unknowns != dimensions:
            raise ValueError(f"a trajectory in a {dimensions}D plot needs {dimensions} unknowns, "
                             f"not {self.unknowns}")
        if against_time and dimensions == 3 and self.unknowns != 2:
            raise ValueError("a solution in a 3D plot needs 2 unknowns, for y and z")

    def _count(self, probe):
        """How many highest derivatives f gives."""
        x = probe if len(probe) == len(self.names) else [0.0] + probe
        for x in (x, [v + 0.1 for v in x]):              # f may not exist right at the start
            try:
                return len(_parts(self.f(*map(Num, x))))
            except (ArithmeticError, ValueError):
                pass
        return len(_parts(self.f(*map(Num, x))))

    def _start(self, start):
        start = list(start) if isinstance(start, (list, tuple, Vector)) else [start]
        start = [v if isinstance(v, _Live) else _real(v, "a starting value") for v in start]
        if self.starts and len(start) != len(self.starts[0]):
            raise ValueError(f"each start needs {len(self.starts[0])} values")
        self.starts.append(start)

    def add(self, *start):
        """One more solution, that starts here."""
        for layer in self.others:
            layer._start(start)
        self.more.append(start)
        self._changed()
        return self

    def _takes_places(self):
        return self.dimensions == 2 and self.part == 0 and self.size == (1 if self.against_time else 2)

    def _first(self, times):
        """When a trajectory is at its start."""
        if self.time is not None:
            return _real(self.time)
        a, b = _ends(times)
        return 0.0 if a <= 0 <= b else a

    def _solved(self, start, a, b):
        """(steps, from, to, tired) for this start, at least from a to b if it goes that far."""
        values = [_real(v) for v in start]
        first = values.pop(0) if self.against_time else self._first(self.times)
        a, b = min(a, first), max(b, first)
        key = tuple(values), first, tuple(self.function.slider_values()) if self.function.fast else \
            tuple(s.value for s in self.function.sliders.values())
        known = self._known.get(key)
        if known is None or a < known[0] or b > known[1]:
            if len(self._known) > 200:
                self._known.clear()
            if self.times is None:                       # so that dragging doesn't need a new one
                a, b = a - (b - a) / 2, b + (b - a) / 2
            most = 300000 if self.function.fast else 3000
            found = self.function.drawer.solve(self.timed, values, first, a, b, _ACCURACY, most,
                                               self.function.slider_values())
            self._known[key] = known = a, b, found
        return known[2]

    def _which(self):
        """The coordinates: -1 is t, and the others are unknowns."""
        if not self.against_time:
            return list(range(self.dimensions))
        return [-1, self.part] if self.dimensions == 2 else [-1, 0, 1]

    def points(self, view, out):
        axes, flat = view.get("axes", ORDINARY), self.dimensions == 2
        size = view["size"] if flat else [800] * 3
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [n / (b - a) for n, (a, b) in zip(size, view["ranges"])]
        if self.times is not None:
            a, b = _ends(self.times)
        else:
            a, b = view["ranges"][0]
            room = (b - a) * 0.3                          # for dragging
            a, b = axes.numbers(0, a - room, b + room)
        found, dots, tired = [], [], False
        for start in self.starts:
            steps, low, high, stopped = self._solved(start, a, b)
            tired = tired or stopped
            low, high = max(a, low), min(b, high)
            if low < high:
                many = len(steps) // (8 * (2 + 5 * self.size))
                count = min(max(700 if view["rough"] else 1500, 3 * many), 60000)
                found.append(self.function.drawer.path(
                    steps, self.size, low, high, self._which(), low, high, count, count * 10,
                    axes.data, center, scale, [n * (1 if flat else 0.6) for n in size]))
            if flat and self._style["dots"]:
                values = [_real(v) for v in start]
                spot = [values[0], values[1 + self.part]] if self.against_time else values[:2]
                places = [axes.places(d, [v])[0] for d, v in enumerate(spot)]
                if all(abs(v) < 1e300 for v in places):
                    dots.append([(p - c) * s for p, c, s in zip(places, center, scale)] + [True])
        gap = array("f", [float("nan")] * self.dimensions).tobytes()
        frame = {"center": center, "scale": scale, "points": out.add(gap.join(found)), "dots": dots}
        if tired:
            frame["note"] = "this takes too many steps to solve, so it stops early"
        return frame

    def some_points(self, ranges, axes):
        if self.times is not None:
            a, b = _ends(self.times)
        else:
            a, b = ranges[0] or axes.usual(0, -10.0, 10.0)
            a, b = axes.numbers(0, a, b)
        found = [[] for _ in range(self.dimensions)]
        for start in self.starts:
            steps, low, high, _ = self._solved(start, a, b)
            low, high = max(a, low), min(b, high)
            if low <= high:
                times = array("d", [low + (high - low) * k / 1000 for k in range(1001)])
                all_ = _listed_all(self.function.drawer.states(steps, self.size, low, high,
                                                               self._which(), times.tobytes()))
                for d in range(self.dimensions):
                    found[d] += axes.places(d, list(all_[d::self.dimensions]))
        points = [p for p in zip(*found) if all(abs(v) < 1e300 for v in p)]
        return [[p[d] for p in points] for d in range(self.dimensions)]

    def _usual_text(self):
        if self.against_time:
            names = self.names[1:]
            return names[self.part] + f"({self.names[0]})" if self.dimensions == 2 else \
                f"{names[0]}({self.names[0]}), {names[1]}({self.names[0]})"
        return f"trajector{'y' if len(self.starts) == 1 else 'ies'} of {self.function.text()}"
