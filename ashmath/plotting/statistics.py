"""Layers for statistics: distributions, areas, histograms, bars, box plots and fitted curves."""

from array import array

from ..core.float_functions import ceil, floor, isfinite, log10
from ..core.functions import sqrt
from ..core.num import Num
from ..core.state import _Live, LIBRARY
from ..fitting.curves import curve_fit, polyfit
from ..statistics.regression import linear_regression
from .axes import ORDINARY
from .drawing import _Function, _names_of
from .layers import _CurveLayer, _ends, _grid, _listed_all, _small_floats, _SURFACE, _SurfaceLayer, Layer
from .sliders import _real

__all__ = []

_FILLED = {"color": None, "fill": 0.35, "width": 1.5, "opacity": 1, "label": None, "visible": True}
_BARS_3D = {"color": None, "colors": "viridis", "limits": None, "opacity": 1, "light": True,
            "label": None, "visible": True}
_NONE = float("nan")
_MOST_BARS = 3000


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------

# How many parameters each has, at least and at most, and whether it's for counts.
_DISTRIBUTIONS = {"normal": (0, 2, False), "gamma": (1, 2, False), "beta": (2, 2, False),
                  "t": (1, 1, False), "chi_square": (1, 1, False), "f": (2, 2, False),
                  "exponential": (0, 1, False), "uniform": (0, 2, False),
                  "binomial": (2, 2, True), "poisson": (1, 1, True)}


class _Distribution:
    """A distribution by its name, with numbers or sliders as its parameters."""

    def __init__(self, name, parameters):
        if name not in _DISTRIBUTIONS:
            raise ValueError(f"the distribution must be one of {', '.join(_DISTRIBUTIONS)}")
        least, most, self.counts = _DISTRIBUTIONS[name]
        if not least <= len(parameters) <= most:
            need = f"{least}" if least == most else f"{least} to {most}"
            raise ValueError(f"{name} takes {need} parameter{'' if need == '1' else 's'}, "
                             f"not {len(parameters)}")
        self.name = name
        self.parameters = [p if isinstance(p, _Live) else Num(p) for p in parameters]
        self._density = LIBRARY[name + ("_pmf" if self.counts else "_pdf")]
        self.density = self._with(self._density)
        self.cumulative = self._with(LIBRARY[name + "_cdf"])
        self._density(Num(1) / 3, *self._numbers())      # to see mistakes now
        self._ranges = {}

    def _with(self, f):
        def with_parameters(x):
            values = list(self.parameters)
            if self.name == "binomial" and isinstance(values[0], _Live):
                values[0] = LIBRARY["floor"](values[0] + Num("0.5"))     # while a slider plays
            return f(x, *values)
        with_parameters._names = ["x"]
        return with_parameters

    def _numbers(self):
        """The parameters as they are now."""
        now = [Num(float(p)) if isinstance(p, _Live) else p for p in self.parameters]
        return [Num(round(now[0]))] + now[1:] if self.name == "binomial" and isinstance(
            self.parameters[0], _Live) else now

    def text(self):
        return f"{self.name}({', '.join(p.name if isinstance(p, _Live) else f'{float(p):.6g}' for p in self.parameters)})"

    def range(self):
        """From where to where it's worth looking at, for the sliders as they are now."""
        now = tuple(self._numbers())
        if now not in self._ranges:
            quantile = LIBRARY[self.name + "_quantile"]
            old, Num.precision = Num.precision, 10
            try:
                low, high = (float(quantile(p, *now)) for p in (0.02, 0.98))
            except (ValueError, ArithmeticError):
                low, high = 0.0, 1.0
            finally:
                Num.precision = old
            room = (high - low) / 2 or 1.0
            self._ranges = {now: (low - room, high + room)}
        return self._ranges[now]

    def chance(self, a, b):
        """The chance to be from a to b."""
        old, Num.precision = Num.precision, 15
        try:
            if self.counts:
                a = ceil(a - 1e-12) - 1
            return float(self.cumulative(Num(b)) - self.cumulative(Num(a)))
        finally:
            Num.precision = old


class _DistributionLayer(_CurveLayer):
    """The density of a distribution, or its cumulative function."""

    def __init__(self, given, show, sliders, changed, style):
        super().__init__(given.density if show == "density" else given.cumulative, 2, None, True,
                         sliders, changed, style)
        self.kind, self.distribution, self.uneven = "distribution", given, True
        self._written = given.text() if show == "density" else f"P(X <= x), {given.text()}"

    def wanted(self):
        return [self.distribution.range()]


class _JointLayer(_SurfaceLayer):
    """The density of two variables, or their cumulative function, as a surface."""

    def __init__(self, f, given, text, sliders, changed, style):
        super().__init__(f, (None, None), True, None, sliders, changed, style)
        self.kind, self.distributions, self._written, self.uneven = "distribution", given, text, True

    def wanted(self):
        return [d.range() for d in self.distributions]


def _joint(first, second, show, correlation):
    """f(x, y) for two variables, which only depend on each other if there is a correlation."""
    if correlation is None:
        f, g = (d.density if show == "density" else d.cumulative for d in (first, second))

        def both(x, y):
            return f(x) * g(y)
        return both
    if first.name != "normal" or show != "density":
        raise ValueError("correlation is only for the density of the normal distribution")
    if not -1 < _real(correlation, "correlation") < 1:
        raise ValueError("correlation must be between -1 and 1")

    def bell(x, y):
        r, (z, m, s), (w, n, t) = correlation, *[(v, *(d.parameters + [Num(0), Num(1)][len(d.parameters):]))
                                                 for v, d in ((x, first), (y, second))]
        z, w, rest = (z - m) / s, (w - n) / t, 1 - r * r
        return LIBRARY["exp"](-(z * z - 2 * r * z * w + w * w) / (2 * rest)) / (2 * Num.pi() * s * t * sqrt(rest))
    return bell


# ---------------------------------------------------------------------------
# Areas
# ---------------------------------------------------------------------------

# Where to work out f in a cell from 0 to 1, and how much each place counts (Gauss-Legendre).
_PLACES = ((0.046910077030668, 0.118463442528095), (0.230765344947158, 0.239314335249683),
           (0.5, 0.284444444444444), (0.769234655052841, 0.239314335249683),
           (0.953089922969332, 0.118463442528095))


class _AreaLayer(Layer):
    """What is between a curve and a line or another curve, or below a surface."""

    kind, graph = "area", False

    def __init__(self, f, ranges, base, dimensions, sliders, changed, style, chance=None):
        self._defaults = _FILLED if dimensions == 2 else {k: v for k, v in _SURFACE.items()
                                                          if k not in ("limits", "detail")}
        super().__init__(changed, style)
        if dimensions == 3 and "colors" not in style:
            self._style["colors"] = None
        self.dimensions, self.ranges, self.inputs = dimensions, ranges, dimensions - 1
        self.function, self.base = _Function(f, self.inputs, 1, sliders), base
        self.function.try_at(*[sum(_ends(r)) / 2 for r in ranges])
        if callable(base) and not isinstance(base, _Live):
            if len(_names_of(base)) != self.inputs:
                raise ValueError("both functions must have the same variables")
            self.below = _Function(base, self.inputs, 1, sliders)
        else:
            def flat(*x):
                return base._now() if isinstance(base, _Live) else Num(base)
            flat._names = self.function.names
            self.below = _Function(flat, self.inputs, 1, sliders)
        self.chance, self._known = chance, None      # chance: works out the label of a distribution

    def _usual_text(self):
        return self._label()

    def _values(self, f, inputs):
        return _listed_all(f.drawer.values(inputs.tobytes(), self.inputs, f.slider_values()))

    def _label(self):
        now = tuple(tuple(_ends(r)) for r in self.ranges), tuple(s.value for s in self.function.sliders.values())
        if self._known is None or self._known[0] != now:
            self._known = now, self.chance(*now[0]) if self.chance else self._integral(*now[0])
        return self._known[1]

    def _integral(self, *ranges):
        """The text with the integral, which is below 0 where the curve is lower than the line."""
        fast = self.function.fast and self.below.fast
        cells = (4000 if fast else 60) if self.inputs == 1 else (120 if fast else 8)
        found = [self._sums(ranges, n) for n in (cells, cells * 3 // 4 + 1)]
        (total, size), (_, other_size) = found
        off = abs(size - other_size)
        # Where it doesn't settle, as at a pole, there may be no integral at all.
        value = None if not off <= 0.01 * size else \
            0 if abs(total) < 1e-13 * size else total
        value = None if value is None else f"about {value:.3g}" if off > 1e-4 * size else f"{value:.4g}"
        text = self.function.text()
        if callable(self.base) and not isinstance(self.base, _Live):
            other = self.below.text()
            text = f"{text} - {f'({other})' if set(' ') & set(other) else other}"
        elif isinstance(self.base, _Live) or Num(self.base) != 0:
            text = f"{text} - {self.base.name if isinstance(self.base, _Live) else f'{float(self.base):g}'}"
        where = ", ".join(f"{name} from {a:.4g} to {b:.4g}"
                          for name, (a, b) in zip(self.function.names, ranges))
        return f"{text}, {where}" if value is None else f"integral of {text}, {where}: {value}"

    def _sums(self, ranges, cells):
        """The integrals of the difference and of its size, with this many cells each way."""
        places, sizes = [], []
        for a, b in ranges:
            h = (b - a) / cells
            places.append([a + h * (k + at) for k in range(cells) for at, _ in _PLACES])
            sizes.append([h * size for _ in range(cells) for _, size in _PLACES])
        if self.inputs == 1:
            inputs, each = array("d", places[0]), sizes[0]
        else:
            inputs = array("d", [v for x in places[0] for y in places[1] for v in (x, y)])
            each = [p * q for p in sizes[0] for q in sizes[1]]
        parts = [size * (v - w) for size, v, w in zip(each, self._values(self.function, inputs),
                                                      self._values(self.below, inputs))]
        return sum(parts), sum(map(abs, parts))

    def points(self, view, out):
        return (self._flat if self.dimensions == 2 else self._solid)(view, out)

    def _flat(self, view, out):
        axes, shown, size = view.get("axes", ORDINARY), view["ranges"], view["size"]
        a, b = (axes.shown(0, v) for v in _ends(self.ranges[0]))
        room = (shown[0][1] - shown[0][0]) / 2
        a, b = max(a, shown[0][0] - room), min(b, shown[0][1] + room)
        frame = {"center": [sum(r) / 2 for r in shown],
                 "scale": [n / (r[1] - r[0]) for n, r in zip(size, shown)], "label": self.text()}
        shape, line = array("f"), array("f")
        if a < b:
            fast = self.function.fast and self.below.fast
            n = (1500 if fast else 200) // (3 if view["rough"] else 1)
            places = [a + (b - a) * k / n for k in range(n + 1)]
            numbers = array("d", places if axes is ORDINARY or not axes.axes[0]
                            else [axes.number(0, v) for v in places])
            ends = _ends(self.ranges[0])
            numbers = array("d", [min(max(v, ends[0]), ends[1]) for v in numbers])
            top = axes.places(1, self._values(self.function, numbers))
            low = axes.places(1, self._values(self.below, numbers))
            edge = axes.shown(1, 0) if axes.axes[1] else 0        # a log axis has no 0
            low = [edge if v != v and t == t else v for t, v in zip(top, low)]
            far = 4 * (shown[1][1] - shown[1][0])
            lowest, highest = shown[1][0] - far, shown[1][1] + far

            def place(x, y):
                return ((x - frame["center"][0]) * frame["scale"][0],
                        (min(max(y, lowest), highest) - frame["center"][1]) * frame["scale"][1])
            run = []
            for x, t, l in list(zip(places, top, low)) + [(0, _NONE, _NONE)]:
                if t == t and l == l:
                    run.append((x, t, l))
                    continue
                if len(run) > 1:
                    for x, t, l in run:
                        shape.extend(place(x, t))
                    for x, t, l in reversed(run):
                        shape.extend(place(x, l))
                    shape.extend((_NONE, _NONE))
                    for x, t, l in (run[0], run[-1]):
                        line.extend(place(x, t) + place(x, l) + (_NONE, _NONE))
                run = []
        return dict(frame, fill=out.add(shape.tobytes()), points=out.add(line.tobytes()))

    def _solid(self, view, out):
        """The surface, the one below it, and the walls between them."""
        axes, shown = view.get("axes", ORDINARY), view["ranges"]
        frame = {"center": [sum(r) / 2 for r in shown], "scale": [2 / (r[1] - r[0]) for r in shown],
                 "label": self.text()}
        n = (24 if view["rough"] else 70) if self.function.fast and self.below.fast else 12
        ranges = [_ends(r) for r in self.ranges]
        inputs = array("d")
        inputs.frombytes(_grid(ranges, n))
        steps = [axes.places(d, [a + (b - a) * k / n for k in range(n + 1)]) for d, (a, b) in enumerate(ranges)]
        steps = [[(v - frame["center"][d]) * frame["scale"][d] for v in c] for d, c in enumerate(steps)]
        layers = [[(v - frame["center"][2]) * frame["scale"][2] for v in axes.places(2, self._values(f, inputs))]
                  for f in (self.function, self.below)]
        xs, ys = steps
        vertices, corners, lines = array("f"), array("I"), array("I")

        def sheet(points, normals, columns, rows):
            first = len(vertices) // 6
            for p, m in zip(points, normals):
                vertices.extend(p + m)
            for i in range(columns):
                for j in range(rows):
                    q = [first + (i + s) * (rows + 1) + j + t for s, t in ((0, 0), (1, 0), (0, 1), (1, 1))]
                    if all(vertices[6 * k + 2] == vertices[6 * k + 2] for k in q):
                        corners.extend((q[0], q[1], q[2], q[1], q[3], q[2]))
        for heights in layers:
            points, normals = [], []
            for i, x in enumerate(xs):
                for j, y in enumerate(ys):
                    def at(p, q):
                        return heights[min(max(p, 0), n) * (n + 1) + min(max(q, 0), n)]
                    points.append((x, y, at(i, j)))
                    slopes = [(at(i + 1, j) - at(i - 1, j)) / ((xs[min(i + 1, n)] - xs[max(i - 1, 0)]) or 1),
                              (at(i, j + 1) - at(i, j - 1)) / ((ys[min(j + 1, n)] - ys[max(j - 1, 0)]) or 1)]
                    normals.append((-slopes[0], -slopes[1], 1.0))
            sheet(points, normals, n, n)
        top, low = layers
        for i, side in ((0, -1.0), (n, 1.0)):
            for way in range(2):
                places = [i * (n + 1) + k if way == 0 else k * (n + 1) + i for k in range(n + 1)]
                points = [((xs[i], ys[k]) if way == 0 else (xs[k], ys[i])) + (heights[p],)
                          for heights in (low, top) for k, p in enumerate(places)]
                sheet(points, [(side, 0.0, 0.0) if way == 0 else (0.0, side, 0.0)] * len(points), 1, n)
        mesh = self._style["mesh"]
        if mesh:
            every = max(1, round(n / mesh))
            for i in range(0, n + 1, every):
                for k in range(n):
                    lines.extend((i * (n + 1) + k, i * (n + 1) + k + 1, k * (n + 1) + i, (k + 1) * (n + 1) + i))
        return dict(frame, vertices=out.add(vertices.tobytes()), corners=out.add(corners.tobytes()),
                    lines=out.add(lines.tobytes()))

    def some_points(self, ranges, axes):
        ends = [_ends(r) for r in self.ranges]
        n = 200 if self.inputs == 1 else 20
        if self.inputs == 1:
            inputs = array("d", [ends[0][0] + (ends[0][1] - ends[0][0]) * k / n for k in range(n + 1)])
        else:
            inputs = array("d")
            inputs.frombytes(_grid(ends, n))
        values = [v for f in (self.function, self.below) for v in self._values(f, inputs)]
        values = [v for v in axes.places(self.inputs, values) if isfinite(v)]
        return [list(axes.sight(d, *r)) for d, r in enumerate(ends)] + [values]


# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------

class _BarsLayer(Layer):
    """Bars from 0 to some height: in 2D rectangles, in 3D boxes."""

    kind, graph, uneven = "bars", False, True
    names = None                          # what to write below them, as [[place, text], ...]

    def __init__(self, dimensions, changed, style):
        self._defaults = dict(_FILLED, fill=0.6) if dimensions == 2 else _BARS_3D
        super().__init__(changed, style)
        self.dimensions = dimensions

    def bars(self, ranges=None):
        """(from, to) for each axis of the ground, and then the height, for each bar. ranges are the
        numbers that can be seen, or None."""
        raise NotImplementedError

    def _places(self, axes, ranges=None):
        """The bars with places on the axes: (from, to) for each axis."""
        bars = self.bars(ranges)
        ground = self.dimensions - 1
        columns = [axes.places(d, [bar[d][end] for bar in bars]) for d in range(ground) for end in (0, 1)]
        tops = axes.places(ground, [float(bar[ground]) for bar in bars])
        base = axes.shown(ground, 0.0)
        return [tuple((columns[2 * d][k], columns[2 * d + 1][k]) for d in range(ground)) + ((base, top),)
                for k, top in enumerate(tops) if top == top], [bar[ground] for bar, top in zip(bars, tops) if top == top]

    def points(self, view, out):
        axes, shown = view.get("axes", ORDINARY), view["ranges"]
        flat, unit = self.dimensions == 2, view["size"] if self.dimensions == 2 else [2] * 3
        center = [sum(r) / 2 for r in shown]
        scale = [n / (r[1] - r[0]) for n, r in zip(unit, shown)]
        numbers = [(axes.number(d, a - (b - a) / 2), axes.number(d, b + (b - a) / 2)) if axes.axes[d] else
                   (a - (b - a) / 2, b + (b - a) / 2) for d, (a, b) in enumerate(shown[:-1])]
        places, heights = self._places(axes, numbers)

        def move(d, v):
            return max(-1e6, min(1e6, (v - center[d]) * scale[d]))
        frame = {"center": center, "scale": scale}
        if flat:
            shape = array("f")
            for (a, b), (low, top) in places:
                a, b, low, top = move(0, a), move(0, b), move(1, low), move(1, top)
                shape.extend((a, low, a, top, b, top, b, low, a, low, _NONE, _NONE))
            place = out.add(shape.tobytes())
            if self.names:
                frame["names"] = [[axes.places(0, [x])[0], text] for x, text in self.names]
            return dict(frame, fill=place, points=place)
        vertices, corners, values = array("f"), array("I"), array("f")
        for bar, height in zip(places, heights):
            box = [(move(d, a), move(d, b)) for d, (a, b) in enumerate(bar)]
            for d in range(3):
                e, f = (d + 1) % 3, (d + 2) % 3
                for side in (0, 1):
                    first = len(vertices) // 6
                    for s, t in ((0, 0), (1, 0), (0, 1), (1, 1)):
                        p, m = [0.0] * 3, [0.0] * 3
                        p[d], p[e], p[f], m[d] = box[d][side], box[e][s], box[f][t], 2.0 * side - 1
                        vertices.extend(p + m)
                    corners.extend((first, first + 1, first + 2, first + 1, first + 3, first + 2))
            values.extend([height] * 24)
        return dict(frame, vertices=out.add(vertices.tobytes()), corners=out.add(corners.tobytes()),
                    values=out.add(_small_floats(values)))

    def some_points(self, ranges, axes):
        places, _ = self._places(axes)
        return [[v for bar in places for v in bar[d] if isfinite(v)] for d in range(self.dimensions)]


class _GivenBars(_BarsLayer):
    """p.bars(): bars with heights that the user gives."""

    def __init__(self, places, heights, thick, changed, style):
        super().__init__(len(places) + 1, changed, style)
        heights = [v if isinstance(v, _Live) else _real(v, "a height") for v in heights]
        if any(len(c) != len(heights) for c in places):
            raise ValueError("there must be a height for every bar")
        if not heights:
            raise ValueError("there are no bars")
        thick = _real(thick, "thick")
        if not 0 < thick <= 1:
            raise ValueError("thick must be above 0, and at most 1")
        self.heights, self.ground = heights, []
        for d, given in enumerate(places):
            if any(isinstance(v, str) for v in given):
                if d or len(places) > 1:
                    raise ValueError("in 3D the bars need numbers for their places")
                self.names = [[k + 1, str(v)] for k, v in enumerate(given)]
                given = range(1, len(given) + 1)
            given = [_real(v, "a place") for v in given]
            different = sorted(set(given))
            apart = min((b - a for a, b in zip(different, different[1:])), default=1.0)
            self.ground.append([(v - apart * thick / 2, v + apart * thick / 2) for v in given])
        self._written = f"{len(heights)} bar{'' if len(heights) == 1 else 's'}"

    def bars(self, ranges=None):
        return [(*ground, float(h)) for *ground, h in zip(*self.ground, self.heights)]


class _CountLayer(_BarsLayer):
    """The chance of each whole number, or in 3D of each pair of them."""

    def __init__(self, given, changed, style, text):
        super().__init__(len(given) + 1, changed, style)
        self.kind, self.distributions, self._written = "distribution", given, text
        self.functions = [_Function(d.density, 1, 1, _Sliders(d.parameters)) for d in given]

    def bars(self, ranges=None):
        all_ = []
        for d, (given, f) in enumerate(zip(self.distributions, self.functions)):
            low, high = given.range()
            if ranges is not None:
                low, high = (ranges[d][0], ranges[d][1]) if self.dimensions == 2 else \
                    (max(low, ranges[d][0]), min(high, ranges[d][1]))
            low, high = max(0, ceil(low)), floor(high)
            step = max(1, (high - low) // (_MOST_BARS if self.dimensions == 2 else 60))
            places = array("d", range(low, high + 1, step))
            values = _listed_all(f.drawer.values(places.tobytes(), 1, f.slider_values()))
            all_.append([((k - 0.4 * step, k + 0.4 * step), v) for k, v in zip(places, values) if v > 0])
        if len(all_) == 1:
            return all_[0]
        return [(x, y, p * q) for x, p in all_[0] for y, q in all_[1]]


class _Sliders(dict):
    """The sliders among some parameters, by name."""

    def __init__(self, parameters):
        super().__init__((p.name, p) for p in parameters if isinstance(p, _Live))


class _HistogramLayer(_BarsLayer):
    """How many of the numbers are in each interval, or in each rectangle."""

    kind = "histogram"

    def __init__(self, data, bins, density, cumulative, changed, style):
        super().__init__(len(data) + 1, changed, style)
        data = [[_real(v, "the data") for v in c] for c in data]
        if len({len(c) for c in data}) != 1:
            raise ValueError("there must be as many x as y")
        n = len(data[0])
        if not n:
            raise ValueError("a histogram needs data")
        if cumulative and len(data) > 1:
            raise ValueError("cumulative is only for a histogram of one variable")
        each = bins if len(data) > 1 and isinstance(bins, tuple) and len(bins) == 2 else [bins] * len(data)
        self.edges = [_edges(c, b, len(data)) for c, b in zip(data, each)]
        counts = {}
        for point in zip(*data):
            cell = tuple(_cell(edges, v) for edges, v in zip(self.edges, point))
            if None not in cell:
                counts[cell] = counts.get(cell, 0) + 1
        self.counts, found = counts, []
        if len(data) == 1:
            total = 0
            for k, pair in enumerate(zip(self.edges[0], self.edges[0][1:])):
                count = counts.get((k,), 0)
                total += count
                height = (total / n if density else total) if cumulative else \
                    count / n / (pair[1] - pair[0]) if density else count
                found.append((pair, float(height)))
        else:
            for cell, count in sorted(counts.items()):
                sides = [(edges[k], edges[k + 1]) for edges, k in zip(self.edges, cell)]
                size = (sides[0][1] - sides[0][0]) * (sides[1][1] - sides[1][0])
                found.append((*sides, float(count / n / size if density else count)))
        self.found = found
        self._written = f"{n} number{'' if n == 1 else 's'}" if len(data) == 1 else f"{n} points"

    def bars(self, ranges=None):
        return self.found


def _cell(edges, v):
    """Which interval v is in: the lower end counts, and so does the last of all. None outside."""
    if not edges[0] <= v <= edges[-1]:
        return None
    low, high = 0, len(edges) - 1
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if edges[middle] <= v else (low, middle)
    return low


def _edges(values, bins, variables):
    """The ends of the intervals. Without bins they're round numbers, by the rule of Freedman and
    Diaconis: the width goes with the spread of the middle half of the data."""
    if isinstance(bins, (list, tuple)):
        edges = [_real(v, "bins") for v in bins]
        if len(edges) < 2 or any(not a < b for a, b in zip(edges, edges[1:])):
            raise ValueError("bins must be how many, or the ends of the intervals from low to high")
        return edges
    values = sorted(values)
    n, low, high = len(values), values[0], values[-1]
    if bins is not None:
        if isinstance(bins, bool) or not isinstance(bins, int) or not 1 <= bins <= 2000:
            raise ValueError("bins must be a whole number from 1 to 2000, or a list with the ends")
        if low == high:
            low, high = low - 0.5, high + 0.5
        return [low + (high - low) * k / bins for k in range(bins)] + [high]
    if low == high:
        return [low - 0.5, high + 0.5]
    middle = values[(3 * n) // 4] - values[n // 4]
    width = 2 * middle / n ** (1 / 3 if variables == 1 else 1 / 4)
    most = 200 if variables == 1 else 40
    width = max(width or (high - low) / (1 + log10(n) * 3.32), (high - low) / most)
    if all(v == int(v) for v in values) and (width < 1.5 or high - low <= 20):         # whole numbers: one bar for each
        first = int(low)
        return [first - 0.5 + k for k in range(int(high) - first + 2)] if high - low <= 1000 else \
            _edges(values, most, variables)
    size = 10.0 ** floor(log10(width))
    width = min((m * size for m in (1, 2, 2.5, 5, 10)), key=lambda w: abs(log10(w / width)))
    first = floor(low / width + 1e-9)
    count = max(1, ceil(high / width - 1e-9) - first)
    return [(first + k) * width for k in range(count + 1)]


# ---------------------------------------------------------------------------
# Box plots
# ---------------------------------------------------------------------------

class _BoxLayer(Layer):
    """For each list of numbers: a box for the middle half, a line for the median, whiskers, and
    dots for the numbers that are far away."""

    kind, graph, uneven, dimensions = "box plot", False, True, 2

    def __init__(self, groups, names, changed, style):
        self._defaults = dict(_FILLED, size=6)
        super().__init__(changed, style)
        self.groups = []
        for values in groups:
            values = sorted(_real(v, "the data") for v in values)
            if not values:
                raise ValueError("a box plot needs data for each box")
            quarters = [_quantile(values, p) for p in (0.25, 0.5, 0.75)]
            reach = 1.5 * (quarters[2] - quarters[0])
            near = [v for v in values if quarters[0] - reach <= v <= quarters[2] + reach]
            self.groups.append((near[0], *quarters, near[-1],
                                [v for v in values if not near[0] <= v <= near[-1]]))
        if names is not None and len(names) != len(self.groups):
            raise ValueError("there must be a name for every box")
        self.names = [[k + 1, str(name)] for k, name in enumerate(names or [])]
        self._written = f"{len(self.groups)} box{'' if len(self.groups) == 1 else 'es'}"

    def points(self, view, out):
        axes, shown = view.get("axes", ORDINARY), view["ranges"]
        center = [sum(r) / 2 for r in shown]
        scale = [n / (r[1] - r[0]) for n, r in zip(view["size"], shown)]

        def at(x, y):
            return [(v - c) * s for v, c, s in zip((axes.places(0, [x])[0], axes.places(1, [y])[0]), center, scale)]
        shape, line, dots = array("f"), array("f"), []
        for k, (low, first, middle, last, high, far) in enumerate(self.groups, 1):
            box = [(k - 0.3, first), (k - 0.3, last), (k + 0.3, last), (k + 0.3, first), (k - 0.3, first)]
            for x, y in box:
                shape.extend(at(x, y))
            shape.extend((_NONE, _NONE))
            for piece in (box, [(k - 0.3, middle), (k + 0.3, middle)], [(k, first), (k, low)], [(k, last), (k, high)],
                          [(k - 0.12, low), (k + 0.12, low)], [(k - 0.12, high), (k + 0.12, high)]):
                for x, y in piece:
                    line.extend(at(x, y))
                line.extend((_NONE, _NONE))
            dots += [at(k, v) for v in far]
        return {"center": center, "scale": scale, "fill": out.add(shape.tobytes()), "points": out.add(line.tobytes()),
                "marks": [d for d in dots if all(isfinite(v) for v in d)],
                "names": [[axes.places(0, [x])[0], text] for x, text in self.names]}

    def some_points(self, ranges, axes):
        values = [v for low, *_, high, far in self.groups for v in [low, high] + far]
        return [axes.places(0, [0.4, len(self.groups) + 0.6]), [v for v in axes.places(1, values) if v == v]]


def _quantile(values, p):
    """As in ashmath.quantile, for sorted floats."""
    place = p * (len(values) - 1)
    k = min(int(place), len(values) - 2) if len(values) > 1 else 0
    return values[k] + (values[k + 1] - values[k]) * (place - k) if len(values) > 1 else values[0]


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------

def _good(gaps, ys):
    """R squared: the part of the variance that a fit explains, as text."""
    middle = sum(ys) / len(ys)
    whole = sum((y - middle) ** 2 for y in ys)
    if not whole:
        return ""
    return f", R\u00b2 = {float(1 - sum(g * g for g in gaps) / whole):.4g}"


def _fit(numbers, by, start):
    """(the fitted function, what found it, R squared as text). by is a degree or a function."""
    *places, ys = [[Num(_exact(v)) for v in c] for c in numbers]
    if len({len(c) for c in places + [ys]}) != 1:
        raise ValueError("the lists must be equally long")
    inputs = len(places)
    if not callable(by):
        if start is not None:
            raise ValueError("start is for fitting a function, not a polynomial")
        if isinstance(by, bool) or not isinstance(by, int) or not 0 <= by <= 20:
            raise ValueError("a fit needs the degree of a polynomial, from 0 to 20, or a function with "
                             "parameters")
        if inputs == 1:
            found = polyfit(places[0], ys, by)
            terms = [((k,), c) for k, c in enumerate(found.coefficients)]
        else:
            powers = [(i, k - i) for k in range(by + 1) for i in range(k, -1, -1)]
            if by == 0:
                found, values = None, [sum(ys, Num(0)) / len(ys)]
            else:
                rows = [[x ** i * y ** j for i, j in powers[1:]] for x, y in zip(*places)]
                found = linear_regression(rows, ys)
                values = found.coefficients
            terms = list(zip(powers, values))

        def f(*x):
            total = Num(0)
            for powers, c in reversed(terms):
                for v, k in zip(x, powers):
                    if k:
                        c = c * (v ** k if k > 1 else v)
                total = total + c
            return total
        f._names = ["x", "y"][:inputs]
    else:
        names = _names_of(by)
        if len(names) <= inputs:
            raise ValueError(f"the function needs {'x' if inputs == 1 else 'x, y'} and then its parameters")
        if start is None:
            start = [1] * (len(names) - inputs)
        if inputs == 1:
            found = curve_fit(by, places[0], ys, start, precision=15)
        else:                                  # by the numbers of the points
            def at(k, *parameters):
                return by(*[c[int(k)] for c in places], *parameters)
            at._names = ["k"] + names[inputs:]
            found = curve_fit(at, list(range(len(ys))), ys, start, precision=15)
        parameters = [Num(p) for p in found.parameters]

        def f(*x):
            return by(*x, *parameters)
        f._names = names[:inputs]
    gaps = [f(*x) - y for *x, y in zip(*places, ys)]
    return f, found, _good(gaps, ys)


def _exact(v):
    return v._value if isinstance(v, _Live) else v
