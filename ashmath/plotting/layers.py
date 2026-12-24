"""What a plot can hold: curves, surfaces and points. levels.py has the rest."""

from array import array
from math import log10

from ..calculus.piecewise import _Piecewise
from ..core.num import Num
from ..core.state import _Live
from ..core.vector import Vector
from .axes import ORDINARY
from .coordinates import _moved
from .drawing import _Function
from .sliders import _real

__all__ = []

COLOR_MAPS = ("viridis", "plasma", "turbo", "coolwarm", "gray")

# The styles each kind of layer has, with what they are if you don't say.
_CURVE = {"color": None, "width": 2.5, "opacity": 1, "dash": "solid", "label": None, "visible": True}
_SURFACE = {"color": None, "colors": "viridis", "opacity": 1, "mesh": 16, "light": True,
            "limits": None, "detail": 1, "label": None, "visible": True}
_HEAT = {"colors": "viridis", "limits": None, "scale": "normal", "opacity": 1, "show": "slices",
         "smooth": True, "detail": 1, "label": None, "visible": True}
_EQUATION = {"color": None, "colors": None, "opacity": 1, "light": True, "detail": 1, "label": None,
             "visible": True}
_CONTOURS = {"color": None, "colors": "viridis", "limits": None, "width": 2, "opacity": 1,
             "filled": False, "labels": True, "light": True, "detail": 1, "label": None,
             "visible": True}
_FIELD = {"color": None, "colors": "viridis", "limits": None, "density": 20, "length": 1, "width": 1.5,
          "head": 8, "normalize": False, "opacity": 1, "label": None, "visible": True}
_DOMAIN = {"coloring": "rings", "wheel": "rainbow", "surface": "size", "opacity": 1, "mesh": 0,
           "light": True, "detail": 1, "label": None, "visible": True}
_POINTS = {"color": None, "size": 8, "opacity": 1, "shape": "circle", "line": False, "width": 2,
           "label": None, "visible": True}          # width is also that of the error bars

_TEXT = {"color": None, "size": 13, "dot": True, "opacity": 1, "visible": True}

_CHOICES = {"dash": ("solid", "dashed", "dotted"), "shape": ("circle", "square", "cross"),
            "colors": COLOR_MAPS, "scale": ("normal", "log"), "show": ("slices", "cloud"),
            "coloring": ("phase", "rings", "tiles", "lines", "checkerboard", "brightness", "custom"),
            "wheel": ("rainbow", "soft", "blue-orange"),
            "surface": ("size", "log", "real", "imag", "flat", "sphere")}
_LIMITS = {"width": (0.1, 50), "size": (0.5, 200), "opacity": (0, 1), "mesh": (0, 200),
           "detail": (0.1, 4), "density": (1, 100), "length": (0.01, 20), "head": (0, 100),
           "lines": (1, 100), "fill": (0, 1)}


def _pair(range_, what):
    """A range as two ends, which may be sliders."""
    try:
        a, b = range_
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be two numbers, like (-5, 5)") from None
    if not _real(a, what) < _real(b, what):
        raise ValueError(f"{what} must go from a lower number to a higher one")
    return a, b


def _ends(pair):
    """The two ends as they are now."""
    return tuple(_real(v) for v in pair)


class _Bytes:
    """Collects the numbers to send to the page."""

    def __init__(self):
        self.pieces, self.length = [], 0

    def add(self, data):
        """(where the data starts, how long it is)."""
        place = self.length, len(data)
        self.pieces.append(data)
        self.length += len(data)
        return place


class Layer:
    """One thing in a plot. style() changes how it looks:

        wave = p.function(sin, color="red")
        wave.style(width=4, dash="dashed")
    """

    kind, _defaults = "", {}
    _written = None             # the text for the legend, if it isn't that of the function
    system = None               # the name of its coordinates
    complex = False             # are x and y the parts of a complex number?
    axis_names = None           # what its axes are called, if not x, y and z
    uneven = False              # do its axes have different units, so that equal ones look bad?
    follows = False             # does it only show things in the part that others chose?
    even = False                # or should they be equal, although it has a range?

    def __init__(self, changed, style):
        self._changed, self._style = changed, dict(self._defaults)
        self.more = []              # what add() was given, for Plot.save()
        self._set(style)

    def _set(self, style):
        for name, value in style.items():
            if name not in self._defaults:
                raise TypeError(f"{self.kind} has no style {name!r}, only "
                                f"{', '.join(self._defaults)}")
            if name in _CHOICES and not (name == "colors" and value is None) and value not in _CHOICES[name]:
                raise ValueError(f"{name} must be one of {', '.join(_CHOICES[name])}")
            if name in _LIMITS:
                low, high = _LIMITS[name]
                value = _real(value, name)
                if not low <= value <= high:
                    raise ValueError(f"{name} must be from {low} to {high}")
                value = int(value) if name in ("mesh", "lines") else value
            elif name in ("color", "label"):
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{name} must be text, like {name}=\"red\"")
            elif name in ("light", "line", "visible", "dots", "dot", "filled", "labels", "smooth", "normalize"):
                value = bool(value)
            elif name == "limits" and value is not None:
                value = _ends(_pair(value, "limits"))
            self._style[name] = value
            if name == "color" and value is not None and "colors" in self._defaults:
                self._style["colors"] = None          # one colour instead of a colour map
            if name == "colors" and value is not None and "color" in self._defaults:
                self._style["color"] = None

    def style(self, **changes):
        self._set(changes)
        self._changed()
        return self

    def __repr__(self):
        return f"<{self.kind} {self.text()}>"

    def wanted(self):
        """The ranges of x (and y) that a graph should be seen in, None if any will do."""
        return None

    def _takes_places(self):
        return False

    def _deep_functions(self):
        """The functions that points() uses, if this can be drawn however far one zooms in."""
        return None

    def text(self):
        return self._style.get("label") or self._written or self._usual_text()

    def _usual_text(self):
        return self.function.text()

    def about(self):
        """What the page needs to know, apart from the points."""
        # places: can add() take a place in the plot, for a double click?
        return {"places": self._takes_places(), "kind": self.kind, "label": self.text(), "style": self._style}


class _CurveLayer(Layer):
    """y = f(x), or the points f(t) for t in a range."""

    def __init__(self, f, dimensions, range_, graph, sliders, changed, style):
        self.kind = "function" if graph else "curve"
        self._defaults = dict(_CURVE, dots=True) if graph else _CURVE
        super().__init__(changed, style)
        self.graph, self.range, self.dimensions = graph, range_, dimensions
        before = 1 if graph else 0
        self.function = _Function(f, 1, dimensions, sliders, before)
        if range_ is not None:
            self.function.try_at(sum(_ends(range_)) / 2)
        self.f, self.pieces = f, None
        if graph and isinstance(f, _Piecewise) and f._sets() is not None:
            self.pieces = [_Function(g if callable(g) else (lambda x, g=g: Num(g)), 1, 2, sliders, 1)
                           for g, _ in f._sets()]

    def _deep_functions(self):
        return [self.function] + (self.pieces or []) if self.graph and self.dimensions == 2 else None

    def frame(self, view):
        """Points are sent as (x - center) * scale, so that a deep zoom still works."""
        ranges = view["ranges"]
        size = view["size"] if self.dimensions == 2 else [800] * 3
        return {"center": [(a + b) / 2 for a, b in ranges],
                "scale": [n / (b - a) for n, (a, b) in zip(size, ranges)]}, size

    def points(self, view, out):
        frame, size = self.frame(view)
        axes = view.get("axes", ORDINARY)
        if self.graph:
            a, b = view["ranges"][0]
            room = (b - a) * (0.25 if view["rough"] else 0.5)    # for dragging
            a, b = wide = a - room, b + room
            if self.range is not None:
                low, high = (axes.shown(0, v) for v in _ends(self.range))
                a, b = max(a, low), min(b, high)
        else:
            a, b = _ends(self.range)
        found, jumps = [], []
        for f, a, b in self._stretches(axes, a, b) if self.pieces else [(self.function, a, b)]:
            if not a < b:
                continue
            count = (1500 if f.fast else 300) // (3 if view["rough"] else 1)
            if self.pieces:
                count = max(20, int(count * (b - a) / (wide[1] - wide[0])))
            data, breaks = f.drawer.curve(
                a, b, count, count * (20 if f.fast else 12) + 500, f.slider_values(), axes.data,
                self.graph, frame["center"], frame["scale"],
                [n * (1 if self.dimensions == 2 else 0.6) for n in size])
            found.append(data)
            numbers = array("d")
            numbers.frombytes(breaks)
            jumps += [(f, numbers[k], numbers[k + 1]) for k in range(0, len(numbers), 2)]
        gap = array("f", [float("nan")] * self.dimensions).tobytes()
        frame["points"] = out.add(gap.join(found))
        if self.graph and self._style["dots"] and not view.get("deep"):
            dots = self._ends_of_pieces(axes, a, b) if self.pieces else []
            if len(jumps) + len(dots) <= 60:             # more would hide the plot
                dots += [dot for jump in jumps for dot in self._jump(axes, *jump)]
                # Where the dots are, and whether each is filled.
                frame["dots"] = [[(x - c) * s for x, c, s in zip(places, frame["center"], frame["scale"])]
                                 + [filled] for places, filled in self._placed(axes, dots, view)]
        return frame

    def _stretches(self, axes, a, b):
        """(function, from, to) for each piece, as places on the x axis."""
        for f, (_, numbers) in zip(self.pieces, self.f._sets()):
            for start, stop in numbers._pairs():
                yield (f, a if start[0] else max(a, axes.shown(0, float(start[1]))),
                       b if stop[0] else min(b, axes.shown(0, float(stop[1]))))

    @staticmethod
    def _at(f, x):
        """f(x) as a float, NaN if it doesn't exist."""
        return _listed_all(f.drawer.values(array("d", [x]).tobytes(), 1, f.slider_values()))[1]

    def _jump(self, axes, f, before, after):
        """The dots for a jump between these places on the axis: filled for the value that the
        function has there. That can only be known for sure at a number like 3 or 0.25."""
        low, high = axes.number(0, before), axes.number(0, after)
        x = _simplest(low, high)
        left, right, here = self._at(f, low), self._at(f, high), None if x is None else self._at(f, x)
        if here is None or not abs(right - left) > 0:
            return []
        same = [abs(here - side) < 1e-3 * abs(right - left) for side in (left, right)]
        dots = [(x, left, same[0]), (x, right, same[1])]
        return dots if any(same) or here != here else dots + [(x, here, True)]

    def _ends_of_pieces(self, axes, a, b):
        """The dots where pieces start and stop, if the next one doesn't go on from there."""
        ends = {}
        for f, (_, numbers) in zip(self.pieces, self.f._sets()):
            for start, stop in numbers._pairs():
                for cut, side in ((start, 1), (stop, 0)):
                    if not cut[0]:
                        ends.setdefault(float(cut[1]), []).append(
                            (self._at(f, float(cut[1])), side, cut[2] != side))
        dots = []
        for x, found in ends.items():
            if self.range is not None and not _ends(self.range)[0] <= x <= _ends(self.range)[1]:
                continue
            while found:
                y = found[0][0]
                same = [e for e in found if abs(e[0] - y) <= 1e-9 * max(1, abs(y))] or found[:1]
                found = [e for e in found if e not in same]
                filled = any(e[2] for e in same)
                # The line goes on if it's on both sides, but a single point starts and stops
                # at once, with nothing beside it.
                alone = len(same) == 2 and all(e[2] for e in same)
                goes_on = filled and {e[1] for e in same} == {0, 1} and not alone
                if y == y and not goes_on:
                    dots.append((x, y, filled))
        return dots

    def _placed(self, axes, dots, view):
        """The dots with their places on the axes, without those far out of sight, as at a pole."""
        low, high = view["ranges"][1]
        for x, y, filled in dots:
            places = axes.places(0, [x])[0], axes.places(1, [y])[0]
            if abs(places[0]) < 1e300 and low - 2 * (high - low) < places[1] < high + 2 * (high - low):
                yield places, filled

    def some_points(self, ranges, axes):
        if self.range is not None:
            a, b = _ends(self.range)
            if self.graph:
                a, b = axes.sight(0, a, b)
        else:
            a, b = ranges[0] or axes.usual(0, -10.0, 10.0)
        if self.graph and self.range is not None and ranges[0]:
            a, b = max(a, ranges[0][0]), min(b, ranges[0][1])
        inputs = array("d", [a + (b - a) * k / 400 for k in range(401)])
        f = self.function
        found = _listed(f.drawer.values(inputs.tobytes(), 1, f.slider_values(), axes.data,
                                        1 if self.graph else 0, True), self.dimensions)
        return found if self.graph else _near(found)


class _SurfaceLayer(Layer):
    """z = f(x, y), or the points f(u, v)."""

    _defaults = _SURFACE

    def __init__(self, f, ranges, graph, color_by, sliders, changed, style):
        self.kind = "function" if graph else "surface"
        super().__init__(changed, style)
        self.graph, self.ranges, self.dimensions = graph, ranges, 3
        self.function = _Function(f, 2, 3, sliders, 2 if graph else 0)
        self.color_by = None if color_by is None else _Function(color_by, 2, 1, sliders)
        if None not in ranges:
            self.function.try_at(*[sum(_ends(r)) / 2 for r in ranges])

    def shape(self, view, out):
        """(what to send, the inputs of each corner, the ranges of the inputs or None if out of sight)."""
        shown, axes = view["ranges"], view.get("axes", ORDINARY)
        frame = {"center": [(a + b) / 2 for a, b in shown],
                 "scale": [2 / (b - a) for a, b in shown]}
        ranges = []
        for d, (given, seen) in enumerate(zip(self.ranges, shown)):
            if not self.graph:
                ranges.append(_ends(given))
                continue
            low, high = (axes.shown(d, v) for v in _ends(given)) if given is not None else seen
            ranges.append((max(low, seen[0]), min(high, seen[1])))
            if not ranges[-1][0] < ranges[-1][1]:
                return dict(frame, vertices=out.add(b""), corners=out.add(b""),
                            lines=out.add(b"")), b"", None
        size = (80 if view["rough"] else 240) if self.function.fast else (16 if view["rough"] else 48)
        cells = max(4, int(size * self._style["detail"]))
        vertices, corners, lines, inputs = self.function.drawer.surface(
            ranges[0] + ranges[1], cells, cells, self._style["mesh"], self.graph,
            self.function.slider_values(), axes.data, frame["center"], frame["scale"], [1, 1, 1])
        frame.update(vertices=out.add(vertices), corners=out.add(corners), lines=out.add(lines))
        return frame, inputs, ranges

    def points(self, view, out):
        frame, inputs, box = self.shape(view, out)
        if self.color_by is not None and box is not None:
            values = _listed_all(self.color_by.drawer.values(
                inputs, 2, self.color_by.slider_values(), view.get("axes", ORDINARY).data, 2 if self.graph else 0, False))
            frame["values"] = out.add(_small_floats(values))
        return frame

    def some_points(self, ranges, axes):
        ends = []
        for d, (given, seen) in enumerate(zip(self.ranges, ranges)):
            if given is not None:
                given = _ends(given)
                if self.graph:
                    given = axes.sight(d, *given)
            ends.append(given or seen or axes.usual(d, -5.0, 5.0))
        inputs = _grid(ends, 40 if self.function.fast else 12)
        f = self.function
        found = _listed(f.drawer.values(inputs, 2, f.slider_values(), axes.data,
                                        2 if self.graph else 0, True), 3)
        return found if self.graph else _near(found)


class _PointsLayer(Layer):
    """Data points."""

    kind, _defaults, graph = "points", _POINTS, False

    def __init__(self, coordinates, changed, style, system=None, errors=()):
        super().__init__(changed, style)
        self.dimensions, self._system = len(coordinates), system
        lists = [list(c) for c in coordinates]
        if len({len(c) for c in lists}) != 1:
            raise ValueError("there must be as many " + ", as many ".join("xyz"[:len(lists)]))
        if not lists[0]:
            raise ValueError("there are no points")
        # Sliders stay as they are, so that the points move with them.
        self.numbers = [[v if isinstance(v, _Live) else _real(v, "a coordinate") for v in c]
                        for c in lists]
        self.errors = [None if e is None else self._error(e) for e in errors]

    def _error(self, error):
        """How far an error bar goes (down, up) at each point."""
        count = len(self.numbers[0])
        listed = list(error) if isinstance(error, (list, tuple, Vector)) else [error] * count
        if len(listed) != count:
            raise ValueError("there must be an error for every point")
        pairs = []
        for e in listed:
            pair = tuple(_real(v, "an error") for v in (e if isinstance(e, (list, tuple)) else (e, e)))
            if len(pair) != 2 or min(pair) < 0:
                raise ValueError("an error must be 0 or more, or two such numbers: (down, up)")
            pairs.append(pair)
        return pairs

    def _bars(self, axes):
        """The two ends of each error bar, as places on the axes."""
        for d, pairs in enumerate(self.errors):
            if pairs is None:
                continue
            ends = []
            for side, sign in ((0, -1), (1, 1)):
                moved = [[float(v) for v in c] for c in self.numbers]
                moved[d] = [v + sign * pair[side] for v, pair in zip(moved[d], pairs)]
                ends.append(list(zip(*[axes.places(k, c) for k, c in enumerate(moved)])))
            yield from zip(*ends)

    def _deep_functions(self):
        return [] if self._system is None and not any(self.errors) else None

    def _usual_text(self):
        n = len(self.numbers[0])
        return f"{n} point{'s' if n > 1 else ''}"

    def _places(self, axes):
        numbers = [[float(v) for v in c] for c in self.numbers]
        if self._system is not None:
            numbers = _moved(self._system, numbers)
        return [axes.places(d, c) for d, c in enumerate(numbers)]

    def points(self, view, out):
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [2 / (b - a) for a, b in view["ranges"]]
        numbers = array("f", [0]) * (len(center) * len(self.numbers[0]))
        for d, places in enumerate(self._places(view.get("axes", ORDINARY))):
            numbers[d::len(center)] = array(
                "f", [v if v != v else max(-1e6, min(1e6, (v - center[d]) * scale[d])) for v in places])
        found = {"center": center, "scale": scale, "points": out.add(numbers.tobytes())}
        if any(self.errors):
            axes, sticks = view.get("axes", ORDINARY), array("f")
            for a, b in self._bars(axes):
                if all(v == v for v in b):                # a log axis may not have the lower end
                    a = [v if v == v else r[0] - 2 * (r[1] - r[0]) for v, r in zip(a, view["ranges"])]
                    for end in (a, b):
                        sticks.extend(max(-1e6, min(1e6, (v - c) * s)) for v, c, s in zip(end, center, scale))
            found["sticks"] = out.add(sticks.tobytes())
        return found

    def some_points(self, ranges, axes):
        points = [*zip(*self._places(axes)), *[p for pair in self._bars(axes) for p in pair]]
        points = [p for p in points if all(v == v for v in p)]
        return [[p[d] for p in points] for d in range(self.dimensions)]


class _TextLayer(_PointsLayer):
    """Words at a place."""

    kind, _defaults = "text", _TEXT

    def __init__(self, words, place, changed, style):
        super().__init__([[v] for v in place], changed, style)
        self.words = words

    def _usual_text(self):
        return self.words


def _near(found):
    """These points, a list for each coordinate, without the few that are far away, as near a pole."""
    limits = []
    for values in found:
        values = sorted(values)
        if len(values) < 20:
            return found
        a, b = values[len(values) // 20], values[-1 - len(values) // 20]
        limits.append((a - (b - a), b + (b - a)) if b > a else (values[0], values[-1]))
    points = [p for p in zip(*found) if all(a <= v <= b for v, (a, b) in zip(p, limits))]
    return [[p[d] for p in points] for d in range(len(found))]


def _simplest(a, b):
    """The number with the fewest digits from a to b, or None if it takes many."""
    if not a < b:
        return None
    if a <= 0 <= b:
        return 0.0
    first = -int(log10(max(abs(a), abs(b)))) - 1
    for digits in range(first, first + 8):
        x = round((a + b) / 2, digits)
        if a <= x <= b:
            return x
    return None


def _grid(ranges, n):
    """Bytes with the inputs on a grid of n by n cells."""
    inputs = array("d")
    for i in range(n + 1):
        for j in range(n + 1):
            inputs.extend(a + (b - a) * k / n for (a, b), k in zip(ranges, (i, j)))
    return inputs.tobytes()


def _listed_all(data):
    numbers = array("d")
    numbers.frombytes(data)
    return numbers


def _small_floats(values):
    """Bytes of 32-bit floats, where what is too large is infinite."""
    return array("f", [v if abs(v) < 3e38 or v != v else v * float("inf") for v in values]).tobytes()


def _listed(data, dimensions):
    """Points in bytes as a list for each coordinate, without those that don't exist."""
    numbers = _listed_all(data)
    points = [numbers[i:i + dimensions] for i in range(0, len(numbers), dimensions)]
    points = [p for p in points if all(v == v for v in p)]
    return [[p[d] for p in points] for d in range(dimensions)]


def _spread(values, trim):
    """A range that shows the values. trim leaves out the few that are far away, as near a pole."""
    values = sorted(values)
    if not values:
        return -1.0, 1.0
    low, high = values[0], values[-1]
    if trim:
        a, b = values[len(values) // 20], values[-1 - len(values) // 20]
        if high - low > 5 * (b - a) > 0:
            low, high = a, b
    room = (high - low) * 0.06 or abs(low) * 0.5 or 1.0
    return low - room, high + room
