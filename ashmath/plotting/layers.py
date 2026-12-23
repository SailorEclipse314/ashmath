"""What a plot can hold: curves, surfaces and points."""

from array import array

from ..core.state import _Live
from .drawing import _Function
from .sliders import _real

__all__ = []

COLOR_MAPS = ("viridis", "plasma", "turbo", "coolwarm", "gray")

# The styles each kind of layer has, with what they are if you don't say.
_CURVE = {"color": None, "width": 2.5, "opacity": 1, "dash": "solid", "label": None, "visible": True}
_SURFACE = {"color": None, "colors": "viridis", "opacity": 1, "mesh": 16, "light": True,
            "detail": 1, "label": None, "visible": True}
_POINTS = {"color": None, "size": 8, "opacity": 1, "shape": "circle", "line": False, "width": 2,
           "label": None, "visible": True}

_CHOICES = {"dash": ("solid", "dashed", "dotted"), "shape": ("circle", "square", "cross"),
            "colors": COLOR_MAPS}
_LIMITS = {"width": (0.1, 50), "size": (0.5, 200), "opacity": (0, 1), "mesh": (0, 200),
           "detail": (0.1, 4)}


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

    def __init__(self, changed, style):
        self._changed, self._style = changed, dict(self._defaults)
        self._set(style)

    def _set(self, style):
        for name, value in style.items():
            if name not in self._defaults:
                raise TypeError(f"{self.kind} has no style {name!r}, only "
                                f"{', '.join(self._defaults)}")
            if name in _CHOICES and value not in _CHOICES[name]:
                raise ValueError(f"{name} must be one of {', '.join(_CHOICES[name])}")
            if name in _LIMITS:
                low, high = _LIMITS[name]
                value = _real(value, name)
                if not low <= value <= high:
                    raise ValueError(f"{name} must be from {low} to {high}")
                value = int(value) if name == "mesh" else value
            elif name in ("color", "label"):
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{name} must be text, like {name}=\"red\"")
            elif name in ("light", "line", "visible"):
                value = bool(value)
            self._style[name] = value
            if name == "color" and value is not None and "colors" in self._defaults:
                self._style["colors"] = None          # one colour instead of a colour map
            if name == "colors":
                self._style["color"] = None

    def style(self, **changes):
        self._set(changes)
        self._changed()
        return self

    def __repr__(self):
        return f"<{self.kind} {self.text()}>"

    def text(self):
        return self._style["label"] or self.function.text()

    def about(self):
        """What the page needs to know, apart from the points."""
        return {"kind": self.kind, "label": self.text(), "style": self._style}


class _CurveLayer(Layer):
    """y = f(x), or the points f(t) for t in a range."""

    _defaults = _CURVE

    def __init__(self, f, dimensions, range_, graph, sliders, changed, style):
        self.kind = "function" if graph else "curve"
        super().__init__(changed, style)
        self.graph, self.range, self.dimensions = graph, range_, dimensions
        self.function = _Function(f, 1, dimensions, sliders, 1 if graph else 0)
        if range_ is not None:
            self.function.try_at(sum(_ends(range_)) / 2)

    def frame(self, view):
        """Points are sent as (x - center) * scale, so that a deep zoom still works."""
        ranges = view["ranges"]
        size = view["size"] if self.dimensions == 2 else [800] * 3
        return {"center": [(a + b) / 2 for a, b in ranges],
                "scale": [n / (b - a) for n, (a, b) in zip(size, ranges)]}, size

    def points(self, view, out):
        frame, size = self.frame(view)
        if self.graph:
            a, b = view["ranges"][0]
            room = (b - a) * (0.25 if view["rough"] else 0.5)    # for dragging
            a, b = a - room, b + room
            if self.range is not None:
                low, high = _ends(self.range)
                a, b = max(a, low), min(b, high)
            if not a < b:
                return dict(frame, points=out.add(b""))
        else:
            a, b = _ends(self.range)
        fast = self.function.fast
        count = (1500 if fast else 300) // (3 if view["rough"] else 1)
        data = self.function.drawer.curve(
            a, b, count, count * (20 if fast else 12), self.function.slider_values(),
            frame["center"], frame["scale"], [n * (1 if self.dimensions == 2 else 0.6) for n in size])
        return dict(frame, points=out.add(data))

    def some_points(self, ranges):
        """Points all over the curve, for choosing the ranges of the axes."""
        a, b = _ends(self.range) if self.range is not None else (ranges[0] or (-10, 10))
        if self.graph and self.range is not None and ranges[0]:
            a, b = max(a, ranges[0][0]), min(b, ranges[0][1])
        inputs = array("d", [a + (b - a) * k / 400 for k in range(401)])
        return _listed(self.function.drawer.values(inputs.tobytes(), 1, self.function.slider_values()),
                       self.dimensions)


class _SurfaceLayer(Layer):
    """z = f(x, y), or the points f(u, v)."""

    _defaults = _SURFACE

    def __init__(self, f, ranges, graph, sliders, changed, style):
        self.kind = "function" if graph else "surface"
        super().__init__(changed, style)
        self.graph, self.ranges, self.dimensions = graph, ranges, 3
        self.function = _Function(f, 2, 3, sliders, 2 if graph else 0)
        if None not in ranges:
            self.function.try_at(*[sum(_ends(r)) / 2 for r in ranges])

    def points(self, view, out):
        shown = view["ranges"]
        frame = {"center": [(a + b) / 2 for a, b in shown],
                 "scale": [2 / (b - a) for a, b in shown]}
        ranges = []
        for given, seen in zip(self.ranges, shown):
            if not self.graph:
                ranges.append(_ends(given))
                continue
            low, high = _ends(given) if given is not None else seen
            ranges.append((max(low, seen[0]), min(high, seen[1])))
            if not ranges[-1][0] < ranges[-1][1]:
                return dict(frame, vertices=out.add(b""), corners=out.add(b""), lines=out.add(b""))
        size = (80 if view["rough"] else 240) if self.function.fast else (16 if view["rough"] else 48)
        cells = max(4, int(size * self._style["detail"]))
        vertices, corners, lines = self.function.drawer.surface(
            ranges[0] + ranges[1], cells, cells, self._style["mesh"], self.graph,
            self.function.slider_values(), frame["center"], frame["scale"], [1, 1, 1])
        return dict(frame, vertices=out.add(vertices), corners=out.add(corners), lines=out.add(lines))

    def some_points(self, ranges):
        ends = [_ends(given) if given is not None else (seen or (-5, 5))
                for given, seen in zip(self.ranges, ranges)]
        inputs = array("d")
        n = 40 if self.function.fast else 12
        for i in range(n + 1):
            for j in range(n + 1):
                inputs.extend(a + (b - a) * k / n for (a, b), k in zip(ends, (i, j)))
        return _listed(self.function.drawer.values(inputs.tobytes(), 2, self.function.slider_values()), 3)


class _PointsLayer(Layer):
    """Data points."""

    kind, _defaults, graph = "points", _POINTS, False

    def __init__(self, coordinates, changed, style):
        super().__init__(changed, style)
        self.dimensions = len(coordinates)
        lists = [list(c) for c in coordinates]
        if len({len(c) for c in lists}) != 1:
            raise ValueError("there must be as many " + ", as many ".join("xyz"[:len(lists)]))
        if not lists[0]:
            raise ValueError("there are no points")
        # Sliders stay as they are, so that the points move with them.
        self.places = [[v if isinstance(v, _Live) else _real(v, "a coordinate") for v in c]
                       for c in lists]

    def text(self):
        n = len(self.places[0])
        return self._style["label"] or f"{n} point{'s' if n > 1 else ''}"

    def points(self, view, out):
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [2 / (b - a) for a, b in view["ranges"]]
        numbers = array("f", [0]) * (len(center) * len(self.places[0]))
        for d, (c, s) in enumerate(zip(center, scale)):
            numbers[d::len(center)] = array(
                "f", [max(-1e6, min(1e6, (float(v) - c) * s)) for v in self.places[d]])
        return {"center": center, "scale": scale, "points": out.add(numbers.tobytes())}

    def some_points(self, ranges):
        return [[float(v) for v in c] for c in self.places]


def _listed(data, dimensions):
    """Points in bytes as a list for each coordinate, without those that don't exist."""
    numbers = array("d")
    numbers.frombytes(data)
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
