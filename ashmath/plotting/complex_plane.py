"""Complex functions as colors, and the lines of a coordinate system."""

from array import array
from itertools import product

from ..core.float_functions import pi as PI
from ..core.functions import cos, imag, ln, real, sin, tan
from ..core.num import Num
from ..core.state import LIBRARY
from .axes import ORDINARY
from .drawing import _Function, _names_of, _parts
from .layers import (_CURVE, _DOMAIN, _ends, _listed_all, _near, _pair, Layer, _SurfaceLayer)
from .levels import _FieldLayer

__all__ = []

I = Num(0, 1)
_SPHERE = ((0.0, 2 * PI), (0.0, PI))        # around, and up from the bottom


def _heights(f):
    """For each kind of surface, its height above the place x + i*y, or None for the sphere."""
    return {"size": lambda x, y: abs(f(x + I * y)),
            "log": lambda x, y: ln(1 + abs(f(x + I * y))),
            "real": lambda x, y: real(f(x + I * y)),
            "imag": lambda x, y: imag(f(x + I * y)),
            "flat": lambda x, y: 0,
            "sphere": None}


def _ball(around, up):
    return [sin(up) * cos(around), sin(up) * sin(around), -cos(up)]


class _DomainLayer(_FieldLayer):
    """A complex function: each place z has a color for f(z)."""

    kind, complex, _step = "domain", True, 0.75         # the rings and lines have sharp edges

    def __init__(self, f, ranges, dimensions, sliders, changed, style):
        if not callable(f):
            raise TypeError("this needs a function, like lambda z: z**2")
        names = _names_of(f)
        if len(names) != 1:
            raise ValueError(f"domain coloring needs a function of one complex number z, not of "
                             f"{len(names)}")
        self._defaults = {k: v for k, v in _DOMAIN.items()
                          if dimensions == 3 or k not in ("surface", "mesh", "light")}
        style, self.painter = dict(style), None
        if callable(style.get("coloring")):
            self.painter = style["coloring"]
            style["coloring"] = "custom"
        super().__init__(changed, style)
        self.f, self.dimensions, self.ranges, self.inputs = f, dimensions, ranges, 2
        self.written, self.sliders = _Function(f, 1, 1, sliders), sliders
        if LIBRARY.get(getattr(f, "__name__", None)) is f:
            self.written.names = ["z"]
        self._made = {}
        self.function = self._colors(False)
        self.function.try_at(0.3, 0.2)

    def _set(self, style):
        if style.get("coloring") == "custom" and self.painter is None:
            raise ValueError("give your own function as coloring=")
        if callable(style.get("coloring")):
            raise ValueError("a function of your own for the colors can only be given at the start")
        super()._set(style)

    def _usual_text(self):
        return self.written.text()

    def _colors(self, sphere):
        """What the page colors: the two parts of f(z), or red, green and blue by the user's function."""
        custom = self._style["coloring"] == "custom"
        if (custom, sphere) not in self._made:
            f, painter = self.f, self.painter

            def parts(z):
                w = f(z)
                return list(_parts(painter(w))) if custom else [real(w), imag(w)]

            def on_sphere(around, up):
                return parts(tan(up / 2) * (cos(around) + I * sin(around)))
            whole = on_sphere if sphere else lambda x, y: parts(x + I * y)
            self._made[custom, sphere] = _Function(whole, 2, 3 if custom else 2, self.sliders)
        return self._made[custom, sphere]

    def _deep_functions(self):
        return [self._colors(False)] if self.dimensions == 2 else None

    def _surface(self):
        """The layer that has the shape."""
        kind = self._style["surface"]
        if kind not in self._made:
            height = _heights(self.f)[kind]
            made = _SurfaceLayer(_ball if height is None else height,
                                 _SPHERE if height is None else tuple(self.ranges[:2]),
                                 height is not None, None, self.sliders, self._changed, {})
            made._style = self._style
            self._made[kind] = made
        return self._made[kind]

    def points(self, view, out):
        axes = view.get("axes", ORDINARY)
        if self.dimensions == 2:
            self.function, frame, box = self._colors(False), self._frame(view), self._box(view, 0.1)
            pictures = [] if box is None else [self._picture(view, box, view["size"], axes, out)]
            return dict(frame, pictures=pictures, width=self.function.outputs)
        surface, sphere = self._surface(), self._style["surface"] == "sphere"
        self.function = self._colors(sphere)
        frame, inputs, box = surface.shape(view, out)
        if box is None:
            return frame
        # Where each corner is in the picture that covers the surface.
        spots = _listed_all(inputs)
        for d, (a, b) in enumerate(box):
            spots[d::2] = array("d", [(v - a) / (b - a) for v in spots[d::2]])
        seen = dict(view, ranges=box)
        paint = self._picture(seen, box, [1000, 500] if sphere else [700, 700],
                              ORDINARY if sphere else axes, out)
        return dict(frame, paint=paint, width=self.function.outputs, spots=out.add(array("f", spots).tobytes()))

    def some_points(self, ranges, axes):
        sphere = self.dimensions == 3 and self._style["surface"] == "sphere"
        if sphere:
            return [[-1.0, 1.0]] * 3
        ends = [list(axes.sight(d, *_ends(r))) if r is not None else list(ranges[d] or axes.usual(d, -3.0, 3.0))
                for d, r in enumerate(self.ranges[:2])]
        if self.dimensions == 2:
            return ends
        found = _near(self._surface().some_points(ends + [ranges[2]], axes))
        heights = sorted(v for v in found[2] if abs(v) < 1e300) or [0.0]
        low, high = heights[0], heights[-1]
        most = heights[len(heights) * 9 // 10]
        if high - low > 3 * (most - low) > 0:             # a pole or fast growth
            high = low + 1.5 * (most - low)
        if self._style["surface"] in ("size", "log", "flat"):
            low = 0.0
        if self._style["surface"] in ("real", "imag"):    # as far below as above
            high = max(abs(low), abs(high))
            high = min(high, 2 * max(abs(heights[len(heights) // 10]), abs(most))) or high
            low = -high
        return ends + [[low, high if high > low else low + 1]]


class _LinesLayer(Layer):
    """The places where all coordinates but one stay the same."""

    kind, graph = "grid lines", False

    def __init__(self, system, ranges, dimensions, sliders, changed, style):
        self._defaults = dict(_CURVE, width=1.3, lines=16 if dimensions == 2 else 5)
        super().__init__(changed, style)
        self.system, self.dimensions, self.coordinates = system.name, dimensions, system
        self.ranges = [_pair(ranges.get(name, system.ranges[name]), name) for name in system.names]
        # One function for each direction, with the coordinate that changes first.
        self.functions = [_Function(self._along(d), dimensions, dimensions, sliders)
                          for d in range(dimensions)]
        self.function = self.functions[0]
        self.function.try_at(*[sum(_ends(r)) / 2 + 0.01 for r in self.ranges])

    def _along(self, d):
        def whole(*x):
            others = list(x[1:])
            return self.coordinates.place(*others[:d], x[0], *others[d:])
        whole._names = self.coordinates.names
        return whole

    def _usual_text(self):
        return f"{self._kind_text()}{', '.join(self.coordinates.names)}"

    def _kind_text(self):
        return f"{self.system} " if self.system else ""

    def _lines(self):
        """(function, from, to, the other coordinates) for each line."""
        n, ends = int(self._style["lines"]), [_ends(r) for r in self.ranges]
        for d, f in enumerate(self.functions):
            steps = [[a + (b - a) * k / n for k in range(n + 1)]
                     for i, (a, b) in enumerate(ends) if i != d]
            for others in product(*steps):
                yield f, ends[d], others

    def points(self, view, out):
        axes, flat = view.get("axes", ORDINARY), self.dimensions == 2
        size = view["size"] if flat else [800] * 3
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [n / (b - a) for n, (a, b) in zip(size, view["ranges"])]
        curves = []
        for f, (a, b), others in self._lines():
            count, more = (200 if flat else 60) // (2 if view["rough"] else 1), list(others)
            drawer = f.drawer
            if not f.fast:
                count, more = count // 4, []
                drawer = _Function(lambda t, g=f, o=others: _parts(g.f(t, *map(Num, o))), 1,
                                   self.dimensions, {}).drawer
            data, _ = drawer.curve(a, b, count, count * 20, more + f.slider_values(), axes.data, False,
                                   center, scale, [n * (1 if flat else 0.6) for n in size])
            curves.append(out.add(data))
        return {"center": center, "scale": scale, "curves": curves}

    def some_points(self, ranges, axes):
        inputs, n, f = array("d"), 20 if self.dimensions == 2 else 8, self.function
        for spot in product(*[[a + (b - a) * k / n for k in range(n + 1)]
                              for a, b in map(_ends, self.ranges)]):
            inputs.extend(spot)
        values = _listed_all(f.drawer.values(inputs.tobytes(), self.dimensions, f.slider_values(),
                                             axes.data, 0, True))
        d = self.dimensions
        points = [p for p in zip(*[values[k::d] for k in range(d)]) if all(abs(v) < 1e300 for v in p)]
        return _near([[p[k] for p in points] for k in range(d)])
