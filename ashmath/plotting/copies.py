"""Shapes made of smaller copies of themselves: the Sierpinski triangle, ferns, dragons.

Each function says where one copy goes. C++ (cpp/copies.cpp) takes a great many dots through these
functions, in a random order, and counts how many come to each place of the picture.
"""

from array import array

from ..core.functions import imag, real
from ..core.num import Num
from ..core.vector import Vector
from .axes import ORDINARY
from .drawing import _Function, _names_of, Drawer
from .layers import _ends, COLOR_MAPS
from .levels import _FieldLayer
from .sliders import _real

__all__ = []

I = Num(0, 1)
_COPIES = {"color": None, "colors": None, "points": None, "opacity": 1, "detail": 1, "label": None, "visible": True}
_MOST = 100_000_000


class _CopiesLayer(_FieldLayer):
    """The shape that is made of these copies of itself."""

    kind, _defaults, even = "copies", _COPIES, True
    maps = ("copies",) + COLOR_MAPS

    def __init__(self, functions, weights, ranges, sliders, changed, style):
        super().__init__(changed, style)
        self.dimensions = self.inputs = 2
        self.ranges, self.sliders = ranges, sliders
        self.f = list(functions) if isinstance(functions, (list, tuple, Vector)) else [functions]
        if not 1 <= len(self.f) <= 200 or not all(callable(f) for f in self.f):
            raise ValueError("copies needs a list of functions, like [lambda x, y: [x/2, y/2], ...]")
        self.functions = [self._ready(f) for f in self.f]
        self.complex = all(len(_names_of(f)) == 1 for f in self.f)
        self.fast = all(f.fast for f in self.functions)
        if weights is not None:
            weights = list(weights) if isinstance(weights, (list, tuple, Vector)) else [weights]
            if len(weights) != len(self.f):
                raise ValueError(f"there are {len(self.f)} copies, so give {len(self.f)} weights, not {len(weights)}")
        self.weights = weights
        self._weights()

    def _ready(self, f):
        n = len(_names_of(f))
        if n not in (1, 2):
            raise ValueError(f"each copy needs a function of x and y, or of a complex number z, not of {n} variables")
        given = f
        if n == 1:
            def given(x, y):
                z = f(x + I * y)
                if isinstance(z, (Vector, list, tuple)):
                    raise TypeError("a function of z must return one complex number")
                return [real(z), imag(z)]
        made = _Function(given, 2, 2, self.sliders)
        made.try_at(0.3, 0.4)
        return made

    def _weights(self):
        """The weights as they are now, or None."""
        if self.weights is None:
            return None
        now = [_real(w, "weights") for w in self.weights]
        if min(now) < 0 or not 0 < sum(now) < float("inf"):
            raise ValueError("weights must be 0 or more, and not all 0")
        return now

    def _set(self, style):
        style = dict(style)
        if "points" in style:
            value = style.pop("points")
            if value is not None:
                value = _real(value, "points")
                if not 1 <= value <= _MOST:
                    raise ValueError(f"points must be from 1 to {_MOST}")
                value = int(value)
            self._style["points"] = value
        if style.get("colors") is not None and style["colors"] not in self.maps:
            raise ValueError(f"colors must be one of {', '.join(self.maps)}")
        if style.get("colors") == "copies":
            del style["colors"]
            self._style.update(color=None, colors="copies")
        super()._set(style)

    def _deep_functions(self):
        return None

    def _usual_text(self):
        n = len(self.f)
        return f"shape of {n} cop{'y' if n == 1 else 'ies'}"

    def about(self):
        return dict(super().about(), maps=self.maps)

    def _run(self, xs=(0.0, 1.0), ys=(0.0, 1.0), counts=(0, 0), dots=0):
        functions = [(f.drawer, f.slider_values()) for f in self.functions]
        return Drawer.copies(functions, self._weights(), array("d", xs).tobytes(), array("d", ys).tobytes(), *counts, dots)

    def points(self, view, out):
        axes, frame, box = view.get("axes", ORDINARY), self._frame(view), self._box(view, 0.1)
        frame = dict(frame, label=self.text(), pictures=[])
        if box is None:
            return frame
        fine, coarse = (1.5, 4.0) if view.get("still") else (1.0, 2.0)         # a saved page should stay small
        step = (coarse if view["rough"] else fine) / self._style["detail"]
        counts = [max(2, min(3000, int(size * (b - a) / (seen[1] - seen[0]) / step)))
                  for size, (a, b), seen in zip(view["size"], box, view["ranges"])]
        dots = self._style["points"]
        if dots is None:                     # a few in each place that isn't empty
            dots = 5 * counts[0] * counts[1] if self.fast else 20000
        elif view["rough"]:
            dots = max(1, min(dots, 1000000))
        edges = [[a + (b - a) * k / n for k in range(n + 1)] if axes.axes[d] else [a, b]
                 for d, ((a, b), n) in enumerate(zip(box, counts))]
        edges = [[axes.number(d, v) for v in along] if axes.axes[d] else along for d, along in enumerate(edges)]
        values, _, usual, most = self._run(*edges, counts, dots)
        picture = {"box": [list(r) for r in box], "counts": counts, "values": out.add(values)}
        return dict(frame, pictures=[picture], usual=usual or 1, most=most or 1)

    def some_points(self, ranges, axes):
        _, (x0, x1, y0, y1), _, _ = self._run()
        room = 0.05 * (max(x1 - x0, y1 - y0) or 1.0)
        found = [(x0 - room, x1 + room), (y0 - room, y1 + room)]
        return [list(axes.sight(d, *(found[d] if given is None else _ends(given)))) for d, given in enumerate(self.ranges)]
