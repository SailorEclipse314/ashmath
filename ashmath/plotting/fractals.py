"""Fractals: the Mandelbrot set, Julia sets and the Burning Ship.

Each place of the picture is a number. C++ (cpp/fractal.cpp) counts how many steps it takes until z
gets large, when z becomes z**2 + c again and again, and the page turns that into colors.
"""

from array import array
from cmath import exp as cexp, phase
from math import isfinite, log2

from ..core.functions import imag, real
from ..core.num import Num
from ..core.state import _Live
from ..core.vector import Vector
from .axes import ORDINARY
from .drawing import _Function, _names_of, _parts, Drawer
from .layers import _ends, COLOR_MAPS
from .levels import _FieldLayer
from .movable import _MovablePoint
from .sliders import _real

__all__ = []

I = Num(0, 1)
# Those that can go around again and again without a jump come first.
FRACTAL_MAPS = ("fire", "ice", "ember", "rainbow") + COLOR_MAPS
_TRAPS = ("point", "cross", "circle")
_FRACTAL = {"coloring": "smooth", "colors": "fire", "cycle": 100, "shift": 0, "trap": "point",
            "inside": "black", "max_steps": None, "orbit_color": "white", "opacity": 1, "detail": 1,
            "label": None, "visible": True}
_NUMBERS = {"cycle": (0.01, 1e6), "shift": (-1e6, 1e6), "max_steps": (1, 100000)}       # may be sliders
_GIVES = {"smooth": 0, "bands": 0, "distance": 1, "point": 2, "cross": 3, "circle": 4, "custom": 5}
_FAR = 1e6                    # an orbit that got this far has left


class _Place:
    """A complex number that may move: a number, a slider, a pair of them, or a point to drag."""

    def __init__(self, given, what):
        if isinstance(given, (tuple, list, Vector)) and len(given) != 2 or isinstance(given, str) or callable(given):
            raise ValueError(f"{what} must be a number, two numbers like (-0.8, 0.156), or a point")
        self.given, self.what = given, what
        self.now()

    def now(self):
        given = self.given
        if isinstance(given, _MovablePoint):
            x, y = given.value
        elif isinstance(given, (tuple, list, Vector)):
            x, y = given
        elif isinstance(given, _Live):
            x, y = given, 0
        else:
            given = Num(given)
            x, y = real(given), imag(given)
        return complex(_real(x, self.what), _real(y, self.what))

    def text(self):
        z = self.now()
        if not z.imag:
            return f"{z.real:.4g}"
        if not z.real:
            return f"{z.imag:.4g}i"
        return f"{z.real:.4g} {'-' if z.imag < 0 else '+'} {abs(z.imag):.4g}i"


class _FractalLayer(_FieldLayer):
    """What happens to each place when z becomes z**power + c again and again."""

    kind, complex, _add_name = "fractal", True, "orbit"

    # fixed: is c the same everywhere, so that this is a Julia set? Then `number` is c, and if not,
    # it's the first z.
    def __init__(self, name, ranges, power, fixed, number, fold, upright, changed, style):
        self._defaults, self.painter = _FRACTAL, None
        self.dimensions = self.inputs = 2
        style = dict(style)
        if callable(style.get("coloring")):
            self.painter = style["coloring"]
            style["coloring"] = "custom"
        super().__init__(changed, style)
        self.name, self.ranges, self.power, self.fixed = name, ranges, power, fixed
        self.number = _Place(number, "c" if fixed else "start")
        self.fold, self.upright, self.orbits = fold, upright, []
        self.now()
        if self.painter is not None:
            if len(_names_of(self.painter)) != 2:
                raise ValueError("your own coloring needs a function of the number of steps and the last z")
            self.paint = _Function(self._painted, 3, 3, {})
            self.paint.try_at(5.0, 2.5, 0.5)

    def _painted(self, n, x, y):
        return _parts(self.painter(n, x + I * y))

    def _set(self, style):
        style = dict(style)
        for name in [k for k in style if k in self._defaults]:
            value = style[name]
            if name == "coloring":
                if callable(value):
                    raise ValueError("a function of your own for the colors can only be given at the start")
                if value == "custom" and self.painter is None:
                    raise ValueError("give your own function as coloring=")
                choices = ("smooth", "bands", "distance", "trap", "custom")
            elif name in ("colors", "trap"):
                choices = FRACTAL_MAPS if name == "colors" else _TRAPS
            else:
                choices = None
            if choices is not None:
                if value not in choices:
                    raise ValueError(f"{name} must be one of {', '.join(c for c in choices if c != 'custom')}")
            elif name in _NUMBERS:
                if value is None and name == "max_steps":
                    pass
                elif not isinstance(value, _Live):
                    value = self._checked(name, value)
                else:
                    self._checked(name, value)
            elif name in ("inside", "orbit_color"):
                if not isinstance(value, str) and not (value is None and name == "inside"):
                    raise ValueError(f"{name} must be a color, like {name}=\"black\"")
            else:
                continue
            self._style[name] = value
            del style[name]
        super()._set(style)

    @staticmethod
    def _checked(name, value):
        low, high = _NUMBERS[name]
        value = _real(value, name)
        if not low <= value <= high:
            raise ValueError(f"{name} must be from {low:g} to {high:g}")
        return int(value) if name == "max_steps" else value

    def now(self):
        """(power, c or the first z) as they are now."""
        power = _real(self.power, "power")
        if not 1.1 <= power <= 64:
            raise ValueError("power must be from 1.1 to 64")
        return power, self.number.now()

    def orbit(self, z, steps=50):
        """Draw the path of a place z on top, for this many steps or until it has left:

            m = p.mandelbrot()
            m.orbit(-0.5 + 0.5*I)
            A = p.point("A", (0.2, 0.5))
            m.orbit(A)                        # drag A to see others

        In a Mandelbrot set or a Burning Ship, the place is c. In a Julia set it is the first z."""
        if not isinstance(steps, int) or not 1 <= steps <= 10000:
            raise ValueError("steps must be a whole number from 1 to 10000")
        self.orbits.append((_Place(z, "z"), steps))
        self.more.append((z, steps))
        self._changed()
        return self

    def path(self, z, steps):
        """The numbers that z goes through, the first one included, until they are far away."""
        power, number = self.now()
        z, c = (z, number) if self.fixed else (number, z)
        found = [z]
        for _ in range(steps):
            if abs(z) > _FAR:
                break
            if self.fold:
                z = complex(abs(z.real), abs(z.imag) * (-1 if self.upright else 1))
            if power == int(power):
                made = z
                for _ in range(int(power) - 1):
                    made *= z
                z = made
            else:
                z = abs(z) ** power * cexp(1j * power * phase(z)) if z else 0j
            z += c
            if not (isfinite(z.real) and isfinite(z.imag)):
                break
            found.append(z)
        return found

    def _deep_functions(self):
        return None

    def _usual_text(self):
        power, _ = self.now()
        text = self.name + (f", power {power:.4g}" if power != 2 else "")
        if self.fixed:
            return f"{text}, c = {self.number.text()}"
        return text + (f", from {self.number.text()}" if self.number.now() else "")

    def about(self):
        style = {k: self._checked(k, v) if k in _NUMBERS and v is not None else v for k, v in self._style.items()}
        return dict(super().about(), style=style, maps=FRACTAL_MAPS)

    def _steps(self, view):
        """How many steps to take at most. Further in it takes more to see the edge."""
        given = self._style["max_steps"]
        if given is not None:
            return self._checked("max_steps", given)
        size = min(b - a for a, b in view["ranges"])
        return int(200 + 60 * max(0.0, log2(3 / size)) ** 1.2)

    def points(self, view, out):
        axes, frame, box = view.get("axes", ORDINARY), self._frame(view), self._box(view, 0.1)
        style, most = self._style, self._steps(view)
        frame = dict(frame, label=self.text(), most=most, pictures=[], coloring=style["coloring"],
                     cycle=self._checked("cycle", style["cycle"]), shift=self._checked("shift", style["shift"]),
                     pixel=max((b - a) / n for n, (a, b) in zip(view["size"], view["ranges"])))
        if box is not None:
            fine, coarse = (1.5, 4.0) if view.get("still") else (1.0, 2.5)         # a saved page should stay small
            step = (coarse if view["rough"] else fine) / style["detail"]
            counts = [max(2, min(3000, int(size * (b - a) / (seen[1] - seen[0]) / step)))
                      for size, (a, b), seen in zip(view["size"], box, view["ranges"])]
            places = []
            for d, ((a, b), n) in enumerate(zip(box, counts)):
                along = [a + (b - a) * (k + 0.5) / n for k in range(n)]
                places.append(array("d", [axes.number(d, v) for v in along] if axes.axes[d] else along).tobytes())
            power, number = self.now()
            gives = _GIVES[style["trap"] if style["coloring"] == "trap" else style["coloring"]]
            values = Drawer.escape(power, self.fold, self.upright, self.fixed, number.real, number.imag, most,
                                   gives, *places)
            width = 2 if gives == 0 else 3
            if self.painter is not None and style["coloring"] == "custom":
                values, width = self._colored(values), 4
            frame.update(pictures=[{"box": [list(r) for r in box], "counts": counts, "values": out.add(values)}],
                         width=width)
        if self.orbits:
            line, marks = array("f"), []
            for place, steps in self.orbits:
                path = self.path(place.now(), steps)
                shown = zip(axes.places(0, [z.real for z in path]), axes.places(1, [z.imag for z in path]))
                for at in shown:
                    x, y = [(v - m) * s for v, m, s in zip(at, frame["center"], frame["scale"])]
                    line.extend((x, y))
                    if abs(x) < 1e5 and abs(y) < 1e5:
                        marks.append([x, y])
                line.extend((float("nan"), float("nan")))
            frame.update(points=out.add(line.tobytes()), marks=marks)
        return frame

    def _colored(self, values):
        """The steps and then red, green and blue by the user's function, from the steps and the last z."""
        given = array("f")
        given.frombytes(values)
        colors = array("d")
        colors.frombytes(self.paint.drawer.values(array("d", given).tobytes(), 3, self.paint.slider_values()))
        made = array("f", bytes(len(given) // 3 * 16))
        made[0::4] = given[0::3]
        for c in range(3):
            made[c + 1::4] = array("f", colors[c::3])
        return made.tobytes()

    def some_points(self, ranges, axes):
        power, number = self.now()
        if self.fixed:                               # what is further out than this leaves
            r = 1.0
            while r ** power - r < abs(number):
                r *= 1.02
            usual = [(-1.1 * r, 1.1 * r)] * 2
        elif power != 2:
            r = 1.2 * 2 ** (1 / (power - 1))
            usual = [(-r, r)] * 2
        elif self.fold:
            usual = [(-2.3, 1.6), (-0.9, 1.8) if self.upright else (-1.8, 0.9)]
        else:
            usual = [(-2.2, 0.8), (-1.25, 1.25)]
        return [list(axes.sight(d, *(_ends(r) if r is not None else usual[d]))) for d, r in enumerate(self.ranges)]
