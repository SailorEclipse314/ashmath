"""Fractals: the Mandelbrot set, Julia sets, the Burning Ship, Newton's method, and formulas of the user.

Each place of the picture is a number. C++ (cpp/fractal.cpp) counts how many steps it takes until z
gets large, when z becomes z**2 + c again and again, and the page turns that into colors. With another
formula z may also settle somewhere, and then the color says where.
"""

from array import array

from ..calculus.derivatives import derivative
from ..core.expressions import _Condition
from ..core.float_functions import isfinite, log2
from ..core.float_functions import complex_exp as cexp, phase
from ..core.functions import imag, real
from ..core.num import Num
from ..core.state import _comparing, _Live
from ..core.vector import Vector
from .axes import ORDINARY
from .drawing import _Function, _names_of, _parts, _tidy, Drawer
from .layers import _ends, COLOR_MAPS
from .levels import _FieldLayer
from .movable import _MovablePoint
from .sliders import _real

__all__ = []

I = Num(0, 1)
# Those that can go around again and again without a jump come first.
FRACTAL_MAPS = ("fire", "ice", "ember", "rainbow") + COLOR_MAPS
ROOT_MAPS = ("roots",) + FRACTAL_MAPS             # for places that settle: roots has one color for each
_TRAPS = ("point", "cross", "circle")
_FRACTAL = {"coloring": "smooth", "colors": "fire", "cycle": 100, "shift": 0, "trap": "point",
            "inside": "black", "max_steps": None, "orbit_color": "white", "opacity": 1, "detail": 1,
            "label": None, "visible": True}
_NUMBERS = {"cycle": (0.01, 1e6), "shift": (-1e6, 1e6), "max_steps": (1, 1000000)}       # may be sliders
_GIVES = {"smooth": 0, "bands": 0, "distance": 1, "point": 2, "cross": 3, "circle": 4, "custom": 5}
_DEEP_STEPS = 100000          # how many to try in a very small view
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

    def exact(self):
        """The same as two Nums, with all the digits that were given."""
        given = self.given
        if isinstance(given, (tuple, list, Vector)):
            x, y = given
        elif isinstance(given, (_MovablePoint, _Live)):
            z = self.now()
            x, y = z.real, z.imag
        else:
            given = Num(given)
            x, y = real(given), imag(given)
        return tuple(Num(v.value) if isinstance(v, _Live) else Num(v) for v in (x, y))

    def text(self):
        z = self.now()
        if not z.imag:
            return f"{z.real:.4g}"
        if not z.real:
            return f"{z.imag:.4g}i"
        return f"{z.real:.4g} {'-' if z.imag < 0 else '+'} {abs(z.imag):.4g}i"


class _Path:
    """The numbers that z goes through at one place, with as many digits as a very small view needs."""

    def __init__(self, z, c, power, digits):
        self.z, self.c, self.power, self.digits = z, c, power, digits
        self.floats = array("d", (float(real(z)), float(imag(z))))
        self.size = max(4.0, float(real(c)) ** 2 + float(imag(c)) ** 2)

    def bytes(self, steps):
        """The first z and those after each step as floats, until z has left."""
        old, Num.precision = Num.precision, self.digits
        try:
            z, c, floats = self.z, self.c, self.floats
            while len(floats) <= 2 * steps and (len(floats) < 4 or floats[-2] ** 2 + floats[-1] ** 2 <= self.size):
                z = z ** self.power + c
                floats.extend((float(real(z)), float(imag(z))))
            self.z = z
        finally:
            Num.precision = old
        return floats[:2 * steps + 2].tobytes()


class _FractalLayer(_FieldLayer):
    """What happens to each place when z becomes z**power + c again and again."""

    kind, complex, _add_name = "fractal", True, "orbit"
    maps, colorings = FRACTAL_MAPS, ("smooth", "bands", "distance", "trap")

    # fixed: is c the same everywhere, so that this is a Julia set? Then `number` is c, and if not,
    # it's the first z.
    def __init__(self, name, ranges, power, fixed, number, fold, upright, changed, style):
        self._begin(ranges, fixed, changed, style)
        self.name, self.power, self.fold, self.upright = name, power, fold, upright
        self.number = _Place(number, "c" if fixed else "start")
        self.now()

    def _begin(self, ranges, fixed, changed, style):
        """What all fractals have."""
        self._defaults, self.painter = dict(_FRACTAL, colors=self.maps[0]), None
        self.dimensions = self.inputs = 2
        style = dict(style)
        if callable(style.get("coloring")):
            self.painter = style["coloring"]
            style["coloring"] = "custom"
        _FieldLayer.__init__(self, changed, style)
        self.ranges, self.fixed, self.orbits, self.paths = ranges, fixed, [], None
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
                choices = self.colorings + ("custom",)
            elif name in ("colors", "trap"):
                choices = self.maps if name == "colors" else _TRAPS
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
        """Nothing has to change for a deep view, but only these fractals can be drawn there."""
        return [] if not self.fold and self.now()[0] in range(2, 65) else None

    def _usual_text(self):
        power, _ = self.now()
        text = self.name + (f", power {power:.4g}" if power != 2 else "")
        if self.fixed:
            return f"{text}, c = {self.number.text()}"
        return text + (f", from {self.number.text()}" if self.number.now() else "")

    def about(self):
        style = {k: self._checked(k, v) if k in _NUMBERS and v is not None else v for k, v in self._style.items()}
        return dict(super().about(), style=style, maps=self.maps, colorings=self.colorings)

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
            slower = 1.5 if view.get("deep") else self._coarser(view["rough"])
            step = (coarse if view["rough"] else fine) * slower / style["detail"]
            counts = [max(2, min(3000, int(size * (b - a) / (seen[1] - seen[0]) / step)))
                      for size, (a, b), seen in zip(view["size"], box, view["ranges"])]
            places = []
            for d, ((a, b), n) in enumerate(zip(box, counts)):
                along = [a + (b - a) * (k + 0.5) / n for k in range(n)]
                places.append(array("d", [axes.number(d, v) for v in along] if axes.axes[d] else along))
            gives = _GIVES[style["trap"] if style["coloring"] == "trap" else style["coloring"]]
            if view.get("deep"):
                values, width, more, most = self._run_deep(view, axes.base, most, gives, places)
                frame["most"] = most
            else:
                values, width, more = self._run(most, gives, *(p.tobytes() for p in places))
            frame.update(more)
            if self.painter is not None and style["coloring"] == "custom":
                values, width = self._colored(values), 4
            frame.update(pictures=[{"box": [list(r) for r in box], "counts": counts, "values": out.add(values)}],
                         width=width)
        if self.orbits and not view.get("deep"):         # it would nearly always be out of sight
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

    def _coarser(self, rough):
        return 1

    def _run(self, most, gives, xs, ys):
        """(the values for the page, how many for each place, what else it should know)"""
        power, number = self.now()
        values = Drawer.escape(power, self.fold, self.upright, self.fixed, number.real, number.imag, most, gives, xs, ys)
        return values, 2 if gives == 0 else 3, {}

    def _run_deep(self, view, base, most, gives, places):
        """The same as _run for a view that is too small for floats. Its places count from base."""
        power, exact = int(self.now()[0]), self.number.exact()
        middle = [(a + b) / 2 for a, b in view["ranges"]]
        known = self.paths
        # The path of the last view will do if that place is still close.
        if known is None or known[0] != (power, exact) or known[2].digits < Num.precision or \
                any(abs(float(b - v) + m) > b1 - b0 for b, v, m, (b0, b1) in zip(base, known[1], middle, view["ranges"])):
            at, zero, number = [b + Num(m) for b, m in zip(base, middle)], Num(0), exact[0] + I * exact[1]
            here = at[0] + I * at[1]
            z, c = (here, number) if self.fixed else (number, here)
            digits = Num.precision + 5
            path = _Path(z, c, power, digits)
            self.paths = known = (power, exact), at, path, _Path(zero, c, power, digits) if z != zero else None
        (_, at, path, start), more = known, [float(b - v) for b, v in zip(base, known[1])]
        places = [array("d", [v + m for v in along]) for along, m in zip(places, more)]
        pixel = max((b - a) / n for n, (a, b) in zip(view["size"], view["ranges"]))

        def run(most, gives, places):
            return Drawer.escape_deep(power, self.fixed, float(real(path.c)), float(imag(path.c)), path.bytes(most),
                                      start.bytes(most) if start else b"", most, gives, *(p.tobytes() for p in places), pixel)
        if self._style["max_steps"] is None:             # a few places say how many steps this view needs
            tried, some = max(most, _DEEP_STEPS), array("f")
            some.frombytes(run(tried, 0, [p[::max(1, len(p) // 30)] for p in places]))
            steps = sorted(k for k in some[::2] if k >= 0)
            if steps:
                most = min(tried, max(most, int(1.5 * steps[len(steps) * 9 // 10])))
        return run(most, gives, places), 2 if gives == 0 else 3, {"pixel": 1}, most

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


class _Rule:
    """A function of complex numbers, ready for C++. condition: does it say whether z has left?"""

    def __init__(self, f, inputs, sliders, condition=False):
        self.f, self.inputs, self.condition, self.read = f, inputs, condition, []

        def whole(*z):
            found = f(*z)
            if condition:
                if isinstance(found, _Condition):
                    self.read.append(found)
                    return found.inside
                if isinstance(found, bool):              # it ran with numbers, and may have an if
                    return 1 if found else -1
                raise TypeError("stop needs a condition, like stop=lambda z: abs(z) > 10")
            return found
        whole._names = _names_of(f)
        whole.__name__ = getattr(f, "__name__", "function")
        self.whole = whole
        _comparing[0] += condition
        try:
            self.function = _Function(whole, inputs, 1, sliders)
        finally:
            _comparing[0] -= condition
        self.fast = self.function.fast
        self.drawer = self.function.drawer if self.fast else Drawer(self._many, 2, None)
        if not self.fast:                                # to see mistakes now
            try:
                self._value([Num(0.3, 0.2), Num(0.1, 0.4)][:inputs])
            except (ArithmeticError, ValueError):
                pass

    def _value(self, z):
        found = _parts(self.whole(*z))
        if len(found) != 1:
            raise ValueError("the function must return one number")
        return Num(found[0])

    def _many(self, data):
        """For C++: many points at once, two floats for each number."""
        given, out, n = array("d"), array("d"), self.inputs
        given.frombytes(data)
        old, Num.precision = Num.precision, min(Num.precision, 20)
        try:
            for i in range(0, len(given), 2 * n):
                try:
                    w = self._value([Num(given[k], given[k + 1]) for k in range(i, i + 2 * n, 2)])
                    out.extend((float(real(w)), float(imag(w))))
                except (ArithmeticError, ValueError):
                    out.extend((float("nan"), float("nan")))
        finally:
            Num.precision = old
        return out.tobytes()

    def data(self):
        """What C++ takes: the Drawer and the values of the sliders."""
        return self.drawer, self.function.slider_values()

    def at(self, *z):
        """The value for complex numbers, or None if there is none."""
        found = array("d")
        given = array("d", [v for w in z for v in (w.real, w.imag)])
        found.frombytes(Drawer.complex_values(self.data(), self.inputs, given.tobytes()))
        return complex(*found) if isfinite(found[0]) and isfinite(found[1]) else None

    def text(self):
        if self.condition and self.read:
            return _tidy(self.read[-1]._text(self.whole._names), self.function.sliders)
        return self.function.text()


class _FormulaLayer(_FractalLayer):
    """The same for z that becomes step(z) or step(z, c). name: what to call it instead of the formula."""

    def __init__(self, step, start, stop, settle, tolerance, ranges, sliders, changed, style, name=None):
        names = _names_of(step)
        if len(names) not in (1, 2):
            raise ValueError(f"a fractal needs a function of z, or of z and c, not of {len(names)} variables")
        fixed = len(names) == 1
        if settle:
            if stop is not None:
                raise ValueError("settle=True has no stop, because z has to come to rest")
            self.colorings = ("smooth", "bands") if fixed else ("smooth", "bands", "trap")
            self.maps = ROOT_MAPS if fixed else FRACTAL_MAPS
        self._begin(ranges, fixed, changed, style)
        self.f, self.settle, self.sliders, self.name = step, bool(settle), sliders, name
        self.groups = self.settle and fixed              # do places settle at the same few numbers?
        self.tolerance = _real(tolerance, "tolerance")
        if not 1e-14 <= self.tolerance <= 0.1:
            raise ValueError("tolerance must be from 1e-14 to 0.1")
        self.step = _Rule(step, len(names), sliders)
        self.first = self.number = None
        if fixed and not (isinstance(start, (int, float)) and start == 0):
            raise ValueError("start is only for functions of z and c. With z alone, each place is a start")
        if callable(start) and not isinstance(start, _Live):
            if len(_names_of(start)) != 1:
                raise ValueError("start must be a number or a function of c")
            self.first = _Rule(start, 1, sliders)
        elif not fixed:
            self.number = _Place(start, "start")
        self.stop = None
        if stop is not None:
            if not callable(stop) or len(_names_of(stop)) > len(names):
                raise ValueError("stop must be a condition for z, like stop=lambda z: abs(z) > 10")
            if len(_names_of(stop)) < len(names):
                shown = stop

                def stop(z, c):
                    return shown(z)
            self.stop = _Rule(stop, len(names), sliders, True)
        self.ends, self.ends_for = [], None
        self.fast = all(rule.fast for rule in (self.step, self.first, self.stop) if rule)

    def now(self):
        return None

    def _deep_functions(self):
        return None

    def _usual_text(self):
        if self.name:
            return self.name()
        if self.step.function.trees is None:             # it has an if
            name = getattr(self.f, "__name__", "")
            return name if name.isidentifier() else "fractal"
        return f"{self.step.function.names[0]} \u2192 {self.step.text()}"

    def _coarser(self, rough):
        return 1.5 if self.fast else 6

    def _steps(self, view):
        if self._style["max_steps"] is None and not self.fast:
            return 50
        return super()._steps(view)

    def _first(self):
        """The first z for C++, a function of c, or None for 0."""
        if self.first:
            return self.first.data()
        z = 0 if self.number is None else self.number.now()
        return (Drawer([("var", 0, None, None), ("c", None, None, z)], [1], 1), []) if z else None

    def _run(self, most, gives, xs, ys):
        if self.groups:
            self._know()
        ends = array("d", [v for z in self.ends for v in (z.real, z.imag)])
        values, found = Drawer.repeat(self.step.data(), self._first(), self.stop and self.stop.data(), self.fixed,
                                      self.settle, self.tolerance, most, gives, xs, ys, ends.tobytes())
        if not self.groups:
            return values, 2 if gives == 0 else 3, {"settles": self.settle}
        self._take(found)
        return values, 3, {"settles": True, "usual": self.usual, "ends": [[z.real, z.imag] for z in self.ends]}

    def _take(self, found):
        ends = array("d")
        ends.frombytes(found)
        self.ends = [complex(x, y) for x, y in zip(ends[::2], ends[1::2])]

    def _know(self):
        """Find where places settle, from the same ones each time, so that the colors don't depend on what is
        seen. When a slider moves, each end keeps the color of the closest one before."""
        now = tuple(s.value for s in self.sliders.values())
        if self.ends_for == now:
            return
        n = 40 if self.fast else 10
        places = array("d", [-2.9 + 5.83 * k / (n - 1) for k in range(n)]).tobytes()
        old = self.ends
        values, found = Drawer.repeat(self.step.data(), self._first(), None, self.fixed, True, self.tolerance, 100, 0, places,
                                 places, b"")
        self._take(found)
        steps = array("f")
        steps.frombytes(values)
        steps = sorted(k for k in steps[0::3] if k > 0)
        self.usual = steps[len(steps) // 2] if steps else 10.0          # colors get dark after this many
        ends = sorted(self.ends, key=lambda z: (abs(z) > 10, -round(z.real, 6), -round(z.imag, 6)))
        if old:
            pairs = sorted((abs(z - w), i, k) for i, z in enumerate(ends[:100]) for k, w in enumerate(old[:100]))
            places, taken = [None] * max(len(old), len(ends)), set()
            for _, i, k in pairs:
                if i not in taken and places[k] is None:
                    places[k] = ends[i]
                    taken.add(i)
            rest = [z for i, z in enumerate(ends) if i not in taken]
            ends = [z if z is not None or not rest else rest.pop(0) for z in places] + rest
            # A place without an end keeps its color for later.
            ends = [complex(1e300, 1e300) if z is None else z for z in ends]
        self.ends, self.ends_for = ends, now

    def path(self, z, steps):
        c = z
        if not self.fixed:
            z = self.first.at(c) if self.first else self.number.now()
        found = [z]
        for _ in range(steps):
            z = None if z is None or abs(z) > _FAR else self.step.at(z) if self.fixed else self.step.at(z, c)
            if z is None:
                break
            found.append(z)
            if self.settle and abs(z - found[-2]) < self.tolerance:
                break
        return found

    def some_points(self, ranges, axes):
        r = 2.0
        if self.groups:
            self._know()
            near = sorted(abs(z) for z in self.ends if abs(z) < 10)
            if near:                                    # most of them, and some room around
                r = max(1e-3, 1.8 * near[(len(near) - 1) * 4 // 5]) or r
        return [list(axes.sight(d, *(_ends(given) if given is not None else (-r, r)))) for d, given in enumerate(self.ranges)]


def _newton(f, relax, slope, tolerance, ranges, sliders, changed, style):
    """The layer for Newton's method on f."""
    if len(_names_of(f)) != 1:
        raise ValueError("Newton's method needs a function of one number z")
    size = _Place(relax, "relax")
    if isinstance(relax, _MovablePoint):
        relax = relax.x, relax.y
    if isinstance(relax, (tuple, list, Vector)):
        a, b = relax
    if slope is None:
        try:
            slope = derivative(f)
        except Exception as problem:
            raise ValueError("this function has no derivative that ashmath knows, so give it as "
                             "derivative=") from problem

    def step(z):
        by = a + I * b if isinstance(relax, (tuple, list, Vector)) else relax
        return z - by * f(z) / slope(z)
    shown = _Function(f, 1, 1, sliders)

    def name():
        by = size.now()
        return f"Newton's method for {shown.text()}" + (f", relax {size.text()}" if by != 1 else "")
    step._names = _names_of(f)
    layer = _FormulaLayer(step, 0, None, True, tolerance, ranges, sliders, changed, style, name)
    layer.f = f
    return layer
