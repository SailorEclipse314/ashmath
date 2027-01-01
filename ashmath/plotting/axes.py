"""Axes that show a function of the numbers instead of the numbers themselves."""

import struct
from array import array

from ..core.float_functions import log10
from ..core.num import Num
from ..core.state import _Live, LIBRARY
from .drawing import _Function
from .sliders import _real

__all__ = []

# The functions that the page offers.
AXIS_FUNCTIONS = ("log", "ln", "sqrt", "exp", "asinh")

# Numbers of all sizes, to see where a function exists and whether it goes up.
_SAMPLES = sorted({0.0} | {float(f"{sign}{digit}e{k}") for sign in ("", "-") for digit in (1, 2, 5)
                           for k in range(-320, 308)} | {k * 0.37 - 100 for k in range(541)})


def _order(x):
    """Floats in order as whole numbers, for halving between floats of any size."""
    n = struct.unpack("<q", struct.pack("<d", x))[0]
    return n if n >= 0 else -(1 << 63) - n


def _from_order(n):
    return struct.unpack("<d", struct.pack("<q", n if n >= 0 else -(1 << 63) - n))[0]


class _Axis:
    """An axis with factor*f(x) in place of x. Either may be left out."""

    def __init__(self, f, factor, sliders):
        if f is not None and not callable(f):
            raise TypeError("the scale of an axis must be a number or a function, like log")
        if not _real(factor, "the scale of an axis") > 0:
            raise ValueError("an axis can only be multiplied by a number above 0")
        self.f, self.factor = f, factor
        self.function = _Function(
            (lambda x: factor * x) if f is None else (lambda x: factor * f(x)), 1, 1, sliders)
        self._known = None
        self.data()                      # to see mistakes now

    def _at(self, numbers):
        out = array("d")
        out.frombytes(self.function.drawer.values(array("d", numbers).tobytes(), 1,
                                                  self.function.slider_values()))
        return out

    def data(self):
        """(Drawer, slider values, low, high) for C++, where f goes up from low to high."""
        now = tuple(s.value for s in self.function.sliders.values())
        if self._known is None or self._known[0] != now:
            low, high = self._where(_SAMPLES) or self._where([x for x in _SAMPLES if x >= 0]) or (0, 0)
            if not low < high:
                raise ValueError("the scale of an axis must be a function that goes up wherever it "
                                 "exists, like log, or at least for x >= 0")
            self._known = now, (self.function.drawer, self.function.slider_values(), low, high)
        return self._known[1]

    def _where(self, samples):
        """The first and last number where f exists, or None if it doesn't go up."""
        values = self._at(samples)
        good = [k for k, v in enumerate(values) if abs(v) < float("inf")]
        if len(good) < 2 or good[-1] - good[0] + 1 != len(good):
            return None
        first, last = good[0], good[-1]
        if any(b < a - 1e-9 * abs(a) for a, b in zip(values[first:last], values[first + 1:last + 1])) \
                or not values[first] < values[last]:
            return None
        ends = []
        for inside, outside in ((first, first - 1), (last, last + 1)):
            if not 0 <= outside < len(samples):
                ends.append(samples[inside])
                continue
            a, b = _order(samples[inside]), _order(samples[outside])
            while abs(a - b) > 1:
                m = (a + b) // 2
                a, b = (m, b) if abs(self._at([_from_order(m)])[0]) < float("inf") else (a, m)
            ends.append(_from_order(a))
        return ends

    def shown(self, x):
        """Where the number x is on the axis: at the end if it's past that."""
        _, _, low, high = self.data()
        return self._at([max(low, min(high, x))])[0]

    def usual(self, a, b):
        """The usual range (a, b), changed to numbers that this axis has."""
        _, _, low, high = self.data()
        if 0 < low < 1e-9:                 # like log
            a, b = 0.01, 100
        elif low >= b:                     # only for larger numbers
            a, b = low, 10 * low
        return self.shown(a), self.shown(b)

    def sight(self, a, b):
        """The numbers from a to b, for choosing the view. A log axis would need endless room
        to go down to 0, so it stops before that."""
        low = self.data()[2]
        return self.shown(max(a, min(b, 1) / 100) if 0 < low < 1e-9 and b > 0 else a), self.shown(b)

    def name(self, label):
        """The label of the axis, like log(x)."""
        text = label
        if self.f is not None:
            name = getattr(self.f, "__name__", "")
            if LIBRARY.get(name) is self.f:
                text = f"{name}({label})"
            else:
                function = _Function(self.f, 1, 1, self.function.sliders)
                function.names = [label]
                text = function.text()
                if function.trees is None:
                    text = f"{name if name.isidentifier() else 'f'}({label})"
        if not isinstance(self.factor, _Live) and self.factor == 1:
            return text
        factor = self.factor.name if isinstance(self.factor, _Live) else f"{float(self.factor):g}"
        return f"{factor}*{f'({text})' if set(' ') & set(text) else text}"

    def about(self):
        """What the page needs to know: the factor and the name of the function."""
        name = None
        if self.f is not None:
            name = getattr(self.f, "__name__", "")
            name = name if name in AXIS_FUNCTIONS and LIBRARY.get(name) is self.f else "custom"
        return {"factor": float(self.factor), "f": name}


class _Axes:
    """The axes of a plot, each an _Axis or None for an ordinary one."""

    def __init__(self, axes):
        self.axes = axes
        self.data = tuple(a and a.data() for a in axes) if any(axes) else None

    def shown(self, d, x):
        return self.axes[d].shown(x) if self.axes[d] else x

    def usual(self, d, a, b):
        return self.axes[d].usual(a, b) if self.axes[d] else (a, b)

    def sight(self, d, a, b):
        return self.axes[d].sight(a, b) if self.axes[d] else (a, b)

    def number(self, d, shown):
        """The number at a place on axis d."""
        if not self.axes[d]:
            return shown
        return self.axes[d].function.drawer.inverse(self.axes[d].data(), shown)

    def numbers(self, d, a, b):
        """The numbers from place a to place b on axis d, as far as the axis goes."""
        if not self.axes[d]:
            return a, b
        _, _, low, high = self.axes[d].data()
        return (low if a <= self.shown(d, low) else self.number(d, a),
                high if b >= self.shown(d, high) else self.number(d, b))

    def ticks(self, d, a, b, many=40):
        """[[place, number], ...] for round numbers from place a to place b on axis d, about evenly
        apart as they are shown."""
        found, step = [], (b - a) / many
        for k in range(many):
            low, high = self.numbers(d, a + step * k, a + step * (k + 1))
            x = _simplest(float(low), float(high)) if low < high else None
            if x is None:
                continue
            place = self.places(d, [x])[0]
            if abs(place) < float("inf") and (not found or place - found[-1][0] > step * 0.45):
                found.append([place, x])
        return found

    def places(self, d, numbers):
        """Where these numbers are on axis d, NaN if the axis doesn't have them."""
        if not self.axes[d]:
            return numbers
        _, _, low, high = self.axes[d].data()
        return [v if low <= x <= high else float("nan")
                for x, v in zip(numbers, self.axes[d]._at(numbers))]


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


class _DeepAxes(_Axes):
    """Ordinary axes whose places count from base, a Num for each. For a view so small that floats
    can't tell its places apart."""

    def __init__(self, base):
        super().__init__([None] * len(base))
        self.base = base

    def shown(self, d, x):
        return float(Num(x) - self.base[d])

    def number(self, d, shown):
        return self.base[d] + Num(shown)

    def places(self, d, numbers):
        return [self.shown(d, x) if x == x else x for x in numbers]


ORDINARY = _Axes([None] * 3)
