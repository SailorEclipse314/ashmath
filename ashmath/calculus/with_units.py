"""Integrals over numbers with units: the units come off, and the answer gets them back."""

from contextlib import contextmanager

from ..core import state
from ..core.expressions import Expr
from ..core.functions import real
from ..core.num import Num
from ..core.precision import _round_to
from ..core.state import _WithUnits
from ..core.vector import Vector
from .to_infinity import _as_infinity

__all__ = []


@contextmanager
def _known_units():
    """Symbols inside this are plain numbers, whose units are looked after separately."""
    state._units[0] += 1
    try:
        yield
    finally:
        state._units[0] -= 1


def _is_zero(value):
    if isinstance(value, Vector):
        return all(_is_zero(part) for part in value)
    return isinstance(value, (Num, int, float, complex)) and not value


def _between(a, b):
    """A number between two limits, to try an inner limit at."""
    if _as_infinity(a):
        a, b = b, a
    if _as_infinity(a):
        return Num(1)
    if _as_infinity(b):
        return Num(a) + (1 if real(_as_infinity(b).direction) > 0 else -1)
    return (Num(a) + Num(b)) / 2


def _integral_with_units(lows, highs, f, n, precision, integrate):
    """integral() for limits or a function with units. integrate does it for plain numbers."""
    from ..physics.quantities import _make, _taken_as, _units_of
    units, ones = [], []                         # the unit of each variable, and 1 of it
    middle = []                                  # a point inside, to try the inner limits at

    def with_units(numbers):
        return [_make(x, unit) if unit else x for x, unit in zip(numbers, units)]

    def value(given, numbers):
        return given(*with_units(numbers)) if callable(given) and not isinstance(given, Num) else given

    def plain_limit(given, unit):
        """The limit as a plain number, or a function that gives one."""
        def number(*outside):
            limit = value(given, outside)
            if _as_infinity(limit):
                return limit
            return _taken_as(limit, unit, "the limits don't fit together")
        return number if callable(given) and not isinstance(given, Num) else number()

    plain_lows, plain_highs = [], []
    for low, high in zip(lows, highs):
        ends = [value(low, middle), value(high, middle)]
        end = next((x for x in ends if isinstance(x, _WithUnits)), None)
        unit = {} if end is None else end._as_variable()._units
        plain = [plain_limit(low, unit), plain_limit(high, unit)]
        plain_lows.append(plain[0])
        plain_highs.append(plain[1])
        middle.append(_between(*[x(*middle) if callable(x) and not isinstance(x, Num) else x
                                 for x in plain]))
        units.append(unit)
        ones.append(1 if end is None else end._one_of_it())
    found = []                                   # the unit of f

    def g(*x):
        """f without units."""
        if any(isinstance(v, Expr) for v in x):
            with _known_units():
                return without(f(*with_units(x)))
        return without(f(*with_units(x)))

    def without(y):
        if not found:
            if _is_zero(y):                      # 0 fits any unit
                return y
            found.append(_units_of(y) if isinstance(y, _WithUnits) else {})
        return _taken_as(y, found[0], "the function gives different units")

    if n == 1:
        def g1(x):                               # one that can be seen to take one number
            return g(x)
        answer = integrate(plain_lows[0], plain_highs[0], g1, 1, precision + 3, precision)
    else:
        answer = integrate(plain_lows, plain_highs, g, n, precision + 3, precision)
    old = Num.precision
    Num.precision = max(old, precision + 5)
    try:
        answer = _make(answer, found[0]) if found and found[0] else answer
        for one in ones:
            answer = answer * one
    finally:
        Num.precision = old

    def rounded(number):
        if isinstance(number, Vector):
            return Vector([rounded(part) for part in number])
        return _round_to(number, abs(number), precision)
    return answer._with(rounded) if isinstance(answer, _WithUnits) else rounded(answer)
