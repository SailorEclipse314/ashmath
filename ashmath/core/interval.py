"""Interval: two numbers that the true answer is sure to lie between.

PythonInterval below and cpp/interval.cpp have the same steps written twice.
They must give the same ends, and tests/test_number.py checks that they do.
"""

from inspect import signature

from .integers import _digits
from .arithmetic import (
    MAX_EXACT, ONE, ZERO, _add, _cmp, _div, _mul, _neg, _norm, _round, _sqrt, _to_int, _top,
    _whole)
from .constants import (
    _acos_real, _acosh_real, _asin_real, _asinh_real, _atan2, _atanh_real, _check_size,
    _constant, _exp, _ln, _sin_cos, _sinh_cosh)
from .text import _show, _show_places
from .num import Num

__all__ = ["Interval"]

MINUS_ONE = (-1, 0)
DOWN, UP = -1, 1           # which way to round


# ---------------------------------------------------------------------------
# Steps on pairs x = (lower, upper) of (m, e) pairs
# ---------------------------------------------------------------------------

def _smaller(x, y):
    return x if _cmp(x, y) <= 0 else y


def _larger(x, y):
    return x if _cmp(x, y) >= 0 else y


def _has_zero(x):
    return x[0][0] <= 0 <= x[1][0]


def _negative(x):
    return _neg(x[1]), _neg(x[0])


def _size(x):
    """The interval of abs."""
    if x[0][0] >= 0:
        return x
    if not _has_zero(x):
        return _negative(x)
    return ZERO, _larger(_neg(x[0]), x[1])


def _plus(x, y, p):
    ends = []
    for a, b, to in zip(x, y, (DOWN, UP)):
        exact = _whole(a, b) and max(_top(a), _top(b)) <= MAX_EXACT
        ends.append(_add(a, b, None if exact else p, to))
    return tuple(ends)


def _product(a, b, p, to):
    exact = _whole(a, b) and _top(a) + _top(b) <= MAX_EXACT
    return _mul(a, b, None if exact else p, to)


def _times(x, y, p):
    if x[0][0] < 0 and x[1][0] <= 0:
        return _negative(_times(_negative(x), y, p))
    if y[0][0] < 0 and y[1][0] <= 0:
        return _negative(_times(x, _negative(y), p))
    x_mixed, y_mixed = x[0][0] < 0, y[0][0] < 0
    if x_mixed and y_mixed:
        return (_smaller(_product(x[0], y[1], p, DOWN), _product(x[1], y[0], p, DOWN)),
                _larger(_product(x[0], y[0], p, UP), _product(x[1], y[1], p, UP)))
    return (_product(x[1] if y_mixed else x[0], y[1] if x_mixed else y[0], p, DOWN),
            _product(x[1], y[1], p, UP))


def _over(x, y, p):
    if _has_zero(y):
        raise ZeroDivisionError("division by zero" if y[0] == y[1]
                                else "division by an interval that contains 0")
    if y[1][0] < 0:
        x, y = _negative(x), _negative(y)
    return (_div(x[0], y[0] if x[0][0] < 0 else y[1], p, DOWN),
            _div(x[1], y[1] if x[1][0] < 0 else y[0], p, UP))


# ---------------------------------------------------------------------------
# From a function's value at the ends to sure bounds
# ---------------------------------------------------------------------------

EXTRA = 10       # digits the functions get on top of p


def _nudged(y, p, to):
    """A sure bound, for a value y that was rounded to p + EXTRA digits.

    The error of y is below a unit or two in the last of those digits. Moving y
    by 10**4 times as much is certainly enough.
    """
    if not y[0]:
        return y
    return _add(y, (to, _top(y) - p - 5), p, to)


def _around(y, p):
    return _nudged(y, p, DOWN), _nudged(y, p, UP)


def _at(f, x, p):
    """Bounds for f(x). For a decimal x, these functions are only exact at 0 and
    where they are 0; everywhere else the value has infinitely many digits."""
    y = f(x, p + EXTRA)
    if not x[0] and _whole(y):
        return y, y
    return _around(y, p)


def _rising(f, x, p):
    first = _at(f, x[0], p)
    if x[0] == x[1]:
        return first
    return first[0], _at(f, x[1], p)[1]


def _falling(f, x, p):
    return _rising(f, (x[1], x[0]), p)


def _pi(p):
    return _around(_round((_constant("pi", p + EXTRA + 10), -p - EXTRA - 10), p + EXTRA), p)


# ---------------------------------------------------------------------------
# Peaks and dips of sin and cos
# ---------------------------------------------------------------------------

def _floor(x):
    m, e = x
    if e >= 0:
        return m * 10 ** e
    if _top(x) < 0:
        return -1 if m < 0 else 0
    return m // 10 ** -e


def _quarter(x):
    """Which quarter turn x is in: floor(x / (pi/2)). Only x = 0 is on a border,
    as pi is irrational, so enough digits always settle it."""
    if not x[0]:
        return 0
    twice = _mul(x, (2, 0))
    g = 20 + max(0, _top(x))
    while True:
        low, high = _over((twice, twice), _pi(g), g)
        if _floor(low) == _floor(high):
            return _floor(low)
        g *= 2


def _is_wide(x):
    """More than a full turn wide? Then there is no need to look at the ends."""
    return _cmp(_add(x[1], _neg(x[0]), 10, DOWN), (7, 0)) > 0


def _holds_border(x, first, step):
    """Does x hold one of the points n * pi/2 with n % step == first?"""
    n = _quarter(x[0]) + 1          # the next border after the lower end
    return n + (first - n) % step <= _quarter(x[1])


def _wave(f, x, p, peak):
    """sin or cos: f is 1 at peak * pi/2."""
    if _is_wide(x):
        return MINUS_ONE, ONE
    low, high = _at(f, x[0], p)
    if x[0] != x[1]:
        last = _at(f, x[1], p)
        low = MINUS_ONE if _holds_border(x, (peak + 2) % 4, 4) else _smaller(low, last[0])
        high = ONE if _holds_border(x, peak, 4) else _larger(high, last[1])
    return _larger(low, MINUS_ONE), _smaller(high, ONE)


def _sin_at(x, p):
    return _sin_cos(x, p)[0]


def _cos_at(x, p):
    return _sin_cos(x, p)[1]


def _tan_at(x, p):
    sin, cos = _sin_cos(x, p + 10)
    return _div(sin, cos, p)


def _cot_at(x, p):
    sin, cos = _sin_cos(x, p + 10)
    return _div(cos, sin, p)


def _tanh_at(x, p):
    if not x[0] or -_top(x) > p + 1:
        return _round(x, p)
    sinh, cosh = _sinh_cosh(x, p + 10)
    return _div(sinh, cosh, p)


# ---------------------------------------------------------------------------
# Powers
# ---------------------------------------------------------------------------

def _raised(x, n, p, to):
    """x ** n for x >= 0 and an int n >= 0, rounded one way at every step."""
    g = p + 10 + _digits(n)
    if _whole(x) and (_digits(x[0]) + x[1]) * n <= MAX_EXACT:
        g = p = None
    result = ONE
    while n:
        if n & 1:
            result = _mul(result, x, g, to)
        n >>= 1
        if n:
            x = _mul(x, x, g, to)
    return _round(result, p, to)


def _whole_power(x, n, p):
    if n == 0:
        return ONE, ONE
    if n % 2 == 0:
        low, high = _size(x)
        return _raised(low, n, p, DOWN), _raised(high, n, p, UP)
    return tuple(_raised(a, n, p, to) if a[0] >= 0 else _neg(_raised(_neg(a), n, p, -to))
                 for a, to in zip(x, (DOWN, UP)))


def _exp_of_product(y, x, p):
    """e**(y * ln(x)), with enough digits for the size of y * ln(x)."""
    rough = _times(y, _rising(_ln, x, 10), 10)
    for a in rough:
        _check_size(a)
    g = p + 15 + max([0] + [_top(a) + 1 for a in rough if a[0]])
    return _rising(_exp, _times(y, _rising(_ln, x, g), g), p)


def _is_exact_root(c, n, x):
    """Is c**n exactly x? c is the one number with p digits it could be."""
    have, length = _digits(x[0]), _digits(c[0])
    if c[0] != 1:                       # is c**n too long to be x?
        if n > 4 * have or (length - 1) * n >= have:
            return False
    return (c[0] ** n, c[1] * n) == x


def _root_at(x, n, p):
    if not x[0]:
        return ZERO, ZERO
    g = p + 15
    g += max([0] + [_top(a) + 1 for a in _rising(_ln, (x, x), g) if a[0]])
    whole = _norm(n, 0)
    low, high = _rising(_exp, _over(_rising(_ln, (x, x), g), (whole, whole), g), p)
    middle = _div(_add(low, high), (2, 0), p)
    return (middle, middle) if _is_exact_root(middle, n, x) else (low, high)


def _need(fine, text):
    if not fine:
        raise ValueError(text)


# ---------------------------------------------------------------------------
# The class
# ---------------------------------------------------------------------------

class PythonInterval:
    """An interval kept as two (m, e) pairs. Interval is its only subclass."""

    __slots__ = ("_ends",)

    def __new__(cls, *args, **kwargs):
        return cls._create(*args, **kwargs)

    @staticmethod
    def _results_are(cls):
        """Tells the C++ version about Interval. Nothing to do here."""

    @classmethod
    def _make(cls, ends):
        _need(_cmp(*ends) <= 0, "the lower end is above the upper end")
        new = object.__new__(cls)
        new._ends = ends
        return new

    @property
    def lower(self):
        """The lower end, a Num."""
        return Num._make((self._ends[0], ZERO))

    @property
    def upper(self):
        """The upper end, a Num."""
        return Num._make((self._ends[1], ZERO))

    # ---- arithmetic ----

    def __pos__(self):
        return self

    def __neg__(self):
        return self._make(_negative(self._ends))

    def __abs__(self):
        return self._make(_size(self._ends))

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._make(_plus(self._ends, other._ends, Num._p()))

    __radd__ = __add__

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._make(_times(self._ends, other._ends, Num._p()))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._make(_over(self._ends, other._ends, Num._p()))

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __pow__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        p, x, y = Num._p(), self._ends, other._ends
        if y[0] == y[1]:
            if _whole(y[0]) and _top(y[0]) < 1000:
                n = _to_int(y[0])
                if n >= 0:
                    return self._make(_whole_power(x, n, p))
                if _has_zero(x):
                    raise ZeroDivisionError("zero can't be raised to a negative power")
                return self._make(_over((ONE, ONE), _whole_power(x, -n, p + 10), p))
            if y[0] == (5, -1):
                return self.sqrt()
        _need(x[0][0] >= 0,
              "an interval with negative numbers can only be raised to a whole number")
        if x[0][0]:
            return self._make(_exp_of_product(y, x, p))
        if y[0][0] <= 0:
            raise ZeroDivisionError("zero can't be raised to that power")
        if not x[1][0]:
            return self._make((ZERO, ZERO))
        return self._make((ZERO, _exp_of_product(y, (x[1], x[1]), p)[1]))

    def __rpow__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other ** self

    # ---- functions ----

    @classmethod
    def pi(cls):
        """An interval that is sure to hold pi."""
        return cls._make(_pi(Num._p()))

    def sqrt(self):
        """The square root."""
        low, high = self._ends
        _need(low[0] >= 0, "sqrt needs an interval without negative numbers")
        p = Num._p()
        return self._make((_sqrt(low, p, DOWN), _sqrt(high, p, UP)))

    def root(self, n):
        """The n-th root, e.g. Interval(8).root(3) is 2."""
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a whole number, 1 or more")
        low, high = self._ends
        _need(low[0] >= 0, "root needs an interval without negative numbers")
        p = Num._p()
        first = _root_at(low, n, p)
        return self._make(first if low == high else (first[0], _root_at(high, n, p)[1]))

    def exp(self):
        """e to this power."""
        return self._make(_rising(_exp, self._ends, Num._p()))

    def _ln(self, p):
        _need(self._ends[0][0] > 0, "log needs an interval of positive numbers")
        return _rising(_ln, self._ends, p)

    def ln(self):
        """The natural log."""
        return self._make(self._ln(Num._p()))

    def log(self, base=10):
        """The log in any base, 10 if left out."""
        base = self._other(base)
        if base is None:
            raise TypeError("base must be a number")
        p = Num._p()
        return self._make(_over(self._ln(p + 10), base._ln(p + 10), p))

    def sin(self):
        """The sine, in radians."""
        return self._make(_wave(_sin_at, self._ends, Num._p(), 1))

    def cos(self):
        """The cosine, in radians."""
        return self._make(_wave(_cos_at, self._ends, Num._p(), 0))

    def tan(self):
        """The tangent, in radians."""
        x = self._ends
        if not _is_wide(x):
            result = _rising(_tan_at, x, Num._p())
            if x[0] == x[1] or not _holds_border(x, 1, 2):
                return self._make(result)
        raise ZeroDivisionError("tan is infinite somewhere in this interval")

    def cot(self):
        """The cotangent, in radians."""
        x = self._ends
        if not _is_wide(x) and not _has_zero(x):
            result = _falling(_cot_at, x, Num._p())
            if x[0] == x[1] or not _holds_border(x, 0, 2):
                return self._make(result)
        raise ZeroDivisionError("cot is infinite somewhere in this interval")

    def sinh(self):
        """The hyperbolic sine."""
        return self._make(_rising(lambda x, p: _sinh_cosh(x, p)[0], self._ends, Num._p()))

    def cosh(self):
        """The hyperbolic cosine."""
        low, high = _rising(lambda x, p: _sinh_cosh(x, p)[1], _size(self._ends), Num._p())
        return self._make((_larger(low, ONE), high))

    def tanh(self):
        """The hyperbolic tangent."""
        low, high = _rising(_tanh_at, self._ends, Num._p())
        return self._make((_larger(low, MINUS_ONE), _smaller(high, ONE)))

    def _need_within_1(self, name):
        low, high = self._ends
        _need(_cmp(low, MINUS_ONE) >= 0 and _cmp(high, ONE) <= 0,
              f"{name} needs an interval between -1 and 1")

    def asin(self):
        """The inverse sine."""
        self._need_within_1("asin")
        return self._make(_rising(_asin_real, self._ends, Num._p()))

    def acos(self):
        """The inverse cosine."""
        self._need_within_1("acos")
        return self._make(_falling(_acos_real, self._ends, Num._p()))

    def atan(self):
        """The inverse tangent."""
        return self._make(_rising(lambda x, p: _atan2(x, ONE, p), self._ends, Num._p()))

    def asinh(self):
        """The inverse hyperbolic sine."""
        return self._make(_rising(_asinh_real, self._ends, Num._p()))

    def acosh(self):
        """The inverse hyperbolic cosine."""
        _need(_cmp(self._ends[0], ONE) >= 0,
              "acosh needs an interval of numbers that are 1 or more")
        return self._make(_rising(_acosh_real, self._ends, Num._p()))

    def atanh(self):
        """The inverse hyperbolic tangent."""
        low, high = self._ends
        _need(_cmp(low, MINUS_ONE) > 0 and _cmp(high, ONE) < 0,
              "atanh needs an interval between -1 and 1, without those two")
        return self._make(_rising(_atanh_real, self._ends, Num._p()))

    # ---- comparing ----

    def __eq__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._ends == other._ends

    __hash__ = None         # Interval has it

    def _compare(self, other, less):
        """less(self, other), or None if other isn't a number."""
        other = self._other(other)
        return None if other is None else less(self._ends, other._ends)

    def __lt__(self, other):
        answer = self._compare(other, _certainly_less)
        return NotImplemented if answer is None else answer

    def __le__(self, other):
        answer = self._compare(other, _certainly_at_most)
        return NotImplemented if answer is None else answer

    def __gt__(self, other):
        answer = self._compare(other, lambda x, y: _certainly_less(y, x))
        return NotImplemented if answer is None else answer

    def __ge__(self, other):
        answer = self._compare(other, lambda x, y: _certainly_at_most(y, x))
        return NotImplemented if answer is None else answer

    def __bool__(self):
        zero = _has_zero(self._ends)
        _need(not zero or self._ends == (ZERO, ZERO),
              "can't tell if this is zero, because the interval contains 0")
        return not zero


def _certainly_less(x, y):
    if _cmp(x[1], y[0]) < 0:
        return True
    _need(_cmp(x[0], y[1]) >= 0, "can't tell which is less, because the intervals overlap")
    return False


def _certainly_at_most(x, y):
    if _cmp(x[1], y[0]) <= 0:
        return True
    _need(_cmp(x[0], y[1]) > 0, "can't tell which is less, because the intervals overlap")
    return False


try:
    from .._native import IntervalNumber
except ImportError:            # not built, or built from older code
    IntervalNumber = PythonInterval


class Interval(IntervalNumber):
    """All the real numbers from lower to upper, both included.

    Whatever numbers you take from the intervals you start with, the answer is sure to be in the
    interval you get: every lower end is rounded down and every upper end up.

    Parameters
    ----------
    lower : number, str or Interval
        The lower end. Without upper, the one number that the interval holds, exactly as written:
        ``Interval("0.1")`` is exactly 0.1.
    upper : number, str or Interval, optional
        The upper end.

    Raises
    ------
    ValueError
        If the lower end is above the upper end.
    TypeError
        If an end isn't real.

    See Also
    --------
    ComplexInterval : The same for complex numbers.
    proven_roots : All the roots of a function, with proof.
    proven_integral : An interval that is sure to hold an integral.

    Notes
    -----
    Interval works with ``+ - * / **`` and abs, and with sqrt, exp, ln, sin and many other
    functions.

    pi() and e() are rounded numbers, so use Interval.pi() and Interval.e() here.

    x < y is True or False only if that holds for all numbers in x and y. If it depends on which
    ones you take, it raises a ValueError. x == y asks if both ends are the same. y in x asks if
    x holds all of y.

    Intervals don't know where they came from. If x is [1, 2] then ``x - x`` is [-1, 1], as if they
    were two different numbers, and ``x*x`` can be wider than ``x**2``. Use each variable once where you
    can.

    Examples
    --------
    >>> Interval(1, 2) + Interval(3, 5)
    Interval('4', '7')
    >>> sqrt(Interval(2))
    Interval('1.4142135623730950488016887242096980785696718753769', '1.414213562373095048801688724209698078569671875377')
    >>> sin(Interval(1, 2))
    Interval('0.84147098480789650665250232163029899962256306079837', '1')
    >>> Interval("9.79", "9.83") < 10
    True
    >>> 3 in Interval(1, 2)
    False
    >>> Interval(1, 2) - Interval(1, 2)
    Interval('-1', '1')
    """

    __slots__ = ()

    @classmethod
    def _create(cls, lower, upper=None):
        """What Interval(lower, upper) returns."""
        first = cls._read(lower)
        return cls._make((first[0], first[1] if upper is None else cls._read(upper)[1]))

    @staticmethod
    def _read(value):
        """The two ends of a number, text or an interval."""
        if isinstance(value, Interval):
            return value._ends
        re, im = Num._read(value)
        if im[0]:
            raise TypeError("an Interval only holds real numbers; use ComplexInterval")
        return re, re

    @staticmethod
    def _other(value):
        """Turn the other side of an operator into an Interval, or None if it can't."""
        if isinstance(value, Interval):
            return value
        value = Num._other(value)
        return None if value is None else Interval(value)

    @staticmethod
    def e():
        """An interval that is sure to hold Euler's number."""
        return Interval(1).exp()

    def sec(self):
        """The secant, 1/cos, in radians."""
        return 1 / self._with_more_digits("cos")

    def csc(self):
        """The cosecant, 1/sin, in radians."""
        return 1 / self._with_more_digits("sin")

    def _with_more_digits(self, name):
        old = Num.precision
        Num.precision = Num._p() + 5
        try:
            return getattr(self, name)()
        finally:
            Num.precision = old

    # ---- as a set of numbers ----

    @property
    def midpoint(self):
        """The number halfway, rounded (but always inside)."""
        low, high = self._ends
        p = Num._p()
        middle = _div(_add(low, high, p + 10), (2, 0), p)
        return Num._make((_smaller(_larger(middle, low), high), ZERO))

    @property
    def width(self):
        """upper - lower, rounded up."""
        low, high = self._ends
        return Num._make((_add(high, _neg(low), Num._p(), UP), ZERO))

    def __contains__(self, other):
        """Is this number, or all of this interval, in here?"""
        low, high = self._read(other)
        return _cmp(self._ends[0], low) <= 0 and _cmp(high, self._ends[1]) <= 0

    def __and__(self, other):
        """The part that both have. A ValueError if there is none."""
        other = self._other(other)
        if other is None:
            return NotImplemented
        x, y = self._ends, other._ends
        low, high = _larger(x[0], y[0]), _smaller(x[1], y[1])
        _need(_cmp(low, high) <= 0, "these intervals have no number in common")
        return self._make((low, high))

    def __or__(self, other):
        """The smallest interval that holds both."""
        other = self._other(other)
        if other is None:
            return NotImplemented
        x, y = self._ends, other._ends
        return self._make((_smaller(x[0], y[0]), _larger(x[1], y[1])))

    __rand__, __ror__ = __and__, __or__

    def __hash__(self):
        low, high = self.lower, self.upper
        return hash(low) if low == high else hash((low, high))

    # ---- display ----

    def __str__(self):
        return f"[{self.lower}, {self.upper}]"

    def __repr__(self):
        if self._ends[0] == self._ends[1]:
            return f"Interval('{self.lower}')"
        return f"Interval('{self.lower}', '{self.upper}')"

    def __format__(self, spec):
        """f'{x:.10f}' gives 10 decimal places, f'{x:.10}' 10 significant digits.
        Both round the ends outwards."""
        kind = spec[-1:] if spec[-1:] in ("f", "g") else ""
        count = spec[1:len(spec) - len(kind)]
        if not (spec.startswith(".") and count and all(c in "0123456789" for c in count)):
            return format(str(self), spec)
        n = int(count)
        if kind == "f":
            low, high = (_show_places(_to_places_toward(x, n, to), n)
                         for x, to in zip(self._ends, (DOWN, UP)))
        else:
            low, high = (_show(_round(x, max(n, 1), to)) for x, to in zip(self._ends, (DOWN, UP)))
        return f"[{low}, {high}]"

    def __reduce__(self):      # for pickle and copy
        return Interval._make, (self._ends,)


def _to_places_toward(x, places, to):
    """Round down or up to a number of digits after the decimal point."""
    m, e = x
    if e >= -places:
        return x
    if _top(x) < -places:
        q = to if (m > 0) == (to > 0) else 0
    else:
        unit = 10 ** (-places - e)
        q = m // unit if to < 0 else -(-m // unit)
    return _norm(q, -places)


IntervalNumber._results_are(Interval)
Interval.__signature__ = signature(Interval._create)       # as for Num
