"""Number: the arithmetic behind Num, in C++ when that's built, else in Python.

PythonNumber below and cpp/python_number.cpp are the same class written twice.
They must give the same answers, and tests/test_number.py checks that they do.
"""

from .integers import _int_to_str
from .arithmetic import (
    MAX_EXACT, ZERO, _abs, _add, _cabs, _cdiv, _cmp, _cmul, _csqrt, _neg, _norm, _to_int,
    _top, _whole)

__all__ = []


class PythonNumber:
    """A complex number kept as two pairs of ints. (m, e) means m * 10**e.

    Num, its only subclass, adds the precision setting, the functions and
    reading and printing.
    """

    __slots__ = ("_re", "_im")

    def __new__(cls, *args, **kwargs):
        return cls._create(*args, **kwargs)

    @staticmethod
    def _results_are(cls):
        """Tells the C++ version about Num. Nothing to do here."""

    @classmethod
    def _make(cls, parts):
        new = object.__new__(cls)
        new._re, new._im = parts
        return new

    def _digit_parts(self):
        """(is it negative, digits, e) for each part, for printing."""
        return tuple((m < 0, _int_to_str(abs(m)), e) for m, e in self._z)

    @property
    def _z(self):
        return self._re, self._im

    # ---- parts ----

    @property
    def real(self):
        return self._make((self._re, ZERO))

    @property
    def imag(self):
        return self._make((self._im, ZERO))

    def is_real(self):
        return self._im[0] == 0

    def is_integer(self):
        return self.is_real() and _whole(self._re)

    def conjugate(self):
        return self._make((self._re, _neg(self._im)))

    # ---- arithmetic ----

    def __pos__(self):
        return self

    def __neg__(self):
        return self._make((_neg(self._re), _neg(self._im)))

    def __abs__(self):
        if self.is_real():
            return self._make((_abs(self._re), ZERO))
        return self._make((_cabs(self._z, self._p()), ZERO))

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        parts = []
        for x, y in zip(self._z, other._z):
            exact = _whole(x, y) and max(_top(x), _top(y)) <= MAX_EXACT
            parts.append(_add(x, y, None if exact else self._p()))
        return self._make(tuple(parts))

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
        z, w = self._z, other._z
        exact = (_whole(*z, *w)
                 and max(map(_top, z)) + max(map(_top, w)) <= MAX_EXACT)
        return self._make(_cmul(z, w, None if exact else self._p()))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._make(_cdiv(self._z, other._z, self._p()))

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __divmod__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        if not (self.is_real() and other.is_real()):
            raise TypeError("// and % only work on real numbers")
        x, y = self._re, other._re
        if not y[0]:
            raise ZeroDivisionError("division by zero")
        e = min(x[1], y[1])
        if max(x[1], y[1]) - e > MAX_EXACT:
            raise OverflowError("numbers are too far apart in size for // and %")
        q, r = divmod(x[0] * 10 ** (x[1] - e), y[0] * 10 ** (y[1] - e))
        return self._make((_norm(q, 0), ZERO)), self._make((_norm(r, e), ZERO))

    def __rdivmod__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else divmod(other, self)

    def __floordiv__(self, other):
        result = self.__divmod__(other)
        return result if result is NotImplemented else result[0]

    def __rfloordiv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other // self

    def __mod__(self, other):
        result = self.__divmod__(other)
        return result if result is NotImplemented else result[1]

    def __rmod__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other % self

    def __pow__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._general_power(other)

    def __rpow__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other ** self

    def sqrt(self):
        return self._make(_csqrt(self._z, self._p()))

    def _times_i(self):
        """self * i, done exactly (no rounding)."""
        return self._make((_neg(self._im), self._re))

    def _over_i(self):
        """self / i, done exactly."""
        return self._make((self._im, _neg(self._re)))

    # ---- comparing ----

    def __eq__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._z == other._z

    def __hash__(self):
        if self.is_integer() and _top(self._re) <= MAX_EXACT:
            return hash(_to_int(self._re))
        return hash(float(self) if self.is_real() else complex(self))

    def _compare(self, other):
        other = self._other(other)
        if other is None:
            return None
        if not (self.is_real() and other.is_real()):
            raise TypeError("complex numbers have no order; compare abs() instead")
        return _cmp(self._re, other._re)

    def __lt__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c < 0

    def __le__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c <= 0

    def __gt__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c > 0

    def __ge__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c >= 0

    def __bool__(self):
        return bool(self._re[0] or self._im[0])


try:
    from .._native import Number
except ImportError:            # not built, or built from older code
    Number = PythonNumber
