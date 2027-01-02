"""Number: the arithmetic and functions behind Num, in C++ when that's built, else in Python.

PythonNumber below and cpp/python_number.cpp are the same class written twice.
They must give the same answers, and tests/test_number.py checks that they do.
"""

from .integers import _digits, _int_to_str
from .arithmetic import (
    MAX_EXACT, ONE, ZERO, _abs, _add, _cabs, _cdiv, _cmp, _cmul, _csqrt, _div, _mul, _neg,
    _norm, _round, _to_int, _top, _whole)
from .constants import (
    _acos_real, _acosh_real, _asin_real, _asinh_real, _atan2, _atanh_real, _cexp, _cln,
    _constant, _cpow, _cpow_int, _half_pi, _ln, _sin_cos, _sinh_cosh, _tidy)

__all__ = []


class PythonNumber:
    """A complex number kept as two pairs of ints. (m, e) means m * 10**e.

    Num, its only subclass, adds the precision setting, and reading and printing.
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
        """The real part."""
        return self._make((self._re, ZERO))

    @property
    def imag(self):
        """The imaginary part."""
        return self._make((self._im, ZERO))

    def is_real(self):
        """Is the imaginary part 0?"""
        return self._im[0] == 0

    def is_integer(self):
        """Is this a real whole number?"""
        return self.is_real() and _whole(self._re)

    def conjugate(self):
        """The number with its imaginary part negated."""
        return self._make((self._re, _neg(self._im)))

    def arg(self):
        """Angle in radians, from -pi to pi."""
        return self._make((_atan2(self._im, self._re, self._p()), ZERO))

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
            if not x[0] and not y[0]:                  # the imaginary parts of most numbers
                parts.append(ZERO)
                continue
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
        if not z[1][0] and not w[1][0]:                # both are real
            x, y = z[0], w[0]
            exact = x[1] >= 0 and y[1] >= 0 and _top(x) + _top(y) <= MAX_EXACT
            return self._make((_mul(x, y, None if exact else self._p()), ZERO))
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
        if other is None:
            return NotImplemented
        p = self._p()
        if other.is_integer() and _top(other._re) < 1000:
            n = _to_int(other._re)
            if n >= 0:
                return self._make(_cpow_int(self._z, n, p))
            if not self:
                raise ZeroDivisionError("zero can't be raised to a negative power")
            bottom = _cpow_int(self._z, -n, p + 10)
            return self._make(_cdiv((ONE, ZERO), bottom, p))
        if not self:
            if other._re[0] > 0:
                return self._make((ZERO, ZERO))
            raise ZeroDivisionError("zero can't be raised to that power")
        if other._z == ((5, -1), ZERO):
            return self.sqrt()
        return self._make(_tidy(_cpow(self._z, other._z, p), p))

    def __rpow__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other ** self

    def _times_i(self):
        """self * i, done exactly (no rounding)."""
        return self._make((_neg(self._im), self._re))

    def _over_i(self):
        """self / i, done exactly."""
        return self._make((self._im, _neg(self._re)))

    # ---- functions ----

    def sqrt(self):
        """The principal square root."""
        return self._make(_csqrt(self._z, self._p()))

    def root(self, n):
        """The principal n-th root, e.g. Num(8).root(3) is 2."""
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a whole number, 1 or more")
        if not self:
            return self
        p = self._p()
        g = p + 15 + _digits(_top(self._re)) + _digits(_top(self._im))
        power = _cdiv(_cln(self._z, g), ((n, 0), ZERO), g)
        return self._make(_tidy(_cexp(power, p + 5), p))

    def exp(self):
        """e to this power."""
        p = self._p()
        return self._make(_tidy(_cexp(self._z, p + 5), p))

    def ln(self):
        """The natural log."""
        return self._make(_cln(self._z, self._p()))

    def log(self, base=10):
        """The log in any base, 10 if left out."""
        base = self._other(base)
        if base is None:
            raise TypeError("base must be a number")
        p = self._p()
        bottom = _cln(base._z, p + 10)
        top = _cln(self._z, p + 10)
        return self._make(tuple(_round(x, p) for x in _cdiv(top, bottom, p + 5)))

    def _sin_and_cos(self):
        p = self._p()
        g = p + 10
        sin, cos = _sin_cos(self._re, g)
        if self.is_real():
            return (_round(sin, p), ZERO), (_round(cos, p), ZERO)
        sinh, cosh = _sinh_cosh(self._im, g)
        return (_tidy((_mul(sin, cosh), _mul(cos, sinh)), p),
                _tidy((_mul(cos, cosh), _neg(_mul(sin, sinh))), p))

    def sin(self):
        """The sine, in radians."""
        return self._make(self._sin_and_cos()[0])

    def cos(self):
        """The cosine, in radians."""
        return self._make(self._sin_and_cos()[1])

    def tan(self):
        """The tangent, in radians."""
        p = self._p()
        g = p + 10
        sin, cos = _sin_cos(self._re, g)
        if self.is_real():
            return self._make((_div(sin, cos, p), ZERO))
        sinh, cosh = _sinh_cosh(self._im, g)
        top = (_mul(sin, cosh), _mul(cos, sinh))
        bottom = (_mul(cos, cosh), _neg(_mul(sin, sinh)))
        return self._make(_tidy(_cdiv(top, bottom, g), p))

    @classmethod
    def pi(cls):
        """Pi to the current precision."""
        p = cls._p()
        return cls._make((_round((_constant("pi", p + 10), -p - 10), p), ZERO))

    def sinh(self):
        """The hyperbolic sine."""
        if self.is_real():
            return self._make((_sinh_cosh(self._re, self._p())[0], ZERO))
        return self._times_i().sin()._over_i()

    def cosh(self):
        """The hyperbolic cosine."""
        if self.is_real():
            return self._make((_sinh_cosh(self._re, self._p())[1], ZERO))
        return self._times_i().cos()

    def tanh(self):
        """The hyperbolic tangent."""
        p = self._p()
        x = self._re
        if not self.is_real():
            return self._times_i().tan()._over_i()
        if -_top(x) > p + 1 if x[0] else True:
            return self._make((_round(x, p), ZERO))
        sinh, cosh = _sinh_cosh(x, p + 10)
        return self._make((_div(sinh, cosh, p), ZERO))

    # Inverse functions. For a real input outside the usual range (asin(2),
    # acosh(-3), ...) the answer is complex, and matches Python's cmath.

    def _guarded(self, formula):
        """Run a complex formula with extra digits, then round back.

        The extra digits make up for what is lost to cancellation near
        the points where these functions misbehave (0, +-1, +-i, huge z).
        """
        p = self._p()
        z = self._z
        square = _cmul(z, z, p + 10)
        extra = 20
        size = _cabs(z, 10)
        if size[0]:
            extra += 2 * abs(_top(size))
        for sign in (1, -1):
            near = (_add(ONE, _mul((sign, 0), square[0]), p + 10),
                    _mul((sign, 0), square[1]))
            near = _cabs(near, 10)
            if near[0]:
                extra += max(0, -_top(near))
        cls = type(self)
        old = cls.precision
        cls.precision = p + extra
        try:
            result = formula(self)
        finally:
            cls.precision = old
        return self._make(_tidy(result._z, p))

    def asin(self):
        """The inverse sine."""
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(
                lambda z: (z._times_i() + (1 - z).sqrt() * (1 + z).sqrt()).ln()._over_i())
        if _cmp(_abs(x), ONE) <= 0:
            return self._make((_asin_real(x, p), ZERO))
        half_pi = _half_pi(p)
        return self._make((half_pi if x[0] > 0 else _neg(half_pi),
                          _acosh_real(_abs(x), p)))

    def acos(self):
        """The inverse cosine."""
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(
                lambda z: (z + ((1 - z).sqrt() * (1 + z).sqrt())._times_i()).ln()._over_i())
        if _cmp(_abs(x), ONE) <= 0:
            return self._make((_acos_real(x, p), ZERO))
        pi = _round((_constant("pi", p + 10), -p - 10), p)
        return self._make((ZERO if x[0] > 0 else pi, _neg(_acosh_real(_abs(x), p))))

    def atan(self):
        """The inverse tangent."""
        if self.is_real():
            return self._make((_atan2(self._re, ONE, self._p()), ZERO))
        if self._z in ((ZERO, ONE), (ZERO, (-1, 0))):
            raise ValueError("atan(i) and atan(-i) are infinite")
        return self._guarded(
            lambda z: ((1 - z._times_i()).ln() - (1 + z._times_i()).ln())._times_i() / 2)

    def asinh(self):
        """The inverse hyperbolic sine."""
        if self.is_real():
            return self._make((_asinh_real(self._re, self._p()), ZERO))
        return self._times_i().asin()._over_i()

    def acosh(self):
        """The inverse hyperbolic cosine."""
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: (z + (z - 1).sqrt() * (z + 1).sqrt()).ln())
        if _cmp(x, ONE) >= 0:
            return self._make((_acosh_real(x, p), ZERO))
        if _cmp(x, (-1, 0)) >= 0:
            return self._make((ZERO, _acos_real(x, p)))
        pi = _round((_constant("pi", p + 10), -p - 10), p)
        return self._make((_acosh_real(_abs(x), p), pi))

    def atanh(self):
        """The inverse hyperbolic tangent."""
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: ((1 + z).ln() - (1 - z).ln()) / 2)
        c = _cmp(_abs(x), ONE)
        if c == 0:
            raise ValueError("atanh(1) and atanh(-1) are infinite")
        if c < 0:
            return self._make((_atanh_real(x, p), ZERO))
        ax = _abs(x)
        g = p + 10 + max(0, -_top(_add(ax, (-1, 0), p + 10)))
        ratio = _div(_add(ax, ONE, g), _add(ax, (-1, 0), g), g)
        re = _div(_ln(ratio, p + 5), (2, 0), p)
        return self._make((re if x[0] > 0 else _neg(re), _half_pi(p)))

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
