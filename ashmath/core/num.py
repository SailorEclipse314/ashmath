"""Num: an arbitrary-precision number, real or complex. I is the imaginary unit."""

from .integers import _digits
from .state import _tracing
from .arithmetic import (
    MAX_EXACT, ONE, ZERO, _abs, _add, _cabs, _cdiv, _cmp, _cmul, _csqrt, _div, _mul, _neg,
    _norm, _round, _to_int, _top, _whole)
from .constants import (
    _acos_real, _acosh_real, _asin_real, _asinh_real, _atan2, _atanh_real, _cexp, _cln,
    _constant, _cpow, _cpow_int, _half_pi, _ln, _sin_cos, _sinh_cosh, _tidy)
from .text import _join, _parse, _show, _show_places, _to_places

__all__ = ["Num", "I"]


class Num:
    """An arbitrary precision real or complex number. Values never change."""

    __slots__ = ("_re", "_im")

    precision = 50     # significant digits; set with Num.precision = 100

    def __new__(cls, value=0, imag=0):
        if isinstance(value, (_Dual, Expr)) or isinstance(imag, (_Dual, Expr)):
            if isinstance(imag, int) and imag == 0:
                return value                  # inside derivative()
            return (value if isinstance(value, Expr) else _lift(value)) + I * imag
        return object.__new__(cls)

    def __init__(self, value=0, imag=0):
        re, im = self._read(value)
        if not (isinstance(imag, int) and imag == 0):
            extra = self._read(imag)
            if im[0] or extra[1][0]:
                raise ValueError("with two arguments, both must be real")
            im = extra[0]
        self._re, self._im = re, im

    @staticmethod
    def _read(value):
        if isinstance(value, Num):
            return value._re, value._im
        if isinstance(value, int):
            return _norm(int(value), 0), ZERO
        if isinstance(value, float):
            return _parse(repr(float(value)))
        if isinstance(value, complex):
            return _parse(repr(value.real))[0], _parse(repr(value.imag))[0]
        if isinstance(value, str):
            return _parse(value)
        raise TypeError(f"can't make a Num from {type(value).__name__}")

    @staticmethod
    def _make(parts):
        new = object.__new__(Num)
        new._re, new._im = parts
        return new

    @staticmethod
    def _other(value):
        """Turn the other side of an operator into a Num, or None if it can't."""
        if isinstance(value, Num):
            return value
        if isinstance(value, (int, float, complex)):
            try:
                return Num(value)
            except ValueError:      # inf or nan
                return None
        return None

    @staticmethod
    def _p():
        p = Num.precision
        if not isinstance(p, int) or p < 1:
            raise ValueError("Num.precision must be a whole number, 1 or more")
        return p

    @property
    def _z(self):
        return self._re, self._im

    # ---- parts ----

    @property
    def real(self):
        return Num._make((self._re, ZERO))

    @property
    def imag(self):
        return Num._make((self._im, ZERO))

    def is_real(self):
        return self._im[0] == 0

    def is_integer(self):
        return self.is_real() and _whole(self._re)

    def conjugate(self):
        return Num._make((self._re, _neg(self._im)))

    def arg(self):
        """Angle in radians, from -pi to pi."""
        return Num._make((_atan2(self._im, self._re, self._p()), ZERO))

    # ---- display ----

    def __str__(self):
        if self.is_real():
            return _show(self._re)
        return _join(_show(self._re) if self._re[0] else None, _show(self._im))

    def __repr__(self):
        return f"Num('{self}')"

    def __format__(self, spec):
        """f'{x:.10f}' gives 10 decimal places, f'{x:.10}' 10 significant digits."""
        kind = spec[-1:] if spec[-1:] in ("f", "g") else ""
        count = spec[1:len(spec) - len(kind)]
        if not (spec.startswith(".") and count and all(c in "0123456789" for c in count)):
            return format(str(self), spec)
        n = int(count)
        if kind == "f":
            def show(x):
                return _show_places(x, n)
        else:
            def show(x):
                return _show(_round(x, max(n, 1)))
        if self.is_real():
            return show(self._re)
        return _join(show(self._re) if self._re[0] else None, show(self._im))

    # ---- arithmetic ----

    def __pos__(self):
        return self

    def __neg__(self):
        return Num._make((_neg(self._re), _neg(self._im)))

    def __abs__(self):
        if self.is_real():
            return Num._make((_abs(self._re), ZERO))
        return Num._make((_cabs(self._z, self._p()), ZERO))

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        parts = []
        for x, y in zip(self._z, other._z):
            exact = _whole(x, y) and max(_top(x), _top(y)) <= MAX_EXACT
            parts.append(_add(x, y, None if exact else self._p()))
        return Num._make(tuple(parts))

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
        return Num._make(_cmul(z, w, None if exact else self._p()))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return Num._make(_cdiv(self._z, other._z, self._p()))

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
        return Num(q), Num._make((_norm(r, e), ZERO))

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
                return Num._make(_cpow_int(self._z, n, p))
            if not self:
                raise ZeroDivisionError("zero can't be raised to a negative power")
            bottom = _cpow_int(self._z, -n, p + 10)
            return Num._make(_cdiv((ONE, ZERO), bottom, p))
        if not self:
            if other._re[0] > 0:
                return Num(0)
            raise ZeroDivisionError("zero can't be raised to that power")
        if other._z == ((5, -1), ZERO):
            return self.sqrt()
        return Num._make(_tidy(_cpow(self._z, other._z, p), p))

    def __rpow__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other ** self

    # ---- functions ----

    def sqrt(self):
        return Num._make(_csqrt(self._z, self._p()))

    def root(self, n):
        """The principal n-th root, e.g. Num(8).root(3) is 2."""
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a whole number, 1 or more")
        if not self:
            return self
        p = self._p()
        g = p + 15 + _digits(_top(self._re)) + _digits(_top(self._im))
        power = _cdiv(_cln(self._z, g), ((n, 0), ZERO), g)
        return Num._make(_tidy(_cexp(power, p + 5), p))

    def exp(self):
        p = self._p()
        return Num._make(_tidy(_cexp(self._z, p + 5), p))

    def ln(self):
        return Num._make(_cln(self._z, self._p()))

    def log(self, base=10):
        base = self._other(base)
        if base is None:
            raise TypeError("base must be a number")
        p = self._p()
        bottom = _cln(base._z, p + 10)
        top = _cln(self._z, p + 10)
        return Num._make(tuple(_round(x, p) for x in _cdiv(top, bottom, p + 5)))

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
        return Num._make(self._sin_and_cos()[0])

    def cos(self):
        return Num._make(self._sin_and_cos()[1])

    def tan(self):
        p = self._p()
        g = p + 10
        sin, cos = _sin_cos(self._re, g)
        if self.is_real():
            return Num._make((_div(sin, cos, p), ZERO))
        sinh, cosh = _sinh_cosh(self._im, g)
        top = (_mul(sin, cosh), _mul(cos, sinh))
        bottom = (_mul(cos, cosh), _neg(_mul(sin, sinh)))
        return Num._make(_tidy(_cdiv(top, bottom, g), p))

    @staticmethod
    def pi():
        """Pi to the current precision."""
        p = Num._p()
        return Num._make((_round((_constant("pi", p + 10), -p - 10), p), ZERO))

    @staticmethod
    def e():
        """Euler's number to the current precision."""
        return Num(1).exp()

    def sec(self):
        return 1 / self.cos()

    def csc(self):
        return 1 / self.sin()

    def cot(self):
        return self.cos() / self.sin()

    def _times_i(self):
        """self * i, done exactly (no rounding)."""
        return Num._make((_neg(self._im), self._re))

    def _over_i(self):
        """self / i, done exactly."""
        return Num._make((self._im, _neg(self._re)))

    def sinh(self):
        if self.is_real():
            return Num._make((_sinh_cosh(self._re, self._p())[0], ZERO))
        return self._times_i().sin()._over_i()

    def cosh(self):
        if self.is_real():
            return Num._make((_sinh_cosh(self._re, self._p())[1], ZERO))
        return self._times_i().cos()

    def tanh(self):
        p = self._p()
        x = self._re
        if not self.is_real():
            return self._times_i().tan()._over_i()
        if -_top(x) > p + 1 if x[0] else True:
            return Num._make((_round(x, p), ZERO))
        sinh, cosh = _sinh_cosh(x, p + 10)
        return Num._make((_div(sinh, cosh, p), ZERO))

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
        old, saved = Num.precision, _tracing[0]
        Num.precision, _tracing[0] = p + extra, 0
        try:
            result = formula(self)
        finally:
            Num.precision, _tracing[0] = old, saved
        return Num._make(_tidy(result._z, p))

    def asin(self):
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: -I * ln(I * z + sqrt(1 - z) * sqrt(1 + z)))
        if _cmp(_abs(x), ONE) <= 0:
            return Num._make((_asin_real(x, p), ZERO))
        half_pi = _half_pi(p)
        return Num._make((half_pi if x[0] > 0 else _neg(half_pi),
                          _acosh_real(_abs(x), p)))

    def acos(self):
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: -I * ln(z + I * sqrt(1 - z) * sqrt(1 + z)))
        if _cmp(_abs(x), ONE) <= 0:
            return Num._make((_acos_real(x, p), ZERO))
        pi = _round((_constant("pi", p + 10), -p - 10), p)
        return Num._make((ZERO if x[0] > 0 else pi, _neg(_acosh_real(_abs(x), p))))

    def atan(self):
        if self.is_real():
            return Num._make((_atan2(self._re, ONE, self._p()), ZERO))
        if self == I or self == -I:
            raise ValueError("atan(i) and atan(-i) are infinite")
        return self._guarded(lambda z: I / 2 * (ln(1 - I * z) - ln(1 + I * z)))

    def asinh(self):
        if self.is_real():
            return Num._make((_asinh_real(self._re, self._p()), ZERO))
        return self._times_i().asin()._over_i()

    def acosh(self):
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: ln(z + sqrt(z - 1) * sqrt(z + 1)))
        if _cmp(x, ONE) >= 0:
            return Num._make((_acosh_real(x, p), ZERO))
        if _cmp(x, (-1, 0)) >= 0:
            return Num._make((ZERO, _acos_real(x, p)))
        pi = _round((_constant("pi", p + 10), -p - 10), p)
        return Num._make((_acosh_real(_abs(x), p), pi))

    def atanh(self):
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: (ln(1 + z) - ln(1 - z)) / 2)
        c = _cmp(_abs(x), ONE)
        if c == 0:
            raise ValueError("atanh(1) and atanh(-1) are infinite")
        if c < 0:
            return Num._make((_atanh_real(x, p), ZERO))
        ax = _abs(x)
        g = p + 10 + max(0, -_top(_add(ax, (-1, 0), p + 10)))
        ratio = _div(_add(ax, ONE, g), _add(ax, (-1, 0), g), g)
        re = _div(_ln(ratio, p + 5), (2, 0), p)
        return Num._make((re if x[0] > 0 else _neg(re), _half_pi(p)))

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

    # ---- converting ----

    def _need_real(self, kind):
        if not self.is_real():
            raise TypeError(f"can't convert a complex number to {kind}")

    def __int__(self):
        self._need_real("int")
        return _to_int(self._re)

    def __float__(self):
        self._need_real("float")
        return self._float(self._re)

    def __complex__(self):
        return complex(self._float(self._re), self._float(self._im))

    @staticmethod
    def _float(x):
        # enough digits for a correctly rounded float in all but contrived cases
        m, e = _round(x, 400)
        return float(f"{m}e{e}")

    def __round__(self, places=None):
        self._need_real("a rounded value")
        x = _to_places(self._re, places or 0)
        return _to_int(x) if places is None else Num._make((x, ZERO))


# These files need this one, and it needs them, so they are imported last,
# once everything above exists.
from .functions import ln, sqrt   # noqa: E402
from .dual import _Dual, _lift   # noqa: E402
from .expressions import Expr   # noqa: E402

I = Num(0, 1)     # the imaginary unit
