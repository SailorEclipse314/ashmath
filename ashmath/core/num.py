"""Num: an arbitrary-precision number, real or complex. I is the imaginary unit."""

from inspect import signature
from numbers import Rational

from .number import Number
from .arithmetic import ZERO, _div, _norm, _round, _to_int
from .state import _Live, _NeedsUnits, _WithUnits
from .text import _join, _parse, _show, _show_digits, _show_places, _to_places

__all__ = ["Num", "I"]


class Num(Number):
    """A real or complex number with as many digits as you like.

    Values never change: every calculation makes a new Num.

    Parameters
    ----------
    value : int, float, complex, str, Fraction or Num, optional
        The number. Put decimals in quotes, like ``Num("0.1")``, to keep all their digits. Text can
        be complex too, like ``Num("3+4i")``.
    imag : int, float, str or Num, optional
        The imaginary part. Both must be real if you give it.

    Raises
    ------
    ValueError
        If the text isn't a number, or for a float that is infinite or not a number.
    TypeError
        If value isn't a number or text.

    See Also
    --------
    I : The imaginary unit.
    Interval : Numbers that the true answer is sure to lie between.

    Notes
    -----
    ``Num.precision`` is the number of significant digits that answers are rounded to, 50 to start
    with. ``Num.precision = 100`` changes it for everything in ashmath.

    ``+ - * **`` on whole numbers stay exact, also when they have more digits than that. Division
    is always rounded.

    A Num prints as its digits, also inside a list. Those of a formula do too, so read a long one back with ``Num("...")``: Python
    keeps only 16 digits of what it reads without quotes.

    A float is read the way it prints, so Num(0.1) is exactly 0.1. But Num(1/3) has only the 16
    digits that Python's own 1/3 has. Write Num(1)/3 for all of them.

    Num works with ``+ - * / ** // %``, abs, round, int, float, complex and f-strings, and can be
    mixed with Python's numbers. ``< <= > >=`` only work for real numbers. Functions like
    sqrt and sin are here as methods too: Num(2).sqrt() is the same as sqrt(2).

    Examples
    --------
    >>> Num("0.1") + Num("0.2")
    0.3
    >>> Num(1)/3
    0.33333333333333333333333333333333333333333333333333
    >>> Num(3, 4)
    3 + 4i
    >>> Num(3, 4)*Num("3-4i")
    25
    >>> Num(2)**100
    1267650600228229401496703205376
    >>> Num(7) // 2, Num(7) % 2
    (3, 1)
    >>> f"{Num(2).sqrt():.10f}"
    '1.4142135624'

    With 20 digits:

    >>> Num.precision = 20
    >>> Num(1)/3
    0.33333333333333333333
    >>> Num.precision = 50
    """

    __slots__ = ()

    #: How many significant digits answers have. Change it with ``Num.precision = 100``.
    precision = 50

    @classmethod
    def _create(cls, value=0, imag=0):
        """What Num(value, imag) returns."""
        if isinstance(value, _Live):
            value = value._now()
        if isinstance(imag, _Live):
            imag = imag._now()
        if isinstance(value, (_Dual, Expr)) or isinstance(imag, (_Dual, Expr)):
            if isinstance(imag, int) and imag == 0:
                return value                  # inside derivative()
            return (value if isinstance(value, Expr) else _lift(value)) + I * imag
        re, im = cls._read(value)
        if not (isinstance(imag, int) and imag == 0):
            extra = cls._read(imag)
            if im[0] or extra[1][0]:
                raise ValueError("with two arguments, both must be real")
            im = extra[0]
        return cls._make((re, im))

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
        if isinstance(value, _WithUnits):
            raise _NeedsUnits(f"this needs a plain number, not {value}")
        if isinstance(value, Rational):       # Fraction(1, 3)
            return _div(_norm(int(value.numerator), 0), _norm(int(value.denominator), 0), Num._p()), ZERO
        raise TypeError(f"can't make a Num from {type(value).__name__}")

    @staticmethod
    def _other(value):
        """Turn the other side of an operator into a Num, or None if it can't."""
        if isinstance(value, Num):
            return value
        if isinstance(value, (int, float, complex, Rational)):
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

    # ---- display ----

    def __str__(self):
        re, im = self._digit_parts()
        if self.is_real():
            return _show_digits(*re)
        return _join(_show_digits(*re) if self.real else None, _show_digits(*im))

    def __reduce__(self):      # for pickle and copy
        return Num._make, (self._z,)

    def __repr__(self):
        return str(self)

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

    # ---- functions ----

    @staticmethod
    def e():
        """Euler's number to the current precision."""
        return Num(1).exp()

    def sec(self):
        """The secant, 1/cos, in radians."""
        return 1 / self.cos()

    def csc(self):
        """The cosecant, 1/sin, in radians."""
        return 1 / self.sin()

    def cot(self):
        """The cotangent, cos/sin, in radians."""
        return self.cos() / self.sin()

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
from . import functions   # noqa: E402, F401  (has to load before dual)
from .dual import _Dual, _lift   # noqa: E402
from .expressions import Expr   # noqa: E402

Number._results_are(Num)
Num.__signature__ = signature(Num._create)       # the C++ version has none, for help(Num)

I = Num(0, 1)     # the imaginary unit
