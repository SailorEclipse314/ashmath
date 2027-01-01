"""Fraction: exact fractions of whole numbers, which many answers are made of."""

from numbers import Rational
from sys import hash_info

from .integers import _gcd

__all__ = ["Fraction"]


class _Kind(type):
    """Lets the fractions of Python's own fractions module count as Fractions too."""

    def __instancecheck__(cls, x):
        return type(x).__name__ == "Fraction" and type(x).__module__ == "fractions" or type.__instancecheck__(cls, x)


class Fraction(metaclass=_Kind):
    """An exact fraction p/q of two whole numbers.

    Values never change: every calculation makes a new Fraction.

    Parameters
    ----------
    numerator : int, float, str or Fraction, optional
        The number above the line, or the whole fraction as a text such as "2/3" or "0.25". A float gives exactly its value,
        which for 0.1 isn't 1/10.
    denominator : int or Fraction, optional
        The number below the line.

    Raises
    ------
    ZeroDivisionError
        If the denominator is 0.
    ValueError
        If the text isn't a fraction.

    See Also
    --------
    Num : Numbers with many digits.
    continued_fraction : Fractions that are close to a number.
    QQ : The field of fractions, for matrices and polynomials.

    Notes
    -----
    It is always in lowest terms, with .numerator and .denominator, which is above 0. ``+ - * / // % **`` and comparisons also work
    with ints, and with the fractions of Python's own fractions module. With a float, the answer is a float.

    Examples
    --------
    >>> Fraction(1, 3) + Fraction(1, 6)
    Fraction(1, 2)
    >>> Fraction("0.75")*2 == Fraction(3, 2)
    True
    >>> print(Fraction(6, -4))
    -3/2
    >>> Fraction(2, 3)**-2
    Fraction(9, 4)
    """

    __slots__ = {"numerator": "The number above the line, an int.", "denominator": "The number below the line, an int above 0."}

    def __new__(cls, numerator=0, denominator=None):
        if denominator is None:
            if type(numerator) is int:
                return _ready(numerator, 1)
            if type(numerator) is Fraction:
                return numerator
            p, q = _parts(numerator)
            return _ready(p, q)
        if type(numerator) is int and type(denominator) is int:
            p, q = numerator, denominator
        else:
            (a, b), (c, d) = _parts(numerator), _parts(denominator)
            p, q = a * d, b * c
        if not q:
            raise ZeroDivisionError(f"Fraction({p}, 0)")
        g = _gcd(p, q)
        if q < 0:
            g = -g
        return _ready(p // g, q // g)

    def __setattr__(self, name, value):
        raise AttributeError("a Fraction can't be changed")

    def __reduce__(self):      # for pickle and copy
        return Fraction, (self.numerator, self.denominator)

    def __repr__(self):
        return f"Fraction({self.numerator}, {self.denominator})"

    def __str__(self):
        return str(self.numerator) if self.denominator == 1 else f"{self.numerator}/{self.denominator}"

    def __format__(self, spec):
        return format(float(self), spec) if spec[-1:] in ("e", "f", "g", "%", "E", "G") else format(str(self), spec)

    def as_integer_ratio(self):
        """(numerator, denominator)."""
        return self.numerator, self.denominator

    def limit_denominator(self, max_denominator=1000000):
        """The closest fraction whose denominator isn't above this."""
        if max_denominator < 1:
            raise ValueError("the largest denominator must be at least 1")
        if self.denominator <= max_denominator:
            return self
        a, b, c, d = 0, 1, 1, 0
        p, q = self.numerator, self.denominator
        while True:
            k = p // q
            if b + k * d > max_denominator:
                break
            a, b, c, d = c, d, a + k * c, b + k * d
            p, q = q, p - k * q
        k = (max_denominator - b) // d
        one, two = Fraction(a + k * c, b + k * d), Fraction(c, d)
        return two if abs(two - self) <= abs(one - self) else one

    # ---- arithmetic ----

    def __add__(self, other):
        p, q = self.numerator, self.denominator
        if type(other) is Fraction:
            r, s = other.numerator, other.denominator
        else:
            other = _pair(other)
            if other is None:
                return NotImplemented
            if type(other) is not tuple:
                return float(self) + other
            r, s = other
        if q == s:
            return _ready(p + r, 1) if q == 1 else _reduced(p + r, q)
        g = _gcd(q, s)
        if g == 1:
            return _ready(p * s + r * q, q * s)
        t = q // g
        above = p * (s // g) + r * t
        h = _gcd(above, g)
        return _ready(above // h, t * (s // h))

    __radd__ = __add__

    def __sub__(self, other):
        return self + -other if type(other) in _EXACT else self.__add__(-other) if _pair(other) is not None else NotImplemented

    def __rsub__(self, other):
        return NotImplemented if _pair(other) is None else (-self).__add__(other)

    def __mul__(self, other):
        p, q = self.numerator, self.denominator
        if type(other) is Fraction:
            r, s = other.numerator, other.denominator
        else:
            other = _pair(other)
            if other is None:
                return NotImplemented
            if type(other) is not tuple:
                return float(self) * other
            r, s = other
        if s != 1:
            g = _gcd(p, s)
            if g != 1:
                p, s = p // g, s // g
        if q != 1:
            g = _gcd(r, q)
            if g != 1:
                r, q = r // g, q // g
        return _ready(p * r, q * s)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _pair(other)
        if other is None:
            return NotImplemented
        return _divided((self.numerator, self.denominator), other) if type(other) is tuple else float(self) / other

    def __rtruediv__(self, other):
        other = _pair(other)
        if other is None:
            return NotImplemented
        return _divided(other, (self.numerator, self.denominator)) if type(other) is tuple else other / float(self)

    def __divmod__(self, other):
        other = _pair(other)
        if other is None:
            return NotImplemented
        if type(other) is not tuple:
            return divmod(float(self), other)
        (p, q), (r, s) = (self.numerator, self.denominator), other
        whole, rest = divmod(p * s, q * r)
        return whole, Fraction(rest, q * s)

    def __rdivmod__(self, other):
        other = _pair(other)
        if other is None:
            return NotImplemented
        return divmod(other if type(other) is not tuple else Fraction(*other), self if type(other) is tuple else float(self))

    def __floordiv__(self, other):
        out = self.__divmod__(other)
        return out if out is NotImplemented else out[0]

    def __rfloordiv__(self, other):
        out = self.__rdivmod__(other)
        return out if out is NotImplemented else out[0]

    def __mod__(self, other):
        out = self.__divmod__(other)
        return out if out is NotImplemented else out[1]

    def __rmod__(self, other):
        out = self.__rdivmod__(other)
        return out if out is NotImplemented else out[1]

    def __pow__(self, other):
        other = _pair(other)
        if other is None:
            return NotImplemented
        if type(other) is not tuple:
            return float(self) ** other
        n, below = other
        if below != 1:
            return float(self) ** (n / below)
        if n >= 0:
            return _ready(self.numerator ** n, self.denominator ** n)
        p, q = self.denominator ** -n, self.numerator ** -n
        if not q:
            raise ZeroDivisionError("0 has no negative power")
        return _ready(p, q) if q > 0 else _ready(-p, -q)

    def __rpow__(self, other):
        if _pair(other) is None:
            return NotImplemented
        if self.denominator == 1:
            return other ** self.numerator
        return float(other) ** float(self) if not isinstance(other, complex) else other ** float(self)

    def __neg__(self):
        return _ready(-self.numerator, self.denominator)

    def __pos__(self):
        return self

    def __abs__(self):
        return _ready(abs(self.numerator), self.denominator)

    # ---- as other numbers ----

    def __bool__(self):
        return self.numerator != 0

    def __int__(self):
        p, q = self.numerator, self.denominator
        return p // q if p >= 0 else -(-p // q)

    __trunc__ = __int__

    def __float__(self):
        return self.numerator / self.denominator

    def __complex__(self):
        return complex(float(self))

    def __floor__(self):
        return self.numerator // self.denominator

    def __ceil__(self):
        return -(-self.numerator // self.denominator)

    def __round__(self, digits=None):
        if digits is not None:
            size = 10 ** abs(digits)
            return Fraction(round(self * size), size) if digits > 0 else Fraction(round(self / size) * size)
        whole, rest = divmod(self.numerator, self.denominator)
        return whole + (2 * rest > self.denominator or (2 * rest == self.denominator and whole % 2))

    @property
    def real(self):
        """The fraction itself."""
        return self

    @property
    def imag(self):
        """0."""
        return 0

    def conjugate(self):
        """The fraction itself."""
        return self

    # ---- comparing ----

    def __hash__(self):         # equal to that of the same int or float
        try:
            out = abs(self.numerator) * pow(self.denominator, -1, hash_info.modulus) % hash_info.modulus
        except ValueError:
            out = hash_info.inf
        out = out if self.numerator >= 0 else -out
        return -2 if out == -1 else out

    def __eq__(self, other):
        if type(other) is Fraction:
            return self.numerator == other.numerator and self.denominator == other.denominator
        if type(other) is int:
            return self.denominator == 1 and self.numerator == other
        out = self._compared(other)
        return out if out is NotImplemented else out == 0

    def _compared(self, other):
        """Below 0 if this is less, 0 if both are the same."""
        other = _pair(other)
        if other is None or type(other) is complex and other.imag:
            return NotImplemented
        if type(other) is not tuple:
            other = other.real
            if other - other != 0:                    # infinite or not a number
                return -other
            other = other.as_integer_ratio()
        return self.numerator * other[1] - other[0] * self.denominator

    def __lt__(self, other):
        out = self._compared(other)
        return out if out is NotImplemented else out < 0

    def __le__(self, other):
        out = self._compared(other)
        return out if out is NotImplemented else out <= 0

    def __gt__(self, other):
        out = self._compared(other)
        return out if out is NotImplemented else out > 0

    def __ge__(self, other):
        out = self._compared(other)
        return out if out is NotImplemented else out >= 0


Rational.register(Fraction)         # so that Python's own fractions can work with it, too
_set_above, _set_below = Fraction.numerator.__set__, Fraction.denominator.__set__
_new, _EXACT = object.__new__, (Fraction, int)


def _ready(p, q):
    """p/q, which is in lowest terms already."""
    out = _new(Fraction)
    _set_above(out, p)
    _set_below(out, q)
    return out


def _reduced(p, q):
    g = _gcd(p, q)
    return _ready(p // g, q // g)


def _divided(a, b):
    (p, q), (r, s) = a, b
    if not r:
        raise ZeroDivisionError(f"Fraction({p}, 0)")
    return Fraction(p * s, q * r)


def _pair(x):
    """The other side of an operator as (p, q), a float or complex as it is, or None if it is something else."""
    if type(x) is Fraction:
        return x.numerator, x.denominator
    if isinstance(x, int):
        return int(x), 1
    if isinstance(x, (float, complex)):
        return x
    return (x.numerator, x.denominator) if isinstance(x, Fraction) else None


def _parts(x):
    """(p, q) for what can be made a Fraction."""
    if isinstance(x, str):
        return _read(x)
    if isinstance(x, int):
        return int(x), 1
    if isinstance(x, (float, Fraction)) or hasattr(x, "as_integer_ratio"):
        return x.as_integer_ratio()
    if isinstance(getattr(x, "numerator", None), int) and isinstance(getattr(x, "denominator", None), int):
        return x.numerator, x.denominator
    raise TypeError(f"can't make a Fraction from {type(x).__name__}")


def _read(text):
    wrong = ValueError(f"{text!r} isn't a fraction")
    try:
        above, line, below = text.strip().partition("/")
        if line:
            p, q = int(above), int(below)
            if below.strip()[:1] in "+-":
                raise wrong
            if not q:
                raise ZeroDivisionError(f"Fraction({p}, 0)")
            g = _gcd(p, q)
            return p // g, q // g
        number, _, power = above.lower().partition("e")
        whole, _, digits = number.partition(".")
        if "e" in above.lower() and not power or digits and not digits[0].isdigit() or not (whole.strip("+-") or digits):
            raise wrong
        power = int(power or 0) - len(digits.replace("_", ""))
        n = int(whole + digits)
    except ValueError:
        raise wrong from None
    p, q = (n * 10 ** power, 1) if power >= 0 else (n, 10 ** -power)
    g = _gcd(p, q) or 1
    return p // g, q // g
