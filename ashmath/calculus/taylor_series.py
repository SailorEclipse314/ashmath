"""Taylor polynomials of functions."""

from ..core.integers import _digits, _product
from ..core.num import Num
from ..core.functions import cos, sin
from ..core.expressions import _text
from ..core.polynomial import _Q
from ..core.precision import _fraction_near, _nice, _round_to, _whole_number
from ..core.vector import _is_function
from .derivatives import derivative

__all__ = ["taylor", "Taylor"]


# ---------------------------------------------------------------------------
# The Taylor coefficients of a function
#
# The average of f(z) / (z - at)**k over evenly spaced points on a circle around
# `at` is the coefficient of (z - at)**k, apart from an error that shrinks with
# the circle. So a tiny circle and enough extra digits give each one to full
# precision, for anything that works with complex numbers. A second, smaller
# circle checks them: it gives something else if f has no Taylor series there.
#
# Some functions only take real numbers. For those it uses derivatives.
# ---------------------------------------------------------------------------

def _on_circle(f, at, n, shift, work):
    """The first n coefficients, from a circle with radius 10**-shift."""
    r = Num(10) ** -shift
    turns = [Num(1)] + [Num(cos(a), sin(a)) for a in (2 * Num.pi() * j / n for j in range(1, n))]
    values = [Num(f(at + r * t)) for t in turns]
    largest = max(abs(v) for v in values)
    out = [sum((v * turns[-j * k % n] for j, v in enumerate(values)), Num(0)) / n
           * Num(10) ** (k * shift) for k in range(n)]
    cut = max(abs(c) for c in out) * Num(10) ** (-(shift - 2) * n)
    for k, c in enumerate(out):                # what is only rounding, or the circle's error
        if abs(c) <= max(cut, largest * Num(10) ** (k * shift + 5 - work)):
            out[k] = Num(0)
    return out


def _by_circles(f, at, last):
    """The coefficients, or None if this can't find them."""
    digits, n = Num.precision, last + 1
    shift = digits // n + 10
    Num.precision = work = digits + n * (shift + 1) + 2 * _digits(_product(range(1, n + 1))) + 10
    try:
        first, second = [_on_circle(f, at + 0, n, s, work) for s in (shift, shift + 1)]
        try:
            middle = Num(f(at + 0))
        except (ArithmeticError, ValueError):  # like sin(x)/x at 0, which has a series
            middle = first[0]
        close = Num(10) ** -(digits // 2)
        for a, b in zip(first + [middle], second + first[:1]):
            if abs(a - b) > close * max(abs(a), abs(b)) and (a and b or abs(a - b) > close):
                return None
        return second
    except (ArithmeticError, ValueError, TypeError):
        return None
    finally:
        Num.precision = digits


def _by_derivatives(f, at, last):
    out, factorial = [], 1
    for k in range(last + 1):
        factorial *= max(k, 1)
        out.append(Num(derivative(f, k)(at)) / factorial)
    return out


def _coefficients(f, at, last):
    """The coefficients of (z - at)**0 to (z - at)**last."""
    c = _by_circles(f, at, last)
    if c is None:
        try:
            if not at.is_real():
                raise ValueError
            c = _by_derivatives(f, at, last)
        except (ArithmeticError, ValueError):
            raise ValueError(f"f has no Taylor series at {_round_to(at, abs(at), 10)}") from None
    if at.is_real():
        tiny = Num(10) ** -(Num.precision // 2)
        c = [x.real if abs(x.imag) <= tiny * abs(x.real) else x for x in c]
    return [_round_to(x, abs(x), Num.precision - 5) for x in c]


def _exact(c, digits):
    """The coefficients as fractions, or None. 0.1666...67 is taken to be 1/6. If
    c[k] * k! are simple fractions, that's what they are."""
    out, factorial = [], 1
    for k, x in enumerate(c):
        factorial *= max(k, 1)
        q = _fraction(x * factorial, digits) if x.is_real() else None
        if q is None:
            return None                        # not that kind of series
        out.append(q / factorial)
    return out


def _fraction(x, digits):
    found = _fraction_near(x, digits)
    if found is None or found[1] ** 2 * 10 ** 6 > 10 ** digits:
        return None                            # with a q that large it may be chance
    return _Q(*found)


class Taylor:
    """A Taylor polynomial, which taylor makes.

    Parameters
    ----------
    coefficients : list of numbers
        The coefficients of ``(x - at)**0``, ``(x - at)**1`` and so on.
    at : number
        The point it is made at.
    exact : optional
        The coefficients as fractions, if known, for printing. taylor fills this in.

    See Also
    --------
    taylor : Makes one from a function.

    Notes
    -----
    Call t(x) for its value. t[k] is the coefficient of ``(x - at)**k``, and t.at is the point.

    Examples
    --------
    >>> t = taylor(ln, 1, 3)
    >>> t
    lambda x: (x - 1) - (x - 1)**2/2 + (x - 1)**3/3
    >>> t(1.1)
    Num('0.095333333333333333333333333333333333333333333333333')
    >>> t.at
    Num('1')
    >>> taylor(exp, 0, 2).coefficients
    [Num('1'), Num('1'), Num('0.5')]
    """

    def __init__(self, coefficients, at, exact=None):
        self._c, self.at, self._exact = coefficients, at, exact

    @property
    def coefficients(self):
        """All coefficients in a list, lowest power first."""
        return [c + 0 for c in self._c]

    def __getitem__(self, k):
        return self.coefficients[k]

    def __len__(self):
        return len(self._c)

    def __call__(self, x):
        t = x - self.at if self.at else x
        total = self._c[-1]
        for c in reversed(self._c[:-1]):
            total = total * t + c
        return total if self._c[1:] else total + 0 * t

    def __repr__(self):
        base = "x"
        if self.at:
            at = str(self.at)
            if not self.at.is_real() and (self.at.real or "-" in at):
                base = f"(x - ({at}))"
            else:
                base = f"(x + {at[1:]})" if at[0] == "-" else f"(x - {at})"
        text = ""
        for k, c in enumerate(self._c):
            if not c:
                continue
            power = "" if not k else base if k == 1 else f"{base}**{k}"
            minus, part = self._term(k, c + 0, power)
            text += (" - " if minus else " + ") + part if text else ("-" if minus else "") + part
        return f"lambda x: {text or 0}"

    __str__ = __repr__

    def _term(self, k, c, power):
        """Is it negative, and its text without that."""
        if self._exact:
            q = self._exact[k]
            top, bottom = abs(q.p), "" if q.q == 1 else f"/{q.q}"
            if not power:
                return q.p < 0, f"{top}{bottom}"
            return q.p < 0, (power if top == 1 else f"{top}*{power}") + bottom
        if not c.is_real():
            return False, f"({c})" + (f"*{power}" if power else "")
        size, strength = _text(_nice(abs(c), Num.precision - 2, Num.precision), ["x"])
        if size == "1" and power:
            return c < 0, power
        if strength < 2 and power:
            size = f"({size})"
        return c < 0, size + (f"*{power}" if power else "")


def taylor(f, at=0, last=5):
    """The Taylor polynomial of a function around a point.

    Parameters
    ----------
    f : function
        A function of one variable.
    at : number, optional
        The point.
    last : int, optional
        The highest power in it.

    Returns
    -------
    Taylor
        A polynomial you can call and print. t[k] is the coefficient of ``(x - at)**k``.

    Raises
    ------
    ValueError
        If f has no Taylor series at that point, or last is below 0.
    TypeError
        If f isn't a function.

    See Also
    --------
    power_series : Exact series without a last term.
    proven_taylor : Intervals that are sure to hold the coefficients.
    pade : A fraction of polynomials, which is often closer to f.

    Notes
    -----
    Coefficient k is the k-th derivative at the point, divided by k!. If f has no value there only
    because it would be 0/0, like sin(x)/x at 0, it still works.

    Examples
    --------
    >>> taylor(sin)
    lambda x: x - x**3/6 + x**5/120
    >>> taylor(ln, 1, 3)
    lambda x: (x - 1) - (x - 1)**2/2 + (x - 1)**3/3
    >>> t = taylor(exp, 0, 10)
    >>> t(1)
    Num('2.7182818011463844797178130511463844797178130511464')
    >>> t[3]
    Num('0.16666666666666666666666666666666666666666666666667')
    """
    if not _is_function(f):
        raise TypeError("f must be a function, like taylor(sin, 0, 5)")
    last, at = _whole_number(last, "last"), Num(at)
    if last < 0:
        raise ValueError("last must be 0 or more")
    old = Num.precision
    Num.precision = max(old, 30) + 15
    try:
        c = _coefficients(f, at, last)
        exact = _exact(c, Num.precision - 5)
    finally:
        Num.precision = old
    return Taylor(c, at, exact)
