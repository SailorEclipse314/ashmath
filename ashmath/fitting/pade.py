"""Pade approximants: fractions of polynomials that copy a function near a point."""

from ..core.integers import _digits, _gcd, _product
from ..core.num import Num
from ..core.functions import cos, sin
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _fraction_near, _whole_number
from ..core.vector import _is_function

__all__ = ["pade", "Pade"]


# ---------------------------------------------------------------------------
# The Taylor coefficients of a function
#
# The average of f(z) / (z - at)**k over evenly spaced points on a circle around
# `at` is the coefficient of (z - at)**k, apart from an error that shrinks with
# the circle. So a tiny circle and enough extra digits give each one to full
# precision, for anything that works with complex numbers.
# ---------------------------------------------------------------------------

def _taylor(f, at, last):
    """The coefficients of (z - at)**0 to (z - at)**last."""
    digits, n = Num.precision, last + 1
    old = digits
    shift = digits // n + 10                   # the circle's radius is 10**-shift
    Num.precision = work = digits + n * shift + 2 * _digits(_product(range(1, n + 1))) + 10
    try:
        at, r = at + 0, Num(10) ** -shift
        angles = [2 * Num.pi() * j / n for j in range(n)]
        turns = [Num(1)] + [Num(cos(a), sin(a)) for a in angles[1:]]
        values = [Num(f(at + r * t)) for t in turns]
        largest = max(abs(v) for v in values)
        middle = Num(f(at))
        if abs(middle - sum(values, Num(0)) / n) > (largest + 1) * Num(10) ** -(digits // 2):
            raise ValueError(f"f has no Taylor series at {at}")
        out = [sum((v * turns[-j * k % n] for j, v in enumerate(values)), Num(0)) / n
               * Num(10) ** (k * shift) for k in range(n)]
        cut = max(abs(c) for c in out) * Num(10) ** (-(shift - 2) * n)
        for k, c in enumerate(out):            # what is only rounding, or the circle's error
            if abs(c) <= max(cut, largest * Num(10) ** (k * shift + 5 - work)):
                out[k] = Num(0)
    finally:
        Num.precision = old
    if at.is_real() and any(abs(c.imag) > abs(c.real) * Num(10) ** -(digits // 2) for c in out):
        raise ValueError("pade needs a function with real values")
    return [c.real + 0 for c in out]


def _exact(c, digits):
    """The coefficients as fractions. 0.1666...67 is taken to be 1/6. If c[k] * k!
    are simple fractions, apart from a common factor, that's what they are."""
    first = next((x for x in c if x), None)
    if first is None:
        return [_Q(0)] * len(c)
    out, power = [], _fraction(first, digits)
    if power is None:
        power = _Q.of(first)
    factorial = 1
    for k, x in enumerate(c):
        factorial *= max(k, 1)
        q = _fraction(x / first * factorial, digits)
        if q is None:
            return [_Q.of(x) for x in c]       # not that kind of series
        out.append(q / factorial * power)
    return out


def _fraction(x, digits):
    found = _fraction_near(x, digits)
    if found is None or found[1] ** 2 * 10 ** 6 > 10 ** digits:
        return None                            # with a q that large it may be chance
    return _Q(*found)


def _trim(c):
    while c and not c[-1]:
        c = c[:-1]
    return c


def _divide(a, b):
    """The quotient and the remainder of polynomials, lowest power first."""
    a, q = list(a), [_Q(0)] * max(len(a) - len(b) + 1, 0)
    for i in range(len(q) - 1, -1, -1):
        q[i] = a[i + len(b) - 1] / b[-1]
        for j, x in enumerate(b):
            a[i + j] = a[i + j] - q[i] * x
    return q, _trim(a)


def _approximant(c, m, n):
    """(P, Q) with P/Q = c up to the power m + n, or None. The steps of Euclid's
    method on x**(m+n+1) and c all have this property. It wants the one where the
    remainder P first has a degree of m or less."""
    before, now = [_Q(0)] * (m + n + 1) + [_Q(1)], _trim(c)
    q_before, q_now = [], [_Q(1)]
    while len(now) > m + 1:
        q, rest = _divide(before, now)
        new = q_before + [_Q(0)] * (len(q) + len(q_now) - 1 - len(q_before))
        for i, x in enumerate(q):
            for j, y in enumerate(q_now):
                new[i + j] = new[i + j] - x * y
        before, now, q_before, q_now = now, rest, q_now, _trim(new)
    return (now or [_Q(0)], q_now) if q_now[0] else None


def _moved(c, at):
    """The polynomial c in (x - at) as one in x."""
    out, at = [], _Q.of(at)
    for a in reversed(c):                      # out = out*(x - at) + a
        out = [_Q(0)] + out
        for i in range(len(out) - 1):
            out[i] = out[i] - at * out[i + 1]
        out[0] = out[0] + a
    return out


class Pade:
    """A Pade approximant, from pade(). Call it like a function, or print it.

        r(x)
        r.numerator, r.denominator      Polynomials in x
    """

    def __init__(self, numerator, denominator):
        self.numerator, self.denominator = numerator, denominator

    def _about(self, p):
        """p with short decimals, scaled so that the denominator's largest is 1."""
        size = max(abs(c) for c in self.denominator.coefficients)
        parts = [f"{c / size:.6g}" + ("" if not k else "*x" if k == 1 else f"*x**{k}")
                 for k, c in enumerate(p.coefficients) if c]
        return " + ".join(reversed(parts)).replace("+ -", "- ") or "0"

    def __call__(self, x):
        return self.numerator(x) / self.denominator(x)

    def __repr__(self):
        top, bottom = self.numerator.text, self.denominator.text
        if len(top) + len(bottom) > 120:       # long decimals: show about what it is
            return f"<Pade approximant, about ({self._about(self.numerator)})/" \
                   f"({self._about(self.denominator)})>"
        if bottom == "1":
            return f"lambda x: {top}"
        if " " in top:
            top = f"({top})"
        if not bottom.isdigit() and bottom != "x":
            bottom = f"({bottom})"
        return f"lambda x: {top}/{bottom}"


def pade(f, m, n, at=0):
    """The Pade approximant of f: the fraction P/Q, with P of degree m and Q of
    degree n at most, that has the same Taylor series as f up to the power m + n.
    It is often good much further out than the series itself.

        pade(exp, 2, 2)                     # (x**2 + 6*x + 12)/(x**2 - 6*x + 12)
        pade(ln, 1, 1, at=1)                # (2*x - 2)/(x + 1)
        pade([1, 1, "0.5"], 1, 1)           # from Taylor coefficients instead

    f is a function that also works with complex numbers, or a list of at least
    m + n + 1 coefficients, lowest power first. at is the point to copy it near.
    Some functions have no approximant of a certain size, like cos with m = n = 1.
    Then it raises a ValueError.
    """
    m, n, at = _whole_number(m, "m"), _whole_number(n, "n"), Num(at)
    if m < 0 or n < 0:
        raise ValueError("pade needs m and n to be 0 or more")
    if not at.is_real():
        raise ValueError("at must be real")
    old = Num.precision
    if _is_function(f) and not isinstance(f, (list, tuple)):
        Num.precision = max(old, 30) + 15
        try:
            c = _exact(_taylor(f, at, m + n), Num.precision - 5)
        finally:
            Num.precision = old
    else:
        c = [Num(x) for x in f]
        if len(c) < m + n + 1:
            raise ValueError(f"pade needs {m + n + 1} coefficients for this, not {len(c)}")
        if not all(x.is_real() for x in c):
            raise ValueError("pade needs real coefficients")
        c = _exact(c[:m + n + 1], old)
    found = _approximant(c, m, n)
    if found is None:
        raise ValueError(f"there is no Pade approximant with m = {m} and n = {n} here. "
                         "Try another size")
    top, bottom = [_moved(part, at) for part in found]
    size, common = 1, 0                        # make them whole, with nothing in common
    for x in top + bottom:
        size = size * x.q // _gcd(size, x.q)
    for x in top + bottom:
        common = _gcd(common, x.p * (size // x.q))
    lead = next(x for x in reversed(bottom) if x)
    if lead.p < 0:
        common = -common
    return Pade(*[Polynomial([x * _Q(size) / _Q(common) for x in part]) for part in (top, bottom)])
