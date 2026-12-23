"""Pade approximants: fractions of polynomials that copy a function near a point."""

from ..core.integers import _gcd
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _whole_number
from ..core.vector import _is_function
from ..calculus.taylor_series import _coefficients, _exact, _fraction

__all__ = ["pade", "Pade"]


def _exact_series(c, digits):
    """The coefficients as fractions: simple ones if they are that, apart from a
    common factor (see _exact)."""
    first = next((x for x in c if x), None)
    if first is None:
        return [_Q(0)] * len(c)
    simple = _exact([x / first for x in c], digits)
    if simple is None:
        return [_Q.of(x) for x in c]
    factor = _fraction(first, digits)
    return [q * (_Q.of(first) if factor is None else factor) for q in simple]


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
            if not self.denominator.degree:
                return f"<Pade approximant, about {self._about(self.numerator)}>"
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

    f is a function, or a list of at least m + n + 1 coefficients, lowest power
    first. at is the point to copy it near.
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
            c = _coefficients(f, at, m + n)
            if not all(x.is_real() for x in c):
                raise ValueError("pade needs a function with real values")
            c = _exact_series(c, Num.precision - 5)
        finally:
            Num.precision = old
    else:
        c = [Num(x) for x in f]
        if len(c) < m + n + 1:
            raise ValueError(f"pade needs {m + n + 1} coefficients for this, not {len(c)}")
        if not all(x.is_real() for x in c):
            raise ValueError("pade needs real coefficients")
        c = _exact_series(c[:m + n + 1], old)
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
