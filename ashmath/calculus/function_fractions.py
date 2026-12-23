"""Continued fractions of functions, and others with any numerators."""

from ..core.integers import _gcd
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _whole_number
from ..core.vector import _is_function
from .power_series import _constant, _lowest, _plus, power_series

__all__ = ["generalized_continued_fraction", "FunctionFraction"]

_QUIET = 100            # this many zeros, and the fraction is taken to end there
_MOST = 500             # terms of a function that its value may take


def _limit(first, pairs):
    """first + a1/(b1 + a2/(b2 + ...)) for the pairs (a1, b1), ... (Lentz's method: it follows
    the ratios of the numerators and of the denominators of the convergents). The
    precision has to have some extra digits already. None if the pairs run out too soon."""
    close, tiny = Num(10) ** (8 - Num.precision), Num(10) ** (-10 * Num.precision)
    value = Num(first) or tiny
    up, down, quiet = value, Num(0), 0
    for a, b in pairs:
        if not a:
            return value
        down = 1 / ((b + a * down) or tiny)
        up = (b + a / up) or tiny
        change = up * down
        value = value * change
        quiet = quiet + 1 if abs(change - 1) <= close else 0
        if quiet == 3:
            return value
    return None


def generalized_continued_fraction(a, b, terms=20000):
    """The value of b(0) + a(1)/(b(1) + a(2)/(b(2) + a(3)/(b(3) + ...))).

        generalized_continued_fraction(1, 2)                                  # 1 + sqrt(2)
        4/generalized_continued_fraction(lambda k: k**2, lambda k: 2*k + 1)   # pi
        generalized_continued_fraction(lambda k: k, lambda k: k)              # 1/(e - 1)

    a and b are functions of k, or numbers if they are always the same. If a(k) is 0 the
    fraction ends before it. It raises an ArithmeticError if the value hasn't settled after
    `terms` terms, because there is no limit or it comes too slowly.
    """
    terms = _whole_number(terms, "terms")
    top, below = [f if _is_function(f) else lambda k, f=f: f for f in (a, b)]
    old = Num.precision
    Num.precision = old + 15
    try:
        value = _limit(below(0), ((Num(top(k)), Num(below(k))) for k in range(1, terms + 1)))
    finally:
        Num.precision = old
    if value is None:
        raise ArithmeticError(f"this continued fraction hasn't settled after {terms} terms")
    return value + 0


class FunctionFraction:
    """The continued fraction of a function, from continued_fraction(f):

        start + c1*x**k1/(b1 + c2*x**k2/(b2 + c3*x**k3/(b3 + ...)))

    with whole numbers b and c. It is exact, and has as many terms as you ask for.

        F = continued_fraction(tan)     # x/(1 - x**2/(3 - x**2/(5 - ...)))
        F.terms(3)                      # [(1, 1, 1), (-1, 2, 3), (-1, 2, 5)], each is (c, k, b)
        F.start                         # 0
        F.convergent(3)                 # stops after 3 terms: (x**3 - 15*x)/(6*x**2 - 15)
        F(1)                            # its value, often also where the power series has none

    f can be what power_series takes: a formula with fractions for coefficients, or a
    PowerSeries. A fraction of two polynomials gives a continued fraction that ends.
    """

    def __init__(self, f):
        self._series = power_series(f)
        self.var = self._series.var
        if (self._series.start or 0) < 0:
            raise ValueError(f"this function is infinite at {self.var} = 0. Multiply it by a power of "
                             f"{self.var} first")
        self._found, self._ended, self._size = [], False, 32

    @property
    def start(self):
        return self._series[0]

    def _work_out(self, n):
        """Finds (c, k), as in c*x**k/(1 + ...), from the first n coefficients.

        The remainders have r(j + 1) = (r(j - 1) - r(j))/(c*x**k), from r(0) = 1."""
        s = self._series._from_zero("a continued fraction")
        c, d = s._first(n)
        before, now = None, _lowest([0] + c[1:], d)
        found = []
        while True:
            rest = now if before is None else _plus(before, now, -1)
            k = next((i for i, v in enumerate(rest[0]) if v), None)
            if k is None:
                return found, len(rest[0]) >= _QUIET
            q = _Q(rest[0][k], rest[1])
            found.append((q, k))
            before = _constant(_Q(1), len(rest[0])) if before is None else now
            now = _lowest([v * q.q * (1 if q.p > 0 else -1) for v in rest[0][k:]], rest[1] * abs(q.p))

    def _first(self, n):
        """The first n terms (c, k, b), or all if there are fewer."""
        while len(self._found) < n and not self._ended:
            self._size *= 2
            found, self._ended = self._work_out(self._size)
            self._found, b = [], 1
            for q, k in found:                      # clear the fractions with the smallest b
                q = q * _Q(b)
                b = q.q
                self._found.append((q.p, k, b))
        return self._found[:n]

    def terms(self, n):
        """The first n terms as (c, k, b). There are fewer if the fraction ends."""
        return list(self._first(_whole_number(n, "n")))

    def convergent(self, n):
        """The fraction of polynomials you get by stopping after n terms. It has the same
        power series as f for as far as those terms can tell (it is a Pade approximant for
        most functions)."""
        from ..fitting.pade import Pade
        n = _whole_number(n, "n")
        if n < 0:
            raise ValueError("n must be 0 or more")
        s = self._series._at(0)
        now, before = ([s.p], [s.q]), ([1], [0])
        if self._first(n):                          # start = s.p/s.q goes into the first step
            before = [s.q], [0]
        for c, k, b in self._first(n):
            new = []
            for p, r in zip(now, before):
                out = [b * v for v in p] + [0] * (len(r) + k - len(p))
                for i, v in enumerate(r):
                    out[i + k] += c * v
                new.append(out)
            now, before = tuple(new), now
        g = 0
        for v in now[0] + now[1]:
            g = _gcd(g, v)
        if next(v for v in reversed(now[1]) if v) < 0:
            g = -g
        return Pade(*[Polynomial([_Q(v // g) for v in p]) for p in now])

    def __call__(self, x):
        """The value at x, a real or complex number."""
        x, s = Num(x), self._series._at(0)
        if not x:
            return s.num()

        def pairs():
            for i in range(_MOST):
                found = self._first(i + 1)
                if len(found) <= i:                 # it ends here
                    yield 0, 0
                    return
                c, k, b = found[i]
                yield c * x ** k, b
        old = Num.precision
        Num.precision = old + 15
        try:
            value = _limit(s.num(), pairs())
        finally:
            Num.precision = old
        if value is None:
            raise ArithmeticError(f"the continued fraction doesn't settle at {self.var} = {x}, "
                                  f"or only very slowly")
        return value + 0

    def __repr__(self):
        found = self._first(6)
        shown, text = found[:5], ""
        for i in range(len(shown) - 1, -1, -1):
            c, k, b = shown[i]
            x = self.var if k == 1 else f"{self.var}**{k}"
            top = x if abs(c) == 1 else f"{abs(c)}*{x}"
            if i == 4 and len(found) > 5:
                text = " + ..."
            below = f"({b}{text})" if text else str(b)
            text = (" - " if c < 0 else " + ") + (top if below == "1" else f"{top}/{below}")
        s = self._series._at(0)
        if not shown:
            return str(s.num()) if s.q == 1 else f"{s.p}/{s.q}"
        if s:
            return (str(s.p) if s.q == 1 else f"{s.p}/{s.q}") + text
        return text[3:] if text.startswith(" + ") else "-" + text[3:]

    __str__ = __repr__
