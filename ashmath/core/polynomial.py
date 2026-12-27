"""Polynomials with exact fraction coefficients."""

from .integers import _gcd
from .state import _tracing
from .num import Num
from .dual import _Dual
from .expressions import Expr
from .precision import _log10_size

__all__ = ["Polynomial"]


class _Q:
    """An exact fraction p/q (q > 0), just enough for polynomial coefficients."""
    __slots__ = ("p", "q")

    def __init__(self, p, q=1):
        if q < 0:
            p, q = -p, -q
        g = _gcd(abs(p), q) if p else q
        self.p, self.q = p // g, q // g

    @staticmethod
    def of(x):
        if isinstance(x, _Q):
            return x
        if isinstance(x, int):
            return _Q(x)
        x = Num(x)
        if not x.is_real():
            raise ValueError("exact coefficients need real parameters")
        m, e = x._re
        return _Q(m * 10 ** e) if e >= 0 else _Q(m, 10 ** -e)

    def __add__(self, o):
        o = _Q.of(o)
        return _Q(self.p * o.q + o.p * self.q, self.q * o.q)
    __radd__ = __add__

    def __neg__(self):
        return _Q(-self.p, self.q)

    def __sub__(self, o):
        return self + (-_Q.of(o))

    def __rsub__(self, o):
        return _Q.of(o) - self

    def __mul__(self, o):
        o = _Q.of(o)
        return _Q(self.p * o.p, self.q * o.q)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _Q.of(o)
        if not o.p:
            raise ZeroDivisionError("division by zero")
        return _Q(self.p * o.q, self.q * o.p)

    def __rtruediv__(self, o):
        return _Q.of(o) / self

    def __eq__(self, o):
        o = _Q.of(o)
        return self.p == o.p and self.q == o.q

    def __lt__(self, o):
        o = _Q.of(o)
        return self.p * o.q < o.p * self.q

    def __hash__(self):
        return hash((self.p, self.q))

    def __bool__(self):
        return self.p != 0

    def num(self):
        return Num(self.p) / self.q


class Polynomial:
    """A polynomial with exact fractions as coefficients.

    Parameters
    ----------
    coefficients : list of numbers
        The coefficients, lowest power first: [1, 0, -2] is ``1 - 2*x**2``. They must be real.
    var : str, optional
        The name of the variable when it prints.

    Raises
    ------
    ValueError
        If a coefficient isn't real.

    See Also
    --------
    polyroots : The roots of a polynomial.
    PolynomialRing : Polynomials over any ring, or in several variables.
    legendre, hermite, chebyt : Functions that give a Polynomial.

    Notes
    -----
    Call it like a function to get its value. You can also give it to derivative, integral and the
    rest.

    ``+ - *`` are exact. ``p // q`` and ``p % q`` are the quotient and the remainder, and divmod(p, q)
    gives both. ``p/q`` is the quotient if there is no remainder, and else a ValueError.

    Examples
    --------
    >>> p = Polynomial([-6, 11, -6, 1])
    >>> p
    x**3 - 6*x**2 + 11*x - 6
    >>> p(4)
    Num('6')
    >>> p.roots()
    [Num('1'), Num('2'), Num('3')]
    >>> p.derivative()
    3*x**2 - 12*x + 11
    >>> p / Polynomial([-1, 1])
    x**2 - 5*x + 6
    >>> divmod(p, Polynomial([0, 0, 1]))
    (x - 6, 11*x - 6)
    >>> legendre(4)
    (35*x**4 - 30*x**2 + 3)/8
    """

    def __init__(self, coefficients, var="x", _evaluate=None):
        c = [_Q.of(a) for a in coefficients]
        while len(c) > 1 and not c[-1]:
            c.pop()
        self._c = c or [_Q(0)]
        self.var = var
        self._evaluate = _evaluate          # an accurate evaluator (recurrence), if known

    # -- information --
    @property
    def degree(self):
        """The highest power of the variable. It is 0 for a constant, also for 0."""
        return len(self._c) - 1 if any(self._c) else 0

    @property
    def coefficients(self):
        """The coefficients as Num, lowest power first."""
        return [a.num() for a in self._c]

    @property
    def exact(self):
        """The coefficients as exact (numerator, denominator) pairs, lowest power first."""
        return [(a.p, a.q) for a in self._c]

    @property
    def denominator(self):
        """The least common denominator of the coefficients."""
        d = 1
        for a in self._c:
            d = d * a.q // _gcd(d, a.q)
        return d

    @property
    def numerators(self):
        """The coefficients times the common denominator (whole numbers), lowest power first."""
        d = self.denominator
        return [a.p * (d // a.q) for a in self._c]

    # -- evaluation --
    def __call__(self, x):
        if self._evaluate is not None and not isinstance(x, (_Dual, Expr)) and not _tracing[0]:
            return self._evaluate(x)
        if not isinstance(x, (_Dual, Expr)) and not _tracing[0]:
            x = Num(x)
            old = Num.precision
            # Horner's rule can cancel; add digits for the size of the terms
            big = sum((abs(a.num()) * abs(x) ** k for k, a in enumerate(self._c)), Num(0))
            Num.precision = old + 10
            try:
                total = Num(0)
                for a in reversed(self._c):
                    total = total * x + Num(a.p) / a.q
                lost = _log10_size(big) - _log10_size(total) if total else 0
                if lost > 5:
                    Num.precision = old + lost + 10
                    total = Num(0)
                    for a in reversed(self._c):
                        total = total * x + Num(a.p) / a.q
            finally:
                Num.precision = old
            return total + 0
        d = self.denominator
        total = 0
        for k in range(len(self._c) - 1, -1, -1):
            total = total * x + self._c[k].p * (d // self._c[k].q)
        return total / d if d != 1 else total

    # -- printing --
    @property
    def text(self):
        """The formula as text, the way it prints."""
        d = self.denominator
        nums = self.numerators
        v = self.var
        parts = []
        for k in range(len(nums) - 1, -1, -1):
            c = nums[k]
            if not c:
                continue
            power = "" if k == 0 else (v if k == 1 else f"{v}**{k}")
            mag = abs(c)
            if not power:
                body = str(mag)
            elif mag == 1:
                body = power
            else:
                body = f"{mag}*{power}"
            parts.append(("-" if c < 0 else "+", body))
        if not parts:
            return "0"
        s = ("-" if parts[0][0] == "-" else "") + parts[0][1]
        for sign, body in parts[1:]:
            s += f" {sign} {body}"
        if d != 1:
            s = f"({s})/{d}" if len(parts) > 1 else f"{s}/{d}"
        return s

    def __repr__(self):
        return self.text

    __str__ = __repr__

    # -- algebra --
    def _other(self, o):
        return o if isinstance(o, Polynomial) else Polynomial([o], self.var)

    def __add__(self, o):
        o = self._other(o)
        n = max(len(self._c), len(o._c))
        a = self._c + [_Q(0)] * (n - len(self._c))
        b = o._c + [_Q(0)] * (n - len(o._c))
        return Polynomial([x + y for x, y in zip(a, b)], self.var)
    __radd__ = __add__

    def __neg__(self):
        return Polynomial([-a for a in self._c], self.var)

    def __sub__(self, o):
        return self + (-self._other(o))

    def __rsub__(self, o):
        return self._other(o) - self

    def __mul__(self, o):
        o = self._other(o)
        out = [_Q(0)] * (len(self._c) + len(o._c) - 1)
        for i, x in enumerate(self._c):
            if x:
                for j, y in enumerate(o._c):
                    out[i + j] = out[i + j] + x * y
        return Polynomial(out, self.var)
    __rmul__ = __mul__

    def __divmod__(self, o):
        """(quotient, remainder): self = quotient*o + remainder, where the
        remainder has a lower degree than o."""
        o = self._other(o)
        if not o._c[-1]:
            raise ZeroDivisionError("division by zero")
        rest, last = list(self._c), len(o._c) - 1
        quotient = [_Q(0)] * max(len(rest) - last, 1)
        for i in range(len(rest) - 1 - last, -1, -1):
            quotient[i] = q = rest[i + last] / o._c[-1]
            if q:
                for j, y in enumerate(o._c):
                    rest[i + j] = rest[i + j] - q * y
        return Polynomial(quotient, self.var), Polynomial(rest[:last] or [0], self.var)

    def __rdivmod__(self, o):
        return divmod(self._other(o), self)

    def __floordiv__(self, o):
        return divmod(self, o)[0]

    def __rfloordiv__(self, o):
        return divmod(o, self)[0]

    def __mod__(self, o):
        return divmod(self, o)[1]

    def __rmod__(self, o):
        return divmod(o, self)[1]

    def __truediv__(self, o):
        quotient, rest = divmod(self, o)
        if rest != 0:
            raise ValueError(f"{self} isn't a multiple of {o}. Use // and %, or divmod, "
                             "for the quotient and the remainder")
        return quotient

    def __rtruediv__(self, o):
        return self._other(o) / self

    def __eq__(self, o):
        o = self._other(o)
        return len(self._c) == len(o._c) and all(x == y for x, y in zip(self._c, o._c))

    def derivative(self):
        """The derivative, exactly."""
        return Polynomial([a * k for k, a in enumerate(self._c)][1:] or [0], self.var)

    def antiderivative(self):
        """An antiderivative (constant term 0), exactly."""
        return Polynomial([_Q(0)] + [a / (k + 1) for k, a in enumerate(self._c)], self.var)

    def roots(self):
        """All the zeros (numerically, to the working precision)."""
        from ..calculus.roots import polyroots
        if self.degree < 1:
            return []
        return polyroots(list(reversed(self.numerators)))
