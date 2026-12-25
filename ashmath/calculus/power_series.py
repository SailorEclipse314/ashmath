"""Exact power series, with fractions for coefficients."""

from ..core.integers import _gcd, _isqrt
from ..core.num import Num
from ..core.expressions import _trace, _unknown_names
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _fraction_near, _whole_number
from ..core.vector import _is_function

__all__ = ["PowerSeries", "power_series"]


# ---------------------------------------------------------------------------
# A series is x**low * (c0 + c1*x + c2*x**2 + ...). It has no end: it knows how to
# work out its first n coefficients for any n, and remembers those it has.
#
# The coefficients go around as (list of whole numbers, common denominator). Two
# such lists are multiplied as two very long numbers, with enough room between
# the digits of one coefficient and the next, so it is as fast as Python's own
# multiplication. 1/f, exp(f) and tan(f) come from Newton's method, which
# doubles the number of right coefficients at each step.
#
# Whether a series is 0 can't be known for sure. Where that matters, as in 1/f,
# the first _FAR coefficients are looked at.
# ---------------------------------------------------------------------------

_FAR = 300


def _lowest(c, d):
    """The same coefficients with the smallest denominator."""
    g = d
    for a in c:
        if g == 1:
            break
        g = _gcd(g, a)
    return ([a // g for a in c], d // g) if g > 1 else (c, d)


def _from_fractions(c):
    d = 1
    for q in c:
        d = d // _gcd(d, q.q) * q.q
    return [q.p * (d // q.q) for q in c], d


def _times(a, b, n):
    """The first n coefficients of a product."""
    (a, d), (b, e) = a, b
    a, b = a[:n], b[:n]
    most = max(map(abs, a), default=0) * max(map(abs, b), default=0) * n
    if not most:
        return [0] * n, 1
    size = most.bit_length() // 8 + 1                      # bytes for each, with room for a sign
    half = 1 << (8 * size - 1)

    def packed(c):
        total = b"".join(max(v, 0).to_bytes(size, "little") for v in c)
        below = b"".join(max(-v, 0).to_bytes(size, "little") for v in c)
        return int.from_bytes(total, "little") - int.from_bytes(below, "little")

    count = len(a) + len(b)
    shift = int.from_bytes(half.to_bytes(size, "little") * count, "little")
    data = (packed(a) * packed(b) + shift).to_bytes(size * count + 1, "little")
    out = [int.from_bytes(data[i * size:(i + 1) * size], "little") - half
           for i in range(min(n, count - 1))]
    return _lowest(out + [0] * (n - len(out)), d * e)


def _plus(a, b, sign=1):
    (a, d), (b, e) = a, b
    g = _gcd(d, e)
    return _lowest([x * (e // g) + sign * y * (d // g) for x, y in zip(a, b)], d // g * e)


def _slope(a):
    """The derivative, one coefficient shorter."""
    return [k * v for k, v in enumerate(a[0])][1:], a[1]


def _area(a):
    """The antiderivative that is 0 at 0, one coefficient longer."""
    return _from_fractions([_Q(0)] + [_Q(v, a[1] * (k + 1)) for k, v in enumerate(a[0])])


def _constant(q, n):
    return [q.p] + [0] * (n - 1), q.q


def _inverse(a, n):
    """1/a, where a doesn't start with 0."""
    first = _Q(a[1], a[0][0])
    out, k = ([first.p], first.q), 1
    while k < n:
        k = min(2 * k, n)
        out = out[0] + [0] * (k - len(out[0])), out[1]
        wrong = _plus(_constant(_Q(2), k), _times(a, out, k), -1)
        out = _times(out, wrong, k)
    return out


def _ln(a, n):
    """ln(a), where a starts with 1."""
    if n == 1:
        return [0], 1
    return _area(_times(_slope((a[0][:n], a[1])), _inverse(a, n - 1), n - 1))


def _newton(n, start, step):
    """step(guess, k) gives k right coefficients from a guess with half as many."""
    out, k = start, 1
    while k < n:
        k = min(2 * k, n)
        out = step((out[0] + [0] * (k - len(out[0])), out[1]), k)
    return out


def _exp(a, n):
    """exp(a), where a starts with 0."""
    def step(g, k):
        more = _plus((a[0][:k], a[1]), _ln(g, k), -1)
        return _times(g, _plus(_constant(_Q(1), k), more), k)
    return _newton(n, ([1], 1), step)


def _atan(a, n):
    """atan(a), where a starts with 0."""
    if n == 1:
        return [0], 1
    below = _plus(_constant(_Q(1), n), _times(a, a, n))
    return _area(_times(_slope((a[0][:n], a[1])), _inverse(below, n - 1), n - 1))


def _tan(a, n):
    """tan(a), where a starts with 0."""
    def step(t, k):
        wrong = _plus(_atan(t, k), (a[0][:k], a[1]), -1)
        return _plus(t, _times(wrong, _plus(_constant(_Q(1), k), _times(t, t, k)), k), -1)
    return _newton(n, ([0], 1), step)


def _power_of_one(a, r, n):
    """a**r, where a starts with 1 and r is a fraction."""
    logs, d = _ln(a, n)
    return _exp(_lowest([v * r.p for v in logs], d * r.q), n)


def _exact_root(q, k):
    """The k-th root of the fraction q as a fraction, or None."""
    from ..number_theory.roots_and_fractions import integer_root
    if q.p < 0:                                            # these are complex here, even (-8)**(1/3)
        return None
    top, bottom = int(integer_root(q.p, k)), int(integer_root(q.q, k))
    if top ** k != q.p or bottom ** k != q.q:
        return None
    return _Q(top, bottom)


def _as_fraction(x, what="a coefficient"):
    """x as an exact _Q, or a ValueError."""
    if isinstance(x, _Q):
        return x
    if isinstance(x, bool):
        raise TypeError(f"{what} must be a number")
    if isinstance(x, int):
        return _Q(x)
    if isinstance(x, tuple) and len(x) == 2 and all(isinstance(v, int) for v in x):
        if not x[1]:
            raise ZeroDivisionError("division by zero")
        return _Q(*x)
    if isinstance(x, str) and x.count("/") == 1:
        top, bottom = [_Q.of(Num(part)) for part in x.split("/")]
        return top / bottom
    if hasattr(x, "numerator") and hasattr(x, "denominator"):  # from QQ, or a Fraction
        top, bottom = [v() if callable(v) else v for v in (x.numerator, x.denominator)]
        return _Q(int(str(top)), int(str(bottom)))
    v = Num(x)
    if not v.is_real():
        raise ValueError(f"{what} must be a real fraction, not {v}")
    if len(str(abs(v._re[0]))) >= Num.precision - 3:       # rounded, like 0.333...
        near = _fraction_near(v, Num.precision)
        if near is None:
            raise ValueError(f"{what} must be an exact fraction, but {v} is a rounded number")
        return _Q(*near)
    return _Q.of(v)


class PowerSeries:
    """A power series with exact fractions and no last term.

    Parameters
    ----------
    coefficients : list or function
        A list of coefficients, lowest power first, or a function that gets the power k and returns its
        coefficient. A coefficient is a whole number, a pair (1, 3) for 1/3, the text "1/3" or an
        element of QQ.
    start : int, optional
        The power of the first coefficient, which can be negative.
    var : str, optional
        The name of the variable when it prints.

    Raises
    ------
    ValueError
        If a coefficient isn't an exact fraction.
    TypeError
        If coefficients isn't a list or a function.

    See Also
    --------
    power_series : Makes one from a formula.
    Polynomial : Has a last term.

    Notes
    -----
    As many terms as you ask for are worked out, whenever you need them.

    s[10] is the coefficient of ``x**10``. For series s and t:

    * ``s + t``, ``s - t``, ``s*t`` and ``s/t`` work, also with numbers.
    * ``s**5`` and ``s**-1`` are powers, and ``s**"1/2"`` or ``s**(1, 2)`` is the square root.
    * s(t) puts t in place of x, if t starts at x or higher.
    * s.sift(5, 4) has only the coefficients of ``x**4``, ``x**9``, ``x**14`` and so on.
    * s(Num("0.1")) is its value, if the terms get small there.

    Two series can't be compared with ==, because they never end. See agrees.

    Examples
    --------
    >>> PowerSeries([1, 2, 3])
    1 + 2*x + 3*x**2
    >>> PowerSeries(lambda k: (1, k + 1))
    1 + x/2 + x**2/3 + x**3/4 + x**4/5 + x**5/6 + ...
    >>> s = power_series(exp)
    >>> s.coefficients(4)
    [1, 1, 1/2, 1/6]
    >>> s(Num("0.1"))
    Num('1.1051709180756476248117078264902466682245471947375')
    >>> s.polynomial(3)
    (x**3 + 3*x**2 + 6*x + 6)/6
    >>> power_series(lambda x: x*exp(x)).reverse()
    x - x**2 + 3*x**3/2 - 8*x**4/3 + 125*x**5/24 - 54*x**6/5 + ...
    """

    def __init__(self, coefficients, start=0, var="x"):
        start = _whole_number(start, "start")
        if isinstance(coefficients, Polynomial):
            var = coefficients.var if var == "x" else var
            coefficients = coefficients._c
        if _is_function(coefficients):
            f = coefficients

            def make(n):
                return _from_fractions([_as_fraction(f(k)) for k in range(start, start + n)])
            self._set(start, make, None, var)
            try:
                self._first(3)
            except ValueError as problem:
                raise ValueError(f"{problem}. If this function isn't meant to give coefficients, "
                                 f"use power_series(f)") from None
        elif isinstance(coefficients, (list, tuple)):
            c = [_as_fraction(v) for v in coefficients]
            while c and not c[-1]:
                c.pop()
            zeros = next((k for k, v in enumerate(c) if v), 0)
            c, start = c[zeros:], start + zeros            # so that x**1000 isn't 1000 zeros and a 1
            whole = _from_fractions(c)
            self._set(start, lambda n: (whole[0][:n] + [0] * (n - len(c)), whole[1]), len(c), var)
        else:
            raise TypeError("PowerSeries needs a list of coefficients or a function that gives them. "
                            "For a formula like exp(x), use power_series(exp)")

    def _set(self, low, make, size, var):
        self._low, self._make, self._size, self.var = low, make, size, var
        self._known = [], 1

    @staticmethod
    def _of(low, make, var, size=None):
        s = object.__new__(PowerSeries)
        s._set(low, make, size, var)
        return s

    # ---- coefficients ----

    def _first(self, n):
        """The first n coefficients, counted from the power _low."""
        c, d = self._known
        if len(c) < n:
            c, d = self._known = _lowest(*self._make(max(n, min(2 * len(c), n + 100))))
        return c[:n], d

    def _skip(self, at_most=_FAR):
        """How many zeros it starts with (None if there seem to be only zeros)."""
        n = 8
        while True:
            n = min(n, at_most)
            for k, v in enumerate(self._first(n)[0]):
                if v:
                    return k
            if self._size is not None and n >= self._size:
                return None
            if n == at_most:
                if self._size is None:
                    return None
                at_most = self._size
            n *= 4

    def _shifted(self):
        """(start, the series divided by x**start), where the second doesn't start with 0."""
        k = self._skip()
        if k is None:
            raise ZeroDivisionError("this series seems to be 0")
        if not k and not self._low:
            return 0, self
        size = None if self._size is None else self._size - k

        def make(n):
            c, d = self._first(n + k)
            return c[k:], d
        return self._low + k, PowerSeries._of(0, make, self.var, size)

    def _from_zero(self, what):
        """This series as one that starts at x**0."""
        if self._low == 0:
            return self
        if self._low < 0:
            low = self.start
            if low is not None and low < 0:
                raise ValueError(f"{what} can't take a series with negative powers")
        k = self._low

        def make(n):
            c, d = self._first(max(n - k, 0))
            return ([0] * k + c)[:n] if k > 0 else c[-k:], d
        return PowerSeries._of(0, make, self.var, None if self._size is None else max(self._size + k, 0))

    @property
    def start(self):
        """The lowest power with a coefficient that isn't 0 (None if they all seem to be 0)."""
        k = self._skip()
        return None if k is None else self._low + k

    def _at(self, power):
        k = power - self._low
        if k < 0 or self._size is not None and k >= self._size:
            return _Q(0)
        c, d = self._first(k + 1)
        return _Q(c[k], d)

    def __getitem__(self, power):
        from ..abstract_algebra.rings import QQ
        if isinstance(power, slice):
            raise TypeError("use s.coefficients(n) for the first n coefficients")
        q = self._at(_whole_number(power, "the power"))
        return QQ(q.p) / q.q

    __iter__ = None                                        # it would never end

    def coefficients(self, n):
        """The coefficients of ``x**0`` to ``x**(n - 1)``, exactly. For a series with negative powers they
        begin at the lowest one.
        """
        n, first = _whole_number(n, "n"), min(0, self.start or 0)
        return [self[k] for k in range(first, first + n)]

    def polynomial(self, last):
        """The terms up to ``x**last``, as a Polynomial."""
        s = self._from_zero("polynomial()")
        return Polynomial([s._at(k) for k in range(_whole_number(last, "last") + 1)], self.var)

    def sift(self, step, first=0):
        """The series with only every step-th coefficient: s[first] + s[first + step]*x + s[first + 2*step]*x**2 + ...
        """
        step, first = _whole_number(step, "step"), _whole_number(first, "first")
        if step < 1:
            raise ValueError("step must be 1 or more")
        low = -((first - self._low) // step)               # the lowest power that is left

        def make(n):
            at = first + step * low - self._low
            c, d = self._first(at + step * (n - 1) + 1 if n else 0)
            return c[at::step], d
        size = None if self._size is None else max((self._low + self._size - 1 - first) // step - low + 1, 0)
        return PowerSeries._of(low, make, self.var, size)

    def agrees(self, other, terms=100):
        """Are the first ``terms`` coefficients the same as those of the other series?"""
        difference = self - other
        n = _whole_number(terms, "terms")
        return not any(difference._first(n)[0])

    def __eq__(self, other):
        raise TypeError("two series can't be compared fully, because they never end. "
                        "s.agrees(t, 100) compares the first 100 terms")

    __hash__ = None

    def __repr__(self):
        text, count, k = "", 0, 0
        last = self._size if self._size is not None and self._size <= 12 else None
        while count < 6 and k < 60 if last is None else k < last:
            q, power = self._at(self._low + k), self._low + k
            k += 1
            if not q:
                continue
            count += 1
            top, bottom = str(abs(q.p)), [] if q.q == 1 else [str(q.q)]
            x = "" if not power else self.var if abs(power) == 1 else f"{self.var}**{abs(power)}"
            if power < 0:
                bottom.append(x)
            elif x:
                top = x if top == "1" else f"{top}*{x}"
            part = top + ("" if not bottom else "/" + (bottom[0] if len(bottom) == 1
                                                       else f"({'*'.join(bottom)})"))
            text += (" - " if q.p < 0 else " + ") + part if text else ("-" if q.p < 0 else "") + part
        if last is None:
            return f"{text} + ..." if text else f"0 + ... (no terms below {self.var}**{self._low + k})"
        return text or "0"

    __str__ = __repr__

    # ---- arithmetic ----

    def _other(self, other):
        """The other side of an operator as a series, or None."""
        if isinstance(other, PowerSeries):
            return other
        if isinstance(other, Polynomial):
            return PowerSeries(other)
        try:
            return PowerSeries([_as_fraction(other, "the number")], var=self.var)
        except TypeError:
            return None

    def __add__(self, other, sign=1):
        other = self._other(other)
        if other is None:
            return NotImplemented
        low = min(self._low, other._low)
        i, j = self._low - low, other._low - low

        def make(n):
            (a, d), (b, e) = self._first(max(n - i, 0)), other._first(max(n - j, 0))
            return _plus((([0] * i + a)[:n], d), (([0] * j + b)[:n], e), sign)
        both = self._size is not None and other._size is not None
        return PowerSeries._of(low, make, self.var,
                               max(self._size + i, other._size + j) if both else None)

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __pos__(self):
        return self

    def __sub__(self, other):
        return self.__add__(other, -1)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        both = self._size is not None and other._size is not None
        return PowerSeries._of(self._low + other._low,
                               lambda n: _times(self._first(n), other._first(n), n), self.var,
                               max(self._size + other._size - 1, 0) if both else None)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        if other._size is not None and sum(map(bool, other._first(other._size)[0])) == 1:
            low, one = other._shifted()                    # by c*x**k: nothing endless about it
            q = 1 / one._at(0)
            out = self * PowerSeries([q])
            return PowerSeries._of(out._low - low, out._make, self.var, out._size)
        low, below = other._shifted()
        return PowerSeries._of(self._low - low, lambda n: _times(
            self._first(n), _inverse(below._first(n), n), n), self.var)

    def __rtruediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        out = other / self
        out.var = self.var
        return out

    def __pow__(self, r):
        if isinstance(r, PowerSeries):
            return (self.ln() * r).exp()
        try:
            r = _as_fraction(r, "the power")
        except TypeError:
            return NotImplemented
        if r.q == 1 and r.p >= 0 and self._size is not None and self._size * r.p < 10 ** 5:
            out, square, n = PowerSeries([1], var=self.var), self, r.p
            while n:
                out = out * square if n & 1 else out
                n >>= 1
                square = square * square if n else square
            return out
        if not r.p:
            return PowerSeries([1], var=self.var)
        if r.q == 1 and self._size is not None:            # c*x**k: nothing endless about it
            found = [k for k, v in enumerate(self._first(self._size)[0]) if v]
            if len(found) == 1:
                k = self._low + found[0]
                return PowerSeries([_q_power(self._at(k), r.p)], k * r.p, self.var)
        low, s = self._shifted()
        if low * r.p % r.q:
            raise ValueError(f"the power {r.p}/{r.q} of a series that starts at {self.var}**{low} "
                             f"has powers that aren't whole")
        first = s._at(0)
        lead = first if r.q == 1 else _exact_root(first, r.q)
        if lead is None:
            raise ValueError(f"its first coefficient would be {first.num()}**({r.p}/{r.q}), "
                             f"which isn't a fraction")
        lead = _q_power(lead, r.p)

        def make(n):
            a, d = s._first(n)
            c, e = _power_of_one(_lowest([v * first.q for v in a], d * first.p)
                                 if first.p > 0 else _lowest([-v * first.q for v in a], d * -first.p), r, n)
            return _lowest([v * lead.p for v in c], e * lead.q)
        return PowerSeries._of(low * r.p // r.q, make, self.var)

    def __rpow__(self, base):
        base = self._other(base)
        return NotImplemented if base is None else base ** self

    # ---- calculus ----

    def derivative(self, n=1):
        """The n-th derivative."""
        out = self
        for _ in range(_whole_number(n, "n")):
            def make(n, s=out):
                c, d = s._first(n)
                return [(s._low + k) * v for k, v in enumerate(c)], d
            out = PowerSeries._of(out._low - 1, make, out.var, out._size)
        return out

    def antiderivative(self):
        """The antiderivative without a constant term."""
        if self._at(-1):
            raise ValueError(f"the antiderivative has ln({self.var}) in it, because there is a "
                             f"term with 1/{self.var}")

        def make(n):
            c, d = self._first(n)
            return _from_fractions([_Q(v, d * (self._low + k + 1)) if v else _Q(0)
                                    for k, v in enumerate(c)])
        return PowerSeries._of(self._low + 1, make, self.var, self._size)

    # ---- functions ----

    def _through(self, name, rule, first=0):
        """rule(coefficients, n) for a series that has to start with the number `first`."""
        s = self._from_zero(f"{name}()")
        if s._at(0) != first:
            raise ValueError(f"{name}() of a series that starts with {s._at(0).num()} has "
                             f"coefficients that aren't fractions. It has to start with {first}")
        return PowerSeries._of(0, lambda n: rule(s._first(n), n), self.var)

    def exp(self):
        """e to the power of this series, which has to start above ``x**0``."""
        return self._through("exp", _exp)

    def ln(self):
        """The natural log of this series, which has to start with 1."""
        return self._through("ln", _ln, 1)

    def sqrt(self):
        """The square root of this series."""
        return self ** _Q(1, 2)

    def tan(self):
        """The tangent of this series, which has to start above ``x**0``."""
        return self._through("tan", _tan)

    def atan(self):
        """The inverse tangent of this series, which has to start above ``x**0``."""
        return self._through("atan", _atan)

    def _half_angle(self, name):
        half = PowerSeries._through(self * PowerSeries([(1, 2)]), name, _tan)
        return half, half * half

    def sin(self):
        """The sine of this series, which has to start above ``x**0``."""
        t, square = self._half_angle("sin")
        return 2 * t / (1 + square)

    def cos(self):
        """The cosine of this series, which has to start above ``x**0``."""
        _, square = self._half_angle("cos")
        return (1 - square) / (1 + square)

    def sec(self):
        """The secant of this series, which has to start above ``x**0``."""
        return 1 / self.cos()

    def csc(self):
        """The cosecant of this series, which has to start above ``x**0``."""
        return 1 / self.sin()

    def cot(self):
        """The cotangent of this series, which has to start above ``x**0``."""
        return 1 / self.tan()

    def sinh(self):
        """The hyperbolic sine of this series, which has to start above ``x**0``."""
        up = self._through("sinh", _exp)
        return (up - 1 / up) * PowerSeries([(1, 2)])

    def cosh(self):
        """The hyperbolic cosine of this series, which has to start above ``x**0``."""
        up = self._through("cosh", _exp)
        return (up + 1 / up) * PowerSeries([(1, 2)])

    def tanh(self):
        """The hyperbolic tangent of this series, which has to start above ``x**0``."""
        up = (2 * self)._through("tanh", _exp)
        return (up - 1) / (up + 1)

    def _by_slope(self, name, slope):
        """A function that is 0 at 0, from its derivative."""
        s = self._from_zero(f"{name}()")
        if s._at(0):
            raise ValueError(f"{name}() of a series that starts with {s._at(0).num()} has "
                             f"coefficients that aren't fractions. It has to start with 0")
        return (s.derivative() * slope(s)).antiderivative()

    def asin(self):
        """The inverse sine of this series, which has to start above ``x**0``."""
        return self._by_slope("asin", lambda s: (1 - s * s) ** _Q(-1, 2))

    def asinh(self):
        """The inverse hyperbolic sine of this series, which has to start above ``x**0``."""
        return self._by_slope("asinh", lambda s: (1 + s * s) ** _Q(-1, 2))

    def atanh(self):
        """The inverse hyperbolic tangent of this series, which has to start above ``x**0``."""
        return self._by_slope("atanh", lambda s: 1 / (1 - s * s))

    # ---- one series in another ----

    def __call__(self, x):
        """The series with x in place of its variable: another series, or a number."""
        if isinstance(x, Polynomial):
            x = PowerSeries(x)
        return self._inside(x) if isinstance(x, PowerSeries) else self._value(Num(x))

    def _inside(self, t):
        if self._size is not None and (self._low >= 0 or t.start is not None):
            out = PowerSeries([0], var=t.var)              # a polynomial: anything goes
            for k in range(self._size - 1, -1, -1):
                out = out * t + self._at(self._low + k)
            return out * t ** self._low if self._low else out
        first = t.start
        if first is None or first < 1:
            raise ValueError(f"the series inside has to start at {t.var} or a higher power")
        inner = t._from_zero("this")

        def make(n):
            """Baby steps and giant steps: about 2*sqrt(n) products."""
            count = (n - 1) // first + 1                   # terms that matter
            c, d = self._first(count)
            step = _isqrt(count) + 1
            powers = [_constant(_Q(1), n), inner._first(n)]
            for _ in range(step - 1):
                powers.append(_times(powers[-1], powers[1], n))
            out = [0] * n, 1
            for i in range((count - 1) // step * step, -1, -step):
                part = [0] * n, 1
                for j, v in enumerate(c[i:i + step]):
                    if v:
                        part = _plus(part, ([v * w for w in powers[j][0]], powers[j][1]))
                out = _plus(_times(out, powers[step], n), part)
            return _lowest(out[0], out[1] * d)
        whole = PowerSeries._of(0, make, t.var)
        return whole * t ** self._low if self._low else whole

    def _value(self, x):
        old = Num.precision
        Num.precision = old + 10
        try:
            total, size, quiet, tiny = Num(0), Num(0), 0, Num(10) ** -(old + 5)
            if not x:
                if self.start is not None and self.start < 0:
                    raise ZeroDivisionError("division by zero")
                total = self._at(0).num()
            else:
                n, few = 64, 0
                for k in range(2048 if self._size is None else self._size):
                    n = 2 * n if k >= n else n
                    c, d = self._first(n)
                    if not c[k]:
                        quiet += 1
                        if quiet == _FAR:                 # it seems to have ended
                            break
                        continue
                    v = Num(c[k]) / d * x ** (self._low + k)
                    total, size, quiet = total + v, size + abs(v), 0
                    few = few + 1 if abs(v) <= tiny * size else 0
                    if few == 5:
                        break
                    if k >= 500 and self._size is None and abs(v) >= size / 500:
                        raise ArithmeticError("the terms don't get small there, or only very slowly")
                else:
                    if self._size is None:
                        raise ArithmeticError("the terms don't get small there, or only very slowly")
        finally:
            Num.precision = old
        return total + 0

    def reverse(self):
        """The series r that undoes this one: s(r) = x and r(s) = x.

        s has to start at ``x**1``, or it raises a ValueError. The reverse of ``x*exp(x)`` is Lambert's W.
        """
        if self.start != 1:
            raise ValueError(f"only a series that starts at {self.var}**1 can be reversed")
        turned = PowerSeries._shifted(self)[1]

        def make(n):
            """Lagrange: coefficient k is that of x**(k-1) in (x/s)**k, over k."""
            ratio = _inverse(turned._first(n), n)
            power, out = _constant(_Q(1), n), [_Q(0)]
            for k in range(1, n):
                power = _times(power, ratio, n)
                out.append(_Q(power[0][k - 1], power[1] * k))
            return _from_fractions(out)
        return PowerSeries._of(0, make, self.var)


def _q_power(q, n):
    return _Q(q.p ** n, q.q ** n) if n >= 0 else _Q(q.q ** -n, q.p ** -n)


def power_series(f):
    """The power series of a formula around 0, exact and without a last term.

    Parameters
    ----------
    f : function
        A function of one variable that uses ``+ - * / **``, sqrt, root, exp, ln, sin, cos and the like.

    Returns
    -------
    PowerSeries
        The series. s[k] is the coefficient of ``x**k``, for any k.

    Raises
    ------
    ValueError
        If the coefficients aren't fractions, as for exp(1 + x) and ``cos(pi()*x)``. Use taylor for those.
    TypeError
        If f isn't a function of one variable.

    See Also
    --------
    PowerSeries : Makes one from its coefficients, and says what you can do with it.
    taylor : Any function and any point, up to a last power.
    continued_fraction : A continued fraction instead.

    Notes
    -----
    For a series around 1, write f(1 + x). There can be negative powers, as for 1/sin(x).

    Examples
    --------
    >>> power_series(exp)
    1 + x + x**2/2 + x**3/6 + x**4/24 + x**5/120 + ...
    >>> s = power_series(lambda x: x/(exp(x) - 1))
    >>> s
    1 - x/2 + x**2/12 - x**4/720 + x**6/30240 - x**8/1209600 + ...
    >>> s[10]
    1/47900160
    >>> power_series(lambda x: 1/sin(x))
    1/x + x/6 + 7*x**3/360 + 31*x**5/15120 + 127*x**7/604800 + 73*x**9/3421440 + ...
    """
    if isinstance(f, PowerSeries):
        return f
    if isinstance(f, Polynomial):
        return PowerSeries(f)
    if not _is_function(f):
        raise TypeError("power_series needs a function, like power_series(exp). To give the "
                        "coefficients, use PowerSeries([1, 2, 3])")
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: {_trace.why}")
    if len(var) != 1:
        raise TypeError(f"f has {len(var)} variables, but a power series has one")
    unknown = _unknown_names([tree])
    if unknown:
        raise ValueError(f"{', '.join(sorted(unknown))} is an unknown function, so replace it first")
    return _series_of(tree, var[0], {})


def _series_of(t, var, memo):
    if id(t) in memo:
        return memo[id(t)][1]
    op, args = t.op, t.args
    if op == "x":
        s = PowerSeries([0, 1], var=var)
    elif op == "c":
        s = PowerSeries([_as_fraction(args[0], "every number in it")], var=var)
    elif op == "neg":
        s = -_series_of(args[0], var, memo)
    elif op == "root":
        s = _series_of(args[0], var, memo) ** _Q(1, int(args[1]))
    elif op == "f" and args[0] == "Num":
        s = _series_of(args[1], var, memo)
    elif op == "f":
        if args[0] not in _FUNCTIONS:
            raise ValueError(f"power_series can't do {args[0]}(). taylor() may give its first terms")
        s = getattr(_series_of(args[1], var, memo), args[0])()
    elif op in ("+", "-", "*", "/", "**"):
        a, b = _series_of(args[0], var, memo), _series_of(args[1], var, memo)
        if op == "**":
            power = b._at(0) if b._size is not None and b._size <= 1 and b._low == 0 else None
            s = a ** (b if power is None else power)
        else:
            s = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b
    else:                                                  # pi, e and euler_gamma
        raise ValueError(f"{op} isn't a fraction, so this has no exact series. Use taylor() instead")
    s.var = var
    memo[id(t)] = t, s
    return s


_FUNCTIONS = {"sqrt", "exp", "ln", "sin", "cos", "tan", "sec", "csc", "cot", "asin", "atan",
              "sinh", "cosh", "tanh", "asinh", "atanh"}
