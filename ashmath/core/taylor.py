"""Taylor series with intervals for coefficients, for proofs about functions."""

from .num import Num
from .interval import Interval

__all__ = []


# ---------------------------------------------------------------------------
# If f is called with the series x + t, where x is an interval X, out comes a
# series c[0] + c[1]*t + c[2]*t**2 + ... For every x in X, f(x) is in c[0],
# f'(x) in c[1], f''(x)/2 in c[2] and so on. ("In" is certain, because all the
# steps are done with intervals.) If any step might not be possible for some x
# in X, like 1/x when X holds 0, it raises an error.
#
# The rules come from the derivatives. If b = exp(a), then b' = a'*b, and
# comparing the terms with t**(k-1) gives k*b[k] = sum of j*a[j]*b[k-j].
#
# A coefficient that is the int 0 is one that is always 0, and is skipped.
# ---------------------------------------------------------------------------

def _is_none(c):
    return isinstance(c, int) and c == 0


def _sum_of_products(a, b, pairs, weigh=False):
    """The sum of a[i]*b[j] (times i, if weigh) over the pairs (i, j)."""
    total = 0
    for i, j in pairs:
        if not _is_none(a[i]) and not _is_none(b[j]):
            term = a[i] * b[j]
            total = total + (term * i if weigh and i > 1 else term)
    return total


class _Taylor:
    """What f gets instead of a number. You never make these."""

    __slots__ = ("c",)
    __hash__ = None

    def __init__(self, c):
        self.c = c

    def __repr__(self):
        return f"<{self.c[0]} inside a proof>"

    def _other(self, other):
        """other as a series of the same length, or None."""
        if isinstance(other, _Taylor):
            return other
        if isinstance(other, (int, float, Num, Interval)):
            try:
                return _Taylor([Interval(other)] + [0] * (len(self.c) - 1))
            except ValueError:                  # inf or nan
                return None
        return None

    def _known(self):
        """Is this a constant?"""
        return all(_is_none(c) for c in self.c[1:])

    # ---- arithmetic ----

    def __pos__(self):
        return self

    def __neg__(self):
        return _Taylor([-c for c in self.c])

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return _Taylor([a + b for a, b in zip(self.c, other.c)])

    __radd__ = __add__

    def __sub__(self, other):
        if other is self:                       # really the same number
            return self._other(0)
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if other is self:                       # a square is never negative
            return self ** 2
        other = self._other(other)
        if other is None:
            return NotImplemented
        a, b = self.c, other.c
        return _Taylor([_sum_of_products(a, b, [(i, k - i) for i in range(k + 1)])
                        for k in range(len(a))])._filled()

    __rmul__ = __mul__

    def _filled(self):
        if _is_none(self.c[0]):
            self.c[0] = Interval(0)
        return self

    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        a, b, q = self.c, other.c, []
        for k in range(len(a)):
            top = a[k] - _sum_of_products(q, b, [(i, k - i) for i in range(k)])
            q.append(0 if _is_none(top) else top / b[0])
        return _Taylor(q)

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __abs__(self):
        a = self.c[0]
        if a.lower >= 0:
            return self
        if a.upper <= 0:
            return -self
        if len(self.c) > 2:
            raise ValueError("abs has no second derivative at 0")
        return _Taylor([abs(a)] + [c * Interval(-1, 1) for c in self.c[1:]])

    def __pow__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        if not other._known():
            return (other * self.ln()).exp()
        n = other.c[0]
        if n.lower == n.upper and n.lower.is_integer() and n.lower >= 0:
            return self._whole_power(int(n.lower))
        return self._power(self.c[0] ** n, n)

    def __rpow__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other ** self

    def _whole_power(self, n):
        a = self.c
        if n == 0:
            return self._other(1)
        if all(_is_none(c) for c in a[2:]):     # (a0 + a1*t)**n: the binomial formula
            b, ways = [a[0] ** n], 1
            for k in range(1, len(a)):
                ways = ways * (n - k + 1) // k
                b.append(0 if not ways or _is_none(a[1])
                         else a[0] ** (n - k) * a[1] ** k * ways)
            return _Taylor(b)
        if n == 1:
            return self
        if n > 2 and 0 not in a[0]:
            return self._power(a[0] ** n, Interval(n))
        if n == 2:
            b = []
            for k in range(len(a)):
                half = _sum_of_products(a, a, [(i, k - i) for i in range((k + 1) // 2)])
                middle = a[k // 2] ** 2 if k % 2 == 0 and not _is_none(a[k // 2]) else 0
                b.append(half * 2 + middle)
            return _Taylor(b)
        half = self._whole_power(n // 2)
        result = half._whole_power(2)
        if n % 2:
            result = result * self
        result.c[0] = a[0] ** n
        return result

    def _power(self, first, n):
        """self ** n, where first is its value: a*b' = n*b*a'."""
        a, b = self.c, [first]
        for k in range(1, len(a)):
            total = 0
            for j in range(1, k + 1):
                if not _is_none(a[j]) and not _is_none(b[k - j]):
                    total = total + (n * j - (k - j)) * a[j] * b[k - j]
            b.append(0 if _is_none(total) else total / (a[0] * k))
        return _Taylor(b)

    # ---- functions ----

    def _from_slope(self, first, slope):
        """The series with this value and slope(b) * self' as its derivative.
        slope(k) must give coefficient k of that, from b[0] to b[k]."""
        a, b, s = self.c, [first], []
        for k in range(1, len(a)):
            s.append(slope(b, k - 1))
            total = _sum_of_products(a, s, [(j, k - j) for j in range(1, k + 1)], True)
            b.append(0 if _is_none(total) else total / k)
        return _Taylor(b)

    def _over(self, first, bottom):
        """The series with this value and self' / bottom as its derivative."""
        if len(self.c) == 1:
            return _Taylor([first])
        one = self._other(1) / bottom
        return self._from_slope(first, lambda b, k: one.c[k])

    def sqrt(self):
        first = self.c[0].sqrt()
        return self._power(first, Interval("0.5"))

    def root(self, n):
        first = self.c[0].root(n)
        return self._power(first, 1 / Interval(n))

    def exp(self):
        return self._from_slope(self.c[0].exp(), lambda b, k: b[k])

    def ln(self):
        return self._over(self.c[0].ln(), self)

    def log(self, base=10):
        base = self._other(base)
        if base is None:
            raise TypeError("base must be a number")
        return self.ln() / base.ln()

    def _pair(self, name, other, sign):
        """sin and cos, or sinh and cosh, which are each other's slopes."""
        a = self.c
        s, c = [getattr(a[0], name)()], [getattr(a[0], other)()]
        for k in range(1, len(a)):
            pairs = [(j, k - j) for j in range(1, k + 1)]
            up, down = (_sum_of_products(a, x, pairs, True) for x in (c, s))
            s.append(0 if _is_none(up) else up / k)
            c.append(0 if _is_none(down) else down * sign / k)
        return _Taylor(s), _Taylor(c)

    def sin(self):
        return self._pair("sin", "cos", -1)[0]

    def cos(self):
        return self._pair("sin", "cos", -1)[1]

    def sinh(self):
        return self._pair("sinh", "cosh", 1)[0]

    def cosh(self):
        return self._pair("sinh", "cosh", 1)[1]

    def _with_square(self, first, one, sign):
        """The series with this value and slope one + sign * its own square."""
        def slope(b, k):
            square = _Taylor(b)._whole_power(2).c[k] if k else b[0] ** 2
            return square * sign + (one if k == 0 else 0)
        return self._from_slope(first, slope)

    def tan(self):
        return self._with_square(self.c[0].tan(), 1, 1)

    def cot(self):
        return self._with_square(self.c[0].cot(), -1, -1)

    def tanh(self):
        return self._with_square(self.c[0].tanh(), 1, -1)

    def sec(self):
        return 1 / self.cos()

    def csc(self):
        return 1 / self.sin()

    def atan(self):
        return self._over(self.c[0].atan(), 1 + self ** 2)

    def asin(self):
        first = self.c[0].asin()
        return self._over(first, (1 - self ** 2).sqrt()) if len(self.c) > 1 else _Taylor([first])

    def acos(self):
        first = self.c[0].acos()
        return self._over(first, -(1 - self ** 2).sqrt()) if len(self.c) > 1 else _Taylor([first])

    def asinh(self):
        return self._over(self.c[0].asinh(), (1 + self ** 2).sqrt())

    def acosh(self):
        first = self.c[0].acosh()
        return self._over(first, (self ** 2 - 1).sqrt()) if len(self.c) > 1 else _Taylor([first])

    def atanh(self):
        return self._over(self.c[0].atanh(), 1 - self ** 2)

    # ---- comparing: an error unless it's the same for every number ----

    def _compared(self, other, test):
        other = self._other(other)
        return NotImplemented if other is None else test(self.c[0], other.c[0])

    def __lt__(self, other):
        return self._compared(other, lambda x, y: x < y)

    def __le__(self, other):
        return self._compared(other, lambda x, y: x <= y)

    def __gt__(self, other):
        return self._compared(other, lambda x, y: x > y)

    def __ge__(self, other):
        return self._compared(other, lambda x, y: x >= y)

    def __eq__(self, other):
        def test(x, y):
            if x == y and x.lower == x.upper:
                return True
            if x.upper < y.lower or y.upper < x.lower:
                return False
            raise ValueError("can't tell if these are equal, because the intervals overlap")
        return self._compared(other, test)

    def __ne__(self, other):
        same = self == other
        return same if same is NotImplemented else not same

    def __bool__(self):
        return self != 0
