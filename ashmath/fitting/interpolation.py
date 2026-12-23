"""Polynomials and splines that go through given points."""

from ..core.state import _tracing
from ..core.num import Num
from ..core.dual import _Dual, _primal
from ..core.expressions import Expr
from ..core.polynomial import _Q, Polynomial

__all__ = ["interpolate", "spline", "Spline"]


def _points(xs, ys, what, least=1):
    """The points as Nums, in order of x."""
    xs, ys = [Num(x) for x in xs], [Num(y) for y in ys]
    if len(xs) != len(ys):
        raise ValueError(f"{what} needs an x for every y ({len(xs)} and {len(ys)})")
    if len(xs) < least:
        raise ValueError(f"{what} needs at least {least} point{'s' if least > 1 else ''}")
    if not all(v.is_real() for v in xs + ys):
        raise ValueError(f"{what} needs real numbers")
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs, ys = [xs[i] for i in order], [ys[i] for i in order]
    for a, b in zip(xs, xs[1:]):
        if a == b:
            raise ValueError(f"{what} can't have two points at x = {a}")
    return xs, ys


def interpolate(xs, ys):
    """The polynomial through all the points, with exact fractions for coefficients.

        interpolate([0, 1, 2], [1, 3, 7])       # x**2 + x + 1

    It has the lowest degree that works: at most one less than the number of
    points. With many evenly spaced points it can swing wildly between those near
    the ends. A spline doesn't.
    """
    xs, ys = _points(xs, ys, "interpolate")
    xs, table = [_Q.of(x) for x in xs], [_Q.of(y) for y in ys]
    n = len(xs)
    for k in range(1, n):                      # Newton's divided differences
        for i in range(n - 1, k - 1, -1):
            table[i] = (table[i] - table[i - 1]) / (xs[i] - xs[i - k])
    c = [table[-1]]
    for x, d in zip(reversed(xs[:-1]), reversed(table[:-1])):      # c = c*(X - x) + d
        c = [d - x * c[0]] + [a - x * b for a, b in zip(c, c[1:])] + [c[-1]]
    return Polynomial(c)


# ---------------------------------------------------------------------------
# Cubic splines
#
# With h the gaps in x, d the slopes of the straight lines between points, and M
# the second derivatives at the points, the slopes of neighbouring pieces agree if
#     h[i-1] M[i-1] + 2 (h[i-1] + h[i]) M[i] + h[i] M[i+1] = 6 (d[i] - d[i-1])
# What happens at the ends gives the two equations that are missing.
# ---------------------------------------------------------------------------

def _tridiagonal(low, middle, high, right):
    """Solve equations where unknown i only meets those next to it."""
    middle, right, n = list(middle), list(right), len(middle)
    for i in range(1, n):
        f = low[i] / middle[i - 1]
        middle[i] = middle[i] - f * high[i - 1]
        right[i] = right[i] - f * right[i - 1]
    x = [right[-1] / middle[-1]]
    for i in range(n - 2, -1, -1):
        x.append((right[i] - high[i] * x[-1]) / middle[i])
    return x[::-1]


def _bends(h, d, ends):
    """The second derivatives at the points."""
    n = len(h)                                 # pieces, so there are n + 1 points
    inner = range(1, n)
    low = [None] + [h[i - 1] for i in inner] + [None]
    middle = [None] + [2 * (h[i - 1] + h[i]) for i in inner] + [None]
    high = [None] + [h[i] for i in inner] + [None]
    right = [None] + [6 * (d[i] - d[i - 1]) for i in inner] + [None]
    zero = Num(0)

    if ends == "periodic":
        if n == 1:
            return [zero, zero]
        middle[0], right[0] = 2 * (h[-1] + h[0]), 6 * (d[0] - d[-1])
        if n == 2:                             # both neighbours are the same point
            both = h[0] + h[1]
            M = _tridiagonal([None, both], middle[:2], [both, None], right[:2])
            return M + M[:1]
        # The corners h[-1] join the first and last unknown. Take them out as
        # c*u*u^T with u = (1, 0, ..., 0, 1), and put them back afterwards.
        c = h[-1]
        middle[0], middle[n - 1] = middle[0] - c, middle[n - 1] - c
        high[0] = h[0]
        lines = low[:n], middle[:n], high[:n]
        x = _tridiagonal(*lines, right[:n])
        z = _tridiagonal(*lines, [Num(1)] + [zero] * (n - 2) + [Num(1)])
        f = c * (x[0] + x[-1]) / (1 + c * (z[0] + z[-1]))
        M = [a - f * b for a, b in zip(x, z)]
        return M + M[:1]

    if isinstance(ends, tuple):                # the slopes are given
        middle[0], high[0], right[0] = 2 * h[0], h[0], 6 * (d[0] - ends[0])
        low[n], middle[n], right[n] = h[-1], 2 * h[-1], 6 * (ends[1] - d[-1])
        return _tridiagonal(low, middle, high, right)

    if n == 1:
        return [zero, zero]
    if ends == "natural":
        return [zero] + _tridiagonal(low[1:n], middle[1:n], high[1:n], right[1:n]) + [zero]

    # not-a-knot: M goes on in a straight line past the first and last inner point
    if n == 2:                                 # one parabola through three points
        return [right[1] / (3 * (h[0] + h[1]))] * 3
    r, s = h[0] / h[1], h[-1] / h[-2]
    middle[1], high[1] = middle[1] + h[0] * (1 + r), high[1] - h[0] * r
    middle[n - 1], low[n - 1] = middle[n - 1] + h[-1] * (1 + s), low[n - 1] - h[-1] * s
    M = _tridiagonal(low[1:n], middle[1:n], high[1:n], right[1:n])
    return [(1 + r) * M[0] - r * M[1]] + M + [(1 + s) * M[-1] - s * M[-2]]


class Spline:
    """A curve made of cubic pieces, from spline(). Call it like a function.

        s(x)                    its value
        s.derivative()          its slope, as another Spline (n=2 for the second)
        s.integral(a, b)        exactly, from its pieces
        s.knots                 where the pieces meet
        s.pieces                their coefficients: the piece from knot x0 to the
                                next is c[0] + c[1]*(x-x0) + c[2]*(x-x0)**2 + ...
    """

    def __init__(self, knots, pieces, periodic=False):
        self.knots, self.periodic = knots, periodic
        self._pieces = pieces

    @property
    def pieces(self):
        return [[c + 0 for c in piece] for piece in self._pieces]

    def _place(self, x):
        """The number of the piece x is on, for a number x."""
        low, high = 0, len(self.knots) - 1
        while high - low > 1:
            middle = (low + high) // 2
            if x >= self.knots[middle]:
                low = middle
            else:
                high = middle
        return low

    def __call__(self, x):
        if isinstance(x, Expr) or _tracing[0]:
            raise ValueError("a spline has no single formula")
        if not isinstance(x, _Dual):
            x = Num(x)
        at = _primal(x)
        if not at.is_real():
            raise ValueError("a spline needs a real x")
        first, last = self.knots[0], self.knots[-1]
        if self.periodic:
            turns = (at - first) // (last - first)
            x, at = x - turns * (last - first), at - turns * (last - first)
        elif not first <= at <= last:
            raise ValueError(f"x = {at} is outside the spline, which goes from {first} to {last}")
        i = self._place(at)
        return _at(self._pieces[i], x - self.knots[i])

    def derivative(self, n=1):
        """The n-th derivative, as another Spline."""
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError("n must be a whole number, 0 or more")
        pieces = self._pieces
        for _ in range(n):
            pieces = [[k * c for k, c in enumerate(p)][1:] or [Num(0)] for p in pieces]
        return Spline(self.knots, pieces, self.periodic)

    def integral(self, a=None, b=None):
        """The integral from a to b, or over the whole spline."""
        a = self.knots[0] if a is None else Num(a)
        b = self.knots[-1] if b is None else Num(b)
        old = Num.precision
        Num.precision = old + 15
        try:
            total = self._area(b) - self._area(a)
        finally:
            Num.precision = old
        return total + 0

    def _area(self, x):
        """The integral from the first knot to x."""
        first, last = self.knots[0], self.knots[-1]
        total = Num(0)
        if not x.is_real():
            raise ValueError("a spline needs a real x")
        if self.periodic:
            turns = (x - first) // (last - first)
            x = x - turns * (last - first)
            if turns:
                total = turns * self._area_to(last)
        elif not first <= x <= last:
            raise ValueError(f"x = {x} is outside the spline, which goes from {first} to {last}")
        return total + self._area_to(x)

    def _area_to(self, x):
        total = Num(0)
        for i in range(self._place(x) + 1):
            t = min(x, self.knots[i + 1]) - self.knots[i]
            total += t * _at([c / (k + 1) for k, c in enumerate(self._pieces[i])], t)
        return total

    def __repr__(self):
        n = len(self._pieces)
        return (f"<spline from {self.knots[0]} to {self.knots[-1]}, "
                f"{n} piece{'s' if n > 1 else ''}>")


def _at(c, t):
    total = c[-1]
    for a in reversed(c[:-1]):
        total = total * t + a
    return total


def spline(xs, ys, ends="not-a-knot"):
    """The smooth curve through all the points: a cubic between each two, joined so
    that the slope and the second derivative don't jump. Returns a Spline.

        s = spline([0, 1, 2, 3], [0, 1, 0, 1])
        s(1.5)
        s.derivative()(1.5)
        s.integral(0, 3)

    ends says what to do at the two ends, which the points don't settle:
        "not-a-knot"    the first two pieces are the same cubic, and so are the last
                        two. The most accurate if you know nothing else.
        "natural"       no bend there: the second derivative is 0
        "periodic"      it repeats, so it joins up smoothly with itself. The first
                        and last y must be equal.
        (2, -1)         the slopes there, if you know them

    A Spline has no values outside the points, unless it is periodic.
    """
    xs, ys = _points(xs, ys, "spline", 2)
    if isinstance(ends, (list, tuple)):
        ends = tuple(Num(slope) for slope in ends)
        if len(ends) != 2 or not all(slope.is_real() for slope in ends):
            raise ValueError("ends needs two slopes, like (2, -1)")
    elif ends not in ("not-a-knot", "natural", "periodic"):
        raise ValueError('ends must be "not-a-knot", "natural", "periodic" or two slopes')
    if ends == "periodic" and ys[0] != ys[-1]:
        raise ValueError("a periodic spline needs the same y at the first and last point")
    old = Num.precision
    Num.precision = old + 15
    try:
        h = [b - a for a, b in zip(xs, xs[1:])]
        d = [(b - a) / w for a, b, w in zip(ys, ys[1:], h)]
        M = _bends(h, d, ends)
        pieces = [[ys[i], d[i] - h[i] * (2 * M[i] + M[i + 1]) / 6, M[i] / 2,
                   (M[i + 1] - M[i]) / (6 * h[i])] for i in range(len(h))]
    finally:
        Num.precision = old
    return Spline(xs, pieces, ends == "periodic")
