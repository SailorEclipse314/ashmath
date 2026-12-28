"""Curves made of polynomial pieces, and polynomials with given slopes."""

from ..core.expressions import Expr
from ..core.matrix import det, Matrix, solve
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _whole_number
from ..core.state import _tracing
from ..core.vector import Vector

__all__ = ["BSpline", "hermite_interpolate"]


class BSpline:
    """A function or curve made of smooth polynomial pieces, as a sum of B-splines: bumps that are 0 except near one place.

    Parameters
    ----------
    knots : list of number
        Where the pieces meet, in order. A knot that is there several times makes it less smooth there. There must be degree + 1 more knots than
        coefficients.
    coefficients : list of number or Vector
        How much of each B-spline there is. With Vectors, or lists of numbers, it is a curve, and these are its control points.
    degree : int, optional
        The degree of the pieces, 3 if you leave it out.

    Raises
    ------
    ValueError
        If the knots aren't in order, or there are too many or too few.

    See Also
    --------
    spline : The cubic through given points.
    bernstein_polynomial : Made of the same polynomials as a Bezier curve.

    Notes
    -----
    Call it like a function, from knots[degree] to knots[-degree - 1]. That interval is .lower to .upper. The curve stays inside the convex hull of its
    control points, and moving one of them only changes it nearby.

    Examples
    --------
    >>> bump = BSpline([0, 1, 2, 3, 4], [1], 3)
    >>> bump(2) * 3, bump(1) * 6
    (Num('2'), Num('1'))
    >>> curve = BSpline.bezier([(0, 0), (1, 2), (3, 2), (4, 0)])
    >>> curve("0.5")
    Vector(2, 1.5)
    >>> curve.derivative()(0)
    Vector(3, 6)
    """

    def __init__(self, knots, coefficients, degree=3):
        k = _whole_number(degree, "degree")
        ts = [Num(t) for t in knots]
        if k < 0:
            raise ValueError("degree can't be negative")
        if not all(t.is_real() for t in ts) or any(a > b for a, b in zip(ts, ts[1:])):
            raise ValueError("the knots must be real numbers in order")
        cs = [c if isinstance(c, Vector) else Vector(*c) if isinstance(c, (list, tuple)) else Num(c) for c in coefficients]
        if not cs:
            raise ValueError("a B-spline needs at least one coefficient")
        if len({len(c) if isinstance(c, Vector) else 0 for c in cs}) > 1:
            raise ValueError("the control points must have the same dimension")
        if len(ts) != len(cs) + k + 1:
            raise ValueError(f"{len(cs)} coefficients and degree {k} need {len(cs) + k + 1} knots, not {len(ts)}")
        if any(ts[i] == ts[i + k + 1] for i in range(len(cs))):
            raise ValueError(f"a knot can be there at most {k + 1} times")
        self.knots, self.coefficients, self.degree = ts, cs, k
        if len(cs) > k:
            self.lower, self.upper = ts[k], ts[-k - 1]
        else:                                          # a few single bumps, which are 0 outside
            self.lower, self.upper = ts[0], ts[-1]

    def __call__(self, x):
        if isinstance(x, Expr) or _tracing[0]:
            raise ValueError("a B-spline has no single formula")
        old = Num.precision
        try:
            Num.precision = old + 5
            value = self._at(Num(x))
        finally:
            Num.precision = old
        return value + self.coefficients[0] * 0

    def _at(self, x):
        k, ts = self.degree, self.knots
        if not x.is_real() or not self.lower <= x <= self.upper:
            raise ValueError(f"this B-spline is only for x from {self.lower:.6} to {self.upper:.6}")
        n = len(self.coefficients)
        zero = self.coefficients[0] * 0
        # The piece that x is on. At the last knot it is the last one that isn't empty
        low = max(i for i in range(len(ts) - 1) if ts[i] < ts[i + 1] and (ts[i] <= x if x < self.upper or i == 0 else ts[i] < x))

        def at(i):
            return self.coefficients[i] if 0 <= i < n else zero

        def knot(i):
            return ts[min(max(i, 0), len(ts) - 1)]
        d = [at(low - k + j) for j in range(k + 1)]    # de Boor's method
        for r in range(1, k + 1):
            for j in range(k, r - 1, -1):
                left, right = knot(low - k + j), knot(low + 1 + j - r)
                if right == left:
                    continue
                s = (x - left) / (right - left)
                d[j] = d[j - 1] * (1 - s) + d[j] * s
        return d[k]

    def derivative(self, n=1):
        """The n-th derivative, as a BSpline of a lower degree."""
        n = _whole_number(n, "n")
        if n < 0:
            raise ValueError("n must be 0 or more")
        out = self
        for _ in range(n):
            k, ts, cs = out.degree, out.knots, out.coefficients
            if k == 0:
                return BSpline(ts, [c * 0 for c in cs], 0)
            zero = cs[0] * 0
            cs = [zero] + cs + [zero]
            slopes = []
            for i in range(1, len(cs)):
                gap = ts[i + k - 1] - ts[i - 1]
                slopes.append((cs[i] - cs[i - 1]) * k / gap if gap else None)
            # At a knot that is there k + 1 times the bump is empty, and so is the knot at its side
            ts = list(ts)
            while slopes and slopes[0] is None:
                slopes.pop(0)
                ts.pop(0)
            while slopes and slopes[-1] is None:
                slopes.pop()
                ts.pop()
            if any(s is None for s in slopes):
                raise ValueError("it jumps at one of its knots, so it has no derivative there")
            new = BSpline.__new__(BSpline)
            new.knots, new.coefficients, new.degree = ts, slopes, k - 1
            new.lower, new.upper = self.lower, self.upper
            out = new
        return out

    def integral(self):
        """The integral from .lower to .upper."""
        total, xs = self.coefficients[0] * 0, sorted(set(t for t in self.knots if self.lower <= t <= self.upper))
        n = self.degree // 2 + 1
        old = Num.precision
        try:
            Num.precision = old + 5
            from ..calculus.quadrature import gauss_rule
            nodes = [((1 + t) / 2, w / 2) for t, w in zip(*gauss_rule("legendre", n))]
        finally:
            Num.precision = old
        for a, b in zip(xs, xs[1:]):
            for t, w in nodes:
                total = total + self(a + (b - a) * t) * (w * (b - a))
        return total

    def with_knot(self, x):
        """The same function or curve with one more knot, and so one more coefficient. That gives finer control."""
        x, k, ts, cs = Num(x), self.degree, self.knots, self.coefficients
        if not self.lower < x < self.upper:
            raise ValueError("the knot must be inside the interval")
        if ts.count(x) > k:
            raise ValueError(f"a knot can be there at most {k + 1} times")
        zero, new = cs[0] * 0, []
        for i in range(len(cs) + 1):
            here, before = cs[i] if i < len(cs) else zero, cs[i - 1] if i else zero
            if i + k < len(ts) and ts[i + k] <= x:
                s = Num(1)
            elif i < len(ts) and ts[i] >= x:
                s = Num(0)
            else:
                s = (x - ts[i]) / (ts[i + k] - ts[i])
            new.append(here * s + before * (1 - s))
        place = sum(1 for t in ts if t <= x)
        return BSpline(ts[:place] + [x] + ts[place:], new, k)

    @classmethod
    def bezier(cls, points):
        """The Bezier curve with these control points, for x from 0 to 1. It starts at the first and ends at the last."""
        points = list(points)
        k = len(points) - 1
        if k < 0:
            raise ValueError("this needs at least one point")
        return cls([0] * (k + 1) + [1] * (k + 1), points, k)

    @classmethod
    def clamped(cls, points, degree=3):
        """The curve with these control points and equal steps between the knots, for x from 0 to 1. It starts at the first and ends at the last."""
        points, k = list(points), _whole_number(degree, "degree")
        steps = len(points) - k
        if steps < 1:
            raise ValueError(f"degree {k} needs {k + 1} or more points")
        return cls([0] * k + [Num(i) / steps for i in range(steps + 1)] + [1] * k, points, k)

    @classmethod
    def fit(cls, xs, ys, pieces, degree=3):
        """The one with this many equal pieces for which the sum of the squared distances to the points is smallest. pieces can also be a list of places
        where the pieces meet, with both ends."""
        xs, ys = [Num(x) for x in xs], [Num(y) for y in ys]
        k = _whole_number(degree, "degree")
        if len(xs) != len(ys) or not xs:
            raise ValueError("this needs an x for every y")
        if isinstance(pieces, int) and not isinstance(pieces, bool):
            if pieces < 1:
                raise ValueError("this needs 1 or more pieces")
            a, b = min(xs), max(xs)
            meet = [a + (b - a) * i / pieces for i in range(pieces)] + [b]
        else:
            meet = [Num(t) for t in pieces]
        if len(meet) < 2 or any(s >= t for s, t in zip(meet, meet[1:])) or min(xs) < meet[0] or max(xs) > meet[-1]:
            raise ValueError("the pieces must meet at places in order that go around all the points")
        ts = [meet[0]] * k + meet + [meet[-1]] * k
        n, old = len(ts) - k - 1, Num.precision
        try:
            Num.precision = 2 * old + 10
            bumps = [cls(ts, [1 if i == j else 0 for j in range(n)], k) for i in range(n)]
            rows = []
            for x in xs:
                rows.append([g(x) if ts[i] <= x <= ts[i + k + 1] else Num(0) for i, g in enumerate(bumps)])
            table = [[sum((row[i] * row[j] for row in rows), Num(0)) for j in range(n)] for i in range(n)]
            right = [sum((row[i] * y for row, y in zip(rows, ys)), Num(0)) for i in range(n)]
            try:
                M = Matrix(table)
                if abs(det(M)) < Num(10) ** -(old + n):
                    raise ZeroDivisionError
                cs = list(solve(M, right))
            except ZeroDivisionError:
                raise ValueError("there are too few points for that many pieces, or a piece has none") from None
        finally:
            Num.precision = old
        return cls(ts, [c + 0 for c in cs], k)

    def __repr__(self):
        what = "curve" if isinstance(self.coefficients[0], Vector) else "B-spline"
        n = len({t for t in self.knots if self.lower <= t <= self.upper}) - 1
        return f"<{what} of degree {self.degree} with {n} piece{'s' if n != 1 else ''} on [{self.lower:.6}, {self.upper:.6}]>"


def hermite_interpolate(xs, values):
    """The polynomial with given values and derivatives at some places.

    Parameters
    ----------
    xs : list of number
        The places. No two can be the same.
    values : list of list of number
        For each place the value, then the first derivative, then the second, and so on. The lists can have different lengths.

    Returns
    -------
    Polynomial
        The one with the lowest degree. Its coefficients are exact fractions.

    Raises
    ------
    ValueError
        If a place has no values, the lists differ in length, or two places are the same.

    See Also
    --------
    interpolate : With values only.
    taylor : Everything at one place.

    Examples
    --------
    From 0 to 1 with level ends, and level bends too:

    >>> hermite_interpolate([0, 1], [[0, 0], [1, 0]])
    -2*x**3 + 3*x**2
    >>> hermite_interpolate([0, 1], [[0, 0, 0], [1, 0, 0]])
    6*x**5 - 15*x**4 + 10*x**3
    """
    xs, values = [Num(x) for x in xs], [list(v) if isinstance(v, (list, tuple, Vector)) else [v] for v in values]
    if len(xs) != len(values):
        raise ValueError(f"every place needs a list of values ({len(xs)} and {len(values)})")
    if not xs or not all(values):
        raise ValueError("every place needs at least one value")
    if len(set(xs)) < len(xs):
        raise ValueError("no two places can be the same")
    if not all(v.is_real() for v in xs) or not all(Num(v).is_real() for row in values for v in row):
        raise ValueError("this needs real numbers")
    ts, own = [], []                                   # every place as often as it has values
    for x, row in zip(xs, values):
        scaled, f = [], 1
        for j, v in enumerate(row):
            f *= max(j, 1)
            scaled.append(_Q.of(Num(v)) / f)
        for _ in row:
            ts.append(_Q.of(x))
            own.append(scaled)
    table = [row[0] for row in own]
    c = [table[0]]
    for k in range(1, len(ts)):                        # Newton's divided differences
        table = [own[i][k] if ts[i] == ts[i + k] else (table[i + 1] - table[i]) / (ts[i + k] - ts[i]) for i in range(len(ts) - k)]
        c.append(table[0])
    total = Polynomial([0])
    for v, t in zip(reversed(c), reversed(ts)):
        total = total * Polynomial([-t, 1]) + Polynomial([v])
    return total
