"""Fractions of polynomials that are close to a function, found quickly."""

from ..core.compiled import _compiled
from ..core.expressions import Expr
from ..core.matrix import inverse, Matrix
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.vector import _is_function, Vector
from .chebyshev_series import _ends

__all__ = ["rational_approximation", "RationalApproximation"]


class RationalApproximation:
    """A fraction of two polynomials, kept as sum(w f/(x - z)) / sum(w/(x - z)). Call it like a function, also at complex numbers.

    Parameters
    ----------
    places : list of Num
        The z, where it is the same as the function.
    values : list of Num
        The values f there.
    weights : list of Num
        The w.
    error : Num
        The largest error that was seen.
    precision : int
        How many digits it has.

    See Also
    --------
    rational_approximation : Gives it.

    Examples
    --------
    >>> r = rational_approximation(tan, -1, 1)
    >>> r
    <rational approximation of degree 7, error 1.95e-15>
    >>> [f"{p:.6}" for p in r.poles() if abs(p) < 2]
    ['-1.5708', '1.5708']
    """

    def __init__(self, places, values, weights, error, precision):
        self.places, self.values, self.weights, self.error, self._p = places, values, weights, error, precision

    @property
    def degree(self):
        """The highest degree above and below the line."""
        return len(self.places) - 1

    def __call__(self, x):
        if not isinstance(x, Expr):
            if isinstance(x, (int, float, str, Num)):
                x = Num(x)
                for z, v in zip(self.places, self.values):
                    if x == z:
                        return v + 0
            elif any(getattr(x, "value", None) == z for z in self.places):
                raise ValueError("there is no derivative right at one of the .places")
        top = bottom = 0
        for z, v, w in zip(self.places, self.values, self.weights):
            part = w / (x - z)
            top, bottom = top + part * v, bottom + part
        return top / bottom

    def _roots(self, factors):
        """Where the sum of factors/(x - z) is 0."""
        n, old = len(self.places), Num.precision
        top = max(map(abs, factors))
        keep = [k for k, w in enumerate(factors) if w]
        if len(keep) < 2:
            return []
        n = len(keep)
        middle = sum((self.places[k] for k in keep), Num(0)) / n
        size = max(abs(self.places[k] - middle) for k in keep)
        try:
            Num.precision = 2 * self._p + 15
            exact = [((self.places[k] - middle) / size, factors[k] / top) for k in keep]
            exact.sort(key=lambda part: (part[0].real, part[0].imag))
            parts = [(complex(z), complex(w)) for z, w in exact]

            # The Aberth method on the product of all (x - z) with the sum, starting between the places
            found = []
            for (y, _), (z, _) in zip(parts, parts[1:]):
                found.append((y + z) / 2 + (z - y) * (0.4j if len(found) % 2 else -0.4j))
            steps = [1.0] * (n - 1)
            for _ in range(200):
                for i, x in enumerate(found):
                    if steps[i] <= 1e-14 * abs(x) or abs(x) > 1e12:
                        continue
                    near = [(x - z, w) for z, w in parts]
                    if any(not d for d, _ in near):
                        found[i] = x + 1e-9 * (1 + 1j) * (abs(x) or 1)
                        continue
                    f, slope = sum(w / d for d, w in near), -sum(w / d / d for d, w in near)
                    if not f:
                        steps[i] = 0
                        continue
                    others = sum(1 / (x - y) for j, y in enumerate(found) if j != i and y != x)
                    bottom = sum(1 / d for d, _ in near) + slope / f - others
                    step = 1 / bottom if bottom else 1.0
                    found[i], steps[i] = x - step, abs(step)
                if all(s <= 1e-14 * abs(x) or abs(x) > 1e12 for s, x in zip(steps, found)):
                    break
            out, small = [], Num(10) ** -(self._p + 3)
            for x in found:
                if abs(x) > 1e8:                       # it is at infinity, so the degree is lower
                    continue
                x = Num(complex(x))
                for _ in range(8):                     # all digits by Newton's method
                    f = sum((w / (x - z) for z, w in exact), Num(0))
                    slope = -sum((w / (x - z) ** 2 for z, w in exact), Num(0))
                    if not slope:
                        break
                    step = f / slope
                    x = x - step
                    if abs(step) <= small * abs(x):
                        break
                if abs(x.imag) <= abs(x) * Num(10) ** -(self._p // 2 + 2):
                    x = x.real
                out.append(middle + size * x)
            return sorted(out, key=lambda z: (z.real, z.imag))
        finally:
            Num.precision = old

    def poles(self):
        """All places where the bottom is 0, sorted by their real part. Those of the function itself, near the interval, come out well."""
        return [_round_to(z, abs(z), self._p) if z else z for z in self._roots(self.weights)]

    def zeros(self):
        """All places where the top is 0, sorted by their real part."""
        return [_round_to(z, abs(z), self._p) if z else z for z in self._roots([w * v for w, v in zip(self.weights, self.values)])]

    def residues(self):
        """The residue at each of the poles, in the same order."""
        out = []
        for p in self._roots(self.weights):
            top = sum((w * v / (p - z) for z, v, w in zip(self.places, self.values, self.weights)), Num(0))
            slope = -sum((w / (p - z) ** 2 for z, w in zip(self.places, self.weights)), Num(0))
            r = top / slope
            out.append(_round_to(r, abs(r) or Num(1), max(self._p - 3, 3)))
        return out

    def __repr__(self):
        return f"<rational approximation of degree {self.degree}, error {self.error:.3}>"


def _lightest(rows, count, tiny):
    """The unit w for which the sum of abs(A w)^2 is smallest, if rows is A* A."""
    if count == 1:
        return [Num(1)]
    shift = max(abs(rows[i][i]) for i in range(count)) * tiny
    M = Matrix([[v + shift if i == j else v for j, v in enumerate(row)] for i, row in enumerate(rows)])
    w = [Num(1 + (k * 7 % 5)) for k in range(count)]
    back = inverse(M)
    for _ in range(4):                                 # inverse iteration
        w = list(back @ Vector(*w))
        top = max(map(abs, w))
        w = [v / top for v in w]
    return w


def _lightest_floats(columns):
    """The unit w for which the sum of abs(A w)^2 is smallest, for a matrix A given as columns of floats or complex numbers."""
    m, R, done = len(columns), [], []
    for column in columns:                             # A = Q R by the Gram-Schmidt method
        row, v = [], column
        for q in done:
            c = sum(a.conjugate() * b for a, b in zip(q, v))
            row.append(c)
            v = [b - c * a for a, b in zip(q, v)]
        size = sum(abs(b) ** 2 for b in v) ** 0.5
        row.append(size)
        R.append(row)                                  # R[j][i] is row i of column j
        done.append([b / size for b in v] if size else v)
    tiny = max(abs(R[j][j]) for j in range(m)) * 1e-17 or 1.0
    w = [1.0 + (k * 7 % 5) for k in range(m)]
    for _ in range(4):                                 # inverse iteration with R* R
        for i in range(m):
            w[i] = (w[i] - sum(R[i][k].conjugate() * w[k] for k in range(i))) / (R[i][i] or tiny)
        for i in range(m - 1, -1, -1):
            w[i] = (w[i] - sum(R[k][i] * w[k] for k in range(i + 1, m))) / (R[i][i] or tiny)
        top = max(map(abs, w))
        w = [v / top for v in w]
    return w


def rational_approximation(f, lower=-1, upper=1, precision=13, degree=None, points=None):
    """A fraction of two polynomials that is close to a function, with the degree it needs. Also for functions with corners or with poles nearby.

    Parameters
    ----------
    f : function
        A function of one variable. Its values may be complex.
    lower, upper : number, optional
        The ends of the interval, -1 and 1 if you leave them out.
    precision : int, optional
        How many digits after the first one of the largest value should be right.
    degree : int, optional
        Stop at this degree, even if the error is larger. If you leave it out, it stops at 60 and says so.
    points : list of number, optional
        Use f only at these places, which may be complex, instead of an interval.

    Returns
    -------
    RationalApproximation
        You can call it. It has the .error, and its poles(), residues() and zeros() are close to those of f.

    Raises
    ------
    ArithmeticError
        If it needs a degree above 60.
    ValueError
        If the interval is empty, or f has no value at one of the places.

    See Also
    --------
    best_rational : The smallest error of all for given degrees.
    pade : Best near one point.
    contour_integral : The integral around a pole, from its residue.

    Notes
    -----
    This is the AAA method of Nakatsukasa, Sète and Trefethen. It goes through the function at the place where the error is largest, again and again, and
    chooses the weights so that the other errors are small. Now and then it has a pole in the interval that doesn't belong there, so look at .poles().

    Examples
    --------
    >>> r = rational_approximation(gamma, 1, 3)
    >>> r.degree, f"{r(0.5) - sqrt(pi()):.2}"
    (8, '-3.5e-10')
    >>> [f"{p:.5}" for p in rational_approximation(gamma, 1, 3, precision=20).poles() if abs(p) < 1.5]
    ['-1.0001', '3.6017e-9']
    """
    if not _is_function(f):
        raise TypeError("f must be a function")
    p = _whole_number(precision, "precision")
    if p < 1:
        raise ValueError("precision must be 1 or more")
    limit = 60 if degree is None else _whole_number(degree, "degree")
    if limit < 0:
        raise ValueError("degree can't be negative")
    old = Num.precision
    try:
        Num.precision = 2 * p + 15
        if points is None:
            a, b = _ends(lower, upper)
        else:
            given = list(dict.fromkeys(Num(z) for z in points))
            if len(given) < 2:
                raise ValueError("this needs 2 or more places")
        g, known = _compiled(f, 1), {}

        def value(z):
            if z not in known:
                try:
                    known[z] = Num(g(z))
                except (ArithmeticError, ValueError) as problem:
                    raise ValueError(f"the function has no value at {z:.10}: {problem}") from None
            return known[z]
        places = [a, b] if points is None else []
        best = None
        if points is not None:
            middle = sum((value(z) for z in given), Num(0)) / len(given)
            places = [max(given, key=lambda z: abs(value(z) - middle))]

        def others():
            if points is not None:
                return [z for z in given if z not in places]
            ordered, inside = sorted(places), max(3, 16 - len(places))       # some places in every gap
            return [c + (d - c) * k / (inside + 1) for c, d in zip(ordered, ordered[1:]) for k in range(1, inside + 1)]

        def plain(z):
            return float(z) if z.is_real() else complex(z)
        while len(places) <= limit:                    # floats are enough to choose most of the places
            tests = others()
            if len(tests) <= len(places) + 1:
                break
            values, fs = [plain(value(z)) for z in places], [plain(value(z)) for z in tests]
            parts = [[plain(1 / (x - z)) for x in tests] for z in places]
            w = _lightest_floats([[(v - u) * c for v, c in zip(fs, column)] for u, column in zip(values, parts)])
            size, off = max(map(abs, values + fs)), []
            for i, v in enumerate(fs):
                bottom = sum(u * column[i] for u, column in zip(w, parts))
                off.append(abs(v - sum(u * column[i] * t for u, column, t in zip(w, parts, values)) / bottom) if bottom else size)
            if max(off) <= size * max(10.0 ** -p, 1e-10):
                break
            places.append(tests[off.index(max(off))])
        while True:
            m, tests = len(places), others()
            values = [value(z) for z in places]
            if m - 1 > len(tests):
                break
            rows, fs = [[Num(0)] * m for _ in range(m)], [value(z) for z in tests]
            parts = [[1 / (x - z) for z in places] for x in tests]
            lines = [[(v - u) * c for u, c in zip(values, cs)] for v, cs in zip(fs, parts)]
            for i in range(m):
                left = [line[i].conjugate() for line in lines]
                for j in range(i, m):
                    rows[i][j] = sum((u * line[j] for u, line in zip(left, lines)), Num(0))
                    rows[j][i] = rows[i][j].conjugate()
            size = max(map(abs, values + fs))
            if not any(any(row) for row in rows):      # a constant, or it is right already
                w = [Num(1)] + [Num(0)] * (m - 1) if m == 1 or len(set(values)) == 1 else [Num((-1) ** k) for k in range(m)]
            else:
                w = _lightest(rows, m, Num(10) ** -(2 * p + 8))
            worst, where = Num(0), None
            for x, v, cs in zip(tests, fs, parts):
                bottom = sum((c * u for c, u in zip(w, cs)), Num(0))
                e = abs(v - sum((c * u * t for c, u, t in zip(w, cs, values)), Num(0)) / bottom) if bottom else size * 10
                if e > worst or where is None:
                    worst, where = e, x
            if best is None or worst < best[3]:
                best = list(places), values, w, worst
            if worst <= size * Num(10) ** -p or m - 1 >= limit or len(tests) <= 1:
                break
            places.append(where)
        zs, vs, w, worst = best
        if degree is None and points is None and worst > size * Num(10) ** -p:
            raise ArithmeticError(f"degree 60 isn't enough: the error is still {worst:.3}. Ask for fewer digits with precision=, or give a degree=")
        keep = [k for k, v in enumerate(w) if v]
        top = max(map(abs, w))
        digits = 2 * p + 5
        return RationalApproximation([zs[k] + 0 for k in keep], [_round_to(vs[k], size or 1, digits) for k in keep],
                                     [_round_to(w[k], top, digits) for k in keep], _round_to(worst, worst, 6) if worst else Num(0), p)
    finally:
        Num.precision = old
