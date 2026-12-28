"""The polynomials and fractions of polynomials with the smallest error."""

from ..core.compiled import _compiled
from ..core.expressions import _CantWrite, Expr
from ..core.functions import cos, sqrt
from ..core.interval import Interval
from ..core.matrix import inverse, Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.vector import _is_function, Vector
from ..linear_algebra.eigen import eigenvalues
from .chebyshev_series import _as_polynomial, _clenshaw, _ends

__all__ = ["best_polynomial", "best_rational", "BestApproximation"]


class BestApproximation:
    """The polynomial, or fraction of polynomials, whose largest error on an interval is smallest. Call it like a function.

    Parameters
    ----------
    f : function
        What it is close to.
    top, bottom : list of Num
        The factors in front of the Chebyshev polynomials.
    lower, upper : Num
        The interval.
    weight : function or None
        What the error is multiplied by.
    error : Num
        The largest error.
    points : list of Num
        Where the error is that large, with the sign changing from each to the next.
    precision : int
        How many digits it has.

    See Also
    --------
    best_polynomial, best_rational : Give it.

    Notes
    -----
    By Chebyshev's theorem, a polynomial of degree n is the best one if its error reaches the largest size, with changing signs, at n + 2 or more places.

    Examples
    --------
    >>> best = best_polynomial(exp, 2)
    >>> best
    <best polynomial of degree 2 on [-1, 1], error 0.0450174>
    >>> [f"{x:.4}" for x in best.points]
    ['-1', '-0.437', '0.5601', '1']
    >>> [f"{c:.4}" for c in best.numerator.coefficients]
    ['0.989', '1.13', '0.554']
    """

    def __init__(self, f, top, bottom, lower, upper, weight, error, points, precision):
        self.f, self._top, self._bottom, self.lower, self.upper, self.weight = f, top, bottom, lower, upper, weight
        self.error, self.points, self._p = error, points, precision

    @property
    def numerator(self):
        """The top as a Polynomial in x. For a polynomial that is all."""
        return _as_polynomial(self._top, self.lower, self.upper, self._p + 5)

    @property
    def denominator(self):
        """The bottom as a Polynomial in x."""
        return _as_polynomial(self._bottom, self.lower, self.upper, self._p + 5)

    def __call__(self, x):
        t = (2 * x - self.lower - self.upper) / (self.upper - self.lower) if isinstance(x, Expr) or not isinstance(x, (int, float, str)) else \
            (2 * Num(x) - self.lower - self.upper) / (self.upper - self.lower)
        top = _clenshaw(self._top, t)
        return top if len(self._bottom) == 1 else top / _clenshaw(self._bottom, t)

    def proven_error(self, precision=5):
        """An interval that is sure to hold the largest error of .numerator/.denominator. f must be a function that proven_maximum can follow. The error is
        multiplied by the weight, if there is one."""
        from ..calculus.proofs import proven_maximum
        P, Q, f, w = self.numerator, self.denominator, self.f, self.weight
        exact = [[(Num(a), Num(b)) for a, b in part.exact] for part in (P, Q)]

        def value(c, x):
            total = 0
            for a, b in reversed(c):
                total = total * x + (Interval(a) / b if isinstance(x, Interval) else a / b)
            return total

        def off(x, sign):
            v = f(x) - (value(exact[0], x) if len(exact[1]) == 1 and Q == 1 else value(exact[0], x) / value(exact[1], x))
            return sign * (v if w is None else v * w(x))
        old = Num.precision
        try:                                           # the error is a small difference, so it needs more digits
            Num.precision = max(old, self._p + 15)
            a, b = [proven_maximum(lambda x, s=s: off(x, s), self.lower, self.upper, precision).value for s in (1, -1)]
        finally:
            Num.precision = old
        return Interval(max(a.lower, b.lower), max(a.upper, b.upper))

    def __repr__(self):
        m, n = len(self._top) - 1, len(self._bottom) - 1
        what = f"fraction of degrees {m}/{n}" if n else f"polynomial of degree {m}"
        return f"<best {what} on [{self.lower:.6}, {self.upper:.6}], error {self.error:.6}>"


# ---------------------------------------------------------------------------
# The exchange method of Remez
#
# Take N = m + n + 2 places x_i. Among all P/Q there is one whose error is +E, -E, +E, ... there:
#     P(x_i) = (f_i - s_i E) Q(x_i),   s_i = 1, -1, 1, ...
# The sum of u_i T_k(x_i) P(x_i) is 0 for k = 0 .. n, where u_i = 1/(product of x_i - x_j), because P has a low degree. This leaves an
# eigenvalue problem for E and Q, of size n + 1. Then the places move to where the error is largest, until it is the same at all of them.
# ---------------------------------------------------------------------------

def _chebyshev_values(t, count):
    out = [Num(1), t]
    while len(out) < count:
        out.append(2 * t * out[-1] - out[-2])
    return out[:count]


def _levelled(ts, fs, ws, m, n):
    """(top, bottom, E) with an error of +-E at the places, or None if every solution has a pole between them."""
    N = len(ts)
    u = []
    for i, t in enumerate(ts):
        v = Num(1)
        for j, s in enumerate(ts):
            if i != j:
                v = v * (t - s) * 2
        u.append(1 / v)
    big = max(map(abs, u))
    u = [v / big for v in u]
    T = [_chebyshev_values(t, max(m, n) + 1) for t in ts]
    sign = [Num(-1 if i % 2 else 1) / w for i, w in enumerate(ws)]

    def table(c):
        return [[sum((c[i] * T[i][j] * T[i][k] for i in range(N)), Num(0)) for j in range(n + 1)] for k in range(n + 1)]
    A, B = table([a * b for a, b in zip(u, fs)]), table([a * b for a, b in zip(u, sign)])
    if n == 0:
        choices = [(A[0][0] / B[0][0], [Num(1)])]
    else:
        from ..dynamical_systems.resting_points import _null_vector
        M = inverse(Matrix(B)) @ Matrix(A)
        small, choices = Num(10) ** -(Num.precision // 2), []
        for E in eigenvalues(M):
            if abs(E.imag) > small * max(map(abs, fs)):
                continue
            E = E.real
            q = _null_vector([[v - (E if i == j else 0) for j, v in enumerate(row)] for i, row in enumerate(M.entries)], small)
            choices.append((E, [v.real for v in q]))
    for E, q in sorted(choices, key=lambda c: abs(c[0])):
        values = [_clenshaw(q, t) for t in ts] if n else [q[0]] * N
        if any(v * values[0] <= 0 for v in values):
            continue
        q = [v / values[0] for v in q] if n else q
        rows = [T[i][:m + 1] for i in range(N)]
        right = [(f - s * E) * _clenshaw(q, t) for f, s, t in zip(fs, sign, ts)] if n else [f - s * E for f, s in zip(fs, sign)]
        skip = N // 2                                  # P goes through all of these, so m + 1 of them are enough
        keep = [i for i in range(N) if i != skip][:: 1]
        keep = [keep[(2 * k + 1) * len(keep) // (2 * (m + 1))] for k in range(m + 1)]
        p = list(solve(Matrix([rows[i] for i in keep]), Vector([right[i] for i in keep])))
        return p, q, E
    return None


def _peaks(error, count, places):
    """The local highest points of abs(error), a function of t from -1 to 1, as [(t, error)] with changing signs."""
    pi = Num.pi()
    ts = [-cos(pi * k / count) for k in range(count + 1)] + places
    for a, b in zip(places, places[1:]):               # they can be very close together near a corner
        ts += [a + (b - a) * k / 12 for k in range(1, 12)]
    ts.sort()
    ts = [t for k, t in enumerate(ts) if not k or t > ts[k - 1]]
    M = len(ts) - 1
    es = [error(t) for t in ts]
    found = []
    for k, (t, e) in enumerate(zip(ts, es)):
        if k and abs(es[k - 1]) > abs(e) and es[k - 1] * e > 0 or k < M and abs(es[k + 1]) >= abs(e) and es[k + 1] * e > 0:
            continue
        if 0 < k < M:                                  # a parabola through three places, again and again
            a, b, c, x, y, z = ts[k - 1], t, ts[k + 1], es[k - 1], e, es[k + 1]
            for _ in range(40):
                top = (b - a) ** 2 * (y - z) - (b - c) ** 2 * (y - x)
                bottom = (b - a) * (y - z) - (b - c) * (y - x)
                if not bottom:
                    break
                new = b - top / (2 * bottom)
                if not a < new < c or abs(new - b) < Num(10) ** -(Num.precision // 3):
                    break
                v = error(new)
                if abs(v) >= abs(y):
                    a, b, c, x, y, z = (a, new, b, x, v, y) if new < b else (b, new, c, y, v, z)
                elif new < b:
                    a, x = new, v
                else:
                    c, z = new, v
            t, e = b, y
        if found and found[-1][1] * e > 0:             # of neighbors with the same sign, the higher one
            if abs(e) > abs(found[-1][1]):
                found[-1] = t, e
        elif e:
            found.append((t, e))
    return found


def _remez(f, m, n, lower, upper, weight, p):
    if not _is_function(f):
        raise TypeError("f must be a function")
    if weight is not None and not _is_function(weight):
        raise TypeError("weight must be a function")
    a, b = _ends(lower, upper)
    N, old = m + n + 2, Num.precision
    try:
        Num.precision = 2 * p + 20 + N
        g, w = _compiled(f, 1), _compiled(weight, 1) if weight is not None else None
        halved = False

        def at(function, t):
            try:
                if halved:
                    t = sqrt((1 + t) / 2)
                v = Num(function((a + b) / 2 + (b - a) / 2 * t))
            except _CantWrite:
                raise
            if not v.is_real():
                raise ValueError("the function must have real values")
            return v
        cache = {}

        def known(t):
            key = str(t)
            if key not in cache:
                v = at(w, t) if w is not None else Num(1)
                if not v > 0:
                    raise ValueError("the weight must be above 0 on the whole interval")
                cache[key] = at(g, t), v
            return cache[key]
        pi = Num.pi()

        # The best for an even function is even. With u = 2t^2 - 1 it has half of the degrees, and T_k(u) = T_2k(t)
        m_asked, n_asked, small = m, n, Num(10) ** -(p + 10)
        pairs = [(known(t), known(-t)) for t in [cos(pi * Num(k) / 23) for k in range(11)]] if m + n > 1 else []
        size = max([abs(one[0]) for one, _ in pairs] + [Num(0)])
        if pairs and all(abs(one[1] - two[1]) <= small * one[1] for one, two in pairs):
            if all(abs(one[0] - two[0]) <= small * size for one, two in pairs):
                halved, m, n = True, m // 2, n // 2
                cache.clear()
            elif all(abs(one[0] + two[0]) <= small * size for one, two in pairs) and m:
                m, n = m - (m % 2 == 0), n - n % 2     # and for an odd one it is odd, so the others are 0
        N = m + n + 2
        ts = [-cos(pi * k / (N - 1)) for k in range(N)]
        size = max(abs(known(t)[0]) for t in ts)

        def improved(ts, m, n, digits, tries):
            """(places, top, bottom, error, the largest error) after moving the places until the errors are the same."""
            N, before, shaken = len(ts), None, 0
            for _ in range(tries):
                pairs = [known(t) for t in ts]
                found = _levelled(ts, [v for v, _ in pairs], [v for _, v in pairs], m, n)
                if found is None:
                    raise ArithmeticError("the fractions on the way have poles. Try other degrees, or a smaller interval")
                top, bottom, E = found

                def error(t):
                    v, c = known(t)
                    q = _clenshaw(bottom, t) if n else 1
                    if n and q <= 0:
                        raise ArithmeticError("the fractions on the way have poles. Try other degrees, or a smaller interval")
                    return (v - _clenshaw(top, t) / q) * c
                peaks = _peaks(error, max(8 * N, 100), ts)
                high = max([abs(e) for _, e in peaks] + [Num(0)])
                if high <= size * Num(10) ** -(p + 5):     # f is such a polynomial itself
                    return ts, top, bottom, Num(0)
                if len(peaks) < N and abs(E) < high / 1000 and shaken < 5:
                    shaken += 1                            # by chance it goes right through all places: try others
                    ts = [ts[0]] + [t + (r - t) * shaken / 7 for t, r in zip(ts[1:], ts[2:])] + [ts[-1]]
                    continue
                if len(peaks) < N:
                    if n:
                        raise ArithmeticError("the error doesn't change its sign often enough. A smaller degree of the bottom or the top may give the same")
                    raise ArithmeticError("the error doesn't change its sign often enough. The function may have jumps")
                while len(peaks) > N:                      # leave out the lowest, but keep the signs changing
                    if len(peaks) == N + 1:
                        peaks.pop(0 if abs(peaks[0][1]) < abs(peaks[-1][1]) else -1)
                        break
                    k = min(range(len(peaks)), key=lambda i: abs(peaks[i][1]))
                    if k in (0, len(peaks) - 1):
                        peaks.pop(k)
                    else:
                        other = k - 1 if abs(peaks[k - 1][1]) < abs(peaks[k + 1][1]) else k + 1
                        for i in sorted((k, other), reverse=True):
                            peaks.pop(i)
                ts = [t for t, _ in peaks]
                if high - abs(E) <= high * Num(10) ** -(digits + 1):
                    return ts, top, bottom, high
                if before is not None and high > 100 * before:
                    raise ArithmeticError("it doesn't settle. Try other degrees, or a smaller interval")
                before = high if before is None else min(before, high)
            raise ArithmeticError("it doesn't settle. The function may have jumps or corners that are too sharp")
        try:
            ts, top, bottom, high = improved(ts, m, n, p, 60)
        except ArithmeticError:
            if not n:
                raise
            # Start with smaller degrees, and spread their places in the same way over more
            places = improved([-cos(pi * k / (abs(m - n) + 1)) for k in range(abs(m - n) + 2)], max(m - n, 0), max(n - m, 0), 2, 60)[0]
            for k in range(min(m, n) - 1, -1, -1):
                wide, fine = len(places), []
                for i in range(wide + 2):
                    s = Num(i) * (wide - 1) / (wide + 1)
                    j = min(int(s), wide - 2)
                    fine.append(places[j] + (s - j) * (places[j + 1] - places[j]))
                ts, top, bottom, high = improved(fine, m - k, n - k, 1 if k else p, 100)
                if not high:                           # f is a fraction of these smaller degrees
                    break
                places = ts
        if n:                                          # the bottom is 1 in the middle
            c = _clenshaw(bottom, Num(0))
            top, bottom = [v / c for v in top], [v / c for v in bottom]
        if halved:
            top, bottom = [[v for c in part for v in (c, Num(0))][:-1] for part in (top, bottom)]
            ts = [sqrt(max(1 + t, Num(0)) / 2) for t in ts]
            ts = [-t for t in reversed(ts) if t] + ts
        top, bottom = [part + [Num(0)] * (k + 1 - len(part)) for part, k in ((top, m_asked), (bottom, n_asked))]
        points = [] if not high else [_round_to((a + b) / 2 + (b - a) / 2 * t, max(abs(a), abs(b)), p) for t in ts]
    finally:
        Num.precision = old
    return BestApproximation(f, [_round_to(v, max(map(abs, top)), p + 10) for v in top], [_round_to(v, max(map(abs, bottom)), p + 10) for v in bottom],
                             a, b, weight, _round_to(high, high, p) if high else Num(0), points, p)


def best_polynomial(f, degree, lower=-1, upper=1, weight=None, precision=15):
    """The polynomial whose largest error on an interval is as small as possible.

    Parameters
    ----------
    f : function
        A continuous function of one variable.
    degree : int
        The highest degree of the polynomial.
    lower, upper : number, optional
        The ends of the interval, -1 and 1 if you leave them out.
    weight : function, optional
        The error is multiplied by this, which must be above 0. ``lambda x: 1/f(x)`` makes the relative error small.
    precision : int, optional
        How many significant digits of the error you want.

    Returns
    -------
    BestApproximation
        You can call it. It has the .error, the .points where that is reached, and the Polynomial as .numerator.

    Raises
    ------
    ArithmeticError
        If it doesn't settle, for example because the function jumps.
    ValueError
        If the interval is empty, or the function has no real values there.

    See Also
    --------
    best_rational : A fraction of two polynomials, often much better.
    ChebyshevSeries : Almost as good, and quicker.
    least_squares_approximation : The smallest error on average.
    polyfit : Close to given points.

    Notes
    -----
    This is the method of Remez. It is how the functions in calculators and computers are made.

    Examples
    --------
    >>> best_polynomial(abs, 2)
    <best polynomial of degree 2 on [-1, 1], error 0.125>
    >>> best = best_polynomial(sin, 5, 0, pi()/2)
    >>> f"{best.error:.4}", f"{best(1) - sin(1):.4}"
    ('0.000007069', '-9.304e-8')

    With proof that it is never further away:

    >>> best.proven_error() < Num("7.07e-6")
    True
    """
    m, p = _whole_number(degree, "degree"), _whole_number(precision, "precision")
    if m < 0:
        raise ValueError("degree can't be negative")
    return _remez(f, m, 0, lower, upper, weight, p)


def best_rational(f, top, bottom, lower=-1, upper=1, weight=None, precision=15):
    """The fraction of two polynomials whose largest error on an interval is as small as possible.

    Parameters
    ----------
    f : function
        A continuous function of one variable.
    top, bottom : int
        The highest degrees above and below the line.
    lower, upper : number, optional
        The ends of the interval, -1 and 1 if you leave them out.
    weight : function, optional
        The error is multiplied by this, which must be above 0.
    precision : int, optional
        How many significant digits of the error you want.

    Returns
    -------
    BestApproximation
        You can call it. It has the .error, the .points where that is reached, and the polynomials .numerator and .denominator.

    Raises
    ------
    ArithmeticError
        If it doesn't settle, or fractions with poles come up on the way. Then other degrees often work, above all for functions that are even or odd.
    ValueError
        If the interval is empty, or the function has no real values there.

    See Also
    --------
    best_polynomial : Without a bottom.
    pade : Best near one point.
    rational_approximation : A quick one that is close to the best, also for harder functions.

    Examples
    --------
    >>> best_rational(exp, 2, 2)
    <best fraction of degrees 2/2 on [-1, 1], error 0.0000868999>
    >>> best_polynomial(exp, 4)
    <best polynomial of degree 4 on [-1, 1], error 0.000546668>
    """
    m, n, p = _whole_number(top, "top"), _whole_number(bottom, "bottom"), _whole_number(precision, "precision")
    if m < 0 or n < 0:
        raise ValueError("the degrees can't be negative")
    return _remez(f, m, n, lower, upper, weight, p)
