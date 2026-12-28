"""How far away an approximation can be, and which places are good for a polynomial."""

from math import comb, factorial

from ..calculus.derivatives import derivative
from ..calculus.proofs import _series, _Unknown, proven_maximum
from ..calculus.taylor_series import _fraction
from ..core.compiled import _compiled
from ..core.functions import cos, sqrt
from ..core.interval import Interval
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _round_to, _whole_number
from ..core.vector import _is_function
from .chebyshev_series import _ends

__all__ = ["bernstein_polynomial", "interpolation_points", "lebesgue_constant", "interpolation_error_bound", "modulus_of_continuity", "jackson_bound"]

_DIGITS = 15                                           # of the numbers that are found by searching


def _peak(g, a, b, count=400):
    """The largest value of g from a to b. Every top is found if none is much narrower than (b - a)/count."""
    xs = [a + (b - a) * k / count for k in range(count + 1)]
    vs = [g(x) for x in xs]
    best, tops = max(vs), []
    for k, v in enumerate(vs):
        left, right = vs[max(k - 1, 0)], vs[min(k + 1, count)]
        if v >= left and v >= right:
            tops.append((v + abs(v - min(left, right)), k))      # it can't be much higher than this
    ratio = (sqrt(Num(5)) - 1) / 2
    for bound, k in sorted(tops, reverse=True)[:40]:
        if bound < best:
            continue
        low, high = xs[max(k - 1, 0)], xs[min(k + 1, count)]
        c, d = high - ratio * (high - low), low + ratio * (high - low)
        u, v = g(c), g(d)
        for _ in range(5 * _DIGITS):                   # cut off one side again and again
            if u >= v:
                high, d, v = d, c, u
                c = high - ratio * (high - low)
                u = g(c)
            else:
                low, c, u = c, d, v
                d = low + ratio * (high - low)
                v = g(d)
            best = max(best, u, v)
    return best


def _real(f):
    if not _is_function(f):
        raise TypeError("f must be a function")
    g = _compiled(f, 1)

    def value(x):
        v = Num(g(x))
        if not v.is_real():
            raise ValueError("the function must have real values")
        return v
    return value


def bernstein_polynomial(f, degree, lower=0, upper=1):
    """The Bernstein polynomial of a function, which gets close to it slowly but keeps its shape.

    Parameters
    ----------
    f : function
        A continuous function of one variable.
    degree : int
        The degree. It uses f at this many equal steps.
    lower, upper : number, optional
        The ends of the interval, 0 and 1 if you leave them out.

    Returns
    -------
    Polynomial
        The polynomial. Its coefficients are exact fractions if all the values of f are.

    Raises
    ------
    ValueError
        If the degree is less than 1, the interval is empty, or f isn't real there.

    See Also
    --------
    best_polynomial : Much closer with the same degree.
    BSpline.bezier : The curves made in the same way.

    Notes
    -----
    It is the sum of f(k/n) C(n, k) x^k (1 - x)^(n - k). As n grows it comes as close as you like to any continuous function. That proves the theorem
    of Weierstrass. If f only goes up, or only bends up, so does the polynomial.

    Examples
    --------
    >>> bernstein_polynomial(lambda x: x**2, 4)
    (3*x**2 + x)/4
    >>> [round(bernstein_polynomial(abs, n, -1, 1)(0), 4) for n in (4, 16, 64)]
    [Num('0.375'), Num('0.1964'), Num('0.0993')]
    """
    n = _whole_number(degree, "degree")
    if n < 1:
        raise ValueError("degree must be 1 or more")
    a, b = _ends(lower, upper)
    f, old = _real(f), Num.precision
    try:
        Num.precision = old + 10
        values = []
        for k in range(n + 1):
            v = f(a + (b - a) * k / n)
            values.append(_fraction(v, old) or _Q.of(v))
        # With v the values, the factor of t^k is C(n, k) times the k-th difference at the start
        c = []
        for k in range(n + 1):
            c.append(_Q(comb(n, k)) * values[0])
            values = [q - p for p, q in zip(values, values[1:])]
        a, b = _Q.of(a), _Q.of(b)
        line, total = Polynomial([-a / (b - a), _Q(1) / (b - a)]), Polynomial([0])
        for v in reversed(c):
            total = total * line + Polynomial([v])
    finally:
        Num.precision = old
    return total


def interpolation_points(count, lower=-1, upper=1, kind="chebyshev"):
    """Good places to know a function at, for a polynomial that goes through its values.

    Parameters
    ----------
    count : int
        How many places.
    lower, upper : number, optional
        The ends of the interval, -1 and 1 if you leave them out.
    kind : str, optional
        "chebyshev" are the roots of the Chebyshev polynomial, "lobatto" are its highest and lowest places with the ends, and "even" has equal steps,
        which is bad for more than about 10.

    Returns
    -------
    list of Num
        The places in order.

    Raises
    ------
    ValueError
        If the count is too small or the kind isn't known.

    See Also
    --------
    lebesgue_constant : How good some places are.
    interpolate : The polynomial.

    Examples
    --------
    >>> interpolation_points(3, 0, 4, "lobatto")
    [Num('0'), Num('2'), Num('4')]
    >>> [f"{x:.4}" for x in interpolation_points(4)]
    ['-0.9239', '-0.3827', '0.3827', '0.9239']
    """
    n = _whole_number(count, "count")
    if kind not in ("chebyshev", "lobatto", "even"):
        raise ValueError('kind must be "chebyshev", "lobatto" or "even"')
    if n < (1 if kind == "chebyshev" else 2):
        raise ValueError("this needs more places")
    a, b = _ends(lower, upper)
    old = Num.precision
    try:
        Num.precision = old + 10
        if kind == "even":
            ts = [Num(2 * k - n + 1) / (n - 1) for k in range(n)]
        elif kind == "lobatto":
            ts = [-cos(Num.pi() * k / (n - 1)) for k in range(n)]
        else:
            ts = [-cos(Num.pi() * (2 * k + 1) / (2 * n)) for k in range(n)]
        if n % 2:
            ts[n // 2] = Num(0)
        size = max(abs(a), abs(b))
        return [_round_to((a + b) / 2 + (b - a) / 2 * t, size, old) for t in ts]
    finally:
        Num.precision = old


def _places(points, least=1):
    xs = sorted(Num(x) for x in points)
    if len(xs) < least or not all(x.is_real() for x in xs):
        raise ValueError(f"this needs {least} or more real places")
    if any(x == y for x, y in zip(xs, xs[1:])):
        raise ValueError("the places must be different")
    return xs


def lebesgue_constant(points, lower=None, upper=None):
    """How much a polynomial through values at these places can make errors in the values larger.

    Parameters
    ----------
    points : list of number
        The places.
    lower, upper : number, optional
        The interval where the polynomial is used. From the first to the last place if you leave them out.

    Returns
    -------
    Num
        The Lebesgue constant L, with 15 digits.

    Raises
    ------
    ValueError
        If there are fewer than 2 places, or two are the same.

    See Also
    --------
    interpolation_points : Places for which it is small.
    best_polynomial : The polynomial through the values is at most 1 + L times as far away as this one.

    Examples
    --------
    >>> f"{lebesgue_constant(interpolation_points(20), -1, 1):.5}"
    '2.8698'
    >>> f"{lebesgue_constant(interpolation_points(20, kind='even')):.5}"
    '5889.6'
    """
    xs = _places(points, 2)
    a, b = _ends(xs[0] if lower is None else lower, xs[-1] if upper is None else upper)
    old = Num.precision
    try:
        Num.precision = _DIGITS + 15
        w = []
        for i, x in enumerate(xs):
            v = Num(1)
            for j, y in enumerate(xs):
                if i != j:
                    v = v * (x - y) * 4 / (xs[-1] - xs[0])
            w.append(1 / v)

        def total(x):
            """The sum of the sizes of the Lagrange polynomials."""
            if x in xs:
                return Num(1)
            parts = [v / (x - y) for v, y in zip(w, xs)]
            return sum(map(abs, parts)) / abs(sum(parts))
        cuts = [a] + [x for x in xs if a < x < b] + [b]
        return _round_to(max(_peak(total, c, d, 8) for c, d in zip(cuts, cuts[1:])), Num(1), _DIGITS) + 0
    finally:
        Num.precision = old


def interpolation_error_bound(f, points, lower=None, upper=None):
    """A proven bound for how far the polynomial through some values of f is from f.

    Parameters
    ----------
    f : function
        A smooth function made of ordinary functions, as for proven_maximum.
    points : list of number
        The places where the polynomial is the same as f.
    lower, upper : number, optional
        The interval. From the first to the last place if you leave them out.

    Returns
    -------
    Num
        The largest size of f^(n)/n! times the largest size of (x - x1)...(x - xn), rounded up to 5 digits.

    Raises
    ------
    ArithmeticError
        If the derivatives aren't bounded there.
    ValueError
        If there are no places, two are the same, or the interval is empty.

    See Also
    --------
    interpolate : The polynomial.
    jackson_bound : For the best polynomial, also of functions that aren't smooth.
    BestApproximation.proven_error : For the best polynomial.

    Examples
    --------
    >>> places = interpolation_points(6, 0, 1)
    >>> interpolation_error_bound(exp, places, 0, 1)
    Num('0.0000018435')
    >>> through = interpolate(places, [exp(x) for x in places])
    >>> f"{abs(through(1) - exp(1)):.3}"
    '0.00000121'
    """
    xs = _places(points)
    a, b = _ends(xs[0] if lower is None else lower, xs[-1] if upper is None else upper)
    if not _is_function(f):
        raise TypeError("f must be a function")
    n, old = len(xs), Num.precision
    try:
        Num.precision = max(old, 30)

        def product(x):
            v = 1
            for y in xs:
                v = v * (x - y)
            return v
        far = max(proven_maximum(lambda x, s=s: s * product(x), a, b, 7).value.upper for s in (1, -1))

        # The n-th derivative over n!, on pieces that are cut where the bound is largest
        def size(c, d):
            try:
                part = abs(_series(f, Interval(c, d), n)[n])
                return part.upper
            except _Unknown:
                return None
        at_least = Num(0)
        pieces = [(a, b, size(a, b))]
        for _ in range(600):
            k = max(range(len(pieces)), key=lambda i: (pieces[i][2] is None, pieces[i][2] or 0, pieces[i][1] - pieces[i][0]))
            c, d, s = pieces[k]
            if s is not None and s <= at_least * Num("1.00001"):
                break
            middle = (c + d) / 2
            for x in (c, middle, d):
                try:
                    at_least = max(at_least, abs(_series(f, Interval(x), n)[n]).lower)
                except _Unknown:
                    raise ArithmeticError(f"the derivative of order {n} has no value at {x:.6}") from None
            pieces[k:k + 1] = [(c, middle, size(c, middle)), (middle, d, size(middle, d))]
        if any(s is None for _, _, s in pieces):
            raise ArithmeticError(f"the derivative of order {n} has no bound there")
        bound = Interval(max(s for _, _, s in pieces)) * Interval(far)
        from ..calculus.proofs import _outwards
        return _outwards(bound, 5, 0, bound.upper * 2).upper + 0
    finally:
        Num.precision = old


def modulus_of_continuity(f, distance, lower=-1, upper=1):
    """How much a function can change between two places that are at most some distance apart.

    Parameters
    ----------
    f : function
        A continuous function of one variable.
    distance : number
        The largest distance between the two places.
    lower, upper : number, optional
        The interval they are in, -1 and 1 if you leave them out.

    Returns
    -------
    Num
        The largest abs(f(x) - f(y)) with abs(x - y) <= distance, with 15 digits. It is found by looking at 400 places first, so very narrow waves
        can be missed.

    Raises
    ------
    ValueError
        If the distance is below 0, the interval is empty, or f isn't real there.

    See Also
    --------
    jackson_bound : Uses it.

    Examples
    --------
    >>> modulus_of_continuity(sqrt, "0.01", 0, 4)
    Num('0.1')
    >>> modulus_of_continuity(sin, 10, 0, 7)
    Num('2')
    """
    a, b = _ends(lower, upper)
    h = Num(distance)
    if not h.is_real() or h < 0:
        raise ValueError("distance must be 0 or more")
    f, old = _real(f), Num.precision
    try:
        Num.precision = _DIGITS + 20
        h = min(h, b - a)
        if not h:
            return Num(0)
        # Either the places are h apart, or both are at a highest or lowest place of f, or at an end of the interval
        best = _peak(lambda x: abs(f(x + h) - f(x)), a, b - h) if h < b - a else abs(f(b) - f(a))
        count = 400
        xs = [a + (b - a) * k / count for k in range(count + 1)]
        vs = [f(x) for x in xs]
        turns = []
        for k, v in enumerate(vs):
            left, right = vs[max(k - 1, 0)], vs[min(k + 1, count)]
            for s in (1, -1):
                if s * v >= s * left and s * v >= s * right:
                    turns.append((xs[k], v, k, s))
        step, fine = (b - a) / count, {}

        def exact(k, s):
            if (k, s) not in fine:
                fine[k, s] = s * _peak(lambda x: s * f(x), xs[max(k - 1, 0)], xs[min(k + 1, count)], 4)
            return fine[k, s]
        first = 0
        for i, (x, v, k, s) in enumerate(turns):
            while x - turns[first][0] > h - 2 * step and first < i:
                first += 1
            for y, w, j, r in turns[first:i]:
                if r != s and abs(v - w) > best - abs(best) / 100:
                    best = max(best, abs(exact(k, s) - exact(j, r)))
        return _round_to(best, best, _DIGITS) + 0 if best else Num(0)
    finally:
        Num.precision = old


def jackson_bound(f, degree, lower=-1, upper=1, derivatives=0):
    """A bound for the error of the best polynomial of some degree, from how smooth the function is. By Jackson's theorem.

    Parameters
    ----------
    f : function
        A continuous function of one variable.
    degree : int
        The degree n of the polynomial.
    lower, upper : number, optional
        The ends of the interval, -1 and 1 if you leave them out.
    derivatives : int, optional
        Use the size of this derivative of f. With 0 it uses the modulus of continuity.

    Returns
    -------
    Num
        The bound, with 15 digits. The largest values in it are found by searching, not proven.

    Raises
    ------
    ValueError
        If the degree is below 0 or below the number of derivatives, or the interval is empty.

    See Also
    --------
    best_polynomial : The real error.
    modulus_of_continuity : What it uses.

    Notes
    -----
    On [-1, 1] the bound is w(pi/(n + 1)), where w is the modulus of continuity. With k derivatives it is (pi/2)^k times the largest size of the k-th
    derivative, divided by (n + 1) n (n - 1) ... with k factors.

    Examples
    --------
    >>> f"{jackson_bound(abs, 10):.4}", f"{best_polynomial(abs, 10).error:.4}"
    ('0.2856', '0.02785')
    >>> f"{jackson_bound(exp, 10, derivatives=5):.4}"
    '0.0004689'
    """
    n, k = _whole_number(degree, "degree"), _whole_number(derivatives, "derivatives")
    if n < 0 or k < 0:
        raise ValueError("degree and derivatives must be 0 or more")
    if k > n:
        raise ValueError("this needs a degree that is at least the number of derivatives")
    a, b = _ends(lower, upper)
    old = Num.precision
    if not k:
        try:
            Num.precision = _DIGITS + 10
            distance = (b - a) / 2 * Num.pi() / (n + 1)
        finally:
            Num.precision = old
        return modulus_of_continuity(f, distance, a, b)
    try:
        Num.precision = _DIGITS + 15
        g = _real(derivative(f, k))
        high = _peak(lambda x: abs(g(x)), a, b)
        return _round_to(high * (Num.pi() * (b - a) / 4) ** k * factorial(n + 1 - k) / factorial(n + 1), high, _DIGITS) + 0
    finally:
        Num.precision = old
