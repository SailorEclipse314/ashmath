"""Definite integrals, single and multiple."""

from ..core.integers import _digits
from ..core.state import _NeedsUnits, _wanted, _WithUnits
from ..core.arithmetic import ZERO, _div, _mul, _norm
from ..core.constants import _constant, _fix, _sin_cos
from ..core.num import Num
from ..core.dual import _Dual, _dual, _plus, _primal, _times
from ..core.flows import _apart, _linear_in_f, _outer_tag, _sampled
from ..core.functions import exp
from ..core.precision import _round_to
from ..core.compiled import _Compiled, _compiled, Formula
from ..core.vector import _vector_function_of

__all__ = ["integral"]


# ---------------------------------------------------------------------------
# Definite integrals
#
# integral(lower, upper, f, n, precision) works the integral out numerically
# to the number of digits you ask for. It uses Gauss-Legendre quadrature:
# f is sampled at specially chosen points and the samples are added up with
# weights. Using more points gives more digits, so the number of points is
# raised until two answers in a row agree to the precision asked for.
# For functions that are hard on Gauss-Legendre (like sqrt(x) near 0), it
# switches to tanh-sinh quadrature, which crowds its points near the ends.
# ---------------------------------------------------------------------------

_gauss_cache = {}


def _gauss_nodes(m, digits):
    """Points and weights for m-point Gauss-Legendre on -1..1.

    Returns pairs (t, w) with t >= 0; each t > 0 also stands for -t.
    Worked out in whole-number arithmetic: v stands for v / 10**w.
    """
    key = (m, digits)
    if key in _gauss_cache:
        return _gauss_cache[key]
    if Formula is not None:
        _gauss_cache[key] = Formula.gauss_nodes(m, digits)
        return _gauss_cache[key]
    w = digits + 10 + _digits(m)
    one = 10 ** w

    def legendre(x):
        """P_m(x) and its slope P_m'(x)."""
        before, now = one, x
        for k in range(1, m):
            before, now = now, ((2 * k + 1) * x * now // one - k * before) // (k + 1)
        slope = m * (x * now // one - before) * one // (x * x // one - one)
        return now, slope

    pairs = []
    for i in range(1, m // 2 + 1):
        # start near the i-th root, then polish with Newton's method
        angle = _div(_mul((_constant("pi", 30), -30), (4 * i - 1, 0)),
                     (4 * m + 2, 0), 25)
        x = _fix(_sin_cos(angle, 25)[1], w)
        for _ in range(200):
            p, slope = legendre(x)
            step = p * one // slope
            x -= step
            if abs(step) <= 2:
                break
        p, slope = legendre(x)
        weight = 2 * one ** 4 // ((one - x * x // one) * slope * slope // one) // one
        pairs.append((x, weight))
    if m % 2:                           # odd m also has a point at 0
        p, slope = legendre(0)
        pairs.append((0, 2 * one ** 3 // (slope * slope)))
    result = [(Num._make((_norm(x, -w), ZERO)), Num._make((_norm(v, -w), ZERO)))
              for x, v in pairs]
    _gauss_cache[key] = result
    return result


class _Inner:
    """A _Compiled function of its last variable, with the outer ones fixed."""

    def __init__(self, f, outside):
        self.f, self.outside = f, outside

    def __call__(self, x):
        return self.f(*self.outside, x)


def _gauss(g, a, b, m, digits):
    """Gauss-Legendre with m points: (estimate, estimate of the integral of |g|)."""
    if isinstance(g, _Inner):
        return g.f.current().gauss(g.outside, a, b, _gauss_nodes(m, digits))
    half, mid = (b - a) / 2, (a + b) / 2
    total, size = Num(0), Num(0)
    for t, w in _gauss_nodes(m, digits):
        values = [g(mid)] if not t else [g(mid + half * t), g(mid - half * t)]
        for v in values:
            v = Num(v)
            total += w * v
            size += w * abs(v)
    return half * total, abs(half) * size


def _tanh_sinh(g, a, b, digits, tolerance):
    """Tanh-sinh quadrature, for functions that are steep near the ends.

    tolerance(size) is size * 10**-(digits - 5)."""
    if isinstance(g, _Inner):
        return g.f.current().tanh_sinh(g.outside, a, b, digits)
    half, mid = (b - a) / 2, (a + b) / 2
    quarter_turn = Num.pi() / 2
    tiny = Num(10) ** -(digits + 5)
    h, total, size, previous = Num(1), Num(0), Num(0), None
    for level in range(14):
        k = 0 if level == 0 else 1
        while True:
            t = k * h
            if not t:
                v = Num(g(mid))
                total += quarter_turn * v
                size += quarter_turn * abs(v)
            else:
                u = exp(t)
                v2 = exp(quarter_turn * (u - 1 / u)) # e**(pi*sinh(t))
                gap = 2 / (v2 + 1)               # distance from the end, over 1
                weight = quarter_turn * (u + 1 / u) / 2 * 4 * v2 / (v2 + 1) ** 2
                if weight < tiny or gap < tiny:
                    break
                for x in (b - half * gap, a + half * gap):
                    v = Num(g(x))
                    total += weight * v
                    size += weight * abs(v)
            k += 1 if level == 0 else 2
        estimate = half * total * h
        if previous is not None and abs(estimate - previous) <= tolerance(abs(half) * size * h):
            return estimate, abs(half) * size * h
        previous = estimate
        h /= 2
    return None


def _integrate_1d(g, a, b, digits):
    """Integral of g from a to b to about `digits` digits.

    Returns (value, size) where size is about the integral of |g|, which
    says how small an answer of "0" really is.
    """
    if a == b:
        return Num(0), Num(0)

    def tolerance(size):
        return size * Num(10) ** -digits

    previous = previous_gap = previous_size = None
    m = max(4, digits // 4)
    while m <= 4 * digits + 60:
        estimate, size = _gauss(g, a, b, m, digits + 5)
        if previous is not None:
            gap = abs(estimate - previous)
            # the integral of |g| has to settle too: if it keeps growing, g
            # blows up somewhere and the answer can't be trusted
            settled = abs(size - previous_size) <= size / 100
            if settled and gap <= tolerance(size) and (
                    previous_gap is None or gap < previous_gap or not gap):
                return estimate, size
            previous_gap = gap
        previous, previous_size = estimate, size
        m = m * 3 // 2
    result = _tanh_sinh(g, a, b, digits + 5, tolerance)
    if result is None:
        raise _NoConvergence
    return result


class _NoConvergence(Exception):
    pass


def integral(lower, upper=None, f=None, n=1, precision=15):
    """The integral of a function: a number between limits, or a formula without them.

    Parameters
    ----------
    lower, upper : number, inf, or list
        The limits. They can be inf and -inf, and ``I*inf`` and ``-I*inf`` for the ends of the imaginary
        axis. For several integrals, give one number for all variables or a list with one limit for
        each, outermost first. An inner limit can be a function of the variables outside it. A limit
        can have a unit, like Quantity("3 s").
    f : function
        The function to integrate. With n of 2 or more it takes n variables, outermost first. It can
        also be a VectorFunction.
    n : int, optional
        How many integrals: 2 for a double integral.
    precision : int, optional
        How many significant digits to work out.

    Returns
    -------
    Num, Vector or Quantity
        The integral, rounded to precision digits. It is a Vector if f gives vectors, and a Quantity
        if f or the limits have units. With only a function, integral(f), it is the
        antiderivative of f as a formula.

    Raises
    ------
    ArithmeticError
        If the integral has no finite value, as for 1/x from 0 to 1, or can't be worked out.
    TypeError
        If f isn't a function.
    ValueError
        If n, precision or the limits don't make sense, or if units don't fit together.

    See Also
    --------
    antiderivative : The indefinite integral.
    proven_integral : An interval that is sure to hold the answer.
    contour_integral : Along a path in the complex plane.
    line_integral : Along a path in space.
    gauss_quadrature : A sum with a fixed number of points.

    Notes
    -----
    From a finite limit to an infinite one, the path goes straight in that direction, so from 1 to
    ``I*inf`` it is the line up from 1.

    Digits that are tiny next to the size of f are dropped, so an integral that comes out to 0 shows
    as 0 rather than as rounding noise. Each extra digit and each extra integral makes it take longer.

    With units, f gets numbers in the unit of the limits, and the answer has the unit of f times that
    unit. If one limit has a unit, the other needs one too, except 0, inf and -inf. From 0 to inf,
    write ``Quantity("0 s")`` for the 0. Temperatures count in kelvins and angles in radians.

    Examples
    --------
    >>> integral(0, pi(), sin)
    2
    >>> integral(0, 1, lambda x: exp(-x**2), precision=40)
    0.7468241328124270253994674361318530053545
    >>> integral(-inf, inf, lambda x: exp(-x**2))
    1.77245385090552

    Up the line through 2 in the complex plane, which gives ``2*pi*i``:

    >>> integral(2 - I*inf, 2 + I*inf, lambda s: exp(s)/s**2)
    6.28318530717959i

    Over a square, and over the triangle where y goes from 0 to x:

    >>> integral(0, 1, lambda x, y: x*y, n=2)
    0.25
    >>> integral([0, 0], [1, lambda x: x], lambda x, y: x*y, n=2)
    0.125

    The distance after 3 s with a growing speed:

    >>> integral(0, Quantity("3 s"), lambda t: Quantity("9.8 m/s^2")*t)
    Quantity('44.1 m')

    Without limits:

    >>> integral(lambda x: x*cos(x))
    lambda x: x*sin(x) + cos(x)
    """
    if upper is None and f is None and callable(lower) and not isinstance(lower, Num):
        from .antiderivatives import antiderivative
        return antiderivative(lower)
    if not callable(f):
        raise TypeError("f must be a function, like integral(0, 1, sin)")
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a whole number, 1 or more")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")

    def limits(given, name):
        if isinstance(given, (list, tuple)):
            if len(given) != n:
                raise ValueError(f"{name} has {len(given)} limits, "
                                 f"but there are {n} integrals")
            return list(given)
        return [given] * n

    lows, highs = limits(lower, "lower"), limits(upper, "upper")
    for name, first in (("lower", lows[0]), ("upper", highs[0])):
        if callable(first) and not isinstance(first, Num):
            raise ValueError(f"the outermost {name} limit must be a number")
    if not any(isinstance(limit, _WithUnits) for limit in lows + highs):
        moved = _with_slopes(lows, highs, f, n, precision)
        if moved is not None:
            return moved
        try:
            return _plain_integral(lower, upper, f, n, precision)
        except _NeedsUnits:                # f gives a number with a unit, or a limit has one
            pass
    from .with_units import _integral_with_units
    return _integral_with_units(lows, highs, f, n, precision, _plain_integral)


def _with_slopes(lows, highs, f, n, precision):
    """The integral if a limit is a number that carries a slope, or if f has such numbers in it. Otherwise None."""
    tag = _outer_tag(lows + highs)
    (a, b), (da, db) = ([lows[0], highs[0]], (0, 0)) if tag is None else _apart([lows[0], highs[0]], tag)
    point = []
    for low, high in zip(lows, highs):
        try:
            low, high = [_primal(v(*point)) if callable(v) and not isinstance(v, Num) else _primal(v) for v in (low, high)]
            point.append(_between(low, high))
        except (TypeError, ValueError, ArithmeticError):
            return None
    sample = _sampled(f, *point)
    if tag is None or isinstance(sample, _Dual) and sample.tag > tag:
        return _linear_in_f(lambda g: integral(lows if n > 1 else a, highs if n > 1 else b, g, n, precision), f, sample)
    if n > 1:
        raise TypeError("inside derivative(), only the limits of single integrals can move. Write the others inside each other")
    (value,), (inside,) = _apart([integral(a, b, f, 1, precision)], tag)
    ends = [_times(_apart([f(x)], tag)[0][0], dx) for x, dx in ((b, db), (a, da))]           # f(b) db - f(a) da
    return _dual(tag, value, _plus(inside, _plus(ends[0], -ends[1])))


def _between(a, b):
    """A number between two limits, which can be infinite."""
    from .series import _infinite
    if _infinite(a) or _infinite(b):
        return Num("0.7") if _infinite(a) and _infinite(b) else Num(b) - Num("0.7") if _infinite(a) else Num(a) + Num("0.7")
    return Num(a) + (Num(b) - Num(a)) * Num("0.4137")


def _plain_integral(lower, upper, f, n, precision, asked=None):
    """integral() for plain numbers. Raises _NeedsUnits if one has a unit. asked is the precision to
    name in errors, if that is another one."""
    from .series import _Infinity
    from .to_infinity import _as_infinity, _integrate_to_infinity, _one_integral
    if n == 1:
        try:
            middle = (Num(lower) + Num(upper)) / 2
        except (TypeError, ValueError):
            middle = None
        vector = _vector_function_of(f, middle)
        if vector is not None:             # a vector function: part by part
            return vector.integral(lower, upper, precision)
    lows, highs = [list(x) if isinstance(x, (list, tuple)) else [x] * n for x in (lower, upper)]

    def limit(given, outside):
        value = given(*outside) if callable(given) else given
        return _as_infinity(value) or Num(value)

    def inside(level, outside):
        """The integrals from `level` inward, with the outer variables fixed."""
        if level == n:
            return f(*outside)
        digits = precision + 3 * (level + 1)      # inner ones need more digits
        a, b = limit(lows[level], outside), limit(highs[level], outside)
        if level == n - 1 and isinstance(fast, _Compiled):
            g = _Inner(fast, outside)
        else:
            def g(x):
                return inside(level + 1, outside + [x])
        if isinstance(a, _Infinity) or isinstance(b, _Infinity):
            if n == 1:
                return _one_integral(g, a, b, precision), None
            value, size = _integrate_to_infinity(g, a, b, digits, careful=False)
        else:
            value, size = _integrate_1d(g, a, b, digits)
        return value if level else (value, size)

    wanted_before = _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, precision + 3 * n + 5)   # digits asked of solutions inside
    old = Num.precision
    Num.precision = precision + 3 * n + 10            # extra digits while working
    try:
        fast = _compiled(f, n)
        value, size = inside(0, [])
        if size is None:                              # already rounded
            size = abs(value)
    except (_NoConvergence, ZeroDivisionError):
        if any(_as_infinity(x) for x in lows + highs):
            raise ArithmeticError(
                f"couldn't get the integral to {asked or precision} digits. It may be infinite or have no "
                f"limit. If f jumps, has a corner or blows up somewhere, or has a narrow peak far "
                f"out, split the integral there: integral(0, a, f) + integral(a, inf, f).") from None
        raise ArithmeticError(
            f"couldn't get the integral to {asked or precision} digits: the function may "
            f"jump, have a sharp corner, or blow up between the limits. If it "
            f"jumps or has a corner, split the integral at that point.") from None
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return _round_to(value, size, precision)
