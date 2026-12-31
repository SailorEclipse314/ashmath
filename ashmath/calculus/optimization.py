"""The lowest and highest points of functions."""

from collections import namedtuple

from ..core.state import _wanted
from ..core.num import Num
from ..core.dual import _Dual, _primal
from ..core.flows import _depth, _newest, _plain, _rounded_slopes, _sampled
from ..core.expressions import _CantWrite, Expr, _arity, _as_expr, _diff
from ..core.precision import _round_to
from ..core.compiled import _compiled
from ..core.vector import Vector, _is_function
from ..core.matrix import Matrix, solve
from .derivatives import _partial_once
from .roots import find_root
from .series import _infinite

__all__ = ["minimize", "maximize"]


# ---------------------------------------------------------------------------
# Minimum and maximum
#
# maximize(f) is minimize(-f), so everything below looks for a lowest point.
#
# Near a lowest point f is flat: moving x by 10**-25 changes f by only about
# 10**-50. So comparing values of f can't give all the digits of x. Comparing
# is used to get close, and then the point is where the slope is 0, found
# from the exact derivatives. For one variable that is find_root(f', x).
#
# If f has a corner at its lowest point, like abs(x), the slope is never 0
# there. Then, for one variable, comparing goes on to the end, with four
# times the digits to make up for the flatness.
# ---------------------------------------------------------------------------

Extremum = namedtuple("Extremum", ["x", "value"])
Extremum.__doc__ = "Where a function is lowest or highest (x), and its value there."

_LOW = 40                    # digits used while getting close
_SPOTS = 400                 # how many steps an interval is searched in
_DIPS = 12                   # how many of the dips seen there are looked into


def minimize(f, start, precision=None, zero=None, nonnegative=None):
    """Find where a function is lowest, and its value there.

    Parameters
    ----------
    f : function
        A function of one or more variables.
    start : number, (a, b) or list
        Where to look. A number goes downhill from there to the bottom of a dip, which may not be the
        lowest point of all. (a, b) looks for the lowest point in this interval, ends included. For
        several variables, give a list with a guess for each, and f must be smooth.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.
    zero : function or list of functions, optional
        A constraint: what must be 0. It takes the same variables as f and returns a number or a list.
    nonnegative : function or list of functions, optional
        A constraint: what must be 0 or more, in the same way.

    Returns
    -------
    Extremum
        x, a Num or a Vector, and value, which is f(x). You can write x, value = minimize(...).

    Raises
    ------
    ArithmeticError
        If f has no lowest point there, or it can't be found.
    ValueError
        If start doesn't fit f, or f has no real value there.

    See Also
    --------
    maximize : The highest point.
    proven_minimum : The lowest of all in an interval, with proof.
    find_root : Where a function is 0.
    extremal : The function that makes an integral smallest.

    Notes
    -----
    For an interval it looks at 401 evenly spaced spots first, so it can miss a dip that is narrower
    than the gaps between them.

    With constraints, start is a guess (it doesn't have to obey them), and f and they must be smooth.
    It finds a lowest point near there, which may not be the lowest of all.

    Examples
    --------
    >>> minimize(lambda x: x**2 - 4*x, 1)
    Extremum(x=2, value=-4)
    >>> minimize(lambda x, y: (x - 1)**2 + (y + 2)**2, [0, 0])
    Extremum(x=Vector(1, -2), value=0)
    >>> x, value = minimize(lambda x: x**3 - 3*x, (0, 3))
    >>> x
    1

    The point on the line x + y = 1 closest to 0:

    >>> minimize(lambda x, y: x**2 + y**2, [1, 1], zero=lambda x, y: x + y - 1)
    Extremum(x=Vector(0.5, 0.5), value=0.5)

    The lowest y - x where x is at most 3 and y at least 1:

    >>> minimize(lambda x, y: y - x, [0, 0], nonnegative=lambda x, y: [3 - x, y - 1])
    Extremum(x=Vector(3, 1), value=-2)
    """
    return _optimize(f, start, precision, "minimize", zero, nonnegative)


def maximize(f, start, precision=None, zero=None, nonnegative=None):
    """Find where a function is highest, and its value there.

    Parameters
    ----------
    f : function
        A function of one or more variables.
    start : number, (a, b) or list
        A guess, an interval, or a list with a guess for each variable, as in minimize.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.
    zero, nonnegative : function or list of functions, optional
        Constraints, as in minimize.

    Returns
    -------
    Extremum
        x, a Num or a Vector, and value, which is f(x).

    Raises
    ------
    ArithmeticError
        If f has no highest point there, or it can't be found.
    ValueError
        If start doesn't fit f, or f has no real value there.

    See Also
    --------
    minimize : The lowest point, with more about start and the constraints.
    proven_maximum : The highest of all in an interval, with proof.

    Examples
    --------
    >>> maximize(lambda x: x*(6 - x), 1)
    Extremum(x=3, value=9)
    >>> maximize(sin, (0, 3)).value
    1

    The biggest box with a surface of 6 is a cube:

    >>> maximize(lambda x, y, z: x*y*z, [1, 1, 2], zero=lambda x, y, z: x*y + y*z + x*z - 3)
    Extremum(x=Vector(1, 1, 1), value=1)
    """
    return _optimize(f, start, precision, "maximize", zero, nonnegative)


def _optimize(f, start, precision, name, zero=None, nonnegative=None):
    if not _is_function(f):
        raise TypeError(f"f must be a function, like {name}(cos, 1)")
    p = Num.precision if precision is None else precision
    if not isinstance(p, int) or isinstance(p, bool) or p < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    several = isinstance(start, (list, tuple, Vector))
    interval = several and not isinstance(start, Vector) and _arity(f) == 1
    rules = zero is not None or nonnegative is not None
    if interval and rules:
        if len(start) != 1:
            raise ValueError("with constraints, start must be a guess, not an interval")
        interval = False
    if interval and len(start) != 2:
        raise ValueError("an interval needs two ends, like (1, 2)")
    if several and not interval and _arity(f) not in (0, len(start)):   # 0: lambda *x
        raise ValueError(f"f has {_arity(f)} variables, but start has {len(start)} numbers")
    if not several and _arity(f) > 1 and not getattr(f, "__defaults__", None) \
            and not hasattr(f, "__self__"):
        raise ValueError(f"f has {_arity(f)} variables, so start needs a guess for each, "
                         f"like [{', '.join('1' * _arity(f))}]")
    numbers = list(start) if several else [start]
    if any(_infinite(x) for x in numbers):
        raise ValueError("start can't be infinite")
    numbers = [Num(_primal(x)) for x in numbers]
    sample = _sampled(f, numbers[0] + (numbers[1] - numbers[0]) * Num("0.4137")) if interval else _sampled(f, *numbers, near=True)
    if isinstance(sample, Expr):
        raise _CantWrite(f"{name} can't be part of a formula")
    limits = [g for rule in (zero, nonnegative) if rule is not None for g in (rule if isinstance(rule, (list, tuple)) else [rule]) if callable(g)]
    try:
        slopes = [sample] + [_sampled(g, *numbers, near=True) for g in limits]
    except TypeError:                                    # a rule with another number of variables, which is found below
        slopes = [sample]
    if limits and any(_newest(y) is not None for y in slopes if y is not None):
        raise TypeError(f"{name} with constraints doesn't work inside derivative()")
    if isinstance(sample, _Dual):
        found = _optimize(_plain(f, sample.tag), numbers if several else numbers[0], p, name)
        return _with_slopes(f, found.x, _depth([sample]))
    if not all(x.is_real() for x in numbers):
        raise ValueError("start must be real")

    sign = 1 if name == "minimize" else -1
    g = f if sign == 1 else lambda *x: -f(*x)
    wanted_before, old = _wanted[0], Num.precision
    _wanted[0] = max(_wanted[0] or 0, p + 5)   # digits asked of solutions inside
    try:
        if rules:
            from .constraints import _constrained
            x, value = _constrained(g, numbers, p, zero, nonnegative)
            if not several:
                x = x[0]
        elif interval:
            x, value = _in_interval(g, *numbers, p)
        elif several:
            x, value = _several_variables(g, numbers, p)
        else:
            x, value = _from_guess(g, numbers[0], p)
    except _Problem as problem:
        low = "lowest" if sign == 1 else "highest"
        raise ArithmeticError(f"couldn't find a {low} point: " + str(problem).format(
            low=low, lower="lower" if sign == 1 else "higher")) from None
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return Extremum(x, sign * value)


def _with_slopes(f, x, depth):
    """The Extremum of f at x, when f has numbers in it that carry slopes. A step of Newton's method for the slope of f gives x the right ones. At the end of
    an interval f isn't flat, and x stays there."""
    point, old = list(x) if isinstance(x, Vector) else [x], Num.precision
    slopes = [_partial_once(f, k) for k in range(len(point))]
    Num.precision = old + 10
    try:
        if len(point) > 1 or abs(_primal(slopes[0](*point))) < Num(10) ** -(old // 3):
            for _ in range(depth):
                bends = Matrix([[_partial_once(s, k)(*point) for k in range(len(point))] for s in slopes])
                point = [a - b for a, b in zip(point, solve(bends, Vector([s(*point) for s in slopes])))]
        value = f(*point)
    except ZeroDivisionError:
        raise ZeroDivisionError("f is too flat at its lowest or highest point, so that has no derivative") from None
    finally:
        Num.precision = old
    point = [_rounded_slopes(v) for v in point]
    return Extremum(Vector(point) if isinstance(x, Vector) else point[0], _rounded_slopes(value))


class _Problem(Exception):
    """Why there's no answer. {low} and {lower} stand for the right word."""


def _value(f, *x):
    """f there, or None if it has no real value."""
    try:
        y = Num(f(*x))
    except (ArithmeticError, ValueError):
        return None
    return y.real if y.is_real() else None


def _lower(u, v):
    """Is the value u lower than v? None (no value) counts as higher than all."""
    return u is not None and (v is None or u < v)


def _slope(f, k):
    """The slope of f by variable k. It also works on the symbols that
    _compiled uses, so it can run in C++."""
    by_number = _partial_once(f, k)

    def slope(*x):
        if any(isinstance(v, Expr) for v in x):
            return _diff(_as_expr(f(*x)), {}, k)
        return by_number(*x)
    return slope


# ---------------------------------------------------------------------------
# One variable
# ---------------------------------------------------------------------------

def _from_guess(f, x, p):
    """The lowest point downhill from x."""
    Num.precision = _LOW
    g = _compiled(f, 1)
    fx = _value(g, x)
    if fx is None:
        raise ValueError(f"f has no real value at the starting point {x}")
    step = max(abs(x), Num(1)) / 20
    left, right = _value(g, x - step), _value(g, x + step)
    if not _lower(left, fx) and not _lower(right, fx):
        return _finish(f, x - step, x, x + step, p)
    if _lower(left, right):
        step, fm = -step, left
    else:
        fm = right
    # walk downhill with growing steps until f goes up again
    a, m, far = x, x + step, Num(10) ** 30 * (1 + abs(x))
    level = 0                          # steps in a row that didn't change f
    while True:
        step *= Num("1.6")
        b = m + step
        if abs(b) > far or level == 10:
            raise _Problem("f never goes back up in the direction that gets {lower}")
        fb = _value(g, b)
        if fb is None or fb > fm:
            return _finish(f, min(a, b), m, max(a, b), p)
        if fb < fm:
            a, level = m, 0
        else:
            level += 1
        m, fm = b, fb


def _in_interval(f, a, b, p):
    """The lowest point from a to b."""
    Num.precision = max(_LOW, p)
    g = _compiled(f, 1)
    a, b = min(a, b), max(a, b)
    spots = [a + (b - a) * k / _SPOTS for k in range(_SPOTS)] + [b]
    Num.precision = _LOW
    values = [_value(g, x) for x in spots]
    if all(v is None for v in values):
        raise ValueError("f has no real values in this interval")

    dips = []                          # [lowest value, left, lowest spot, right, height]
    for i, v in enumerate(values):
        l, r = max(i - 1, 0), min(i + 1, _SPOTS)
        if v is not None and not _lower(values[l], v) and not _lower(values[r], v):
            rises = [values[j] - v for j in (l, r) if j != i and values[j] is not None]
            dips.append([v, spots[l], spots[i], spots[r], max(rises, default=Num(0))])
    dips = sorted(dips, key=lambda dip: dip[0])[:_DIPS]
    # Go down into each dip. Those that may still be the lowest are then
    # compared more closely, and if they're the same, the first one is taken.
    for digits, closeness in ((_LOW, 5), (_LOW + 30, 30)):
        Num.precision = digits
        for dip in dips:
            _, l, m, r, _ = dip
            _, m, fm, _ = _narrow(g, l, m, r, (r - l) * Num(10) ** -closeness)
            dip[0], dip[2] = fm, m
        best = min(dip[0] for dip in dips)
        dips = [dip for dip in dips
                if dip[0] - best <= dip[4] * Num(10) ** -(closeness - 2)]
        if len(dips) == 1:
            break
    value, l, m, r, _ = min(dips, key=lambda dip: dip[2])
    for end in (a, b):                 # is it an end of the interval?
        if end in (l, r):
            at_end = _value(g, end)
            if at_end is not None and at_end <= value:
                Num.precision = 2 * p + 20
                return _rounded(end, _value(f, end), p)
    return _finish(f, l, m, r, p, (a, b))


def _narrow(f, a, m, b, width):
    """Narrow a..b down to this width around a lowest point, by comparing
    values. m is the lowest spot known. Returns the new a, m, f(m), b."""
    fm = _value(f, m)
    part = Num("0.381966")             # the golden section, the best place to look
    while b - a > width:
        u = m + part * (b - m) if b - m >= m - a else m - part * (m - a)
        fu = _value(f, u)
        if _lower(fu, fm):
            if u > m:
                a = m
            else:
                b = m
            m, fm = u, fu
        elif u > m:
            b = u
        else:
            a = u
    return a, m, fm, b


def _finish(f, a, m, b, p, ends=()):
    """All the digits of the lowest point in a..b, where m is the lowest spot
    known. ends are the ends of the interval f was given on, if any."""
    Num.precision = _LOW
    g = _compiled(f, 1)
    fm = _value(g, m)
    rises = [v - fm for v in (_value(g, a), _value(g, b)) if v is not None and v > fm]
    height = min(rises, default=Num(0))        # how deep the dip is
    size = max(abs(a), abs(b))
    width = b - a
    x = _where_flat(f, g, a, m, b, p)
    if x is None:
        x = _by_comparing(g, a, m, b, height, p)
        for end in ends:
            if abs(x - end) <= width * Num(10) ** -p and _value(g, end) is None:
                raise _Problem(f"f keeps getting {{lower}} on the way to {end}, "
                               f"and it has no value there")
    Num.precision = 2 * p + 20
    noise = height * Num(10) ** -(2 * p)
    for end in ends:                           # past the end, by rounding only
        if (x < end) == (end == ends[0]) and x != end:
            x = end
    value = _value(g, x)
    if abs(x) <= size * Num(10) ** -(p + 5):   # it may be 0 itself
        at_zero = _value(g, Num(0))
        if at_zero is None:
            raise _Problem("it's at 0, or right next to it, and f has no value at 0")
        if value is None or at_zero <= value + noise / 10 ** 15:
            x, value = Num(0), at_zero
    if value is None:
        raise _Problem(f"f has no real value at {_round_to(x, abs(x), min(p, 15))}")
    if abs(value) <= noise:
        value = Num(0)                         # that's just rounding
    return _rounded(x, value, p)


def _rounded(x, value, p):
    return _round_to(x, abs(x), p), _round_to(value, abs(value), p)


def _where_flat(f, g, a, m, b, p):
    """The lowest point as the place where the slope is 0, or None."""
    width = (b - a) * Num(10) ** -6
    _, near, _, _ = _narrow(g, a, m, b, width)
    try:
        x = find_root(_slope(f, 0), near, precision=p + 10)
    except (ArithmeticError, ValueError, TypeError, AttributeError):
        return None                    # the last two: f only works on plain numbers
    if not x.is_real() or abs(x - near) > 100 * width:
        return None
    Num.precision = p + 20
    value, before = _value(g, x), _value(g, near)
    if value is None or value - before > abs(before) * Num(10) ** -(p + 10):
        return None
    return x


def _by_comparing(f, a, m, b, height, p):
    """The lowest point from values of f alone, for when it has no slope there."""
    Num.precision = 4 * p + 20
    low, high = a, b
    size = max(abs(m), b - a)
    a, m, halfway, b = _narrow(f, a, m, b, size * Num(10) ** -p)
    a, m, value, b = _narrow(f, a, m, b, size * Num(10) ** -(2 * p + 5))
    if halfway - value > height / 1000 and halfway - value > abs(value) * Num(10) ** -p:
        raise _Problem(f"f keeps getting {{lower}} without end near "
                       f"{_round_to(m, abs(m), min(p, 15))}")
    # f must go up on both sides, or its last digits are only noise. If it's
    # level for a short way first, it was rounded. (A long way is fine: then
    # every point there is a lowest one.)
    for side in (1, -1):
        previous, level = value, False
        for digits in range(p, 3, -1):
            x = m + side * size * Num(10) ** -digits
            if not low <= x <= high:
                break
            v = _value(f, x)
            if v is None:
                break
            level = level or v == value
            if v < previous or level and v > value:
                raise _Problem(f"it's near {_round_to(m, abs(m), max(p // 3, 1))}, but f "
                               f"isn't accurate enough for {p} digits. Try a lower precision=")
            previous = v
    return m


# ---------------------------------------------------------------------------
# Several variables: Newton's method
#
# With g the slopes and H the matrix of second derivatives, the bottom of the
# bowl that fits f best at x is at x + d, where H d = -g. If H isn't
# bowl-shaped, something is added to its diagonal until it is, which turns d
# towards the steepest way down. Every step must make f lower, so it can't
# end up on a hilltop or, except by bad luck, on a saddle: there H shows
# which way still goes down.
# ---------------------------------------------------------------------------

def _several_variables(f, x, p):
    n = len(x)
    Num.precision = _LOW
    g = _compiled(f, n)
    if _value(g, *x) is None:
        raise ValueError(f"f has no real value at the starting point {Vector(x)}")
    slopes = [_slope(f, j) for j in range(n)]
    bends = [[_compiled(_slope(slopes[j], k), n) for k in range(j + 1)] for j in range(n)]
    slopes = [_compiled(s, n) for s in slopes]
    start_size = max([abs(c) for c in x if c], default=Num(1))
    bowl = _Bowl(g, slopes, bends, start_size)
    for _ in range(50):
        x = bowl.descend(x, Num(10) ** -12)
        lower = bowl.look_around(x)
        if lower is None:
            break
        x = lower
    else:
        raise _Problem("it didn't settle anywhere from this starting point")

    # all the digits, and then again with more until two answers agree
    wp = 2 * p + 20
    Num.precision = wp
    x = bowl.descend(x, Num(10) ** -(p + 8))
    while True:
        wp *= 2
        if wp > 40 * p + 400:
            raise _Problem("its digits won't settle")
        Num.precision = wp
        better = bowl.descend(x, Num(10) ** -(p + 8))
        gap = max(abs(u - v) for u, v in zip(x, better))
        x = better
        if gap <= bowl.size(x) * Num(10) ** -(p + 3):
            break
    value = _value(g, *x)
    height = max([abs(v - value) for v in bowl.values_around(x, bowl.size(x)) if v is not None],
                 default=Num(0))
    size = max(abs(c) for c in x)
    if size <= start_size * Num(10) ** -(p + 3):       # it may be 0 itself
        at_zero = _value(g, *[Num(0)] * n)
        if at_zero is not None and at_zero <= value + height * Num(10) ** -(2 * p):
            x, value = [Num(0)] * n, at_zero
    if value and abs(value) <= height * Num(10) ** -(2 * p):
        value = Num(0)                                 # that's just rounding
    return (Vector([_round_to(c, size, p) for c in x]),
            _round_to(value, abs(value), p))


class _Bowl:
    """f with its slopes and second derivatives, for going downhill."""

    def __init__(self, f, slopes, bends, start_size):
        self.f, self.slopes, self.bends = f, slopes, bends
        self.start_size = start_size

    def size(self, x):
        return max(self.start_size, max(abs(c) for c in x))

    def shape(self, x):
        """The slopes and second derivatives at x."""
        try:
            g = [Num(s(*x)).real for s in self.slopes]
            H = [[Num(s(*x)).real for s in row] for row in self.bends]
        except (ArithmeticError, ValueError, TypeError, AttributeError):
            where = Vector([_round_to(c, self.size(x), 10) for c in x])
            raise _Problem(f"f has no slope at {where}. With several variables, "
                           f"f must be smooth") from None
        return g, H

    def descend(self, x, goal):
        """Go down from x until the steps are smaller than goal (times the
        size of x)."""
        wp = Num.precision
        fx = _value(self.f, *x)
        previous = ratio = None
        for _ in range(1000):
            g, H = self.shape(x)
            if fx is None:
                raise _Problem("f has no real value along the way")
            if not any(g) and not any(c for row in H for c in row):
                return x                       # level in every direction
            size = self.size(x)
            if size > Num(10) ** 30 * self.start_size:
                raise _Problem("f keeps getting {lower} without end")
            biggest = max(abs(c) for row in H for c in row)
            d, down = _newton_step(H, g, Num(0), biggest * Num(10) ** -(wp - 10))
            shift = Num(0)
            step = d
            while step is None:                # not a bowl: make it one
                shift = shift * 100 if shift else \
                    biggest * Num(10) ** -(wp // 2) or max(abs(c) for c in g) / size or Num(1)
                step, _ = _newton_step(H, g, shift, Num(0))
            length = max(abs(c) for c in step)
            if down is not None:               # there is a way down that starts level
                if length <= size / 10 ** 6:
                    slope = sum((u * v for u, v in zip(g, down)), Num(0))
                    stretch = size / 10 / max(abs(c) for c in down)
                    step = [c * (-stretch if slope > 0 else stretch) for c in down]
            elif shift <= biggest / 10 ** 6 and (biggest or not length):
                if length <= goal * size:
                    return [u + v for u, v in zip(x, step)]
                if length <= size * Num(10) ** -(wp // 4):
                    # So close that f can't tell which is lower. Trust the slopes.
                    if previous is not None:
                        old_ratio, ratio = ratio, length / previous
                        if ratio >= 1:
                            raise _Problem("its digits won't settle")
                        if old_ratio is not None and ratio > Num("0.4") and \
                                abs(ratio - old_ratio) < Num("0.01"):
                            # Very flat, like x**4: each step covers the same
                            # part of what's left. So go all the way at once.
                            step = [c / (1 - ratio) for c in step]
                            length = ratio = None
                    previous = length
                    x = [u + v for u, v in zip(x, step)]
                    fx = _value(self.f, *x)
                    continue
            new = self.along(x, fx, step)
            if new is None:
                raise _Problem("it got stuck at "
                               f"{Vector([_round_to(c, size, 10) for c in x])}. f may have "
                               "a corner or an edge there")
            x, fx = new
        raise _Problem("it didn't settle anywhere from this starting point")

    def along(self, x, fx, step):
        """A lower point in the direction of step and its value, or None."""
        def at(t):
            new = [u + t * v for u, v in zip(x, step)]
            return new, _value(self.f, *new)
        t = Num(1)
        new, value = at(t)
        if _lower(value, fx):
            while True:                        # go further while that helps
                t *= 2
                further, v = at(t)
                if not _lower(v, value) or t > Num(10) ** 40:
                    return new, value
                new, value = further, v
        for _ in range(100):
            t /= 2
            new, value = at(t)
            if _lower(value, fx):
                return new, value
        return None

    def points_around(self, x, distance):
        """Points this far from x along each variable and each pair of them."""
        n = len(x)
        for i in range(n):
            for j in range(i, n):
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)) if j > i else ((1, 0), (-1, 0)):
                    new = list(x)
                    new[i] = new[i] + si * distance
                    if j > i:
                        new[j] = new[j] + sj * distance
                    yield new

    def values_around(self, x, distance):
        return [_value(self.f, *new) for new in self.points_around(x, distance)]

    def look_around(self, x):
        """A clearly lower point close to x, or None. x is level, but it may be
        a saddle that the second derivatives don't show, like x**3 at 0."""
        fx = _value(self.f, *x)
        distance = self.size(x) / 10 ** 4
        noise = max(abs(fx), Num(10) ** -20) * Num(10) ** -(_LOW - 8)
        for new in self.points_around(x, distance):
            v = _value(self.f, *new)
            if v is not None and v < fx - noise:
                return new
        return None


def _newton_step(H, g, shift, tiny):
    """Solve (H + shift) d = -g, where row j of H holds entries 0 to j.

    Returns (d, None) if H + shift is bowl-shaped, meaning that it curves up
    in every direction. If not, returns (None, a direction that curves down),
    or (None, None) if there it's level, to within tiny."""
    n = len(g)
    L, D = [], []                      # H + shift = L * D * transpose of L
    for j in range(n):
        row = []
        for k in range(j):
            row.append((H[j][k] - sum((row[i] * D[i] * L[k][i] for i in range(k)), Num(0))) / D[k])
        pivot = H[j][j] + shift - sum((row[i] * row[i] * D[i] for i in range(j)), Num(0))
        if pivot <= tiny:
            if pivot >= -tiny:
                return None, None
            down = [Num(0)] * n
            down[j] = Num(1)
            for k in range(j - 1, -1, -1):
                down[k] = -row[k] - sum((L[i][k] * down[i] for i in range(k + 1, j)), Num(0))
            return None, down
        L.append(row)
        D.append(pivot)
    y = []
    for j in range(n):
        y.append(-g[j] - sum((L[j][k] * y[k] for k in range(j)), Num(0)))
    d = [Num(0)] * n
    for j in range(n - 1, -1, -1):
        d[j] = y[j] / D[j] - sum((L[i][j] * d[i] for i in range(j + 1, n)), Num(0))
    return d, None
