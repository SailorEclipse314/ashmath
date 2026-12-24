"""Roots, integrals and lowest points that are proven, using intervals."""

import heapq
from collections import deque, namedtuple

from ..core.state import _proving
from ..core.arithmetic import ZERO, _round
from ..core.num import Num
from ..core.interval import DOWN, UP, Interval
from ..core.taylor import _is_none, _Taylor
from ..core.vector import _is_function

__all__ = ["proven_roots", "proven_integral", "proven_minimum", "proven_maximum"]


# ---------------------------------------------------------------------------
# Calling f with a whole interval of numbers at once
# ---------------------------------------------------------------------------

class _Unknown(Exception):
    """f, or a derivative asked for, may not exist everywhere in an interval."""


def _series(f, x, order):
    """Intervals that hold f, f', f''/2, ... up to this order, for all of x."""
    start = _Taylor([x, Interval(1)][:order + 1] + [0] * (order - 1))
    _proving[0] += 1
    try:
        y = f(start)
        if not isinstance(y, _Taylor):
            y = start._other(Interval(y))             # a constant
    except (ArithmeticError, ValueError) as problem:
        raise _Unknown(str(problem)) from None
    except (TypeError, AttributeError) as problem:
        why = "" if "_Taylor" in str(problem) else f" ({problem})"
        raise TypeError("proofs need a function made of +, -, *, /, ** and abs, and functions "
                        "such as sqrt, exp, sin, gamma and zeta, with real values. What "
                        f"derivative() returns doesn't work here{why}") from problem
    finally:
        _proving[0] -= 1
    return [Interval(0) if _is_none(c) else c for c in y.c]


def _middle(a, b):
    return Interval(a, b).midpoint


def _outwards(x, p, *limits):
    """x with its ends rounded outwards to p digits, but within the limits."""
    low, high = x._ends
    return Interval._make((_round(low, p, DOWN), _round(high, p, UP))) & Interval(*limits)


def _tiny(low, high, digits, p):
    """How wide a piece may be when it isn't worth cutting any more."""
    return max((high - low) * Num(10) ** -digits,
               max(abs(low), abs(high)) * Num(10) ** -(p + 6))


def _joined(pieces):
    """The same numbers as in these intervals, with those that touch put together."""
    result = []
    for x in sorted(pieces, key=lambda x: (x.lower, x.upper)):
        if result and x.lower <= result[-1].upper:
            result[-1] = result[-1] | x
        else:
            result.append(x)
    return result


def _checked(f, lower, upper, precision, name):
    """The two ends as Intervals, and the precision."""
    if not _is_function(f):
        raise TypeError(f"f must be a function, like {name}")
    p = Num.precision if precision is None else precision
    if not isinstance(p, int) or isinstance(p, bool) or p < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    return Interval(lower), Interval(upper), p


def _range(lower, upper):
    if lower.lower > upper.upper:
        raise ValueError("the lower end is above the upper end")
    return lower.lower, upper.upper


# ---------------------------------------------------------------------------
# Roots
#
# The interval is cut into pieces until each is settled:
#   * f(X) doesn't hold 0: there is no root in X.
#   * f'(X) doesn't hold 0: f only goes up or only goes down in X. So there is
#     one root if f has different signs at the ends, and otherwise none.
# At a double root, like that of (x - 1)**2, neither ever happens. The pieces
# there are given up on when they are tiny.
# ---------------------------------------------------------------------------

ProvenRoots = namedtuple("ProvenRoots", ["proven", "possible"])
ProvenRoots.__doc__ = """proven: intervals that each hold exactly one root.
possible: intervals that hold all other roots, if there are any."""

_PIECES = 4000               # how many pieces to look at before giving up
_CUTS = 500                  # and how many more to see where the lowest points are


def proven_roots(f, lower, upper, precision=None):
    """Find all the roots of a function in an interval, with proof.

    Parameters
    ----------
    f : function
        A function of one variable.
    lower, upper : number
        The ends of the interval.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    ProvenRoots
        Two lists of intervals. Each in proven holds exactly one root. Any other roots are in possible:
        each of those may hold no root, one or several.

    Raises
    ------
    TypeError
        If f isn't a function that the proofs can follow.
    ValueError
        If lower is above upper, or precision isn't a whole number of 1 or more.

    See Also
    --------
    find_root : One root, without proof.
    proven_zeros : Complex zeros.
    polyroots : All roots of a polynomial.

    Notes
    -----
    If possible is empty, proven has all the roots there are. Double roots, where f touches 0 without
    crossing it, are always in possible, and so are places where f may be infinite or have no value.

    f can use ``+ - * / **``, abs, sqrt, exp, sin and so on, pi() and e(), if statements, and with the C++
    core many special functions such as gamma, zeta, erf and besselj. A constant counts as exactly the
    number it is, so write Interval(1)/3 or x/3 rather than Num(1)/3, which is rounded.

    Examples
    --------
    >>> proven_roots(lambda x: x**2 - 4, -5, 5)
    ProvenRoots(proven=[Interval('-2'), Interval('2')], possible=[])
    >>> proven_roots(lambda x: exp(x) - 3*x, 0, 2, precision=10).proven
    [Interval('0.6190612867', '0.6190612868'), Interval('1.512134551', '1.512134552')]
    """
    lower, upper, p = _checked(f, lower, upper, precision, "proven_roots(sin, 1, 9)")
    low, high = _range(lower, upper)
    old = Num.precision
    try:
        return _Roots(f, low, high, p).find()
    finally:
        Num.precision = old


class _Roots:
    def __init__(self, f, low, high, p):
        self.f, self.low, self.high, self.p = f, low, high, p
        self.wp = p + 10
        self.signs = {}
        self.proven, self.possible = [], []

    def find(self):
        Num.precision = self.wp
        queue, looked_at = deque([(self.low, self.high)]), 0
        tiny = _tiny(self.low, self.high, min(12, self.p), self.p)
        while queue and looked_at < _PIECES:
            looked_at += 1
            a, b = queue.popleft()
            if a == b:
                self.at_a_point(a)
                continue
            value, slope = self.look(a, b)
            if value is not None and 0 not in value:
                continue
            if slope is not None and 0 not in slope:
                self.one_way(a, b)
            elif b - a <= tiny:
                self.possible.append(Interval(a, b))
            else:
                middle = self.cut(a, b)
                queue += [(a, middle), (middle, b)]
        self.possible += [Interval(a, b) for a, b in queue]
        points = {x._ends: x for x in self.proven}         # one at a cut is found twice
        proven = sorted(points.values(), key=lambda x: x.lower)
        return ProvenRoots(proven, _joined(
            _outwards(x, min(15, self.p), self.low, self.high) for x in self.possible))

    def look(self, a, b):
        """Intervals for f and f' from a to b, or None where there is none."""
        x = Interval(a, b)
        try:
            value, slope = _series(self.f, x, 1)
        except _Unknown:
            try:
                return _series(self.f, x, 0)[0], None
            except _Unknown:
                return None, None
        m = x.midpoint                                     # f(x) = f(m) + f'(..)*(x - m)
        return value & (_series(self.f, Interval(m), 0)[0] + slope * (x - m)), slope

    def sign(self, x):
        """The sign of f(x), or None if it isn't clear."""
        key = x._re
        if key not in self.signs:
            self.signs[key] = None
            for digits in (self.wp, 2 * self.wp, 4 * self.wp):
                Num.precision = digits
                try:
                    y = _series(self.f, Interval(x), 0)[0]
                except _Unknown:
                    break
                if 0 not in y or y == 0:
                    self.signs[key] = 0 if y == 0 else 1 if y.lower > 0 else -1
                    break
            Num.precision = self.wp
        return self.signs[key]

    def at_a_point(self, x):
        sign = self.sign(x)
        if sign == 0:
            self.proven.append(Interval(x))
        elif sign is None:
            self.possible.append(Interval(x))

    def cut(self, a, b):
        """A place near the middle to cut, if possible not at a root."""
        places = [a + (b - a) * Num(part) for part in ("0.4871", "0.5239", "0.4417", "0.5683")]
        for x in places:
            if self.sign(x):
                return x
        return places[0]

    def one_way(self, a, b):
        """Settle a piece where f only goes up or only goes down."""
        ends = [a, b]
        for i, inwards in ((0, 1), (1, -1)):
            if self.sign(ends[i]) is None:                 # leave out a sliver at that end
                for digits in range(self.p, 0, -3):
                    x = ends[i] + inwards * (b - a) * Num(10) ** -digits
                    if self.sign(x):
                        self.possible.append(Interval(min(x, ends[i]), max(x, ends[i])))
                        ends[i] = x
                        break
                else:
                    self.possible.append(Interval(a, b))
                    return
        a, b = ends
        at_a, at_b = self.sign(a), self.sign(b)
        for x, sign in ((a, at_a), (b, at_b)):
            if sign == 0:
                self.proven.append(Interval(x))
        if at_a * at_b < 0:
            self.proven.append(self.narrowed(a, b))

    def narrowed(self, a, b):
        """The one root in a..b, by Newton's method for intervals: with m in X,
        the root is in m - f(m)/f'(X)."""
        x = Interval(a, b)
        smallest = (self.high - self.low) * Num(10) ** (-2 * self.p)
        while x.width > max(abs(x).upper * Num(10) ** -(self.p + 3), smallest):
            m = x.midpoint
            sign = self.sign(m)
            if sign == 0:
                return Interval(m)
            slope = _series(self.f, x, 1)[1]
            new = x
            if 0 not in slope:         # always so, except where bounds are rough
                new = x & (m - _series(self.f, Interval(m), 0)[0] / slope)
            if new.width * 2 > x.width:
                if sign is None:
                    x = new
                    break
                half = Interval(x.lower, m) if sign != self.sign(a) else Interval(m, x.upper)
                new = new & half
            x = new
        for simple in (Num(0), Num._make((_round(x.midpoint._re, self.p // 2 + 1), ZERO))):
            if simple in x and self.sign(simple) == 0:     # it's exactly this number
                return Interval(simple)
        return _outwards(x, self.p, a, b)


# ---------------------------------------------------------------------------
# Integrals
#
# On a piece with middle m, f(x) = c0 + c1*(x-m) + ... + c*(x-m)**n. The first
# n coefficients are those at m. The last one is different for every x, but
# always in the interval that the Taylor series on the whole piece gives. Each
# term is easy to integrate. Where the series doesn't exist, as at a corner,
# the integral is in f(X) times the width.
# ---------------------------------------------------------------------------

def proven_integral(lower, upper, f, precision=None):
    """The integral of a function, as an interval that is sure to hold it.

    Parameters
    ----------
    lower, upper : number
        The ends of the interval.
    f : function
        A function of one variable. It must have a value everywhere from lower to upper.
    precision : int, optional
        How many digits to aim for, 15 if left out.

    Returns
    -------
    Interval
        It holds the integral. If that many digits take too long, it is wider, but still right.

    Raises
    ------
    TypeError
        If f isn't a function that the proofs can follow.
    ValueError
        If lower is above upper, or precision isn't a whole number of 1 or more.

    See Also
    --------
    integral : A number, without proof, also to infinity.
    proven_contour_integral : Along a path in the complex plane.

    Notes
    -----
    f can use the same things as in proven_roots. If it jumps, split the integral there.

    pi() is rounded, so use Interval.pi() to go up to the true pi.

    Examples
    --------
    >>> proven_integral(0, 1, lambda x: exp(-x**2))
    Interval('0.74682413281242702', '0.74682413281242703')
    >>> proven_integral(0, Interval.pi(), sin)
    Interval('1.9999999999999994', '2.0000000000000001')
    """
    lower, upper, p = _checked(f, lower, upper, 15 if precision is None else precision,
                               "proven_integral(0, 1, exp)")
    old = Num.precision
    Num.precision = max(p, old) + 10
    try:
        a, b = lower.midpoint, upper.midpoint
        total = _integrated(f, min(a, b), max(a, b), p)
        if a > b:
            total = -total
        for end, x, sign in ((lower, a, -1), (upper, b, 1)):
            if end.width:                              # the rest, between x and the true end
                try:
                    total += sign * (end - x) * _series(f, end, 0)[0]
                except _Unknown as problem:
                    raise _no_value(end, problem) from None
        digits = p + 2
    finally:
        Num.precision = old
    low, high = total._ends
    return Interval._make((_round(low, digits, DOWN), _round(high, digits, UP)))


def _no_value(x, problem):
    return ValueError(f"f may be infinite or have no value, or it may jump, near "
                      f"{x.midpoint:.6} ({problem})")


def _integrated(f, a, b, p):
    if a == b:
        return Interval(0)
    order = max(4, (p + 6) // 2 * 2)                   # even, so that (x-m)**order >= 0
    done, todo = [], [(a, b)]
    for _ in range(200):
        done += [(_piece(f, u, v, order), u, v) for u, v in todo]
        known = [x for x, _, _ in done if isinstance(x, Interval)]
        total = sum(known, Interval(0))
        size = sum((abs(x.midpoint) for x in known), Num(0))
        width = sum((x.width for x in known), Num(0))
        settled = len(known) == len(done)
        for x, u, v in done:
            if isinstance(x, _Unknown) and v - u < (b - a) * Num(10) ** -12:
                raise _no_value(Interval(u, v), x)
        if settled and width <= size * Num(10) ** -p or len(done) > _PIECES:
            break
        limit = width / (2 * len(done))
        todo, kept = [], []
        for item in done:
            x, u, v = item
            if isinstance(x, Interval) and x.width <= limit:
                kept.append(item)
            else:
                m = _middle(u, v)
                todo += [(u, m), (m, v)]
        if not todo:
            break
        done = kept
    else:
        done += [(_piece(f, u, v, order), u, v) for u, v in todo]
        total = sum((x for x, _, _ in done if isinstance(x, Interval)), Interval(0))
    for x, u, v in done:
        if isinstance(x, _Unknown):
            raise _no_value(Interval(u, v), x)
    return total


def _piece(f, a, b, order):
    """The integral from a to b, or an _Unknown if f(X) is one."""
    x = Interval(a, b)
    try:
        flat = _series(f, x, 0)[0] * (Interval(b) - a)
    except _Unknown as problem:
        return problem
    try:
        m = x.midpoint
        c = _series(f, Interval(m), order)
        c[order] = _series(f, x, order)[order]
    except _Unknown:
        return flat
    left, right, total = Interval(a) - m, Interval(b) - m, Interval(0)
    for k in range(order + 1):
        total += c[k] * (right ** (k + 1) - left ** (k + 1)) / (k + 1)
    return total & flat


# ---------------------------------------------------------------------------
# Lowest and highest points
#
# f at any point is an upper bound for the lowest value. The interval is cut
# into pieces, and those where f is above that bound everywhere are dropped.
# Where f' isn't 0, only an end of the piece can be lowest. Where f'' > 0,
# Newton's method for intervals closes in on the one place where f' is 0.
# ---------------------------------------------------------------------------

ProvenExtremum = namedtuple("ProvenExtremum", ["x", "value"])
ProvenExtremum.__doc__ = """x: intervals that hold every place where f is lowest (or highest).
value: an interval that holds the value there."""


def proven_minimum(f, lower, upper, precision=None):
    """Find the lowest value of a function in an interval, with proof.

    Parameters
    ----------
    f : function
        A function of one variable. It must have a value everywhere from lower to upper.
    lower, upper : number
        The ends of the interval.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    ProvenExtremum
        x, a list of intervals, and value, an interval that holds the lowest value. Every place where f
        is lowest is in one of the intervals of x.

    Raises
    ------
    TypeError
        If f isn't a function that the proofs can follow.
    ValueError
        If lower is above upper, or precision isn't a whole number of 1 or more.

    See Also
    --------
    proven_maximum : The highest value.
    minimize : Without proof, also for several variables.

    Notes
    -----
    This is the lowest of all, not only of the points nearby. If x has several intervals, f may be
    equally low in each, or so nearly that these digits can't tell. If the proof takes too long, the
    intervals are wider, but still right.

    f can use the same things as in proven_roots.

    Examples
    --------
    >>> proven_minimum(cos, 0, 10).value
    Interval('-1', '-0.99999999999999999999999999999999999999999999999999')
    >>> proven_minimum(lambda x: x**2 - 2*x, -2, 2, precision=10)
    ProvenExtremum(x=[Interval('1')], value=Interval('-1'))
    """
    return _extremum(f, lower, upper, precision, 1)


def proven_maximum(f, lower, upper, precision=None):
    """Find the highest value of a function in an interval, with proof.

    Parameters
    ----------
    f : function
        A function of one variable. It must have a value everywhere from lower to upper.
    lower, upper : number
        The ends of the interval.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    ProvenExtremum
        x, a list of intervals that hold every place where f is highest, and value, an interval that
        holds the highest value.

    Raises
    ------
    TypeError
        If f isn't a function that the proofs can follow.
    ValueError
        If lower is above upper, or precision isn't a whole number of 1 or more.

    See Also
    --------
    proven_minimum : The lowest value, with more about the answer.
    maximize : Without proof, also for several variables.

    Examples
    --------
    The biggest open box from a square of 10 by 10:

    >>> proven_maximum(lambda x: x*(10 - 2*x)**2, 0, 5, precision=10)
    ProvenExtremum(x=[Interval('1.666666666', '1.666666667')], value=Interval('74.07407407', '74.07407408'))
    """
    return _extremum(f, lower, upper, precision, -1)


def _extremum(f, lower, upper, precision, sign):
    lower, upper, p = _checked(f, lower, upper, precision, "proven_minimum(cos, 0, 4)")
    low, high = _range(lower, upper)
    old = Num.precision
    try:
        x, value = _Lowest(f if sign > 0 else lambda x: -f(x), low, high, p).find()
    finally:
        Num.precision = old
    return ProvenExtremum(x, value if sign > 0 else -value)


class _Lowest:
    def __init__(self, f, low, high, p):
        self.f, self.low, self.high, self.p = f, low, high, p
        self.best = None                  # the lowest value is at most this
        self.queue = []                   # (0 if f is unknown else 1, bound, count, a, b)
        self.count = 0
        self.points = set()
        self.why = ""                     # why f was unknown

    def find(self):
        Num.precision = self.p + 10
        self.tiny = _tiny(self.low, self.high, self.p, self.p)
        for end in (self.low, self.high):
            try:
                self.at(end)
            except _Unknown as problem:
                self.why = problem
        self.add(self.low, self.high)
        done = self.find_value() + self.queue
        for known, _, _, a, b in done:
            if not known:
                raise _no_value(Interval(a, b), self.why)
        done = self.find_places(done)
        value = Interval(min(bound for _, bound, _, _, _ in done), self.best)
        x = _joined(_outwards(Interval(a, b), self.p, self.low, self.high)
                    for _, _, _, a, b in done)
        low, high = value._ends
        return x, Interval._make((_round(low, self.p, DOWN), _round(high, self.p, UP)))

    def find_value(self):
        """Cut the piece with the lowest bound until the lowest value is known.
        Returns the finished pieces. The others stay in the queue."""
        done = []
        for _ in range(_PIECES):
            if not self.queue:
                break
            item = heapq.heappop(self.queue)
            known, bound, _, a, b = item
            small = b - a <= self.tiny
            if known and (small or bound >=
                          self.best - abs(self.best) * Num(10) ** -(self.p + 2)):
                done.append(item)
                if not small:
                    break                 # the others are no lower than this
            elif small:
                raise _no_value(Interval(a, b), self.why)
            else:
                self.cut(a, b)
        return done

    def find_places(self, pieces):
        """Cut the widest pieces some more, to see better where f is lowest."""
        for _ in range(_CUTS):
            pieces = [item for item in pieces if item[1] <= self.best]
            widest = max(pieces, key=lambda item: item[4] - item[3])
            _, _, _, a, b = widest
            if b - a <= self.tiny:
                break
            pieces.remove(widest)
            self.queue = []
            self.cut(a, b)
            pieces += self.queue
        return [item for item in pieces if item[1] <= self.best]

    def cut(self, a, b):
        m = _middle(a, b)
        self.add(a, m)
        self.add(m, b)

    def push(self, bound, a, b):
        if bound is not None and self.best is not None and bound > self.best:
            return
        self.count += 1
        heapq.heappush(self.queue, (int(bound is not None), Num(0) if bound is None else bound,
                                    self.count, a, b))

    def at(self, x):
        """f at a point, which may be the lowest so far."""
        y = _series(self.f, Interval(x), 0)[0]
        if self.best is None or y.upper < self.best:
            self.best = y.upper
        return y

    def add_point(self, x):
        if x._re not in self.points:
            self.points.add(x._re)
            try:
                self.push(self.at(x).lower, x, x)
            except _Unknown as problem:
                self.why = problem
                self.push(None, x, x)

    def look(self, a, b):
        """f, f' and f''/2 from a to b, with None for those that may not exist."""
        for order in (2, 1, 0):
            try:
                return (_series(self.f, Interval(a, b), order) + [None, None])[:3]
            except _Unknown as problem:
                self.why = problem
        return None, None, None

    def add(self, a, b):
        """Put a piece in the queue, or only the part that can be lowest."""
        if a == b:
            self.add_point(a)
            return
        value, slope, bend = self.look(a, b)
        if value is None:
            self.push(None, a, b)
            return
        if bend is not None and bend.lower > 0 and 0 in slope:
            self.add_point(a)
            self.add_point(b)
            while True:                   # f' is 0 at one place at most: close in on it
                x = Interval(a, b)
                m = x.midpoint
                near = m - _series(self.f, Interval(m), 1)[1] / (2 * bend)
                if near.lower > x.upper or near.upper < x.lower:
                    return
                near = near & x
                if near.width * 2 > x.width:
                    break
                a, b = near.lower, near.upper
                if a == b:
                    self.add_point(a)
                    return
                value, slope, bend = self.look(a, b)
                if 0 not in slope:
                    return
        elif slope is not None and 0 not in slope:
            self.add_point(a if slope.lower > 0 else b)
            return
        if bend is not None and bend.upper < 0:
            self.add_point(a)
            self.add_point(b)
            return
        x = Interval(a, b)
        m = x.midpoint
        at_m = self.at(m)
        if slope is not None:
            value = value & (at_m + slope * (x - m))
        if bend is not None:
            value = value & (at_m + _series(self.f, Interval(m), 1)[1] * (x - m)
                             + bend * (x - m) ** 2)
        self.push(value.lower, a, b)
