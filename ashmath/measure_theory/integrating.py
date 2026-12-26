"""Integrals over sets of real numbers, also of functions that blow up, and where a function is above a number.

integral() wants functions that behave well up to the ends. In this subject they often don't: 1/sqrt(x) is in
L^1 of (0, 1], and 1/x isn't. When integral() gives up, _tail finds how fast the function grows near each end,
which says whether the integral is finite, and which change of variable makes it easy.
"""

from functools import wraps
from inspect import isroutine

from ..calculus.integrals import integral
from ..calculus.series import _infinite, inf
from ..core.expressions import _CantWrite, Expr
from ..core.functions import exp, ln, pi, tan
from ..core.num import Num
from ..core.precision import _round_to
from ..core.matrix import Matrix
from ..core.vector import Vector
from ..topology.real_sets import RealSet

__all__ = []

_LOOKS = 400                  # how many places to look at when searching a function


def _real(x, what="this"):
    """x as a real Num. "1/3" works too."""
    if isinstance(x, str) and "/" in x:
        top, bottom = x.split("/", 1)
        return Num(top) / Num(bottom)
    x = Num(x)
    if not x.is_real():
        raise ValueError(f"{what} must be a real number, not {x}")
    return x


def _as_set(S):
    """A RealSet from one, a text like "[0, 1)", a pair of ends, a list of numbers, or a number."""
    if S is None:
        return RealSet.interval(-inf, inf)
    if isinstance(S, RealSet):
        return S
    if isinstance(S, tuple):
        if len(S) != 2:
            raise ValueError("an interval needs two ends, like (0, 1)")
        a, b = (x if _infinite(x) else _real(x, "an end") for x in S)
        return RealSet.interval(a, b, ("(" if _infinite(a) else "[") + (")" if _infinite(b) else "]"))
    return RealSet(*S) if isinstance(S, (list, set, frozenset)) else RealSet(S)


def _ends(S):
    """The (a, b) of each piece of a RealSet that is longer than a point. An end can be inf or -inf."""
    for a, b in S._pairs():
        low, high = -inf if a[0] else a[1], inf if b[0] else b[1]
        if a[0] or b[0] or low < high:
            yield low, high


def _points_of(S):
    """The single points of a RealSet."""
    return [a[1] for a, b in S._pairs() if not a[0] and not b[0] and a[1] == b[1]]


def _is_unbounded(value):
    return bool(_infinite(value))


def _larger(a, b):
    """The larger of two numbers that can be inf."""
    if _is_unbounded(a) or _is_unbounded(b):
        return inf
    return max(a, b)


def _tail(f, end, side):
    """How |f| behaves near an end: (s, q) for t**s * |ln t|**q, where t is the distance to the end, or the
    distance from 0 if the end is infinite. None if f is 0 there or dies away faster than any power."""
    old = Num.precision
    Num.precision = 300
    far = _infinite(end)
    try:
        points = []
        for digits in (60, 120, 240):
            most = Num(0)
            for k in range(12):                           # several, in case it goes up and down
                t = (1 + k * Num("0.217")) * Num(10) ** (digits if far else -digits)
                try:
                    most = max(most, abs(Num(f(far * t if far else end + side * t))))
                except (ZeroDivisionError, OverflowError, ValueError, ArithmeticError):
                    continue
            if not most:
                return None
            points.append((digits * ln(Num(10)), ln(most)))
        (x1, y1), (x2, y2), (x3, y3) = points
        # y = c + s x + q ln(x), for x = |ln t|
        d = ln(Num(2))
        q = -((y3 - y2) / (x3 - x2) - (y2 - y1) / (x2 - x1)) / (d / (x2 - x1) - d / (x3 - x2))
        s = (y2 - y1 - q * d) / (x2 - x1)
        if abs(s) > 10 ** 6:                              # like exp(-x**2)
            return None if s < 0 else (Num(10) ** 6 * (1 if far else -1), Num(0))
        if abs(s - round(s, 4)) < Num("1e-6"):
            s = round(s, 4)
        if abs(q - round(q, 2)) < Num("1e-2"):
            q = round(q, 2)
        return (s if far else -s), q
    finally:
        Num.precision = old


def _converges(tail, far):
    """Is the integral of t**s |ln t|**q finite at this end?"""
    if tail is None:
        return True
    s, q = tail
    gap = -(s + 1) if far else s + 1
    return gap > Num("1e-4") or (abs(gap) <= Num("1e-4") and q < Num("-1.005"))


def _at(f, place, side, t):
    """f at a tiny distance t from a place, with enough digits to tell the two apart."""
    old = Num.precision
    Num.precision = old + 40
    try:
        x = place + side * t
        return Num(0) if x == place else Num(f(x))
    finally:
        Num.precision = old


def _half(f, start, end, side, precision):
    """The integral from start to a difficult end, by a change of variable."""
    far = _infinite(end)
    tail = _tail(f, end, side)
    if not _converges(tail, far):
        return None
    if tail is not None and abs(tail[0] + 1) <= Num("1e-4"):      # like 1/(t ln(t)**2): t = exp(+-u) first
        sign, first = (1, max(abs(start), Num(2))) if far else (-1, abs(start - end))
        value = Num(0)
        if far and start != far * first:
            value = integral(min(start, far * first), max(start, far * first), f, precision=precision)

        def g(u):
            t = exp(sign * u)
            return _at(f, Num(0) if far else end, far or side, t) * t
        rest = _half(g, sign * ln(first), inf, 1, precision)
        return None if rest is None else value + rest
    if tail is None:
        raise ArithmeticError("couldn't get this integral. If the function jumps, has a corner or blows up between the "
                              "ends, name those places in breaks")
    gap = -(tail[0] + 1) if far else tail[0] + 1
    m = max(1, int(3 / gap) + 1)
    if far:                                               # x = c/t**m
        c = max(abs(start), Num(1))
        value = Num(0)
        if abs(start) != c or start * far < 0:
            value = integral(min(start, far * c), max(start, far * c), f, precision=precision)
        return value + integral(0, 1, lambda t: _at(f, Num(0), far, c / t ** m) * c * m / t ** (m + 1) if t else Num(0),
                                precision=precision)
    c = abs(start - end)                                  # x = end + c*t**m
    return integral(0, 1, lambda t: _at(f, end, side, c * t ** m) * c * m * t ** (m - 1) if t else Num(0),
                    precision=precision)


def _integrate(f, S, breaks=(), precision=15, positive=False):
    """The integral of f over a RealSet. With positive=True, f is never below 0, and the answer is inf if
    the integral is infinite. Otherwise that is an ArithmeticError."""
    total, size = Num(0), Num(0)
    for a, b in _ends(S):
        inner = sorted({_real(x) for x in breaks if (0, _real(x), 0) > ((-1, 0, 0) if _infinite(a) else (0, a, 0))
                        and (0, _real(x), 0) < ((1, 0, 0) if _infinite(b) else (0, b, 0))})
        places = [a] + inner + [b]
        for low, high in zip(places, places[1:]):
            part = _one_piece(f, low, high, precision + 3)
            if part is None:
                if positive:
                    return inf
                raise ArithmeticError("the integral of the absolute value is infinite, so this function can't be integrated")
            total += part
            size = max(size, abs(part))
    return _rounded(total, precision, size)


def _one_piece(f, a, b, precision):
    """The integral from a to b, or None if it's infinite."""
    if not (_blows_up(f, a, 1) or _blows_up(f, b, -1)):
        try:
            return integral(a, b, f, precision=precision)
        except (ArithmeticError, ValueError):
            pass
    if _infinite(a):
        middle = Num(0) if _infinite(b) else b - 1
    else:
        middle = a + 1 if _infinite(b) else (a + b) / 2
    total = Num(0)
    for end, side in ((a, 1), (b, -1)):
        try:
            if _blows_up(f, end, side):
                raise ArithmeticError
            part = integral(a, middle, f, precision=precision) if side == 1 else integral(middle, b, f, precision=precision)
        except (ArithmeticError, ValueError):
            part = _half(f, middle, end, side, precision)
        if part is None:
            return None
        total += part
    return total


def _blows_up(f, end, side):
    """A quick look: does f grow like a power at this end? (integral() can do logarithms.)"""
    if _infinite(end):
        return False
    try:
        near, nearer = (abs(_at(f, end, side, Num(10) ** -k)) for k in (15, 30))
    except (ArithmeticError, ValueError):
        return True
    return nearer > 4 * near


def _of_numbers(f):
    """f, but it can't be written as a formula: it has integrals inside, so trying that takes long."""
    known = {}

    def g(x):
        if not isinstance(x, Num):
            if isinstance(x, Expr):
                raise _CantWrite("it has an integral inside")
            return f(x)
        key = x, Num.precision
        if key not in known:
            if len(known) > 20000:
                known.clear()
            known[key] = f(x)
        return known[key]
    return g


def _rounded(value, precision=15, size=None):
    """The value to this many digits. What is tiny next to size counts as 0."""
    if _is_unbounded(value) or not value:
        return value
    return _round_to(value, abs(value) if size is None else max(abs(Num(size)), abs(value)), precision)


def _looks(a, b, count=_LOOKS):
    """Places from a to b to look at, without the ends themselves. They reach far out if an end is infinite."""
    if _infinite(a) and _infinite(b):
        return [tan((Num(2 * k + 1) / (2 * count) - Num(1) / 2) * pi()) for k in range(count)]
    if _infinite(b):
        return [a + (Num(2 * k + 1) / (2 * count - 2 * k - 1)) for k in range(count)]
    if _infinite(a):
        return [-x for x in reversed(_looks(-b, inf, count))]
    return [a + (b - a) * (2 * k + 1) / (2 * count) for k in range(count)]


def _changes(f, a, b, breaks=(), digits=None):
    """The places between a and b where f goes from above 0 to not above 0 or back: [(place, above after it)],
    and whether it's above 0 at the start."""
    old = Num.precision
    Num.precision = min(old, digits or 30)
    try:
        places = sorted(set(_looks(a, b) + [y for x in breaks for x in [_real(x)] for d in [Num(10) ** -12 * max(abs(x), Num(1))]
                                            for y in (x - d, x + d) if _between(y, a, b)]))

        def above(x):
            try:
                return Num(f(x)).real > 0
            except (ZeroDivisionError, ValueError, OverflowError):
                return False
        signs = [above(x) for x in places]
        found = []
        for (x, s), (y, t) in zip(zip(places, signs), zip(places[1:], signs[1:])):
            if s == t:
                continue
            near = [_real(p) for p in breaks if x < _real(p) < y]
            if near:
                found.append((near[0], t))
                continue
            low, high = x, y
            for _ in range(int(Num.precision * 3.4) + 10):
                middle = (low + high) / 2
                if middle in (low, high):
                    break
                if above(middle) == s:
                    low = middle
                else:
                    high = middle
            Num.precision -= 4
            found.append(((low + high) / 2, t))
            Num.precision += 4
        return signs[0], found
    finally:
        Num.precision = old


def _between(x, a, b):
    return (_infinite(a) or x > a) and (_infinite(b) or x < b)


def _where_positive(f, S, breaks=()):
    """The part of S where f is above 0, up to single points. It looks at 400 places of each piece."""
    pairs = []
    for a, b in _ends(S):
        above, changes = _changes(f, a, b, breaks)
        start = a if above else None
        for x, after in changes:
            if after:
                start = x
            elif start is not None:
                pairs.append((start, x))
                start = None
        if start is not None:
            pairs.append((start, b))
    out = RealSet()
    for low, high in pairs:
        out = out | RealSet.interval(low, high)
    return out


def _largest(f, S, breaks=()):
    """The supremum of f over the pieces of S (single points don't count), which can be inf."""
    from ..calculus.limits import limit
    old, best = Num.precision, None
    for a, b in _ends(S):
        cuts = [a] + sorted(_real(x) for x in breaks if _between(_real(x), a, b)) + [b]
        for low, high in zip(cuts, cuts[1:]):
            places = _looks(low, high, _LOOKS // 2)
            values = []
            for x in places:
                try:
                    values.append(Num(f(x)).real)
                except ZeroDivisionError:
                    return inf
            for end, side in ((low, 1), (high, -1)):
                tail = _tail(f, end, side)
                # from 10**60 to 10**240, by more than what goes up and down can do
                grows = tail is not None and (tail[0] * (1 if _infinite(end) else -1) * 414 + tail[1] * Num("1.386")
                                              > Num("0.7"))
                if grows and Num(f(places[0] if side == 1 else places[-1])).real > 0:
                    return inf
                try:
                    values.append(Num(limit(f, end, 0 if _infinite(end) else side)).real)
                except (ArithmeticError, ValueError, TypeError):
                    if not _infinite(end):
                        try:
                            values.append(Num(f(end)).real)
                        except (ArithmeticError, ValueError):
                            pass
            top = max(values)
            k = values.index(top)
            if k < len(places):                           # close in on the top, by thirds
                Num.precision = old + 5
                left, right = places[max(k - 1, 0)], places[min(k + 1, len(places) - 1)]
                try:
                    top = max(top, _peak(f, left, right))
                finally:
                    Num.precision = old
            best = top + 0 if best is None else max(best, top + 0)
    return Num(0) if best is None else best


def _peak(f, a, b):
    """The largest value of f from a to b, where it goes up and then down."""
    from ..calculus.optimization import maximize
    middle = (a + b) / 2
    try:
        found = maximize(f, middle)
        if a <= found.x <= b:
            return found.value.real
    except (ArithmeticError, ValueError, TypeError):
        pass
    for _ in range(120):
        x, y = a + (b - a) / 3, b - (b - a) / 3
        if Num(f(x)).real < Num(f(y)).real:
            a = x
        else:
            b = y
    return Num(f((a + b) / 2)).real


# ---- a few digits more inside than outside ----

def _shown(x):
    """x with its numbers rounded to Num.precision digits."""
    if isinstance(x, Num):
        return x if x.is_integer() else x + 0
    if isinstance(x, Vector):
        return Vector([_shown(c) for c in x])
    if isinstance(x, Matrix):
        return Matrix([[_shown(c) for c in r] for r in x.entries])
    if isinstance(x, dict):
        return {k: _shown(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(_shown(v) for v in x)
    return x


_raised = [None]              # the precision that _more_digits has set, if it's at work


def _more_digits(f):
    """Work with 20 digits more, and round the answer. When one such function calls another, only the first does."""
    @wraps(f)
    def work(*args, **options):
        old, before = Num.precision, _raised[0]
        if before == old:
            return f(*args, **options)
        Num.precision = _raised[0] = old + 20
        try:
            answer = f(*args, **options)
        finally:
            Num.precision, _raised[0] = old, before
        return _shown(answer)
    return work


def _all_with_more_digits(cls):
    """Do that for all methods of a class. What it keeps for itself has the extra digits."""
    for name, value in list(vars(cls).items()):
        if name.startswith("_") and not name.startswith("__") or name in ("__hash__", "__repr__"):
            continue
        if isinstance(value, classmethod):
            setattr(cls, name, classmethod(_more_digits(value.__func__)))
        elif isinstance(value, property):
            setattr(cls, name, property(_more_digits(value.fget), doc=value.__doc__))
        elif isroutine(value):
            setattr(cls, name, _more_digits(value))
    return cls
