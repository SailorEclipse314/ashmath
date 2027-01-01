"""Sizes: where a huge number lies on one long scale.

The scale is made of functions F_a of base 10, one for each ordinal a from 1 up to w**w::

    F_1(y) = 10**y        F_(a+1)(n) = F_a(F_a(... F_a(10)))  with n - 1 times F_a
    F_a(n) = F_a[n](10)   for a limit a, where a[n] is step n on the way to a

So F_k(y) is 10 with k up-arrows and y, and F_a(n) is the array {10, n, ...}. For finite k they also
take a real y, by the linear approximation F_k(y) = 10**y for 0 <= y <= 1 and 1 + y for -1 <= y <= 0.

A size is one of these tuples, and each number has only one:

    (0, k, y)       F_k(y), or y itself for k = 0. y is a Num, and k <= 10 is as low as it can be
    (1, a, inner)   F_a(inner) for an infinite a with all coefficients below 10

a is a tuple of the coefficients of 1, w, w**2, ... The inner part of the second is a size of
MANY or more, or ("n", n, rest) with 10 <= n < MANY. That is n and a bit more:

    rest is None        just n
    a is b + 1          F_a(n + a bit) is F_b, n - 1 times, of rest
    a is w              rest is a pair: (n, y) with y > 10, or (n + 1, y) with y < 10
    another limit a     rest is (r, inner), and it is F_c(inner) with c = a[n] + r

With this, sizes compare from left to right, like words in a dictionary.

From level w**w on there is a third kind, (2, a, inner), in beyond.py.

Every step takes `to`, -1 or 1. The answer is then sure to be at most, or at least, the true one.
Steps that aren't exact move it a little that way.
"""

from ..core.num import Num
from ..core.functions import floor, ceil, log

__all__ = []

DIGITS = 80                          # the digits that the steps work with
NUDGE = Num("1e-60")
MANY = 10 ** 15
LAYERS = 60
OMEGA = (0, 1)
TEN = (0, 0, Num(10))
TOP = Num(10) ** (Num(10) ** 15)     # numbers below this are kept as they are


class _Digits:
    """with _Digits(): works with DIGITS digits, or more if you ask or Num.precision is high."""

    def __init__(self, digits=DIGITS):
        self.digits = digits

    def __enter__(self):
        self.old = Num.precision
        Num.precision = max(self.digits, self.old + 20)

    def __exit__(self, *error):
        Num.precision = self.old


def nudged(x, to):
    return x + abs(x) * _nudge() * to if x else x


def _nudge():
    return NUDGE if Num.precision <= DIGITS else Num(10) ** (15 - Num.precision)


# ---------------------------------------------------------------------------
# Finite levels: pairs (k, y) for F_k(y), with any k
# ---------------------------------------------------------------------------

def plain(x):
    """The pair of a Num."""
    return (0, x) if x < TOP else (1, log(x))


def power10(x, to):
    y = Num(10) ** x
    return y if x.is_integer() else nudged(y, to)


def log10(x, to):
    y = log(x)
    return y if y.is_integer() and x == Num(10) ** y else nudged(y, to)


def less_one(x, to):
    return x - 1 if x.is_integer() and x < MANY else nudged(x - 1, to)


def more(x, m, to):
    y = x + m
    return y if y.is_integer() and y < MANY else nudged(y, to)


def up(k, pair, to):
    """F_k of a pair."""
    j, y = pair
    if j == 0:
        if k == 1:
            return (0, power10(y, to)) if y < MANY else (1, y)
        if y <= 0:
            return 0, 1 + y
        if y <= 1:
            return 0, power10(y, to)
        if y >= 6:
            return k, y
        below = up(k, (0, less_one(y, to)), to)
        return up(k - 1, below, to) if below[0] == 0 else (k, y)
    if j == k + 1:
        return j, more(y, 1, to)
    if j > k:
        return j, nudged(y, to)
    inside = down(k + 1, pair, to)
    return k + 1, more(inside[1], 1, to)


def _level_of(k, x, to):
    """The y with F_k(y) = x, for a Num x."""
    if k == 1:
        return log10(x, to)
    if x <= 1:
        return x - 1
    if x <= 10:
        return log10(x, to)
    return down(k, (0, x), to)[1]


def down(k, pair, to):
    """The pair y with F_k(y) = pair."""
    j, y = pair
    if j == k:
        return 0, y
    if j == k + 1:
        return up(j, (0, less_one(y, to)), to)
    if j > k:
        return j, nudged(y, to)
    if j == 0:
        if y <= 10 or k == 1:
            return 0, _level_of(k, y, to)
        j, y = 1, log10(y, to)
    while j < k:
        if y < 1 + _nudge() * 1000:              # it only gets closer to 1 from here
            return 0, Num(1) if to < 0 else y
        j += 1
        y = more(_level_of(j, y, to), 1, to)
    return 0, y


def add_small(pair, m, to):
    """pair + m for a number m that is small next to 10**(10**15)."""
    if pair[0] == 0:
        return plain(more(pair[1], m, to))
    return pair[0], nudged(pair[1], to)


def _twice_or_square(pair, square, to):
    """At least twice (or the square) for to = 1. At most half (or the root) for -1."""
    k, y = pair
    if k == 0:
        return plain(nudged(y ** 2 if to > 0 else y.sqrt(), to) if square else (y * 2 if to > 0 else y / 2))
    inside = down(1, pair, to)
    if inside[0] == 0:
        x = inside[1]
        if square:
            x = x * 2 if to > 0 else x / 2
        else:
            x = x + to * Num("0.302")
        return up(1, plain(nudged(x, to)), to)
    return k, nudged(y, to)


# ---------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------

def small(x):
    """The size of a Num, or of a whole number."""
    return size(plain(Num(x)))


def size(pair):
    """The size of a pair. Levels above 10 become F_w."""
    k, y = pair
    if k < 10 or k == 10 and y < 10:
        return 0, k, y
    if k >= MANY:
        return 1, OMEGA, (0, 0, Num(k))
    if y < 2:
        return size(up(k, (0, y), 0))
    return 1, OMEGA, ("n", k, None if y == 10 else pair) if y >= 10 else ("n", k - 1, pair)


def pair_of(x):
    """The pair of a size, or None if it needs an infinite level."""
    if x[0] == 0:
        return x[1:]
    _, a, inner = x
    if a != OMEGA or inner[0] != "n":
        return None
    n, rest = inner[1:]
    return rest or (n, Num(10))


def _is_pair(rest):
    return len(rest) == 2 and isinstance(rest[0], int)


def compare(x, y):
    """-1, 0 or 1 for two sizes, or two inner parts."""
    if x == y:
        return 0
    if x[0] == 2 or y[0] == 2:
        from . import beyond
        return beyond.compare(x, y)
    if x[0] == "n" or y[0] == "n":
        if x[0] != y[0]:
            return -1 if x[0] == "n" else 1
        if x[1] != y[1]:
            return -1 if x[1] < y[1] else 1
        if x[2] is None or y[2] is None:
            return -1 if x[2] is None else 1
        if _is_pair(x[2]):
            return -1 if x[2] < y[2] else 1
        if isinstance(x[2][0], tuple) and isinstance(y[2][0], tuple):
            return compare_levels(x[2][0], y[2][0]) or compare(x[2][1], y[2][1])
        return compare(x[2], y[2])
    if x[0] != y[0]:
        return -1 if x[0] < y[0] else 1
    if x[0] == 0:
        return -1 if x[1:] < y[1:] else 1
    return compare_levels(x[1], y[1]) or compare(x[2], y[2])


def larger(x, y):
    return x if compare(x, y) >= 0 else y


def smaller(x, y):
    return x if compare(x, y) <= 0 else y


def moved(x, to):
    """A size, or inner part, that is certainly a bit larger (or smaller).

    This is enough for x + m, x * m or F_b(x), for an m and a level b far below x."""
    if x[0] == 2:
        from . import beyond
        return beyond.moved(x, to)
    if x[0] == "n":
        n, rest = x[1:]
        if rest is None:             # n and n - 1 are enough, as F of them is far away
            return ("n", n + 1, None) if to > 0 else ("n", max(n - 1, 10), None)
        if _is_pair(rest):
            return size((rest[0], nudged(rest[1], to)))[2]
        if isinstance(rest[0], tuple):
            return "n", n, (rest[0], moved(rest[1], to))
        return "n", n, moved(rest, to)
    if x[0] == 0:
        return 0, x[1], nudged(x[2], to)
    return 1, x[1], moved(x[2], to)


def twice(x, to):
    """At least 2 x for to = 1, and at most x/2 for to = -1."""
    pair = pair_of(x)
    return moved(x, to) if pair is None else size(_twice_or_square(pair, False, to))


def square(x, to):
    """At least x**2 for to = 1, and at most sqrt(x) for to = -1. For x of 10 or more, x**2 is
    also more than 2 x + 1."""
    pair = pair_of(x)
    return moved(x, to) if pair is None else size(_twice_or_square(pair, True, to))


def plus(x, m, to):
    """x + m for a small m."""
    pair = pair_of(x)
    return moved(x, to) if pair is None else size(add_small(pair, m, to))


def number(x):
    """The Num of a size, or None if it's too large for one."""
    return x[2] if x[0] == 0 and x[1] == 0 else None


# ---------------------------------------------------------------------------
# Levels: tuples of the coefficients of 1, w, w**2, ...
# ---------------------------------------------------------------------------

def trimmed(a):
    a = tuple(a)
    while a and not a[-1]:
        a = a[:-1]
    return a


def compare_levels(a, b):
    if a == b:
        return 0
    return -1 if (len(a), a[::-1]) < (len(b), b[::-1]) else 1


def next_level(a):
    return (a[0] + 1,) + a[1:]


def level_before(a):
    return trimmed((a[0] - 1,) + a[1:])


def step_to(a, n):
    """a[n], step n on the way to the limit a."""
    place = next(i for i, c in enumerate(a) if c)
    new = list(a)
    new[place] -= 1
    new[place - 1] += n
    return trimmed(new)


# ---------------------------------------------------------------------------
# F_a of a size
# ---------------------------------------------------------------------------

def _built(a, inner, to):
    """F_a(inner) as a size, for an infinite a, and an inner part below F_(a+1)(10)."""
    while True:
        place = next((i for i, c in enumerate(a) if c >= 10), None)
        if place is None:
            return 1, a, inner
        n, rest = a[place], trimmed(a[:place])
        above = list(a[place + 1:]) or [0]
        above[0] += 1
        a = (0,) * (place + 1) + tuple(above)
        if n >= MANY:
            inner = (0, 0, Num(n if to < 0 else n + 1))
        else:
            inner = "n", n, None if not rest and inner == ("n", 10, None) else (rest, inner)


def _opened(x):
    """(a, inner) with x = F_a(inner), for a size with an infinite level.
    a is the lowest that shows in x, so it may have large coefficients."""
    _, a, inner = x
    while not a[0] and inner[0] == "n":
        n, rest = inner[1:]
        if len(a) == 2 and a[1] == 1:                    # F_w(n) is at a finite level
            break
        a = step_to(a, n)
        inner = ("n", 10, None)
        if rest is not None:
            low, inner = rest
            a = low + a[len(low):]
    return a, inner


def _inner(y, to):
    """A size as an inner part. Infinite levels only take whole numbers."""
    x = number(y)
    if x is None or x >= MANY:
        return y
    return "n", int(floor(x) if to < 0 else ceil(x)), None


def _shortened(x, to):
    """x without what is more than LAYERS deep, where it makes no real difference."""
    path = []
    while True:
        if x[0] == 1:
            deeper = x[2]
            if len(path) >= LAYERS and deeper[0] == 1 and compare_levels(deeper[1], x[1]) < 0:
                b = deeper[1] if to < 0 else next_level(deeper[1])
                x = 1, x[1], _built(b, ("n", 10, None), to)
                break
        elif x[0] == "n" and x[2] is not None and not _is_pair(x[2]):
            if len(path) >= LAYERS:
                x = "n", x[1] + (to > 0), None
                break
            deeper = x[2][1] if isinstance(x[2][0], tuple) else x[2]
        else:
            return None                             # it isn't that deep
        path.append(x)
        x = deeper
    for above in reversed(path):
        if above[0] == 1:
            x = 1, above[1], x
        else:
            x = "n", above[1], (above[2][0], x) if isinstance(above[2][0], tuple) else x
    return x


def apply(a, y, to):
    """F_a(y) for a level a and a size y. An infinite a takes y down or up to a whole number."""
    if y[0] == 2:
        from . import beyond
        return beyond.apply(a, y, to)
    x = _applied(a, y, to)
    return x if x[0] == 0 else _shortened(x, to) or x


def _applied(a, y, to):
    pair = pair_of(y)
    if len(a) == 1:
        if pair is not None:
            return size(up(a[0], pair, to))
        return y if to < 0 else moved(y, to)
    x = number(y)
    if x is not None and x < 10:
        n = int(floor(x) if to < 0 else ceil(x))
        if n < 1:
            return small(1)
        if not a[0]:
            return _start(step_to(a, n), to)
        result = TEN
        for _ in range(n - 1):
            result = apply(level_before(a), result, to)
        return result
    if pair is None:
        b, inner = _opened(y)
        order = compare_levels(b, a)
        if b == next_level(a):
            return _built(b, _one_more(inner, to), to)
        if order > 0:
            return y if to < 0 else moved(y, to)
        if order == 0:
            times = 1                        # how often F_a is there already
            while inner[0] == 1:
                b, deeper = _opened(inner)
                if b != a:
                    break
                times, inner = times + 1, deeper
            if times >= 8:                   # nine times F_a is F_(a+1) of 10 and a bit
                inner = _inner(inner, to) if inner[0] == 0 else inner
                return _built(next_level(a), ("n", 10, None if inner == ("n", 10, None) else inner), to)
    return _built(a, _inner(y, to), to)


def _start(a, to):
    """F_a(10)."""
    return size((a[0], Num(10))) if len(a) == 1 else _built(a, ("n", 10, None), to)


def _one_more(inner, to):
    if inner[0] == "n":
        n = inner[1] + 1
        return ("n", n, inner[2]) if n < MANY else (0, 0, Num(n if to < 0 else n + 1))
    if inner[0] == 0 and inner[1] == 0:
        return plus(inner, 1, to)
    return inner if to < 0 else moved(inner, to)


def jump(a, x, m, to):
    """F_a, m more times, of an x that has reached the level after a, or None if it hasn't."""
    b, inner = _opened(x)
    if b != next_level(a) or inner[0] != "n":
        return None
    n = inner[1] + m
    inner = ("n", n, inner[2]) if n < MANY else (0, 0, Num(n if to < 0 else n + 1))
    return _built(b, inner, to)
