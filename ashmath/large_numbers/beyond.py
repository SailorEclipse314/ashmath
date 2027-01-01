"""Sizes from level w**w on, up to the small Veblen ordinal, and the bounds for numbers that large.

Here a size is (2, a, inner), which is f_a(inner) in the fast-growing hierarchy: a is an Ordinal, and inner is a size again.
So f_a(n) itself needs no rounding. Two such sizes are compared with these rules, for numbers of 2 or more:

    f_a(x) < f_a(y)  for x < y, and f_a(x) >= x
    f_b(n) >= f_a(n)  if steps with n lead from b down to a. A step with n goes from a limit b to b[n] (Ordinal.step),
                      and from b + 1 to b
    steps with n do lead from b to a, if a < b and weight(a) < n. The weight is how large the numbers in a are and how deep
                      its signs are inside each other, whichever is more

The second rule needs that a[n] < b <= a[n + 1] always gives b[2] >= a[n]. That is Bachmann's property, here for steps with 2.
If the rules decide nothing, `order` gives None, and compare raises Unknown.
"""

from functools import lru_cache
from itertools import islice

from ..core.num import Num
from ..core.functions import ceil, floor
from ..ordinal_theory.ordinals import Ordinal, omega, _power, _quick_step
from . import sizes

__all__ = []

TOWER = omega ** omega                # from this level on, a size starts with 2
WRAPS = 4                             # functions of lower levels around a higher one, before they are left out
SMALL = 5                             # up to this number, the rules of a notation are followed one by one
DEEPEST = 60                          # the most signs of an ordinal inside each other that it goes on with
CELLS = 30                            # the most entries that are filled in one by one


class Unknown(ValueError):
    """Two sizes that the rules can't compare."""


def level_ordinal(a):
    """The Ordinal of a level, which can also be a tuple of coefficients."""
    return a if isinstance(a, Ordinal) else Ordinal(tuple((Ordinal(i), c) for i, c in reversed(list(enumerate(a))) if c))


@lru_cache(maxsize=5000)
def weight(a):
    """The smallest number that is at least each coefficient in a, and more than the weight of each exponent and each input
    of veblen."""
    if a.arguments:
        return 1 + max(map(weight, a.arguments))
    return max((max(c, weight(e) + 1) for e, c in a.terms), default=0)


@lru_cache(maxsize=5000)
def depth(a):
    """How many signs in a are inside each other."""
    return 1 + max(map(depth, a.arguments or [e for e, _ in a.terms]), default=0)


def _least(x):
    """A whole number that is at most this size, and enough to compare it with what is written out."""
    n = sizes.number(x)
    return sizes.MANY if n is None or n >= sizes.MANY else int(ceil(n))


def _rounder(a):
    """Some ordinals above a that are shorter: a part of it that ends with 1 more."""
    for i in range(len(a.terms) - 1, -1, -1):
        front, (e, c) = a.terms[:i], a.terms[i]
        yield Ordinal(front + ((e, c + 1),))
        if not e.arguments:
            for x in _rounder(e):
                yield Ordinal(front) + _power(x)


@lru_cache(maxsize=5000)
def reaches(b, a, n):
    """Do steps with n lead from b down to a? False can also mean that it takes too long to tell."""
    if a < b and weight(a) >= n:                # b can be far above a. So go to something short near a first
        for c in islice(_rounder(a), 20):
            if c < b and weight(c) < n and _walks(c, a, n):
                return True
    return _walks(b, a, n)


def _walks(b, a, n):
    """The same, with at most 50 steps."""
    for _ in range(50):
        if a == b:
            return True
        if b < a:
            return False
        if weight(a) < n:
            return True
        same = 0
        while same < len(a.terms) and a.terms[same] == b.terms[same]:
            same += 1
        if same == len(a.terms):
            return True                       # b is a and something more
        b, a = Ordinal(b.terms[same:]), Ordinal(a.terms[same:])
        first = b.terms[0][0]
        if first == a.terms[0][0]:            # w^e*5 + ... leads to w^e*3 + w^e, and only its end must go on
            a = Ordinal(a.terms[1:])
            if not a.terms:
                return True
        b = _quick_step(_power(first), n)
        if b is None or depth(b) > DEEPEST:
            return False
    return False


# ---------------------------------------------------------------------------
# f_a(y)
# ---------------------------------------------------------------------------

def grow(a, y, to, left=200):
    """f_a(y) as a size, for an Ordinal a."""
    from . import growth
    if y[0] != 2:
        y = growth._snapped(y, to)
    n = sizes.number(y)
    if not a.terms:
        return sizes.plus(y, 1, to)
    if n is not None and n < 2:
        return sizes.small(2 * n)
    if y[0] != 2:
        if n is not None and (n <= 3 or a == TOWER and n <= 1000):       # those that get below w^w
            b = a
            for _ in range(left):
                if not b.is_limit() or b._coefficients() is not None:
                    break
                b = _quick_step(b, int(n))
                if depth(b) > DEEPEST:
                    b = a
                    break
            if b._coefficients() is not None:
                a = b
            elif b.is_successor() and left > 10:
                before = b._before()
                for _ in range(int(n)):
                    y = grow(before, y, to, left // 2)
                return y
        coefficients = a._coefficients()
        if coefficients is not None:
            return growth.fast_growing(coefficients, y, to)
    return _around(a, y, to)


def _around(a, y, to):
    """f_a(y) for a y that can be many functions deep. What lower levels do around a higher one hardly matters."""
    if y[0] != 2:
        return 2, a, y
    levels, inner = [a], y
    while inner[0] == 2:
        b = inner[1]
        if len(levels) == WRAPS and all(c < b for c in levels) and (to < 0 or _one_more_covers(levels, b, inner[2])):
            return inner if to < 0 else (2, b, sizes.plus(inner[2], 1, 1))
        levels.append(b)
        inner = inner[2]
    if len(levels) <= sizes.LAYERS:
        return 2, a, y
    if to > 0:
        raise Unknown("too many functions inside each other")
    for b in reversed(levels[:sizes.LAYERS // 2]):           # without the innermost ones it is smaller
        inner = 2, b, inner
    return inner


def moved(x, to):
    """At least x**2, and so 2 x + 1 and x + m, for to = 1. At most the root for -1."""
    _, a, inner = x
    if a.is_finite():
        return inner if to < 0 else (2, a + 1, inner)
    if to > 0:
        return _around(Ordinal(2), x, to)
    levels = [a]
    while inner[0] == 2:
        levels.append(inner[1])
        inner = inner[2]
    inner = grow(levels.pop(), sizes.plus(inner, -1, to), to)        # 1 less inside is far less outside
    for b in reversed(levels):
        inner = grow(b, inner, to) if inner[0] != 2 else (2, b, inner)
    return inner


def apply(a, y, to):
    """F_a(y) of sizes.py, for a level a below w**w and a y that is a size like these."""
    if len(a) == 1:
        return _around(Ordinal(a[0] + 2 if to > 0 else a[0]), y, to)
    if to > 0:
        return _around(level_ordinal(sizes.next_level(a)), y, to)
    return _around(level_ordinal(sizes.level_before(a) if a[0] else sizes.step_to(a, 5)), y, to)


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------

class _Asked:
    """The answers for one pair, by the ids of the sizes. They are also counted, so that nothing goes on for hours."""

    left = 0
    known = {}


def compare(x, y):
    """-1, 0 or 1 for two sizes of which at least one starts with 2."""
    _Asked.left, _Asked.known = 400, {}
    found = order(x, y)
    _Asked.known = {}
    if found is None:
        raise Unknown("their bounds overlap")
    return found


def order(x, y):
    """-1, 0 or 1, or None if it isn't certain."""
    if x is y:
        return 0
    if x[0] != 2 and y[0] != 2:
        return sizes.compare(x, y)
    key = id(x), id(y)
    if key not in _Asked.known:
        _Asked.left -= 1
        found = _order(x, y) if _Asked.left > 0 else None
        _Asked.known[key] = found, x, y                      # as long as x and y are kept, no other size has these ids
    return _Asked.known[key][0]


def _order(x, y):
    if x[0] != 2:
        return _with_lower(x, y)
    if y[0] != 2 or y[1] < x[1]:
        found = order(y, x)
        return None if found is None else -found
    a, p, b, q = x[1], x[2], y[1], y[2]
    if a == b:
        return order(p, q)
    n = _least(q)
    if order(x, q) in (-1, 0) or _one_more_is_enough(x, b, q) or _few_steps(x, b, q):
        return -1
    if order(p, y) in (0, 1):
        return 1
    whole = sizes.number(q) is not None and n < sizes.MANY
    if reaches(b, a + 1, n):                                 # f_b(n) is at least f_(a+1)(n), which is f_a, n times
        found = order(p, _times(a, min(n - 1, 30), q))
        if b == a + 1 and whole and n <= 31:
            return found
        if found == -1:
            return -1
    if not whole or n < 2:
        return None
    if b.is_successor():
        return order(x, _times(b._before(), n, q)) if n <= 31 else None
    b = _quick_step(b, n)
    return order(x, (2, b, q)) if b is not None else None


def _times(a, times, y):
    """f_a, this many times."""
    for _ in range(times):
        y = 2, a, y
    return y


def _one_more_is_enough(x, b, q):
    """Is x made from f_b(r) with r < q, by functions of lower levels? f_b(r + 1) is above all of that."""
    levels = []
    while x[0] == 2 and x[1] < b:
        levels.append(x[1])
        x = x[2]
    if x[0] != 2 or x[1] != b or not levels:
        return False
    return _one_more_covers(levels, b, x[2]) and order(x[2], q) == -1


def _few_steps(x, b, q):
    """Is x fewer than n functions of a number that is at most q, where f_b(q) is at least n of the highest of them?"""
    levels = []
    while x[0] == 2 and x[1] < b:
        levels.append(x[1])
        x = x[2]
    n = _least(q)
    return bool(levels) and len(levels) < n and all(weight(a) < n for a in levels) and reaches(b, max(levels) + 1, n) \
        and order(x, q) in (-1, 0)


def _one_more_covers(levels, b, r):
    """Is f_b(r + 1) surely above these functions of f_b(r)?"""
    if b.is_successor():
        before = b._before()
        return all(a < before for a in levels)
    n = _least(r)
    return all(a < b and weight(a) < n for a in levels)


def _with_lower(x, y):
    """The order of a size x that doesn't start with 2, and y, which does."""
    _, b, q = y
    if q[0] == 2:
        return -1 if order(x, q) in (-1, 0) else None
    if b._coefficients() is not None:
        if sizes.compare(x, grow(b, q, -1)) < 0:
            return -1
        return 1 if sizes.compare(x, grow(b, q, 1)) > 0 else None
    # All levels in x are below w**d, so x < F_(w**d)(10) <= f_(w**d)(13)
    d = len(x[1]) if x[0] == 1 else 1
    n, top = _least(q), _power(Ordinal(d))
    if n >= 13 and reaches(b, top, n):
        return -1
    if n >= 3 and reaches(b, top + 1, n) or n >= 4 and b > TOWER and d < sizes.MANY:
        return -1                                            # f_(w**d) of a number above 13
    if n >= 3 and b >= TOWER and d <= 2:                     # steps with 3 lead to w^w, and with 4 to w^w + 1
        return -1
    return None


# ---------------------------------------------------------------------------
# Cascading-E: #^X is a limit if X is one. Its level adds w^X, and a row of k # adds w^(k - 1)
# ---------------------------------------------------------------------------

def cascade_level(before):
    """The level of the last entry, behind these (entry, delimiter)."""
    level = Ordinal(1)
    for _, marks in before:
        level = level + _power(Ordinal(marks - 1) if isinstance(marks, int) else marks)
    return level


def simple_marks(marks):
    """A finite delimiter as an int."""
    return int(marks) if isinstance(marks, Ordinal) and marks.is_finite() else marks


def _closer(bound):
    """A bound that follows the rules for up to 60 steps, or else one without them."""
    try:
        return bound([60])
    except Unknown:
        return bound([-300])


def cascade(base, before, last, to, left=None):
    """E[base] with these entries, where a delimiter is an int, for a row of #, or an infinite Ordinal X, for #^X.

    With level L of the last entry n, it lies between f_L(n - 2) and f_L(n + 2), if the others are 3 or more.
    If n is small, it is better to follow the rules."""
    from . import growth
    if left is None:
        return _closer(lambda left: cascade(base, before, last, to, left))
    left[0] -= 1
    for i, (entry, marks) in enumerate(before):
        if entry == 1 and marks != 1:
            before, last = before[:i], sizes.small(1)
            break
    if all(isinstance(marks, int) for _, marks in before):
        return growth.hyper_e(base, before, last, to)
    n = sizes.number(last)
    entry, marks = before[-1]
    if n == 1:
        return cascade(base, before[:-1], sizes.small(entry), to, left)
    limit = isinstance(marks, Ordinal) and marks.is_limit()
    if entry == 2 and marks != 1 and (n == 2 or isinstance(marks, Ordinal)):        # 2 & 2 is 2#2, and so is 2 #^# n
        return cascade(base, before[:-1] + ((2, 1),), sizes.small(2), to, left)
    if n is not None and n <= SMALL and left[0] > -300:
        n = int(n)
        if marks == 1:
            value = sizes.small(entry)
            for _ in range(n):
                value = cascade(base, before[:-1], value, to, left)
            return value
        if left[0] > 0:
            if limit:
                return cascade(base, before[:-1] + ((entry, simple_marks(marks.step(n))),), sizes.small(entry), to, left)
            less = marks - 1 if isinstance(marks, int) else marks._before()
            return cascade(base, before[:-1] + ((entry, less),) * (n - 1), sizes.small(entry), to, left)
        if to < 0 and entry > 2:
            before = before[:30]                             # fewer entries never make it larger
            return cascade(base, before[:-1] + ((before[-1][0], 1),), sizes.small(3), to, left)
    if to > 0:
        top = last
        for x in [base] + [sizes.small(x) for x, _ in before]:
            if sizes.compare(x, (0, 0, Num(sizes.MANY))) >= 0:
                top = sizes.larger(top, x)
        return grow(cascade_level(before), sizes.plus(top, 2, to), to)
    two = next((i for i, (x, marks) in enumerate(before) if x == 2 and marks != 1), None)
    if two is not None:                                      # what is behind it may hardly matter
        return cascade(base, before[:two], sizes.small(2), to, left)
    return grow(cascade_level(before), sizes.plus(last, -2, to), to)


# ---------------------------------------------------------------------------
# Arrays with entries at positions: 0, 1, 2, ... in the first row, w, w + 1, ... in the second one,
# w^2 in the next plane, and so on
# ---------------------------------------------------------------------------

def prime_block(end, p):
    """The positions before `end` in its prime block, the last ones first. It has p entries in place of each endless row, p rows
    in place of each plane, and so on, also in the exponents."""
    while end.terms:
        *front, (e, c) = end.terms
        rest = Ordinal(tuple(front) + (((e, c - 1),) if c > 1 else ()))
        for x in _below_power(e, p):
            yield rest + x
        end = rest


def _below_power(e, p):
    if not e.terms:
        yield Ordinal(0)
        return
    if e.is_limit():
        e = next(prime_block(e, p)) + 1
    before = e._before()
    for d in range(p - 1, -1, -1):
        for x in _below_power(before, p):
            yield _power(before) * d + x


def block_size(end, p):
    """How many positions prime_block gives, or anything above CELLS if that is too many."""
    count = 0
    for e, c in end.terms:
        tail = int(e.terms[-1][1]) if e.is_successor() else 0
        rest = Ordinal(e.terms[:-1]) if tail else e
        power = tail + (block_size(rest, p) if rest.terms else 0)
        count += c * p ** min(power, CELLS)
        if count > CELLS:
            break
    return count


def _some_of_block(end, p):
    """A few positions of a prime block that matter most."""
    *front, (e, c) = end.terms
    if e.is_limit():
        e = max(_some_of_block(e, p)) + 1
    rest = Ordinal(tuple(front) + (((e, c - 1),) if c > 1 else ()))
    return [rest + _power(e._before()) * d for d in range(1, p)] if e.terms else [rest]


def array_level(cells):
    """The level of the second entry, for {position: entry}."""
    places = sorted((k for k in cells if k > 2), reverse=True)
    level = Ordinal(tuple((k if k.terms[0][0].terms else k - 2, cells[k] - 1) for k in places if cells[k] > 1))
    return level + (cells.get(Ordinal(2), 1) - (1 if places and places[-1].is_limit() else 0))


def spatial(b, p, cells, to, left=None):
    """An array with base b and prime p, and sizes at positions from 2 on.

    With its level L it lies between f_L(p - 3) and f_L(p + 2). If p is small, it is better to follow the rules."""
    from . import growth
    if left is None:
        return _closer(lambda left: spatial(b, p, cells, to, left))
    left[0] -= 1
    cells = {k: x for k, x in cells.items() if sizes.number(x) != 1}
    if sizes.number(b) == 1 or sizes.number(p) == 1:
        return b
    if all(k.is_finite() for k in cells):
        return _linear(b, p, cells, to)
    if sizes.number(b) == 2:
        return sizes.small(4)
    huge = [k for k, x in cells.items() if sizes.number(x) is None or sizes.number(x) >= sizes.MANY]
    if huge:
        place = max(huge)
        above = array_level({k: int(sizes.number(x)) for k, x in cells.items() if k > place} | {Ordinal(2): 1})
        level = Ordinal(tuple(t for t in above.terms if t[0].terms)) + _power((place - 2) + 1)
        top = cells[place]
        if to > 0:
            for x in [b, p] + [cells[k] for k in huge]:
                top = sizes.larger(top, x)
        return grow(level, sizes.plus(top, 2 if to > 0 else -4, to), to)
    whole = {k: int(sizes.number(x)) for k, x in cells.items()}
    n = sizes.number(p)
    if n is not None and n <= SMALL and left[0] > 0:
        return _by_rules(b, int(n), whole, to, left)
    if to > 0:
        top = sizes.larger(b, p) if sizes.compare(b, (0, 0, Num(sizes.MANY))) >= 0 else p
        return grow(array_level(whole), sizes.plus(top, 2, to), to)
    if n is not None and n <= SMALL and left[0] > -300:       # fewer entries never make it larger
        return spatial(b, p, {k: x for k, x in cells.items() if k.is_finite()}, to, left)
    return grow(array_level(whole), sizes.plus(p, -3, to), to)


def _by_rules(b, p, cells, to, left):
    """Takes 1 from the pilot, the first entry after the prime that isn't 1, p - 1 times."""
    pilot = min(cells)
    less = {k: sizes.small(x - (k == pilot)) for k, x in cells.items()}
    if pilot == 2:
        value = b
        for _ in range(p - 1):
            value = spatial(b, value, less, to, left)
        return value
    if pilot.is_limit():
        block = _filled(pilot, p, b, to)
        if block is None:
            return grow(array_level(cells), sizes.plus(sizes.small(p), 2, to), to)
        return spatial(b, b, {**less, **block}, to, left)
    copilot, value = pilot._before(), b
    for k in range(2, p + 1):
        block = _filled(copilot, k, b, to)
        if block is None:
            return grow(array_level(cells), sizes.plus(sizes.small(p), 2, to), to)
        value = spatial(b, b, {**less, **block, copilot: value}, to, left)
    return value


def _filled(end, p, b, to):
    """The entries of a prime block. If there are too many, only some of them, or None for an upper bound."""
    if block_size(end, p) <= CELLS:
        found = prime_block(end, p)
    elif to > 0:
        return None
    else:
        found = _some_of_block(end, p) + [Ordinal(k) for k in range(2, p)]
    return {k: b for k in found if k >= 2}


def _linear(b, p, cells, to):
    """An array with just one row."""
    from . import growth
    if not cells:
        return growth.power(b, p, to)
    row = [cells.get(Ordinal(k), sizes.small(1)) for k in range(2, int(max(cells)) + 1)]
    numbers = [sizes.number(x) for x in row]
    if len(row) == 1:
        return growth.arrows(b, row[0] if numbers[0] is None or numbers[0] >= sizes.MANY else int(numbers[0]), p, to)
    if any(x is None or x >= sizes.MANY for x in numbers):
        return growth.huge_array([b, p] + row, to)
    level = (int(numbers[0]),) + tuple(int(x) - 1 for x in numbers[1:])
    return growth.array(b, sizes.trimmed(level), p, to)
