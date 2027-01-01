"""Bounds for values that are too large to work out: up-arrows, arrays, Hyper-E and f_a(n).

Each function takes sizes (see sizes.py) and `to`: with -1 its answer is at most the true value, and
with 1 at least that. For a base a, the steps go up from a until the number is so large that a base
of 10 gives nearly the same. The rest of the steps are then done at once.
"""

from functools import lru_cache, wraps

from ..core.num import Num
from ..core.functions import ceil, floor, ln, pi
from .sizes import (
    MANY, OMEGA, add_small, apply, compare, down, jump, larger, level_before, moved, nudged, number,
    pair_of, plain, plus, size, small, smaller, square, step_to, trimmed, twice, up, _nudge)

__all__ = []

HUGE = (0, 2, Num(6))                 # 10^^6. From here on, the base hardly matters
DEEP = 200                            # the most levels that are followed one by one
DEEP_REAL = 50                        # and for real numbers
SOME = 10
STEPS = 20000                         # and the most steps, for bases with slow growth
SLOW = "this base grows too slowly to work that out"

# Another base than 10 changes a huge x by less than taking its square does, and on the scale of
# sizes x and its square are nearly the same. So square(x) is a bound that hardly loses anything.


def _remembered(f):
    """Keeps the last answers, because one number asks for the same smaller ones again and again."""
    @lru_cache(maxsize=2000)
    def kept(digits, *args):
        return f(*args)

    @wraps(f)
    def inner(*args):
        return kept(Num.precision, *args)
    return inner


def power(a, y, to):
    """a**y for a >= 1 and y >= 0."""
    base, x = number(a), number(y)
    if base == 1 or x == 0:
        return small(1)
    if base is not None and x is not None and x < 1000 and base < Num(10) ** 1000:
        value = base ** x
        return size(plain(value if base.is_integer() and x.is_integer() and value < Num(10) ** 60
                          else nudged(value, to)))
    if pair_of(a) is None or pair_of(y) is None:
        if x is not None and x < 1:
            return small(1) if to < 0 else a
        top = larger(a, y)
        return top if to < 0 else moved(top, to)
    logs = down(1, pair_of(a), to)
    return size(up(1, _times(pair_of(y), logs, to), to))


def _times(x, y, to):
    """x*y for pairs."""
    if x[0] == y[0] == 0:
        return plain(nudged(x[1] * y[1], to))
    if (0, Num(1)) in (x, y):
        return y if x == (0, Num(1)) else x
    x, y = sorted((down(1, x, to), down(1, y, to)))
    return up(1, _plus(x, y, to), to)


def _plus(x, y, to):
    """x + y for pairs, x <= y."""
    if x[0] == y[0] == 0:
        return plain(nudged(x[1] + y[1], to))
    if to < 0:
        return (y[0], nudged(y[1], -1)) if x[0] == 0 and x[1] < 0 else y
    return pair_of(twice(size(y), 1))


def product(x, y, to):
    """x*y for sizes of 1 or more."""
    if pair_of(x) is None or pair_of(y) is None:
        top = larger(x, y)
        return top if to < 0 else moved(top, to)
    return size(_times(pair_of(x), pair_of(y), to))


def total(x, y, to):
    """x + y for sizes of 0 or more."""
    x, y = smaller(x, y), larger(x, y)
    if pair_of(y) is None:
        return y if to < 0 else moved(y, to)
    return size(_plus(pair_of(x), pair_of(y), to))


def factorial(low, high, to):
    """x! for an x between these sizes, of which high can be None. It goes down from 0! = 1 to 0.8856... and then up."""
    if number(low) is None or number(low) >= 1:
        return _factorial(high if to > 0 else low, to)
    from ..special.gamma_family import gamma
    x, y = number(low), None if high is None else number(high)
    inside = y is not None and y < 1
    ends = [small(nudged(gamma(v + 1), to)) for v in ([x, y] if inside else [x])]
    if to > 0:
        return larger(*ends) if inside else _factorial(high, to)
    return ends[0] if x > Num("0.47") else ends[1] if inside and y < Num("0.46") else small(Num("0.8856"))


def _factorial(x, to):
    """x! for a size x of 1 or more, by Stirling's series."""
    n, pair = number(x), pair_of(x)
    if pair is None:
        return x if to < 0 else moved(x, to)
    if n is not None and n < 100:
        from ..special.gamma_family import gamma
        value = gamma(n + 1)
        return size(plain(value if n.is_integer() else nudged(value, to)))
    if n is not None:
        # The true sum is between any two partial sums that follow each other.
        rest = 1 / (12 * n) - 1 / (360 * n ** 3) + 1 / (1260 * n ** 5) - (0 if to > 0 else 1 / (1680 * n ** 7))
        logs = (n * ln(n) - n + ln(2 * pi() * n) / 2 + rest) / ln(Num(10))
        return size(up(1, plain(nudged(logs, to)), to))
    # Between (x/10)**x and x**x
    logs = down(1, pair, to)
    return size(up(1, _times(pair, add_small(logs, -1, to) if to < 0 else logs, to), to))


# ---------------------------------------------------------------------------
# a with k up-arrows and y
# ---------------------------------------------------------------------------

class _Steps:
    """Counts the steps for one number, so that nothing goes on for hours."""

    left = STEPS
    inside = False


def _count_steps(f):
    @wraps(f)
    def inner(*args):
        if _Steps.inside:
            _Steps.left -= 1
            if _Steps.left < 0:
                raise ValueError(SLOW)
            return f(*args)
        _Steps.inside, _Steps.left = True, STEPS
        try:
            return f(*args)
        finally:
            _Steps.inside = False
    return inner


@_count_steps
@_remembered
def arrows(a, k, y, to):
    """a with k up-arrows and y, for a >= 1 and y >= 0. k can be a size too."""
    if isinstance(k, tuple):
        n = number(k)
        if n is None or n >= MANY:
            return _many_arrows(a, k, y, to)
        k = int(n)
    base, x = number(a), number(y)
    if k == 1 or base == 1 or x is not None and x <= 1:
        return power(a, y, to)
    if base == 2 and x == 2:
        return small(4)
    if pair_of(a) is None or pair_of(y) is None or k > DEEP \
            or k > DEEP_REAL and any(v is not None and not v.is_integer() for v in (base, x)):
        return _far_arrows(a, k, y, to)
    if base is not None and base >= 2:
        for j in range(SOME, k, SOME):             # remembered, so that nothing goes many levels down at once
            arrows(a, j, small(4) if base == 2 else a, to)
    if x is None:
        if base is None or base >= 2:
            top = y if base is not None and base <= 10 else larger(a, y)
            return apply((k,), square(top if to > 0 else y, to), to)
        steps, value = None, a
    else:
        steps = ceil(x) - 1
        value = power(a, small(x - steps), to)
    done = 0
    while steps is None or done < steps:
        if compare(value, HUGE) >= 0 and compare(value, a) >= 0:
            if steps is None:                      # it does grow, so y decides
                return apply((k,), square(y, to), to)
            level = down(k, pair_of(value), to)
            return size(up(k, _shifted(level, steps - done, to), to))
        after = arrows(a, k - 1, value, to)
        old, new = number(value), number(after)
        if new is not None and base is not None and base < 2 and new - old <= new * _nudge() * 100:
            return size(plain(nudged(new, to)))    # it stays below a limit
        value, done = after, done + 1
    return value


def _shifted(level, m, to):
    """level + m, and a bit for the base."""
    if level[0]:
        return add_small(level, m, to)
    return plain(nudged(level[1] + m, to))


def _whole(x, to):
    n = number(x)
    return x if n is None else small(floor(n) if to < 0 else ceil(n))


def _snapped(x, to):
    """A closer bound, for a true value that is a whole number."""
    n = number(x)
    return x if n is None or n >= MANY else small(ceil(n) if to < 0 else floor(n))


def _far_arrows(a, k, y, to):
    """For more arrows than can be followed, or an a or y at an infinite level."""
    base = number(a)
    if base is not None and base < 2:
        if k > DEEP:
            raise ValueError(SLOW)
        limit = arrows(a, k, (0, 3, Num(10)), to)
        return limit if compare(limit, HUGE) < 0 else apply((k,), y, to)
    a, y = _whole(a, to), _whole(y, to)          # these grow with a and y
    base, x = number(a), number(y)
    if x == 1:
        return a
    if base == 2:
        if x == 2:
            return small(4)
        if to < 0:
            return apply((k - 1,), small(2), to) if x == 3 else apply((k,), plus(y, -2, to), to)
    if x == 2:                                      # a, k arrows, 2 is a, k - 1 arrows, a
        return arrows(a, k - 1, a, to) if k <= DEEP else _far_arrows(a, k - 1, a, to)
    if to < 0:
        value = apply((k,), y if base is None or base >= 10 else plus(y, -1, to), to)
        return larger(value, larger(a, y))
    if base is not None and base <= 10:
        return apply((k,), y, to)
    if compare(a, apply((k,), small(2), -1)) < 0:
        return apply((k,), plus(y, 1, to), to)
    return apply((k,), square(larger(a, y), to), to)


def _many_arrows(a, k, y, to):
    """For a number of arrows k that is itself a huge size."""
    if number(a) is not None and 1 < number(a) < 2:
        raise ValueError(SLOW)
    if compare(y, small(1)) <= 0:
        return power(a, y, to)
    a, y = _whole(a, to), _whole(y, to)
    base, x = number(a), number(y)
    if base == 1 or x == 1:
        return a
    if base == 2 and x == 2:
        return small(4)
    if to < 0:
        value = apply(OMEGA, plus(k, -3, to), to)
        return larger(value, larger(a, y))
    top = larger(a, y)
    if compare(top, apply(OMEGA, k, -1)) < 0:
        return apply(OMEGA, plus(k, 1, to), to)
    return apply(OMEGA, square(top, to), to)


# ---------------------------------------------------------------------------
# Arrays: {a, y, c, d, ...} is level (c, d - 1, ...) for base a
# ---------------------------------------------------------------------------

def _work(a, n):
    """About how many steps it takes to go down from level a, n at a time."""
    result, power_ = 0, 1
    for c in a:
        result += c * power_
        power_ *= n
        if result > DEEP:
            return result
    return result


def array(a, level, y, to):
    """{a, y, c, d, ...} for whole a and y, at a level with ordinary whole coefficients."""
    if len(level) == 1:
        return arrows(a, level[0], y, to)
    a, y = _snapped(a, to), _snapped(y, to)
    base, n = number(a), number(y)
    if base == 1 or n == 1:
        return a
    if base == 2:
        return small(4)
    if base is None or n is None or base >= MANY or n >= MANY or _work(level, int(base)) > DEEP:
        return _far_array(a, level, y, to)
    if not level[0]:
        return array(a, step_to(level, int(n)), a, to)
    before = level_before(level)
    value = array(a, before, a, to)
    return _repeated(before, value, int(n) - 2, to,
                     lambda x: _far_array(a, before, x, to))


def _repeated(level, value, times, to, step):
    """Does a step at this level a number of times, for a value that is HUGE."""
    done = 0
    while done < times:
        if done > 12:
            rest = jump(level, value, times - done, to)
            if rest is not None:
                return moved(rest, to)
        value, done = step(value), done + 1
    return value


def _far_array(a, level, y, to):
    base, n = number(a), number(y)
    if n == 1:
        return a
    if n == 2:
        before = level_before(level) if level[0] else step_to(level, 2)
        return array(a, before, a, to)
    if to < 0:
        return larger(apply(level, plus(y, -1, to), to), larger(a, y))
    if base is not None and base <= 10:
        return apply(level, y, to)
    if base is not None and base < MANY:
        return apply(level, plus(y, 2, to), to)
    return apply(level, square(larger(a, y), to), to)


def huge_array(sizes, to):
    """An array with a huge number after its second one."""
    a, y = sizes[:2]
    if number(a) == 1 or number(y) == 1:
        return a
    if number(a) == 2 and number(y) == 2:
        return small(4)
    place = max(i for i, x in enumerate(sizes) if i > 1 and (number(x) is None or number(x) >= MANY))
    if number(a) == 2 and len(sizes) > 3:
        return small(4)
    level = trimmed([int(number(x)) - 1 for x in sizes[place + 1:]])
    above = list(level) or [0]
    above[0] += 1
    level = (0,) * (place - 1) + tuple(above)
    if to < 0:
        return apply(level, plus(sizes[place], -4, to), to)
    top = sizes[0]
    for i, x in enumerate(sizes):
        if i != place:
            top = larger(top, x)
    if compare(top, apply(level, sizes[place], -1)) < 0:
        return apply(level, plus(sizes[place], 2, to), to)
    return apply(level, square(larger(top, sizes[place]), to), to)


# ---------------------------------------------------------------------------
# Hyper-E: a list of (entry, how many # come after it), and the last entry
# ---------------------------------------------------------------------------

def hyper_e_level(before):
    """The level of the last entry, behind these."""
    level = [1]
    for _, marks in before:
        if marks == 1:
            level[0] += 1
        else:
            level += [0] * (marks - len(level))
            level[:marks - 1] = [0] * (marks - 1)
            level[marks - 1] += 1
    return tuple(level)


@_remembered
def hyper_e(base, before, last, to):
    """E[base] with a tuple of these entries, for a base of 2 or more."""
    if not before:
        return power(base, last, to)
    for i, (entry, marks) in enumerate(before):
        if entry == 1 and marks > 1:                 # everything behind it is 1 # 1 # ... # 1
            return hyper_e(base, before[:i], small(1), to)
    if all(entry == 1 for entry, _ in before):
        return arrows(base, len(before) + 1, last, to)
    level = hyper_e_level(before)
    n = number(last if len(level) == 1 else _snapped(last, to))
    entry, marks = before[-1]
    if n is None or n >= MANY:
        return _far_hyper_e(base, before, level, last, to)
    most = max([int(x) for x, _ in before] + [int(n)] * (marks > 1))
    if len(before) > DEEP or len(level) > 1 and _work(level, most) > DEEP:
        return _far_hyper_e(base, before, level, last, to)
    n = int(n)
    if marks > 1:
        return hyper_e(base, before[:-1] + ((entry, marks - 1),) * (n - 1), small(entry), to)
    for i in range(SOME, len(before), SOME):
        hyper_e(base, before[:i], small(before[i][0]), to)
    value, done = small(entry), 0
    big = small(max([Num(1)] + [Num(x) for x, _ in before]))
    while done < n:
        if compare(value, HUGE) >= 0 and compare(value, base) >= 0 and compare(value, big) >= 0:
            if len(level) == 1:
                x = down(level[0], pair_of(value), to)
                return size(up(level[0], _shifted(x, n - done, to), to))
            rest = jump(level_before(level), value, n - done, to) if done > 12 else None
            if rest is not None:
                return moved(rest, to)
        value, done = hyper_e(base, before[:-1], value, to), done + 1
    return value


def _far_hyper_e(base, before, level, last, to):
    top, n = last, number(last)
    if to > 0:
        for entry, _ in before:
            top = larger(top, small(entry))
        top = larger(top, base)
        if len(level) > 1 and n is not None and not level[0] \
                and compare(top, apply(level, last, -1)) < 0:
            return apply(level, plus(last, 2, to), to)
        return apply(level, square(top, to), to)
    if compare(last, HUGE) >= 0:
        return apply(level, square(last, to), to)
    if n is None or n > 5:
        return apply(level, plus(last, -4, to), to)
    return larger(small(max(entry for entry, _ in before)), last)


# ---------------------------------------------------------------------------
# The fast-growing hierarchy
# ---------------------------------------------------------------------------

def fast_growing(level, n, to):
    """f_level(n) for a level below w**w and a whole n."""
    if n[0] == 2:
        from .beyond import grow, level_ordinal
        return grow(level_ordinal(level), n, to)
    n = _snapped(n, to)
    x = number(n)
    if x == 0:
        return small(0 if level else 1)
    if not level:
        return plus(n, 1, to)
    if x == 1:
        return small(2)
    if len(level) == 1:
        return _finite_growing(level[0], n, to)
    if x is None or x >= MANY or _work(level, int(x)) > DEEP:
        # For whole n below MANY, f_a(n) is at most F_a(n + 2), and from 13 on at least F_a(n), or F_w(n - 1) for a = w
        if to < 0:
            less = 3 if x is None or x < 13 or x >= MANY else int(level == OMEGA)
            return apply(level, plus(n, -less, to), to) if x is None or x > 3 else n
        return apply(level, square(n, to) if x is None or x >= MANY else plus(n, 2 if level[0] else 1, to), to)
    if not level[0]:
        return fast_growing(step_to(level, int(x)), n, to)
    before = level_before(level)
    value = fast_growing(before, n, to)

    def step(y):
        if compare(y, HUGE) < 0:
            return fast_growing(before, y, to)
        return apply(before, plus(y, -3, to) if to < 0 else square(y, to), to)
    return _repeated(before, value, int(x) - 1, to, step)


@_remembered
def _finite_growing(k, n, to):
    x = number(n)
    if k == 1:
        return product(n, small(2), to)
    if k == 2:
        return product(n, power(small(2), n, to), to)
    if x is None and compare(n, HUGE) >= 0:
        return apply((k - 1,), square(n, to), to)
    if x is None:
        n = square(n, to)
        return apply((k - 1,), n, to)
    for j in range(SOME, min(k, DEEP + 1), SOME):
        _finite_growing(j, n, to)
    if k > DEEP:
        if to > 0:
            return apply((k - 1,), small(3 * x), to)
        return _far_arrows(small(2), k - 2, small(8), to) if x == 2 else _far_arrows(small(2), k - 1, n, to)
    value, done = n, 0
    while done < x:
        if compare(value, HUGE) >= 0:
            level = down(k - 1, pair_of(value), to)
            return size(up(k - 1, _shifted(level, x - done, to), to))
        value, done = _finite_growing(k - 1, value, to), done + 1
    return value
