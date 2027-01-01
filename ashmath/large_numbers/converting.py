"""From one notation for large numbers to another."""

from ..core.num import Num
from . import beyond, sizes
from .large_number import (
    LargeNumber, _entry, _is_epsilon_in, _simplest, _space_steps, _row, _tower_on, array, arrows, growing, graham, hyper_e,
    spaced_array)
from ..ordinal_theory.ordinals import Ordinal, _power

__all__ = ["Conversion", "convert_notation"]

NAMES = {"beaf": "beaf", "array": "beaf", "bowers": "beaf", "hyper-e": "hyper-e", "e": "hyper-e", "cascading-e": "hyper-e",
         "fgh": "fgh", "fast-growing": "fgh", "arrows": "arrows", "arrow": "arrows", "knuth": "arrows"}


class Conversion:
    """A number in another notation, as convert_notation gives it.

    Parameters
    ----------
    lower, upper : LargeNumber
        Two numbers in the notation, with the number between them. They are the same if it is exact.
    nearest : LargeNumber, optional
        A number in the notation that is about the same.

    See Also
    --------
    convert_notation : Makes these.

    Examples
    --------
    >>> c = convert_notation("3^^^3", "beaf")
    >>> c.exact, c.lower
    (True, LargeNumber('{3, 3, 3}'))
    >>> c = convert_notation("G", "beaf")
    >>> c.exact, c.lower, c.upper
    (False, LargeNumber('{3, 65, 1, 2}'), LargeNumber('{3, 66, 1, 2}'))
    """

    __slots__ = {"lower": "The largest number of this form that is sure to be at most the number.",
                 "upper": "The smallest that is sure to be at least the number, or None if none is known.",
                 "nearest": "One that is about the same, or None if there are only bounds."}

    def __init__(self, lower, upper, nearest=None):
        self.lower = lower
        self.upper = upper
        self.nearest = nearest

    @property
    def exact(self):
        """Is it exactly the same number?"""
        return self.lower is self.upper

    def __str__(self):
        if self.exact:
            return str(self.lower)
        if self.nearest is not None:
            return f"about {self.nearest}"
        if self.upper is None:
            return f"at least {self.lower}"
        return f"between {self.lower} and {self.upper}"

    def __repr__(self):
        return f"<{self}>"


def convert_notation(x, notation, base=None):
    """Write a number in another notation for large numbers.

    Parameters
    ----------
    x : number, str or LargeNumber
        The number, of 1 or more. Text can be in any notation that LargeNumber reads.
    notation : str
        "hyper-e" for extended Hyper-E and Cascading-E, "beaf" for arrays, "arrows" for Knuth's up-arrows, or "fgh"
        for the fast-growing hierarchy.
    base : int, optional
        The base to use, 3 or more. If you leave it out, it is the base of x, or 10. The fast-growing
        hierarchy has none.

    Returns
    -------
    Conversion
        With ``.lower`` and ``.upper``, and ``.exact`` that says whether they are the same. If the
        number can be written with a real entry, ``.nearest`` is about the same.

    Raises
    ------
    ValueError
        If the notation isn't one of these, the base is below 3, or x is too large for the notation. Arrows
        end before numbers like Graham's, and arrays and Cascading-E before level epsilon_0 of the fast-growing hierarchy.

    See Also
    --------
    LargeNumber : Reads all of them, and compares them.

    Notes
    -----
    Most numbers have no exact form in another notation. The two bounds are then the closest of one simple
    form, with only one number different, and both are sure. Numbers are inside each other at most twice in it,
    so that you can read it, also where a longer form would be closer. An exact answer is
    found when a rule gives it, as {a, b, c} is a with c arrows and b.

    Examples
    --------
    >>> convert_notation("3^^^4", "beaf"), convert_notation("3^^^4", "hyper-e")
    (<{3, 4, 3}>, <E[3]1#1#4>)
    >>> convert_notation("3^^^4", "hyper-e", base=10)
    <about E1#2.0453#3>
    >>> convert_notation("E100#100##100", "beaf")
    <between {10, 101, 101} and {10, 102, 101}>
    >>> convert_notation("G", "fgh")
    <between f_{w + 1}(63) and f_{w + 1}(64)>
    >>> convert_notation("f_{w^2}(4)", "beaf")
    <between {10, 4, 4, 4} and {10, 5, 4, 4}>
    >>> convert_notation("E100#^#^#100", "fgh")
    <between f_{w^(w^w)}(98) and f_{w^(w^w)}(102)>
    """
    x = _entry(x, "convert_notation")
    name = NAMES.get(str(notation).lower().replace("_", "-").replace(" ", "-"))
    if name is None:
        raise ValueError(f"no notation is called {notation!r}: use 'hyper-e', 'beaf', 'arrows' or 'fgh'")
    if base is not None and (not isinstance(base, int) or base < 3):
        raise ValueError("the base must be a whole number of 3 or more")
    if x.value is not None and x.value < 1:
        raise ValueError("convert_notation needs a number of 1 or more")
    exact = _exact(x, name, base)
    if exact is not None:
        return Conversion(exact, exact)
    found = _nearest(x, name) if base in (None, 10) else None
    return _between(x, name, base or _own_base(x)) if found is None else found


def _own_base(x):
    """The base in the definition of x, if it's a whole number of 3 or more, or 10."""
    if x.kind == "graham":
        return 3
    if x.kind in ("arrows", "beaf", "hyper_e", "space"):
        base = x.args[0].value
        if isinstance(base, int) and 3 <= base < 1000:
            return base
    return 10


# ---------------------------------------------------------------------------
# Exact forms
# ---------------------------------------------------------------------------

def _exact(x, name, base):
    """x in this notation, or None if no rule gives it."""
    value = x.value if x.kind != "result" else None
    if x.kind == "number" and isinstance(value, int):
        power = _power_of(value, base or 10)
        if name == "hyper-e":
            return hyper_e(power[0], [], power[1]) if power else None
        if value >= 10 ** 20:                      # more digits than anyone wants to read
            return None if name == "fgh" or not power else \
                array(power) if name == "beaf" else arrows(*power, 1)
        return growing(0, value - 1) if name == "fgh" else array([value]) if name == "beaf" else x
    if name == "fgh":
        return x if x.kind == "growing" else None
    if x.kind == "graham" and x.args[0] <= 3 and name != "hyper-e":
        three = LargeNumber(3)
        inner = LargeNumber(4) if x.args[0] == 1 else _exact(graham(x.args[0] - 1), name, base)
        return None if base not in (None, 3) else \
            array([three, three, inner]) if name == "beaf" else arrows(three, three, inner)
    if x.kind == "space":
        if name == "beaf":
            return x if base in (None, x.args[0].value) else None
        a, b, cells = _space_steps(x.args[0], x.args[1], dict(x.args[2]))
        return _exact(array(_row(a, b, cells)), name, base) if all(k.is_finite() for k in cells) else None
    if x.kind == "hyper_e" and name == "hyper-e":
        return x if base in (None, x.args[0].value) else None
    entries = _as_array(x)
    if entries is None or base not in (None, entries[0].value):
        return None
    if name == "beaf":
        found = [_exact(e, name, None) if e.kind not in ("number", "beaf") else e for e in entries]
        return None if None in found else array(found)
    if len(entries) > 3:
        entries = _simplest(entries)
        if len(entries) > 3 or len(entries) == 1:
            return None
    if name == "arrows":
        found = [_exact(e, name, None) if e.kind not in ("number", "arrows") else e for e in entries]
        return None if None in found else arrows(*(found + [LargeNumber(1)] * (3 - len(found))))
    a, b = entries[:2]
    k = entries[2].value if len(entries) == 3 else 1
    if k is None or k > 20 or a.value is None or a.value < 2:
        return None
    if b.kind not in ("number", "hyper_e"):
        b = _exact(b, name, None)
    return None if b is None else hyper_e(a, [(LargeNumber(1), 1)] * (k - 1), b)


def _as_array(x):
    """The entries of an array with the same value."""
    if x.kind in ("arrows", "beaf") and len(x.args) > 1:
        return list(x.args)
    if x.kind == "graham" and x.args[0] == 1:
        return [LargeNumber(3), LargeNumber(3), LargeNumber(4)]
    if x.kind != "hyper_e" or any(not isinstance(marks, int) for _, marks in x.args[1]):
        return None
    base, before, last = x.args
    if all(entry == 1 and marks == 1 for entry, marks in before):
        return [base, last, LargeNumber(len(before) + 1)]
    if len(before) == 1 and before[0][1] == 1 and isinstance(last.value, int) and last.value <= 4 \
            and isinstance(before[0][0], int):                 # E100#2 is 10^(10^100)
        return [base, _tower_on(base, last.value - 1, before[0][0])]
    return None


def _power_of(value, base):
    n = 0
    while value > 1 and value % base == 0:
        value, n = value // base, n + 1
    return [base, n] if value == 1 and n else None


# ---------------------------------------------------------------------------
# Numbers with a real entry, in base 10
# ---------------------------------------------------------------------------

def _nearest(x, name):
    """x as F_k(y) with a real y, for a finite k."""
    if name == "fgh" or x._size(1) is None:
        return None
    pairs = [sizes.pair_of(x._size(to)) for to in (-1, 1)]
    if None in pairs or pairs[0][0] != pairs[1][0] and pairs[0][0] and pairs[1][0]:
        return None
    k = max(pairs[0][0], pairs[1][0], 1)
    with sizes._Digits():
        if k == 1:
            pairs = [sizes.down(1, pair, to) for pair, to in zip(pairs, (-1, 1))]
            if pairs[0][0] or pairs[1][0]:
                return None
        low, high = pairs[0][1], pairs[1][1]
        if k > 12 or high >= 10 ** 40 and k > 1 or low < 0:
            return None
        found = []
        for y, to in ((low, -1), ((low + high) / 2, 0), (high, 1)):
            found.append(_with_real_entry(k, y, to, name))
    return Conversion(found[0], found[2], found[1])


def _rounded(y, digits, to):
    """y to this many digits after the point, down, up or to the nearest."""
    scaled = y * 10 ** digits
    whole = int((scaled + (0 if to < 0 else Num("0.5") if to == 0 else 1)) // 1)
    return Num(whole) / 10 ** digits


def _with_real_entry(k, y, to, name):
    if k == 1 and y >= 10 ** 15:                    # 10^(10^z)
        z = _rounded(sizes.log10(y, to), 6, to)
        if name == "hyper-e":
            return hyper_e(10, [(LargeNumber(z), 1)], 2)
        return array([10, array([10, z])]) if name == "beaf" else arrows(10, arrows(10, z, 1), 1)
    if name == "beaf":
        return array([10, _rounded(y, 6, to)] + [k] * (k > 1))
    if name == "arrows":
        return arrows(10, _rounded(y, 6, to), k)
    if k == 1:
        return hyper_e(10, [], _rounded(y, 6, to))
    n = int(y // 1)                                 # F_k(n + f) is F_(k-1), n times, of 10**f
    top = _rounded(Num(10) ** (y - n), 4, to)
    return hyper_e(10, [(LargeNumber(1), 1)] * (k - 2) + [(LargeNumber(top), 1)], n)


# ---------------------------------------------------------------------------
# Bounds of one form, found by trying
# ---------------------------------------------------------------------------

_DEEPEST = 2                      # with more numbers inside each other than this, nobody can read it


def _levels(size):
    """The levels in a size, the outermost first, and a guess for the number inside."""
    levels = []
    while True:                       # each turn goes one step inwards
        if size[0] == "n":
            return levels, size[1]
        if size[0] == 1:
            levels.append(size[1])
            size = size[2]
            continue
        if size[0] == 2:
            level = size[1]
            if level.is_finite():                 # F_k is about f_(k + 1)
                level = (max(int(level) - 1, 1),)
            levels.append(level if isinstance(level, tuple) else level._coefficients() or level)
            size = size[2]
            continue
        k, y = size[1:]
        if k == 0:
            if y < 10 ** 15:
                return levels, int(y)
            k, y = 1, sizes.log10(y, 0)
        levels.append((k,))
        if y < 10 ** 30:
            return levels, int(y)
        levels.append((1,))
        return levels, int(sizes.log10(y, 0))


def _own_level(x):
    """The level w^w or more of x, and the last number, if they show in its definition."""
    if x.kind == "growing":
        level, n = x.args
    elif x.kind == "hyper_e" and any(not isinstance(marks, int) for _, marks in x.args[1]):
        level, n = beyond.cascade_level(x.args[1]), x.args[2]
    elif x.kind == "space" and all(isinstance(e.value, int) for _, e in x.args[2]):
        level, n = beyond.array_level({k: e.value for k, e in x.args[2]}), x.args[1]
    else:
        return None
    return (level, n.value) if level >= beyond.TOWER and isinstance(n.value, int) and n.value < sizes.MANY else None


def _between(x, name, base):
    own = _own_level(x)
    if own and name != "arrows" and x._size(-1)[0] == 2:
        level, n = own
        build = _form(name, base)
        with sizes._Digits():
            found = [_search(lambda m: _fits(build(level, LargeNumber(m)), x._size(to), to), n, to) for to in (-1, 1)]
        if None not in found:
            return Conversion(*(build(level, LargeNumber(m)) for m in found))
    with sizes._Digits():
        lower = _closest(x, x._size(-1), name, base, -1)
        upper = None if x._size(1) is None else _closest(x, x._size(1), name, base, 1)
    return Conversion(lower, upper)


def _form(name, base):
    """What makes a number of this notation from a level and what is inside."""
    if name == "fgh":
        def build(level, n):
            if not isinstance(level, Ordinal) and len(level) == 1:
                return growing(level[0] + 1, n)
            return growing(beyond.level_ordinal(level), n)
    elif name == "beaf":
        def build(level, n):
            if isinstance(level, Ordinal):
                return _array_at(base, level, n)
            return array([base, n, level[0]] + [c + 1 for c in level[1:]]) if level[0] \
                else _limit_array(base, level, n)
    elif name == "arrows":
        def build(level, n):
            return arrows(base, n, level[0])
    else:
        def build(level, n):
            if isinstance(level, Ordinal):
                return _cascade_at(base, level, n)
            before = []
            if len(level) == 1:
                before = [(LargeNumber(1), 1)] * (level[0] - 1)
            for place in range(len(level) - 1, 0, -1):
                before += [(LargeNumber(10), place + 1)] * level[place]
            if len(level) > 1:
                before += [(LargeNumber(10), 1)] * level[0]
            return hyper_e(base, before, n)
    return build


def _array_at(base, level, n):
    """An array with about the size of f_level(n), for a level of w^w or more."""
    _below_epsilon(level)
    cells = {2 + e: LargeNumber(c + 1) for e, c in level.terms if e.terms}
    last = min(cells)
    extra = int(level.terms[-1][1]) if level.is_successor() else 0
    if last.is_limit():                                      # {10, n (1) 2} is at the limit w^w
        cells[Ordinal(2)] = LargeNumber(extra + 1)
    elif extra:
        cells[Ordinal(2)] = LargeNumber(extra)
    else:                                                    # n goes right before the last one, and that is one less
        cells[last] = LargeNumber(int(cells[last]) - 1)
        before = last._before()
        cells[before] = n if before != 2 else n
        row = Ordinal(tuple(t for t in before.terms if t[0].terms))
        for k in range(int(before - row)):
            cells.setdefault(row + k, LargeNumber(base))
        n = LargeNumber(base)
        cells = {k: x for k, x in cells.items() if k > 1}
    return spaced_array(base, n, cells)


def _cascade_at(base, level, n):
    """Cascading-E with about the size of f_level(n), for a level of w^w or more."""
    _below_epsilon(level)
    before = []
    for e, c in level.terms:
        before += [(LargeNumber(10), int(e) + 1 if e.is_finite() else e)] * min(c, 1000)
    return hyper_e(base, before, n)


def _below_epsilon(level):
    if _is_epsilon_in(level):
        raise ValueError(f"level {level} of the fast-growing hierarchy is too large for arrays and Cascading-E, which end "
                         "below epsilon_0")


def _limit_array(base, level, n):
    """Step n on the way to a limit level is the array with n in the first place that isn't 0."""
    place = next(i for i, c in enumerate(level) if c)
    entries = [base] * (place + 1) + [n, level[place]] + [c + 1 for c in level[place + 1:]]
    while entries[-1] == 1:
        entries.pop()
    return array(entries)


def _readable(levels, guess):
    """Fewer levels, if there are too many to read. F_a(F_a(...)) and F_a(F_b(...)) for a lower b are below F_(a + 1) of a small
    number."""
    if len(levels) <= _DEEPEST:
        return levels, guess
    a, b = levels[:2]
    if a != b:                                    # a stays, and what is inside gets simpler
        return [a, _next(b)], 2
    same = next((k for k, c in enumerate(levels) if c != a), len(levels))
    return [_next(a)], same + 1


def _next(level):
    return level + 1 if isinstance(level, Ordinal) else sizes.next_level(level)


def _closest(x, size, name, base, to):
    pair = sizes.pair_of(size)
    if name == "arrows" and pair is None:
        raise ValueError(f"{x} is too large for arrows")
    if pair is not None and (name != "hyper-e" or pair[0] <= 12):
        levels, guess = [(max(pair[0], 1),)], pair[1] if pair[0] else sizes.log10(pair[1], 0)
        if guess >= 10 ** 30:
            levels, guess = levels + [(1,)], sizes.log10(guess, 0)
        guess = int(guess)
    else:
        levels, guess = _levels(size)
    outer = levels[:1]
    levels, guess = _readable(levels, guess)
    build = _form(name, base)
    while levels:
        def number(n):
            value = LargeNumber(n)
            for level in reversed(levels):
                value = build(level, value)
            return value

        def fits(n):
            return _fits(number(n), size, to)
        found = _search(fits, max(guess, 1), to)
        if found is not None:
            return number(found)
        levels, guess = levels[:-1], 10
    if to > 0:                                     # the next level of a small number is above it, or nothing is known
        found = _search(lambda n: _fits(build(_next(outer[0]), LargeNumber(n)), size, to), 3, to) if outer else None
        return None if found is None else build(_next(outer[0]), LargeNumber(found))
    simple = build(outer[0], LargeNumber(10)) if outer else LargeNumber(1)
    return simple if _fits(simple, size, to) else LargeNumber(1)


def _fits(x, size, to):
    """Is this number sure to be at most the size, or at least for to = 1?"""
    bound = x._size(-to)
    if bound is None:
        return to > 0
    try:
        return sizes.compare(bound, size) * to >= 0
    except beyond.Unknown:
        return False


def _search(fits, guess, to):
    """The largest n >= 1 that fits for to = -1, or the smallest for to = 1."""
    step, far = 1, guess * 10 ** 8             # much further on, the bounds are too far apart to decide it
    if fits(guess):                        # go on while it does
        good = guess
        while True:
            n = good - to * step
            if n < 1:
                n = 1
                if n == good or fits(n):
                    return n
                bad = n
                break
            if not fits(n):
                bad = n
                break
            good, step = n, step * 2
            if step > far:
                return guess * 10 ** 8
    else:
        bad = guess
        while True:
            n = bad + to * step
            if n < 1:
                if bad == 1 or not fits(1):
                    return None
                n = 1
            if fits(n):
                good = n
                break
            bad, step = n, step * 2
            if step > far:
                return None
    while abs(good - bad) > 1:
        middle = (good + bad) // 2
        if fits(middle):
            good = middle
        else:
            bad = middle
    return good
