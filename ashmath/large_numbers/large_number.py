"""LargeNumber: a number kept as its definition, with sure bounds for its size."""

import re

from ..core import float_functions as floats
from ..core.arithmetic import MAX_EXACT
from ..core.num import Num
from . import beyond, growth, sizes
from ..ordinal_theory.ordinals import Ordinal, _ordinal, _power, _quick_step

__all__ = ["LargeNumber"]

LIMIT = (0, 0, Num(10) ** MAX_EXACT)
SHOWN = 60                      # whole numbers with more digits than this get an exponent if they can

# What a LargeNumber can be, with its args:
#   number   value                         arrows   a, b, k (a with k up-arrows and b)
#   beaf     a, b, c, ...                  hyper_e  base, ((entry, marks), ...), last entry
#   space    a, b, ((position, entry), ...)         marks is how many #, or an infinite Ordinal X for #^X
#   growing  level, n                      graham   n
#   ackermann   m, n                       sum, product   x, y
#   factorial   x
#   result   text, and its two bounds      the answer of a function that only gives bounds


class LargeNumber:
    """A number of 0 or more that can be far too large to write down.

    It keeps the definition you give, which is exact, and works out bounds that the true value is sure
    to lie between.

    Parameters
    ----------
    value : int, float, Num, str or LargeNumber
        A number, or text in one of these notations, which can also be inside each other:

        - ``"3^4"`` is a power, ``"3^^4"`` is tetration, ``"3^^^4"`` is pentation and so on. ``↑`` works
          too, and ``"3{5}4"`` has 5 arrows. They are worked out from right to left.
        - ``"{3, 4, 2}"`` is a linear array (BEAF), with as many entries as you like. ``"{3, 4 (1) 2}"`` has two rows,
          (2) starts a new plane, and so on. ``(w)`` or ``(0, 1)`` comes after all of these, for tetrational arrays.
        - ``"E100#100##100"`` is extended Hyper-E notation, and ``"E[3]4#5"`` has base 3. ``"E10#^{8}10"`` has 8
          hyperions (#) in a row, and ``"E100#^#^#100"`` is Cascading-E.
        - ``"f_3(4)"``, ``"f_{w^2+1}(5)"``, ``"f_{e_0}(6)"`` and ``"f_{veblen(w, 0)}(7)"`` are in the fast-growing
          hierarchy, with any `Ordinal` as level.
        - ``"G"`` is Graham's number, ``"g_2"`` the second step on the way to it, and ``"A(4, 3)"`` is
          the Ackermann function.

        - ``"100!"`` and ``"(10^^10)!"`` are factorials. ``!`` comes before arrows, so ``"2^5!"`` is ``"2^(5!)"``.

        ``+``, ``*`` and brackets work too.

    Raises
    ------
    ValueError
        If the text can't be read, the number is below 0, or an array or Hyper-E number has an entry or a delimiter
        that isn't allowed there.

    See Also
    --------
    hyperoperation, beaf, graham_number, fast_growing, ackermann, factorial : Make them.
    convert_notation : Writes them in another notation.

    Notes
    -----
    ``< <= > >= ==`` compare them with each other and with ordinary numbers. The answer is certain:
    if the bounds overlap and no rule decides, it raises a ValueError instead of guessing. ``+``,
    ``*`` and ``**`` work, but there is no ``-`` or ``/``, because G - 1 and G have the same bounds.

    ``{a, b, c}`` is a with c arrows and b. The other rules for arrays are those of Jonathan Bowers: 1s
    at the end can go, ``{a, 1, ...}`` is a, and otherwise the first entry after b that isn't 1 goes
    down by 1, the one before it becomes the array with b - 1, and those between b and that become a,
    as does b.

    In Hyper-E, ``E[b]x`` is ``b**x``. A 1 at the end can go. ``... x#n`` is ``... (... x#(n-1))``, and
    ``... x##n`` is ``... x#x#...#x`` with n times x. In the same way each longer row of # repeats
    the row that is one shorter.

    Cascading-E goes on from there. In ``... x & n``, where & ends with ``*#``, & stands for n times x with the rest of & between
    them. Otherwise its last exponent goes down: ``#^#`` becomes ``#^{n}``, ``#^(X*#)`` becomes n times ``#^X`` with ``*`` between them,
    and the last entry becomes x. In a product such as ``#^#*##``, no part can be below the next one.

    The entries of an array with more dimensions have positions: 0, 1, 2, ... in the first row, w, w + 1, ... in the second,
    w^2 in the next plane, w^w after all dimensions. (k) goes on by w^k. The first entry after b that isn't 1 goes down by 1.
    If it isn't the first in its row, the one before it becomes the array with b - 1. All before these that are in the prime
    block become a, as does b. The prime block has b entries of each endless row, b rows of each endless plane, and so on, and
    b is also in the place of w in the exponents. For tetrational arrays there is no agreed definition, and this is the one here.

    Entries are whole numbers, but a and b in ``a^^b`` and ``{a, b, c}`` can be any real numbers, as in
    `hyperoperation`. So can the last entry of ``E1#1#x``, or the first of ``E2.5#3``.

    Examples
    --------
    >>> LargeNumber("3^^3") == 7625597484987
    True
    >>> LargeNumber("10^^^3") > LargeNumber("10^^1000000")
    True
    >>> LargeNumber("{3, 65, 1, 2}") < LargeNumber("G") < LargeNumber("{3, 66, 1, 2}")
    True
    >>> LargeNumber("E100##100") < LargeNumber("f_{w+1}(3)")
    True
    >>> LargeNumber("(10^^10)!") > LargeNumber("10^^11")
    True
    >>> LargeNumber("{3, 3 (1) 2}") == LargeNumber("{3, 3, 3}")
    True
    >>> LargeNumber("E100#^#^#100") < LargeNumber("f_{e_0}(5)") < LargeNumber("f_{veblen(w, 0)}(5)")
    True
    >>> LargeNumber("G").convert("fgh")
    <between f_{w + 1}(63) and f_{w + 1}(64)>
    """

    __slots__ = {"kind": 'What it was made from, such as "arrows", "beaf" or "graham".',
                 "args": "The parts it was made from.",
                 "_bounds": "Its lower and upper size, once they are needed.",
                 "_key": "The same for numbers that are known to be equal.",
                 "_value": "The number itself if it fits, or False before it is worked out."}

    def __new__(cls, value):
        if isinstance(value, LargeNumber):
            return value
        if isinstance(value, str):
            from .reading import read
            return read(value)
        value = _plain_value(value)
        return _make("number", value)

    # ---- size ----

    def _size(self, to):
        """The lower (to = -1) or upper (to = 1) bound. None is no upper bound."""
        if self._bounds is None:
            with sizes._Digits():
                bounds = _both_bounds(self)
            self._bounds = bounds
        return self._bounds[to > 0]

    @property
    def value(self):
        """The number as an int or Num, or None if it has more than 100,000 digits (or isn't known
        to Num.precision digits)."""
        if self._value is False:
            self._value = _value(self)
        return self._value

    def is_exact(self):
        """Is it known exactly? This is False only for the answers of functions such as super_log
        that have just bounds."""
        return self.kind != "result"

    def factorial(self):
        """This number's factorial, x! = 1 * 2 * ... * x. If x isn't whole, that is gamma(x + 1)."""
        return factorial_of(self)

    def convert(self, notation, base=None):
        """This number in another notation. See convert_notation."""
        from .converting import convert_notation
        return convert_notation(self, notation, base)

    # ---- comparing ----

    def _compared(self, other):
        order = _compare(self, other)
        if order is None:
            raise ValueError(f"can't tell which is larger, {self} or {other}: their bounds overlap")
        return order

    def __eq__(self, other):
        other = _large(other)
        return NotImplemented if other is None else other is not False and self._compared(other) == 0

    def __lt__(self, other):
        return self._ordered(other, lambda order: order < 0)

    def __le__(self, other):
        return self._surely_at_most(other) or self._ordered(other, lambda order: order <= 0)

    def __gt__(self, other):
        return self._ordered(other, lambda order: order > 0)

    def __ge__(self, other):
        other = _large(other)
        if other is None:
            return NotImplemented
        return other is False or other._surely_at_most(self) or self._ordered(other, lambda order: order >= 0)

    def _surely_at_most(self, other):
        """Do the bounds alone say that this is at most the other one? They can be the same size."""
        other = _large(other)
        if not other or self._size(1) is None:
            return False
        try:
            return sizes.compare(self._size(1), other._size(-1)) <= 0
        except beyond.Unknown:
            return False

    def _ordered(self, other, test):
        other = _large(other)
        if other is None:
            return NotImplemented
        return test(1 if other is False else self._compared(other))

    def __hash__(self):
        return hash(self.value) if self.value is not None else hash(self._key)

    # ---- arithmetic ----

    def __add__(self, other):
        return _joined("sum", self, other)

    __radd__ = __add__

    def __mul__(self, other):
        return _joined("product", self, other)

    __rmul__ = __mul__

    def __pow__(self, other):
        other = _large(other)
        return NotImplemented if other is None or other is False else arrows(self, other, 1)

    def __rpow__(self, other):
        other = _large(other)
        return NotImplemented if other is None or other is False else arrows(other, self, 1)

    def __bool__(self):
        return self.value != 0

    def __int__(self):
        value = self.value
        if value is None:
            raise OverflowError("this number is too large to write out")
        return int(value)

    def __float__(self):
        value = self.value
        if value is None:
            raise OverflowError("this number is too large for a float")
        return float(value)

    # ---- display ----

    def __reduce__(self):
        return _restored, (self.kind, self.args, self._key, self._bounds)

    def __str__(self):
        return _text(self)

    def __repr__(self):
        return f"<{self}>" if self.kind == "result" else f"LargeNumber('{self}')"


# ---------------------------------------------------------------------------
# Making them
# ---------------------------------------------------------------------------

def _plain_value(x):
    """An int or Num of 0 or more."""
    if isinstance(x, bool) or not isinstance(x, (int, float, Num)):
        raise TypeError(f"can't make a LargeNumber from {type(x).__name__}")
    x = x if isinstance(x, int) else Num(x)
    if isinstance(x, Num):
        if not x.is_real():
            raise ValueError("a LargeNumber must be real")
        if x.is_integer() and x < LIMIT[2]:
            x = int(x)
    if x < 0:
        raise ValueError("a LargeNumber can't be below 0")
    return x


def _large(x):
    """x as a LargeNumber, False if it's a number below 0, or None if it isn't a real number."""
    if isinstance(x, LargeNumber):
        return x
    if isinstance(x, bool) or not isinstance(x, (int, float, Num)):
        return None
    if isinstance(x, float):
        try:
            x = Num(x)
        except ValueError:
            return None
    if isinstance(x, Num) and not x.is_real():
        return None
    return False if x < 0 else _make("number", _plain_value(x))


def _make(kind, *args, key=None, bounds=None):
    new = object.__new__(LargeNumber)
    new.kind, new.args = kind, args
    new._bounds, new._value = bounds, False
    new._key = key or (kind,) + tuple(_key_of(a) if isinstance(a, LargeNumber) else a for a in args)
    return new


def _key_of(x):
    """What tells x apart from other numbers. The same for 10^3, {10, 3} and 1000."""
    value = x.value if x.kind != "result" else None
    return ("number", value) if isinstance(value, int) else x._key


def _restored(kind, args, key, bounds):
    return _make(kind, *args, key=key, bounds=bounds)


def _joined(kind, x, y):
    y = _large(y)
    if y is None or y is False:
        return NotImplemented
    if kind == "product" and 0 in (x.value, y.value):
        return LargeNumber(0)
    if x.value is not None and y.value is not None:
        value = x.value + y.value if kind == "sum" else x.value * y.value
        if value < LIMIT[2]:
            return LargeNumber(value)
    for one, other in ((x, y), (y, x)):
        if one.value == (0 if kind == "sum" else 1):
            return other
    return _make(kind, x, y, key=(kind, frozenset([_key_of(x), _key_of(y)]), _key_of(x) == _key_of(y)))


def _entry(x, what):
    """An entry as a LargeNumber."""
    if isinstance(x, str):
        x = LargeNumber(x)
    result = _large(x)
    if result is None:
        raise TypeError(f"{what} needs real numbers, not {type(x).__name__}")
    if result is False:
        raise ValueError(f"{what} can't use numbers below 0")
    return result


def _whole_entry(x, what, lowest=1):
    x = _entry(x, what)
    if not _is_whole(x):
        raise ValueError(f"{what} needs whole numbers, not {x}")
    if x.value is not None and x.value < lowest:
        raise ValueError(f"{what} needs numbers of {lowest} or more, not {x}")
    return x


def _is_whole(x):
    if x.kind == "number":
        return isinstance(x.args[0], int) or x.args[0].is_integer()
    if x.kind == "arrows":
        return _is_whole(x.args[0]) and _is_whole(x.args[1])
    if x.kind == "space":
        return True
    if x.kind in ("sum", "product", "beaf", "factorial"):
        return all(map(_is_whole, x.args))
    if x.kind == "hyper_e":
        base, before, last = x.args
        return _is_whole(base) and _is_whole(last) and all(isinstance(entry, int) for entry, _ in before)
    return x.kind != "result"


def _simplest(entries):
    """An array with the same value and as few entries as possible, for equality."""
    entries = list(entries)
    values = [x.value for x in entries]
    a, b = values[:2]
    if a == 1 or b == 1 or b == 0:
        return [_make("number", 1 if b == 0 else a)] if a is not None else entries[:1]
    if not all(isinstance(v, int) or v is None for v in values):
        return entries
    while len(entries) > 2 and entries[-1].value == 1:
        entries.pop()
    if a == 2 and len(entries) > 2 and (b == 2 or len(entries) > 3):
        return [_make("number", 4)]
    while len(entries) > 2 and entries[1].value == 2:
        place = next(i for i in range(2, len(entries)) if entries[i].value != 1)
        if entries[place].value is None:
            return entries
        entries[place] = _make("number", entries[place].value - 1)
        for i in range(1, place):
            entries[i] = entries[0]
        while len(entries) > 2 and entries[-1].value == 1:
            entries.pop()
    # {a, {a, b, c}, c - 1} is {a, b + 1, c}, also if {a, b, c} is written out
    if len(entries) in (2, 3) and isinstance(entries[1].value, int):
        a, b = entries[0].value, entries[1].value
        c = entries[2].value if len(entries) == 3 else 1
        if a is not None and c is not None and b > a:
            n, inner = 2, 0
            while inner is not None and inner < b:
                inner = _make("arrows", entries[0], _make("number", n), _make("number", c + 1), key=()).value
                n += 1
            if inner == b:
                return [entries[0], _make("number", n), _make("number", c + 1)]
    inner = _key_of(entries[1])
    if len(entries) in (2, 3) and inner[0] == "array" and len(inner) == 4 and inner[1] == _key_of(entries[0]):
        c = entries[2].value if len(entries) == 3 else 1
        if c is not None and inner[3] == ("number", c + 1) and isinstance(inner[2][1], int):
            return [entries[0], _make("number", inner[2][1] + 1), _make("number", c + 1)]
    return entries


def _array_key(entries):
    entries = _simplest(entries)
    if len(entries) == 1:
        return _key_of(entries[0])
    if len(entries) == 3 and entries[0].value == entries[1].value == 3 and entries[2]._key[0] == "graham":
        return "graham", entries[2]._key[1] + 1
    key = ("array",) + tuple(map(_key_of, entries))
    return ("graham", 1) if key == G1 else key


G1 = ("array", ("number", 3), ("number", 3), ("number", 4))


def arrows(a, b, k):
    """a with k up-arrows and b, for real a > 0 and b >= 0, and a whole k of 1 or more."""
    k = _whole_entry(k, "the number of arrows")
    a, b = _entry(a, "a hyperoperation"), _entry(b, "a hyperoperation")
    if a.value == 0:
        raise ValueError("the first number of a hyperoperation must be above 0")
    return _make("arrows", a, b, k, key=_array_key([a, b, k]))


def array(entries):
    """A linear array."""
    entries = [_entry(x, "an array") for x in entries]
    if not entries:
        raise ValueError("an array needs at least one entry")
    if len(entries) <= 3:
        if entries[0].value == 0 or entries[-1].value == 0:
            raise ValueError("an array needs numbers above 0")
        if len(entries) == 3:
            _whole_entry(entries[2], "the third entry of an array")
    else:
        for x in entries:
            _whole_entry(x, "an array with more than 3 entries")
    if len(entries) == 1:
        return _make("beaf", *entries, key=_key_of(entries[0]))
    return _make("beaf", *entries, key=_array_key(entries))


def spaced_array(a, b, cells):
    """An array with more than one row, from {position: entry} for the entries after the first two."""
    cells = {Ordinal(k): _whole_entry(x, "an array with more than one row") for k, x in cells.items()}
    a, b = (_whole_entry(x, "an array with more than one row") for x in (a, b))
    if any(_is_epsilon_in(k) for k in cells):
        raise ValueError("the positions in an array must be below epsilon_0")
    return _make("space", a, b, tuple(sorted(cells.items())), key=_space_key(a, b, cells))


def _is_epsilon_in(k):
    return bool(k.arguments) or any(_is_epsilon_in(e) for e, _ in k.terms)


def _space_key(a, b, cells):
    """The key after the steps that are easy to do: those that don't put an array inside another one."""
    a, b, cells = _space_steps(a, b, cells)
    if all(k.is_finite() for k in cells):
        return _array_key(_row(a, b, cells))
    return ("space", _key_of(a), _key_of(b)) + tuple((k, _key_of(x)) for k, x in sorted(cells.items()))


def _row(a, b, cells):
    one = _make("number", 1)
    return [a, b] + [cells.get(Ordinal(k), one) for k in range(2, int(max(cells, default=Ordinal(1))) + 1)]


def _space_steps(a, b, cells):
    for _ in range(50):
        cells = {k: x for k, x in cells.items() if x.value != 1}
        if 1 in (a.value, b.value):
            return a, _make("number", 1), {}
        if all(k.is_finite() for k in cells):
            break
        if a.value == 2:
            return a, a, {}                                  # it is always 4
        pilot, p = min(cells), b.value
        if p is None or p > 10 or cells[pilot].value is None or not (p == 2 or pilot.is_limit()):
            break
        end = pilot if pilot.is_limit() else pilot._before()
        if beyond.block_size(end, p) > beyond.CELLS:
            break
        block = list(beyond.prime_block(end, p))
        cells[pilot] = _make("number", cells[pilot].value - 1)
        cells.update({k: a for k in block + [end] * (end < pilot) if k >= 2})
        b = a
    return a, b, cells


def _cascade_steps(before, last):
    """The same number, without delimiters that are easy to get rid of."""
    before = list(before)
    for _ in range(50):
        cut = next((i for i, (x, marks) in enumerate(before) if x == 1 and marks != 1), None)
        if cut is not None:
            before, last = before[:cut], _make("number", 1)
        if not before:
            break
        entry, marks = before[-1]
        if last.value == 1:
            before, last = before[:-1], LargeNumber(entry)
        elif entry == 2 and not isinstance(marks, int):      # 2 #^# n is always 2#2
            before, last = before[:-1] + [(2, 1)], _make("number", 2)
        elif isinstance(marks, int) or last.value is None:
            break
        elif marks.is_limit() and last.value <= 30:
            before[-1], last = (entry, beyond.simple_marks(marks.step(last.value))), LargeNumber(entry)
        else:
            break
    return before, last


def hyper_e(base, before, last):
    """Hyper-E and Cascading-E, with before = [(entry, delimiter after it), ...]. A delimiter is how many # it has, or an
    infinite Ordinal X for #^X."""
    base, last = _entry(base, "Hyper-E notation"), _entry(last, "Hyper-E notation")
    if base.value is not None and base.value < 2:
        raise ValueError("Hyper-E notation needs a base of 2 or more")
    before = [(x.value if x.value is not None else x, beyond.simple_marks(marks)) for x, marks in before]
    if any(not isinstance(marks, int) and _is_epsilon_in(marks) for _, marks in before):
        raise ValueError("the delimiters of Cascading-E must be below epsilon_0")
    ones = True                               # is there nothing but 1# so far?
    for x, marks in before:
        if isinstance(x, LargeNumber):
            raise ValueError("only the last entry of Hyper-E notation can be a LargeNumber")
        if x <= 0 or not isinstance(x, int) and not (ones and marks == 1):
            raise ValueError("Hyper-E notation needs whole numbers of 1 or more")
        ones = ones and x == 1 and marks == 1
    if not ones:
        _whole_entry(last, "the last entry of Hyper-E notation")
    # the simplest form, for equality
    short, end = _cascade_steps(before, last) if any(not isinstance(m, int) for _, m in before) else (list(before), last)
    while True:
        cut = next((i for i, (x, marks) in enumerate(short) if x == 1 and marks != 1), None)
        if cut is not None:
            short, end = short[:cut], _make("number", 1)
        if not (short and end.value == 1):
            break
        end = LargeNumber(short.pop()[0])
    if all(x == 1 and marks == 1 for x, marks in short):
        key = _array_key([base, end, _make("number", len(short) + 1)])
    else:
        key = "hyper_e", _key_of(base), tuple(short), _key_of(end)
        if len(short) == 1 and short[0][1] == 1 and isinstance(end.value, int) and end.value <= 4 \
                and isinstance(short[0][0], int):                    # E100#2 is 10^(10^100)
            key = _key_of(_tower_on(base, end.value, short[0][0]))
    return _make("hyper_e", base, tuple(before), last, key=key)


def _tower_on(base, n, top):
    """n powers of base with top on top, as arrays."""
    top = LargeNumber(top)
    for _ in range(n):
        top = array([base, top])
    return top


def growing(level, n):
    """f_level(n)."""
    if isinstance(level, str):
        level = Ordinal(level)
    level = _ordinal(level)
    if level is None:
        raise TypeError("a level must be a whole number, an Ordinal or text such as 'w+1'")
    n = _whole_entry(n, "the fast-growing hierarchy", 0)
    x, steps = n.value, 0
    simple = level
    while simple.is_limit() and x is not None and steps < 100:       # f_w(5) is f_5(5)
        following, steps = _quick_step(simple, x), steps + 1
        if following is None or beyond.depth(following) > beyond.DEEPEST:
            break
        simple = following
    return _make("growing", level, n, key=("growing", simple, _key_of(n)))


def graham(n):
    return _make("graham", n, key=G1 if n == 0 else ("graham", n))


def ackermann_number(m, n):
    m, n = _whole_entry(m, "the Ackermann function", 0), _whole_entry(n, "the Ackermann function", 0)
    return _make("ackermann", m, n)


def factorial_of(x):
    """x! for any x of 0 or more."""
    return _make("factorial", _entry(x, "a factorial"))


def result(text, low, high):
    """A number that is only known to lie between these sizes."""
    return _make("result", text, low, high, bounds=[low, high])


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------

def _both_bounds(x):
    """Some rules can't go on with two sizes that they can't compare. Then there is no upper bound."""
    found = []
    for to in (-1, 1):
        try:
            found.append(_bound(x, to))
        except beyond.Unknown:
            found.append(None if to > 0 else max(
                (a._size(-1) for a in x.args if isinstance(a, LargeNumber)), default=sizes.small(0), key=_rough))
    return found


def _rough(size):
    """Something to choose a large one of these sizes by. Each of them is right."""
    return size[0], size[1]


def _bound(x, to):
    kind, args = x.kind, x.args
    if kind == "number":
        return sizes.small(args[0])
    if kind in ("arrows", "beaf"):
        parts = [_part(e, to) for e in args]
        if None in parts:
            return None
        if kind == "beaf" and len(parts) == 1:
            return parts[0]
        a, b, k = args if len(args) == 3 else (args[0], args[1], None)
        if len(args) <= 3:
            level = 1 if k is None else k.value if isinstance(k.value, int) else parts[2]
            return _any_arrows(a, parts[0], level, b, parts[1], to)
        if all(isinstance(e.value, int) and e.value < sizes.MANY for e in args[2:]):
            level = (args[2].value,) + tuple(e.value - 1 for e in args[3:])
            return growth.array(parts[0], sizes.trimmed(level), parts[1], to)
        return growth.huge_array(parts, to)
    if kind == "hyper_e":
        base, before, last = args
        last, base = _part(last, to), _part(base, to)
        if last is None or base is None:
            return None
        if all(isinstance(marks, int) for _, marks in before):
            return growth.hyper_e(base, before, last, to)
        return beyond.cascade(base, before, last, to)
    if kind == "space":
        a, b = _part(args[0], to), _part(args[1], to)
        cells = {k: _part(x, to) for k, x in args[2]}
        return None if a is None or b is None or None in cells.values() else beyond.spatial(a, b, cells, to)
    if kind == "growing":
        n = _part(args[1], to)
        return None if n is None else beyond.grow(args[0], n, to)
    if kind == "graham":
        three, value = sizes.small(3), sizes.small(4)
        times, done = args[0], 0
        while done < times:
            rest = sizes.jump(sizes.OMEGA, value, times - done, to) if done > 12 else None
            if rest is not None:
                return sizes.moved(rest, to)
            value, done = growth.arrows(three, value, three, to), done + 1
        return value
    if kind == "ackermann":
        return _ackermann_bound(args[0], args[1], to)
    if kind == "factorial":
        low, high = _part(args[0], -1), _part(args[0], 1)
        return None if high is None and to > 0 else growth.factorial(low, high, to)
    x, y = (_part(e, to) for e in args)
    if x is None or y is None:
        return None
    return growth.total(x, y, to) if kind == "sum" else _product_bound(x, y, to)


def _part(x, to):
    return x._size(to)


def _product_bound(x, y, to):
    one = sizes.small(1)
    if sizes.compare(x, one) >= 0 and sizes.compare(y, one) >= 0:
        return growth.product(x, y, to)
    x, y = sizes.smaller(x, y), sizes.larger(x, y)           # x is below 1
    top = sizes.number(y)
    if top is not None:
        return sizes.size(sizes.plain(sizes.nudged(top * sizes.number(x), to)))
    if to > 0:
        return y
    if sizes.compare(y, growth.HUGE) > 0 and sizes.number(x) > Num("1e-1000000"):
        return sizes.square(y, -1)
    return sizes.small(0)


def _any_arrows(a, base, level, b, y, to):
    """Bounds for a with arrows and b, also for an a below 1."""
    if a.value is None or a.value >= 1:
        return growth.arrows(base, level, y, to)
    if b.value is None:
        raise ValueError("a first number below 1 needs a second one that isn't too large to work out")
    value = _below_1(Num(a.value), level, Num(b.value))
    return sizes.small(sizes.nudged(value, to))


def _below_1(a, level, y):
    """a with arrows and y for 0 < a < 1. All levels above 1 are the same, as everything stays below 1."""
    if y <= 1 or level == 1:
        return a ** y
    whole = int(-(-y // 1)) - 1
    value = a ** (y - whole)
    before = tiny = None
    for i in range(whole):
        new = a ** value
        tiny = Num(10) ** (10 - Num.precision)
        if before is not None and abs(new - before) < tiny * new:       # it repeats every 2 steps
            return new if (whole - 1 - i) % 2 == 0 else value
        before, value = value, new
        if i > growth.STEPS:
            raise ValueError(growth.SLOW)
    return value


def _ackermann_bound(m, n, to):
    level, x = m.value, _part(n, to)
    if level is None:
        k = sizes.plus(_part(m, to), -2, to)
        value = growth.arrows(sizes.small(2), k, sizes.plus(x, 3, to), to)
        return value if to > 0 else sizes.plus(value, -3, to)
    if level < 3:
        return [sizes.plus(x, 1, to), sizes.plus(x, 2, to),
                sizes.plus(growth.product(sizes.larger(x, sizes.small(1)), sizes.small(2), to), 3, to)][level] \
            if n.value != 0 else sizes.small([1, 2, 3][level])
    return sizes.plus(growth.arrows(sizes.small(2), level - 2, sizes.plus(x, 3, to), to), -3, to)


# ---------------------------------------------------------------------------
# Exact values
# ---------------------------------------------------------------------------

def _value(x):
    kind, args = x.kind, x.args
    if kind == "number":
        return args[0] if sizes.compare(sizes.small(args[0]), LIMIT) < 0 else None
    if kind == "result":
        return _agreed(x)
    if kind == "beaf" and len(args) == 1:
        return args[0].value
    high = x._size(1)
    if high is None or not _surely_below(high, LIMIT):
        return None
    if not _is_whole(x):
        return _agreed(x)
    if kind in ("arrows", "beaf"):
        entries = _simplest(args)
        values = [e.value for e in entries] + [1, 1]
        return values[0] if len(entries) == 1 else _exact_arrows(*values[:3])
    if kind == "hyper_e":
        before, last = args[1:]
        if any(not isinstance(marks, int) for _, marks in before):
            before, last = _cascade_steps(before, last)
        return _exact_hyper_e(args[0].value, list(before), last.value)
    if kind == "space":
        a, b, cells = _space_steps(args[0], args[1], dict(args[2]))
        return array(_row(a, b, cells)).value
    if kind == "growing":
        level, n = args[0], args[1].value
        if n < 2:
            return n + 1 if not level.terms else 2 * n
        while not level.is_finite():
            level = level.step(n)
        return _exact_growing(int(level), n)
    if kind == "graham":
        return 4
    if kind == "factorial":
        return floats.factorial(args[0].value)
    if kind == "ackermann":
        m, n = args[0].value, args[1].value
        return [n + 1, n + 2, 2 * n + 3][m] if m < 3 else _exact_arrows(2, n + 3, m - 2) - 3
    return args[0].value + args[1].value if kind == "sum" else args[0].value * args[1].value


def _exact_arrows(a, b, k):
    if a == 1 or b <= 1:
        return a ** b
    if a == b == 2:
        return 4
    if k == 1:
        return a ** b
    value = a
    for _ in range(b - 1):
        value = _exact_arrows(a, value, k - 1)
    return value


def _exact_hyper_e(base, before, last):
    if not before:
        return base ** last
    if last == 1:
        return _exact_hyper_e(base, before[:-1], before[-1][0])
    for i, (entry, marks) in enumerate(before):
        if entry == 1 and marks != 1:
            return _exact_hyper_e(base, before[:i], 1)
    if all(entry == 1 for entry, _ in before):
        return _exact_arrows(base, last, len(before) + 1)
    entry, marks = before[-1]
    if not isinstance(marks, int):                       # the others are far too large
        return _exact_hyper_e(base, before[:-1] + [(2, 1)], 2)
    if marks > 1:
        return _exact_hyper_e(base, before[:-1] + [(entry, marks - 1)] * (last - 1), entry)
    value = entry
    for _ in range(last):
        value = _exact_hyper_e(base, before[:-1], value)
    return value


def _exact_growing(k, n):
    if n == 1 and k:
        return 2
    if k < 3:
        return [n + 1, 2 * n, n << n if k == 2 else 0][k]
    value = n
    for _ in range(n):
        value = _exact_growing(k - 1, value)
    return value


def _agreed(x):
    """The Num that both bounds round to, or None if they are too far apart."""
    extra = 0
    while True:
        low, high = (sizes.number(x._size(to)) if x._size(to) is not None else None for to in (-1, 1))
        if low is None or high is None:
            return None
        p = Num.precision
        if high - low <= abs(high) * Num(10) ** (-p - 1):
            Num.precision = p + 5
            try:
                middle = (low + high) / 2
            finally:
                Num.precision = p
            return middle * Num(1) if middle.is_integer() and abs(middle) < 10 ** p else middle + Num(0)
        if x.kind == "result" or extra or high >= LIMIT[2]:
            return None
        extra = 60
        with sizes._Digits(p + 80):
            x = _make(x.kind, *(_fresh(a) for a in x.args), key=x._key)
            x._bounds = _both_bounds(x)


def _fresh(x):
    """The same number without the bounds it has, to work them out again with more digits."""
    if not isinstance(x, LargeNumber) or x.kind in ("number", "result"):
        return x
    new = _make(x.kind, *map(_fresh, x.args), key=x._key)
    new._bounds = _both_bounds(new)
    return new


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------

def _compare(x, y):
    """-1, 0 or 1, or None if it isn't certain."""
    if x.kind != "result" and _key_of(x) == _key_of(y):
        return 0
    exact = [v.value if v.kind != "result" else None for v in (x, y)]
    if None not in exact:
        a, b = exact
        return (a > b) - (a < b)
    for one, other, sign in ((x, y, 1), (y, x, -1)):
        high = one._size(1)
        if high is not None and _surely_below(high, other._size(-1)):
            return -sign
        if _grows_from(one, other):
            return sign
    if x.kind == y.kind == "factorial":           # neither can be worked out, so both are far above 2
        return _compare(x.args[0], y.args[0])
    for one, other, sign in ((x, y, 1), (y, x, -1)):
        if one.kind == "factorial":
            order = _factorial_and_power(one.args[0], other)
            if order is not None:
                return order * sign
    return _by_entries(x._key, y._key)


def _surely_below(x, y):
    try:
        return sizes.compare(x, y) < 0
    except beyond.Unknown:
        return False


def _factorial_and_power(n, y):
    """The order of n! and y for a huge n, if y is a power a^b: n! is above a^n for n > 3 a, and below n^n."""
    if y.kind not in ("arrows", "beaf") or not 2 <= len(y.args) <= 3:
        return None
    a, b, k = (*y.args, _make("number", 1))[:3]
    if k.value == 2 and b.value is not None and b.value >= 2:
        b = arrows(a, b.value - 1, 2)                # a^^b is a^(a^^(b - 1))
    elif k.value != 1:
        return None
    if a.value is not None and _compare(n, b) in (0, 1):
        return 1 if _compare(n, _make("number", 3 * a.value)) == 1 else None
    if _compare(a, n) in (0, 1) and _compare(b, n) in (0, 1):
        return -1
    return None


def _grows_from(x, y):
    """Is x made from y by steps that only make it larger?"""
    if x.kind in ("number", "result", "graham") or not _is_whole(x):
        return False
    parts = [a for a in x.args if isinstance(a, LargeNumber)]
    if x.kind == "space":
        a, b, cells = x.args
        if a.value is not None and a.value < 3 or b.value is not None and b.value < 3:
            return False
        parts += [e for _, e in cells]
    if x.kind == "sum":
        rises = all(p.value != 0 for p in parts)
    elif x.kind == "growing":
        rises = bool(x.args[0].terms) and parts[0].value != 1 or not x.args[0].terms
    elif x.kind == "ackermann":
        rises = True
    elif x.kind == "factorial":
        rises = parts[0].value is None or parts[0].value > 2
    elif x.kind == "hyper_e":
        rises = all(entry > (1 if marks == 1 else 2) for entry, marks in x.args[1])
    else:
        rises = all(p.value != 1 for p in parts[:2]) and x.value is None
    return rises and any(_key_of(p) == _key_of(y) or _grows_from(p, y) for p in parts)


def _by_entries(x, y):
    """The order of two numbers of the same kind, if one has only larger or equal entries."""
    if x[0] != y[0]:
        return None
    if x[0] == "array":
        if min(len(x), len(y)) < 3:
            return None
        one = ("number", 1)
        length = max(len(x), len(y))
        pairs = list(zip(x[1:] + (one,) * (length - len(x)), y[1:] + (one,) * (length - len(y))))
        a_and_b = [v for pair in pairs[:2] for v in pair if v[0] == "number"]
        if any(v[1] < 3 or not isinstance(v[1], int) for v in a_and_b):
            return None
    elif x[0] == "space":
        a, b = ([dict(k[3:]), k[1:3]] for k in (x, y))
        if any(v[0] == "number" and v[1] < 3 for v in a[1] + b[1]):
            return None
        one = ("number", 1)
        pairs = list(zip(a[1], b[1])) + [(a[0].get(k, one), b[0].get(k, one)) for k in a[0].keys() | b[0].keys()]
    elif x[0] == "growing":
        if x[2][0] == "number" and x[2][1] < 2 or y[2][0] == "number" and y[2][1] < 2:
            return None
        n, m = (k[2][1] if k[2][0] == "number" else None for k in (x, y))
        levels = _by_level(x[1], y[1], min(n or sizes.MANY, m or sizes.MANY))
        pairs = [(x[2], y[2])]
        if levels is None:
            return None
        return _together([levels] + [_order_of_keys(*pair) for pair in pairs])
    elif x[0] == "graham":
        return (x[1] > y[1]) - (x[1] < y[1])
    elif x[0] in ("ackermann", "factorial"):
        pairs = list(zip(x[1:], y[1:]))
    elif x[0] == "hyper_e" and x[1] == y[1] and [m for _, m in x[2]] == [m for _, m in y[2]]:
        pairs = [(("number", a), ("number", b)) for (a, _), (b, _) in zip(x[2], y[2])] + [(x[3], y[3])]
    else:
        return None
    return _together([_order_of_keys(*pair) for pair in pairs])


def _together(orders):
    if None in orders or {-1, 1} <= set(orders):
        return None
    return sum(orders) and (1 if sum(orders) > 0 else -1)


def _by_level(a, b, n):
    """The order of f_a(n) and f_b(n), if steps with n lead from one level to the other."""
    if a == b:
        return 0
    n = n if isinstance(n, int) else sizes.MANY
    if n < 2:
        return None
    return -1 if beyond.reaches(b, a, n) else 1 if beyond.reaches(a, b, n) else None


def _order_of_keys(x, y):
    if x == y:
        return 0
    if x[0] == y[0] == "number":
        return -1 if x[1] < y[1] else 1
    return _by_entries(x, y)


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _number_text(x):
    if isinstance(x, int):
        digits = int(sizes.log10(Num(x), 0)) if x else 0
        if digits >= SHOWN:
            short = str(Num(x))
            if len(short) < SHOWN:
                return short
            return f"about {Num(x):.12}" if digits > 1000 else str(x)
    return str(x)


def _delimiter(marks):
    """The text of #^marks."""
    if isinstance(marks, int) or marks.is_finite():
        return "#" * int(marks) if marks <= 5 else "#^{" + str(marks) + "}"
    parts = []
    for e, c in marks.terms:
        if not e.terms:
            parts.append(_delimiter(c))
            continue
        inside = _delimiter(e)
        part = "#^" + (f"({inside})" if "*" in inside else inside)
        parts += [part] * c if c < 4 else [f"({part})^{{{c}}}"]
    return "*".join(parts)


def _space_text(a, b, cells):
    text, place = f"{{{_text(a)}, {_text(b)}", Ordinal(1)
    for k, x in cells:
        if x.value == 1:
            continue
        steps = []
        same = 0
        while same < len(place.terms) and same < len(k.terms) and place.terms[same] == k.terms[same]:
            same += 1
        for e, c in k.terms[same:]:
            if same < len(place.terms) and place.terms[same][0] == e:
                c -= place.terms[same][1]
            same = len(place.terms)
            steps += [e] * c
        text += " 1".join("," if not e.terms else f" ({e})" for e in steps) + " " + _text(x)
        place = k
    return text + "}"


def _text(x, inside=False):
    kind, args = x.kind, x.args
    if kind == "number":
        return _number_text(args[0])
    if kind == "arrows":
        a, b, k = args
        marks = "^" * k.value if isinstance(k.value, int) and k.value <= 5 else "{" + _text(k) + "}"
        text = f"{_text(a, True)}{marks}{_text(b, True)}"
        return f"({text})" if inside else text
    if kind == "beaf":
        return "{" + ", ".join(map(_text, args)) + "}"
    if kind == "hyper_e":
        base, before, last = args
        text = "E" + (f"[{_text(base)}]" if base.value != 10 else "")
        text += "".join(_number_text(entry) + _delimiter(marks) for entry, marks in before) + _text(last, True)
        return f"({text})" if inside else text
    if kind == "space":
        return _space_text(*args)
    if kind == "growing":
        level = str(args[0])
        return f"f_{level if re.fullmatch(r'[0-9]+|w', level) else '{' + level + '}'}({_text(args[1])})"
    if kind == "graham":
        return "G" if args[0] == 64 else f"g_{args[0]}"
    if kind == "ackermann":
        return f"A({_text(args[0])}, {_text(args[1])})"
    if kind == "factorial":
        text = f"{_text(args[0], True)}!"
        return f"({text})" if inside else text          # 3!! would be something else
    if kind == "result":
        return args[0]
    sign = " + " if kind == "sum" else "*"
    return f"({sign.join(_text(a, True) for a in args)})" if inside else sign.join(_text(a, kind != 'sum') for a in args)
