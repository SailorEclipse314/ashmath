"""Cardinals: how many things there are in a set, also an infinite one."""

import re

from .ordinals import Ordinal, _needed

__all__ = ["Cardinal"]


class Cardinal:
    """The size of a set, which can be infinite.

    Parameters
    ----------
    value : int, str, Ordinal or Cardinal
        A whole number of 0 or more, or a name such as "aleph_0", "aleph_(w + 1)" or "beth_1". "c" is how many real numbers
        there are. An ordinal gives how many ordinals are below it.

    Raises
    ------
    ValueError
        If the text isn't a cardinal, or the number is below 0. Also for a question that the axioms of set
        theory (ZFC) don't answer.

    See Also
    --------
    Ordinal : Numbers for the order of infinite sets.
    zfc_axioms : The axioms.

    Notes
    -----
    Cardinal.aleph(a) are the infinite sizes in order, for each ordinal a. aleph_0 is how many whole numbers there are.
    Cardinal.beth(0) is the same, and each step from beth(a) to beth(a + 1) is 2**beth(a), the size of all subsets. So
    beth_1 is how many real numbers there are.

    ``+`` and ``*`` of infinite cardinals give the larger one. ``a**b`` is how many functions there are from b
    things to a things.

    The axioms don't say if beth_1 is aleph_1, which is the continuum hypothesis. So ``<`` raises a ValueError for
    such a pair, and compare says what is known. ``==`` is True only if two are the same in every universe
    where the axioms hold. with_gch() assumes that 2**aleph_a is always aleph_(a + 1), and then every question has an
    answer.

    Examples
    --------
    >>> N, R = Cardinal("aleph_0"), Cardinal("c")
    >>> N + 5, N * N, 2**N, R**N
    (Cardinal('aleph_0'), Cardinal('aleph_0'), Cardinal('beth_1'), Cardinal('beth_1'))
    >>> N < R, R < 2**R                      # Cantor's theorem
    (True, True)
    >>> R.compare(Cardinal.aleph(1)), R.compare(Cardinal.aleph(2))
    ('>=', '?')
    >>> Cardinal.aleph(2)**N
    Cardinal('max(aleph_2, beth_1)')
    >>> (Cardinal.aleph(2)**N).with_gch()
    Cardinal('aleph_2')
    """

    # An infinite one is the largest of its atoms, where the axioms don't say which one that is. An atom is
    # ("aleph", a), ("beth", a) with a > 0, or ("power", base, exponent) with an infinite exponent.
    __slots__ = {"_size": "", "_atoms": ""}

    def __init__(self, value):
        self._size, self._atoms = None, ()
        if isinstance(value, str):
            value = _read(value)
        elif isinstance(value, Ordinal):
            value = int(value) if value.is_finite() else Cardinal.aleph(0)
        if isinstance(value, Cardinal):
            self._size, self._atoms = value._size, value._atoms
        elif isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"can't make a Cardinal from {type(value).__name__}")
        elif value < 0:
            raise ValueError("a size can't be below 0")
        else:
            self._size = value

    @classmethod
    def _of(cls, atoms):
        """The largest of these atoms. Those that can't be the largest one alone are left out."""
        new = object.__new__(cls)
        kept = []
        for atom in atoms:
            if not any(_at_least(other, atom) for other in kept):
                kept = [other for other in kept if not _at_least(atom, other)] + [atom]
        new._size, new._atoms = None, tuple(kept)
        return new

    @classmethod
    def aleph(cls, index):
        """aleph(0) is the first infinite size, aleph(1) the next one, and so on for every ordinal."""
        return cls._of([("aleph", _index(index))])

    @classmethod
    def beth(cls, index):
        """beth(0) is aleph(0), beth(a + 1) is 2**beth(a), and for a limit it is the first size above all before it."""
        index = _index(index)
        return cls._of([("beth" if index.terms else "aleph", index)])

    # ----- comparing -----

    def __eq__(self, other):
        other = _cardinal(other)
        if other is None:
            return NotImplemented
        return self._size == other._size and set(self._atoms) == set(other._atoms)

    def __hash__(self):
        return hash(self._size) if self._size is not None else hash(frozenset(self._atoms))

    def compare(self, other):
        """What the axioms say about the two: "<", "=", ">", "<=", ">=", or "?" if they say nothing."""
        other = _cardinal(other)
        if other is None:
            raise TypeError("this needs a Cardinal or a whole number")
        if self == other:
            return "="
        if self._size is not None and other._size is not None:
            return "<" if self._size < other._size else ">"
        if self._size is not None or other._size is not None:
            return ">" if other._size is not None else "<"
        for low, high, sign in ((self, other, "<"), (other, self, ">")):
            if all(any(_above(h, a) for h in high._atoms) for a in low._atoms):
                return sign
        less, more = _covers(other, self), _covers(self, other)
        return "=" if less and more else "<=" if less else ">=" if more else "?"

    def _known(self, other, yes, no):
        if _cardinal(other) is None:
            return NotImplemented
        found = self.compare(other)
        if found in yes:
            return True
        if found in no:
            return False
        raise ValueError(f"the axioms of set theory don't say how {self} and {_cardinal(other)} compare. "
                         "with_gch() assumes that they do")

    def __lt__(self, other):
        return self._known(other, ("<",), ("=", ">", ">="))

    def __le__(self, other):
        return self._known(other, ("<", "=", "<="), (">",))

    def __gt__(self, other):
        return self._known(other, (">",), ("=", "<", "<="))

    def __ge__(self, other):
        return self._known(other, (">", "=", ">="), ("<",))

    # ----- arithmetic -----

    def __add__(self, other):
        other = _cardinal(other)
        if other is None:
            return NotImplemented
        if self._size is not None and other._size is not None:
            return Cardinal(self._size + other._size)
        return Cardinal._of(self._atoms + other._atoms)

    __radd__ = __add__

    def __mul__(self, other):
        other = _cardinal(other)
        if other is None:
            return NotImplemented
        if self._size is not None and other._size is not None:
            return Cardinal(self._size * other._size)
        if self._size == 0 or other._size == 0:
            return Cardinal(0)
        return Cardinal._of(self._atoms + other._atoms)

    __rmul__ = __mul__

    def __pow__(self, other):
        other = _cardinal(other)
        if other is None:
            return NotImplemented
        if other._size is not None:
            if self._size is not None:
                return Cardinal(self._size ** other._size)
            return self if other._size else Cardinal(1)
        if self._size is not None and self._size < 2:
            return self
        if self._size is not None or _covers(other, self):
            return Cardinal._of([atom for part in other._atoms for atom in _two_to(part)])
        return Cardinal._of([atom for a in self._atoms for b in other._atoms for atom in _atom_power(a, b)])

    def __rpow__(self, other):
        other = _cardinal(other)
        return NotImplemented if other is None else other ** self

    # ----- questions -----

    def is_finite(self):
        """Is it a whole number?"""
        return self._size is not None

    def is_countable(self):
        """Is it finite or aleph_0?"""
        return self.is_finite() or self == Cardinal.aleph(0)

    def successor(self):
        """The next larger cardinal. For one like beth_1 the axioms don't say which aleph that is, so it raises a
        ValueError."""
        if self._size is not None:
            return Cardinal(self._size + 1)
        return Cardinal.aleph(self._index_of_aleph("the next cardinal after") + 1)

    def cofinality(self):
        """The smallest number of smaller cardinals that add up to it, or 1 for a finite one above 0. If the axioms
        don't say it, as for beth_1, this raises a ValueError."""
        if self._size is not None:
            return Cardinal(min(self._size, 1))
        if len(self._atoms) == 1 and self._atoms[0][0] == "beth" and self._atoms[0][1].is_limit():
            return Cardinal.aleph(0)
        index = self._index_of_aleph("the cofinality of")
        return self if index.is_successor() else Cardinal.aleph(0)

    def is_regular(self):
        """Is it infinite and not a sum of fewer smaller cardinals?"""
        return not self.is_finite() and self.cofinality() == self

    def _index_of_aleph(self, what):
        if len(self._atoms) > 1 or self._atoms[0][0] != "aleph":
            raise ValueError(f"the axioms of set theory don't say what {what} {self} is. with_gch() assumes that they do")
        return self._atoms[0][1]

    def with_gch(self):
        """The same with the generalized continuum hypothesis, which says that 2**aleph_a is aleph_(a + 1). The result is
        always finite or an aleph."""
        if self._size is not None:
            return self
        return Cardinal._of([("aleph", max(map(_gch_index, self._atoms)))])

    def __str__(self):
        if self._size is not None:
            return str(self._size)
        names = sorted(map(_name, self._atoms))
        return names[0] if len(names) == 1 else f"max({', '.join(names)})"

    def __repr__(self):
        return f"Cardinal('{self}')"


def _cardinal(x):
    if isinstance(x, Cardinal):
        return x
    if isinstance(x, int) and not isinstance(x, bool) and x >= 0:
        return Cardinal(x)
    return None


def _index(x):
    return Ordinal(x) if isinstance(x, str) else _needed(x)


def _read(text):
    name = text.strip()
    if name == "c":
        return Cardinal.beth(1)
    if name.isdigit():
        return int(name)
    found = re.fullmatch(r"(aleph|beth|ℵ|ℶ)_(\w+|[({].*[)}])", name)
    if not found:
        raise ValueError(f"{text!r} isn't a cardinal. It can be a number, aleph_0, beth_1 or c")
    return (Cardinal.aleph if found.group(1) in ("aleph", "ℵ") else Cardinal.beth)(Ordinal(found.group(2)))


def _name(atom):
    if atom[0] == "power":
        base, exponent = str(atom[1]), str(atom[2])
        return f"{base}^{exponent if '^' not in exponent else f'({exponent})'}"
    index = str(atom[1])
    return f"{atom[0]}_{index if re.fullmatch(r'[0-9]+|w', index) else f'({index})'}"


# ---------------------------------------------------------------------------
# What the axioms say about atoms
# ---------------------------------------------------------------------------

def _covers(high, low):
    """Is high surely at least low, for infinite ones?"""
    return all(any(_at_least(h, a) for h in high._atoms) for a in low._atoms)


def _at_least(x, y):
    """Is x >= y sure?"""
    if x == y:
        return True
    if y[0] == "power":
        base, exponent = y[1], y[2]
        if x[0] == "power" and _covers(x[2], exponent) and (
                base.is_finite() or not x[1].is_finite() and _covers(x[1], base)):
            return True
        # a**b is at most 2**(a*b)
        inside = base * exponent
        if x[0] == "beth":
            return any(c + 1 <= x[1] and _covers(Cardinal.beth(c), inside) for c in _beths(inside))
        return x[0] == "power" and _covers(x[2], inside)
    if x[0] == "power":
        if y[0] == "beth" and y[1].is_successor() and _covers(x[2], Cardinal.beth(y[1].predecessor())):
            return True                                # a**b is at least 2**b
        if y[0] == "aleph" and y[1].is_successor() and _above(x, ("aleph", y[1].predecessor())):
            return True
        return _above(x, y) or not x[1].is_finite() and any(_at_least(a, y) for a in x[1]._atoms)
    if x[0] == "aleph":
        return y[0] == "aleph" and x[1] >= y[1]
    return x[1] >= y[1]                                # beth_a is at least aleph_a and beth_a


def _beths(cardinal):
    """Indices c for which beth_c could be enough for this cardinal."""
    found = {Ordinal(0)}
    for atom in cardinal._atoms:
        if atom[0] == "power":
            inside = _beths(atom[1] * atom[2])
            found |= inside | {c + 1 for c in inside}
        else:                                          # beth_a is enough for aleph_a
            found.add(atom[1])
    return found


def _above(x, y):
    """Is x > y sure?"""
    if x[0] == "power":
        # a**b is above b, so also above what is at most b, and at least the next aleph after an aleph b
        if any(_at_least(b, y) for b in x[2]._atoms):
            return True
        if y[0] == "aleph" and any(b[0] == "aleph" and b[1] >= y[1] for b in x[2]._atoms):
            return True
        if y[0] == "aleph" and any(a[0] == "aleph" and a[1].is_limit() and a[1] >= y[1] for a in x[1]._atoms):
            return True                                 # König: aleph_w**aleph_0 is above aleph_w
        return not x[1].is_finite() and any(_above(a, y) for a in x[1]._atoms)
    if x[0] == "aleph":
        return y[0] == "aleph" and x[1] > y[1]
    if y[0] == "power":
        inside = y[1] * y[2]
        return any(c + 1 < x[1] and _covers(Cardinal.beth(c), inside) for c in _beths(inside))
    return x[1] > y[1]


# ---------------------------------------------------------------------------
# Powers of atoms, with an infinite exponent
# ---------------------------------------------------------------------------

def _two_to(b):
    if b[0] == "beth" or b[0] == "aleph" and not b[1].terms:                # aleph_0 is beth_0
        return [("beth", b[1] + 1)]
    return [("power", Cardinal(2), Cardinal._of([b]))]


def _atom_power(a, b):
    """The atoms of a**b, for an infinite a."""
    if _at_least(b, a):
        return _two_to(b)
    one, two = Cardinal._of([a]), Cardinal._of([b])
    if a[0] == "beth":
        if a[1].is_successor():                         # (2**x)**b is 2**(x*b)
            return (2 ** (Cardinal.beth(a[1].predecessor()) * two))._atoms
        if _at_least(a, b):                             # a limit of 2**x, and a sum of aleph_0 smaller ones
            return [("beth", a[1] + 1)]
    elif a[0] == "power":
        return (a[1] ** (a[2] * two))._atoms
    elif a[1].is_successor():                           # Hausdorff's formula, down to the limit below it
        limit = Ordinal(tuple(t for t in a[1].terms if t[0].terms))
        return (Cardinal.aleph(limit) ** two)._atoms + (a,)
    return [("power", one, two)]


def _gch_index(atom):
    if atom[0] != "power":
        return atom[1]
    exponent = max(map(_gch_index, atom[2]._atoms))
    if atom[1].is_finite():
        return exponent + 1
    base = max(map(_gch_index, atom[1]._atoms))
    if exponent >= base:
        return exponent + 1
    return base if base.is_successor() and base.terms else base + 1
