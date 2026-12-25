"""Relations between the things in finite sets: which pairs belong together."""

from .sets import _items, _whole

__all__ = ["Relation"]


# ---------------------------------------------------------------------------
# Row i is an int whose bit j says if thing i of the first set is related to
# thing j of the second.
# ---------------------------------------------------------------------------

def _bits(row):
    while row:
        low = row & -row
        yield low.bit_length() - 1
        row ^= low


def _then(rows, others):
    """The rows of doing one relation after the other."""
    result = []
    for row in rows:
        joined = 0
        for j in _bits(row):
            joined |= others[j]
        result.append(joined)
    return result


class Relation:
    """A relation: a set of pairs (a, b), where a is related to b.

    Parameters
    ----------
    pairs : iterable of pairs
        The pairs that are related.
    on : iterable, optional
        The set that the first things of the pairs come from. Without it, it is everything that is in
        the pairs.
    to : iterable, optional
        The set that the second things come from, if it isn't the same one.

    Raises
    ------
    ValueError
        If a pair has something that isn't in the sets.

    See Also
    --------
    set_partitions : All ways to split a set, which are all its equivalence relations.
    FiniteSpace.from_order : The topology of an order.

    Notes
    -----
    Relation.where(items, rule) makes one from a function, such as ``lambda a, b: a <= b``.

    ``(a, b) in R`` asks if a is related to b, and ``R[a]`` is the set of all that a is related to. Relations
    with the same sets can be joined with ``|``, ``&``, ``-`` and ``^``, ``~R`` has all other pairs, and
    ``R <= S`` says if S has every pair of R. R.then(S) does R first and then S. Many books write that
    the other way around, as S∘R. ``R ** 3`` is R three times.

    The set matters: {(1, 1)} is reflexive on {1}, but not on {1, 2}.

    Examples
    --------
    >>> divides = Relation.where([1, 2, 3, 6], lambda a, b: b % a == 0)
    >>> divides.is_partial_order(), divides.is_total_order()
    (True, False)
    >>> divides[2]
    {2, 6}
    >>> R = Relation([(1, 2), (2, 3)])
    >>> R.is_transitive()
    False
    >>> R.transitive_closure()
    Relation([(1, 2), (1, 3), (2, 3)])
    >>> same = Relation.where(range(6), lambda a, b: a % 3 == b % 3)
    >>> same.classes()
    [{0, 3}, {1, 4}, {2, 5}]
    """

    __slots__ = {"left": "The set of the first things, as a tuple.",
                 "right": "The set of the second things, as a tuple.", "_rows": "", "_left": "", "_right": ""}

    def __init__(self, pairs, on=None, to=None):
        pairs = [tuple(pair) for pair in pairs]
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError(f"{pair!r} isn't a pair")
        if on is None:
            firsts = [a for a, _ in pairs]
            on = firsts if to is not None else [x for pair in pairs for x in pair]
        left = _items(on)
        self._set(left, left if to is None else _items(to), None)
        for a, b in pairs:
            if a not in self._left or b not in self._right:
                raise ValueError(f"{a if a not in self._left else b!r} of the pair {(a, b)!r} isn't in the set")
            self._rows[self._left[a]] |= 1 << self._right[b]

    def _set(self, left, right, rows):
        self.left, self.right = tuple(left), tuple(right)
        self._left = {x: i for i, x in enumerate(self.left)}
        self._right = {x: i for i, x in enumerate(self.right)}
        self._rows = [0] * len(self.left) if rows is None else rows

    @classmethod
    def _of(cls, left, right, rows):
        new = object.__new__(cls)
        new._set(left, right, rows)
        return new

    def _like(self, rows):
        return Relation._of(self.left, self.right, rows)

    @classmethod
    def where(cls, on, rule, to=None):
        """The relation of all pairs where rule(a, b) is true."""
        left = _items(on)
        right = left if to is None else _items(to)
        return cls._of(left, right, [sum(1 << j for j, b in enumerate(right) if rule(a, b)) for a in left])

    @classmethod
    def identity(cls, on):
        """Everything is related to itself and to nothing else."""
        on = _items(on)
        return cls._of(on, on, [1 << i for i in range(len(on))])

    @classmethod
    def from_classes(cls, classes):
        """The equivalence relation where all that is in the same group is related."""
        classes = [_items(group) for group in classes]
        everything = [x for group in classes for x in group]
        if len(set(everything)) < len(everything):
            raise ValueError("the groups have something in common")
        rows, start = [], 0
        for group in classes:
            rows += [((1 << len(group)) - 1) << start] * len(group)
            start += len(group)
        return cls._of(everything, everything, rows)

    # ----- as a set of pairs -----

    def __contains__(self, pair):
        a, b = pair
        i, j = self._left.get(a), self._right.get(b)
        return i is not None and j is not None and bool(self._rows[i] >> j & 1)

    def __iter__(self):
        for a, row in zip(self.left, self._rows):
            for j in _bits(row):
                yield a, self.right[j]

    def __len__(self):
        return sum(bin(row).count("1") for row in self._rows)

    def __getitem__(self, a):
        if a not in self._left:
            raise KeyError(a)
        return self._named(self._rows[self._left[a]])

    def _named(self, row):
        return {self.right[j] for j in _bits(row)}

    def _rows_of(self, other):
        """The rows of another relation, with its things in the order of this one."""
        if self._left.keys() != other._left.keys() or self._right.keys() != other._right.keys():
            raise ValueError("these relations are on different sets")
        if self.left == other.left and self.right == other.right:
            return other._rows
        place = [self._right[b] for b in other.right]
        return [sum(1 << place[j] for j in _bits(other._rows[other._left[a]])) for a in self.left]

    def _with(self, other, join):
        if not isinstance(other, Relation):
            return NotImplemented
        return self._like([join(a, b) for a, b in zip(self._rows, self._rows_of(other))])

    def __or__(self, other):
        return self._with(other, lambda a, b: a | b)

    def __and__(self, other):
        return self._with(other, lambda a, b: a & b)

    def __sub__(self, other):
        return self._with(other, lambda a, b: a & ~b)

    def __xor__(self, other):
        return self._with(other, lambda a, b: a ^ b)

    def __invert__(self):
        full = (1 << len(self.right)) - 1
        return self._like([full ^ row for row in self._rows])

    def __le__(self, other):
        if not isinstance(other, Relation):
            return NotImplemented
        return not any(a & ~b for a, b in zip(self._rows, self._rows_of(other)))

    def __ge__(self, other):
        return other <= self if isinstance(other, Relation) else NotImplemented

    def __eq__(self, other):
        if not isinstance(other, Relation):
            return NotImplemented
        return (self._left.keys() == other._left.keys() and self._right.keys() == other._right.keys()
                and self._rows == self._rows_of(other))

    def __hash__(self):
        return hash((frozenset(self.left), frozenset(self.right), frozenset(self)))

    # ----- new relations -----

    def domain(self):
        """The first things that are related to something."""
        return {a for a, row in zip(self.left, self._rows) if row}

    def range(self):
        """The second things that something is related to."""
        return self.image(self.left)

    def image(self, items):
        """All that at least one of these is related to."""
        joined = 0
        for a in items:
            if a not in self._left:
                raise ValueError(f"{a!r} isn't in the set")
            joined |= self._rows[self._left[a]]
        return self._named(joined)

    def inverse(self):
        """The pairs turned around."""
        rows = [0] * len(self.right)
        for i, row in enumerate(self._rows):
            for j in _bits(row):
                rows[j] |= 1 << i
        return Relation._of(self.right, self.left, rows)

    def then(self, other):
        """Related through something in between: a to b here, and b to c in the other relation."""
        if self._right.keys() != other._left.keys():
            raise ValueError("the other relation must start from the set that this one goes to")
        rows = [other._rows[other._left[b]] for b in self.right]
        return Relation._of(self.left, other.right, _then(self._rows, rows))

    def __pow__(self, n):
        self._on_one_set()
        if _whole(n, "the exponent") < 0:
            raise ValueError("the exponent can't be below 0. inverse() turns the pairs around")
        result, power = Relation.identity(self.left), self
        while n:
            if n & 1:
                result = result.then(power)
            n >>= 1
            if n:
                power = power.then(power)
        return result

    def reflexive_closure(self):
        """With everything related to itself."""
        self._on_one_set()
        return self._like([row | 1 << i for i, row in enumerate(self._square())])

    def symmetric_closure(self):
        """With every pair turned around as well."""
        self._on_one_set()
        return self | self.inverse()

    def transitive_closure(self):
        """The smallest transitive relation that has all these pairs: a to b if steps lead from a to b."""
        self._on_one_set()
        rows = list(self._square())
        for k in range(len(rows)):                 # Warshall: now steps may also go through thing k
            through = rows[k]
            for i, row in enumerate(rows):
                if row >> k & 1:
                    rows[i] = row | through
        return self._like(rows)

    def equivalence_closure(self):
        """The smallest equivalence relation that has all these pairs."""
        return self.symmetric_closure().reflexive_closure().transitive_closure()

    # ----- questions -----

    def _on_one_set(self):
        if self._left.keys() != self._right.keys():
            raise ValueError("this needs a relation on one set, not between two different ones")

    def _square(self):
        """The rows, once it is sure that thing i is the same on both sides."""
        self._on_one_set()
        if self.left != self.right:
            ordered = Relation(self, on=self.left)
            self.right, self._right, self._rows = ordered.right, ordered._right, ordered._rows
        return self._rows

    def is_reflexive(self):
        """Is everything related to itself?"""
        return all(row >> i & 1 for i, row in enumerate(self._square()))

    def is_irreflexive(self):
        """Is nothing related to itself?"""
        return not any(row >> i & 1 for i, row in enumerate(self._square()))

    def is_symmetric(self):
        """If a is related to b, is b always related to a?"""
        return self._square() == self.inverse()._rows

    def is_antisymmetric(self):
        """Are no two different things related both ways?"""
        return not any(a & b & ~(1 << i) for i, (a, b) in enumerate(zip(self._square(), self.inverse()._rows)))

    def is_transitive(self):
        """If a is related to b and b to c, is a always related to c?"""
        rows = self._square()
        return not any(new & ~row for new, row in zip(_then(rows, rows), rows))

    def is_connected(self):
        """Are any two different things related, at least one way?"""
        full = (1 << len(self.left)) - 1
        return all(a | b | 1 << i == full for i, (a, b) in enumerate(zip(self._square(), self.inverse()._rows)))

    def is_equivalence(self):
        """Is it reflexive, symmetric and transitive?"""
        return self.is_reflexive() and self.is_symmetric() and self.is_transitive()

    def is_partial_order(self):
        """Is it reflexive, antisymmetric and transitive, as <= is?"""
        return self.is_reflexive() and self.is_antisymmetric() and self.is_transitive()

    def is_total_order(self):
        """Is it a partial order where any two things can be compared?"""
        return self.is_partial_order() and self.is_connected()

    def is_function(self):
        """Is everything in the first set related to just one thing?"""
        return all(row and not row & (row - 1) for row in self._rows)

    def is_injective(self):
        """Is it a function that never gives the same thing twice?"""
        return self.is_function() and len(set(self._rows)) == len(self._rows)

    def is_surjective(self):
        """Is it a function that gives everything in the second set?"""
        return self.is_function() and len(set(self._rows)) == len(self.right)

    def is_bijective(self):
        """Is it a function that gives everything in the second set just once?"""
        return self.is_injective() and self.is_surjective()

    def classes(self):
        """The groups of an equivalence relation: all that is related is in the same one."""
        if not self.is_equivalence():
            raise ValueError("only an equivalence relation has classes. equivalence_closure() gives one")
        return [self._named(row) for row in dict.fromkeys(self._rows)]

    def matrix(self):
        """A Matrix with a 1 for each related pair and 0 for the others."""
        from ..core.matrix import Matrix
        if not self.left or not self.right:
            raise ValueError("an empty set has no matrix")
        return Matrix([[row >> j & 1 for j in range(len(self.right))] for row in self._rows])

    def __repr__(self):
        pairs = list(self)
        extra = ""
        if self._left.keys() != self._right.keys():
            extra = f", on={list(self.left)}, to={list(self.right)}"
        elif {x for pair in pairs for x in pair} != self._left.keys():
            extra = f", on={list(self.left)}"
        return f"Relation({pairs}{extra})"

    def __reduce__(self):      # for pickle and copy
        return Relation, (list(self), self.left, self.right)
