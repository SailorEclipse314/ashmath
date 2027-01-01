"""Combinatorial classes: say how things are built from smaller ones, and count, list or draw them."""

from inspect import signature
from itertools import combinations, combinations_with_replacement, product

from ..calculus.power_series import PowerSeries
from ..core.integers import _binomial
from ..core.precision import _whole_number
from ..core.randomness import Random
from ..number_theory.arithmetic_functions import divisors, totient
from ..number_theory.combinatorics import factorial

__all__ = ["CombinatorialClass"]


# ---------------------------------------------------------------------------
# A class is a tree of the nodes below, perhaps with circles in it (`_Later`). Each node can count its things of size n from smaller
# sizes, and remembers the counts. The sizes go up one by one, so nothing goes deep into itself.
#
# With labels, the counts are those of things whose atoms have the numbers 1, ..., n. `_choose` is then a binomial, which says who
# gets which numbers, and 1 without labels.
#
# To list or draw things with labels, a node gets the sorted tuple of labels to use. Without labels it gets None.
# ---------------------------------------------------------------------------

_NEVER = 10 ** 9                      # the smallest size of a class with nothing in it


class CombinatorialClass:
    """A kind of thing, described by how it is built from smaller things.

    Parameters
    ----------
    atom : str, optional
        What the one thing of size 1 in this class looks like in lists.
    labelled : bool, optional
        True if the atoms of a thing have the numbers 1, 2, ..., n, so that things with other numbers in the same places are different.
    size : int, optional
        Another size for the atom, such as 5 for a coin of 5 cents. Only without labels.

    Raises
    ------
    ValueError
        If the size isn't a whole number of at least 1, or if an atom with labels has another size than 1.

    See Also
    --------
    PowerSeries : What generating_function gives.
    conjecture_formula : Guesses a formula from the counts.
    pattern_inventory : Counts up to any symmetry.
    partitions : Partitions with many conditions.

    Notes
    -----
    You begin with an atom Z and put classes together:

    * ``A + B`` has the things of A and those of B, and ``A * B`` has pairs.
    * ``A.sequences()`` has rows of things from A, and ``A.cycles()`` has circles, where only the order around counts.
    * ``A.sets()`` has sets with labels. Without labels, ``A.multisets()`` may have the same thing several times and ``A.subsets()`` may not.
    * ``CombinatorialClass.empty()`` has one thing of size 0.
    * ``CombinatorialClass.recursive(lambda T: ...)`` has things that hold others of their own kind, such as trees.

    All of sequences, cycles, sets, multisets and subsets take ``at_least=`` and ``at_most=`` for how many things there are in them.

    ``C.count(n)`` is the number of things of size n, ``C.counts(n)`` a list for all sizes below n, ``C.list(n)`` has the things and ``C.random(n)``
    draws one, where all have the same chance. In lists a pair or sequence is a tuple, and so are sets and cycles. With labels these begin with the smallest.

    Examples
    --------
    Trees where the order of the branches counts, and those where it doesn't:

    >>> Z = CombinatorialClass()
    >>> CombinatorialClass.recursive(lambda T: Z * T.sequences()).counts(9)
    [0, 1, 1, 2, 5, 14, 42, 132, 429]
    >>> CombinatorialClass.recursive(lambda T: Z * T.multisets()).counts(9)
    [0, 1, 1, 2, 4, 9, 20, 48, 115]

    Ways to put people into groups, and to seat them at round tables:

    >>> person = CombinatorialClass(labelled=True)
    >>> groups = person.sets(at_least=1).sets()
    >>> groups.counts(8)
    [1, 1, 2, 5, 15, 52, 203, 877]
    >>> groups.list(3)
    [((1,), (2,), (3,)), ((1,), (2, 3)), ((1, 2), (3,)), ((1, 3), (2,)), ((1, 2, 3),)]
    >>> person.cycles().sets(at_least=2, at_most=2).count(5)
    50

    Ways to pay 100 cents with four kinds of coins:

    >>> coins = [CombinatorialClass(str(c), size=c) for c in (1, 5, 10, 25)]
    >>> (coins[0] + coins[1] + coins[2] + coins[3]).multisets().count(100)
    242
    """

    def __init__(self, atom="o", labelled=False, size=1):
        size = _whole_number(size, "the size of an atom")
        if size < 1 or labelled and size != 1:
            raise ValueError("an atom has the size 1, or without labels any whole number above it")
        self._set(bool(labelled), "Z" if size == 1 and atom == "o" else str(atom))
        self._atom, self._size = atom, size

    def _set(self, labelled, text):
        self.labelled, self._text = labelled, text
        self._found, self._working, self._low = {}, set(), None

    # -- building --
    @staticmethod
    def empty(labelled=False):
        """The class with one thing, which has the size 0."""
        return _Empty(labelled)

    @staticmethod
    def recursive(rule, labelled=False):
        """The class T with T = rule(T). If the rule takes several classes and gives as many, they are defined together, and you get a tuple of them."""
        count = len(signature(rule).parameters)
        if not count:
            raise TypeError("the rule must be a function of the class, like lambda T: Z * T.sequences()")
        names = [p.upper() for p in signature(rule).parameters]
        later = [_Later(labelled, name) for name in names]
        found = rule(*later)
        found = (found,) if count == 1 else tuple(found)
        if len(found) != count or not all(isinstance(c, CombinatorialClass) for c in found):
            raise TypeError(f"the rule must give {count} class{'es' if count > 1 else ''}")
        for one, meaning in zip(later, found):
            if meaning.labelled != one.labelled:
                raise ValueError("for things with labels, use CombinatorialClass.recursive(rule, labelled=True)")
            one._means = meaning
        return later[0] if count == 1 else tuple(later)

    def _other(self, other):
        if not isinstance(other, CombinatorialClass):
            return False
        if other.labelled != self.labelled:
            raise ValueError("things with labels and things without them don't go together")
        return True

    def __add__(self, other):
        return _Sum(self, other) if self._other(other) else NotImplemented

    def __mul__(self, other):
        if not self._other(other):
            return NotImplemented
        return _Product((self._parts if isinstance(self, _Product) else (self,)) + (other,))

    def _many(self, kind, at_least, at_most, only=None):
        if only is not None and self.labelled != only:
            raise ValueError("with labels there are only sets()" if self.labelled else "without labels, use multisets() or subsets()")
        low = _whole_number(at_least, "at_least")
        high = None if at_most is None else _whole_number(at_most, "at_most")
        if low < 0 or high is not None and high < low:
            raise ValueError("at_least must be 0 or more, and at_most not less than that")
        return _Many(self, kind, low, high)

    def sequences(self, at_least=0, at_most=None):
        """Rows of things from this class, where the order counts."""
        return self._many("sequences", at_least, at_most)

    def cycles(self, at_least=1, at_most=None):
        """Circles of things from this class. Turning a circle doesn't change it, but turning it over does."""
        if _whole_number(at_least, "at_least") < 1:
            raise ValueError("a circle needs at least one thing")
        return self._many("cycles", at_least, at_most)

    def sets(self, at_least=0, at_most=None):
        """Sets of things with labels."""
        return self._many("sets", at_least, at_most, True)

    def multisets(self, at_least=0, at_most=None):
        """Bags of things without labels, where the same one can be in it several times."""
        return self._many("multisets", at_least, at_most, False)

    def subsets(self, at_least=0, at_most=None):
        """Sets of different things without labels."""
        return self._many("subsets", at_least, at_most, False)

    # -- counting --
    def count(self, n):
        """How many things of size n there are."""
        n = _whole_number(n, "the size")
        if n < 0:
            return 0
        for k in range(len(self._found), n + 1):
            self._at(k)
        return self._at(n)

    def counts(self, n):
        """How many there are of the sizes 0, 1, ..., n - 1, as a list."""
        return [self.count(k) for k in range(_whole_number(n, "the number of sizes"))]

    def generating_function(self):
        """The counts as a PowerSeries. With labels they are divided by n!, the exponential generating function."""
        if self.labelled:
            return PowerSeries(lambda n: (self.count(n), int(factorial(n))))
        return PowerSeries(self.count)

    def _least(self):
        """The smallest size of all things in this class, or _NEVER."""
        if self._low is None:
            nodes = [self]
            for node in nodes:
                nodes += [c for c in node._inside() if not any(c is d for d in nodes)]
            low = {id(node): _NEVER for node in nodes}
            changed = True
            while changed:
                changed = False
                for node in nodes:
                    new = min(node._least_from([low[id(c)] for c in node._inside()]), _NEVER)
                    if new < low[id(node)]:
                        low[id(node)], changed = new, True
            for node in nodes:
                node._low = low[id(node)]
        return self._low

    def _at(self, n):
        if n not in self._found:
            if n < self._least():
                self._found[n] = 0
                return 0
            if n in self._working:
                raise ValueError(f"{self._text} is defined by things of the same size, so it can't be counted")
            self._working.add(n)
            try:
                self._found[n] = self._work_out(n)
            finally:
                self._working.discard(n)
        return self._found[n]

    def _choose(self, n, k):
        return _binomial(n, min(k, n - k)) if self.labelled else 1

    # -- one kind of node: the atom --
    def _inside(self):
        return ()

    def _least_from(self, _):
        return self._size

    def _work_out(self, n):
        return int(n == self._size)

    def _all(self, n, labels):
        if n == self._size:
            yield labels[0] if labels else self._atom

    def _draw(self, n, labels, chance):
        return labels[0] if labels else self._atom

    # -- things --
    def list(self, n):
        """All things of size n."""
        n = _whole_number(n, "the size")
        if not self.count(n):
            return []
        return list(self._all(n, tuple(range(1, n + 1)) if self.labelled else None))

    def random(self, n, seed=None):
        """One thing of size n, where all have the same chance. The same seed gives the same one."""
        n = _whole_number(n, "the size")
        if not self.count(n):
            raise ValueError(f"there is nothing of size {n} in this class")
        return self._draw(n, tuple(range(1, n + 1)) if self.labelled else None, Random(seed))

    def __repr__(self):
        return f"<class {self._text}{' with labels' if self.labelled else ''}>"


def _pick(options, chance):
    """One of the (weight, what) with a chance that is its weight."""
    options = [(w, what) for w, what in options if w]
    left = chance.randrange(sum(w for w, _ in options))
    for w, what in options:
        if left < w:
            return what
        left -= w


def _shared(labels, k, first=False):
    """All ways to give k of the labels to one part and the rest to another. With first, the one part gets the smallest label."""
    if labels is None:
        yield None, None
        return
    fixed, free = (labels[:1], labels[1:]) if first else ((), labels)
    for some in combinations(free, k - len(fixed)):
        taken = set(some)
        yield fixed + some, tuple(x for x in free if x not in taken)


def _share(labels, k, chance, first=False):
    """One of these ways."""
    if labels is None:
        return None, None
    fixed, free = (labels[:1], labels[1:]) if first else ((), labels)
    taken = set(chance.sample(free, k - len(fixed)))
    return fixed + tuple(x for x in free if x in taken), tuple(x for x in free if x not in taken)


class _Empty(CombinatorialClass):
    def __init__(self, labelled):
        self._set(bool(labelled), "1")

    def _least_from(self, _):
        return 0

    def _work_out(self, n):
        return int(n == 0)

    def _all(self, n, labels):
        if n == 0:
            yield ()

    def _draw(self, n, labels, chance):
        return ()


class _Later(CombinatorialClass):
    """A class that stands in its own definition."""

    def __init__(self, labelled, name):
        self._set(bool(labelled), name)
        self._means = None

    def _inside(self):
        if self._means is None:
            raise ValueError("this class can only be used after its rule is complete")
        return (self._means,)

    def _least_from(self, low):
        return low[0]

    def _work_out(self, n):
        return self._means._at(n)

    def _all(self, n, labels):
        return self._means._all(n, labels)

    def _draw(self, n, labels, chance):
        return self._means._draw(n, labels, chance)


class _Sum(CombinatorialClass):
    def __init__(self, a, b):
        self._set(a.labelled, f"{a._text} + {b._text}")
        self._two = a, b

    def _inside(self):
        return self._two

    def _least_from(self, low):
        return min(low)

    def _work_out(self, n):
        return self._two[0]._at(n) + self._two[1]._at(n)

    def _all(self, n, labels):
        for c in self._two:
            if c._at(n):
                yield from c._all(n, labels)

    def _draw(self, n, labels, chance):
        return _pick([(c._at(n), c) for c in self._two], chance)._draw(n, labels, chance)


class _Product(CombinatorialClass):
    """The parts one after the other. _tails[k] counts what the parts from k on can do together."""

    def __init__(self, parts):
        self._set(parts[0].labelled, "*".join(f"({c._text})" if isinstance(c, _Sum) else c._text for c in parts))
        self._parts = tuple(parts)
        self._rest = parts[1] if len(parts) == 2 else _Product(parts[1:])

    def _inside(self):
        return self._parts[0], self._rest

    def _least_from(self, low):
        return sum(low)

    def _splits(self, n):
        a, b = self._parts[0], self._rest
        for k in range(a._least(), n - b._least() + 1):
            count = a._at(k)
            if count:
                count *= b._at(n - k) * self._choose(n, k)
                if count:
                    yield count, k

    def _work_out(self, n):
        return sum(count for count, _ in self._splits(n))

    def _all(self, n, labels):
        a, b = self._parts[0], self._rest
        for _, k in self._splits(n):
            for mine, theirs in _shared(labels, k):
                rest = list(b._all(n - k, theirs))
                for x in a._all(k, mine):
                    for y in rest:
                        yield (x,) + (y if isinstance(b, _Product) else (y,))

    def _draw(self, n, labels, chance):
        a, b = self._parts[0], self._rest
        k = _pick(self._splits(n), chance)
        mine, theirs = _share(labels, k, chance)
        y = b._draw(n - k, theirs, chance)
        return (a._draw(k, mine, chance),) + (y if isinstance(b, _Product) else (y,))


class _Many(CombinatorialClass):
    """Sequences, cycles, sets, multisets or subsets of things from another class.

    _exact(k, n) counts those with exactly k things. Without an upper limit there are infinitely many k, but a thing has at least
    the size 1, so only those up to n matter. _any(n) has quicker formulas for all k together.
    """

    def __init__(self, of, kind, low, high):
        limits = [f"at_least={low}"] * (low != (kind == "cycles")) + [f"at_most={high}"] * (high is not None)
        self._set(of.labelled, f"{'(' + of._text + ')' if isinstance(of, (_Sum, _Product)) else of._text}.{kind}({', '.join(limits)})")
        self._of, self._kind, self._from, self._to = of, kind, low, high
        self._some, self._all_of = {}, {}

    def _inside(self):
        return (self._of,)

    def _least_from(self, low):
        return self._from * low[0]

    def _work_out(self, n):
        if self._of._least() == 0 and self._of._at(0):
            raise ValueError(f"{self._text} doesn't work, because {self._of._text} has something of size 0, and any number of those could be in it")
        if self._to is not None:
            return sum(self._exact(k, n) for k in range(self._from, min(self._to, n) + 1))
        return self._any(n) - sum(self._exact(k, n) for k in range(self._from))

    # -- counting --
    def _any(self, n, kind=None):
        """How many there are with any number of things in them."""
        kind, a = kind or self._kind, self._of
        key = kind, n
        if key in self._all_of:
            return self._all_of[key]
        if n == 0:
            out = int(kind != "cycles")
        elif kind == "sequences":
            out = sum(a._at(k) * self._any(n - k, kind) * self._choose(n, k) for k in range(1, n + 1) if a._at(k))
        elif kind == "sets":
            out = sum(a._at(k) * self._any(n - k) * self._choose(n - 1, k - 1) for k in range(1, n + 1) if a._at(k))
        elif kind == "cycles" and self.labelled:
            out = sum(a._at(k) * self._any(n - k, "sequences") * self._choose(n - 1, k - 1) for k in range(1, n + 1) if a._at(k))
        elif kind == "cycles":                         # those that look the same after 1/d of a turn
            out = sum(int(totient(d)) * self._marked(n // d) for d in _divisors(n)) // n
        else:                                          # n*m(n) = c(1)*m(n - 1) + c(2)*m(n - 2) + ...
            out = sum(self._euler(k, kind) * self._any(n - k, kind) for k in range(1, n + 1)) // n
        self._all_of[key] = out
        return out

    def _marked(self, n):
        """Without labels: sequences of size n, times the size of their first thing."""
        a = self._of
        return sum(k * a._at(k) * self._any(n - k, "sequences") for k in range(1, n + 1) if a._at(k))

    def _euler(self, k, kind):
        key = kind, "euler", k
        if key not in self._all_of:
            sign = -1 if kind == "subsets" else 1
            self._all_of[key] = sum(d * self._of._at(d) * (sign if k // d % 2 == 0 else 1) for d in _divisors(k))
        return self._all_of[key]

    def _exact(self, k, n, kind=None):
        """How many there are of size n with exactly k things in them."""
        kind, a = kind or self._kind, self._of
        if k == 0:
            return int(n == 0 and kind != "cycles")
        if n < k * a._least():
            return 0
        key = kind, k, n
        if key in self._some:
            return self._some[key]
        sizes = [j for j in range(1, n + 1) if a._at(j)]
        if kind == "sequences":
            out = sum(a._at(j) * self._exact(k - 1, n - j, kind) * self._choose(n, j) for j in sizes)
        elif self.labelled:
            rest = "sequences" if kind == "cycles" else kind
            out = sum(a._at(j) * self._exact(k - 1, n - j, rest) * self._choose(n - 1, j - 1) for j in sizes)
        elif kind == "cycles":
            out = sum(int(totient(d)) * self._exact(k // d, n // d, "sequences") for d in _divisors(k) if n % d == 0) // k
        else:
            sign = -1 if kind == "subsets" else 1
            out = sum((sign if i % 2 == 0 else 1) * a._at(j) * self._exact(k - i, n - i * j, kind)
                      for i in range(1, k + 1) for j in sizes if i * j <= n) // k
        self._some[key] = out
        return out

    # -- listing --
    def _rows(self, k, n, labels, first):
        """All sequences of k things. With first, each thing has the smallest label that is left, so these are sets."""
        if k == 0:
            if n == 0:
                yield ()
            return
        a = self._of
        for j in range(max(1, a._least()), n - (k - 1) * max(1, a._least()) + 1):
            if a._at(j):
                for mine, theirs in _shared(labels, j, first != ""):
                    rest = list(self._rows(k - 1, n - j, theirs, first if first == "all" else ""))
                    if rest:
                        for x in a._all(j, mine):
                            for y in rest:
                                yield (x,) + y

    def _all(self, n, labels):
        a, kind = self._of, self._kind
        most = n if self._to is None else min(self._to, n)
        for k in range(most, self._from - 1, -1):
            if not self._exact(k, n):
                continue
            if self.labelled or kind == "sequences":
                yield from self._rows(k, n, labels, {"sets": "all", "cycles": "one"}.get(kind, ""))
            elif kind == "cycles":
                for row in self._rows(k, n, None, ""):
                    if row == _first_turn(row):
                        yield row
            else:
                yield from self._bags(k, n, 1)

    def _bags(self, k, n, smallest):
        """Multisets or subsets of k things, none smaller than this."""
        if k == 0:
            if n == 0:
                yield ()
            return
        a = self._of
        for j in range(smallest, n // k + 1):
            if a._at(j):
                things = sorted(a._all(j, None), key=repr)
                ways = combinations if self._kind == "subsets" else combinations_with_replacement
                for i in range(1, k + 1 if j * k == n else k):
                    rest = list(self._bags(k - i, n - i * j, j + 1))
                    for some, more in product(ways(things, i), rest) if rest else ():
                        yield some + more

    # -- drawing --
    def _draw(self, n, labels, chance):
        if self._to is None and not any(self._exact(k, n) for k in range(self._from)):
            return self._draw_some(None, n, labels, chance, self._kind)
        most = n if self._to is None else min(self._to, n)
        k = _pick([(self._exact(k, n), k) for k in range(self._from, most + 1)], chance)
        return self._draw_some(k, n, labels, chance, self._kind)

    def _left(self, k, i, n, kind):
        """The count for k - i things, or for any number."""
        return self._any(n, kind) if k is None else self._exact(k - i, n, kind)

    def _draw_some(self, k, n, labels, chance, kind):
        """One with k things, or with any number of them if k is None."""
        a = self._of
        if n == 0 or k == 0:
            return ()
        sizes = [j for j in range(1, n + 1) if a._at(j)]
        if kind == "sequences" or self.labelled:
            rest = "sequences" if kind == "cycles" else kind
            first = kind != "sequences"
            j = _pick([(a._at(j) * self._left(k, 1, n - j, rest) * (self._choose(n - 1, j - 1) if first else self._choose(n, j)), j)
                       for j in sizes], chance)
            mine, theirs = _share(labels, j, chance, first)
            return (a._draw(j, mine, chance),) + self._draw_some(None if k is None else k - 1, n - j, theirs, chance, rest)
        if kind == "cycles":
            return self._draw_cycle(k, n, chance)
        while True:
            # a multiset: j times the same thing of size s has the weight s in the formulas (or 1 if k is fixed)
            out, left, more = [], n, k
            while left:
                i, j = _pick([((j if k is None else 1) * a._at(j) * self._left(more, i, left - i * j, "multisets"), (i, j)) for j in sizes
                              for i in range(1, (left // j if k is None else min(more, left // j)) + 1)], chance)
                out += [(j, a._draw(j, None, chance))] * i
                left, more = left - i * j, None if k is None else more - i
            if kind == "multisets" or len({x for _, x in out}) == len(out):
                return tuple(x for _, x in sorted(out, key=lambda pair: (pair[0], repr(pair[1]))))

    def _draw_cycle(self, k, n, chance):
        a = self._of
        if k is None:
            d = _pick([(int(totient(d)) * self._marked(n // d), d) for d in _divisors(n)], chance)
            size = n // d
            j = _pick([(j * a._at(j) * self._any(size - j, "sequences"), j) for j in range(1, size + 1) if a._at(j)], chance)
            row = (a._draw(j, None, chance),) + self._draw_some(None, size - j, None, chance, "sequences")
        else:
            d = _pick([(int(totient(d)) * self._exact(k // d, n // d, "sequences"), d) for d in _divisors(k) if n % d == 0], chance)
            row = self._draw_some(k // d, n // d, None, chance, "sequences")
        row = row * d
        return _first_turn(row)


def _first_turn(row):
    """Of all the ways to begin a circle, the one that is always taken."""
    texts = [repr(x) for x in row]
    i = min(range(len(row)), key=lambda i: texts[i:] + texts[:i])
    return row[i:] + row[:i]


def _divisors(n):
    return [int(d) for d in divisors(n)]
