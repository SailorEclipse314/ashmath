"""Partial orders: sets where some things are below others, and some can't be compared."""

from ..number_theory.arithmetic_functions import divisors
from .relations import _bits, Relation
from .sets import _items, _whole, subsets

__all__ = ["Poset"]

_MOST_DOWN_SETS = 2 * 10**5          # count_linear_extensions stops here


def _count(mask):
    return bin(mask).count("1")


class Poset:
    """A finite partially ordered set: some things are below others, and some can't be compared.

    Parameters
    ----------
    pairs : iterable of pairs, or a Relation
        Pairs (a, b) where a is below b. What follows from them is added: with (1, 2) and (2, 3), 1 is also
        below 3.
    on : iterable, optional
        Everything in the set. It is only needed for things that aren't in any pair.

    Raises
    ------
    ValueError
        If two things would be below each other, or a pair has something that isn't in the set.

    See Also
    --------
    Relation : Any set of pairs, with is_partial_order to check it.
    Plot.draw : Draws the Hasse diagram of a Poset.
    FiniteSpace.from_order : The topology of an order.

    Notes
    -----
    Other ways to make one are Poset.where(items, rule), Poset.chain(n), Poset.antichain(n), Poset.divisors(n),
    Poset.subsets(items) and Poset.from_space(X).

    In a chain any two things can be compared, and in an antichain no two can. b covers a if it is above a
    with nothing in between. These pairs are the lines of the Hasse diagram.

    Examples
    --------
    >>> P = Poset.divisors(12)
    >>> P.is_below(2, 6), P.is_below(4, 6)
    (True, False)
    >>> P.covers()
    [(1, 2), (1, 3), (2, 4), (2, 6), (3, 6), (4, 12), (6, 12)]
    >>> P.join(4, 6), P.meet(4, 6)
    (12, 2)
    >>> P.height(), P.width(), P.count_linear_extensions()
    (4, 2, 5)
    >>> P.mobius(1, 6)
    1
    >>> Poset([("socks", "shoes"), ("trousers", "shoes")]).minimal()
    ['socks', 'trousers']
    """

    __slots__ = {"items": "Everything in the set, as a tuple.", "_place": "", "_up": "", "_down": ""}

    def __init__(self, pairs, on=None):
        if on is None and isinstance(pairs, Relation):
            on = pairs.left
        relation = Relation(pairs, on)
        self._set(relation.left, relation.reflexive_closure().transitive_closure()._rows)
        for i, (up, down) in enumerate(zip(self._up, self._down)):
            both = up & down & ~(1 << i)
            if both:
                other = self.items[next(_bits(both))]
                raise ValueError(f"{self.items[i]!r} and {other!r} are below each other")

    def _set(self, items, up):
        """up[i] has a bit for everything that isn't below thing i but can be compared: itself and all above."""
        self.items = tuple(items)
        self._place = {x: i for i, x in enumerate(self.items)}
        self._up = list(up)
        self._down = [0] * len(self.items)
        for i, row in enumerate(self._up):
            for j in _bits(row):
                self._down[j] |= 1 << i

    @classmethod
    def _of(cls, items, up):
        new = object.__new__(cls)
        new._set(items, up)
        return new

    # ----- ways to make one -----

    @classmethod
    def where(cls, items, rule):
        """The order where a is below b if rule(a, b) is true. The rule can be like <= or like <."""
        found = Relation.where(items, rule).reflexive_closure()
        new = cls(found)
        for a, now, before in zip(new.items, new._up, found._rows):
            if now != before:
                c = new.items[next(_bits(now & ~before))]
                raise ValueError(f"the rule isn't an order: steps lead from {a!r} up to {c!r}, but it doesn't put "
                                 f"{a!r} below {c!r}")
        return new

    @classmethod
    def chain(cls, n):
        """The numbers 1 to n in their usual order."""
        return cls._of(range(1, _whole(n, "n") + 1), [((1 << n) - 1) >> i << i for i in range(n)])

    @classmethod
    def antichain(cls, n):
        """The numbers 1 to n, where no two can be compared."""
        return cls._of(range(1, _whole(n, "n") + 1), [1 << i for i in range(n)])

    @classmethod
    def divisors(cls, n):
        """The divisors of n, where a is below b if it divides b."""
        return cls.where(divisors(n), lambda a, b: b % a == 0)

    @classmethod
    def subsets(cls, items):
        """All subsets, as frozensets, where a is below b if b has everything in a."""
        return cls.where(map(frozenset, subsets(items)), lambda a, b: a <= b)

    @classmethod
    def from_space(cls, space):
        """The order of a FiniteSpace: a is below b if every open set with b in it has a too.
        Two points must not have just the same open sets."""
        if not space.is_t0():
            raise ValueError("two points have the same open sets, so this space gives no order")
        return cls.where(space._points, lambda a, b: space._near[space._number[b]] >> space._number[a] & 1)

    # ----- one thing or two -----

    def _at(self, x):
        try:
            return self._place[x]
        except KeyError:
            raise ValueError(f"{x!r} isn't in the poset") from None

    def _named(self, mask):
        return {self.items[i] for i in _bits(mask)}

    def _mask(self, items):
        return sum({1 << self._at(x) for x in items})

    def is_below(self, a, b):
        """Is a below b, or the same?"""
        return bool(self._up[self._at(a)] >> self._at(b) & 1)

    def is_comparable(self, a, b):
        """Is one of them below the other, or are they the same?"""
        return self.is_below(a, b) or self.is_below(b, a)

    def up_set(self, *items):
        """These and all that is above at least one of them."""
        found = 0
        for x in items:
            found |= self._up[self._at(x)]
        return self._named(found)

    def down_set(self, *items):
        """These and all that is below at least one of them."""
        found = 0
        for x in items:
            found |= self._down[self._at(x)]
        return self._named(found)

    def interval(self, a, b):
        """All that is between a and b, with both of them."""
        return self._named(self._up[self._at(a)] & self._down[self._at(b)])

    def join(self, a, b):
        """The least thing that is above both, or None if there is none."""
        above = self._up[self._at(a)] & self._up[self._at(b)]
        return next((self.items[i] for i in _bits(above) if self._up[i] == above), None)

    def meet(self, a, b):
        """The greatest thing that is below both, or None if there is none."""
        below = self._down[self._at(a)] & self._down[self._at(b)]
        return next((self.items[i] for i in _bits(below) if self._down[i] == below), None)

    def mobius(self, a, b):
        """The Möbius function: 1 if a is b, and otherwise minus the sum of mobius(a, c) for all c from a
        up to but not including b. It is 0 if a isn't below b. For divisors it is that of number theory, mobius(b/a)."""
        a, b = self._at(a), self._at(b)
        between = self._up[a] & self._down[b]
        value = {}
        for i in sorted(_bits(between), key=lambda i: _count(self._down[i])):
            value[i] = 1 if i == a else -sum(value[j] for j in _bits(between & self._down[i] & ~(1 << i)))
        return value.get(b, 0)

    # ----- all of it -----

    def covers(self):
        """The pairs (a, b) where b is above a with nothing in between."""
        return [(self.items[i], self.items[j]) for i, j in self._edges()]

    def _edges(self):
        found = []
        for i, up in enumerate(self._up):
            for j in _bits(up & ~(1 << i)):
                if up & self._down[j] == 1 << i | 1 << j:
                    found.append((i, j))
        return found

    def minimal(self):
        """The things with nothing below them, as a list."""
        return [x for i, x in enumerate(self.items) if self._down[i] == 1 << i]

    def maximal(self):
        """The things with nothing above them, as a list."""
        return [x for i, x in enumerate(self.items) if self._up[i] == 1 << i]

    def least(self):
        """The one that is below everything, or None if there is none."""
        full = (1 << len(self.items)) - 1
        return next((x for i, x in enumerate(self.items) if self._up[i] == full), None)

    def greatest(self):
        """The one that is above everything, or None if there is none."""
        full = (1 << len(self.items)) - 1
        return next((x for i, x in enumerate(self.items) if self._down[i] == full), None)

    def is_chain(self, items=None):
        """Can any two of these be compared? Without items, it is about the whole set."""
        mask = self._mask(self.items if items is None else items)
        return all(not mask & ~(self._up[i] | self._down[i]) for i in _bits(mask))

    def is_antichain(self, items=None):
        """Can no two of these be compared? Without items, it is about the whole set."""
        mask = self._mask(self.items if items is None else items)
        return all(mask & (self._up[i] | self._down[i]) == 1 << i for i in _bits(mask))

    def is_lattice(self):
        """Do any two things have a join and a meet? The empty set doesn't count."""
        return bool(self.items) and all(self.join(a, b) is not None and self.meet(a, b) is not None
                                        for i, a in enumerate(self.items) for b in self.items[:i])

    def _heights(self):
        """How many things the longest chain below each one has."""
        height = [0] * len(self.items)
        for i in sorted(range(len(self.items)), key=lambda i: _count(self._down[i])):
            height[i] = max((height[j] + 1 for j in _bits(self._down[i] & ~(1 << i))), default=0)
        return height

    def levels(self):
        """The things by the length of the longest chain below them, as a list of sets."""
        height = self._heights()
        return [{x for x, h in zip(self.items, height) if h == k} for k in range(max(height, default=-1) + 1)]

    def longest_chain(self):
        """A chain with as many things as possible, from the lowest up."""
        height = self._heights()
        if not height:
            return []
        i = height.index(max(height))
        chain = [i]
        while height[i]:
            i = next(j for j in _bits(self._down[i]) if height[j] == height[i] - 1)
            chain.append(i)
        return [self.items[i] for i in reversed(chain)]

    def height(self):
        """How many things the longest chain has."""
        return max(self._heights(), default=-1) + 1

    def _matching(self):
        """For each thing the next one in its chain and the one before, or None, with as few chains as possible."""
        n = len(self.items)
        above = [self._up[i] & ~(1 << i) for i in range(n)]
        after, before = [None] * n, [None] * n
        for start in range(n):
            came, todo, seen = {}, [start], 0
            while todo:
                i = todo.pop()
                free = None
                for j in _bits(above[i] & ~seen):
                    seen |= 1 << j
                    came[j] = i
                    if before[j] is None:
                        free = j
                        break
                    todo.append(before[j])
                if free is not None:                  # change partners all the way back
                    while free is not None:
                        i = came[free]
                        before[free], after[i], free = i, free, after[i]
                    break
        return after, before

    def chain_cover(self):
        """The set split into as few chains as possible, as a list of lists. By Dilworth's theorem there are
        as many of them as things in the largest antichain."""
        after, before = self._matching()
        chains = []
        for i in range(len(self.items)):
            if before[i] is None:
                chain = [i]
                while after[chain[-1]] is not None:
                    chain.append(after[chain[-1]])
                chains.append([self.items[k] for k in chain])
        return chains

    def largest_antichain(self):
        """An antichain with as many things as possible, as a set."""
        after, before = self._matching()              # Kőnig's theorem turns the matching into an antichain
        todo = [i for i, j in enumerate(after) if j is None]
        left, right = sum(1 << i for i in todo), 0
        while todo:
            i = todo.pop()
            for j in _bits(self._up[i] & ~(1 << i) & ~right):
                right |= 1 << j
                if not left >> before[j] & 1:
                    left |= 1 << before[j]
                    todo.append(before[j])
        return self._named(left & ~right)

    def width(self):
        """How many things the largest antichain has."""
        return len(self.largest_antichain())

    def linear_extensions(self):
        """All ways to put everything in a list where nothing comes before what is below it, one at a time."""
        n = len(self.items)
        chosen, used, options = [], 0, [self._free(0)]
        while options:
            if len(chosen) == n:
                yield [self.items[i] for i in chosen]
            if not options[-1]:
                options.pop()
                if chosen:
                    used ^= 1 << chosen.pop()
                continue
            low = options[-1] & -options[-1]
            options[-1] ^= low
            chosen.append(low.bit_length() - 1)
            used |= low
            options.append(self._free(used))

    def _free(self, used):
        """What can come next once all in used are there."""
        return sum(1 << i for i, down in enumerate(self._down) if not used >> i & 1 and not down & ~used & ~(1 << i))

    def count_linear_extensions(self):
        """How many linear extensions there are. It doesn't go through them, so it can do many more, but it
        raises a ValueError if there are too many cases."""
        ways, cases = {0: 1}, 0
        for _ in self.items:
            following = {}
            for used, count in ways.items():
                for i in _bits(self._free(used)):
                    now = used | 1 << i
                    following[now] = following.get(now, 0) + count
                if cases + len(following) > _MOST_DOWN_SETS:
                    raise ValueError("this poset is too wide to count its linear extensions")
            ways, cases = following, cases + len(following)
        return next(iter(ways.values()))

    # ----- new ones and others -----

    def dual(self):
        """The same set upside down."""
        return Poset._of(self.items, self._down)

    def restrict(self, items):
        """Only these things, in the same order."""
        items = _items(items)
        places = [self._at(x) for x in items]
        return Poset._of(items, [sum(1 << k for k, j in enumerate(places) if self._up[i] >> j & 1) for i in places])

    def product(self, other):
        """The pairs (a, b), where one pair is below another if both of its parts are."""
        n = len(other.items)
        return Poset._of([(a, b) for a in self.items for b in other.items],
                         [sum(row << n * k for k in _bits(up)) for up in self._up for row in other._up])

    def isomorphism(self, other):
        """A dict that takes this poset to the other one and keeps the order, or None if there is none."""
        if len(self.items) != len(other.items):
            return None
        ours, theirs = self._kinds(), other._kinds()
        if sorted(ours) != sorted(theirs):
            return None
        n = len(self.items)
        order = sorted(range(n), key=lambda i: (ours.count(ours[i]), ours[i]))
        to, used = [None] * n, 0
        options = [iter([j for j in range(n) if theirs[j] == ours[i]]) for i in order[:1]]
        while len(options) <= n and options:
            k = len(options) - 1
            i = order[k]
            if to[i] is not None:
                used ^= 1 << to[i]
                to[i] = None
            for j in options[-1]:
                if not used >> j & 1 and all(
                        (self._up[i] >> m & 1, self._down[i] >> m & 1)
                        == (other._up[j] >> to[m] & 1, other._down[j] >> to[m] & 1) for m in order[:k]):
                    to[i] = j
                    used |= 1 << j
                    if k + 1 == n:
                        return {self.items[i]: other.items[to[i]] for i in range(n)}
                    kind = ours[order[k + 1]]
                    options.append(iter([j for j in range(n) if theirs[j] == kind]))
                    break
            else:
                options.pop()
        return None if n else {}

    def _kinds(self):
        """A number for each thing that no isomorphism can change."""
        n = len(self.items)
        kinds = [0] * n
        while True:
            seen = [(kinds[i], tuple(sorted(kinds[j] for j in _bits(self._up[i]))),
                     tuple(sorted(kinds[j] for j in _bits(self._down[i])))) for i in range(n)]
            new = [hash(s) for s in seen]             # of tuples of ints, so the same in both posets
            if len(set(new)) == len(set(kinds)):
                return new
            kinds = new

    def is_isomorphic(self, other):
        """Do the two differ only in the names of their things?"""
        return self.isomorphism(other) is not None

    def relation(self):
        """The Relation of all pairs (a, b) where a is below b or the same."""
        return Relation._of(self.items, self.items, self._up)

    def space(self):
        """The FiniteSpace where a set is open if it has everything that is below its points."""
        from ..topology.finite_spaces import FiniteSpace
        return FiniteSpace.from_order(self.items, self.is_below)

    # ----- the Hasse diagram -----

    def _drawing(self):
        """A place for each thing, and the lines between them.

        Lines that pass a level get a bend there, so that they don't run through something else. Then the
        things in each level are moved next to what they are joined to, which leaves fewer crossings."""
        edges, level = self._edges(), self._heights()
        for i in range(len(self.items)):              # what has nothing below it goes close to what is above
            above = [level[b] for a, b in edges if a == i]
            if self._down[i] == 1 << i and above:
                level[i] = min(above) - 1
        rows = [[i for i, h in enumerate(level) if h == k] for k in range(max(level, default=-1) + 1)]
        near, ways, count = {i: set() for i in range(len(self.items))}, [], len(self.items)
        for a, b in edges:
            way = [a] + list(range(count, count + level[b] - level[a] - 1)) + [b]
            for k, node in enumerate(way[1:-1]):
                rows[level[a] + 1 + k].append(node)
            count += len(way) - 2
            for x, y in zip(way, way[1:]):
                near.setdefault(x, set()).add(y)
                near.setdefault(y, set()).add(x)
            ways.append(way)

        def places(rows):
            return {node: (k - (len(row) - 1) / 2, float(y)) for y, row in enumerate(rows) for k, node in enumerate(row)}

        def crossings(place):
            total = 0
            for y, row in enumerate(rows[:-1]):
                lines = [(place[x][0], place[z][0]) for x in row for z in near[x] if place[z][1] == y + 1]
                total += sum((a - c) * (b - d) < 0 for k, (a, b) in enumerate(lines) for c, d in lines[:k])
            return total
        best = places(rows)
        fewest = crossings(best) if len(edges) <= 300 else 0
        for turn in range(12):
            if not fewest:
                break
            up = turn % 2 == 0
            for y in range(1, len(rows)) if up else range(len(rows) - 2, -1, -1):
                other = {node: k - (len(rows[y - 1 if up else y + 1]) - 1) / 2
                         for k, node in enumerate(rows[y - 1 if up else y + 1])}
                now = {node: k - (len(rows[y]) - 1) / 2 for k, node in enumerate(rows[y])}
                middle = {}
                for node in rows[y]:
                    joined = [other[x] for x in near[node] if x in other]
                    middle[node] = sum(joined) / len(joined) if joined else now[node]
                rows[y].sort(key=lambda node: middle[node])
            place = places(rows)
            found = crossings(place)
            if found < fewest:
                best, fewest = place, found
        return [best[i] for i in range(len(self.items))], [[best[node] for node in way] for way in ways]

    # ----- as a set -----

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def __contains__(self, x):
        return x in self._place

    def __eq__(self, other):
        return self.relation() == other.relation() if isinstance(other, Poset) else NotImplemented

    def __hash__(self):
        return hash(self.relation())

    def __repr__(self):
        covers = self.covers()
        in_pairs = tuple(dict.fromkeys(x for pair in covers for x in pair))
        return f"Poset({covers}" + (")" if in_pairs == self.items else f", on={list(self.items)})")

    def _made_by(self):        # for saving plots
        return "Poset", (self.covers(), list(self.items))

    def __reduce__(self):      # for pickle and copy
        return Poset, (self.covers(), self.items)
