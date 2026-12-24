"""Groups of permutations, also far too big to list, by the Schreier-Sims method."""

from ..core.integers import _product
from .groups import Group
from .permutations import Permutation, _invert, _pad

__all__ = ["PermutationGroup"]


# ---------------------------------------------------------------------------
# The chain: G = G1 > G2 > ... > 1, where each group keeps one more point (the
# base) fixed. For each level we keep the orbit of its point and, for every
# point in it, a permutation that takes the base point there. Every element is
# then a product of one of these from each level, in exactly one way. All
# permutations here are tuples of n places, counted from 0.
# ---------------------------------------------------------------------------

class _Level:
    __slots__ = ("point", "generators", "to", "back", "checked")

    def __init__(self, point, n):
        self.point = point
        self.generators = []
        self.checked = set()
        self.to = {point: tuple(range(n))}       # to[q] takes the point to q
        self.back = {point: tuple(range(n))}     # and back[q] is its inverse

    def grow(self):
        """Find the orbit again, with all the generators."""
        pending = list(self.to)
        for q in pending:
            for g in self.generators:
                r = g[q]
                if r not in self.to:
                    u = tuple([g[i] for i in self.to[q]])
                    self.to[r] = u
                    self.back[r] = _invert(u)
                    pending.append(r)


class _Chain:
    def __init__(self, generators, n, first=()):
        self.n = n
        self.one = tuple(range(n))
        self.levels = [_Level(p, n) for p in first]
        for g in generators:
            self.add(g)

    def sift(self, g, start=0):
        """(what is left of g after dividing by the levels, the level where it
        stopped). g is in the group if that is 1 after the last level."""
        for k in range(start, len(self.levels)):
            back = self.levels[k].back.get(g[self.levels[k].point])
            if back is None:
                return g, k
            g = tuple([back[i] for i in g])
        return g, len(self.levels)

    def __contains__(self, g):
        return self.sift(g)[0] == self.one

    def add(self, g):
        rest, k = self.sift(g)
        if rest != self.one:
            self._insert(rest, 0, k)

    def _insert(self, g, first, last):
        """g fixes the base points before level first, but is new there."""
        if last == len(self.levels):
            point = next(i for i, j in enumerate(g) if i != j)
            self.levels.append(_Level(point, self.n))
        # g fixes the points of the levels before last
        for k in range(last, first - 1, -1):
            self.levels[k].generators.append(g)
            self._complete(k)

    def _complete(self, k):
        """Make level k + 1 hold everything in level k that fixes its point."""
        level = self.levels[k]
        level.grow()
        checked = level.checked
        while True:
            for q in list(level.to):
                u = level.to[q]
                for number, g in enumerate(level.generators):
                    if (q, number) in checked:
                        continue
                    checked.add((q, number))
                    back = level.back[g[q]]
                    s = tuple([back[g[i]] for i in u])         # Schreier's generator
                    if s == self.one:
                        continue
                    rest, j = self.sift(s, k + 1)
                    if rest != self.one:
                        self._insert(rest, k + 1, j)
            if len(checked) == len(level.to) * len(level.generators):
                return

    def order(self):
        return _product(len(level.to) for level in self.levels)


class PermutationGroup(Group):
    """The group that some permutations make.

    Parameters
    ----------
    *generators : Permutation
        The permutations.
    identity : Permutation, optional
        The 1 of the group. You don't need it.
    name : str, optional
        A name to show.

    Raises
    ------
    TypeError
        If something isn't a Permutation.

    See Also
    --------
    Group : Everything it can do besides this.
    symmetric_group, rubiks_cube_group : Some ready-made groups.

    Notes
    -----
    The order, membership, orbits, stabilizers, is_solvable and derived_subgroup work without a list
    of all elements. So they are quick even for the 43 quintillion positions of a Rubik's cube.

    Examples
    --------
    >>> G = PermutationGroup(Permutation((1, 2)), Permutation((1, 2, 3, 4)))
    >>> G.order()
    24
    >>> Permutation((1, 3)) in G
    True
    >>> G.orbit(1)
    [1, 2, 3, 4]
    >>> G.stabilizer(1).order()
    6

    In how many ways can you color a bracelet of 6 beads with 2 colors?

    >>> dihedral_group(6).count_colorings(2)
    13
    """

    def __init__(self, *generators, identity=None, name=None):
        if len(generators) == 1 and isinstance(generators[0], (list, tuple, set)):
            generators = tuple(generators[0])
        if not all(isinstance(g, Permutation) for g in generators):
            raise TypeError("a PermutationGroup is made from Permutations")
        super().__init__(*generators, identity=Permutation(), name=name)
        self.degree = max((len(g._images) for g in self.generators), default=0)

    def _new(self, generators):
        return PermutationGroup(*generators)

    def _chain(self):
        return self._known("chain", lambda: _Chain(
            [_pad(g._images, self.degree) for g in self.generators], self.degree))

    def order(self):
        """How many elements it has."""
        return self._known("order", lambda: self._chain().order())

    def _list(self):
        if self.order() > 10 ** 6:
            raise ValueError(f"this group has {self.order()} elements, too many to list")
        return super()._list()

    def __contains__(self, x):
        return isinstance(x, Permutation) and len(x._images) <= self.degree \
            and _pad(x._images, self.degree) in self._chain()

    def base(self):
        """Points so that only the identity keeps all of them fixed."""
        return [level.point + 1 for level in self._chain().levels]

    def is_solvable(self):
        """Does the derived series end at 1?"""
        return self.derived_series()[-1].is_trivial()

    def normal_closure(self, *elements):
        """The smallest normal subgroup that has these elements."""
        for x in elements:
            if x not in self:
                raise ValueError(f"{x!r} is not in this group")
        n = self.degree
        chain = _Chain([], n)
        found = []
        pending = [x for x in elements]
        while pending:
            x = pending.pop()
            images = _pad(x._images, n)
            if images in chain:
                continue
            chain.add(images)
            found.append(x)
            pending += [g.inverse() * x * g for g in self.generators]
        return PermutationGroup(*found)

    # -- how it moves the points --
    def orbit(self, point):
        """The points that this one can go to."""
        out = [point]
        for q in out:
            for g in self.generators:
                if g(q) not in out:
                    out.append(g(q))
        return sorted(out)

    def orbits(self):
        """The orbits of 1, 2, ..., up to the last point that is moved."""
        seen, out = set(), []
        for q in range(1, self.degree + 1):
            if q not in seen:
                out.append(self.orbit(q))
                seen.update(out[-1])
        return out

    def is_transitive(self):
        """Can every point go to every other one?"""
        return len(self.orbits()) <= 1

    def stabilizer(self, *points):
        """The subgroup that keeps this point (or each of these) fixed."""
        inside = [p - 1 for p in points if p <= self.degree]
        if any(isinstance(p, bool) or not isinstance(p, int) or p < 1 for p in points):
            raise ValueError("the points of a permutation are 1, 2, 3, ...")
        chain = _Chain([_pad(g._images, self.degree) for g in self.generators],
                       self.degree, inside)
        rest = chain.levels[len(inside):]
        return PermutationGroup(*[Permutation._of(g) for level in rest
                                  for g in level.generators])

    def blocks(self, a=1, b=2):
        """The smallest blocks with a and b in one: sets of points that always
        move together. For transitive groups."""
        if not self.is_transitive():
            raise ValueError("this needs a transitive group")
        parent = list(range(self.degree + 1))

        def top(x):
            while parent[x] != x:
                x = parent[x]
            return x
        pending = [(a, b)]
        while pending:
            x, y = (top(z) for z in pending.pop())
            if x != y:
                parent[max(x, y)] = min(x, y)
                pending += [(g(x), g(y)) for g in self.generators]
        out = {}
        for x in range(1, self.degree + 1):
            out.setdefault(top(x), []).append(x)
        return list(out.values())

    def is_primitive(self):
        """Is it transitive, with no blocks but single points and all points?"""
        return self.is_transitive() and all(
            len(self.blocks(1, b)) == 1 for b in range(2, self.degree + 1))

    def cycle_index(self, n=None):
        """How many elements have each cycle type on 1, ..., n, as a dictionary."""
        n = self.degree if n is None else n
        out = {}
        for c in self.conjugacy_classes():
            kind = c[0].cycle_type(n)
            out[kind] = out.get(kind, 0) + len(c)
        return dict(sorted(out.items()))

    def count_colorings(self, colors, n=None):
        """How many ways there are to color the points 1, ..., n with this many
        colors, when two are the same if the group turns one into the other
        (Burnside's lemma and Polya counting).

            dihedral_group(6).count_colorings(2)    # 13 bracelets of 6 beads
        """
        return sum(size * colors ** len(kind)
                   for kind, size in self.cycle_index(n).items()) // self.order()
