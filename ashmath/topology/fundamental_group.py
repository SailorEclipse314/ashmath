"""The fundamental group: the loops of a shape."""

from heapq import heapify, heappop, heappush

from ..abstract_algebra.integer_matrices import abelian_group_from_relations
from ..abstract_algebra.presentations import _presented, Word
from ..core.integers import _gcd
from .homology import HomologyGroup

__all__ = ["FundamentalGroup"]


def _reduced(letters):
    """A relation without the parts that cancel, also around its ends."""
    out = []
    for a in letters:
        if out and out[-1] == a ^ 1:
            out.pop()
        else:
            out.append(a)
    i, j = 0, len(out) - 1
    while i < j and out[i] == out[j] ^ 1:
        i, j = i + 1, j - 1
    return tuple(out[i:j + 1])


def _backwards(letters):
    return tuple(a ^ 1 for a in reversed(letters))


def _standard(letters):
    """The same for all relations that say the same: turned around or started elsewhere."""
    return min(w[i:] + w[:i] for w in (letters, _backwards(letters)) for i in range(len(w)))


def _simplified(count, relations):
    """(generators that are left, relations) after using relations to write generators
    in terms of the others. Generator k is the letter 2k, and its inverse 2k + 1."""
    relations = dict(enumerate(r for r in map(_reduced, relations) if r))
    uses = {k: set() for k in range(count)}
    for i, r in relations.items():
        for a in r:
            uses[a // 2].add(i)
    size = sum(map(len, relations.values()))
    most = 10 * size + 1000
    queue = [(len(r), i) for i, r in relations.items()]
    heapify(queue)
    while queue:
        length, i = heappop(queue)
        r = relations.get(i)
        if r is None or len(r) != length:
            continue                             # it has changed since
        times = {}
        for a in r:
            times[a // 2] = times.get(a // 2, 0) + 1
        k = min((k for k, n in times.items() if n == 1), key=lambda k: len(uses[k]), default=None)
        if k is None:
            continue
        others = [j for j in uses[k] if j != i]
        if size + (length - 2) * sum(1 for j in others for a in relations[j] if a // 2 == k) > most:
            continue                             # the relations would get too long
        at = next(p for p, a in enumerate(r) if a // 2 == k)
        value = _backwards(r[at + 1:] + r[:at])
        if r[at] % 2:
            value = _backwards(value)
        put = {2 * k: value, 2 * k + 1: _backwards(value)}
        del relations[i]
        size -= length
        for a in r:
            uses[a // 2].discard(i)
        for j in others:
            old = relations.pop(j)
            new = _reduced([b for a in old for b in put.get(a, (a,))])
            size += len(new) - len(old)
            for a in old:
                uses[a // 2].discard(j)
            if new:
                relations[j] = new
                for a in new:
                    uses[a // 2].add(j)
                heappush(queue, (len(new), j))
        del uses[k]
    return list(uses), sorted({_standard(r) for r in relations.values()}, key=lambda r: (len(r), r))


def _names(n):
    return tuple("abcdefghijklmnopqrstuvwxyz"[:n]) if n <= 26 else tuple(f"a{k}" for k in range(1, n + 1))


class FundamentalGroup:
    """The fundamental group of a shape: its loops, and how they go together.

    Parameters
    ----------
    count : int
        How many generators there are.
    relations : list
        The products of generators that equal 1.

    See Also
    --------
    SimplicialComplex.fundamental_group : The usual way to get one.
    presented_group : Finite groups from relations.

    Notes
    -----
    Two loops count as the same if you can move one into the other. The generators and relations
    depend on the triangles. No method can always tell if two of these groups are the same, so
    describe() doesn't always find a name.

    Examples
    --------
    >>> G = SimplicialComplex.torus().fundamental_group()
    >>> G.describe()
    'ZZ**2'
    >>> SimplicialComplex.projective_space().fundamental_group().describe()
    'C2'
    >>> SimplicialComplex.sphere(2).fundamental_group().describe()
    'trivial group'
    """

    def __init__(self, count, relations):
        left, relations = _simplified(count, relations)
        number = {k: i for i, k in enumerate(left)}
        self._names = _names(len(left))
        self._relations = [[2 * number[a // 2] + a % 2 for a in r] for r in relations]

    @property
    def generators(self):
        """The generators, one for each kind of loop."""
        return tuple(Word([2 * k], self._names) for k in range(len(self._names)))

    @property
    def relations(self):
        """The products that equal 1."""
        return tuple(Word(r, self._names) for r in self._relations)

    def __repr__(self):
        return f"<{', '.join(self._names)} | {', '.join(map(repr, self.relations))}>"

    __str__ = __repr__

    def abelianization(self):
        """What is left when the order of a product doesn't matter."""
        n = len(self._names)
        rows = [[r.count(2 * k) - r.count(2 * k + 1) for k in range(n)] for r in self._relations]
        if not n or not rows:
            return HomologyGroup(n, [])
        return HomologyGroup(*abelian_group_from_relations(rows))

    def group(self, most=1000000):
        """This as a PermutationGroup. It raises a ValueError if the group is infinite,
        or if finding it needs more than most cosets."""
        if self.abelianization().rank:
            raise ValueError("this group is infinite")
        return _presented(self._names, self._relations, [], most)

    def describe(self):
        """A name such as 'ZZ', 'C2' or 'free group on 3 generators'. If it finds none,
        the generators and relations."""
        n, relations = len(self._names), self._relations
        if n == 0:
            return "trivial group"
        if n == 1:
            order = 0
            for r in relations:
                order = _gcd(order, abs(r.count(0) - r.count(1)))
            return f"C{order}" if order > 1 else "trivial group" if order else "ZZ"
        if not relations:
            return f"free group on {n} generators"
        if n == 2 and len(relations) == 1 and len(relations[0]) == 4 and len(set(relations[0])) == 4:
            a, b, c, d = relations[0]
            if a == c ^ 1 and b == d ^ 1:
                return "ZZ**2"
        if self.abelianization().rank == 0:
            try:
                G = self.group(5000)
            except ValueError:
                return str(self)
            return "trivial group" if G.order() == 1 else G.describe()
        return str(self)
