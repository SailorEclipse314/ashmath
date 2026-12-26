"""Sigma-algebras, pi-systems and Dynkin systems on finitely many points.

On finitely many points, a sigma-algebra is the same as a way to cut the points into blocks, its atoms: the sets in
it are the unions of atoms. So a SigmaAlgebra keeps only the atoms, as bits of whole numbers.
"""

from ..topology.finite_spaces import _bits, _mask, _numbered

__all__ = ["SigmaAlgebra", "is_sigma_algebra", "is_pi_system", "is_dynkin_system", "dynkin_system"]

_MOST_ATOMS = 20               # sets() makes a list of 2**20 sets at most


class SigmaAlgebra:
    """The sets that can be measured, on finitely many points.

    Parameters
    ----------
    points : int or list
        The points. A whole number n stands for 1, 2, ..., n.
    sets : list, optional
        Sets of points. The sigma-algebra is the smallest one with all of them in it.

    Raises
    ------
    ValueError
        If two points are the same, or a set has something else in it.

    See Also
    --------
    FiniteMeasure : Gives each of the sets a size.
    is_sigma_algebra : Checks a list of sets.
    RealSet : Sets of real numbers, all of which can be measured.
    FiniteSpace : Open sets instead.

    Notes
    -----
    ``A in F`` says if the set A can be measured, and ``F <= G`` if all sets of F are in G. ``F & G`` has the sets
    that are in both, and ``F | G`` is the smallest one with both in it. len(F) is the number of sets.

    SigmaAlgebra.power_set(points) has all sets, SigmaAlgebra.trivial(points) only the empty and the whole one.
    SigmaAlgebra.from_function(points, f) has what you can say when you know only the value of f.

    Examples
    --------
    >>> F = SigmaAlgebra(4, [[1], [1, 2]])
    >>> F.atoms()
    [{1}, {2}, {3, 4}]
    >>> len(F), [2, 3, 4] in F, [3] in F
    (8, True, False)
    >>> F.is_measurable(lambda x: min(x, 3)), F.is_measurable(lambda x: x)
    (True, False)
    >>> parity = SigmaAlgebra.from_function(4, lambda x: x % 2)
    >>> parity.atoms()
    [{1, 3}, {2, 4}]
    >>> (F & parity).atoms(), (F | parity).atoms()
    ([{1, 2, 3, 4}], [{1}, {2}, {3}, {4}])
    """

    def __init__(self, points, sets=()):
        self._points, self._number = _numbered(points)
        everything = (1 << len(self._points)) - 1
        atoms = [everything] if everything else []
        for A in sets:
            mask = _mask(A, self._number)
            atoms = [part for atom in atoms for part in (atom & mask, atom & ~mask) if part]
        self._set_atoms(atoms)

    def _set_atoms(self, atoms):
        self._atoms = sorted(atoms, key=lambda a: a & -a)

    def _like(self, atoms):
        new = object.__new__(SigmaAlgebra)
        new._points, new._number = self._points, self._number
        new._set_atoms(atoms)
        return new

    @classmethod
    def power_set(cls, points):
        """The one with every set in it."""
        new = cls(points)
        return new._like([1 << k for k in range(len(new._points))])

    @classmethod
    def trivial(cls, points):
        """The one with only the empty set and the set of all points."""
        return cls(points)

    @classmethod
    def from_partition(cls, blocks):
        """The one whose atoms are these blocks, which must not overlap."""
        blocks = [list(block) for block in blocks]
        return cls([x for block in blocks for x in block], blocks)

    @classmethod
    def from_function(cls, points, *functions):
        """The smallest one for which the functions can be measured: it can only tell points apart if one of the
        functions does."""
        new = cls(points)
        found = {}
        for k, x in enumerate(new._points):
            key = tuple(f(x) for f in functions)
            found[key] = found.get(key, 0) | 1 << k
        return new._like(list(found.values()))

    @classmethod
    def borel(cls, space):
        """The Borel sets of a FiniteSpace: the smallest one with all open sets."""
        return cls(list(space.points), space.open_sets())

    @property
    def points(self):
        """All points, as a list."""
        return list(self._points)

    def _set(self, mask):
        return {self._points[k] for k in _bits(mask)}

    def atoms(self):
        """The smallest sets in it that aren't empty. Every other one is made of these."""
        return [self._set(a) for a in self._atoms]

    def atom(self, x):
        """The smallest set in it with the point x."""
        bit = _mask([x], self._number)
        return self._set(next(a for a in self._atoms if a & bit))

    def _masks(self):
        if len(self._atoms) > _MOST_ATOMS:
            raise ValueError(f"these are 2**{len(self._atoms)} sets, too many for a list")
        masks = [0]
        for a in self._atoms:
            masks += [m | a for m in masks]
        return masks

    def sets(self):
        """All of its sets, the smaller ones first."""
        return [self._set(m) for m in sorted(self._masks(), key=lambda m: (bin(m).count("1"), list(_bits(m))))]

    def __len__(self):
        return 2 ** len(self._atoms)

    def _has(self, mask):
        return all(a & mask in (0, a) for a in self._atoms)

    def __contains__(self, A):
        try:
            return self._has(_mask(A, self._number))
        except (ValueError, TypeError):
            return False

    def _translated(self, other):
        """The atoms of another one, with our numbers for the points."""
        if not isinstance(other, SigmaAlgebra):
            raise TypeError("this needs another SigmaAlgebra")
        if other._points == self._points:
            return other._atoms
        if set(other._number) != set(self._number):
            raise ValueError("both need the same points")
        return [_mask(a, self._number) for a in other.atoms()]

    def __eq__(self, other):
        if not isinstance(other, SigmaAlgebra):
            return NotImplemented
        return set(self._number) == set(other._number) and set(self._atoms) == set(self._translated(other))

    def __hash__(self):
        return hash(frozenset(frozenset(a) for a in self.atoms()))

    def __le__(self, other):
        if not isinstance(other, SigmaAlgebra):
            return NotImplemented
        theirs = self._translated(other)
        return all(b & a in (0, b) for a in self._atoms for b in theirs)

    def __ge__(self, other):
        return other <= self if isinstance(other, SigmaAlgebra) else NotImplemented

    def __lt__(self, other):
        return self <= other and self != other if isinstance(other, SigmaAlgebra) else NotImplemented

    def __gt__(self, other):
        return other < self if isinstance(other, SigmaAlgebra) else NotImplemented

    def __or__(self, other):
        if not isinstance(other, SigmaAlgebra):
            return NotImplemented
        return self._like([a & b for a in self._atoms for b in self._translated(other) if a & b])

    def __and__(self, other):
        if not isinstance(other, SigmaAlgebra):
            return NotImplemented
        joined = []
        for a in self._atoms + self._translated(other):
            near = [b for b in joined if a & b]
            for b in near:
                a |= b
            joined = [b for b in joined if b not in near] + [a]
        return self._like(joined)

    def __repr__(self):
        n, k = len(self._points), len(self._atoms)
        return f"<sigma-algebra with 2**{k} sets on {n} point{'' if n == 1 else 's'}>"

    def is_measurable(self, f, to=None):
        """Can the function f be measured? With to, a SigmaAlgebra on its values, the points that go to a set of
        that must be a set of this one. Without it, f must have only one value on each atom."""
        values = [f(x) for x in self._points]
        if to is None:
            return all(all(values[k] == values[next(_bits(a))] for k in _bits(a)) for a in self._atoms)
        return all(self._has(sum(1 << k for k, v in enumerate(values) if v in atom)) for atom in to.atoms())

    def preimage(self, f, points):
        """The sigma-algebra on other points that f brings back from this one: f takes them to points of this one."""
        new = SigmaAlgebra(points)
        places = [next(i for i, a in enumerate(self._atoms) if a & _mask([f(x)], self._number)) for x in new._points]
        found = {}
        for k, i in enumerate(places):
            found[i] = found.get(i, 0) | 1 << k
        return new._like(list(found.values()))

    def trace(self, A):
        """What is left of its sets on a set A of points."""
        mask = _mask(A, self._number)
        parts = [self._set(a & mask) for a in self._atoms if a & mask]
        return SigmaAlgebra([x for x in self._points if x in set().union(*parts)], parts)

    def hull(self, A):
        """The smallest of its sets that has all of A in it."""
        mask = _mask(A, self._number)
        return self._set(sum(a for a in self._atoms if a & mask))

    def kernel(self, A):
        """The largest of its sets that is inside A."""
        mask = _mask(A, self._number)
        return self._set(sum(a for a in self._atoms if a & mask == a))

    def product(self, other):
        """The product with another one. The points are the pairs."""
        if not isinstance(other, SigmaAlgebra):
            raise TypeError("this needs another SigmaAlgebra")
        pairs = [(x, y) for x in self._points for y in other._points]
        return SigmaAlgebra._with_atoms(pairs, [{(x, y) for x in a for y in b}
                                                                 for a in self.atoms() for b in other.atoms()])

    @classmethod
    def _with_atoms(cls, points, atoms):
        new = cls(points)
        return new._like([_mask(a, new._number) for a in atoms])


def _all_masks(points, sets):
    points, number = _numbered(points)
    return points, (1 << len(points)) - 1, {_mask(A, number) for A in sets}


def is_sigma_algebra(points, sets):
    """Whether a list of sets is a sigma-algebra.

    Parameters
    ----------
    points : int or list
        All points. A whole number n stands for 1, 2, ..., n.
    sets : list
        The sets to check.

    Returns
    -------
    bool
        True if the set of all points is there, and so are the rest of each set and the union of any two.

    See Also
    --------
    SigmaAlgebra : Makes one from any sets.
    is_dynkin_system, is_pi_system : Two weaker conditions. Both together are as strong.
    is_topology : For open sets.

    Examples
    --------
    >>> is_sigma_algebra(3, [[], [1], [2, 3], [1, 2, 3]])
    True
    >>> is_sigma_algebra(3, [[], [1], [1, 2, 3]])
    False
    """
    _, everything, masks = _all_masks(points, sets)
    return everything in masks and all(everything & ~a in masks for a in masks) and \
        all(a | b in masks for a in masks for b in masks)


def is_pi_system(sets):
    """Whether the intersection of any two of these sets is one of them too.

    If two measures of the same total size agree on a pi-system, they agree on the whole sigma-algebra that it makes.

    Parameters
    ----------
    sets : list
        The sets.

    Returns
    -------
    bool
        True if there is a set, and all intersections are there.

    See Also
    --------
    is_dynkin_system : Goes with it, in Dynkin's pi-lambda theorem.

    Examples
    --------
    >>> is_pi_system([[1], [1, 2], [1, 2, 3]])
    True
    >>> is_pi_system([[1, 2], [2, 3]])
    False
    """
    sets = {frozenset(A) for A in sets}
    return bool(sets) and all(a & b in sets for a in sets for b in sets)


def is_dynkin_system(points, sets):
    """Whether a list of sets is a Dynkin system, also called a lambda-system.

    Parameters
    ----------
    points : int or list
        All points. A whole number n stands for 1, 2, ..., n.
    sets : list
        The sets to check.

    Returns
    -------
    bool
        True if the set of all points is there, and so are the rest of each set and the union of any two that don't
        overlap.

    See Also
    --------
    dynkin_system : Makes one from any sets.
    is_sigma_algebra : Also needs the unions of sets that overlap.

    Examples
    --------
    >>> pairs = [[], [1, 2], [3, 4], [1, 3], [2, 4], [1, 4], [2, 3], [1, 2, 3, 4]]
    >>> is_dynkin_system(4, pairs), is_sigma_algebra(4, pairs)
    (True, False)
    """
    _, everything, masks = _all_masks(points, sets)
    return everything in masks and all(everything & ~a in masks for a in masks) and \
        all(a | b in masks for a in masks for b in masks if not a & b)


def dynkin_system(points, sets):
    """The smallest Dynkin system with some sets in it.

    Parameters
    ----------
    points : int or list
        All points. A whole number n stands for 1, 2, ..., n.
    sets : list
        The sets that must be in it.

    Returns
    -------
    list of set
        Its sets, the smaller ones first.

    See Also
    --------
    SigmaAlgebra : The smallest sigma-algebra. It's the same if the sets are a pi-system.

    Examples
    --------
    >>> dynkin_system(4, [[1, 2], [2, 3]])
    [set(), {1, 2}, {1, 4}, {2, 3}, {3, 4}, {1, 2, 3, 4}]
    >>> len(SigmaAlgebra(4, [[1, 2], [2, 3]]))
    16
    """
    points, everything, masks = _all_masks(points, sets)
    masks |= {0, everything}
    new = list(masks)
    while new:
        a = new.pop()
        for c in [everything & ~a] + [a | b for b in list(masks) if not a & b]:
            if c not in masks:
                masks.add(c)
                new.append(c)
    return [{points[k] for k in _bits(m)} for m in sorted(masks, key=lambda m: (bin(m).count("1"), list(_bits(m))))]
