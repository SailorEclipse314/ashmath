"""Finite groups: subgroups, classes, quotients, series and isomorphisms."""

from ..number_theory.arithmetic_functions import lcm
from ..number_theory.combinatorics import factorial
from ..number_theory.primes import factorint, isprime

try:
    from .. import _native
    _native.subgroup_classes
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["Group", "Homomorphism"]

_MOST_ELEMENTS = 10 ** 6          # a list of more elements than this is refused
_MOST_FOR_LATTICE = 6000          # and all the subgroups of a bigger group


# ---------------------------------------------------------------------------
# The elements of a group are kept in a list, the identity first, and the work
# is done with their places in it. Finding them multiplies each by every
# generator, which also gives for each generator g its column: the list of the
# places of x*g for all x. The column of any other element comes from these.
# A subgroup or another set of elements is an int, whose bit i says whether
# element i is in it.
# ---------------------------------------------------------------------------

def _bits(mask):
    """The places of the 1s in a mask, smallest first."""
    text = bin(mask)[:1:-1]
    out, i = [], text.find("1")
    while i >= 0:
        out.append(i)
        i = text.find("1", i + 1)
    return out


def _inverse_of(x):
    return x.inverse() if hasattr(x, "inverse") else x ** -1


class Coset:
    """An element of a quotient group: a coset x*N."""

    __slots__ = ("_all", "_place")

    def __init__(self, all_cosets, place):
        self._all, self._place = all_cosets, place

    def __mul__(self, other):
        if not isinstance(other, Coset) or other._all is not self._all:
            return NotImplemented
        G, of, first = self._all
        return Coset(self._all, of[G._product(first[self._place], first[other._place])])

    def inverse(self):
        G, of, first = self._all
        return Coset(self._all, of[G._inverse(first[self._place])])

    @property
    def representative(self):
        """One of the elements in it."""
        return self._all[0].elements()[self._all[2][self._place]]

    def __eq__(self, other):
        return isinstance(other, Coset) and other._all is self._all and other._place == self._place

    def __hash__(self):
        return hash(self._place)

    def __repr__(self):
        return f"[{self.representative!r}]"


class Labelled:
    """An element of a group that was given by its multiplication table."""

    __slots__ = ("_table", "_place")

    def __init__(self, table, place):
        self._table, self._place = table, place       # table: (rows, inverses, labels)

    def __mul__(self, other):
        if not isinstance(other, Labelled) or other._table is not self._table:
            return NotImplemented
        return Labelled(self._table, self._table[0][self._place][other._place])

    def inverse(self):
        return Labelled(self._table, self._table[1][self._place])

    def __eq__(self, other):
        return isinstance(other, Labelled) and other._table is self._table \
            and other._place == self._place

    def __hash__(self):
        return hash(self._place)

    def __repr__(self):
        return str(self._table[2][self._place])


class Pair:
    """An element of a direct or semidirect product."""

    __slots__ = ("parts", "_act")

    def __init__(self, parts, act=None):
        self.parts, self._act = parts, act       # act(h) maps a to h a h**-1

    def __mul__(self, other):
        if not isinstance(other, Pair) or len(other.parts) != len(self.parts):
            return NotImplemented
        if self._act is None:
            return Pair(tuple([a * b for a, b in zip(self.parts, other.parts)]))
        (a, h), (b, k) = self.parts, other.parts
        return Pair((a * self._act(h)(b), h * k), self._act)

    def inverse(self):
        if self._act is None:
            return Pair(tuple([_inverse_of(a) for a in self.parts]))
        a, h = self.parts
        back = _inverse_of(h)
        return Pair((self._act(back)(_inverse_of(a)), back), self._act)

    def __eq__(self, other):
        return isinstance(other, Pair) and self.parts == other.parts

    def __hash__(self):
        return hash(self.parts)

    def __repr__(self):
        return "(" + ", ".join(map(repr, self.parts)) + ")"


class Group:
    """A finite group, made by some of its elements.

    Parameters
    ----------
    *generators : object
        The elements. They can be anything with ``*`` and an inverse: permutations, matrices
        from a MatrixRing, numbers modulo n, elements of a finite field, and so on.
    identity : object, optional
        The 1 of the group. You only need it if there are no generators.
    name : str, optional
        A name to show.

    Raises
    ------
    ValueError
        If there is no generator and no identity.
    ZeroDivisionError
        If a generator has no inverse.

    See Also
    --------
    symmetric_group, cyclic_group, dihedral_group : Some ready-made groups.
    PermutationGroup : Much faster for permutations.
    presented_group : From generators and relations.
    Homomorphism : Maps between groups.

    Notes
    -----
    ``x in G`` says if x is in the group, ``G * H`` is the direct product, and ``G / N`` the
    quotient by a normal subgroup. Group.from_table makes a group from its multiplication table.

    Methods that need all the elements, like conjugacy_classes and subgroups, are for groups that
    aren't too large.

    Examples
    --------
    >>> G = Group(Permutation((1, 2, 3)), Permutation((1, 2)))
    >>> G.order()
    6
    >>> G.describe()
    'S3'
    >>> G.is_abelian(), G.is_solvable()
    (False, True)
    >>> G.conjugacy_classes()
    [[()], [(1 2 3), (1 3 2)], [(1 2), (1 3), (2 3)]]
    >>> [H.describe() for H in G.subgroups()]
    ['1', 'C2', 'C2', 'C2', 'C3', 'S3']
    >>> G.is_isomorphic(dihedral_group(3))
    True
    """

    def __init__(self, *generators, identity=None, name=None):
        if len(generators) == 1 and isinstance(generators[0], (list, tuple, set)):
            generators = tuple(generators[0])
        if identity is None:
            if not generators:
                raise ValueError("a group needs a generator or its identity")
            identity = generators[0] * _inverse_of(generators[0])
        for g in generators:
            if g * _inverse_of(g) != identity:
                raise ValueError(f"{g!r} has no inverse in this group")
        self.identity = identity
        self.generators = [g for i, g in enumerate(generators)
                           if g != identity and g not in generators[:i]]
        self.name = name
        self._cache = {}

    # -- the elements --
    def _known(self, what, find):
        if what not in self._cache:
            self._cache[what] = find()
        return self._cache[what]

    def _list(self):
        """(elements, places, columns of the generators, how each was reached)"""
        def find():
            elements, places = [self.identity], {self.identity: 0}
            columns = [[] for _ in self.generators]
            reached = [None]
            for i, x in enumerate(elements):               # it grows as we go
                for k, g in enumerate(self.generators):
                    y = x * g
                    j = places.get(y)
                    if j is None:
                        j = places[y] = len(elements)
                        elements.append(y)
                        reached.append((i, k))
                        if j >= _MOST_ELEMENTS:
                            raise ValueError(f"this group has more than {_MOST_ELEMENTS} "
                                             f"elements, too many to list")
                    columns[k].append(j)
            return elements, places, columns, reached
        return self._known("list", find)

    def elements(self):
        """All its elements, the identity first."""
        return self._list()[0]

    def order(self):
        """How many elements it has."""
        return len(self.elements())

    def __len__(self):
        return self.order()

    def __iter__(self):
        return iter(self.elements())

    def __contains__(self, x):
        try:
            return x in self._list()[1]
        except TypeError:                                  # not hashable
            return False

    def _place(self, x):
        try:
            return self._list()[1][x]
        except (KeyError, TypeError):
            raise ValueError(f"{x!r} is not in this group") from None

    def _product(self, i, j):
        return self._list()[1][self.elements()[i] * self.elements()[j]]

    def _inverse(self, i):
        return self._list()[1][_inverse_of(self.elements()[i])]

    def _column(self, j):
        """The places of x * (element j), for all x."""
        columns = self._known("columns", lambda: {0: list(range(self.order()))})
        _, _, of_generator, reached = self._list()
        path = []
        while j not in columns:
            path.append(j)
            j = reached[j][0]
        for j in reversed(path):
            before, k = reached[j]
            g = of_generator[k]
            columns[j] = [g[x] for x in columns[before]]
        return columns[path[0] if path else j]

    def _times(self, places, x):
        """The places of h * (element x), for the h at these places."""
        if self.order() > 3000:                        # too many columns to keep
            _, of, _, _ = self._list()
            elements = self.elements()
            return [of[elements[h] * elements[x]] for h in places]
        column = self._column(x)
        return [column[h] for h in places]

    def _inverses(self):
        return self._known("inverses", lambda: [self._inverse(i) for i in range(self.order())])

    def _conjugations(self):
        """For each generator g, the places of g**-1 * x * g for all x."""
        def find():
            out, back = [], self._inverses()
            for g in self._list()[2]:
                # g**-1 x is the inverse of x**-1 g
                out.append([g[back[g[back[x]]]] for x in range(len(g))])
            return out
        return self._known("conjugations", find)

    # -- subgroups as masks --
    def _closure(self, places, start=1):
        """The mask of the subgroup made by these elements and the subgroup start."""
        mask, generators = start, []
        members = _bits(start)
        for g in places:
            if mask >> g & 1:
                continue
            generators.append(g)
            # Dimino's method: go through the cosets of what we have so far.
            old = members[:]
            step = [self._column(h) for h in generators]
            if start != 1:
                step += [self._column(h) for h in self._some_generators(start)]
            pending = [g]
            while pending:
                x = pending.pop()
                if mask >> x & 1:
                    continue
                new = self._times(old, x)                  # the coset old * x
                members += new
                for y in new:
                    mask |= 1 << y
                pending += [c[x] for c in step]
            members.sort()
        return mask

    def _some_generators(self, mask):
        """A few elements that generate the subgroup with this mask."""
        found = self._known("generators of", lambda: {1: []})
        if mask not in found:
            have, out, orders = 1, [], self._orders()
            for x in sorted(_bits(mask), key=lambda x: -orders[x]):
                if not have >> x & 1:
                    out.append(x)
                    found.setdefault(have, out[:-1])
                    have = self._closure([x], have)
                    if have == mask:
                        break
            found[mask] = out
        return found[mask]

    def _group_of(self, mask):
        """The subgroup with this mask."""
        def find():
            H = self.subgroup(*[self.elements()[i] for i in self._some_generators(mask)])
            H._cache["mask in"] = (self, mask)
            return H
        made = self._known("made", dict)
        if mask not in made:
            made[mask] = self if mask == (1 << self.order()) - 1 else find()
        return made[mask]

    def _mask(self, H):
        """The mask of a subgroup H of this group."""
        if H is self:
            return (1 << self.order()) - 1
        if not isinstance(H, Group):
            raise TypeError("this needs a subgroup: G.subgroup(...) makes one")
        parent, mask = H._cache.get("mask in", (None, 0))
        if parent is not self:
            mask = 0
            try:
                for i in {self._place(x) for x in H.elements()}:
                    mask |= 1 << i
            except ValueError:
                raise ValueError("this is not a subgroup of the group") from None
            H._cache["mask in"] = (self, mask)
        return mask

    def _orders(self):
        """The order of each element."""
        def find():
            out = [0] * self.order()
            for c in self._classes()[0]:
                n, x = 1, c[0]
                column = self._column(x) if len(out) <= 2000 else None
                y = x
                while y:
                    y = column[y] if column else self._product(y, x)
                    n += 1
                for x in c:
                    out[x] = n
            return out
        return self._known("orders", find)

    def _classes(self):
        """(the conjugacy classes as lists of places, the class of each place)"""
        def find():
            maps = self._conjugations()
            of, out = [None] * self.order(), []
            for x in range(self.order()):
                if of[x] is None:
                    of[x] = len(out)
                    members = [x]
                    for y in members:
                        for m in maps:
                            z = m[y]
                            if of[z] is None:
                                of[z] = len(out)
                                members.append(z)
                    out.append(members)
            return out, of
        return self._known("classes", find)

    # -- simple questions --
    def is_abelian(self):
        """Is a*b = b*a for all a and b?"""
        g = self.generators
        return all(a * b == b * a for i, a in enumerate(g) for b in g[:i])

    def exponent(self):
        """The smallest n > 0 with x**n = 1 for every x."""
        return lcm(sorted(set(self._orders())))

    def element_orders(self):
        """How many elements there are of each order: {order: how many}."""
        out = {}
        for n in self._orders():
            out[n] = out.get(n, 0) + 1
        return dict(sorted(out.items()))

    def order_of(self, x):
        """The order of an element: the smallest n > 0 with x**n = 1."""
        return self._orders()[self._place(x)]

    def is_cyclic(self):
        """Is it generated by one element?"""
        return self.is_abelian() and self.order() == self.exponent()

    def is_trivial(self):
        """Does it have only one element?"""
        return not self.generators

    def is_p_group(self):
        """Is the order a power of a prime?"""
        return len(factorint(self.order())) <= 1

    def is_perfect(self):
        """Is it its own derived subgroup?"""
        return self.derived_subgroup().order() == self.order()

    def is_simple(self):
        """Has it exactly two normal subgroups, 1 and itself?"""
        if self.is_trivial():
            return False
        if self.is_abelian():
            return isprime(self.order())
        everything = (1 << self.order()) - 1
        return self.is_perfect() and all(
            self._normal_closure([c[0]]) == everything for c in self._classes()[0][1:])

    def is_solvable(self):
        """Does the derived series end at 1?"""
        return self.derived_series()[-1].is_trivial()

    def is_nilpotent(self):
        """Does the lower central series end at 1?"""
        return self.lower_central_series()[-1].is_trivial()

    # -- subgroups --
    def subgroup(self, *generators):
        """The subgroup made by these elements."""
        if len(generators) == 1 and isinstance(generators[0], (list, tuple)):
            generators = tuple(generators[0])
        for g in generators:
            if g not in self:
                raise ValueError(f"{g!r} is not in this group")
        return self._new(generators)

    def _new(self, generators):
        return Group(*generators, identity=self.identity)

    def is_subgroup(self, H):
        """Is H a subgroup of this group?"""
        return isinstance(H, Group) and all(h in self for h in H.generators) \
            and H.identity == self.identity

    def is_normal(self, H):
        """Is H a normal subgroup: is g**-1 * h * g in H for all h in H?"""
        if not self.is_subgroup(H):
            raise ValueError("this is not a subgroup of the group")
        return all(_inverse_of(g) * h * g in H for h in H.generators for g in self.generators)

    def index(self, H):
        """How many cosets the subgroup H has."""
        if not self.is_subgroup(H):
            raise ValueError("this is not a subgroup of the group")
        return self.order() // H.order()

    def center(self):
        """The elements that commute with all others."""
        mask = 0
        for c in self._classes()[0]:
            if len(c) == 1:
                mask |= 1 << c[0]
        return self._group_of(mask)

    def centralizer(self, x):
        """The elements that commute with x, an element or a subgroup."""
        good = self.elements()
        for g in x.generators if isinstance(x, Group) else [x]:
            self._place(g)
            good = [y for y in good if y * g == g * y]
        mask = 0
        for y in good:
            mask |= 1 << self._place(y)
        return self._group_of(mask)

    def normalizer(self, H):
        """The elements g with g**-1 * H * g = H."""
        inside = self._mask(H)
        back = self._inverses()
        mask = 0
        for x, y in enumerate(self.elements()):
            inverse = self.elements()[back[x]]
            if all(inside >> self._place(inverse * h * y) & 1 for h in H.generators):
                mask |= 1 << x
        return self._group_of(mask)

    def _normal_closure(self, places, start=1):
        """The mask of the smallest normal subgroup with these elements and start."""
        mask = self._closure(places, start)
        pending = [x for x in places]
        while pending:
            x = pending.pop()
            for m in self._conjugations():
                if not mask >> m[x] & 1:
                    mask = self._closure([m[x]], mask)
                    pending.append(m[x])
        return mask

    def normal_closure(self, *elements):
        """The smallest normal subgroup that has these elements."""
        return self._group_of(self._normal_closure([self._place(x) for x in elements]))

    def core(self, H):
        """The biggest normal subgroup of the group inside H."""
        inside, mask = self._mask(H), 0
        for c in self._classes()[0]:
            if all(inside >> x & 1 for x in c):
                for x in c:
                    mask |= 1 << x
        return self._group_of(mask)

    def conjugacy_classes(self):
        """The conjugacy classes, as lists: x and y are in the same one if
        y = g**-1 * x * g for some g."""
        return [[self.elements()[i] for i in c] for c in self._classes()[0]]

    def conjugacy_class(self, x):
        """The elements g**-1 * x * g."""
        classes, of = self._classes()
        return [self.elements()[i] for i in classes[of[self._place(x)]]]

    def are_conjugate(self, x, y):
        """Is y = g**-1 * x * g for some g?"""
        of = self._classes()[1]
        return of[self._place(x)] == of[self._place(y)]

    def class_equation(self):
        """The sizes of the conjugacy classes, smallest first."""
        return sorted(len(c) for c in self._classes()[0])

    def _subgroup_classes(self):
        """The masks of all the subgroups, in lists of conjugate ones."""
        n = self.order()
        if n > _MOST_FOR_LATTICE:
            raise ValueError(f"finding every subgroup needs a group of order "
                             f"{_MOST_FOR_LATTICE} or less, not {n}")

        def find():
            maps = self._conjugations()
            if _native:
                firsts = [int.from_bytes(m, "little") for m in _native.subgroup_classes(
                    n, self._list()[2], [r or (0, 0) for r in self._list()[3]], maps)]
            else:
                firsts = None
            out, seen = [], set()

            def add(mask):
                """The class of this subgroup, if it is new."""
                if mask in seen:
                    return
                seen.add(mask)
                same = [mask]
                for H in same:
                    members = _bits(H)
                    for m in maps:
                        moved = bytearray(n // 8 + 1)
                        for x in members:
                            y = m[x]
                            moved[y >> 3] |= 1 << (y & 7)
                        moved = int.from_bytes(moved, "little")
                        if moved not in seen:
                            seen.add(moved)
                            same.append(moved)
                out.append(same)

            if firsts is not None:
                for mask in firsts:
                    add(mask)
            else:
                # Every subgroup is generated by cyclic ones of prime power
                # order, so add them one at a time. Up to conjugation.
                orders = self._orders()
                cyclic = {}
                for x in range(1, n):
                    if len(factorint(orders[x])) == 1:
                        cyclic.setdefault(self._closure([x]), x)
                add(1)
                for same in out:
                    H = same[0]
                    for x in cyclic.values():
                        if not H >> x & 1:
                            add(self._closure([x], H))
            return sorted((sorted(same) for same in out),
                          key=lambda same: (bin(same[0]).count("1"), len(same), same[0]))
        return self._known("subgroups", find)

    def subgroups(self, conjugate=True):
        """All the subgroups, smallest first. With conjugate=False, only one
        from each class of conjugate subgroups."""
        return [self._group_of(m) for same in self._subgroup_classes()
                for m in (same if conjugate else same[:1])]

    def _maximal_classes(self):
        """One maximal subgroup from each class of conjugate ones."""
        classes, out = self._subgroup_classes()[:-1], []
        for same in reversed(classes):
            if not any(same[0] & big == same[0] for bigger in out for big in bigger):
                out.append(same)
        return [self._group_of(same[0]) for same in out]

    def maximal_subgroups(self):
        """The subgroups that no other lies between them and the group."""
        masks = [m for same in self._subgroup_classes() for m in same][:-1]
        out = []
        for m in reversed(masks):                              # biggest first
            if not any(m & big == m for big in out):
                out.append(m)
        return [self._group_of(m) for m in out]

    def frattini_subgroup(self):
        """What all the maximal subgroups have in common."""
        mask = self._mask(self)
        for H in self.maximal_subgroups():
            mask &= self._mask(H)
        return self._group_of(mask)

    def normal_subgroups(self):
        """All the normal subgroups, smallest first."""
        def find():
            single = {self._normal_closure([c[0]]) for c in self._classes()[0][1:]}
            found = {1}
            pending = [1]
            while pending:
                H = pending.pop()
                for N in single:
                    if N & H != N:
                        both = self._closure(self._some_generators(N), H)
                        if both not in found:
                            found.add(both)
                            pending.append(both)
            return sorted(found, key=lambda m: (bin(m).count("1"), m))
        return [self._group_of(m) for m in self._known("normal", find)]

    def sylow_subgroup(self, p):
        """A Sylow p-subgroup: its order is the highest power of the prime p
        that divides the order of the group. All of them are conjugate."""
        if not isprime(p):
            raise ValueError(f"{p} is not a prime")

        def find():
            size = p ** factorint(self.order()).get(p, 0)
            orders, back = self._orders(), self._inverses()
            powers = [x for x in range(1, self.order()) if set(factorint(orders[x])) == {p}]
            P, have, generators = 1, 1, []
            while have < size:
                for x in powers:
                    # one that takes P to itself makes a bigger p-group with it
                    if not P >> x & 1 and all(
                            P >> self._product(self._product(back[x], g), x) & 1
                            for g in generators):
                        P = self._closure([x], P)
                        have = bin(P).count("1")
                        generators.append(x)
                        break
            return P
        return self._group_of(self._known(("sylow", p), find))

    def sylow_subgroups(self, p):
        """All the Sylow p-subgroups."""
        P = self._mask(self.sylow_subgroup(p))
        found, pending = {P}, [P]
        while pending:
            members = _bits(pending.pop())
            for m in self._conjugations():
                moved = 0
                for x in members:
                    moved |= 1 << m[x]
                if moved not in found:
                    found.add(moved)
                    pending.append(moved)
        return [self._group_of(m) for m in sorted(found)]

    # -- cosets and quotients --
    def _coset_numbers(self, H, side="left"):
        inside = _bits(self._mask(H))
        of, first = [None] * self.order(), []
        back = self._inverses() if side == "left" else None
        for x in range(self.order()):
            if of[x] is None:
                if side == "left":                             # x h = (h**-1 x**-1)**-1
                    column = [self._product(h, back[x]) for h in inside]
                    members = [back[y] for y in column]
                else:
                    members = [self._product(h, x) for h in inside]
                for y in members:
                    of[y] = len(first)
                first.append(x)
        return of, first

    def cosets(self, H, side="left"):
        """The cosets x*H of a subgroup H as lists, or H*x with side="right"."""
        if side not in ("left", "right"):
            raise ValueError('side is "left" or "right"')
        of, first = self._coset_numbers(H, side)
        out = [[] for _ in first]
        for x, k in enumerate(of):
            out[k].append(self.elements()[x])
        return out

    def quotient(self, N):
        """The quotient group by a normal subgroup N: its elements are the
        cosets of N. Also written G / N."""
        if not self.is_normal(N):
            raise ValueError("only a normal subgroup has a quotient group")
        every = (self,) + self._coset_numbers(N)
        Q = Group(*[Coset(every, every[1][self._place(g)]) for g in self.generators],
                  identity=Coset(every, 0))
        Q._cache["quotient of"] = every
        return Q

    def __truediv__(self, N):
        return self.quotient(N) if isinstance(N, Group) else NotImplemented

    def quotient_map(self, N):
        """The homomorphism from the group to G / N, x to its coset."""
        Q = self.quotient(N)
        every = Q._cache["quotient of"]
        return Homomorphism(self, Q, [Coset(every, every[1][self._place(g)])
                                      for g in self.generators])

    # -- series --
    def commutator_subgroup(self, H, K):
        """The subgroup made by the commutators h*k*h**-1*k**-1 of two normal
        subgroups."""
        out = []
        for h in H.generators:
            for k in K.generators:
                c = h * k * _inverse_of(h) * _inverse_of(k)
                if c != self.identity and c not in out:
                    out.append(c)
        return self.normal_closure(*out)

    def derived_subgroup(self):
        """The subgroup made by all commutators a*b*a**-1*b**-1. The quotient by
        it is the biggest abelian one."""
        return self._known("derived", lambda: self.commutator_subgroup(self, self))

    def derived_series(self):
        """The group, its derived subgroup, the derived subgroup of that, ...
        until nothing changes."""
        out = [self]
        while True:
            D = out[-1].derived_subgroup()
            if D.order() == out[-1].order():
                return out
            out.append(D)

    def lower_central_series(self):
        """G, [G, G], [G, [G, G]], ... until nothing changes."""
        out = [self]
        while True:
            D = self.commutator_subgroup(self, out[-1])
            if D.order() == out[-1].order():
                return out
            out.append(D)

    def upper_central_series(self):
        """1, the center, and so on: each is the center modulo the one before."""
        out = [1]
        back = self._inverses()
        gens = [self._place(g) for g in self.generators]
        while True:
            mask = 0
            for x in range(self.order()):
                if all(out[-1] >> self._product(self._product(back[x], back[g]),
                                                self._product(x, g)) & 1 for g in gens):
                    mask |= 1 << x
            if mask == out[-1]:
                return [self._group_of(m) for m in out]
            out.append(mask)

    def nilpotency_class(self):
        """How many steps the lower central series takes to reach 1."""
        series = self.lower_central_series()
        if not series[-1].is_trivial():
            raise ValueError("this group is not nilpotent")
        return len(series) - 1

    def _maximal_normal(self):
        """A biggest normal subgroup that isn't the whole group."""
        n = self.order()
        everything = (1 << n) - 1
        D = self._mask(self.derived_subgroup())
        if D != everything:                          # one of prime index, with D in it
            size = bin(D).count("1")
            p = min(factorint(n // size))
            for x in range(n):
                y = x                                # x**p
                for _ in range(p - 1):
                    y = self._product(y, x)
                if not D >> y & 1:
                    D = self._closure([y], D)
            N = D
            for x in range(n):
                if not N >> x & 1 and bin(N).count("1") * p < n:
                    N = self._closure([x], N)
            return N
        N = 1
        for c in self._classes()[0][1:]:
            if not N >> c[0] & 1:
                bigger = self._normal_closure([c[0]], N)
                if bigger != everything:
                    N = bigger
        return N

    def composition_series(self):
        """From the group down to 1, each the biggest possible normal subgroup
        of the one before, so that the quotients are simple."""
        def find():
            out = [self]
            while not out[-1].is_trivial():
                G = out[-1]
                out.append(G._group_of(G._maximal_normal()))
            return out
        return self._known("composition", find)

    def composition_factors(self):
        """The names of the simple groups that it is built from. By the
        Jordan-Holder theorem, they don't depend on the series."""
        series = self.composition_series()
        return [_simple_name(G, N) for G, N in zip(series, series[1:])]

    def abelian_invariants(self):
        """For an abelian group, the numbers n1, n2, ... each dividing the next
        with G = C_n1 x C_n2 x ... For others, those of G / G'."""
        def find():
            from .integer_matrices import smith_normal_form
            G = self if self.is_abelian() else self.quotient(self.derived_subgroup())
            k = len(G.generators)
            if not k:
                return []
            # Its relations: how each generator times each element was reached.
            elements, _, columns, reached = G._list()
            words = [[0] * k]
            for before, g in reached[1:]:
                word = words[before][:]
                word[g] += 1
                words.append(word)
            relations = set()
            for i in range(len(elements)):
                for g in range(k):
                    relation = [a - b for a, b in zip(words[i], words[columns[g][i]])]
                    relation[g] += 1
                    if any(relation):
                        relations.add(tuple(relation))
            D = smith_normal_form(sorted(relations))
            return [d for d in (int(D[i, i]) for i in range(k)) if d != 1]
        return self._known("invariants", find)

    # -- homomorphisms --
    def homomorphism(self, target, images):
        """The homomorphism to the group target that takes the generators to
        these images."""
        return Homomorphism(self, target, images)

    def _few_generators(self):
        """The places of as few generators as are easily found."""
        def find():
            n = self.order()
            everything = (1 << n) - 1
            if n == 1:
                return []
            orders, (classes, _) = self._orders(), self._classes()
            best = self._some_generators(everything)
            best = min(best, [self._place(g) for g in self.generators], key=len)
            if len(best) > 1 and max(orders) == n:
                return [orders.index(n)]
            if len(best) > 2 and not self.is_p_group():
                firsts = sorted((c[0] for c in classes[1:]), key=lambda x: -orders[x])
                for x in firsts[:12]:
                    for y in range(1, n, max(1, n // 200)):
                        if self._closure([x, y]) == everything:
                            return [x, y]
            return best
        return self._known("few", find)

    def _maps_to(self, H, one_to_one, up_to_conjugacy=False):
        """The homomorphisms to H, each as the list of places of the images."""
        gens = self._few_generators()
        n = self.order()
        columns = [self._column(g) for g in gens]
        # a way to reach every element from the generators
        reached, order = {0: None}, [0]
        for x in order:
            for k, c in enumerate(columns):
                if c[x] not in reached:
                    reached[c[x]] = (x, k)
                    order.append(c[x])
        mine, theirs = self._orders(), H._orders()
        (my_classes, my_class), (their_classes, their_class) = self._classes(), H._classes()

        def fits(g):
            if one_to_one:
                size = len(my_classes[my_class[g]])
                return [h for h in range(H.order()) if theirs[h] == mine[g]
                        and len(their_classes[their_class[h]]) == size]
            return [h for h in range(H.order()) if mine[g] % theirs[h] == 0]

        choices = [fits(g) for g in gens]
        if up_to_conjugacy and choices:
            firsts = {c[0] for c in their_classes}
            choices[0] = [h for h in choices[0] if h in firsts]
        products = [[mine[self._product(gens[i], gens[k])] for i in range(k)]
                    for k in range(len(gens))]

        def extend(images):
            k = len(images)
            if k == len(gens):
                f = [0] * n
                steps = [H._column(h) for h in images]
                for x in order[1:]:
                    before, g = reached[x]
                    f[x] = steps[g][f[before]]
                for c, s in zip(columns, steps):
                    for x in range(n):
                        if f[c[x]] != s[f[x]]:
                            return
                if not one_to_one or len(set(f)) == n:
                    yield f
                return
            for h in choices[k]:
                for i, want in enumerate(products[k]):
                    got = theirs[H._product(images[i], h)]
                    if want != got if one_to_one else want % got:
                        break
                else:
                    yield from extend(images + [h])

        yield from extend([])

    def _signature(self):
        """What isomorphic groups have in common, quick to work out."""
        orders, (classes, _) = self._orders(), self._classes()
        return sorted((orders[c[0]], len(c)) for c in classes)

    def isomorphism(self, H):
        """An isomorphism to the group H, or None if there is none."""
        if not isinstance(H, Group):
            raise TypeError("this needs another group")
        if self.order() != H.order() or self.is_abelian() != H.is_abelian() \
                or self._signature() != H._signature():
            return None
        for f in self._maps_to(H, True, True):
            return self._as_map(H, f)
        return None

    def _as_map(self, H, f):
        return Homomorphism(self, H, [H.elements()[f[self._place(g)]] for g in self.generators],
                            _places=f)

    def is_isomorphic(self, H):
        """Are they the same group, with other names for the elements?"""
        if isinstance(H, Group) and self.order() == H.order() \
                and self.is_abelian() and H.is_abelian():
            return self._signature() == H._signature()
        return self.isomorphism(H) is not None

    def homomorphisms(self, H):
        """All the homomorphisms from this group to H."""
        return [self._as_map(H, f) for f in self._maps_to(H, False)]

    def automorphisms(self):
        """All the isomorphisms from the group to itself."""
        return [self._as_map(self, f) for f in self._maps_to(self, True)]

    def automorphism_group(self):
        """The group of all automorphisms, as permutations of the group's
        elements: the point i is G.elements()[i - 1]."""
        from .permutation_groups import PermutationGroup
        from .permutations import Permutation
        if self.order() < 3:
            return PermutationGroup()
        everything = [Permutation._of(f) for f in self._maps_to(self, True)]
        # a few of them are enough to generate the rest
        A = PermutationGroup()
        for f in everything:
            if f not in A:
                A = PermutationGroup(*A.generators, f)
                if A.order() == len(everything):
                    break
        return A

    def inner_automorphism_group(self):
        """The automorphisms x to g*x*g**-1. It is isomorphic to G / Z(G)."""
        from .permutation_groups import PermutationGroup
        from .permutations import Permutation
        return PermutationGroup(*[Permutation._of(m).inverse() for m in self._conjugations()])

    # -- more --
    def cayley_table(self):
        """The multiplication table, as rows of elements."""
        if self.order() > 1000:
            raise ValueError("this table would have more than a million entries")
        return [[a * b for b in self.elements()] for a in self.elements()]

    def character_table(self):
        """The characters of its irreducible representations."""
        from .characters import CharacterTable
        return self._known("characters", lambda: CharacterTable(self))

    def direct_product(self, *others):
        """The group of all lists of one element from each of the groups."""
        from .named_groups import direct_product
        return direct_product(self, *others)

    def __mul__(self, other):
        return self.direct_product(other) if isinstance(other, Group) else NotImplemented

    @staticmethod
    def from_table(table, names=None):
        """The group with this multiplication table: table[i][j] is the number
        of the element i*j, counting from 0. A ValueError says which rule is
        broken if it's not a group.

            Group.from_table([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
        """
        rows = [list(r) for r in table]
        n = len(rows)
        if not n or any(len(r) != n for r in rows):
            raise ValueError("a multiplication table must be square")
        if any(isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < n
               for r in rows for x in r):
            raise ValueError(f"not closed: the entries must be 0, ..., {n - 1}")
        names = list(range(n)) if names is None else list(names)
        if len(names) != n:
            raise ValueError(f"this table needs {n} names")
        one = [e for e in range(n) if rows[e] == list(range(n))
               and all(rows[x][e] == x for x in range(n))]
        if not one:
            raise ValueError("there is no identity element")
        one = one[0]
        inverses = []
        for x in range(n):
            back = [y for y in range(n) if rows[x][y] == one and rows[y][x] == one]
            if not back:
                raise ValueError(f"{names[x]} has no inverse")
            inverses.append(back[0])
        # Light's test: it is enough that (x g) y = x (g y) for g in a set
        # that generates everything.
        have, generators = {one}, []
        for x in range(n):
            if x not in have:
                generators.append(x)
                pending = [y for y in have]
                while pending:
                    y = pending.pop()
                    for g in generators:
                        for z in (rows[y][g], rows[g][y]):
                            if z not in have:
                                have.add(z)
                                pending.append(z)
        for g in generators:
            for x in range(n):
                for y in range(n):
                    if rows[rows[x][g]][y] != rows[x][rows[g][y]]:
                        raise ValueError(f"not associative: ({names[x]} * {names[g]}) * {names[y]} "
                                         f"is not {names[x]} * ({names[g]} * {names[y]})")
        shared = (rows, inverses, names)
        return Group(*[Labelled(shared, x) for x in generators], identity=Labelled(shared, one))

    def describe(self):
        """A name for the group, such as "C2 x S3" or "C7 : C3". C is cyclic,
        D_n has 2n elements, x is a direct product and N : H a semidirect one.
        Groups without such a name are "group of order ...". Different groups
        can have the same name if it has a ":"."""
        return self._known("name", lambda: _name_of(self))

    def __repr__(self):
        if self.name:
            return self.name
        return f"<group of order {self.order()} generated by " \
               f"{', '.join(map(repr, self.generators)) or 'nothing'}>"


def _simple_name(G, N):
    """The name of the simple group G / N."""
    n = G.order() // N.order()
    if isprime(n):
        return f"C{n}"
    names = {60: "A5", 168: "PSL(2, 7)", 360: "A6", 504: "PSL(2, 8)", 660: "PSL(2, 11)",
             1092: "PSL(2, 13)", 2448: "PSL(2, 17)", 2520: "A7", 3420: "PSL(2, 19)",
             4080: "PSL(2, 16)", 5616: "PSL(3, 3)", 6048: "PSU(3, 3)", 6072: "PSL(2, 23)",
             7800: "PSL(2, 25)", 7920: "M11", 9828: "PSL(2, 27)", 12180: "PSL(2, 29)",
             14880: "PSL(2, 31)", 25308: "PSL(2, 37)", 25920: "PSp(4, 3)", 29120: "Sz(8)",
             32736: "PSL(2, 32)", 34440: "PSL(2, 41)", 39732: "PSL(2, 43)", 51888: "PSL(2, 47)",
             58800: "PSL(2, 49)", 62400: "PSU(3, 4)", 74412: "PSL(2, 53)", 95040: "M12",
             102660: "PSL(2, 59)", 113460: "PSL(2, 61)", 126000: "PSU(3, 5)",
             150348: "PSL(2, 67)", 175560: "J1", 178920: "PSL(2, 71)", 181440: "A9"}
    if n in names:
        return names[n]
    if n == 20160:                       # A8 and PSL(3, 4) have the same order
        Q = G if N.is_trivial() else G.quotient(N)
        return "A8" if 15 in Q.element_orders() else "PSL(3, 4)"
    return f"simple group of order {n}"


def _name_of(G):
    n = G.order()
    if n == 1:
        return "1"
    if G.is_abelian():
        return " x ".join(f"C{d}" for d in G.abelian_invariants())
    for k in range(3, 10):
        # S_k has a normal A_k and trivial center; these orders settle the rest
        if n == factorial(k) and _is_symmetric(G, k):
            return f"S{k}"
        if k > 3 and 2 * n == factorial(k) and _is_alternating(G, k):
            return f"A{k}"
    if n % 2 == 0:
        name = _dihedral_like(G)
        if name:
            return name
    if G.is_simple():
        return _simple_name(G, G.subgroup())
    # a direct product, then a semidirect one, with the biggest first part
    normal = [G._mask(N) for N in G.normal_subgroups()][1:-1]
    sizes = {m: bin(m).count("1") for m in normal}
    for N in normal:
        for H in normal:
            if sizes[N] * sizes[H] == n and N & H == 1:
                names = [G._group_of(m).describe() for m in (N, H)]
                parts = [p for name in names for p in ([f"({name})"] if ":" in name
                                                       else name.split(" x "))]
                return " x ".join(sorted(parts, key=lambda p: (len(p), p)))
    if n <= 500:
        classes = G._subgroup_classes()
        for N in reversed(normal):
            for same in classes:
                H = same[0]
                if bin(H).count("1") * sizes[N] == n and N & H == 1:
                    first, second = G._group_of(N).describe(), G._group_of(H).describe()
                    return " : ".join(f"({p})" if " " in p else p for p in (first, second))
    return f"group of order {n}"


def _is_symmetric(G, k):
    if k == 3:
        return True                                  # the only one that's not abelian
    D = G.derived_subgroup()
    if 2 * D.order() != G.order() or not G.center().is_trivial():
        return False
    if k == 4:
        return _is_alternating(D, 4)
    # Outside of A_k, only S_k has this many elements that swap two points
    # (S_6, M_10 and PGL(2, 9) differ in it too).
    return _is_alternating(D, k) and k * (k - 1) // 2 in [
        len(c) for c, x in ((c, G._orders()[c[0]]) for c in G._classes()[0]) if x == 2]


def _is_alternating(G, k):
    if k == 4:                                       # C2 x C2 has 3 of order 2
        return G.element_orders() == {1: 1, 2: 3, 3: 8}
    return G.is_simple() and (k != 8 or 15 in G.element_orders())


def _dihedral_like(G):
    """The name, if G has a cyclic subgroup <x> of index 2 whose elements the
    others turn into their inverses."""
    n = G.order()
    half, orders = n // 2, G._orders()
    if n < 8 or half not in orders:
        return None
    x = orders.index(half)
    C = G._closure([x])
    y = next(i for i in range(n) if not C >> i & 1)
    turned = G._product(G._product(G._inverse(y), x), y)
    if turned != G._inverse(x):
        return None
    if orders[y] == 2:
        return f"D{half}"
    return f"Q{n}" if n & (n - 1) == 0 else f"Dic{n // 4}"


class Homomorphism:
    """A homomorphism: a map between groups that keeps products.

    Parameters
    ----------
    source : Group
        Where it starts.
    target : Group
        Where it goes.
    images : list or function
        Where each generator of source goes, or a function on all elements.

    Raises
    ------
    ValueError
        If there is no such homomorphism.

    See Also
    --------
    Group.homomorphism : Another way to write it.
    Group.homomorphisms : All of them.
    Group.isomorphism : One that has an inverse, if there is any.

    Notes
    -----
    ``f(x)`` is the image of x, and ``f * g`` does g first and then f.

    Examples
    --------
    The sign of a permutation:

    >>> S3, C2 = symmetric_group(3), Group(Permutation((1, 2)))
    >>> f = Homomorphism(S3, C2, lambda p: Permutation((1, 2)) if p.sign() == -1 else Permutation())
    >>> f(Permutation((1, 3)))
    (1 2)
    >>> f.kernel().order()
    3
    >>> f.is_surjective()
    True
    """

    def __init__(self, source, target, images, _places=None):
        self.source, self.target = source, target
        if callable(images):
            images = [images(g) for g in source.generators]
        self.images = list(images)
        if len(self.images) != len(source.generators):
            raise ValueError(f"this needs {len(source.generators)} images, one for each "
                             f"generator")
        if _places is None:
            H = [target._place(h) for h in self.images]
            columns, steps = source._list()[2], [target._column(h) for h in H]
            _places = [0] * source.order()
            for x, r in enumerate(source._list()[3]):
                if r:
                    _places[x] = steps[r[1]][_places[r[0]]]
            for c, s in zip(columns, steps):
                if any(_places[c[x]] != s[_places[x]] for x in range(len(c))):
                    raise ValueError("no homomorphism takes the generators to these elements")
        self._places = _places

    def __call__(self, x):
        return self.target.elements()[self._places[self.source._place(x)]]

    def kernel(self):
        """The subgroup of the elements that go to the identity."""
        mask = 0
        for x, y in enumerate(self._places):
            if not y:
                mask |= 1 << x
        return self.source._group_of(mask)

    def image(self):
        """The subgroup of everything that comes out."""
        return self.target.subgroup(*self.images)

    def is_injective(self):
        """Do different elements always go to different ones?"""
        return len(set(self._places)) == len(self._places)

    def is_surjective(self):
        """Does every element of the target come out?"""
        return len(set(self._places)) == self.target.order()

    def is_isomorphism(self):
        """Is it injective and surjective, so that it has an inverse?"""
        return self.is_injective() and self.is_surjective()

    def inverse(self):
        """The map back, for an isomorphism."""
        if not self.is_isomorphism():
            raise ValueError("only an isomorphism has an inverse")
        back = [0] * len(self._places)
        for x, y in enumerate(self._places):
            back[y] = x
        return self.target._as_map(self.source, back)

    def __mul__(self, other):
        if not isinstance(other, Homomorphism):
            return NotImplemented
        if other.target is not self.source:
            raise ValueError("the second map must end in the group where the first starts")
        return other.source._as_map(self.target, [self._places[y] for y in other._places])

    def __eq__(self, other):
        return isinstance(other, Homomorphism) and self.source is other.source \
            and self.target is other.target and self._places == other._places

    def __hash__(self):
        return hash(tuple(self._places))

    def __repr__(self):
        return ", ".join(f"{g!r} -> {h!r}" for g, h in zip(self.source.generators, self.images)) \
            or "the homomorphism from the trivial group"
