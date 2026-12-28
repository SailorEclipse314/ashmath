"""How a character of a group splits when only the elements of a normal subgroup are left, and the way back up.

The group G moves the characters of a normal subgroup N: x takes theta to the character with the value theta(x**-1 n x) at n. The
elements of N change nothing, so only one x from each coset has to be tried.
"""

from ..abstract_algebra.characters import Character
from ..abstract_algebra.groups import Group
from ..representation_theory.representations import GroupRepresentation

__all__ = ["CliffordTheory", "CliffordSplit"]


class CliffordSplit:
    """What becomes of an irreducible character on a normal subgroup.

    Parameters
    ----------
    theory : CliffordTheory
        The group and its normal subgroup.
    character : Character
        An irreducible character of the group.

    See Also
    --------
    CliffordTheory.split : Where you get them.

    Notes
    -----
    On the normal subgroup, the character is e times the sum of all characters in one orbit (Clifford's theorem):

    * .multiplicity is e, and .orbit the list of these characters of the normal subgroup. All have the same degree.
    * .inertia_group is the subgroup that leaves the first of them as it is. Its index is the length of the orbit.
    * .source is the one character of the inertia group that lies over the first of them and gives the whole character when it is induced.
    * .character is the character itself.

    Examples
    --------
    >>> C = CliffordTheory(symmetric_group(4), alternating_group(4))
    >>> s = C.split(2)
    >>> s
    <<character 2 0 0 2 -1> is 1 times the sum of 2 characters of degree 1>
    >>> s.orbit, s.inertia_group.describe(), s.source
    ([<character 1 -0.5-0.866i -0.5+0.866i 1>, <character 1 -0.5+0.866i -0.5-0.866i 1>], 'A4', <character 1 -0.5-0.866i -0.5+0.866i 1>)
    """

    def __init__(self, theory, character):
        chi = theory._of_group(character)
        G, N = theory.group, theory.normal
        below = G.character_table().restricted(N, chi)
        self.character = chi
        counts = [int(m) for m in below.decompose()]
        first = next(i for i, m in enumerate(counts) if m)
        self.multiplicity = counts[first]
        self.orbit = theory.orbit(first)
        self.inertia_group = theory.inertia_group(first)
        self._theory = theory

    @property
    def source(self):
        """The character of the inertia group that this one comes from (the Clifford correspondent)."""
        theta = self.orbit[0]
        return next(psi for psi, chi in self._theory.correspondence(theta) if chi == self.character)

    def __repr__(self):
        n, degree = len(self.orbit), self.orbit[0].degree
        what = f"the sum of {n} characters" if n > 1 else "one character"
        return f"<{self.character!r} is {self.multiplicity} times {what} of degree {degree}>"


class CliffordTheory:
    """A group with a normal subgroup, and how their characters belong together.

    Parameters
    ----------
    group : Group
        The group.
    normal : Group
        A normal subgroup of it.

    Raises
    ------
    TypeError
        If these aren't groups.
    ValueError
        If the second isn't a normal subgroup of the first.

    See Also
    --------
    CharacterTable.restricted : The character of any subgroup.
    CharacterTable.induced : From a subgroup to the group.
    monomial_source : Subgroups that aren't normal, too.
    Group.normal_subgroups : What you can take for the second input.

    Notes
    -----
    A character of the normal subgroup is given as a `Character`, or as its number in ``normal.character_table()``, where 0 is the first. The same holds for
    the characters of the group.

    This part of representation theory comes from Alfred Clifford, and Clifford algebras from William Clifford. They have nothing to do with each other.

    Examples
    --------
    The symmetries of a tetrahedron, and those four that only swap pairs of corners:

    >>> G = symmetric_group(4)
    >>> C = CliffordTheory(G, G.normal_subgroups()[1])
    >>> print(C)
    S4 over C2 x C2
    orbit  length  degree  inertia group  extends  characters above
    X1     1       1       S4             yes      X1, X2, 2*X3
    X2     3       1       D4             yes      X4, X5

    The three characters in the second orbit are moved around by the group. X4 is their sum:

    >>> C.split(3)
    <<character 3 1 -1 -1 0> is 1 times the sum of 3 characters of degree 1>

    The quaternion group over its center. Here a character can't be continued to the whole group, so it appears twice in the one above:

    >>> Q = quaternion_group()
    >>> C = CliffordTheory(Q, Q.center())
    >>> C.split(4), C.extensions(1)
    (<<character 2 0 0 -2 0> is 2 times one character of degree 1>, [])
    """

    def __init__(self, group, normal):
        if not isinstance(group, Group) or not isinstance(normal, Group):
            raise TypeError("this needs a group and a normal subgroup")
        if not group.is_subgroup(normal) or not group.is_normal(normal):
            raise ValueError("the second group must be a normal subgroup of the first")
        self.group, self.normal = group, normal
        self._kept = {}

    def _known(self, what, find):
        if what not in self._kept:
            self._kept[what] = find()
        return self._kept[what]

    # -- reading characters --
    @staticmethod
    def _character(group, chi, where):
        table = group.character_table()
        if isinstance(chi, int) and not isinstance(chi, bool):
            if not 0 <= chi < len(table):
                raise ValueError(f"the numbers of the characters of {where} go from 0 to {len(table) - 1}")
            return table[chi]
        if not isinstance(chi, Character):
            raise TypeError("give a Character, or its number in the character table")
        if chi.group is not group:
            raise ValueError(f"this must be a character of {where}")
        if not chi.is_irreducible():
            raise ValueError("this needs an irreducible character. Use decompose() first")
        return chi

    def _of_group(self, chi):
        return self._character(self.group, chi, "the group")

    def _of_normal(self, theta):
        return self._character(self.normal, theta, "the normal subgroup")

    # -- the group moves the characters of the normal subgroup --
    def _moves(self):
        """For one element x of each coset of N: (its place, where n goes for x**-1 n x, for each class of N)."""
        def find():
            G, N = self.group, self.normal
            firsts, of = [G._place(N.elements()[c[0]]) for c in N._classes()[0]], N._classes()[1]
            return [(x, [of[N._place(G.elements()[G._product(G._product(G._inverse(x), n), x)])] for n in firsts])
                    for x in G._coset_numbers(N)[1]]
        return self._known("moves", find)

    def conjugate(self, theta, x):
        """The character of the normal subgroup with the value theta(x**-1 * n * x) at n, for an element x of the group."""
        theta, G = self._of_normal(theta), self.group
        back = G._coset_numbers(self.normal)[0][G._place(x)]
        move = self._moves()[back][1]
        return Character(self.normal, [theta._values[k] for k in move], theta._roots)

    def orbit(self, theta):
        """All characters of the normal subgroup that the group turns this one into. It comes first itself."""
        theta, out = self._of_normal(theta), []
        for _, move in self._moves():
            other = Character(self.normal, [theta._values[k] for k in move], theta._roots)
            if other not in out:
                out.append(other)
        return out

    def orbits(self):
        """The characters of the normal subgroup in lists, where the group turns those in the same list into each other."""
        def find():
            out = []
            for theta in self.normal.character_table():
                if not any(theta in orbit for orbit in out):
                    out.append(self.orbit(theta))
            return out
        return [list(orbit) for orbit in self._known("orbits", find)]

    def inertia_group(self, theta):
        """The subgroup of all x that don't change this character of the normal subgroup. Its index is the length of the orbit."""
        theta, G = self._of_normal(theta), self.group

        def find():
            of, mask = G._coset_numbers(self.normal)[0], 0
            good = {i for i, (_, move) in enumerate(self._moves()) if all(theta._values[k] == v for k, v in zip(move, theta._values))}
            for x, coset in enumerate(of):
                if coset in good:
                    mask |= 1 << x
            return G._group_of(mask)
        return self._known(("inertia", theta._values), find)

    def is_invariant(self, theta):
        """Does no element of the group change this character?"""
        return len(self.orbit(theta)) == 1

    # -- down and up --
    def split(self, chi):
        """What becomes of an irreducible character of the group on the normal subgroup, as a `CliffordSplit`."""
        return CliffordSplit(self, chi)

    def _above(self, group, theta):
        """[(character of a group that has N, how often theta is in it)], where it is there at all."""
        found = self._known(("above", id(group), theta._values), lambda: [
            (chi, int(group.character_table().restricted(self.normal, chi).inner(theta))) for chi in group.character_table()])
        return [(chi, m) for chi, m in found if m]

    def above(self, theta):
        """The irreducible characters of the group that have this one in them, as [(character, how often), ...]."""
        return self._above(self.group, self._of_normal(theta))

    def correspondence(self, theta):
        """Clifford's correspondence: [(psi, chi), ...], where psi goes through the characters of the inertia group above theta, and chi through those of the
        whole group. Each chi is the induced character of its psi."""
        theta = self._of_normal(theta)
        T = self.inertia_group(theta)
        return [(psi, psi if T is self.group else self.group.character_table().induced(T, psi)) for psi, _ in self._above(T, theta)]

    def extensions(self, theta):
        """The characters of the inertia group that are theta on the normal subgroup. If there are none, theta can't be extended, not even that far."""
        theta = self._of_normal(theta)
        return [psi for psi, _ in self._above(self.inertia_group(theta), theta) if psi.degree == theta.degree]

    def extends(self, theta):
        """Can this character be extended to its inertia group? It can if the quotient of the two groups is cyclic, or if its order has no common factor with
        the order of the normal subgroup."""
        return bool(self.extensions(theta))

    def gallagher(self, theta):
        """If theta extends to its inertia group T: [(beta, chi), ...], where beta goes through the irreducible characters of T/N, and chi through those of the
        group above theta. Each chi is the induced character of beta times the first extension (Gallagher's theorem). The degree of beta is how often theta is in chi."""
        theta = self._of_normal(theta)
        T, N, found = self.inertia_group(theta), self.normal, self.extensions(theta)
        if not found:
            raise ValueError("this character has no extension to its inertia group")
        quotient = T.quotient(N)
        of, table, out = T._coset_numbers(N)[0], T.character_table(), []
        numbers = {g.representative: k for k, g in enumerate(quotient.elements())}
        first = [T.elements()[x] for x in T._coset_numbers(N)[1]]
        step = T.exponent() // quotient.exponent()
        for beta in quotient.character_table():
            values = []
            for c in T._classes()[0]:
                v = beta._values[quotient._classes()[1][numbers[first[of[c[0]]]]]]
                values.append(table._roots.make({k * step: a for k, a in enumerate(v)}))
            psi = found[0] * Character(T, values, table._roots)
            out.append((beta, psi if T is self.group else self.group.character_table().induced(T, psi)))
        return out

    # -- spaces --
    def homogeneous_parts(self, V):
        """The parts of a representation V of the group that belong to one character of the normal subgroup each: [(character, basis), ...]. If V is
        irreducible, the group moves these spaces around, and they all have the same dimension."""
        if not isinstance(V, GroupRepresentation) or V.group is not self.group:
            raise ValueError("this needs a representation of the group")
        spaces = {}
        for i, basis in V.restricted(self.normal).parts():
            spaces.setdefault(i, []).extend(basis)
        table = self.normal.character_table()
        return [(table[i], basis) for i, basis in sorted(spaces.items())]

    # -- display --
    def __repr__(self):
        return f"<CliffordTheory of {self.group.describe()} over {self.normal.describe()}>"

    def __str__(self):
        below, above = self.normal.character_table().characters, self.group.character_table().characters
        rows = [["orbit", "length", "degree", "inertia group", "extends", "characters above"]]
        for orbit in self.orbits():
            theta = orbit[0]
            rows.append([f"X{below.index(theta) + 1}", str(len(orbit)), str(theta.degree), self.inertia_group(theta).describe(),
                         "yes" if self.extends(theta) else "no",
                         ", ".join(f"{m}*X{above.index(chi) + 1}" if m > 1 else f"X{above.index(chi) + 1}" for chi, m in self.above(theta))])
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        lines = ["  ".join(x.ljust(w) for x, w in zip(r, widths)).rstrip() for r in rows]
        return "\n".join([f"{self.group.describe()} over {self.normal.describe()}"] + lines)
