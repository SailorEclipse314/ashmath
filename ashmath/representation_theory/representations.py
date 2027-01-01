"""Representations of finite groups: a matrix for each element.

The matrices are exact: their entries are fractions, sums of roots of unity, or elements of a finite field.
"""

from itertools import combinations, combinations_with_replacement

from ..abstract_algebra.characters import Character, _roots_of
from ..abstract_algebra.groups import Group
from ..abstract_algebra.integer_matrices import hermite_normal_form
from ..abstract_algebra.permutations import Permutation
from ..abstract_algebra.polynomial_rings import PolynomialRing
from ..abstract_algebra.rings import MatrixRing, QQ, RingElement, ZZ, IntegersMod
from ..core.integers import _gcd
from ..core.matrix import inverse, Matrix
from ..core.num import I, Num
from ..core.precision import _whole_number
from ..core.randomness import Random
from ..linear_algebra.decompositions import cholesky
from ..linear_algebra.row_reduction import _guarded
from .exact_matrices import (
    _cyclotomic_field, _descended, _identity, _inverse, _joined, _kernel, _level, _lifted, _multiply, _plus, _reduced, _root, _scaled, _to_num,
    _transposed)

__all__ = ["GroupRepresentation", "mckay_graph"]


def _field_of(matrices):
    """The smallest field that is known to have all these entries."""
    K = None
    for M in matrices:
        if isinstance(M, RingElement) and isinstance(M.ring, MatrixRing):
            found = [M.ring.base]
        else:
            rows = M.entries if isinstance(M, Matrix) else M
            found = [c.ring if isinstance(c, RingElement) else QQ if not isinstance(c, Num) or c.is_real() else _cyclotomic_field(4)
                     for row in rows for c in row]
        for L in found:
            L = QQ if L is ZZ else L
            K = L if K is None else _joined(K, L)
    return K or QQ


def _read_entry(K, c):
    if isinstance(c, RingElement):
        if c.ring is ZZ:
            return K._read(c.value)
        return _lifted(c.ring, K, c.value) if _level(c.ring) and _level(K) else K._read(c)
    if isinstance(c, (Num, complex)) and Num(c).imag:
        c = Num(c)
        if not _level(K) or _level(K) % 4:
            raise ValueError(f"{c} is not in {K}")
        return K._add(K._read(c.real), K._mul(K._read(c.imag), _root(K, 4, 1)))
    return K._read(c)


def _read_matrix(K, M):
    if isinstance(M, RingElement) and isinstance(M.ring, MatrixRing):
        M = M.rows()
    rows = M.entries if isinstance(M, Matrix) else M
    rows = tuple(tuple(_read_entry(K, c) for c in row) for row in rows)
    if any(len(row) != len(rows) for row in rows):
        raise ValueError("this needs square matrices")
    return rows


class GroupRepresentation:
    """A representation of a finite group: a matrix for each element, whose products are those of the group.

    Parameters
    ----------
    group : Group
        The group.
    matrices : list, function or dict, optional
        The matrices of group.generators, in the same order, or a function or dict that gives the matrix of a generator. Their entries must be
        exact: whole numbers, fractions such as ``QQ(1, 3)``, or elements of a `CyclotomicField` or `GF`. Without them, permutations move the unit vectors,
        and matrices are themselves.
    over : Ring, optional
        The field of the entries. Without it, it is found from them.

    Raises
    ------
    ValueError
        If the products of these matrices aren't those of the group.

    See Also
    --------
    irreducible_representations : All that can't be split.
    representation_from_character : One with a given character.
    specht_representation : Those of the symmetric groups.
    CharacterTable : Only their traces.
    LieRepresentation : The same for Lie algebras.

    Notes
    -----
    ``V(g)`` is the matrix of g with exact entries, an element of a `MatrixRing`, and ``V.matrix(g)`` the same as a Matrix of ordinary numbers. ``V + W`` is the
    sum of two representations, and ``V * W`` the tensor product, with the Kronecker products of the matrices. .group, .dimension and .field are what they say.

    Over the complex numbers, every representation is a sum of irreducible ones: `decompose` counts them, and `parts` finds the spaces. Over a finite
    field with a characteristic that divides the order of the group that is no longer so, but there are still ``composition_factors()``.

    Examples
    --------
    The six symmetries of a triangle, which move its three corners:

    >>> G = symmetric_group(3)
    >>> V = GroupRepresentation(G)
    >>> V(Permutation((1, 2, 3)))
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    >>> V.character()
    <character 3 0 1>

    It holds the trivial one, the first in the character table, and the third one, of dimension 2:

    >>> V.decompose()
    {0: 1, 2: 1}
    >>> for i, basis in V.parts():
    ...     print(i, basis)
    0 [[1, 1, 1]]
    2 [[1, 1, -2], [-2, 1, 1]]
    >>> (V * V).invariants()
    [[1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 1, 1, 1, 0, 1, 1, 1, 0]]

    The same group over the field with 3 elements, where the part of dimension 2 can be split further:

    >>> [W.dimension for W in V.over(GF(3)).composition_factors()]
    [1, 1, 1]
    """

    def __init__(self, group, matrices=None, over=None):
        if not isinstance(group, Group):
            raise TypeError("this needs a finite group, like symmetric_group(4)")
        generators = group.generators
        if matrices is None:
            first = group.identity
            if isinstance(first, RingElement) and isinstance(first.ring, MatrixRing):
                matrices, over = list(generators) or [first], over or first.ring.base
            elif isinstance(first, Permutation):
                self._fill(group, over or QQ, *_moving_points(group, over or QQ))
                return
            else:
                raise ValueError("this group isn't made of matrices or permutations, so give a matrix for each generator")
        elif isinstance(matrices, dict):
            matrices = [matrices[g] for g in generators]
        elif callable(matrices):
            matrices = [matrices(g) for g in generators]
        matrices = list(matrices)
        if len(matrices) != max(len(generators), 1) and (generators or matrices):
            raise ValueError(f"this needs {len(generators)} matrices, one for each generator")
        K = over or _field_of(matrices)
        if not K.is_field():
            raise TypeError(f"the entries must be in a field, not in {K}")
        values = [_read_matrix(K, M) for M in matrices]
        size = len(values[0]) if values else 1
        if any(len(M) != size for M in values):
            raise ValueError("this needs matrices of the same size")
        self._fill(group, K, size, values[:len(generators)])
        self._check()

    def _fill(self, group, field, size, generators):
        self.group, self.field, self.dimension = group, field, size
        self._generators = list(generators)
        self._values, self._kept = {0: _identity(field, size)}, None

    @classmethod
    def _make(cls, group, field, size, generators):
        V = object.__new__(cls)
        V._fill(group, field, size, generators)
        return V

    def _check(self):
        columns = self.group._list()[2]
        for x in range(self.group.order()):
            for g, column in zip(self._generators, columns):
                if _multiply(self.field, self._value(x), g) != self._value(column[x]):
                    raise ValueError("the products of these matrices are different from those in the group")

    # ---- ready-made ones ----

    @classmethod
    def trivial(cls, group, over=QQ):
        """The one of dimension 1 where every element is 1."""
        return cls._make(group, over, 1, [((over._one,),) for _ in group.generators])

    @classmethod
    def permutation(cls, group, points=None, action=None, over=QQ):
        """The one that moves points, as unit vectors. The points can be anything, and action(g, x) says where x goes. Without it that is g(x), or g*x for the elements
        of the group.

        >>> G = symmetric_group(4)
        >>> pairs = [{1, 2}, {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}]
        >>> V = GroupRepresentation.permutation(G, pairs, lambda g, x: {g(k) for k in x})
        >>> V.decompose()
        {0: 1, 2: 1, 4: 1}
        """
        if points is None:
            return cls._make(group, over, *_moving_points(group, over))
        points = list(points)
        if action is None:
            def action(g, x):
                return g(x) if callable(g) and not isinstance(x, type(g)) else g * x

        def matrix(g):
            rows = [[over._zero] * len(points) for _ in points]
            for j, x in enumerate(points):
                y = action(g, x)
                if y not in points:
                    raise ValueError(f"{x} goes to {y}, which isn't one of the points")
                rows[points.index(y)][j] = over._one
            return tuple(map(tuple, rows))
        V = cls._make(group, over, len(points), [matrix(g) for g in group.generators])
        V._check()
        return V

    @classmethod
    def regular(cls, group, over=QQ):
        """The group moving its own elements: g takes h to g h. It has every irreducible one as often as its dimension."""
        n, out = group.order(), []
        for g in group.generators:
            k = group._place(g)
            rows = [[over._zero] * n for _ in range(n)]
            for h in range(n):
                rows[group._product(k, h)][h] = over._one
            out.append(tuple(map(tuple, rows)))
        return cls._make(group, over, n, out)

    @classmethod
    def induced(cls, group, W):
        """The representation of a group that a representation W of a subgroup makes. Its dimension is that of W times the number of cosets.

        >>> G = symmetric_group(4)
        >>> H = G.subgroup(Permutation((1, 2, 3, 4)))
        >>> K = CyclotomicField(4)
        >>> V = GroupRepresentation.induced(G, GroupRepresentation(H, [[[K.generator]]]))
        >>> V.dimension, V.decompose()
        (6, {3: 1, 4: 1})
        """
        H, K, d = W.group, W.field, W.dimension
        inside = {group._place(h): W._value(i) for i, h in enumerate(H.elements())}
        cosets, seen = [], set()
        for x in range(group.order()):
            if x not in seen:
                cosets.append(x)
                seen |= {group._product(x, h) for h in inside}
        back, out = [group._inverse(x) for x in cosets], []
        for g in group.generators:
            g = group._place(g)
            rows = [[K._zero] * (d * len(cosets)) for _ in range(d * len(cosets))]
            for j, x in enumerate(cosets):
                y = group._product(g, x)
                i, M = next((i, inside[h]) for i, b in enumerate(back) for h in [group._product(b, y)] if h in inside)
                for a in range(d):
                    rows[i * d + a][j * d:j * d + d] = M[a]
            out.append(tuple(map(tuple, rows)))
        return cls._make(group, K, d * len(cosets), out)

    def __repr__(self):
        name = self.group.name or f"a group of order {self.group.order()}"
        return f"<representation of {name} of dimension {self.dimension} over {self.field}>"

    # ---- the matrices ----

    def _value(self, x):
        """The matrix of the element at place x."""
        if x not in self._values:
            reached, path = self.group._list()[3], []
            while x not in self._values:
                path.append(x)
                x = reached[x][0]
            for x in reversed(path):
                before, k = reached[x]
                self._values[x] = _multiply(self.field, self._values[before], self._generators[k])
        return self._values[x]

    def __call__(self, g):
        """The matrix of an element, with exact entries."""
        return RingElement(MatrixRing(self.field, self.dimension), self._value(self.group._place(g)))

    def matrix(self, g, unitary=False):
        """The matrix of an element as a Matrix of ordinary numbers. With unitary=True it is in the basis of unitary_basis()."""
        M = Matrix([[_to_num(self.field, c) for c in row] for row in self._value(self.group._place(g))])
        if not unitary:
            return M

        @_guarded()
        def turned():
            S = self._unitary()
            exact = Matrix([[_to_num(self.field, c) for c in row] for row in self._value(self.group._place(g))])
            return inverse(S) @ exact @ S
        return turned()

    def _form(self):
        """The sum of V(g)^H V(g), which is a dot product that no element changes."""
        K, n = self.field, self.dimension
        if not _level(K):
            raise ValueError("this needs fractions or a CyclotomicField as entries")
        total = [[K._zero] * n for _ in range(n)]
        for x in range(self.group.order()):
            M = self._value(x)
            for row in M:
                used = [(j, c) for j, c in enumerate(row) if c != K._zero]
                for i, a in used:
                    a = a if K is QQ else K(a).conjugate().value
                    for j, b in used:
                        total[i][j] = K._add(total[i][j], K._mul(a, b))
        return total

    def _unitary(self):
        if self._kept is None:
            self._kept = self._form()
        order = Num(self.group.order())
        L = cholesky(Matrix([[_to_num(self.field, c) / order for c in row] for row in self._kept]))
        return inverse(L.H)

    def unitary_basis(self):
        """A Matrix whose columns are a basis in which all matrices are unitary, or orthogonal if they are real. It needs square roots.

        >>> V = irreducible_representations(symmetric_group(3))[2]
        >>> U = V.matrix(Permutation((1, 2, 3)), unitary=True)
        >>> abs(U[0, 0] - cos(2*pi()/3)) < 1e-45, norm(U.column(0))
        (True, 1)
        """
        return _guarded()(self._unitary)()

    # ---- new ones from old ones ----

    def whole(self):
        """The same in a basis where all entries of all matrices are whole numbers. There is one for every representation with fractions.

        >>> V = specht_representation((2, 1))
        >>> [V.whole()(g) for g in V.group.generators]
        [[[1, 3], [-1, -2]], [[1, 0], [-1, -1]]]
        """
        if self.field is not QQ:
            raise ValueError("this needs fractions as entries")
        n = self.dimension
        rows = [list(r) for r in _identity(QQ, n)]           # vectors whose sums are moved into each other in the end
        while True:
            images = [[row[0] for row in _multiply(QQ, M, [(c,) for c in v])] for v in rows for M in self._generators]
            bottom = 1
            for v in rows + images:
                for c in v:
                    if not isinstance(c, int):
                        bottom = bottom * c.q // _gcd(bottom, c.q)
            H = hermite_normal_form([[int(QQ._mul(c, bottom)) for c in v] for v in rows + images])
            new = [[QQ._divide(int(c), bottom) for c in row] for row in H.entries[:n]]
            if new == rows:
                break
            rows = new
        basis = _transposed(rows)
        back = _inverse(QQ, basis)
        return self._make(self.group, QQ, n, [_multiply(QQ, _multiply(QQ, back, M), basis) for M in self._generators])

    def over(self, field):
        """The same with entries in another field: a larger one, or a finite one, like GF(p) for the representation modulo p. If p is in a denominator, it goes through
        ``whole()`` first. The basis can matter modulo p, but not for the composition factors."""
        if self.field is QQ and field.characteristic() and any(not isinstance(c, int) and c.q % field.characteristic() == 0
                                                               for M in self._generators for row in M for c in row):
            return self.whole().over(field)
        def read(c):
            if _level(self.field) and _level(field):
                return _lifted(self.field, field, c)
            return field._read(RingElement(self.field, c)) if self.field is not QQ else \
                field._read(c) if isinstance(c, int) else field._divide(field._read(c.p), field._read(c.q))
        return self._make(self.group, field, self.dimension, [tuple(tuple(read(c) for c in row) for row in M) for M in self._generators])

    def _same(self, other):
        if not isinstance(other, GroupRepresentation):
            raise TypeError("this needs two representations")
        if other.group is not self.group:
            raise ValueError("these are representations of different groups: keep the group in a variable, as each symmetric_group(3) is a new one")
        K = _joined(self.field, other.field)
        return K, self if self.field == K else self.over(K), other if other.field == K else other.over(K)

    def __add__(self, other):
        if not isinstance(other, GroupRepresentation):
            return NotImplemented
        K, V, W = self._same(other)
        n, m = V.dimension, W.dimension
        return self._make(self.group, K, n + m, [
            tuple([row + (K._zero,) * m for row in a] + [(K._zero,) * n + row for row in b]) for a, b in zip(V._generators, W._generators)])

    def __mul__(self, other):
        if not isinstance(other, GroupRepresentation):
            return NotImplemented
        K, V, W = self._same(other)
        return self._make(self.group, K, V.dimension * W.dimension, [
            tuple(tuple(K._mul(x, y) if x != K._zero and y != K._zero else K._zero for x in r for y in s) for r in a for s in b)
            for a, b in zip(V._generators, W._generators)])

    def __pow__(self, k):
        """The tensor product of k copies."""
        k = _whole_number(k, "a power")
        if k < 0:
            raise ValueError("a representation has no negative powers")
        out = self.trivial(self.group, self.field)
        for _ in range(k):
            out = out * self
        return out

    def dual(self):
        """The dual representation, where g has the transpose of the matrix of g^-1."""
        G = self.group
        return self._make(G, self.field, self.dimension, [_transposed(self._value(G._inverse(G._place(g)))) for g in G.generators])

    def _of_products(self, k, choices, sort):
        k = _whole_number(k, "a power")
        if k < 0:
            raise ValueError("the power can't be negative")
        K, products = self.field, list(choices(range(self.dimension), k))
        places, out = {p: i for i, p in enumerate(products)}, []
        for M in self._generators:
            columns = [[(i, c) for i, c in enumerate(column) if c != K._zero] for column in zip(*M)]
            rows = [[K._zero] * len(products) for _ in products]
            for at, p in enumerate(products):
                terms = {(): K._one}
                for j in p:                                  # multiply one image after the other
                    new = {}
                    for q, c in terms.items():
                        for i, x in columns[j]:
                            r, sign = sort(q, i)
                            if sign:
                                y = K._mul(c, x) if sign > 0 else K._neg(K._mul(c, x))
                                new[r] = K._add(new[r], y) if r in new else y
                    terms = new
                for q, c in terms.items():
                    rows[places[q]][at] = c
            out.append(tuple(map(tuple, rows)))
        return self._make(self.group, K, len(products), out)

    def symmetric_power(self, k):
        """Products of k vectors whose order doesn't matter, like polynomials of degree k. The basis is that of `symmetric_power`."""
        return self._of_products(k, combinations_with_replacement, lambda q, i: (tuple(sorted(q + (i,))), 1))

    def exterior_power(self, k):
        """Wedge products of k vectors, which change sign when you swap two. For k = dimension it is the determinant."""
        def sort(q, i):
            if i in q:
                return q, 0
            return tuple(sorted(q + (i,))), -1 if sum(j > i for j in q) % 2 else 1
        return self._of_products(k, combinations, sort)

    def restricted(self, H):
        """The same matrices for a subgroup only."""
        G = self.group
        G._mask(H)                                           # a ValueError if it is no subgroup
        return self._make(H, self.field, self.dimension, [self._value(G._place(h)) for h in H.generators])

    # ---- what is in it ----

    def _class_values(self):
        """The trace for each conjugacy class, in the field."""
        K, out = self.field, []
        for c in self.group._classes()[0]:
            total = K._zero
            for i, row in enumerate(self._value(c[0])):
                total = K._add(total, row[i])
            out.append(total)
        return out

    def character(self):
        """Its character, a `Character`: the trace of each matrix."""
        G, K = self.group, self.field
        if not _level(K):
            raise ValueError("a character needs fractions or a CyclotomicField as entries")
        roots = _roots_of(G)
        small = _cyclotomic_field(roots.n)
        big, out = _joined(K, small), []
        for value in self._class_values():
            a = _descended(big, small, _lifted(K, big, value))
            step = roots.n // _level(small)
            out.append(roots.make({0: a} if small is QQ else {k * step: c for k, c in enumerate(a)}))
        return Character(G, out, roots)

    def decompose(self):
        """The irreducible parts, as {number of the character in the table: how often}. The first number is 0, as in ``group.character_table()[0]``."""
        return {i: m for i, m in enumerate(self.character().decompose()) if m}

    def is_irreducible(self):
        """Has it no smaller representation inside, other than 0? For fractions and roots of unity that means over the complex numbers, and for a finite
        field over that field."""
        if _level(self.field):
            return self.character().is_irreducible()
        return _smaller_space(self.field, self._generators, self.dimension) is None

    def is_faithful(self):
        """Have different elements different matrices?"""
        return self.kernel().order() == 1

    def kernel(self):
        """The normal subgroup of the elements whose matrix is 1."""
        G, one, mask = self.group, self._values[0], 0
        for c in G._classes()[0]:
            if self._value(c[0]) == one:
                for x in c:
                    mask |= 1 << x
        return G._group_of(mask)

    def is_isomorphic(self, other):
        """Is it the same representation in another basis?"""
        K, V, W = self._same(other)
        if V.dimension != W.dimension:
            return False
        if _level(K):
            return V._class_values() == W._class_values()
        maps = V.homomorphisms(W)
        if not maps or len(maps) != len(V.homomorphisms(V)):
            return False
        chance = Random(1)
        for _ in range(50):
            total = [[K._zero] * V.dimension for _ in range(V.dimension)]
            for T in maps:
                c = K._read(chance.randrange(K.characteristic()))
                total = _plus(K, total, _scaled(K, [[x.value for x in row] for row in T], c))
            if _inverse(K, total) is not None:
                return True
        if V.is_irreducible() or W.is_irreducible():
            return False
        raise ValueError("can't tell for these representations over a finite field")

    def _exact(self, rows, K=None):
        K = K or self.field
        return [[RingElement(K, c) for c in row] for row in rows]

    def invariants(self):
        """A basis of the vectors that no element moves, as lists of numbers."""
        K, n = self.field, self.dimension
        rows = [[K._sub(x, K._one) if i == j else x for j, x in enumerate(row)] for M in self._generators for i, row in enumerate(M)]
        found = _kernel(K, rows, n) if rows else _identity(K, n)
        return self._exact(_reduced(K, found)[0]) if found else []

    def count_invariants(self, last):
        """[1, ...]: how many independent polynomials of degree 0, 1, ..., last no element changes (Molien's formula). The variables are the unit vectors here.

        >>> GroupRepresentation(symmetric_group(3)).count_invariants(6)          # symmetric polynomials
        [1, 1, 2, 3, 4, 5, 7]
        """
        last, G = _whole_number(last, "count_invariants"), self.group
        chi = self.character()
        roots, values = chi._roots, chi._values
        classes, of = G._classes()
        total = [[0] * roots.size for _ in range(last + 1)]
        for c in classes:                                    # the coefficients of 1/det(1 - t g), from the traces of the powers of g
            powers, x = [], c[0]
            y = x
            for _ in range(last):
                powers.append(values[of[y]])
                y = G._product(y, x)
            h = [roots.make({0: 1})]
            for k in range(1, last + 1):
                parts = [roots.times(powers[i - 1], h[k - i]) for i in range(1, k + 1)]
                h.append(tuple(sum(p) // k for p in zip(*parts)))
            for sums, v in zip(total, h):
                for i, b in enumerate(v):
                    sums[i] += len(c) * b
        return [v[0] // G.order() for v in total]            # the other places are 0 in the sum

    def homomorphisms(self, other):
        """A basis of the maps T to another representation of the same group with T V(g) = W(g) T, as lists of rows. By Schur's lemma there is only 0 between different
        irreducible ones, and only multiples of 1 from one to itself.

        >>> V = GroupRepresentation(symmetric_group(3))
        >>> V.homomorphisms(V)
        [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 1], [1, 0, 1], [1, 1, 0]]]
        """
        K, V, W = self._same(other)
        n, m, rows = V.dimension, W.dimension, []
        for a, b in zip(V._generators, W._generators):
            for i in range(m):
                for j in range(n):                           # the entry (i, j) of T a - b T
                    row = [K._zero] * (n * m)
                    for k in range(n):
                        row[i * n + k] = a[k][j]
                    for k in range(m):
                        row[k * n + j] = K._sub(row[k * n + j], b[i][k])
                    if any(c != K._zero for c in row):
                        rows.append(row)
        found = _kernel(K, rows, n * m) if rows else _identity(K, n * m)
        found = _reduced(K, found)[0] if found else []
        return [self._exact([v[i * n:i * n + n] for i in range(m)], K) for v in found]

    def parts(self):
        """The irreducible parts as spaces: [(number of the character, basis), ...], where the basis is a list of vectors. If W is
        ``irreducible_representations(group)`` at that number, then g takes the j-th vector to the sum of ``W(g)[i, j]`` times the i-th. For a tensor
        product, the vectors hold the Clebsch-Gordan coefficients of the group."""
        from .irreducible import representation_from_character
        G, out = self.group, []
        table = G.character_table()
        back = [G._inverse(x) for x in range(G.order())]
        for i, _ in self.decompose().items():
            W = representation_from_character(table[i])
            K, V, W = self._same(W)
            # the sum of W(g^-1)[0, a] V(g) takes the a-th vector of each copy to the first, times |G|/d
            d, n = W.dimension, V.dimension
            sums = [[[K._zero] * n for _ in range(n)] for _ in range(d)]
            for x in range(G.order()):
                M = [[(k, c) for k, c in enumerate(row) if c != K._zero] for row in V._value(x)]
                other = W._value(back[x])
                for a in range(d):                           # the map from the first vector to the a-th
                    c = other[0][a]
                    if c != K._zero:
                        for row, used in zip(sums[a], M):
                            for k, y in used:
                                row[k] = K._add(row[k], K._mul(c, y))
            for first in _reduced(K, _transposed(sums[0]))[0]:
                column = [(c,) for c in first]
                basis = [[row[0] for row in _multiply(K, sums[a], column)] for a in range(d)]
                out.append((i, self._exact(_simpler(K, basis), K)))
        return out

    def composition_factors(self):
        """The irreducible parts over a finite field, as representations: those of a chain of spaces, each inside of the next, that can't be made finer."""
        K = self.field
        if not K.is_finite():
            raise ValueError("this is for finite fields: V.over(GF(p)). Otherwise use decompose() or parts()")
        out, todo = [], [(self.dimension, self._generators)]
        while todo:
            size, matrices = todo.pop()
            if not size:
                continue
            space = _smaller_space(K, matrices, size)
            if space is None:
                out.append(self._make(self.group, K, size, matrices))
                continue
            rows, places = _reduced(K, space)
            k, rest = len(rows), [c for c in range(size) if c not in places]
            one = _identity(K, size)
            basis = _transposed([tuple(r) for r in rows] + [one[c] for c in rest])
            back = _inverse(K, basis)
            turned = [_multiply(K, _multiply(K, back, M), basis) for M in matrices]
            todo.append((size - k, [tuple(row[k:] for row in M[k:]) for M in turned]))
            todo.append((k, [tuple(row[:k] for row in M[:k]) for M in turned]))
        return sorted(out, key=lambda W: W.dimension)


def _simpler(K, rows):
    """The vectors times one number, so that they are whole and share no factor, if they are fractions."""
    if K is not QQ:
        return rows
    from ..abstract_algebra.lie_algebras import _whole
    width = len(rows[0])
    flat = _whole({(i, j): c for i, row in enumerate(rows) for j, c in enumerate(row) if c})
    sign = -1 if flat[min(flat)] < 0 else 1
    return [[sign * flat.get((i, j), 0) for j in range(width)] for i in range(len(rows))]


def _moving_points(group, K):
    if not isinstance(group.identity, Permutation):
        raise ValueError("this group isn't made of permutations, so say what it moves")
    n = getattr(group, "degree", None) or max([max(g.moved_points(), default=1) for g in group.generators] + [1])
    out = []
    for g in group.generators:
        rows = [[K._zero] * n for _ in range(n)]
        for j in range(n):
            rows[g(j + 1) - 1][j] = K._one
        out.append(tuple(map(tuple, rows)))
    return n, out


def _spun(K, matrices, start):
    """The reduced rows of the smallest space with these vectors that the matrices don't leave."""
    rows, places = {}, []
    todo = [list(v) for v in start]
    while todo:
        v = todo.pop()
        for p in places:
            f = v[p]
            if f != K._zero:
                f = K._neg(f)
                v = [K._add(x, K._mul(f, y)) for x, y in zip(v, rows[p])]
        p = next((i for i, x in enumerate(v) if x != K._zero), None)
        if p is None:
            continue
        back = K._inverse(v[p])
        v = [K._mul(back, x) for x in v]
        rows[p] = v
        places.append(p)
        if len(places) == len(v):
            break
        column = [(x,) for x in v]
        todo += [[row[0] for row in _multiply(K, M, column)] for M in matrices]
    return [rows[p] for p in places]


def _smaller_space(K, matrices, n):
    """Some vectors that span a space which the matrices don't leave, and that isn't 0 or everything, or None if there is none. This is the MeatAxe
    method of Parker, Norton, Holt and Rees, for a finite field."""
    if n == 1:
        return None
    if not matrices:
        return [_identity(K, n)[0]]
    chance = Random(n)
    if isinstance(K, IntegersMod):
        def number():
            return chance.randrange(K.n)
    else:
        everything = [x.value for x in K.elements()]

        def number():
            return chance.choice(everything)
    ring, P = MatrixRing(K, n), PolynomialRing(K, "x")
    turned = [_transposed(M) for M in matrices]
    pool = list(matrices) + [_identity(K, n)]
    while True:
        pool.append(_multiply(K, chance.choice(pool), chance.choice(matrices)))
        pool = pool[-2 * len(matrices) - 8:]
        A = [[K._zero] * n for _ in range(n)]
        for M in pool:
            A = _plus(K, A, _scaled(K, M, number()))
        polynomial = RingElement(P, P._trim(ring._charpoly(A)))
        for f, _ in polynomial.factor()[1]:
            value = _scaled(K, _identity(K, n), K._zero)
            for c in reversed(f.value):
                value = _multiply(K, value, A)
                value = tuple(tuple(K._add(x, c) if i == j else x for j, x in enumerate(row)) for i, row in enumerate(value))
            kernel = _kernel(K, value, n)
            space = _spun(K, matrices, kernel[:1])
            if len(space) < n:
                return space
            if len(kernel) == f.degree():                    # Norton: then one vector of the transposed kernel decides
                other = _spun(K, turned, _kernel(K, _transposed(value), n)[:1])
                if len(other) == n:
                    return None
                return _kernel(K, other, n)


def mckay_graph(V):
    """The McKay graph of a representation: which irreducible ones you get by multiplying with it.

    Parameters
    ----------
    V : GroupRepresentation or Character
        The representation.

    Returns
    -------
    Graph or DirectedGraph
        The vertices are 0, 1, ..., the numbers in the character table, and there are as many edges from i to j as j is in i times V. If that is the same in both
        directions, it is a Graph.

    See Also
    --------
    GroupRepresentation.decompose : What is in one product.
    RootSystem.dynkin_diagram : The diagrams that appear here.

    Notes
    -----
    For the finite subgroups of SU(2) and their representation of dimension 2, these are the diagrams of the simple Lie algebras A, D and E with one more
    vertex. That is McKay's correspondence.

    Examples
    --------
    The quaternion group gives D4 with one more vertex, a star:

    >>> V = irreducible_representations(quaternion_group())[4]
    >>> mckay_graph(V).edges()
    [(0, 4), (1, 4), (2, 4), (3, 4)]
    """
    from ..graph_theory import DirectedGraph, Graph
    chi = V.character() if isinstance(V, GroupRepresentation) else V
    if not isinstance(chi, Character):
        raise TypeError("this needs a representation or a character")
    table = chi.group.character_table()
    rows = [(psi * chi).decompose() for psi in table]
    n = len(rows)
    if all(rows[i][j] == rows[j][i] for i in range(n) for j in range(i)):
        return Graph([(i, j) for i in range(n) for j in range(i, n) for _ in range(rows[i][j])], on=range(n))
    return DirectedGraph([(i, j) for i in range(n) for j in range(n) for _ in range(rows[i][j])], on=range(n))
