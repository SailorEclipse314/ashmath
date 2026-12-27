"""Representations of Lie algebras as matrices.

A matrix here is a dictionary {(row, column, 0 or 1): fraction}, where 1 stands for the imaginary part. Most of them have
very few numbers that aren't 0.

An irreducible representation is made from its highest weight, one weight after the other from the top. Below the top, a vector
is 0 only if every e_j takes it to 0. So a vector f_i v is known by all the e_j f_i v = f_i e_j v + [e_j, f_i] v, and those are in
weight spaces that are already done.
"""

from itertools import combinations, combinations_with_replacement

from ..abstract_algebra.lie_algebras import _Echelon, _flat, _kernel, LieAlgebra, LieElement, simple_lie_algebra
from ..abstract_algebra.rings import QQ
from ..abstract_algebra.root_systems import RootSystem
from ..core.matrix import inverse, Matrix
from ..core.num import Num
from ..core.polynomial import _Q
from ..core.precision import _whole_number
from ..core.vector import Vector
from ..linear_algebra.decompositions import cholesky, expm
from ..linear_algebra.row_reduction import _guarded

__all__ = ["LieRepresentation", "highest_weight_representation"]


# ---------------------------------------------------------------------------
# Matrices as dictionaries
# ---------------------------------------------------------------------------

def _add_to(out, key, c):
    x = QQ._add(out.get(key, 0), c)
    if x:
        out[key] = x
    else:
        out.pop(key, None)


def _read_matrix(M):
    n = M.shape[0]
    return {(k % (n * n) // n, k % (n * n) % n, k // (n * n)): c for k, c in _flat(M).items()}


def _times(a, b):
    rows, out = {}, {}
    for (i, j, u), y in b.items():
        rows.setdefault(i, []).append((j, u, y))
    for (i, k, u), x in a.items():
        for j, v, y in rows.get(k, ()):
            c = QQ._mul(x, y)
            _add_to(out, (i, j, u ^ v), QQ._neg(c) if u and v else c)
    return out


def _bracket_of(a, b):
    out = _times(a, b)
    for key, c in _times(b, a).items():
        _add_to(out, key, QQ._neg(c))
    return out


def _scaled(a, c):
    return {key: QQ._mul(c, x) for key, x in a.items()} if c else {}


def _sum(parts):
    """The sum of c * a for the (c, a)."""
    out = {}
    for c, a in parts:
        for key, x in a.items():
            _add_to(out, key, QQ._mul(c, x))
    return out


def _columns(a, n):
    """What a matrix does to each unit vector, as vectors {row: number}. Imaginary parts come n places later."""
    out = [{} for _ in range(n)]
    for (i, j, u), c in a.items():
        out[j][i + n * u] = c
    return out


def _num(c):
    return Num(c) if isinstance(c, int) else Num(c.p) / c.q


def _dense(a, n):
    rows = [[Num(0)] * n for _ in range(n)]
    for (i, j, u), c in a.items():
        rows[i][j] += Num(0, _num(c)) if u else _num(c)
    return Matrix(rows)


class LieRepresentation:
    """A representation of a Lie algebra: a matrix for each element, with the same brackets.

    Parameters
    ----------
    algebra : LieAlgebra
        The Lie algebra.
    matrices : list of Matrix, optional
        The matrices of its basis. Their entries must be exact, so 1/3 won't do. Without them it is the Lie algebra's own matrices.

    Raises
    ------
    ValueError
        If the brackets of the matrices are different ones, or if you leave them out and the Lie algebra wasn't made from matrices.

    See Also
    --------
    highest_weight_representation : Makes all irreducible ones.
    RootSystem : Their dimensions and weights without the matrices.
    CharacterTable : Representations of finite groups.

    Notes
    -----
    ``V(x)`` is the matrix of x, an element of the Lie algebra or a list of its coordinates. ``V + W`` is the sum of two
    representations, and ``V * W`` the tensor product, where x does ``x v ⊗ w + v ⊗ x w``. .algebra and .dimension are what they say.

    Weights and everything that uses them need to know which elements are the e_i and f_i. That is so for `simple_lie_algebra`, `sl` and
    `sp`.

    Examples
    --------
    Three-dimensional space, for the rotations, and the nine products of two vectors:

    >>> L = so(3)
    >>> V = LieRepresentation(L)
    >>> x, y, z = L.basis()
    >>> V(z)
    Matrix([[0, -1, 0],
            [1,  0, 0],
            [0,  0, 0]])
    >>> (V * V).dimension, (V * V).invariants()
    (9, [Vector(1, 0, 0, 0, 1, 0, 0, 0, 1)])

    So the only product of two vectors that no rotation changes is the dot product. Two particles with spin 1/2 have the spin
    1 or 0 together:

    >>> spin = LieRepresentation(sl(2))
    >>> (spin * spin).decompose()
    {(2,): 1, (0,): 1}
    """

    def __init__(self, algebra, matrices=None):
        if not isinstance(algebra, LieAlgebra):
            raise TypeError("this needs a LieAlgebra, like sl(3)")
        if matrices is None:
            if algebra._matrices is None:
                raise ValueError("this Lie algebra was not made from matrices, so give some")
            matrices = algebra._matrices
            size = matrices[0].shape[0] if matrices else 0
        else:
            matrices = [M if isinstance(M, Matrix) else Matrix(M) for M in matrices]
            size = matrices[0].shape[0] if matrices else 0
            if any(M.shape != (size, size) for M in matrices):
                raise ValueError("this needs square matrices of the same size")
            if not algebra.is_representation(matrices):
                raise ValueError("these matrices don't have the same brackets as the Lie algebra")
        self._fill(algebra, size, dict(enumerate(map(_read_matrix, matrices))))

    def _fill(self, algebra, size, known, gram=None):
        self.algebra, self.dimension = algebra, size
        self._known, self._gram, self._cache = known, gram, {}

    @classmethod
    def _make(cls, algebra, size, known, gram=None):
        V = object.__new__(cls)
        V._fill(algebra, size, known, gram)
        return V

    @classmethod
    def adjoint(cls, algebra):
        """The Lie algebra on itself: x takes y to [x, y]."""
        known = {i: {(k, j, 0): c for j, v in row.items() for k, c in v.items()} for i, row in enumerate(algebra._table)}
        return cls._make(algebra, algebra.dimension, known)

    @classmethod
    def trivial(cls, algebra):
        """The one of dimension 1 where every element is 0."""
        return cls._make(algebra, 1, {i: {} for i in range(algebra.dimension)})

    def __repr__(self):
        name = self.algebra.root_system.name if self.algebra.root_system else repr(self.algebra)[1:-1]
        return f"<representation of {name} of dimension {self.dimension}>"

    # ---- the matrices ----

    def _basis_matrix(self, k):
        """The matrix of basis element k. Only those of the e_i and f_i may be there, and brackets of them give the others."""
        known, table = self._known, self.algebra._table
        if k not in known:
            fresh = list(known)
            while fresh:
                found = []
                for i in fresh:
                    for j, v in table[i].items():
                        missing = [m for m in v if m not in known]
                        if j in known and len(missing) == 1:
                            m = missing[0]
                            M = _bracket_of(known[i], known[j])
                            M = _sum([(1, M)] + [(QQ._neg(c), known[p]) for p, c in v.items() if p != m])
                            known[m] = _scaled(M, QQ._divide(1, v[m]))
                            found.append(m)
                fresh = list(known) if found else []
                if k in known:
                    break
        return known[k]

    def _matrix(self, x):
        """The matrix of a vector {number of the basis element: coefficient}."""
        return _sum([(c, self._basis_matrix(k)) for k, c in x.items()])

    def __call__(self, x, orthonormal=False):
        """The matrix of an element or of a list of coordinates. With orthonormal=True it is in the basis of orthonormal_basis()."""
        if isinstance(x, (LieElement, Matrix)):
            M = _dense(self._matrix(self.algebra(x)._v), self.dimension)
        else:
            x = [Num(c) for c in x]
            if len(x) != self.algebra.dimension:
                raise ValueError(f"this needs {self.algebra.dimension} coordinates")
            M = Matrix.zeros(self.dimension)
            for k, c in enumerate(x):
                if c:
                    M = M + _dense(self._basis_matrix(k), self.dimension) * c
        if not orthonormal:
            return M

        @_guarded()
        def turned():
            S = self._orthonormal()
            return inverse(S) @ M @ S
        return turned()

    def matrices(self):
        """The matrices of the basis of the Lie algebra, where fractions like 1/3 are rounded."""
        return [_dense(self._basis_matrix(k), self.dimension) for k in range(self.algebra.dimension)]

    def exp(self, x):
        """What the group element e^x does: expm of the matrix of x."""
        return expm(self(x))

    def _orthonormal(self):
        if self._gram is None:
            raise ValueError("this only works for a representation from highest_weight_representation")
        n = self.dimension
        S = [[Num(0)] * n for _ in range(n)]
        for places, G in self._gram:
            back = inverse(cholesky(Matrix([[_num(c) for c in row] for row in G]))).T
            for a, i in enumerate(places):
                for b, j in enumerate(places):
                    S[i][j] = back[a, b]
        return Matrix(S)

    def orthonormal_basis(self):
        """A Matrix whose columns are a basis in which the matrix of f_i is the transpose of that of e_i. Then the compact group acts by
        unitary matrices, as physicists like it. It needs square roots."""
        return _guarded()(self._orthonormal)()

    # ---- new ones from old ones ----

    def _same(self, other):
        if not isinstance(other, LieRepresentation):
            raise TypeError("this needs two representations")
        if other.algebra is not self.algebra:
            raise ValueError("these are representations of different Lie algebras: keep the algebra in a variable, as each sl(3) "
                             "is a new one")

    def _each(self, size, f):
        """The representation where basis element k has the matrix f(k)."""
        return self._make(self.algebra, size, {k: f(k) for k in range(self.algebra.dimension)})

    def __add__(self, other):
        self._same(other)
        n = self.dimension

        def both(k):
            out = dict(self._basis_matrix(k))
            out.update({(i + n, j + n, u): c for (i, j, u), c in other._basis_matrix(k).items()})
            return out
        return self._each(n + other.dimension, both)

    def __mul__(self, other):
        self._same(other)
        n, m = self.dimension, other.dimension

        def both(k):
            out = {}
            for (i, j, u), c in self._basis_matrix(k).items():
                for a in range(m):
                    _add_to(out, (i * m + a, j * m + a, u), c)
            for (i, j, u), c in other._basis_matrix(k).items():
                for a in range(n):
                    _add_to(out, (a * m + i, a * m + j, u), c)
            return out
        return self._each(n * m, both)

    def __pow__(self, k):
        """The tensor product of k copies."""
        k = _whole_number(k, "a power")
        if k < 0:
            raise ValueError("a representation has no negative powers")
        out = self.trivial(self.algebra)
        for _ in range(k):
            out = out * self
        return out

    def dual(self):
        """The dual representation, with the matrices -V(x)^T."""
        return self._each(self.dimension, lambda k: {(j, i, u): QQ._neg(c) for (i, j, u), c in self._basis_matrix(k).items()})

    def _of_products(self, k, choices, sort):
        k = _whole_number(k, "a power")
        if k < 0:
            raise ValueError("the power can't be negative")
        products = list(choices(range(self.dimension), k))
        places = {p: i for i, p in enumerate(products)}

        def matrix(b):
            columns = [[] for _ in range(self.dimension)]
            for (i, j, u), c in self._basis_matrix(b).items():
                columns[j].append((i, u, c))
            out = {}
            for p, at in places.items():
                for s, j in enumerate(p):               # change one factor after the other
                    for i, u, c in columns[j]:
                        new, sign = sort(p[:s] + (i,) + p[s + 1:])
                        if sign:
                            _add_to(out, (places[new], at, u), c if sign > 0 else QQ._neg(c))
            return out
        return self._each(len(products), matrix)

    def symmetric_power(self, k):
        """Products of k vectors whose order doesn't matter, like polynomials of degree k. The basis is that of `symmetric_power`."""
        return self._of_products(k, combinations_with_replacement, lambda p: (tuple(sorted(p)), 1))

    def exterior_power(self, k):
        """Wedge products of k vectors, which change sign when you swap two. The basis is that of `exterior_power`."""
        def sort(p):
            if len(set(p)) < len(p):
                return p, 0
            swaps = sum(p[a] > p[b] for b in range(len(p)) for a in range(b))
            return tuple(sorted(p)), -1 if swaps % 2 else 1
        return self._of_products(k, combinations, sort)

    # ---- what is in it ----

    def _real(self):
        if any(u for k in range(self.algebra.dimension) for _, _, u in self._basis_matrix(k)):
            raise ValueError("this only works for real matrices")

    def invariants(self):
        """A basis of the vectors that every element takes to 0, as a list. The group doesn't move them."""
        self._real()
        n = self.dimension
        images = [{} for _ in range(n)]
        for k in range(self.algebra.dimension):
            for (i, j, _), c in self._basis_matrix(k).items():
                images[j][k * n + i] = c
        return [self._vector(v) for v in _Echelon(_kernel(images, n)).basis()]

    def _vector(self, v):
        return Vector([_num(v.get(i, 0)) for i in range(self.dimension)])

    def _simple(self):
        L = self.algebra
        if L._generators is None:
            raise ValueError("weights need a Lie algebra where e_i and f_i are known: simple_lie_algebra, sl or sp")
        return L._generators

    def _weight_vectors(self):
        """{weight: a basis of its space}, as vectors."""
        if "weights" in self._cache:
            return self._cache["weights"]
        self._real()
        n = self.dimension
        spaces = {(): [{i: 1} for i in range(n)]}
        for e, f in self._simple():
            h = _columns(self._matrix(self.algebra._bracket({e: 1}, {f: 1})), n)
            straight = all(set(v) <= {j} for j, v in enumerate(h))
            finer = {}
            for w, space in spaces.items():
                if straight and all(len(v) == 1 for v in space):
                    for v in space:
                        (j, _), = v.items()
                        finer.setdefault(w + (int(QQ(h[j].get(j, 0))),), []).append(v)
                    continue
                images, left, size = [_apply(h, v) for v in space], len(space), 0
                while left:                             # h has whole eigenvalues
                    for c in {size, -size}:
                        kernel = _kernel([_minus(a, v, c) for a, v in zip(images, space)], len(space))
                        if kernel:
                            finer[w + (c,)] = [_combined(k, space) for k in kernel]
                            left -= len(kernel)
                    size += 1
            spaces = finer
        self._cache["weights"] = spaces
        return spaces

    def weights(self):
        """{weight: the dimension of its space}. The weights are the eigenvalues of h_1, h_2, ..."""
        return {w: len(v) for w, v in sorted(self._weight_vectors().items(), reverse=True)}

    def highest_weight_vectors(self):
        """[(weight, vector), ...] for the vectors that every e_i takes to 0. There is one for each irreducible part."""
        return [(w, self._vector(v)) for w, v in self._highest()]

    def _highest(self):
        n, out = self.dimension, []
        raising = [_columns(self._basis_matrix(e), n) for e, _ in self._simple()]
        for w, space in sorted(self._weight_vectors().items(), reverse=True):
            if min(w) < 0:
                continue
            images = []
            for v in space:
                image = {}
                for k, e in enumerate(raising):
                    image.update({k * n + i: c for i, c in _apply(e, v).items()})
                images.append(image)
            out += [(w, _combined(k, space)) for k in _kernel(images, len(space))]
        return out

    def decompose(self):
        """The irreducible parts, as {highest weight: how often}."""
        R = self.algebra.root_system
        left = {w: m for w, m in self.weights().items() if min(w) >= 0}
        return _peeled(left, [R])

    def is_irreducible(self):
        """Has it no smaller representation inside, other than 0?"""
        return sum(self.decompose().values()) == 1

    def parts(self):
        """The irreducible parts as spaces: [(highest weight, Matrix), ...], where the columns of the matrix are a basis. For a tensor product, their
        entries are Clebsch-Gordan coefficients, up to the lengths of the columns."""
        n, out = self.dimension, []
        lowering = [_columns(self._basis_matrix(f), n) for _, f in self._simple()]
        for w, top in self._highest():
            space, found = _Echelon([top]), [top]
            for v in found:
                for f in lowering:
                    new = _apply(f, v)
                    if new and space.add(new):
                        found.append(new)
            out.append((w, Matrix.from_columns(*[self._vector(v) for v in found])))
        return out


def _apply(columns, v):
    out = {}
    for j, c in v.items():
        for i, x in columns[j].items():
            _add_to(out, i, QQ._mul(c, x))
    return out


def _minus(a, v, c):
    """a - c * v"""
    out = dict(a)
    for i, x in v.items():
        _add_to(out, i, QQ._neg(QQ._mul(c, x)))
    return out


def _combined(k, vectors):
    out = {}
    for j, c in k.items():
        for i, x in vectors[j].items():
            _add_to(out, i, QQ._mul(c, x))
    return out


def _peeled(left, systems):
    """The highest weights in {dominant weight: multiplicity}, for a sum of simple Lie algebras. A weight is all of theirs in a
    row, and may have more numbers after that."""
    left = {w: m for w, m in left.items() if m}
    sizes = []                                       # a number that is larger for higher weights
    for R in systems:
        rows = R._rows_of_inverse()
        sizes += [sum((x for x in row), _Q(0)) for row in rows]

    def height(w):
        total = _Q(0)
        for x, s in zip(w, sizes):
            total = total + s * x
        return _Q.of(total)
    order = sorted(left, key=lambda w: (height(w).p / height(w).q, w), reverse=True)
    out = {}
    for top in order:
        m = left.get(top, 0)
        if not m:
            continue
        out[top] = m
        below, at = {(): 1}, 0
        for R in systems:
            part = R._dominant_weights(top[at:at + R.rank])
            below = {w + v: a * b for w, a in below.items() for v, b in part.items()}
            at += R.rank
        for w, k in below.items():
            left[w + top[at:]] = left.get(w + top[at:], 0) - m * k
    return out


# ---------------------------------------------------------------------------
# From the highest weight
# ---------------------------------------------------------------------------

def highest_weight_representation(algebra, *weight):
    """The matrices of an irreducible representation of a simple Lie algebra.

    Parameters
    ----------
    algebra : str, RootSystem or LieAlgebra
        The Lie algebra, like "A2", or one from `simple_lie_algebra`, `sl` or `sp`.
    *weight : int
        The highest weight: a whole number of 0 or more for each simple root, as for `RootSystem`.

    Returns
    -------
    LieRepresentation
        The representation. Inside it works with exact fractions.

    Raises
    ------
    ValueError
        If the weight doesn't fit, or it isn't known where the e_i and f_i of this Lie algebra are.

    See Also
    --------
    RootSystem.representation_dimension : How large it gets.
    LieRepresentation : What you can do with it.

    Notes
    -----
    Every irreducible representation of finite dimension is one of these. The first basis vector is the one with the highest weight, and
    h_1, h_2, ... are diagonal.

    Examples
    --------
    Spin 1, first with fractions and then as in quantum mechanics:

    >>> V = highest_weight_representation(sl(2), 2)
    >>> e, f, h = V.algebra.basis()
    >>> V(e)
    Matrix([[0, 2, 0],
            [0, 0, 2],
            [0, 0, 0]])
    >>> V(h)
    Matrix([[2, 0,  0],
            [0, 0,  0],
            [0, 0, -2]])
    >>> V(e, orthonormal=True)[0, 1] == sqrt(2)
    True

    The smallest one of the exceptional Lie algebra G2, and what is in its square:

    >>> V = highest_weight_representation("G2", 1, 0)
    >>> V
    <representation of G2 of dimension 7>
    >>> (V * V).decompose()
    {(2, 0): 1, (0, 1): 1, (1, 0): 1, (0, 0): 1}
    """
    if not isinstance(algebra, LieAlgebra):
        algebra = simple_lie_algebra(algebra)
    R = algebra.root_system
    if R is None or algebra._generators is None:
        raise ValueError("this needs a Lie algebra where e_i and f_i are known: simple_lie_algebra, sl or sp")
    if not isinstance(R, RootSystem):
        raise TypeError("this needs a simple Lie algebra")
    top = R._weight(weight)
    r, step = R.rank, [tuple(row) for row in R._cartan]                 # step[i]: the weight of e_i
    places = {top: [0]}                                                 # {weight: numbers of its basis vectors}
    gram = {top: [[1]]}
    up = [{} for _ in range(r)]                                         # up[j][b] = e_j of basis vector b
    down = [{} for _ in range(r)]
    size, level = 1, [top]
    while level:
        below = {}
        for w in level:
            for i in range(r):
                below.setdefault(tuple(a - b for a, b in zip(w, step[i])), []).append(i)
        level = []
        for w, ways in below.items():
            candidates = []
            for i in ways:
                above = tuple(a + b for a, b in zip(w, step[i]))
                for b in places[above]:
                    image = {}
                    for j in range(r):                                  # e_j f_i b = f_i e_j b + (h_i b if i = j)
                        v = _combined_known(up[j].get(b, {}), down[i])
                        if i == j:
                            _add_to(v, b, above[i])
                        image.update({(j, k): c for k, c in v.items()})
                    candidates.append((i, b, image))
            keys = sorted({k for _, _, image in candidates for k in image})
            if not keys:
                for i, b, _ in candidates:
                    down[i][b] = {}
                continue
            number, shift = {k: a for a, k in enumerate(keys)}, len(keys)
            space, new = _Echelon(), []
            for i, b, image in candidates:
                v = {number[k]: c for k, c in image.items()}
                v[shift + len(new)] = 1
                rest = space.reduce(_whole_vector(v))
                if any(k < shift for k in rest):
                    space.add(v)
                    for j in range(r):
                        found = {k: c for (a, k), c in image.items() if a == j}
                        if found:
                            up[j][size] = found
                    down[i][b] = {size: 1}
                    new.append((i, b))
                    places.setdefault(w, []).append(size)
                    size += 1
                else:                                                   # it is made of the ones that are there
                    last = rest.pop(shift + len(new))
                    first = size - len(new)
                    down[i][b] = {first + k - shift: QQ._neg(QQ._divide(c, last)) for k, c in rest.items()}
            if new:
                level.append(w)
                rows = []
                for i, b in new:                                        # <f_i b, c> = <b, e_i c>
                    above = tuple(x + y for x, y in zip(w, step[i]))
                    at = places[above]
                    row = gram[above][at.index(b)]
                    rows.append([_dot(row, at, up[i].get(c, {})) for c in places[w]])
                gram[w] = rows
    known = {}
    for (e, f), a, b in zip(algebra._generators, up, down):
        known[e] = {(i, j, 0): c for j, v in a.items() for i, c in v.items()}
        known[f] = {(i, j, 0): c for j, v in b.items() for i, c in v.items()}
    return LieRepresentation._make(algebra, size, known, [(places[w], G) for w, G in gram.items()])


def _whole_vector(v):
    from ..abstract_algebra.lie_algebras import _whole
    return _whole(v)


def _combined_known(v, images):
    out = {}
    for j, c in v.items():
        for i, x in images.get(j, {}).items():
            _add_to(out, i, QQ._mul(c, x))
    return out


def _dot(row, places, v):
    total = 0
    for x, p in zip(row, places):
        if p in v:
            total = QQ._add(total, QQ._mul(x, v[p]))
    return total
