"""Lie algebras over the fractions: from matrices, from brackets, and the simple ones."""

from ..core.integers import _gcd
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.polynomial import _Q
from ..core.precision import _whole_number
from .rings import QQ, RingElement, _simplify

__all__ = ["LieAlgebra", "commutator", "gl", "sl", "so", "sp", "su", "heisenberg_algebra",
           "upper_triangular_algebra", "simple_lie_algebra"]


# ---------------------------------------------------------------------------
# A vector is a dictionary {number of the basis element: coefficient} without
# zeros, where coefficients are ints or fractions. A subspace is an _Echelon.
# ---------------------------------------------------------------------------

def _plus(a, b, times=1):
    """a + times * b"""
    out = dict(a)
    for k, y in b.items():
        x = QQ._add(out.get(k, 0), QQ._mul(times, y))
        if x:
            out[k] = x
        else:
            out.pop(k, None)
    return out


def _whole(v):
    """v times a number, so that its coefficients are whole and share no factor."""
    bottom = 1
    for x in v.values():
        if not isinstance(x, int):
            bottom = bottom * x.q // _gcd(bottom, x.q)
    out = {k: x * bottom if isinstance(x, int) else x.p * (bottom // x.q) for k, x in v.items()}
    g = 0
    for x in out.values():
        g = _gcd(g, x)
        if g == 1:
            return out
    return {k: x // g for k, x in out.items()}


class _Echelon:
    """The space spanned by some vectors, as rows that each have a first place
    where all other rows have 0. Vectors have whole coefficients here."""

    def __init__(self, vectors=()):
        self.rows = {}
        for v in vectors:
            self.add(v)

    def reduce(self, v):
        """v times a number, minus what is in the space."""
        v = dict(v)
        for p in [p for p in v if p in self.rows]:
            row = self.rows[p]
            g = _gcd(v[p], row[p])
            a, b = row[p] // g, v[p] // g
            if a != 1:
                v = {k: a * x for k, x in v.items()}
            for k, y in row.items():
                x = v.get(k, 0) - b * y
                if x:
                    v[k] = x
                else:
                    del v[k]
        return _whole(v) if v else v

    def add(self, v):
        """Put it in. False if it was there already."""
        v = self.reduce(_whole(v) if v else v)
        if not v:
            return False
        p = min(v)
        if v[p] < 0:
            v = {k: -x for k, x in v.items()}
        for q, row in self.rows.items():
            if p in row:
                g = _gcd(row[p], v[p])
                a, b = v[p] // g, row[p] // g
                new = {k: a * x for k, x in row.items()}
                for k, y in v.items():
                    x = new.get(k, 0) - b * y
                    if x:
                        new[k] = x
                    else:
                        del new[k]
                self.rows[q] = _whole(new)
        self.rows[p] = v
        return True

    def __contains__(self, v):
        return not self.reduce(_whole(v) if v else v)

    def __len__(self):
        return len(self.rows)

    def basis(self):
        return [self.rows[p] for p in sorted(self.rows)]

    def coordinates(self, v):
        """The numbers c with v = the sum of c * basis, or None."""
        out, places = {}, {p: i for i, p in enumerate(sorted(self.rows))}
        rest = v
        for p in [p for p in v if p in self.rows]:
            c = QQ._divide(v[p], self.rows[p][p])
            out[places[p]] = c
            rest = _plus(rest, self.rows[p], QQ._neg(c))
        return None if rest else out


def _kernel(images, n):
    """The combinations of 0, ..., n - 1 that go to 0, where images[i] is what i
    goes to."""
    shift = 1 + max((k for v in images for k in v), default=0)
    space, out = _Echelon(), []
    for i in range(n):
        v = dict(images[i])
        v[shift + i] = 1
        space.add(v)
    for p, row in space.rows.items():
        if p >= shift:
            out.append({k - shift: x for k, x in row.items()})
    return out


class LieElement:
    """An element of a Lie algebra.

        x + y, 2 * x, x.bracket(y)
        x.coordinates(), x.matrix(), x.adjoint()
    """

    __slots__ = ("algebra", "_v")

    def __init__(self, algebra, v):
        self.algebra, self._v = algebra, v

    def _other(self, other):
        if isinstance(other, LieElement):
            if other.algebra is not self.algebra:
                raise ValueError("these are elements of different Lie algebras")
            return other._v
        return None

    def __add__(self, other):
        v = self._other(other)
        return NotImplemented if v is None else LieElement(self.algebra, _plus(self._v, v))

    def __sub__(self, other):
        v = self._other(other)
        return NotImplemented if v is None else LieElement(self.algebra, _plus(self._v, v, -1))

    def __neg__(self):
        return -1 * self

    def __mul__(self, c):
        if isinstance(c, LieElement):
            raise TypeError("a Lie algebra has a bracket and no product: x.bracket(y)")
        if isinstance(c, bool) or not isinstance(c, (int, float, Num, RingElement)):
            return NotImplemented
        c = QQ._read(c)
        return LieElement(self.algebra, {k: QQ._mul(c, x) for k, x in self._v.items()} if c else {})
    __rmul__ = __mul__

    def __truediv__(self, c):
        return self * QQ(QQ._inverse(QQ._read(c)))

    def bracket(self, other):
        """The Lie bracket [self, other]."""
        v = self._other(other)
        if v is None:
            raise TypeError("the bracket needs two elements of the Lie algebra")
        return LieElement(self.algebra, self.algebra._bracket(self._v, v))

    def coordinates(self):
        """Its coefficients in the basis of the Lie algebra."""
        return [QQ(self._v.get(i, 0)) for i in range(self.algebra.dimension)]

    def matrix(self):
        """The matrix that it is, if the Lie algebra was made from matrices."""
        return self.algebra.matrix(self)

    def adjoint(self):
        """The matrix of y -> [self, y] in the basis."""
        return self.algebra.adjoint(self)

    def is_zero(self):
        return not self._v

    def __bool__(self):
        return bool(self._v)

    def __eq__(self, other):
        if other == 0 and not isinstance(other, LieElement):
            return not self._v
        return isinstance(other, LieElement) and other.algebra is self.algebra \
            and other._v == self._v

    def __hash__(self):
        return hash(frozenset(self._v.items()))

    def __repr__(self):
        from .polynomial_rings import _join, _term
        return _join([_term(QQ, c, self.algebra.names[k]) for k, c in sorted(self._v.items())])


class LieAlgebra:
    """A Lie algebra over the fractions.

    Parameters
    ----------
    dimension : int
        How many basis elements there are.
    brackets : dict
        ``brackets[i, j]`` is the bracket of basis elements i and j, as {k: number} or as a list
        of all its numbers. They count from 0. What you leave out is 0.
    names : list of str, optional
        Names for the basis elements.

    Raises
    ------
    ValueError
        If the Jacobi identity fails, or the brackets or names don't fit.

    See Also
    --------
    sl, so, sp, su, gl, simple_lie_algebra, heisenberg_algebra : Ready-made ones.
    RootSystem : How the simple ones are sorted.
    commutator : The bracket.

    Notes
    -----
    LieAlgebra.from_matrices makes one from matrices, with everything their commutators make.
    .dimension is the dimension, and x.bracket(y) is the bracket of two elements.

    Examples
    --------
    The cross product in space:

    >>> L = LieAlgebra(3, {(0, 1): {2: 1}, (1, 2): {0: 1}, (0, 2): {1: -1}}, names=["x", "y", "z"])
    >>> x, y, z = L.basis()
    >>> x.bracket(y)
    z
    >>> L.killing_form()
    Matrix([[-2,  0,  0],
            [ 0, -2,  0],
            [ 0,  0, -2]])
    >>> L.is_semisimple()
    True

    What two matrices make:

    >>> LieAlgebra.from_matrices([[[0, 1], [0, 0]], [[0, 0], [1, 0]]])
    <Lie algebra of dimension 3>
    """

    def __init__(self, dimension, brackets, names=None, _check=True, _matrices=None):
        n = self.dimension = _whole_number(dimension, "LieAlgebra")
        self.names = [f"x{i + 1}" for i in range(n)] if names is None else [str(s) for s in names]
        if len(self.names) != n:
            raise ValueError(f"this needs {n} names")
        self._table = [{} for _ in range(n)]           # _table[i][j] = [x_i, x_j]
        for (i, j), v in brackets.items():
            if isinstance(v, (list, tuple)):
                v = dict(enumerate(v))
            if not (0 <= i < n and 0 <= j < n) or any(not 0 <= k < n for k in v):
                raise ValueError(f"the basis elements are numbered 0 to {n - 1}")
            v = {k: QQ._read(c) for k, c in v.items()}
            v = {k: c for k, c in v.items() if c}
            back = {k: QQ._neg(c) for k, c in v.items()}
            if i == j and v or self._table[i].get(j, v) != v:
                raise ValueError(f"[x, y] must be -[y, x], but not for {i} and {j}")
            if v:
                self._table[i][j], self._table[j][i] = v, back
        self._matrices = _matrices
        self._cache = {}
        self.root_system = None
        self._generators = None                 # the places of e_i, f_i for the simple roots, where they are known
        if _check:
            self._jacobi()

    def _jacobi(self):
        n, T = self.dimension, self._table
        for i in range(n):
            for j in range(i + 1, n):
                first = T[i].get(j, {})
                for k in range(j + 1, n):
                    total = self._bracket(first, {k: 1})
                    total = _plus(total, self._bracket(T[j].get(k, {}), {i: 1}))
                    total = _plus(total, self._bracket(T[k].get(i, {}), {j: 1}))
                    if total:
                        raise ValueError(f"the Jacobi identity fails for {self.names[i]}, "
                                         f"{self.names[j]}, {self.names[k]}")

    @staticmethod
    def from_matrices(matrices, names=None, close=True):
        """The Lie algebra of these square matrices with [A, B] = AB - BA, and of
        all that their commutators make."""
        matrices = [M if isinstance(M, Matrix) else Matrix(M) for M in matrices]
        if not matrices or any(M.shape != (matrices[0].shape[0],) * 2 for M in matrices):
            raise ValueError("this needs square matrices of the same size")
        size = matrices[0].shape[0]
        space, basis, given = _Echelon(), [], []
        for M in matrices:
            v = _flat(M)
            if not space.add(v):
                raise ValueError("these matrices are not independent")
            basis.append(v)
        given = len(basis)
        products = {}
        i = 1
        while i < len(basis):
            for j in range(i):
                c = products[j, i] = _matrix_bracket(basis[j], basis[i], size)
                if c and space.add(c):
                    if not close:
                        raise ValueError("the commutators of these matrices are not all sums "
                                         "of multiples of them")
                    basis.append(_whole(c))
            i += 1
        # coordinates in this basis: tag each vector with its number
        tagged = _Echelon()
        shift = 2 * size * size
        for i, v in enumerate(basis):
            tagged.add({**v, shift + i: 1})
        brackets = {}
        for key, c in products.items():
            if c:
                rest = {**c, shift + len(basis): 1}
                bottom = tagged.reduce(_whole(rest))
                last = bottom.pop(shift + len(basis))
                brackets[key] = {k - shift: QQ._divide(-x, last) for k, x in bottom.items()}
        if names is not None and len(names) == given < len(basis):
            names = list(names) + [f"x{i + 1}" for i in range(given, len(basis))]
        return LieAlgebra(len(basis), brackets, names, _check=False,
                          _matrices=[_unflat(v, size) for v in basis])

    # -- elements --
    def __call__(self, x):
        """The element with these coordinates (or this matrix)."""
        if isinstance(x, LieElement):
            if x.algebra is not self:
                raise ValueError("this is an element of another Lie algebra")
            return x
        if isinstance(x, Matrix):
            if self._matrices is None:
                raise TypeError("this Lie algebra was not made from matrices")
            space, shift = _Echelon(), 2 * x.shape[0] ** 2
            for i, M in enumerate(self._matrices):
                space.add({**_flat(M), shift + i: 1})
            rest = space.reduce(_whole({**_flat(x), shift + self.dimension: 1}))
            last = rest.pop(shift + self.dimension)
            if any(k < shift for k in rest):
                raise ValueError("this matrix is not in the Lie algebra")
            return LieElement(self, {k - shift: QQ._divide(-c, last) for k, c in rest.items()})
        x = list(x)
        if len(x) != self.dimension:
            raise ValueError(f"this needs {self.dimension} coordinates")
        x = [QQ._read(c) for c in x]
        return LieElement(self, {i: c for i, c in enumerate(x) if c})

    def basis(self):
        """Its basis, as elements."""
        return [LieElement(self, {i: 1}) for i in range(self.dimension)]

    def zero(self):
        """The element 0."""
        return LieElement(self, {})

    def _bracket(self, a, b):
        out, T = {}, self._table
        for i, x in a.items():
            row = T[i]
            for j, y in b.items():
                v = row.get(j)
                if v:
                    c = QQ._mul(x, y)
                    for k, z in v.items():
                        out[k] = QQ._add(out.get(k, 0), QQ._mul(c, z))
        return {k: x for k, x in out.items() if x}

    def bracket(self, x, y):
        """The Lie bracket of two elements."""
        return self(x).bracket(self(y))

    def structure_constants(self):
        """{(i, j): {k: c}} with [x_i, x_j] = the sum of c * x_k, for i < j."""
        return {(i, j): {k: QQ(c) for k, c in v.items()}
                for i, row in enumerate(self._table) for j, v in sorted(row.items()) if i < j}

    def matrix(self, x):
        """The matrix of an element, if the Lie algebra was made from matrices."""
        if self._matrices is None:
            raise TypeError("this Lie algebra was not made from matrices: adjoint(x) gives some")
        size = self._matrices[0].shape[0]
        total = Matrix.zeros(size)
        for k, c in self(x)._v.items():
            total = total + self._matrices[k] * _Q.of(c).num()
        return total

    def adjoint(self, x):
        """The matrix of y -> [x, y] in the basis. x -> adjoint(x) is a
        representation of the Lie algebra on itself."""
        x, n = self(x)._v, self.dimension
        columns = [self._bracket(x, {j: 1}) for j in range(n)]
        return Matrix([[_Q.of(columns[j].get(i, 0)).num() for j in range(n)] for i in range(n)])

    # -- the Killing form --
    def _killing(self):
        """Its rows, as vectors."""
        def find():
            n, T = self.dimension, self._table
            # ad x_i as {(row, column): entry}, then the traces of products
            ad = [{} for _ in range(n)]
            for i in range(n):
                for j, v in T[i].items():
                    for k, c in v.items():
                        ad[i][k, j] = c
            by_place = {}
            for j in range(n):
                for (r, c), x in ad[j].items():
                    by_place.setdefault((c, r), []).append((j, x))
            out = []
            for i in range(n):
                row = {}
                for place, x in ad[i].items():
                    for j, y in by_place.get(place, ()):
                        row[j] = QQ._add(row.get(j, 0), QQ._mul(x, y))
                out.append({j: x for j, x in row.items() if x})
            return out
        return self._known("killing", find)

    def _known(self, what, find):
        if what not in self._cache:
            self._cache[what] = find()
        return self._cache[what]

    def killing_form(self, x=None, y=None):
        """The trace of ad(x) * ad(y), or without x and y the matrix of this
        for all pairs of basis elements."""
        rows, n = self._killing(), self.dimension
        if x is None:
            return Matrix([[_Q.of(r.get(j, 0)).num() for j in range(n)] for r in rows])
        x, y, total = self(x)._v, self(y)._v, 0
        for i, a in x.items():
            for j, b in rows[i].items():
                if j in y:
                    total = QQ._add(total, QQ._mul(QQ._mul(a, y[j]), b))
        return QQ(total)

    # -- subspaces --
    def _span(self, vectors):
        return _Echelon(vectors)

    def _brackets_of(self, A, B):
        """The space of all [a, b]."""
        out = _Echelon()
        for a in A:
            for b in B:
                v = self._bracket(a, b)
                if v:
                    out.add(v)
                    if len(out) == self.dimension:
                        return out
        return out

    def _sub(self, space):
        """The subalgebra with this space, as a Subalgebra."""
        return Subalgebra(self, space)

    def subalgebra(self, *elements):
        """The smallest subalgebra that has these elements."""
        space = _Echelon([self(x)._v for x in _one_list(elements)])
        done = 0
        while len(space) > done:
            done, basis = len(space), space.basis()
            for i, a in enumerate(basis):
                for b in basis[:i]:
                    v = self._bracket(a, b)
                    if v:
                        space.add(v)
        return self._sub(space)

    def ideal(self, *elements):
        """The smallest ideal that has these elements."""
        pending = [self(x)._v for x in _one_list(elements)]
        space = _Echelon()
        while pending:
            v = pending.pop()
            if v and space.add(v):
                pending += [self._bracket({i: 1}, v) for i in range(self.dimension)]
        return self._sub(space)

    def is_ideal(self, S):
        """Is the bracket of anything with an element of S in S?"""
        return all(self._bracket({i: 1}, v) in S._space
                   for i in range(self.dimension) for v in S._space.basis())

    def center(self):
        """The elements whose bracket with everything is 0."""
        n = self.dimension
        images = []
        for i in range(n):
            v = {}
            for j, w in self._table[i].items():
                for k, c in w.items():
                    v[j * n + k] = c
            images.append(v)
        return self._sub(_Echelon(_kernel(images, n)))

    def centralizer(self, *elements):
        """The elements whose bracket with these is 0."""
        n, given = self.dimension, [self(x)._v for x in _one_list(elements)]
        images = []
        for i in range(n):
            v = {}
            for j, x in enumerate(given):
                for k, c in self._bracket({i: 1}, x).items():
                    v[j * n + k] = c
            images.append(v)
        return self._sub(_Echelon(_kernel(images, n)))

    def normalizer(self, S):
        """The elements x with [x, s] in S for all s in S."""
        n, images = self.dimension, []
        given = S._space.basis()
        # modulo S: a place that starts a row of S can always be cleared
        for i in range(n):
            v = {}
            for j, s in enumerate(given):
                rest = self._bracket({i: 1}, s)
                for p in [p for p in rest if p in S._space.rows]:
                    row = S._space.rows[p]
                    rest = _plus(rest, row, QQ._neg(QQ._divide(rest[p], row[p])))
                for k, c in rest.items():
                    v[j * n + k] = c
            images.append(v)
        return self._sub(_Echelon(_kernel(images, n)))

    def _everything(self):
        return _Echelon([{i: 1} for i in range(self.dimension)])

    def derived_algebra(self):
        """The ideal [L, L] made by all brackets."""
        return self.derived_series()[1] if len(self.derived_series()) > 1 \
            else self._sub(self._everything())

    def _series(self, step):
        out = [self._everything()]
        while True:
            new = step(out[-1])
            if len(new) == len(out[-1]):
                return [self._sub(s) for s in out]
            out.append(new)

    def derived_series(self):
        """L, [L, L], [[L, L], [L, L]], ... until nothing changes."""
        return self._series(lambda S: self._brackets_of(S.basis(), S.basis()))

    def lower_central_series(self):
        """L, [L, L], [L, [L, L]], ... until nothing changes."""
        all_of_it = [{i: 1} for i in range(self.dimension)]
        return self._series(lambda S: self._brackets_of(all_of_it, S.basis()))

    def is_abelian(self):
        """Are all brackets 0?"""
        return not any(self._table)

    def is_solvable(self):
        """Does the derived series end at 0?"""
        return self.derived_series()[-1].dimension == 0

    def is_nilpotent(self):
        """Does the lower central series end at 0?"""
        return self.lower_central_series()[-1].dimension == 0

    def is_semisimple(self):
        """Has it no solvable ideals but 0? It is then a sum of simple ones. By
        Cartan's criterion, this is so when the Killing form has determinant
        not 0."""
        if not self.dimension:
            return False
        rows = self._killing()
        # if it isn't 0 modulo a prime, it isn't 0
        p = 2 ** 61 - 1
        if all(isinstance(x, int) for r in rows for x in r.values()):
            if _rank_mod(rows, p) == self.dimension:
                return True
        return len(_Echelon([r for r in rows if r])) == self.dimension

    def radical(self):
        """The biggest solvable ideal: all x with killing_form(x, y) = 0 for
        every y in [L, L]."""
        rows, n = self._killing(), self.dimension
        images = [{} for _ in range(n)]
        for j, y in enumerate(self.derived_algebra()._space.basis()):
            for i in range(n):
                total = 0
                for k, c in y.items():
                    if k in rows[i]:
                        total = QQ._add(total, QQ._mul(c, rows[i][k]))
                if total:
                    images[i][j] = total
        return self._sub(_Echelon(_kernel(images, n)))

    def quotient(self, I):
        """The quotient Lie algebra by an ideal."""
        if I.parent is not self:
            raise ValueError("the ideal belongs to another Lie algebra: keep the algebra in a "
                             "variable, as each gl(3) is a new one")
        if not self.is_ideal(I):
            raise ValueError("only an ideal has a quotient")
        rows = I._space.rows
        keep = [i for i in range(self.dimension) if i not in rows]
        places = {i: k for k, i in enumerate(keep)}

        def modulo(v):
            for p in [p for p in v if p in rows]:
                v = _plus(v, rows[p], QQ._neg(QQ._divide(v[p], rows[p][p])))
            return {places[k]: c for k, c in v.items()}
        brackets = {(a, b): modulo(self._table[i].get(j, {}))
                    for a, i in enumerate(keep) for b, j in enumerate(keep) if a < b}
        return LieAlgebra(len(keep), brackets, [self.names[i] for i in keep], _check=False)

    def cartan_subalgebra(self):
        """A Cartan subalgebra: nilpotent, and its own normalizer. Its dimension is
        the rank of the Lie algebra."""
        def find():
            from .factoring import _Chance
            n, chance = self.dimension, _Chance(7)
            for size in range(1, 60):
                x = {i: c for i, c in enumerate(chance.below(4 * size + 1) - 2 * size
                                                for _ in range(n)) if c}
                # everything that ad(x) takes to 0 if it is done often enough
                images = [self._bracket(x, {i: 1}) for i in range(n)]
                H = _Echelon(_kernel(images, n))
                while True:
                    bigger = _Echelon(_kernel(
                        [_modulo_space(v, H) for v in images], n))
                    if len(bigger) == len(H):
                        break
                    H = bigger
                H = self._sub(H)
                if H.algebra().is_nilpotent() \
                        and self.normalizer(H).dimension == H.dimension:
                    return H
            raise ArithmeticError("couldn't find a Cartan subalgebra")
        return self._known("cartan", find)

    def rank(self):
        """The dimension of its Cartan subalgebras."""
        return self.cartan_subalgebra().dimension

    def derivations(self):
        """A basis of the linear maps D with D[x, y] = [Dx, y] + [x, Dy], as
        matrices. For a semisimple Lie algebra they are all of the form ad(x)."""
        n, T = self.dimension, self._table
        # the unknown D[r][c], number r*n + c, with D x_c = sum of D[r][c] x_r
        images = [{} for _ in range(n * n)]

        def put(unknown, equation, c):
            v = images[unknown]
            v[equation] = QQ._add(v.get(equation, 0), c)
        for i in range(n):
            for j in range(i + 1, n):
                at = (i * n + j) * n
                for k, c in T[i].get(j, {}).items():
                    for r in range(n):
                        put(r * n + k, at + r, c)
                for r in range(n):
                    for k, c in T[r].get(j, {}).items():
                        put(r * n + i, at + k, QQ._neg(c))
                    for k, c in T[i].get(r, {}).items():
                        put(r * n + j, at + k, QQ._neg(c))
        images = [{k: c for k, c in v.items() if c} for v in images]
        return [Matrix([[_Q.of(v.get(r * n + c, 0)).num() for c in range(n)] for r in range(n)])
                for v in _Echelon(_kernel(images, n * n)).basis()]

    def casimir(self, matrices=None):
        """The Casimir operator of a representation of a semisimple Lie algebra:
        the sum of X_i * X^i, where the X^i are dual to the X_i for the Killing
        form. matrices are those of the basis: without them, the adjoint ones."""
        from ..core.matrix import inverse
        if not self.is_semisimple():
            raise ValueError("the Casimir operator needs a semisimple Lie algebra")
        n = self.dimension
        matrices = [self.adjoint(x) for x in self.basis()] if matrices is None else \
            [M if isinstance(M, Matrix) else Matrix(M) for M in matrices]
        if not self.is_representation(matrices):
            raise ValueError("these matrices are not a representation")
        dual = inverse(self.killing_form())
        total = Matrix.zeros(matrices[0].shape[0])
        for i in range(n):
            for j in range(n):
                if dual[i, j]:
                    total = total + (matrices[i] @ matrices[j]) * dual[i, j]
        return total

    def is_representation(self, matrices):
        """Do these matrices, one for each basis element, have the same brackets?"""
        matrices = [M if isinstance(M, Matrix) else Matrix(M) for M in matrices]
        if len(matrices) != self.dimension:
            raise ValueError(f"this needs {self.dimension} matrices")
        size = matrices[0].shape[0]
        flat = [_flat(M) for M in matrices]
        for i in range(self.dimension):
            for j in range(i):
                want = {}
                for k, c in self._table[i].get(j, {}).items():
                    want = _plus(want, flat[k], c)
                if _matrix_bracket(flat[i], flat[j], size) != want:
                    return False
        return True

    def __repr__(self):
        kind = f" {self.root_system.name}" if self.root_system else ""
        return f"<Lie algebra{kind} of dimension {self.dimension}>"


class Subalgebra:
    """A subalgebra or ideal S of a Lie algebra.

        S.dimension, S.basis(), x in S
        S.algebra()                          # as a Lie algebra of its own
    """

    def __init__(self, parent, space):
        self.parent, self._space = parent, space

    @property
    def dimension(self):
        return len(self._space)

    def basis(self):
        return [LieElement(self.parent, v) for v in self._space.basis()]

    def __contains__(self, x):
        return self.parent(x)._v in self._space

    def __eq__(self, other):
        return isinstance(other, Subalgebra) and self.parent is other.parent \
            and self.dimension == other.dimension \
            and all(v in other._space for v in self._space.basis())

    __hash__ = None

    def is_ideal(self):
        return self.parent.is_ideal(self)

    def algebra(self):
        """The same as a Lie algebra of its own, with basis() as its basis."""
        L, basis = self.parent, self._space.basis()
        brackets = {}
        for i, a in enumerate(basis):
            for j in range(i + 1, len(basis)):
                v = self._space.coordinates(L._bracket(a, basis[j]))
                if v is None:
                    raise ValueError("this space is not closed under the bracket")
                if v:
                    brackets[i, j] = v
        matrices = None if L._matrices is None else \
            [L.matrix(LieElement(L, v)) for v in basis]
        names = [repr(LieElement(L, v)) for v in basis]
        names = [f"({s})" if " " in s else s for s in names]
        return LieAlgebra(len(basis), brackets, names, _check=False, _matrices=matrices)

    def __repr__(self):
        return f"<{self.dimension}-dimensional part of {self.parent!r}: " \
               f"{', '.join(map(repr, self.basis()[:8]))}{', ...' if self.dimension > 8 else ''}>"


def _one_list(elements):
    if len(elements) == 1 and isinstance(elements[0], (list, tuple)):
        return elements[0]
    return elements


def _modulo_space(v, space):
    for p in [p for p in v if p in space.rows]:
        row = space.rows[p]
        v = _plus(v, row, QQ._neg(QQ._divide(v[p], row[p])))
    return v


def _rank_mod(rows, p):
    """The rank of a matrix modulo the prime p, from its rows as vectors."""
    done = {}
    for r in rows:
        v = {k: x % p for k, x in r.items() if x % p}
        while v:
            k = min(v)
            if k not in done:
                inverse = pow(v[k], p - 2, p)
                done[k] = {j: x * inverse % p for j, x in v.items()}
                break
            c = v[k]
            for j, y in done[k].items():
                x = (v.get(j, 0) - c * y) % p
                if x:
                    v[j] = x
                else:
                    v.pop(j, None)
    return len(done)


def _flat(M):
    """The entries of a Matrix as a vector: real parts, then imaginary parts."""
    n, out = M.shape[0], {}
    for i, r in enumerate(M.entries):
        for j, x in enumerate(r):
            re, im = _simplify(_Q.of(x.real)), _simplify(_Q.of(x.imag))
            if re:
                out[i * n + j] = re
            if im:
                out[n * n + i * n + j] = im
    return out


def _unflat(v, n):
    def entry(k):
        return Num(_Q.of(v.get(k, 0)).num(), _Q.of(v.get(n * n + k, 0)).num())
    return Matrix([[entry(i * n + j) for j in range(n)] for i in range(n)])


def _matrix_bracket(a, b, n):
    """a*b - b*a for matrices as in _flat."""
    out, half = {}, n * n

    def times(a, b, sign):
        rows = {}
        for k, y in b.items():
            i = k % half
            rows.setdefault(i // n, []).append((i % n, k >= half, y))
        for k, x in a.items():
            i, imag = k % half, k >= half
            for j, also, y in rows.get(i % n, ()):
                c = QQ._mul(x, y)
                place = i // n * n + j + (half if imag != also else 0)
                if (sign < 0) != (imag and also):
                    c = QQ._neg(c)
                out[place] = QQ._add(out.get(place, 0), c)
    times(a, b, 1)
    times(b, a, -1)
    return {k: x for k, x in out.items() if x}


def commutator(a, b):
    """The commutator of two things: 0 (or 1 in a group) if their order doesn't matter.

    Parameters
    ----------
    a, b : Matrix, RingElement, LadderOperator, Permutation or element of a LieAlgebra
        Two things of the same kind.

    Returns
    -------
    object
        a b - b a for matrices and rings, the bracket in a Lie algebra, and ``a b a**-1 b**-1``
        in a group.

    See Also
    --------
    LieAlgebra : Where the bracket is all there is.

    Examples
    --------
    >>> commutator(Matrix([[0, 1], [0, 0]]), Matrix([[0, 0], [1, 0]]))
    Matrix([[1,  0],
            [0, -1]])
    >>> commutator(Permutation((1, 2)), Permutation((2, 3)))
    (1 3 2)
    """
    if isinstance(a, LieElement):
        return a.bracket(b)
    if hasattr(a, "__sub__"):
        return a * b - b * a
    from .groups import _inverse_of
    return a * b * _inverse_of(a) * _inverse_of(b)


# -- ready-made ones --

def _e(n, *entries):
    rows = [[0] * n for _ in range(n)]
    for i, j, c in entries:
        rows[i][j] = c
    return Matrix(rows)


def _dimension(n, what, least=1):
    n = _whole_number(n, what)
    if n < least:
        raise ValueError(f"{what} needs n >= {least}")
    return n


def _made(matrices, names, kind=None, generators=None):
    L = LieAlgebra.from_matrices(matrices, names, close=False)
    L._generators = generators
    if kind:
        from .root_systems import RootSystem
        L.root_system = RootSystem(kind)
    return L


def gl(n):
    """The Lie algebra gl(n): all n x n matrices.

    Parameters
    ----------
    n : int
        How many rows and columns.

    Returns
    -------
    LieAlgebra
        The Lie algebra, with the bracket A B - B A.

    Raises
    ------
    ValueError
        If n is below 1.

    See Also
    --------
    sl : Only trace 0.

    Examples
    --------
    >>> gl(2).dimension
    4
    >>> gl(2).center()
    <1-dimensional part of <Lie algebra of dimension 4>: e11 + e22>
    """
    n = _dimension(n, "gl")
    places = [(i, j) for i in range(n) for j in range(n)]
    return _made([_e(n, (i, j, 1)) for i, j in places], [f"e{i + 1}{j + 1}" for i, j in places])


def sl(n):
    """The Lie algebra sl(n): the n x n matrices with trace 0.

    Parameters
    ----------
    n : int
        How many rows and columns.

    Returns
    -------
    LieAlgebra
        The Lie algebra. sl(2) has the basis e, f, h with [e, f] = h, [h, e] = 2e and [h, f] =
        -2f.

    Raises
    ------
    ValueError
        If n is below 2.

    See Also
    --------
    su : Another form of the same Lie algebra.
    special_linear_group : A group for a finite field.

    Examples
    --------
    >>> e, f, h = sl(2).basis()
    >>> e.bracket(f)
    h
    >>> h.bracket(e)
    2*e
    """
    n = _dimension(n, "sl", 2)
    if n == 2:
        return _made([_e(2, (0, 1, 1)), _e(2, (1, 0, 1)), _e(2, (0, 0, 1), (1, 1, -1))],
                     ["e", "f", "h"], "A1", [(0, 1)])
    places = [(i, j) for i in range(n) for j in range(n) if i != j]
    return _made([_e(n, (i, j, 1)) for i, j in places]
                 + [_e(n, (i, i, 1), (i + 1, i + 1, -1)) for i in range(n - 1)],
                 [f"e{i + 1}{j + 1}" for i, j in places] + [f"h{i + 1}" for i in range(n - 1)],
                 f"A{n - 1}", [(places.index((i, i + 1)), places.index((i + 1, i))) for i in range(n - 1)])


def so(n):
    """The Lie algebra so(n): the antisymmetric n x n matrices.

    Parameters
    ----------
    n : int
        How many rows and columns.

    Returns
    -------
    LieAlgebra
        The Lie algebra of the rotations. For so(3) the bracket is the cross product.

    Raises
    ------
    ValueError
        If n is below 2.

    See Also
    --------
    sl, sp : Other families.

    Examples
    --------
    >>> x, y, z = so(3).basis()
    >>> x.bracket(y) == z
    True
    """
    n = _dimension(n, "so", 2)
    if n == 3:
        return _made([_e(3, (2, 1, 1), (1, 2, -1)), _e(3, (0, 2, 1), (2, 0, -1)),
                      _e(3, (1, 0, 1), (0, 1, -1))], ["x", "y", "z"])
    places = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return _made([_e(n, (i, j, 1), (j, i, -1)) for i, j in places],
                 [f"r{i + 1}{j + 1}" for i, j in places])


def sp(n):
    """The Lie algebra sp(n) of the symplectic group.

    Parameters
    ----------
    n : int
        How many rows and columns, an even number. Some books write sp(n/2).

    Returns
    -------
    LieAlgebra
        The n x n matrices A with J A = -A^T J, where J has the blocks 0, 1, -1 and 0.

    Raises
    ------
    ValueError
        If n is odd or below 2.

    See Also
    --------
    sl, so : Other families.

    Examples
    --------
    >>> sp(4)
    <Lie algebra C2 of dimension 10>
    """
    n = _dimension(n, "sp", 2)
    if n % 2:
        raise ValueError("sp needs an even n")
    m = n // 2
    matrices, names = [], []
    for i in range(m):
        for j in range(m):
            matrices.append(_e(n, (i, j, 1), (m + j, m + i, -1)))
            names.append(f"a{i + 1}{j + 1}")
    for i in range(m):
        for j in range(i, m):
            for shift, letter in ((0, "b"), (m, "c")):
                r, s = (i, m + j) if letter == "b" else (m + i, j)
                r2, s2 = (j, m + i) if letter == "b" else (m + j, i)
                matrices.append(_e(n, (r, s, 1), (r2, s2, 1)))
                names.append(f"{letter}{i + 1}{j + 1}")
    generators = [(i * m + i + 1, (i + 1) * m + i) for i in range(m - 1)] + [(len(matrices) - 2, len(matrices) - 1)]
    return _made(matrices, names, f"C{m}" if m > 1 else "A1", generators)


def su(n):
    """The Lie algebra su(n) of the unitary matrices with determinant 1.

    Parameters
    ----------
    n : int
        How many rows and columns.

    Returns
    -------
    LieAlgebra
        The complex n x n matrices A with trace 0 whose conjugate transpose is -A. It is a Lie
        algebra over the real numbers.

    Raises
    ------
    ValueError
        If n is below 2.

    See Also
    --------
    sl : Another form of the same Lie algebra.

    Examples
    --------
    >>> su(3).dimension
    8
    >>> su(2).killing_form()
    Matrix([[-8,  0,  0],
            [ 0, -8,  0],
            [ 0,  0, -8]])
    """
    n = _dimension(n, "su", 2)
    i_ = Num(0, 1)
    matrices, names = [], []
    for a in range(n):
        for b in range(a + 1, n):
            matrices += [_e(n, (a, b, 1), (b, a, -1)), _e(n, (a, b, i_), (b, a, i_))]
            names += [f"u{a + 1}{b + 1}", f"v{a + 1}{b + 1}"]
    for a in range(n - 1):
        matrices.append(_e(n, (a, a, i_), (a + 1, a + 1, -i_)))
        names.append(f"w{a + 1}")
    return _made(matrices, names)


def heisenberg_algebra(n=1):
    """The Heisenberg algebra, as for position and momentum in quantum mechanics.

    Parameters
    ----------
    n : int, optional
        How many pairs p and q there are.

    Returns
    -------
    LieAlgebra
        A Lie algebra of dimension 2n + 1 with [p_i, q_i] = z. All other brackets are 0.

    Raises
    ------
    ValueError
        If n is below 1.

    See Also
    --------
    heisenberg_group : A group like it.

    Examples
    --------
    >>> L = heisenberg_algebra()
    >>> p, q, z = L.basis()
    >>> p.bracket(q)
    z
    >>> L.is_nilpotent()
    True
    """
    n = _dimension(n, "heisenberg_algebra")
    names = [f"p{i + 1}" for i in range(n)] + [f"q{i + 1}" for i in range(n)] + ["z"]
    if n == 1:
        names = ["p", "q", "z"]
    return LieAlgebra(2 * n + 1, {(i, n + i): {2 * n: 1} for i in range(n)}, names, _check=False)


def upper_triangular_algebra(n, strict=False):
    """The Lie algebra of the upper triangular n x n matrices.

    Parameters
    ----------
    n : int
        How many rows and columns.
    strict : bool, optional
        If True, only those with 0 on the diagonal.

    Returns
    -------
    LieAlgebra
        A solvable Lie algebra, or a nilpotent one if strict is True.

    Raises
    ------
    ValueError
        If n is below 1, or below 2 with strict=True.

    See Also
    --------
    gl : All matrices.

    Examples
    --------
    >>> upper_triangular_algebra(3).is_solvable()
    True
    >>> upper_triangular_algebra(3).is_nilpotent()
    False
    >>> upper_triangular_algebra(3, strict=True).is_nilpotent()
    True
    """
    n = _dimension(n, "upper_triangular_algebra", 2 if strict else 1)
    places = [(i, j) for i in range(n) for j in range(i + int(strict), n)]
    return _made([_e(n, (i, j, 1)) for i, j in places], [f"e{i + 1}{j + 1}" for i, j in places])


def simple_lie_algebra(name):
    """A simple Lie algebra by its name.

    Parameters
    ----------
    name : str
        "A1", "A2", ..., "B2", ..., "C2", ..., "D4", ..., "E6", "E7", "E8", "F4" or "G2".

    Returns
    -------
    LieAlgebra
        The Lie algebra in a Chevalley basis: h1, h2, ..., and an e and an f for each positive
        root. The digits after e say how often each simple root is in it. .root_system is its
        RootSystem.

    Raises
    ------
    ValueError
        If there is no such Lie algebra.

    See Also
    --------
    RootSystem : The roots and the representations.
    sl, so, sp : The same ones as matrices.

    Examples
    --------
    >>> L = simple_lie_algebra("G2")
    >>> L.dimension
    14
    >>> L.rank()
    2
    """
    from .root_systems import RootSystem
    R = name if isinstance(name, RootSystem) else RootSystem(name)
    L = _simply_laced(R) if R.is_simply_laced() else _folded(R)
    L.root_system = R
    up = R.positive_roots()
    places = [R.rank + up.index(r) for r in R.simple_roots()]
    L._generators = [(k, k + len(up)) for k in places]
    return L


def _root_names(R):
    up = ["".join(map(str, r)) if max(r) < 10 else "_" + "_".join(map(str, r))
          for r in R.positive_roots()]
    return [f"h{i + 1}" for i in range(R.rank)] + ["e" + s for s in up] + ["f" + s for s in up]


def _simply_laced(R):
    """[e_a, e_b] = (-1)**B(a, b) * e_(a+b), where B is a bilinear form with
    B(a, b) + B(b, a) = (a, b) and B(a, a) = (a, a)/2 modulo 2."""
    n, A, roots = R.rank, R._cartan, R.roots()
    places = {r: n + i for i, r in enumerate(roots)}
    half = len(roots) // 2
    B = [[1 if i == j else A[i][j] % 2 if i < j else 0 for j in range(n)] for i in range(n)]

    def sign(a, b):
        odd = sum(x * B[i][j] * y for i, x in enumerate(a) if x for j, y in enumerate(b) if y)
        return -1 if odd % 2 else 1

    def turn(k):                                     # so that [e, f] = h and not -h
        return 1 if k < half else -1
    brackets = {}
    for k, r in enumerate(roots):
        for j in range(n):
            c = R._pairing(r, j)
            if c:
                brackets[j, n + k] = {n + k: c}
        for m in range(k + 1, len(roots)):
            s = roots[m]
            total = tuple([x + y for x, y in zip(r, s)])
            if total in places:
                at = places[total]
                brackets[n + k, n + m] = {
                    at: sign(r, s) * turn(k) * turn(m) * turn(at - n)}
            elif not any(total):
                brackets[n + k, n + m] = {j: x for j, x in enumerate(r) if x}
    return LieAlgebra(n + len(roots), brackets, _root_names(R), _check=False)


def _folded(R):
    """B, C, F4 and G2 are inside D, A, E6 and D4: generated by the sums of the
    e_i, and of the f_i, that a symmetry of the bigger Dynkin diagram exchanges."""
    from .root_systems import RootSystem
    n = R.rank
    if R.letter == "B":
        big, parts = f"D{n + 1}", [[i] for i in range(n - 1)] + [[n - 1, n]]
    elif R.letter == "C":
        big, parts = f"A{2 * n - 1}", [[i, 2 * n - 2 - i] for i in range(n - 1)] + [[n - 1]]
    elif R.letter == "F":
        big, parts = "E6", [[1], [3], [2, 4], [0, 5]]
    else:
        big, parts = "D4", [[0, 2, 3], [1]]
    S = RootSystem(big)
    L, up, all_up = _simply_laced(S), R.positive_roots(), S.positive_roots()
    e_at = {r: S.rank + i for i, r in enumerate(all_up)}
    f_at = {r: S.rank + len(all_up) + i for i, r in enumerate(all_up)}
    simple = S.simple_roots()
    h = [{i: 1 for i in part} for part in parts]
    e = {r: {e_at[simple[i]]: 1 for i in part} for r, part in zip(R.simple_roots(), parts)}
    f = {r: {f_at[simple[i]]: 1 for i in part} for r, part in zip(R.simple_roots(), parts)}
    known = set(up)
    for r in up:                                     # higher ones from lower ones
        if r in e:
            continue
        for j in range(n):
            low = r[:j] + (r[j] - 1,) + r[j + 1:]
            if low in known:
                break
        k, down = 1, low                             # Chevalley's [e_a, e_b] = +-(p + 1) e_(a+b)
        while True:
            down = down[:j] + (down[j] - 1,) + down[j + 1:]
            if down not in known:
                break
            k += 1
        step = R.simple_roots()[j]
        e[r] = {i: x // k for i, x in L._bracket(e[step], e[low]).items()}
        f[r] = {i: x // k for i, x in L._bracket(f[low], f[step]).items()}
    basis = h + [e[r] for r in up] + [f[r] for r in up]
    # coordinates: each of them has a place that no other has
    mine = [next(i for i in v if sum(1 for w in basis if i in w) == 1) for v in basis]
    brackets = {}
    for a in range(len(basis)):
        for b in range(a + 1, len(basis)):
            v = L._bracket(basis[a], basis[b])
            if v:
                out = {}
                for k, i in enumerate(mine):
                    if i in v:
                        out[k] = QQ._divide(v[i], basis[k][i])
                brackets[a, b] = out
    return LieAlgebra(len(basis), brackets, _root_names(R), _check=False)
