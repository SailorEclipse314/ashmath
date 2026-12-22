"""Spans, bases and coordinates."""

from ..core.num import Num
from ..core.vector import Vector
from ..core.matrix import Matrix, solve
from .row_reduction import null_space, _guarded, _rref_raw, _vectors

__all__ = ["Subspace", "span", "basis", "dimension", "is_independent", "linear_combination",
           "coordinates", "change_of_basis"]


class Subspace:
    """A subspace: the span of some vectors.

        S = span(Vector(1, 0, 1), Vector(0, 1, 1), Vector(1, 1, 2))
        S.dim                    # 2
        S.basis                  # an independent list of vectors
        Vector(2, 3, 5) in S     # True
        S.coordinates(v)         # v in terms of S.basis
        S.project(v)             # the closest vector in S
        S.complement()           # the orthogonal complement
        S + T, S & T             # sum and intersection
        S == T                   # the same subspace?
    """

    def __init__(self, vectors, n=None, _ready=False):
        vectors = _vectors(vectors) if not _ready else list(vectors)
        if n is None:
            if not vectors:
                raise ValueError("an empty span needs its dimension n")
            n = len(vectors[0])
        self.n = n
        if _ready:
            self.basis = vectors
        else:
            old = Num.precision
            Num.precision = old + 20
            try:
                self.basis = _independent_subset(vectors)
            finally:
                Num.precision = old

    @property
    def dim(self):
        return len(self.basis)

    def __len__(self):
        return self.dim

    def __iter__(self):
        return iter(self.basis)

    def __repr__(self):
        if not self.basis:
            return f"<the zero subspace of {self.n}-space>"
        return (f"<{self.dim}-dimensional subspace of {self.n}-space, spanned by "
                f"{', '.join(map(str, self.basis))}>")

    def matrix(self):
        """The basis vectors as the columns of a matrix."""
        return Matrix.from_columns(*self.basis) if self.basis else Matrix.zeros(self.n, 1)

    def __contains__(self, v):
        v = v if isinstance(v, Vector) else Vector(v)
        return linear_combination(v, self.basis) is not None if self.basis else not any(v)

    def coordinates(self, v):
        """The coefficients that make v out of the basis (an error if v isn't in it)."""
        c = linear_combination(v, self.basis)
        if c is None:
            raise ValueError(f"{v} isn't in this subspace")
        return c

    def orthonormal_basis(self):
        from .orthogonality import gram_schmidt
        return gram_schmidt(self.basis)

    def project(self, v):
        """The orthogonal projection of v onto the subspace."""
        from .orthogonality import project
        return project(v, self)

    def complement(self):
        """The orthogonal complement: everything perpendicular to the subspace."""
        from .orthogonality import orthogonal_complement
        return orthogonal_complement(self)

    def __add__(self, other):
        return Subspace(self.basis + other.basis, self.n) if (self.basis or other.basis) \
            else Subspace([], self.n, _ready=True)

    def __and__(self, other):
        """The intersection."""
        if not self.basis or not other.basis:
            return Subspace([], self.n, _ready=True)
        M = Matrix.from_columns(*(self.basis + [-v for v in other.basis]))
        coefficient_sets = null_space(M).basis
        vectors = []
        for c in coefficient_sets:
            v = self.basis[0] * c[0]
            for b, k in zip(self.basis[1:], c.parts[1:len(self.basis)]):
                v = v + b * k
            vectors.append(v)
        return Subspace(vectors, self.n) if vectors else Subspace([], self.n, _ready=True)

    def __eq__(self, other):
        if not isinstance(other, Subspace):
            return NotImplemented
        return self.n == other.n and self.dim == other.dim and all(v in other for v in self.basis)

    __hash__ = None


def span(*vectors):
    """The span of some vectors (or of a matrix's columns), as a Subspace."""
    return Subspace(_vectors(vectors))


def _independent_subset(vectors):
    if not vectors:
        return []
    M = Matrix.from_columns(*vectors)
    rows = [list(r) for r in M.entries]
    pivots = _rref_raw(rows)
    return [vectors[j] for j in pivots]


def basis(*vectors):
    """An independent subset of the vectors with the same span."""
    return span(*vectors).basis


def dimension(*vectors):
    """The dimension of the span of the vectors."""
    return span(*vectors).dim


def is_independent(*vectors):
    """Are the vectors linearly independent?"""
    vs = _vectors(vectors)
    return len(_independent_subset(vs)) == len(vs)


@_guarded()
def linear_combination(v, vectors):
    """Coefficients c with c[0]*vectors[0] + c[1]*vectors[1] + ... = v,
    or None if there aren't any. (If there are many, one is returned.)

        linear_combination(Vector(3, 5), [Vector(1, 1), Vector(1, 2)])   # [1, 2]
    """
    v = v if isinstance(v, Vector) else Vector(v)
    vectors = _vectors([vectors]) if vectors and not isinstance(vectors, Vector) else []
    if not vectors:
        return None if any(v) else []
    k = len(vectors)
    rows = [[w[i] for w in vectors] + [v[i]] for i in range(len(v))]
    pivots = _rref_raw(rows)
    if k in pivots:
        return None                        # inconsistent: v isn't in the span
    c = [Num(0)] * k
    for i, p in enumerate(pivots):
        c[p] = rows[i][k]
    return c


def coordinates(v, basis_vectors):
    """The coordinates of v in a basis."""
    c = linear_combination(v, basis_vectors)
    if c is None:
        raise ValueError(f"{v} isn't in the span of that basis")
    return Vector(c)


def change_of_basis(from_basis, to_basis):
    """The matrix that turns coordinates in from_basis into coordinates in to_basis."""
    B1 = Matrix.from_columns(*_vectors([from_basis]))
    B2 = Matrix.from_columns(*_vectors([to_basis]))
    return solve(B2, B1)
