"""Spans, bases and coordinates."""

from ..core.num import Num
from ..core.vector import Vector
from ..core.matrix import Matrix, solve
from .row_reduction import null_space, _guarded, _rref_raw, _vectors

__all__ = ["Subspace", "span", "basis", "dimension", "is_independent", "linear_combination",
           "coordinates", "change_of_basis"]


class Subspace:
    """A subspace: the span of some vectors.

    Parameters
    ----------
    vectors : list of Vector
        The vectors. They don't have to be independent.
    n : int, optional
        How many parts each vector has. You only need it if there are no vectors.

    Raises
    ------
    ValueError
        If the vectors don't all have the same number of parts, or there are none and you don't
        give n.

    See Also
    --------
    span : The usual way to make one.
    null_space, column_space, row_space : Subspaces that belong to a matrix.
    gram_schmidt : An orthonormal basis.

    Notes
    -----
    .basis is the list of basis vectors, .dim is how many there are, and .n is how many parts each
    vector has.

    ``v in S`` says if v is in the subspace. ``S + T`` is everything you get by adding a vector of S
    and one of T, ``S & T`` is the intersection, and ``S == T`` says if they are the same subspace,
    even with different bases.

    Examples
    --------
    >>> S = span(Vector(1, 0, 1), Vector(0, 1, 1), Vector(1, 1, 2))
    >>> S.dim
    2
    >>> S.basis
    [Vector(1, 0, 1), Vector(0, 1, 1)]
    >>> Vector(2, 3, 5) in S
    True
    >>> S & span(Vector(1, 0, 0), Vector(0, 1, 0))
    <1-dimensional subspace of 3-space, spanned by Vector(-1, 1, 0)>

    Vectors can be complex. This one spans a line that has no real vector but 0:

    >>> L = span(Vector(1, I))
    >>> Vector(I, -1) in L, L.is_real()
    (True, False)
    >>> L.complement()
    <1-dimensional subspace of 2-space, spanned by Vector(i, 1)>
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
        """The dimension: how many vectors the basis has."""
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
        """The list of coefficients that make v out of the basis. A ValueError if v isn't in the subspace."""
        c = linear_combination(v, self.basis)
        if c is None:
            raise ValueError(f"{v} isn't in this subspace")
        return c

    def orthonormal_basis(self):
        """A basis of perpendicular vectors that are all 1 long, as a list."""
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

    def conjugate(self):
        """The subspace of the conjugates of all vectors. It is the same one if there is a basis of real vectors."""
        return Subspace([v.conjugate() for v in self.basis], self.n, _ready=True)

    def is_real(self):
        """Does it have a basis of real vectors? Then it stays the same when you take conjugates."""
        return self == self.conjugate()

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
    """The span of some vectors: everything you can make by scaling and adding them.

    Parameters
    ----------
    *vectors : Vector
        The vectors, one by one or in a list. A Matrix stands for its columns.

    Returns
    -------
    Subspace
        The span.

    Raises
    ------
    ValueError
        If there are no vectors, or they don't all have the same number of parts.

    See Also
    --------
    basis : Only the basis of the span.
    is_independent : Whether none of the vectors is extra.

    Examples
    --------
    >>> span(Vector(1, 2, 3), Vector(2, 4, 6))
    <1-dimensional subspace of 3-space, spanned by Vector(1, 2, 3)>
    >>> span(Vector(1, 1), Vector(1, 2)) == span(Vector(1, 0), Vector(0, 1))
    True
    """
    return Subspace(_vectors(vectors))


def _independent_subset(vectors):
    if not vectors:
        return []
    M = Matrix.from_columns(*vectors)
    rows = [list(r) for r in M.entries]
    pivots = _rref_raw(rows)
    return [vectors[j] for j in pivots]


def basis(*vectors):
    """A basis of the span of some vectors.

    Parameters
    ----------
    *vectors : Vector
        The vectors, one by one or in a list. A Matrix stands for its columns.

    Returns
    -------
    list of Vector
        The first vector that isn't zero, and each one after it that isn't made of the ones
        before.

    Raises
    ------
    ValueError
        If there are no vectors, or they don't all have the same number of parts.

    See Also
    --------
    span : The span itself.
    gram_schmidt : A basis of perpendicular vectors.

    Examples
    --------
    >>> basis(Vector(1, 2), Vector(2, 4), Vector(0, 1))
    [Vector(1, 2), Vector(0, 1)]
    """
    return span(*vectors).basis


def dimension(*vectors):
    """The dimension of the span of some vectors.

    Parameters
    ----------
    *vectors : Vector
        The vectors, one by one or in a list. A Matrix stands for its columns.

    Returns
    -------
    int
        The dimension.

    Raises
    ------
    ValueError
        If there are no vectors, or they don't all have the same number of parts.

    See Also
    --------
    rank : The same for the rows or columns of a matrix.

    Examples
    --------
    >>> dimension(Vector(1, 2, 3), Vector(2, 4, 6), Vector(0, 0, 1))
    2
    """
    return span(*vectors).dim


def is_independent(*vectors):
    """Whether some vectors are linearly independent.

    Parameters
    ----------
    *vectors : Vector
        The vectors, one by one or in a list. A Matrix stands for its columns.

    Returns
    -------
    bool
        True if you can't make any of them out of the others.

    Raises
    ------
    ValueError
        If they don't all have the same number of parts.

    See Also
    --------
    linear_combination : How to make one vector out of others.
    basis : Leaves out the extra ones.

    Examples
    --------
    >>> is_independent(Vector(1, 2), Vector(3, 4))
    True
    >>> is_independent(Vector(1, 2), Vector(2, 4))
    False
    """
    vs = _vectors(vectors)
    return len(_independent_subset(vs)) == len(vs)


@_guarded()
def linear_combination(v, vectors):
    """How to make a vector out of others.

    Parameters
    ----------
    v : Vector
        The vector to make.
    vectors : list of Vector
        The vectors to make it from.

    Returns
    -------
    list or None
        Numbers c with ``c[0]*vectors[0] + c[1]*vectors[1] + ... = v``, or None if there are
        none. If there are many ways, you get one of them.

    See Also
    --------
    coordinates : For a basis, and gives an error instead of None.
    least_squares : Gets as close as possible if there is no exact way.

    Examples
    --------
    >>> linear_combination(Vector(3, 5), [Vector(1, 1), Vector(1, 2)])
    [Num('1'), Num('2')]
    >>> print(linear_combination(Vector(1, 2), [Vector(1, 1)]))
    None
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
    """The coordinates of a vector in a basis.

    Parameters
    ----------
    v : Vector
        The vector.
    basis_vectors : list of Vector
        The basis.

    Returns
    -------
    Vector
        How many of each basis vector it takes to make v.

    Raises
    ------
    ValueError
        If v isn't in the span of the basis.

    See Also
    --------
    change_of_basis : Turns coordinates in one basis into another.

    Examples
    --------
    >>> coordinates(Vector(3, 1), [Vector(1, 1), Vector(1, -1)])
    Vector(2, 1)
    """
    c = linear_combination(v, basis_vectors)
    if c is None:
        raise ValueError(f"{v} isn't in the span of that basis")
    return Vector(c)


def change_of_basis(from_basis, to_basis):
    """The matrix that turns coordinates in one basis into coordinates in another.

    Parameters
    ----------
    from_basis : list of Vector
        The basis the coordinates are in now.
    to_basis : list of Vector
        The basis you want them in.

    Returns
    -------
    Matrix
        Multiply it by the old coordinates to get the new ones.

    Raises
    ------
    ZeroDivisionError
        If the vectors in to_basis aren't independent.

    See Also
    --------
    coordinates : For one vector.

    Examples
    --------
    >>> old = [Vector(1, 0), Vector(0, 1)]
    >>> new = [Vector(1, 1), Vector(1, -1)]
    >>> P = change_of_basis(old, new)
    >>> P
    Matrix([[0.5,  0.5],
            [0.5, -0.5]])
    >>> P @ Vector(3, 1)
    Vector(2, 1)
    """
    B1 = Matrix.from_columns(*_vectors([from_basis]))
    B2 = Matrix.from_columns(*_vectors([to_basis]))
    return solve(B2, B1)
