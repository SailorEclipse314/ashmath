"""Row reduction, rank and the four subspaces of a matrix."""

from functools import wraps

from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import Vector
from ..core.matrix import Matrix, _all_nums, _dot, _native, _with_sums

__all__ = ["rref", "rank", "nullity", "null_space", "column_space", "row_space",
           "left_null_space"]


# ---------------------------------------------------------------------------
# Linear algebra
#
# Rank, spans and bases need to decide when a number "is zero". With exact
# inputs (whole numbers, short decimals) the arithmetic is exact and there's
# no doubt; with inputs like 1/3 that were rounded, anything below
# 10**-(precision - 10) times the size of the matrix counts as zero. Work is
# done with extra digits and rounded back at the end.
# ---------------------------------------------------------------------------

def _guarded(extra=20):
    """Decorator: run with extra working digits, round results back."""
    def wrap(fn):
        @wraps(fn)
        def inner(*args, **kwargs):
            old = Num.precision
            Num.precision = old + extra
            try:
                result = fn(*args, **kwargs)
            finally:
                Num.precision = old
            return _round_all(result)
        return inner
    return wrap


def _round_all(x):
    """Round numbers inside results to the current precision; tiny parts
    next to the whole become 0."""
    from .subspaces import Subspace
    if isinstance(x, Num):
        return x + 0
    if isinstance(x, Vector):
        size = max([abs(c) for c in x] + [Num(0)])
        tiny = _tiny(size)
        return Vector([_clean(c, size, tiny) for c in x])
    if isinstance(x, Matrix):
        size = max([abs(c) for r in x.entries for c in r] + [Num(0)])
        tiny = _tiny(size)
        return Matrix([[_clean(c, size, tiny) for c in r] for r in x.entries])
    if isinstance(x, tuple):
        return tuple(_round_all(v) for v in x)
    if isinstance(x, list):
        return [_round_all(v) for v in x]
    if isinstance(x, Subspace):
        return Subspace(_round_all(x.basis), x.n, _ready=True)
    return x


def _tiny(size):
    return size * Num(10) ** -(Num.precision - 3)


def _clean(c, size, tiny=None):
    if not isinstance(c, Num) or not c:
        return c
    if size and abs(c) <= (_tiny(size) if tiny is None else tiny):
        return Num(0)
    return _round_to(c, size or abs(c), Num.precision)


def _tolerance(scale):
    return (scale or Num(1)) * Num(10) ** -(Num.precision - 30)


def _tolerance_for(A):
    """The tolerance for _rref_raw: larger than usual if A has only 15 digits."""
    if not A.is_fast:
        return None
    return max([abs(v) for r in A.entries for v in r] + [Num(0)]) * Num(10) ** -12


def _as_matrix(A):
    if isinstance(A, Matrix):
        return A
    if isinstance(A, (list, tuple)) and A and isinstance(A[0], Vector):
        return Matrix.from_columns(*A)
    return Matrix(A)


def _vectors(vectors):
    """A list of Vectors from vectors, a list of them, or a Matrix's columns."""
    if len(vectors) == 1 and isinstance(vectors[0], Matrix):
        A = vectors[0]
        return [A.column(j) for j in range(A.shape[1])]
    if len(vectors) == 1 and isinstance(vectors[0], (list, tuple)) and vectors[0] \
            and isinstance(vectors[0][0], (Vector, list, tuple)):
        vectors = vectors[0]
    out = [v if isinstance(v, Vector) else Vector(v) for v in vectors]
    if out and any(len(v) != len(out[0]) for v in out):
        raise ValueError("all the vectors need the same number of parts")
    return out


def _rref_raw(rows, tol=None):
    """Row reduce a list of lists in place; returns pivot columns."""
    scale = max([abs(v) for r in rows for v in r] + [Num(0)])
    tol = _tolerance(scale) if tol is None else tol
    if not _all_nums(rows):
        rows[:], pivots = _reduced_by_steps(rows, tol)
    elif _native:
        rows[:], pivots = _native.matrix_reduce(rows, Num(tol))
    else:
        rows[:], pivots = _with_sums(_reduced_by_sums, _reduced_by_steps, rows, tol)
    return pivots


def _reduced_by_sums(rows, tol):
    """Columns from the left, each with sums of products like in an LU factorization, and then rows from below."""
    m, n = len(rows), len(rows[0]) if rows else 0
    rows, left = [list(r) for r in rows], [[] for _ in rows]
    pivots = []
    for c in range(n):
        r = len(pivots)
        if r == m:
            break
        above = [rows[t][c] for t in range(r)]
        if r:
            for i in range(r, m):
                rows[i][c] = _dot(rows[i][c], left[i], above, True)
        p = max(range(r, m), key=lambda i: abs(rows[i][c]))
        if abs(rows[p][c]) <= tol:
            for i in range(r, m):
                rows[i][c] = Num(0)
            continue
        rows[r], rows[p] = rows[p], rows[r]
        left[r], left[p] = left[p], left[r]
        if r:
            for j in range(c + 1, n):
                rows[r][j] = _dot(rows[r][j], left[r], [rows[t][j] for t in range(r)], True)
        for i in range(r + 1, m):
            left[i].append(rows[i][c] / rows[r][c] if rows[i][c] else Num(0))
            rows[i][c] = Num(0)
        pivots.append(c)
    rank = len(pivots)
    rows[rank:] = [[Num(0)] * n for _ in range(rank, m)]
    for j in range(n):
        if j in pivots:
            continue
        for r in range(rank - 1, -1, -1):
            if r + 1 < rank:
                after = range(r + 1, rank)
                rows[r][j] = _dot(rows[r][j], [rows[r][pivots[s]] for s in after], [rows[s][j] for s in after], True)
            rows[r][j] = rows[r][j] / rows[r][pivots[r]]
    for r in range(rank):
        for s in range(r, rank):
            rows[r][pivots[s]] = Num(int(r == s))
    return [[Num(0) if abs(v) <= tol else v for v in row] for row in rows], pivots


def _reduced_by_steps(rows, tol):
    rows = list(rows)
    m, n = len(rows), len(rows[0]) if rows else 0
    pivots = []
    r = 0
    for c in range(n):
        if r == m:
            break
        p = max(range(r, m), key=lambda i: abs(rows[i][c]))
        if abs(rows[p][c]) <= tol:
            for i in range(r, m):
                rows[i][c] = Num(0)
            continue
        rows[r], rows[p] = rows[p], rows[r]
        pivot = rows[r][c]
        rows[r] = [v / pivot for v in rows[r]]
        for i in range(m):
            if i != r and rows[i][c]:
                f = rows[i][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        pivots.append(c)
        r += 1
    return [[Num(0) if abs(v) <= tol else v for v in row] for row in rows], pivots


@_guarded()
def rref(A):
    """The reduced row echelon form of a matrix, by row operations.

    Parameters
    ----------
    A : Matrix or list
        The matrix.

    Returns
    -------
    (Matrix, list)
        The reduced matrix, and the list of its pivot columns, counted from 0.

    See Also
    --------
    rank : How many pivots there are.
    solve : Solves a system of equations.
    null_space : Everything A sends to 0.

    Notes
    -----
    Every pivot is 1 and is the only entry in its column that isn't 0. Rows of zeros are at the
    bottom.

    To solve A x = b by hand, put b beside A as an extra column and reduce that. If the extra column
    has a pivot, there is no solution.

    Examples
    --------
    >>> R, pivots = rref(Matrix([[1, 2, 3], [2, 4, 7]]))
    >>> R
    Matrix([[1, 2, 0],
            [0, 0, 1]])
    >>> pivots
    [0, 2]
    """
    A = _as_matrix(A)
    rows = [list(r) for r in A.entries]
    pivots = _rref_raw(rows, _tolerance_for(A))
    return Matrix(rows), pivots


def rank(A):
    """The rank of a matrix: how many of its rows are independent.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    int
        The rank. It is the same for rows and for columns.

    See Also
    --------
    nullity : The number of columns minus the rank.
    column_space : A subspace whose dimension is the rank.
    dimension : The same for a list of vectors.

    Examples
    --------
    >>> rank(Matrix([[1, 2], [2, 4]]))
    1
    >>> rank(Matrix([[1, 2], [3, 4]]))
    2
    """
    return len(rref(A)[1])


def nullity(A):
    """The dimension of the null space of a matrix.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    int
        The number of columns minus the rank.

    See Also
    --------
    null_space : The space itself.
    rank : The number of independent rows.

    Examples
    --------
    >>> nullity(Matrix([[1, 2, 3], [2, 4, 6]]))
    2
    """
    return _as_matrix(A).shape[1] - rank(A)


def _null_basis(A, tol=None):
    rows = [list(r) for r in A.entries]
    pivots = _rref_raw(rows, _tolerance_for(A) if tol is None else tol)
    n = A.shape[1]
    free = [j for j in range(n) if j not in pivots]
    out = []
    for f in free:
        v = [Num(0)] * n
        v[f] = Num(1)
        for i, p in enumerate(pivots):
            v[p] = -rows[i][f]
        out.append(Vector(v))
    return out


@_guarded()
def null_space(A):
    """The null space (kernel) of a matrix: every x with A x = 0.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    Subspace
        The null space. Its basis is in .basis.

    See Also
    --------
    left_null_space : Every y with y A = 0.
    nullity : Its dimension.
    solve : One solution of A x = b. Add the null space to get them all.

    Examples
    --------
    >>> N = null_space(Matrix([[1, 2, 3], [2, 4, 6]]))
    >>> N
    <2-dimensional subspace of 3-space, spanned by Vector(-2, 1, 0), Vector(-3, 0, 1)>
    >>> N.dim
    2
    """
    from .subspaces import Subspace
    A = _as_matrix(A)
    return Subspace(_null_basis(A), A.shape[1], _ready=True)


@_guarded()
def column_space(A):
    """The column space (image) of a matrix: everything A x can be.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    Subspace
        The span of the columns. Its basis is made of columns of A.

    See Also
    --------
    row_space : The span of the rows.
    rank : Its dimension.

    Examples
    --------
    >>> column_space(Matrix([[1, 2], [2, 4], [0, 1]]))
    <2-dimensional subspace of 3-space, spanned by Vector(1, 2, 0), Vector(2, 4, 1)>

    A x = b has a solution when b is in the column space:

    >>> Vector(1, 2, 5) in column_space(Matrix([[1, 2], [2, 4], [0, 1]]))
    True
    """
    from .subspaces import Subspace
    A = _as_matrix(A)
    rows = [list(r) for r in A.entries]
    pivots = _rref_raw(rows, _tolerance_for(A))
    return Subspace([A.column(j) for j in pivots], A.shape[0], _ready=True)


@_guarded()
def row_space(A):
    """The row space of a matrix: the span of its rows.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    Subspace
        The span of the rows.

    See Also
    --------
    column_space : The span of the columns.
    null_space : Everything perpendicular to the row space, if A is real.

    Examples
    --------
    >>> row_space(Matrix([[1, 2, 3], [2, 4, 6]]))
    <1-dimensional subspace of 3-space, spanned by Vector(1, 2, 3)>
    """
    from .subspaces import Subspace
    A = _as_matrix(A)
    rows = [list(r) for r in A.entries]
    pivots = _rref_raw(rows, _tolerance_for(A))
    return Subspace([Vector(rows[i]) for i in range(len(pivots))], A.shape[1], _ready=True)


@_guarded()
def left_null_space(A):
    """The left null space of a matrix: every y with y A = 0.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    Subspace
        The null space of the transpose of A.

    See Also
    --------
    null_space : Every x with A x = 0.

    Examples
    --------
    >>> left_null_space(Matrix([[1, 2], [2, 4], [0, 1]]))
    <1-dimensional subspace of 3-space, spanned by Vector(-2, 1, 0)>
    """
    from .subspaces import Subspace
    A = _as_matrix(A)
    return Subspace(_null_basis(A.T), A.shape[0], _ready=True)
