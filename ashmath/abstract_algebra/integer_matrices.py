"""Matrices of whole numbers: Smith and Hermite normal forms."""

from ..core.matrix import Matrix
from ..core.precision import _whole_number
from .modular import _xgcd

__all__ = ["smith_normal_form", "hermite_normal_form", "abelian_group_from_relations"]


def _whole_rows(A, what):
    rows = A.entries if isinstance(A, Matrix) else A
    rows = [[_whole_number(x, what) for x in r] for r in rows]
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("a matrix needs rows of the same length")
    return rows


def _one(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def _combine(rows, i, j, a, b, c, d):
    """Row i becomes a*row i + b*row j, and row j becomes c*row i + d*row j."""
    x, y = rows[i], rows[j]
    rows[i] = [a * p + b * q for p, q in zip(x, y)]
    rows[j] = [c * p + d * q for p, q in zip(x, y)]


def _clear(rows, k, c, others):
    """Make column c zero in all these other rows of the lists of rows, with
    the pivot in row k."""
    A = rows[0]
    for i in others:
        if A[i][c]:
            x, y = A[k][c], A[i][c]
            if x and y % x == 0:
                step = 1, 0, -(y // x), 1
            else:
                g, s, t = _xgcd(x, y)
                step = s, t, -(y // g), x // g
            for M in rows:
                _combine(M, k, i, *step)


def smith_normal_form(A, transform=False):
    """The Smith normal form of a matrix of whole numbers.

    Parameters
    ----------
    A : Matrix or list
        The matrix, of any shape.
    transform : bool, optional
        If True, you also get U and V with D = U A V.

    Returns
    -------
    Matrix or (Matrix, Matrix, Matrix)
        D, which is diagonal, and where each number divides the next. With transform, (D, U, V).
        U and V have determinant 1 or -1.

    Raises
    ------
    ValueError
        If the entries aren't whole numbers, or the rows differ in length.

    See Also
    --------
    hermite_normal_form : Only changes rows.
    abelian_group_from_relations : What it is used for.

    Examples
    --------
    >>> smith_normal_form([[2, 4, 4], [-6, 6, 12], [10, 4, 16]])
    Matrix([[2, 0,   0],
            [0, 2,   0],
            [0, 0, 156]])
    """
    D = _whole_rows(A, "smith_normal_form")
    m, n = len(D), len(D[0])
    U, V = (_one(m), _one(n)) if transform else ([[]] * m, [[]] * n)   # V sideways
    k = 0
    while k < min(m, n):
        # the smallest entry that is left goes to the corner
        best = min(((abs(D[i][j]), i, j) for i in range(k, m) for j in range(k, n)
                    if D[i][j]), default=None)
        if best is None:
            break
        _, i, j = best
        for M in (D, U):
            M[k], M[i] = M[i], M[k]
        for r in D:
            r[k], r[j] = r[j], r[k]
        V[k], V[j] = V[j], V[k]
        while True:
            _clear([D, U], k, k, range(k + 1, m))
            T = [list(c) for c in zip(*D)]
            _clear([T, V], k, k, range(k + 1, n))
            D = [list(r) for r in zip(*T)]
            if any(D[i][k] for i in range(k + 1, m)):
                continue
            # it must divide everything that is left
            d = D[k][k]
            bad = next((i for i in range(k + 1, m) if any(x % d for x in D[i][k + 1:])), None)
            if bad is None:
                break
            for M in (D, U):
                M[k] = [x + y for x, y in zip(M[k], M[bad])]
        if D[k][k] < 0:
            for M in (D, U):
                M[k] = [-x for x in M[k]]
        k += 1
    if transform:
        return Matrix(D), Matrix(U), Matrix([list(r) for r in zip(*V)])
    return Matrix(D)


def hermite_normal_form(A, transform=False):
    """The Hermite normal form: row reduction with only whole numbers.

    Parameters
    ----------
    A : Matrix or list
        A matrix of whole numbers, of any shape.
    transform : bool, optional
        If True, you also get U with H = U A.

    Returns
    -------
    Matrix or (Matrix, Matrix)
        H, in echelon form. Its pivots are positive, and the numbers above a pivot are from 0 up
        to less than it. With transform, (H, U). U has determinant 1 or -1.

    Raises
    ------
    ValueError
        If the entries aren't whole numbers, or the rows differ in length.

    See Also
    --------
    rref : With fractions.
    smith_normal_form : Changes columns too.

    Examples
    --------
    >>> hermite_normal_form([[2, 4], [3, 5]])
    Matrix([[1, 1],
            [0, 2]])
    """
    H = _whole_rows(A, "hermite_normal_form")
    m, n = len(H), len(H[0])
    U = _one(m) if transform else [[]] * m
    k = 0
    for c in range(n):
        if k == m:
            break
        i = min((i for i in range(k, m) if H[i][c]), key=lambda i: abs(H[i][c]), default=None)
        if i is None:
            continue
        for M in (H, U):
            M[k], M[i] = M[i], M[k]
        _clear([H, U], k, c, range(k + 1, m))
        if H[k][c] < 0:
            for M in (H, U):
                M[k] = [-x for x in M[k]]
        for i in range(k):
            q = H[i][c] // H[k][c]
            for M in (H, U):
                M[i] = [x - q * y for x, y in zip(M[i], M[k])]
        k += 1
    return (Matrix(H), Matrix(U)) if transform else Matrix(H)


def abelian_group_from_relations(relations):
    """Which abelian group some relations give.

    Parameters
    ----------
    relations : list
        A row for each relation. It says that this combination of the generators is 0.

    Returns
    -------
    (int, list of int)
        (r, [n1, n2, ...]) for ``ZZ**r`` times cyclic groups of orders n1, n2, ..., where each
        divides the next.

    Raises
    ------
    ValueError
        If the entries aren't whole numbers, or the rows differ in length.

    See Also
    --------
    smith_normal_form : How it is worked out.
    abelian_group : Makes such a group if it is finite.
    presented_group : For groups that aren't abelian.

    Examples
    --------
    >>> abelian_group_from_relations([[2, 0], [0, 6]])
    (0, [2, 6])
    >>> abelian_group_from_relations([[2, 4, 4], [0, 6, 0]])
    (1, [2, 6])
    """
    D = smith_normal_form(relations)
    m, n = D.shape
    diagonal = [int(D[i, i]) for i in range(min(m, n))]
    return n - sum(1 for d in diagonal if d), [d for d in diagonal if d > 1]
