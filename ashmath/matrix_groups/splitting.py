"""Ways to write a matrix as a product of simpler ones, each from a smaller group."""

from ..core.matrix import inverse, Matrix, _square
from ..core.num import Num
from ..linear_algebra.decompositions import qr
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.row_reduction import _guarded

__all__ = ["iwasawa_decomposition", "bruhat_decomposition", "cayley_rotation"]


def _invertible(A, name):
    A = _matrix_of(A)
    _square(A, name)
    if not A.is_invertible():
        raise ValueError(f"{name} needs a matrix with an inverse")
    return A


def _phased_qr(A):
    """Q and R with A = Q R where the diagonal of R is positive."""
    Q, R = qr(A)
    turns = [R[i, i] / abs(R[i, i]) for i in range(A.shape[0])]
    return (Matrix([[c * t for c, t in zip(row, turns)] for row in Q.entries]),
            Matrix([[c * t.conjugate() for c in row] for row, t in zip(R.entries, turns)]))


@_guarded()
def iwasawa_decomposition(A):
    """Split a matrix into a unitary, a diagonal and a triangular one: A = K D N.

    Parameters
    ----------
    A : Matrix or list
        A square matrix that has an inverse.

    Returns
    -------
    (Matrix, Matrix, Matrix)
        K is unitary (a rotation or a reflection if A is real), D is diagonal with positive numbers, and N is
        upper triangular with ones on the diagonal.

    Raises
    ------
    ValueError
        If the matrix isn't square or has no inverse.

    See Also
    --------
    qr : The same with D and N in one matrix.
    polar_decomposition : A unitary matrix and a stretch.
    bruhat_decomposition : With a permutation in the middle.

    Notes
    -----
    There is only one way to do this. If A has determinant 1 then so do all three.

    Examples
    --------
    >>> K, D, N = iwasawa_decomposition([[0, -1], [2, 4]])
    >>> K
    Matrix([[0, -1],
            [1,  0]])
    >>> D
    Matrix([[2, 0],
            [0, 1]])
    >>> N
    Matrix([[1, 2],
            [0, 1]])
    """
    A = _invertible(A, "iwasawa_decomposition")
    K, R = _phased_qr(A)
    n = A.shape[0]
    sizes = [R[i, i].real for i in range(n)]
    N = Matrix([[Num(1) if i == j else R[i, j] / sizes[i] if j > i else Num(0) for j in range(n)]
                for i in range(n)])
    return K, Matrix.diagonal(sizes), N


@_guarded()
def bruhat_decomposition(A):
    """Split a matrix into triangular ones with a permutation between them: A = U M V.

    Parameters
    ----------
    A : Matrix or list
        A square matrix that has an inverse.

    Returns
    -------
    (Matrix, Matrix, Matrix)
        U and V are upper triangular with ones on the diagonal. M has one number that isn't 0 in each row and in
        each column.

    Raises
    ------
    ValueError
        If the matrix isn't square or has no inverse.

    See Also
    --------
    lu : A lower and an upper triangular matrix.
    iwasawa_decomposition : With a unitary matrix.

    Notes
    -----
    M is always the same, while U and V can be chosen in several ways. So the places of its numbers, a
    permutation, sort all matrices into n! kinds. Most matrices have them on the diagonal from the top right to the bottom
    left.

    Examples
    --------
    >>> U, M, V = bruhat_decomposition([[1, 2], [3, 4]])
    >>> M
    Matrix([[0, 0.66666666666666666666666666666666666666666666666667],
            [3,                                                    0]])
    >>> bruhat_decomposition([[1, 2], [0, 4]])[1]
    Matrix([[1, 0],
            [0, 4]])
    """
    A = _invertible(A, "bruhat_decomposition")
    n = A.shape[0]
    M = [list(row) for row in A.entries]
    U, V = ([[Num(int(i == j)) for j in range(n)] for i in range(n)] for _ in range(2))
    small = max(abs(c) for row in M for c in row) * Num(10) ** -(Num.precision - 22)
    used = set()
    for j in range(n):
        i = max(i for i in range(n) if i not in used and abs(M[i][j]) > small)
        used.add(i)
        pivot = M[i][j]
        for k in range(i):                     # row k minus c times row i, so column i of U plus c times column k
            c = M[k][j] / pivot
            if c:
                M[k] = [x - c * y for x, y in zip(M[k], M[i])]
                M[k][j] = Num(0)
                for row in U:
                    row[i] += c * row[k]
        for k in range(i + 1, n):
            if k not in used:
                M[k][j] = Num(0)
        for k in range(j + 1, n):              # column k minus c times column j
            c = M[i][k] / pivot
            if c:
                for row in M:
                    row[k] -= c * row[j]
                M[i][k] = Num(0)
                V[j] = [x + c * y for x, y in zip(V[j], V[k])]
    return Matrix(U), Matrix(M), Matrix(V)


@_guarded()
def cayley_rotation(X):
    """Turn an antisymmetric matrix into a rotation, and back, with only fractions.

    Parameters
    ----------
    X : Matrix or list
        A square matrix without the eigenvalue -1.

    Returns
    -------
    Matrix
        (1 - X)(1 + X)^-1.

    Raises
    ------
    ValueError
        If the matrix isn't square, or has the eigenvalue -1.

    See Also
    --------
    expm : Also makes rotations from antisymmetric matrices.
    cayley_transform : The one for self-adjoint operators, with i in it.

    Notes
    -----
    Doing it twice gives X again. It goes between the Lie algebra and the group for every group of matrices
    that keep a form: O(p, q), U(p, q) and Sp(n). A rotation by 180 degrees doesn't come out.

    Examples
    --------
    >>> R = cayley_rotation([[0, "0.5"], ["-0.5", 0]])
    >>> R
    Matrix([[0.6, -0.8],
            [0.8,  0.6]])
    >>> cayley_rotation(R)
    Matrix([[   0, 0.5],
            [-0.5,   0]])
    """
    X = _matrix_of(X)
    one = Matrix.identity(_square(X, "cayley_rotation"))
    if not (one + X).is_invertible():
        raise ValueError("this matrix has the eigenvalue -1, so 1 + X has no inverse")
    return (one - X) @ inverse(one + X)
