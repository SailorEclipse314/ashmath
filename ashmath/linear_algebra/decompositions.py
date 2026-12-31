"""LU, QR, Cholesky and SVD, and what is built on them."""

from ..core.num import Num
from ..core.functions import sqrt
from ..core.vector import Vector
from ..core.matrix import _all_nums, det, Matrix, _lu, _native, _square
from .row_reduction import _clean, _guarded, _round_all, _tolerance
from .linear_maps import _matrix_of
from .eigen import eigenvectors
from .orthogonality import gram_schmidt, norm

__all__ = ["lu", "qr", "cholesky", "svd", "pinv", "least_squares", "cond", "expm", "adjugate",
           "minor", "cofactor", "kron"]


@_guarded()
def lu(A):
    """LU decomposition: write a square matrix as P A = L U.

    Parameters
    ----------
    A : Matrix or list
        The matrix.

    Returns
    -------
    (Matrix, Matrix, Matrix)
        P swaps rows, L is lower triangular with 1s on its diagonal, and U is upper triangular.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    solve : Solves a system for you.
    cholesky : Half the work, for a positive definite matrix.

    Notes
    -----
    This is elimination written as matrices. The rows are swapped to put the largest number on the
    diagonal, which keeps rounding errors small.

    Examples
    --------
    >>> P, L, U = lu(Matrix([[2, 1], [4, 3]]))
    >>> L
    Matrix([[  1, 0],
            [0.5, 1]])
    >>> U
    Matrix([[4,    3],
            [0, -0.5]])
    >>> P @ Matrix([[2, 1], [4, 3]]) == L @ U
    True
    """
    A = _matrix_of(A)
    n = _square(A, "lu")
    a = [list(r) for r in A.entries]
    order = list(range(n))
    scale = max([abs(v) for r in a for v in r] + [Num(0)])
    try:
        a, order, _ = _lu(a, _tolerance(scale))
    except ZeroDivisionError:                     # it has no inverse, so go past the columns without a pivot
        for k in range(n):
            p = max(range(k, n), key=lambda i: abs(a[i][k]))
            if abs(a[p][k]) <= _tolerance(scale):
                continue
            a[k], a[p] = a[p], a[k]
            order[k], order[p] = order[p], order[k]
            for i in range(k + 1, n):
                f = a[i][k] / a[k][k]
                a[i][k] = f
                for j in range(k + 1, n):
                    a[i][j] = a[i][j] - f * a[k][j]
    L = [[a[i][j] if j < i else (Num(1) if i == j else Num(0)) for j in range(n)] for i in range(n)]
    U = [[a[i][j] if j >= i else Num(0) for j in range(n)] for i in range(n)]
    P = [[Num(1) if order[i] == j else Num(0) for j in range(n)] for i in range(n)]
    return Matrix(P), Matrix(L), Matrix(U)


@_guarded()
def qr(A):
    """QR decomposition: write a matrix as A = Q R.

    Parameters
    ----------
    A : Matrix or list
        The matrix. It doesn't have to be square.

    Returns
    -------
    (Matrix, Matrix)
        Q is orthogonal (unitary if A is complex), and R is upper triangular.

    See Also
    --------
    gram_schmidt : Also makes perpendicular vectors.
    least_squares : Finds the best solution of A x = b.

    Notes
    -----
    It uses Householder reflections. Numbers on the diagonal of R can be negative.

    Examples
    --------
    >>> Q, R = qr(Matrix([[3, 1], [4, 2]]))
    >>> Q
    Matrix([[-0.6, -0.8],
            [-0.8,  0.6]])
    >>> R
    Matrix([[-5, -2.2],
            [ 0,  0.4]])
    """
    A = _matrix_of(A)
    m, n = A.shape
    if _native and _all_nums(A.entries):
        found = _native.matrix_qr(A.entries)
        if found:
            return Matrix(found[0]), Matrix(found[1])
    R = [list(r) for r in A.entries]
    Q = [[Num(1) if i == j else Num(0) for j in range(m)] for i in range(m)]
    for k in range(min(m - 1, n)):
        x = [R[i][k] for i in range(k, m)]
        size = sqrt(sum((abs(c) ** 2 for c in x), Num(0)))
        if not size:
            continue
        phase = x[0] / abs(x[0]) if x[0] else Num(1)
        v = list(x)
        v[0] = v[0] + phase * size
        vnorm2 = sum((abs(c) ** 2 for c in v), Num(0))
        if not vnorm2:
            continue
        # R = (I - 2 v v^H / |v|^2) R ;  Q = Q (I - 2 v v^H / |v|^2)
        for j in range(n):
            s = sum((v[i].conjugate() * R[k + i][j] for i in range(len(v))), Num(0))
            f = 2 * s / vnorm2
            for i in range(len(v)):
                R[k + i][j] = R[k + i][j] - f * v[i]
        for i in range(m):
            s = sum((Q[i][k + l] * v[l] for l in range(len(v))), Num(0))
            f = 2 * s / vnorm2
            for l in range(len(v)):
                Q[i][k + l] = Q[i][k + l] - f * v[l].conjugate()
    for i in range(m):
        for j in range(min(i, n)):
            R[i][j] = Num(0)
    return Matrix(Q), Matrix(R)


@_guarded()
def cholesky(A):
    """Cholesky decomposition: write a positive definite matrix as ``A = L L^H``.

    Parameters
    ----------
    A : Matrix or list
        A symmetric matrix, or a Hermitian one if it is complex. It must be positive definite.

    Returns
    -------
    Matrix
        L, which is lower triangular with positive numbers on its diagonal. L^H is its conjugate
        transpose.

    Raises
    ------
    ValueError
        If the matrix isn't square, isn't symmetric or Hermitian, or isn't positive definite.

    See Also
    --------
    lu : For any square matrix.

    Examples
    --------
    >>> L = cholesky(Matrix([[4, 2], [2, 5]]))
    >>> L
    Matrix([[2, 0],
            [1, 2]])
    >>> L @ L.T
    Matrix([[4, 2],
            [2, 5]])
    """
    A = _matrix_of(A)
    n = _square(A, "cholesky")
    if not A.is_hermitian():
        raise ValueError("cholesky needs a symmetric (Hermitian) matrix")
    L = [[Num(0)] * n for _ in range(n)]
    for j in range(n):
        s = A[j, j] - sum((abs(L[j][k]) ** 2 for k in range(j)), Num(0))
        if not (s.real > 0) or abs(s.imag) > _tolerance(abs(s)):
            raise ValueError("the matrix isn't positive definite")
        L[j][j] = sqrt(s.real)
        for i in range(j + 1, n):
            t = A[i, j] - sum((L[i][k] * L[j][k].conjugate() for k in range(j)), Num(0))
            L[i][j] = t / L[j][j]
    return Matrix(L)


def svd(A):
    """Singular value decomposition: write a matrix as ``A = U S V^H``.

    Parameters
    ----------
    A : Matrix or list
        The matrix, of any shape.

    Returns
    -------
    (Matrix, list, Matrix)
        U, the singular values from large to small, and V. U and V are orthogonal, or unitary if
        A is complex.

    See Also
    --------
    pinv, least_squares, cond : All use this.
    eigenvalues : The squares of the singular values are eigenvalues of A^H A.

    Notes
    -----
    S is the matrix of the same shape as A with the singular values on its diagonal.
    Matrix.diagonal(s, m, n) makes it. V^H is the conjugate transpose of V.

    The number of singular values that aren't 0 is the rank.

    Examples
    --------
    >>> U, s, V = svd(Matrix([[3, 0], [4, 5]]))
    >>> s
    [Num('6.7082039324993690892275210061938287063218550788346'), Num('2.2360679774997896964091736687312762354406183596115')]
    >>> A = U @ Matrix.diagonal(s, 2, 2) @ V.T
    >>> print(round(A[1, 0], 40))
    4
    """
    A = _matrix_of(A)
    m, n = A.shape
    old = Num.precision
    Num.precision = 2 * old + 30 + 2 * max(m, n)
    try:
        AhA = A.H @ A
        pairs = eigenvectors(AhA)
        pairs.sort(key=lambda p: -p[0].real)
        values, V = [], []
        for lam, mult, vs in pairs:
            for q in gram_schmidt(vs):
                V.append(q)
                values.append(sqrt(max(lam.real, Num(0))))
        V = gram_schmidt(V + [Vector([1 if i == j else 0 for i in range(n)]) for j in range(n)])[:n]
        U = []
        for sigma, v in zip(values, V):
            if sigma > Num(10) ** -(old + 5) * (values[0] if values else 1):
                U.append((A @ v) / sigma)
        U = gram_schmidt(U + [Vector([1 if i == j else 0 for i in range(m)]) for j in range(m)])[:m]
        s = values[:min(m, n)]
    finally:
        Num.precision = old
    return (_round_all(Matrix.from_columns(*U)), [_clean(v, s[0] if s else 0) for v in s],
            _round_all(Matrix.from_columns(*V)))


def pinv(A):
    """The pseudo-inverse of a matrix (Moore-Penrose).

    Parameters
    ----------
    A : Matrix or list
        The matrix, of any shape.

    Returns
    -------
    Matrix
        The pseudo-inverse. If A has an inverse, that is what you get.

    See Also
    --------
    inverse : The real inverse.
    least_squares : pinv(A) @ b is its answer.

    Examples
    --------
    >>> pinv(Matrix([[1, 0], [0, 2], [0, 0]]))
    Matrix([[1,   0, 0],
            [0, 0.5, 0]])
    """
    A = _matrix_of(A)
    m, n = A.shape
    old = Num.precision
    Num.precision = old + 10
    try:
        U, s, V = svd(A)
        big = s[0] if s else Num(0)
        S = [[Num(0)] * m for _ in range(n)]
        for i, sigma in enumerate(s):
            if sigma > _tolerance(big) * Num(10) ** 20:
                S[i][i] = 1 / sigma
        result = V @ Matrix(S) @ U.H
    finally:
        Num.precision = old
    return _round_all(result)


def least_squares(A, b):
    """The x that brings A x as close to b as possible.

    Parameters
    ----------
    A : Matrix or list
        The matrix.
    b : Vector or list
        The right side. It needs as many parts as A has rows.

    Returns
    -------
    Vector
        The x that makes the length of A x - b smallest. If there are several, the shortest of
        them.

    Raises
    ------
    ValueError
        If b has the wrong number of parts.

    See Also
    --------
    solve : For an exact solution.
    linear_regression : Fits a line through points.

    Examples
    --------
    Fit y = a + b x through (1, 1), (2, 2) and (3, 2):

    >>> least_squares(Matrix([[1, 1], [1, 2], [1, 3]]), Vector(1, 2, 2))
    Vector(0.6666666666666666666666666666666666666666666666667, 0.5)
    """
    return pinv(A) @ (b if isinstance(b, Vector) else Vector(b))


def cond(A):
    """The condition number of a matrix: how much it can magnify errors.

    Parameters
    ----------
    A : Matrix or list
        The matrix.

    Returns
    -------
    Num
        The largest singular value divided by the smallest. It is 1 or more.

    Raises
    ------
    ZeroDivisionError
        If the matrix is singular.

    See Also
    --------
    svd : Gives the singular values.

    Notes
    -----
    If it is about 10**k, solving A x = b can lose about k digits.

    Examples
    --------
    >>> cond(Matrix([[2, 0], [0, 1]]))
    Num('2')
    >>> cond(Matrix([[1, 1], [1, 1.001]]))
    Num('4002.0007501249843671894541012571716842918295810054')
    """
    s = svd(A)[1]
    if not s[-1]:
        raise ZeroDivisionError("the matrix is singular, so its condition number is infinite")
    return s[0] / s[-1]


@_guarded()
def expm(A):
    """The exponential of a square matrix, ``e**A``.

    Parameters
    ----------
    A : Matrix or list
        The matrix.

    Returns
    -------
    Matrix
        The sum of ``A**k / k!`` for k = 0, 1, 2, ...

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    logm : The opposite.
    powm : Other powers.
    solve_ode : Differential equations that aren't linear too.

    Notes
    -----
    The solution of y' = A y is y(t) = expm(A t) y(0).

    Examples
    --------
    >>> expm(Matrix([[0, 1], [0, 0]]))
    Matrix([[1, 1],
            [0, 1]])
    >>> expm(Matrix([[1, 0], [0, 2]]))
    Matrix([[2.7182818284590452353602874713526624977572470937,                                                   0],
            [                                               0, 7.3890560989306502272304274605750078131803155705518]])
    """
    A = _matrix_of(A)
    n = _square(A, "expm")
    size = norm(A, "inf")
    s = 0
    while size > Num("0.5"):
        size /= 2
        s += 1
    B = A / (2 ** s)
    term = Matrix.identity(n)
    total = Matrix.identity(n)
    k = 1
    tiny = Num(10) ** -(Num.precision + 2)
    while True:
        term = term @ B / k
        total = total + term
        if norm(term, "inf") <= tiny:
            break
        k += 1
    for _ in range(s):
        total = total @ total
    return total


def adjugate(A):
    """The adjugate of a square matrix: the transpose of the matrix of cofactors.

    Parameters
    ----------
    A : Matrix or list
        The matrix.

    Returns
    -------
    Matrix
        The adjugate. A times it is det(A) times the identity matrix.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    cofactor : One entry of it.
    inverse : The adjugate divided by the determinant.

    Examples
    --------
    >>> adjugate(Matrix([[1, 2], [3, 4]]))
    Matrix([[ 4, -2],
            [-3,  1]])
    """
    A = _matrix_of(A)
    n = _square(A, "adjugate")
    if n == 1:
        return Matrix([[1]])
    return Matrix([[cofactor(A, j, i) for j in range(n)] for i in range(n)])


def minor(A, i, j):
    """The determinant of a matrix without one row and one column.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.
    i, j : int
        The row and the column to leave out, counted from 0.

    Returns
    -------
    Num
        The determinant of what is left.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    cofactor : The minor with a sign.
    det : The determinant of the whole matrix.

    Examples
    --------
    >>> minor(Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 10]]), 0, 0)
    Num('2')
    """
    A = _matrix_of(A)
    rows = [[v for c, v in enumerate(r) if c != j] for k, r in enumerate(A.entries) if k != i]
    return det(Matrix(rows))


def cofactor(A, i, j):
    """A cofactor of a matrix: a minor with a sign.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.
    i, j : int
        The row and the column to leave out, counted from 0.

    Returns
    -------
    Num
        ``(-1)**(i + j)`` times minor(A, i, j).

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    minor : Without the sign.
    adjugate : All cofactors in one matrix.

    Examples
    --------
    >>> cofactor(Matrix([[1, 2], [3, 4]]), 0, 1)
    Num('-3')
    """
    return (-1) ** (i + j) * minor(A, i, j)


def kron(A, B):
    """The Kronecker product of two matrices.

    Parameters
    ----------
    A, B : Matrix or list
        The matrices.

    Returns
    -------
    Matrix
        Every entry of A times the whole of B, put in one big matrix.

    See Also
    --------
    tensor_product : For tensors.

    Examples
    --------
    >>> kron(Matrix([[1, 2]]), Matrix([[0, 1], [1, 0]]))
    Matrix([[0, 1, 0, 2],
            [1, 0, 2, 0]])
    """
    A, B = _matrix_of(A), _matrix_of(B)
    (m, n), (p, q) = A.shape, B.shape
    return Matrix([[A[i // p, j // q] * B[i % p, j % q] for j in range(n * q)]
                   for i in range(m * p)])
