"""LU, QR, Cholesky and SVD, and what is built on them."""

from ..core.num import Num
from ..core.functions import sqrt
from ..core.vector import Vector
from ..core.matrix import det, Matrix, _square
from .row_reduction import _clean, _guarded, _round_all, _tolerance
from .linear_maps import _matrix_of
from .eigen import eigenvectors
from .orthogonality import gram_schmidt, norm

__all__ = ["lu", "qr", "cholesky", "svd", "pinv", "least_squares", "cond", "expm", "adjugate",
           "minor", "cofactor", "kron"]


@_guarded()
def lu(A):
    """(P, L, U) with P A = L U: P a permutation, L lower triangular with
    1s on the diagonal, U upper triangular."""
    A = _matrix_of(A)
    n = _square(A, "lu")
    a = [list(r) for r in A.entries]
    order = list(range(n))
    scale = max([abs(v) for r in a for v in r] + [Num(0)])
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
    """(Q, R) with A = Q R: Q unitary (orthogonal, for real A), R upper
    triangular. Uses Householder reflections."""
    A = _matrix_of(A)
    m, n = A.shape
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
    """L with A = L L^H, for a Hermitian (symmetric, if real) positive
    definite A; L is lower triangular with a positive diagonal."""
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
    """(U, s, V) with A = U S V^H, where S is the m x n matrix with the
    singular values s (largest first) on its diagonal, and U, V unitary.
    Use Matrix.diagonal(s, m, n) to build S."""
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
    """The Moore-Penrose pseudo-inverse."""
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
    """The x that makes |A x - b| smallest (the shortest such x if there
    are several)."""
    return pinv(A) @ (b if isinstance(b, Vector) else Vector(b))


def cond(A):
    """The condition number (in the 2-norm): how much A can magnify errors."""
    s = svd(A)[1]
    if not s[-1]:
        raise ZeroDivisionError("the matrix is singular, so its condition number is infinite")
    return s[0] / s[-1]


@_guarded()
def expm(A):
    """The matrix exponential e**A (scaling and squaring with Taylor series)."""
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
    """The adjugate (classical adjoint): the transpose of the cofactor matrix."""
    A = _matrix_of(A)
    n = _square(A, "adjugate")
    if n == 1:
        return Matrix([[1]])
    return Matrix([[cofactor(A, j, i) for j in range(n)] for i in range(n)])


def minor(A, i, j):
    """The determinant of A with row i and column j removed."""
    A = _matrix_of(A)
    rows = [[v for c, v in enumerate(r) if c != j] for k, r in enumerate(A.entries) if k != i]
    return det(Matrix(rows))


def cofactor(A, i, j):
    return (-1) ** (i + j) * minor(A, i, j)


def kron(A, B):
    """The Kronecker product."""
    A, B = _matrix_of(A), _matrix_of(B)
    (m, n), (p, q) = A.shape, B.shape
    return Matrix([[A[i // p, j // q] * B[i % p, j % q] for j in range(n * q)]
                   for i in range(m * p)])
