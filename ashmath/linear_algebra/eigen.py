"""Eigenvalues, eigenvectors, diagonalization and Jordan form."""

from ..core.num import Num
from ..core.expressions import Expr, _Formula, _K, _s_add, _s_mul, _s_pow, _simplify
from ..core.precision import _nice, _round_to
from ..core.matrix import Matrix, _from_float, _mat_mul, _square
from .row_reduction import _null_basis, _round_all
from .subspaces import linear_combination
from .linear_maps import _matrix_of

__all__ = ["characteristic_polynomial", "eigenvalues", "eigenvectors", "is_diagonalizable",
           "diagonalize", "jordan_form"]


def _char_coefficients(A):
    """Characteristic polynomial det(x I - A), highest power first
    (Faddeev-LeVerrier)."""
    n = A.shape[0]
    a = [list(r) for r in A.entries]
    c = [Num(0)] * (n + 1)
    c[n] = Num(1)
    M = [[Num(0)] * n for _ in range(n)]
    for k in range(1, n + 1):
        AM = _mat_mul(a, M) if k > 1 else [[Num(0)] * n for _ in range(n)]
        M = [[AM[i][j] + (c[n - k + 1] if i == j else 0) for j in range(n)] for i in range(n)]
        AM = _mat_mul(a, M)
        c[n - k] = -sum((AM[i][i] for i in range(n)), Num(0)) / k
    return c[::-1]


def characteristic_polynomial(A):
    """det(x I - A), as a printable formula in x (call it to evaluate)."""
    A = _matrix_of(A)
    _square(A, "characteristic_polynomial")
    old = Num.precision
    Num.precision = old + 20 + 2 * A.shape[0]
    try:
        c = _char_coefficients(A)
    finally:
        Num.precision = old
    x = Expr("x", 0)
    n = len(c) - 1
    total = _K(0)
    for k, coef in enumerate(c):
        coef = _round_to(coef, max(abs(v) for v in c), Num.precision)
        if coef:
            total = _s_add(total, _s_mul(_nice(coef, Num.precision - 5, Num.precision),
                                         _s_pow(x, _K(n - k))))
    return _Formula(_simplify(total), ["x"])


def _eigen_raw(A):
    """[(eigenvalue, multiplicity)] at the current (extra) precision."""
    from ..calculus.roots import polyroots
    n = A.shape[0]
    c = _char_coefficients(A)
    roots = polyroots(c, precision=Num.precision - 5)
    groups = []
    for r in roots:
        for g in groups:
            if abs(g[0] - r) <= Num(10) ** -(Num.precision - 15) * max(abs(r), Num(1)):
                g[1] += 1
                break
        else:
            groups.append([r, 1])
    return groups


def eigenvalues(A):
    """The eigenvalues, listed as often as their (algebraic) multiplicity."""
    A = _matrix_of(A, fast=None)
    _square(A, "eigenvalues")
    if A.is_fast and hasattr(A._floats, "eigenvalues"):      # only in C++
        values = [_from_float(v) for v in A._floats.eigenvalues()]
        return (sorted(v for v in values if v.is_real()) +
                sorted((v for v in values if not v.is_real()), key=lambda v: (v.real, v.imag)))
    A = Matrix(A, fast=False)
    old = Num.precision
    Num.precision = 2 * old + 20 + 2 * A.shape[0]
    try:
        groups = _eigen_raw(A)
    finally:
        Num.precision = old
    out = []
    for r, m in groups:
        out += [_round_to(r, abs(r) + 1, Num.precision) if abs(r) < Num(10) ** -(old - 3) else r + 0] * m
    return out


def eigenvectors(A):
    """For each eigenvalue: (eigenvalue, algebraic multiplicity, basis of its
    eigenspace). The eigenspace may be smaller than the multiplicity (then
    the matrix isn't diagonalizable).

        for value, mult, vectors in eigenvectors(Matrix([[2, 1], [1, 2]])):
            print(value, vectors)
    """
    A = _matrix_of(A)
    n = _square(A, "eigenvectors")
    old = Num.precision
    Num.precision = 2 * old + 20 + 2 * n
    try:
        out = []
        for r, m in _eigen_raw(A):
            B = A - r * Matrix.identity(n)
            scale = max(abs(v) for row in B.entries for v in row) or Num(1)
            vs = _null_basis(B, scale * Num(10) ** -(old + 5))
            out.append((r, m, vs))
    finally:
        Num.precision = old
    result = []
    for r, m, vs in out:
        value = _round_to(r, abs(r) + 1, old) if abs(r) < Num(10) ** -(old - 3) else r + 0
        result.append((value, m, [_round_all(v) for v in vs]))
    return result


def is_diagonalizable(A):
    return all(len(vs) == m for _, m, vs in eigenvectors(A))


def diagonalize(A):
    """(P, D) with A = P D P**-1 and D diagonal (an error if A isn't
    diagonalizable; see jordan_form)."""
    A = _matrix_of(A)
    pairs = eigenvectors(A)
    if not all(len(vs) == m for _, m, vs in pairs):
        raise ValueError("this matrix isn't diagonalizable (an eigenvalue has too few "
                         "eigenvectors); use jordan_form instead")
    columns, values = [], []
    for r, m, vs in pairs:
        columns += vs
        values += [r] * len(vs)
    return Matrix.from_columns(*columns), Matrix.diagonal(values)


def jordan_form(A):
    """(P, J) with A = P J P**-1 and J in Jordan form (eigenvalues on the
    diagonal, 1s just above it inside each block)."""
    A = _matrix_of(A)
    n = _square(A, "jordan_form")
    old = Num.precision
    Num.precision = 2 * old + 30 + 3 * n
    try:
        tol_digits = old + 5
        columns, blocks = [], []
        for r, m in _eigen_raw(A):
            N = A - r * Matrix.identity(n)
            scale = max(abs(v) for row in N.entries for v in row) or Num(1)
            tol = scale * Num(10) ** -tol_digits
            powers = [Matrix.identity(n)]
            spaces = [[]]
            while len(spaces[-1]) < m:
                powers.append(powers[-1] @ N)
                spaces.append(_null_basis(powers[-1], tol * len(powers)))
                if len(powers) > n + 1:
                    raise ArithmeticError("couldn't find the Jordan form (the eigenvalues "
                                          "may be too close together)")
            chosen = []                      # chains, longest first
            covered = []
            for k in range(len(spaces) - 1, 0, -1):
                for v in spaces[k]:
                    test = covered + spaces[k - 1]
                    if test and linear_combination(v, test) is not None:
                        continue
                    chain = [v]
                    for _ in range(k - 1):
                        chain.append(N @ chain[-1])
                    chain.reverse()          # eigenvector first
                    chosen.append(chain)
                    covered += chain
                    if len(covered) >= m:
                        break
                if len(covered) >= m:
                    break
            for chain in chosen:
                columns += chain
                blocks.append((r, len(chain)))
        P = Matrix.from_columns(*columns)
        J = [[Num(0)] * n for _ in range(n)]
        i = 0
        for r, size in blocks:
            for k in range(size):
                J[i + k][i + k] = r
                if k:
                    J[i + k - 1][i + k] = Num(1)
            i += size
    finally:
        Num.precision = old
    return _round_all(P), _round_all(Matrix(J))
