"""Eigenvalues, eigenvectors, diagonalization and Jordan form."""

from ..core.num import Num
from ..core.dual import _Dual, _dual
from ..core.flows import _apart, _combined, _flat, _outer_tag, _rows
from ..core.expressions import Expr, _Formula, _K, _s_add, _s_mul, _s_pow, _simplify
from ..core.precision import _log10_size, _nice, _round_to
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
    AM = [[Num(0)] * n for _ in range(n)]
    for k in range(1, n + 1):
        M = [[AM[i][j] + (c[n - k + 1] if i == j else 0) for j in range(n)] for i in range(n)]
        AM = _mat_mul(a, M)
        c[n - k] = -sum((AM[i][i] for i in range(n)), Num(0)) / k
    return c[::-1]


def characteristic_polynomial(A):
    """The characteristic polynomial of a square matrix, det(x I - A).

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    function
        The polynomial. It prints as a formula in x, and you can call it.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    eigenvalues : Where this polynomial is 0.
    det : The determinant.

    Examples
    --------
    >>> p = characteristic_polynomial(Matrix([[2, 1], [1, 2]]))
    >>> p
    lambda x: x**2 - 4*x + 3
    >>> p(3)
    0
    """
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


def _uneven_eigenvalues(A, rows):
    """The eigenvalues of these rows and columns of a fast matrix, whose numbers have such different sizes that they need more
    than 16 digits."""
    block = [[Num(A[i, j]) for j in rows] for i in rows]
    sizes = [abs(v) for row in block for v in row if v]
    size, old = max(sizes), Num.precision
    digits = 20 + 2 * _log10_size(size / min(sizes))
    Num.precision = 2 * digits + 20 + 2 * len(rows)
    try:
        groups = _eigen_raw(Matrix([[v / size for v in row] for row in block]))
        tiny = Num(10) ** -digits
        return [_round_to(r * size, abs(r * size), 15) if abs(r) > tiny else Num(0) for r, m in groups for _ in range(m)]
    finally:
        Num.precision = old


def eigenvalues(A):
    """The eigenvalues of a square matrix.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix, real or complex.

    Returns
    -------
    list of Num
        The numbers k with A v = k v for some v that isn't 0. Each is in the list as often as it
        is a root of the characteristic polynomial. They can be complex.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    eigenvectors : The vectors that go with them.
    characteristic_polynomial : The polynomial they are the roots of.
    svd : Singular values, also for a matrix that isn't square.

    Notes
    -----
    For a fast matrix they have about 15 digits, and what is only rounding becomes 0. If the sizes of the numbers in it are very
    different, up to 20 rows are worked out with more digits, so that small eigenvalues are right too. In a larger matrix those
    can be off by about 1e-15 times the largest one, unless they have a block of their own.

    Examples
    --------
    >>> eigenvalues(Matrix([[2, 1], [1, 2]]))
    [1, 3]
    >>> eigenvalues(Matrix([[0, -1], [1, 0]]))
    [-i, i]
    >>> [round(v, 12) for v in eigenvalues(Matrix([[1, 2], [3, 1e16]], fast=True))]
    [1, 10000000000000000]
    """
    A = _matrix_of(A, fast=None)
    _square(A, "eigenvalues")
    if A.is_fast and hasattr(A._floats, "eigenvalues"):      # only in C++
        values, hard = A._floats.eigenvalues()
        values = [_from_float(v) for v in values]
        for rows in hard:
            values += _uneven_eigenvalues(A, rows)
        return (sorted(v for v in values if v.is_real()) +
                sorted((v for v in values if not v.is_real()), key=lambda v: (v.real, v.imag)))
    A = Matrix(A, fast=False)
    if any(isinstance(v, _Dual) for row in A.entries for v in row):
        return _with_slopes(A)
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


def _with_slopes(A):
    """The eigenvalues of a matrix whose numbers carry slopes: a change dA moves an eigenvalue by w dA v/(w v), with its vectors w on the left and v on the
    right."""
    tag, n = _outer_tag(_flat(A.entries)), A.shape[0]
    inside, slopes = _apart(_flat(A.entries), tag)
    if any(isinstance(v, _Dual) for v in inside):               # slopes of slopes
        from ..calculus.roots import polyroots
        return polyroots(_char_coefficients(A))
    inside, found = Matrix(_rows(inside, n)), []
    for (value, times, right), (_, _, left) in zip(eigenvectors(inside), eigenvectors(inside.T)):
        if times > 1:
            raise ZeroDivisionError("a repeated eigenvalue has no derivative")
        v, w = right[0], left[0]
        size = sum((a * b for a, b in zip(v, w)), Num(0))
        found.append(_dual(tag, value, _combined([a * b / size for a in w for b in v], slopes)))
    return found


def eigenvectors(A):
    """The eigenvalues of a square matrix, each with its eigenvectors.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix, real or complex.

    Returns
    -------
    list
        One tuple for each different eigenvalue: the eigenvalue, how often it is a root of the
        characteristic polynomial, and a list of independent eigenvectors.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    eigenvalues : Only the numbers.
    diagonalize : Puts them together in matrices.

    Notes
    -----
    If there are fewer vectors than the second number says, the matrix can't be diagonalized.

    Examples
    --------
    >>> for value, times, vectors in eigenvectors(Matrix([[2, 1], [1, 2]])):
    ...     print(value, times, vectors)
    1 1 [Vector(-1, 1)]
    3 1 [Vector(1, 1)]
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
    """Whether a square matrix can be diagonalized.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    bool
        True if there is a basis of eigenvectors. They may be complex.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    diagonalize : Does it.
    jordan_form : For a matrix that can't be.

    Examples
    --------
    >>> is_diagonalizable(Matrix([[2, 1], [1, 2]]))
    True
    >>> is_diagonalizable(Matrix([[1, 1], [0, 1]]))
    False
    """
    return all(len(vs) == m for _, m, vs in eigenvectors(A))


def diagonalize(A):
    """Write a square matrix as ``A = P D P**-1``, with D diagonal.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    (Matrix, Matrix)
        P, with eigenvectors as its columns, and D, with the eigenvalues on its diagonal.

    Raises
    ------
    ValueError
        If the matrix isn't square, or can't be diagonalized.

    See Also
    --------
    is_diagonalizable : Whether it can be.
    jordan_form : Works for every square matrix.

    Examples
    --------
    >>> P, D = diagonalize(Matrix([[2, 1], [1, 2]]))
    >>> P
    Matrix([[-1, 1],
            [ 1, 1]])
    >>> D
    Matrix([[1, 0],
            [0, 3]])
    >>> P @ D @ inverse(P)
    Matrix([[2, 1],
            [1, 2]])
    """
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
    """Write a square matrix as ``A = P J P**-1``, with J in Jordan form.

    Parameters
    ----------
    A : Matrix, LinearMap or list
        The matrix.

    Returns
    -------
    (Matrix, Matrix)
        P and J. J has the eigenvalues on its diagonal, and a 1 just above the diagonal inside
        each block.

    Raises
    ------
    ValueError
        If the matrix isn't square.
    ArithmeticError
        If eigenvalues are too close together to tell apart with these digits.

    See Also
    --------
    diagonalize : If there are enough eigenvectors, J is diagonal.
    schur : Safer for matrices that aren't exact.

    Examples
    --------
    >>> P, J = jordan_form(Matrix([[3, 1], [-1, 1]]))
    >>> P
    Matrix([[ 1, 1],
            [-1, 0]])
    >>> J
    Matrix([[2, 1],
            [0, 2]])
    """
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
