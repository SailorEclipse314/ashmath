"""Operators on finitely many dimensions, which are matrices: their norms, numerical ranges and parts."""

from ..calculus.series import inf
from ..core.functions import exp, pi, sqrt
from ..core.matrix import inverse, Matrix, solve
from ..core.num import I, Num
from ..core.vector import Vector
from ..functional_analysis.finite_dimensions import _p_norm
from ..functional_analysis.spaces import _conjugate_exponent, _exponent
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.matrix_functions import sqrtm
from ..linear_algebra.row_reduction import _round_all
from ..linear_algebra.schur import _schur_rows
from ..measure_theory.integrating import _more_digits, _real, _rounded

__all__ = ["singular_values", "operator_norm", "schatten_norm", "spectral_radius", "numerical_range", "NumericalRange",
           "operator_properties", "polar_decomposition", "unitary_dilation", "cayley_transform", "drazin_inverse",
           "commutant", "fredholm_index", "solve_sylvester", "geometric_mean", "deficiency_indices"]


def _square_matrix(A, what="this"):
    A = Matrix(_matrix_of(A).entries)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"{what} needs a square matrix")
    return A


def _size(A):
    return max((abs(c) for r in A.entries for c in r), default=Num(0))


def _is_zero(A, size, digits=25):
    """Is A only rounding errors, next to something of this size?"""
    return _size(A) <= Num(10) ** (digits - Num.precision) * max(size, Num(10) ** -Num.precision)


def _steady_schur(A):
    """schur(A), without the many more digits that it takes if eigenvalues are close together. It's for matrices where that
    does no harm: Hermitian ones, and those that are rounded anyway."""
    Q, T = _schur_rows([list(r) for r in A.entries])
    return Matrix(Q), Matrix(T)


def _hermitian_eigen(A):
    """[(eigenvalue, unit eigenvector)] of a Hermitian matrix, the largest first."""
    Q, T = _steady_schur((A + A.H) * (Num(1) / 2))
    return sorted(((T[k, k].real, Q.column(k)) for k in range(A.shape[0])), key=lambda p: -p[0])


def _is_normal(A):
    size = _size(A)
    return _is_zero(A @ A.H - A.H @ A, size * size)


@_more_digits
def singular_values(A):
    """The singular values of a matrix, the largest first.

    Parameters
    ----------
    A : Matrix or list
        The matrix, of any shape.

    Returns
    -------
    list of Num
        The square roots of the eigenvalues of A^H A, as many as the shorter side of A.

    See Also
    --------
    svd : With the vectors.
    schatten_norm : Norms made from them.
    IntegralOperator.singular_values : For integral operators.

    Examples
    --------
    >>> singular_values(Matrix([[3, 0], [0, -4]]))
    [Num('4'), Num('3')]
    """
    A = Matrix(_matrix_of(A).entries)
    if A.shape[0] < A.shape[1]:
        A = A.H
    old = Num.precision
    Num.precision = 2 * old                               # the square of A has the small ones as rounding errors
    try:
        values = [sqrt(max(v, Num(0))) for v, _ in _hermitian_eigen(A.H @ A)]
    finally:
        Num.precision = old
    top = values[0]
    return [v if v > top * Num(10) ** (10 - old) else Num(0) for v in values]


@_more_digits
def operator_norm(A, p=2, q=None):
    """The norm of a matrix as an operator from l^p to l^q: the largest ``|A x|_q`` for ``|x|_p`` = 1.

    Parameters
    ----------
    A : Matrix or list
        The matrix, of any shape.
    p, q : number or inf, optional
        The norms before and after. q is p if you leave it out.

    Returns
    -------
    Num
        The norm. For p = q = 2, for p = 1, and for q = inf it's exact up to rounding. Otherwise it's the best of a climb from
        many starts, so it could be too small.

    See Also
    --------
    norm : The same for p = q = 1, 2 and inf.
    schatten_norm : Norms from the singular values.
    SequenceOperator.norm : On endless sequences.

    Examples
    --------
    >>> A = Matrix([[1, 2], [3, 4]])
    >>> operator_norm(A, 1), operator_norm(A, inf), operator_norm(A, 1, inf)
    (Num('6'), Num('7'), Num('4'))
    >>> operator_norm(A) == singular_values(A)[0]
    True
    >>> operator_norm(Matrix([[1, 1], [1, -1]]), inf, 1)
    Num('2')
    """
    A = Matrix(_matrix_of(A).entries)
    p = _exponent(p)
    q = p if q is None else _exponent(q)
    if p is not inf and p < 1 or q is not inf and q < 1:
        raise ValueError("p and q must be 1 or more")
    if p is not inf and p == 2 and q is not inf and q == 2:
        return singular_values(A)[0]
    if p is not inf and p == 1:                           # the largest column
        return max(_p_norm(A.column(j), q) for j in range(A.shape[1]))
    if q is inf:                                          # the largest row, in the dual norm
        return max(_p_norm(r, _conjugate_exponent(p)) for r in A.entries)
    n, real = A.shape[1], all(c.is_real() for r in A.entries for c in r)
    if p is inf and real and n <= 12:                     # a corner of the cube is best
        best = Num(0)
        for m in range(1 << (n - 1)):
            x = Vector([Num(1 - 2 * (m >> k & 1)) for k in range(n)])
            best = max(best, _p_norm(A @ x, q))
        return best
    # Boyd's power method: x -> the vector that A^H of the dual of A x points to.
    best, B = Num(0), A.H
    starts = [[Num(int(i == j)) for i in range(n)] for j in range(n)] + [[Num(1)] * n] + \
        [[Num((7 * i * i + 3 * i * j + 5 * j + 1) % 11 - 5) + Num(1) / 3 for i in range(n)] for j in range(8)]
    for start in starts:
        x, value = Vector(start), Num(0)
        x = x / _p_norm(x, p)
        for _ in range(400):
            y = A @ x
            new = _p_norm(y, q)
            if not new:
                break
            z = B @ _dual_vector(y, q)
            x = _dual_vector(z, _conjugate_exponent(p))
            size = _p_norm(x, p)
            x = x / size
            if abs(new - value) <= Num(10) ** (12 - Num.precision) * new:
                break
            value = new
        best = max(best, _p_norm(A @ x, q))
    return best


def _dual_vector(y, q):
    """The z with size 1 in the dual norm for which <z, y> = |y|_q, up to a factor."""
    if q is inf:
        k = max(range(len(y)), key=lambda k: abs(y[k]))
        return Vector([y[k] / abs(y[k]) if i == k and y[k] else Num(0) for i in range(len(y))])
    size = _p_norm(y, q)
    return Vector([c / abs(c) * (abs(c) / size) ** (q - 1) if c else Num(0) for c in y])


@_more_digits
def schatten_norm(A, p=1):
    """The Schatten norm of a matrix: the l^p norm of its singular values.

    Parameters
    ----------
    A : Matrix or list
        The matrix, of any shape.
    p : number or inf, optional
        1 gives the trace norm, 2 the Hilbert-Schmidt norm, and inf the operator norm.

    Returns
    -------
    Num
        The norm.

    See Also
    --------
    norm : norm(A, "fro") is the same as p = 2.
    IntegralOperator.schatten_norm : For integral operators.

    Examples
    --------
    >>> A = Matrix([[3, 0], [0, -4]])
    >>> schatten_norm(A), schatten_norm(A, 2), schatten_norm(A, inf)
    (Num('7'), Num('5'), Num('4'))
    """
    p = _exponent(p)
    if p is not inf and p < 1:
        raise ValueError("p must be 1 or more")
    return _p_norm(singular_values(A), p)


def spectral_radius(A):
    """The spectral radius: the size of the largest eigenvalue.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.

    Returns
    -------
    Num
        The radius, which is the limit of ``|A**n|**(1/n)`` in any norm (Gelfand's formula).

    See Also
    --------
    operator_norm : Never smaller. The same for normal matrices.
    WienerFunction.spectral_radius : In a Banach algebra of functions.

    Examples
    --------
    >>> A = Matrix([[0, 4], [1, 0]])
    >>> spectral_radius(A), operator_norm(A)
    (Num('2'), Num('4'))
    """
    from ..linear_algebra.eigen import eigenvalues
    return max(abs(v) for v in eigenvalues(_square_matrix(A)))


class NumericalRange:
    """The numerical range of a matrix, as numerical_range() gives it: all inner(x, A x) for x of length 1.

    Parameters
    ----------
    A : Matrix
        A square matrix.

    See Also
    --------
    numerical_range : Makes it.
    SpectralDecomposition : For normal matrices the range is the convex hull of the eigenvalues.

    Notes
    -----
    It's a convex set in the complex plane (the theorem of Toeplitz and Hausdorff), and has all eigenvalues in it.

    Examples
    --------
    >>> W = NumericalRange(Matrix([[0, 1], [0, 0]]))
    >>> W.radius()
    Num('0.5')
    >>> I/3 in W, 1 in W
    (True, False)
    """

    def __init__(self, A):
        self.matrix = _square_matrix(A)

    def __repr__(self):
        return f"<numerical range of a {self.matrix.shape[0]}x{self.matrix.shape[0]} matrix>"

    def _side(self, angle):
        """(how far it goes in this direction, a point of it that is that far)."""
        turned = self.matrix * exp(-I * angle)
        value, x = _hermitian_eigen(turned)[0]
        return value, sum((a.conjugate() * b for a, b in zip(x, self.matrix @ x)), Num(0))

    def support(self, angle):
        """The largest real part of ``z*exp(-i*angle)`` for z in it: how far it goes in this direction."""
        return self._side(_real(angle, "the angle"))[0]

    def boundary(self, count=72):
        """Points on its edge, in order around it. If the edge has straight parts, there are only points at their ends."""
        return [self._side(2 * pi() * k / count)[1] for k in range(count)]

    def _over_angles(self, f, start=0, length=None):
        """The largest f(angle) for angles all around."""
        n = 48
        length = 2 * pi() if length is None else length
        angles = [start + length * k / n for k in range(n)]
        values = [f(t) for t in angles]
        best = max(values)
        for k in sorted(range(n), key=lambda k: -values[k])[:3]:
            low, high = angles[k] - length / n, angles[k] + length / n
            for _ in range(int(Num.precision * 1.7)):
                a, b = low + (high - low) * Num("0.382"), low + (high - low) * Num("0.618")
                u, v = f(a), f(b)
                best = max(best, u, v)
                low, high = (a, high) if u < v else (low, b)
        return best

    def radius(self):
        """The numerical radius: the largest ``|z|`` in it. It's from ``|A|/2`` to ``|A|``. It has about half of the digits."""
        old = Num.precision
        Num.precision = max(20, old // 2)
        try:
            value = self._over_angles(self.support)
        finally:
            Num.precision = old
        return _rounded(value, old // 2 - 5)

    def crawford_number(self):
        """The distance from 0 to it. It's 0 if 0 is inside."""
        old = Num.precision
        Num.precision = max(20, old // 2)
        try:
            value = max(Num(0), self._over_angles(lambda t: -self.support(t)))
        finally:
            Num.precision = old
        return _rounded(value, old // 2 - 5) if value else value

    def __contains__(self, z):
        z, old = Num(z), Num.precision
        Num.precision = 25
        try:
            gap = self._over_angles(lambda t: (z * exp(-I * t)).real - self.support(t))
        finally:
            Num.precision = old
        return gap <= Num("1e-15") * (1 + _size(self.matrix))


def numerical_range(A):
    """The numerical range of a matrix, also called its field of values: all inner(x, A x) for x of length 1.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.

    Returns
    -------
    NumericalRange
        With .boundary() for drawing it, .radius(), .support(angle), and ``z in W``.

    See Also
    --------
    pseudospectrum : Another set around the eigenvalues.
    rayleigh_quotient : One of these numbers.

    Examples
    --------
    >>> W = numerical_range(Matrix([[1, 0], [0, 3]]))        # from 1 to 3
    >>> 2 in W, 2 + I in W, W.crawford_number()
    (True, False, Num('1'))
    """
    return NumericalRange(A)


@_more_digits
def operator_properties(A):
    """Which kinds of operator a matrix is.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.

    Returns
    -------
    list of str
        Those of these that it is: "normal", "self-adjoint", "skew-adjoint", "positive", "unitary", "projection" (orthogonal),
        "idempotent", "nilpotent", "involution", "contraction", "partial isometry", "invertible".

    See Also
    --------
    SequenceOperator : Operators like shifts, that no matrix can be.

    Examples
    --------
    >>> operator_properties(Matrix([[0, 1], [1, 0]]))
    ['normal', 'self-adjoint', 'unitary', 'involution', 'contraction', 'partial isometry', 'invertible']
    >>> operator_properties(Matrix([[0, 1], [0, 0]]))
    ['nilpotent', 'contraction', 'partial isometry']
    """
    A = _square_matrix(A)
    n, one, size = A.shape[0], Matrix.identity(A.shape[0]), max(_size(A), Num(1))
    square, P = A @ A, A.H @ A

    def same(X, Y):
        return _is_zero(X - Y, size * size, 25)
    adjoint, power = same(A, A.H), A
    for _ in range(n.bit_length()):
        power = power @ power
    values = _hermitian_eigen(P)
    checks = {
        "normal": same(A @ A.H, P), "self-adjoint": adjoint, "skew-adjoint": same(A, -A.H),
        "positive": adjoint and _hermitian_eigen(A)[-1][0] >= -Num(10) ** (25 - Num.precision) * size,
        "unitary": same(P, one), "projection": adjoint and same(square, A), "idempotent": same(square, A),
        "nilpotent": _is_zero(power, size ** (2 ** n.bit_length()), 25), "involution": same(square, one),
        "contraction": values[0][0] <= 1 + Num(10) ** (25 - Num.precision), "partial isometry": same(A @ P, A),
        "invertible": A.is_invertible() and values[-1][0] > Num(10) ** (30 - Num.precision) * values[0][0]}
    return [name for name, holds in checks.items() if holds]


@_more_digits
def polar_decomposition(A):
    """Write a matrix as A = U P, with P positive and U unitary or a partial isometry, like a number as phase times size.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.

    Returns
    -------
    (Matrix, Matrix)
        U and P. P is ``|A|``, the square root of A^H A. U is 0 on the null space of A, so it's unitary if A is
        invertible.

    See Also
    --------
    svd : Goes further.
    sqrtm : Square roots.
    iwasawa_decomposition : A unitary matrix times a triangular one.
    MatrixGroup.nearest : U is the unitary matrix closest to A.

    Examples
    --------
    >>> U, P = polar_decomposition(Matrix([[0, -2], [3, 0]]))
    >>> U, P
    (Matrix([[0, -1],
            [1,  0]]), Matrix([[3, 0],
            [0, 2]]))
    """
    A = _square_matrix(A)
    n = A.shape[0]
    pairs = [(sqrt(max(v, Num(0))), x) for v, x in _hermitian_eigen(A.H @ A)]
    P, U = Matrix.zeros(n), Matrix.zeros(n)
    top = pairs[0][0]
    for s, x in pairs:
        if s > top * Num(10) ** (-(Num.precision // 2) + 5):
            P = P + _outer(x, x) * s
            U = U + _outer((A @ x) / s, x)
    return _round_all(U), _round_all(P)


def _outer(x, y):
    """The matrix x y^H."""
    return Matrix([[a * b.conjugate() for b in y] for a in x])


@_more_digits
def unitary_dilation(A, powers=1):
    """A unitary matrix that has a contraction in its corner.

    Parameters
    ----------
    A : Matrix or list
        A square matrix with operator_norm(A) at most 1.
    powers : int, optional
        How many powers must fit too: with U the answer, the corner of ``U**k`` is ``A**k`` for k up to this.

    Returns
    -------
    Matrix
        The unitary matrix, powers + 1 times as large as A (Halmos for 1, Egervary for more). By Sz.-Nagy's theorem, on a
        Hilbert space there is one U for all powers.

    Raises
    ------
    ValueError
        If the norm is above 1.

    See Also
    --------
    operator_norm : Must be at most 1.
    CompletelyPositiveMap.stinespring : The same idea for maps between matrices.

    Examples
    --------
    >>> U = unitary_dilation([[0.6]])
    >>> U
    Matrix([[0.6,  0.8],
            [0.8, -0.6]])
    >>> V = unitary_dilation([[0.6]], powers=3)
    >>> round((V**3)[0, 0], 40), V.is_unitary()
    (Num('0.216'), True)
    """
    A = _square_matrix(A)
    if not isinstance(powers, int) or powers < 1:
        raise ValueError("powers must be a whole number, 1 or more")
    n, one = A.shape[0], Matrix.identity(A.shape[0])
    if operator_norm(A) > 1 + Num(10) ** (25 - Num.precision):
        raise ValueError("this needs a matrix with norm 1 at most")

    def root(X):
        out = Matrix.zeros(n)
        for v, x in _hermitian_eigen(X):
            if v > Num(10) ** (25 - Num.precision):
                out = out + _outer(x, x) * sqrt(v)
        return out
    D, E = root(one - A.H @ A), root(one - A @ A.H)
    blocks = [[Matrix.zeros(n) for _ in range(powers + 1)] for _ in range(powers + 1)]
    blocks[0][0], blocks[1][0] = A, D
    if powers == 1:
        blocks[0][1], blocks[1][1] = E, -A.H
    else:                                                 # the rest only moves things along
        blocks[0][powers], blocks[1][powers] = E, -A.H
        for k in range(2, powers + 1):
            blocks[k][k - 1] = one
    return _round_all(Matrix([[blocks[i][j][r, s] for j in range(powers + 1) for s in range(n)]
                              for i in range(powers + 1) for r in range(n)]))


@_more_digits
def cayley_transform(A):
    """The Cayley transform (A - i)(A + i)**-1, which makes self-adjoint operators unitary.

    Parameters
    ----------
    A : Matrix, list or number
        A square matrix, or a number.

    Returns
    -------
    Matrix or Num
        The transform. If A is self-adjoint it's unitary without the eigenvalue 1, and every such unitary matrix comes from one A.

    Raises
    ------
    ZeroDivisionError
        If -i is an eigenvalue of A.

    See Also
    --------
    cayley_rotation : Makes rotations from real antisymmetric matrices.
    deficiency_indices : For unbounded operators, the same transform says which self-adjoint extensions there are.

    Examples
    --------
    >>> cayley_transform(1), cayley_transform(Matrix([[0, 1], [1, 0]]))
    (Num('-i'), Matrix([[ 0, -i],
            [-i,  0]]))
    """
    if not isinstance(A, (Matrix, list, tuple)):
        A = Num(A)
        return (A - I) / (A + I)
    A = _square_matrix(A)
    one = Matrix.identity(A.shape[0])
    return _round_all((A - one * I) @ inverse(A + one * I))


@_more_digits
def drazin_inverse(A):
    """The Drazin inverse of a matrix: its inverse on the part where it has one, and 0 on the part where a power of it is 0.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.

    Returns
    -------
    Matrix
        The X with A X = X A, X A X = X and A**(k + 1) X = A**k, for some k. It's the same as inverse(A) if there is one.

    See Also
    --------
    pinv : Another inverse for every matrix, which fits least squares.
    riesz_projection : 1 - A X is the one for the eigenvalue 0.

    Examples
    --------
    >>> drazin_inverse(Matrix([[2, 0, 0], [0, 0, 1], [0, 0, 0]]))
    Matrix([[0.5, 0, 0],
            [  0, 0, 0],
            [  0, 0, 0]])
    """
    from ..linear_algebra.decompositions import pinv
    A = _square_matrix(A)
    power = A ** A.shape[0]
    return _round_all(power @ pinv(A ** (2 * A.shape[0] + 1)) @ power)


@_more_digits
def commutant(*matrices):
    """The commutant of some matrices: all X with A X = X A for each of them.

    Parameters
    ----------
    *matrices : Matrix
        Square matrices of the same size.

    Returns
    -------
    list of Matrix
        A basis of all those X.

    See Also
    --------
    MatrixAlgebra.commutant : As an algebra.
    CStarAlgebra.bicommutant : By von Neumann's theorem, the commutant of the commutant of a C*-algebra with 1 is itself.

    Examples
    --------
    >>> len(commutant(Matrix([[1, 0], [0, 2]])))              # the diagonal matrices
    2
    >>> commutant(Matrix([[0, 1], [0, 0]]), Matrix([[0, 0], [1, 0]]))      # by Schur's lemma
    [Matrix([[1, 0],
            [0, 1]])]
    """
    from ..linear_algebra.row_reduction import null_space
    matrices = [_square_matrix(A) for A in matrices]
    if not matrices or len({A.shape for A in matrices}) != 1:
        raise ValueError("this needs square matrices of the same size")
    n, rows = matrices[0].shape[0], []
    for A in matrices:
        for i in range(n):
            for j in range(n):                            # (A X - X A)[i, j] = 0
                row = [Num(0)] * (n * n)
                for k in range(n):
                    row[k * n + j] += A[i, k]
                    row[i * n + k] -= A[k, j]
                if any(row):
                    rows.append(row)
    if not rows:
        return [Matrix([[int((i, j) == (r, s)) for s in range(n)] for r in range(n)]) for i in range(n) for j in range(n)]
    return [Matrix([list(v)[k * n:(k + 1) * n] for k in range(n)]) for v in null_space(Matrix(rows)).basis]


def fredholm_index(A):
    """The Fredholm index: the dimension of the null space minus the number of dimensions that A misses.

    Parameters
    ----------
    A : Matrix, list or SequenceOperator
        A matrix of any shape, or a Toeplitz operator.

    Returns
    -------
    int
        The index. For a matrix it's columns minus rows, whatever is in it. So for square matrices it's always 0, and only
        operators on endlessly many dimensions make it interesting.

    See Also
    --------
    ToeplitzOperator.index : Minus the winding number of the symbol.

    Examples
    --------
    >>> fredholm_index(Matrix([[1, 2, 3], [2, 4, 6]]))
    1
    >>> fredholm_index(shift_operator()), fredholm_index(shift_operator().H)
    (-1, 1)
    """
    if hasattr(A, "index") and not isinstance(A, (Matrix, list, tuple)):
        return A.index()
    m, n = _matrix_of(A).shape
    return n - m


@_more_digits
def solve_sylvester(A, B, C):
    """Solve A X - X B = C for the matrix X.

    Parameters
    ----------
    A, B : Matrix or list
        Square matrices, of any two sizes.
    C : Matrix or list
        The right side, with as many rows as A and as many columns as B.

    Returns
    -------
    Matrix
        The solution.

    Raises
    ------
    ZeroDivisionError
        If A and B share an eigenvalue. Then there is no solution, or more than one.

    See Also
    --------
    commutant : All X with A X = X A.
    solve : For vectors.

    Notes
    -----
    With B = -A^H this is Lyapunov's equation. For C = -1 its solution is positive exactly if all solutions of x' = A x go to 0.

    Examples
    --------
    >>> solve_sylvester([[1, 0], [0, 2]], [[3]], [[4], [5]])
    Matrix([[-2],
            [-5]])
    """
    A, B, C = _square_matrix(A), _square_matrix(B), Matrix(_matrix_of(C).entries)
    m, n = A.shape[0], B.shape[0]
    if C.shape != (m, n):
        raise ValueError(f"C must have {m} rows and {n} columns")
    rows = [[(A[i, k] if j == l else Num(0)) - (B[l, j] if i == k else Num(0)) for k in range(m) for l in range(n)]
            for i in range(m) for j in range(n)]
    x = solve(Matrix(rows), Vector([C[i, j] for i in range(m) for j in range(n)]))
    return _round_all(Matrix([list(x)[i * n:(i + 1) * n] for i in range(m)]))


@_more_digits
def geometric_mean(A, B, t="1/2"):
    """The geometric mean of two positive matrices.

    Parameters
    ----------
    A, B : Matrix or list
        Positive definite matrices of the same size.
    t : number, optional
        Where to be on the way from A (0) to B (1).

    Returns
    -------
    Matrix
        ``A**(1/2) (A**(-1/2) B A**(-1/2))**t A**(1/2)``. If A and B commute it's ``A**(1 - t) B**t``.

    See Also
    --------
    sqrtm, powm : Roots and powers.

    Examples
    --------
    >>> geometric_mean([[4, 0], [0, 1]], [[9, 0], [0, 16]])
    Matrix([[6, 0],
            [0, 4]])
    """
    from ..linear_algebra.matrix_functions import powm
    A, B, t = _square_matrix(A), _square_matrix(B), _real(t, "t")
    if A.shape != B.shape or not all(M.is_hermitian() and _hermitian_eigen(M)[-1][0] > 0 for M in (A, B)):
        raise ValueError("this needs two positive definite matrices of the same size")
    R = sqrtm(A)
    S = inverse(R)
    middle = S @ B @ S
    return _round_all(R @ powm((middle + middle.H) * (Num(1) / 2), t) @ R)


def deficiency_indices(coefficients, on="(-inf, inf)"):
    """The deficiency indices of a differential operator with constant coefficients: can it be made self-adjoint?

    Parameters
    ----------
    coefficients : list
        c_0, c_1, c_2 and so on, all real, for the operator ``c_0 + c_1*P + c_2*P**2 + ...`` with the momentum ``P = -i*d/dx``. It starts
        on the smooth functions that are 0 near the ends.
    on : str or pair, optional
        The interval.

    Returns
    -------
    (int, int)
        How many solutions of ``T*u = i*u`` and of ``T*u = -i*u`` are in L^2. By von Neumann's theorem, there are self-adjoint
        extensions exactly if both are the same number n, and then there is one for each unitary n x n matrix. For
        (0, 0) there is just one.

    Raises
    ------
    ValueError
        If the coefficients aren't real, or it has no derivative in it.

    See Also
    --------
    cayley_transform : What the proof uses.
    SturmLiouvilleOperator : Such extensions, given by conditions at the ends.

    Examples
    --------
    The momentum on the line, on half of it, and on an interval, where the extensions are u(1) = exp(i*t)*u(0):

    >>> deficiency_indices([0, 1]), deficiency_indices([0, 1], "(0, inf)"), deficiency_indices([0, 1], "(0, 1)")
    ((0, 0), (1, 0), (1, 1))

    The energy -d^2/dx^2 on half of the line needs one condition at 0:

    >>> deficiency_indices([0, 0, 1], "(0, inf)")
    (1, 1)
    """
    from ..calculus.roots import polyroots
    from ..measure_theory.integrating import _as_set, _ends, _infinite
    c = [_real(x, "a coefficient") for x in coefficients]
    while c and not c[-1]:
        c.pop()
    if len(c) < 2:
        raise ValueError("this needs an operator with a derivative in it")
    ends = list(_ends(_as_set(on)))
    if len(ends) != 1:
        raise ValueError("this needs one interval")
    a, b = ends[0]
    if not _infinite(a) and not _infinite(b):
        return len(c) - 1, len(c) - 1                     # every solution is in L^2
    if _infinite(a) and _infinite(b):
        return 0, 0                                       # none of them is, as no exponential dies away on both sides
    found = []
    for value in (I, -I):                                 # u = exp(i*k*x) with p(k) = value
        roots = polyroots([Num(x) for x in reversed(c[1:])] + [c[0] - value])
        found.append(sum(1 for k in roots if (k.imag > 0) != bool(_infinite(a))))
    return tuple(found)
