"""How far off an answer can be, and answers with proof."""

from ..core.interval import Interval
from ..core.matrix import _from_float, inverse, Matrix
from ..core.num import Num
from ..core.vector import Vector
from .iterative import _dot
from .sparse import _as_sparse, _MoreDigits, _numbers, _times, _vector, SparseLU, SparseMatrix

__all__ = ["condition_estimate", "solution_errors", "SolutionErrors", "refined_solve", "proven_solve", "proven_eigenvalues"]


def _sum_norm(v, zero):
    return sum(map(abs, v), zero.real)


def _inverse_norm(solve, adjoint, n, zero):
    """About the 1-norm of the inverse (Hager and Higham), from below. It looks for the unit vector that grows most."""
    best = zero.real
    x, seen = [(zero + 1) / n] * n, set()
    for _ in range(5):
        y = solve(x)
        size = _sum_norm(y, zero)
        if size <= best and seen:
            break
        best = max(best, size)
        z = adjoint([v / abs(v) if v else zero + 1 for v in y])
        j = max(range(n), key=lambda i: abs(z[i]))
        if j in seen or seen and abs(z[j]) <= abs(_dot(z, x, zero)):
            break
        seen.add(j)
        x = [zero] * n
        x[j] = zero + 1
    if n > 1:                                       # against matrices that fool the search
        x = [(-1)**i * (1 + (zero + i) / (n - 1)) for i in range(n)]
        best = max(best, 2 * _sum_norm(solve(x), zero) / (3 * n))
    return best


def condition_estimate(A):
    """About how much a sparse matrix can magnify errors, without working out its inverse.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.

    Returns
    -------
    Num
        About the 1-norm of A times that of its inverse. It is never too large, and hardly ever more than 3 times too small.

    Raises
    ------
    ZeroDivisionError
        If the matrix has no inverse.
    ValueError
        If it isn't square.

    See Also
    --------
    cond : The exact one for the 2-norm, for ordinary matrices.
    solution_errors : The error of one answer.

    Notes
    -----
    If it's about ``10**k``, solving A x = b can lose about k digits.

    Examples
    --------
    >>> condition_estimate([[1, 2], [3, 4]])
    Num('21')
    >>> A = Matrix([[1, 2], [3, 4]])
    >>> norm(A, 1) * norm(inverse(A), 1)
    Num('21')
    """
    A = _as_sparse(A)
    F = SparseLU(A)
    zero = 0.0 if A.is_fast else Num(0)
    with _MoreDigits(0 if A.is_fast else 10):
        v = _inverse_norm(F._solve, F._solve_adjoint, A.shape[0], zero)
        v = A.norm(1) * (_from_float(v) if A.is_fast else v)
    return v + 0


class SolutionErrors:
    """How good an answer x of A x = b is, as solution_errors gives it.

    Parameters
    ----------
    residual : Num
        The largest number in b - A x.
    backward : Num
        x is the exact answer after changing each number in A and b by at most this share of it. As small as the rounding means that
        no method can do better.
    condition : Num
        How much such changes can grow.
    bound : Num
        No number in x is wrong by more than about this share of the largest one.

    See Also
    --------
    solution_errors : Gives this.

    Examples
    --------
    >>> solution_errors([[2, 0], [0, 4]], [2, 4], ["1.001", 1])
    <errors: residual 0.002, backward error 0.0005, at most about 0.001 of x is wrong>
    """

    def __init__(self, residual, backward, condition, bound):
        self.residual, self.backward, self.condition, self.bound = residual, backward, condition, bound

    def __repr__(self):
        return f"<errors: residual {self.residual:.1}, backward error {self.backward:.1}, at most about {self.bound:.1} of x is wrong>"


def solution_errors(A, b, x):
    """How wrong an answer x of A x = b can be.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.
    b : Vector or list
        The right side.
    x : Vector, list or IterativeSolution
        The answer to look at.

    Returns
    -------
    SolutionErrors
        With .residual, .backward, .condition and .bound.

    Raises
    ------
    ZeroDivisionError
        If the matrix has no inverse.
    ValueError
        If the sizes don't fit.

    See Also
    --------
    proven_solve : Bounds that are sure to hold.
    refined_solve : Makes the answer better.

    Notes
    -----
    A small b - A x doesn't mean that x is right. For a matrix that is close to one without an inverse, very different x fit almost
    equally well. The bound takes that into account. It comes from an estimate of the inverse, which is hardly ever too small.

    Examples
    --------
    The residual is small, but x is wrong by half of its size. The exact answer is (1, 1):

    >>> A = [[1, 1], [1, "1.0001"]]
    >>> e = solution_errors(A, [2, "2.0001"], [2, 0])
    >>> e.residual, round(e.bound, 3)
    (Num('0.0001'), Num('0.5'))
    """
    A = _as_sparse(A, fast=False)
    n = A.shape[0]
    F = SparseLU(A)
    b, x = _numbers(b, n, False), _numbers(getattr(x, "x", x), n, False, "x")
    zero = Num(0)
    with _MoreDigits(Num.precision):
        r = [u - v for u, v in zip(b, _times(A._rows, x, zero))]
    with _MoreDigits(10):
        size = [sum([abs(v) * abs(x[j]) for j, v in row.items()], zero) + abs(c) for row, c in zip(A._rows, b)]
        backward = max((abs(u) / s if s else zero for u, s in zip(r, size)), default=zero)
        largest = max(map(abs, x)) or Num(1)

        def worst(weights):
            """The largest number in |A**-1| w, as the 1-norm of the inverse of the matrix A^H / w."""
            return _inverse_norm(lambda v: [w * u for w, u in zip(weights, F._solve_adjoint(v))],
                                 lambda v: F._solve([w * u for w, u in zip(weights, v)]), n, zero)
        condition = worst(size) / largest
        bound = worst([abs(u) for u in r]) / largest
    return SolutionErrors(max(map(abs, r)) + 0, backward + 0, condition + 0, bound + 0)


def refined_solve(A, b, precision=None):
    """Solve A x = b to all digits, but take the matrix apart only with fast floats.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix. Its condition number must be below about ``10**13``.
    b : Vector or list
        The right side.
    precision : int, optional
        How many digits. Num.precision if you leave it out.

    Returns
    -------
    Vector
        x.

    Raises
    ------
    ArithmeticError
        If floats aren't good enough to begin with. Then A.solve(b) works.
    ZeroDivisionError
        If the matrix seems to have no inverse.
    ValueError
        If the sizes don't fit.

    See Also
    --------
    SparseMatrix.solve : Uses all digits from the start.
    solution_errors : How good an answer is.

    Notes
    -----
    This is iterative refinement: it solves A d = b - A x for what is still missing, and adds d to x. Each round brings about 16
    digits less those that the condition number costs. For large matrices it is many times faster than SparseMatrix.solve.

    Examples
    --------
    >>> A = SparseMatrix.grid_laplacian(20, 20)
    >>> x = refined_solve(A, [1]*400)
    >>> abs(x[0] - A.solve([1]*400)[0]) < Num("1e-48")
    True
    """
    from ..core.precision import _whole_number
    A = _as_sparse(A, fast=False)
    n, zero = A.shape[0], Num(0)
    digits = Num.precision if precision is None else _whole_number(precision, "precision")
    if digits < 1:
        raise ValueError("precision must be 1 or more")
    b = _numbers(b, n, False)
    F = SparseLU(SparseMatrix(A, fast=True))
    old = Num.precision
    Num.precision = digits + 20
    try:
        x, r, last = [zero] * n, b, None
        while True:
            size = max(map(abs, r))
            if not size:
                break
            # the exponents of floats only go so far, so the rest is made about 1 first
            d = [_from_any(v) * size for v in F._solve([_plain(v / size) for v in r])]
            x = [u + v for u, v in zip(x, d)]
            step, whole = max(map(abs, d)), max(map(abs, x))
            if step <= whole * Num(10)**-(digits + 3):
                break
            if last is not None and step > last / 4:
                raise ArithmeticError("the matrix is too close to one without an inverse for floats. Use A.solve(b)")
            last = step
            r = [u - v for u, v in zip(b, _times(A._rows, x, zero))]
    finally:
        Num.precision = digits
    try:
        return _vector(x, False)
    finally:
        Num.precision = old


def _plain(v):
    return float(v) if v.is_real() else complex(v)


def _from_any(v):
    """A float as a Num. Its last digits don't matter here."""
    return _from_float(v)


# ---------------------------------------------------------------------------
# With proof
# ---------------------------------------------------------------------------

def _intervals(rows, what):
    """Rows of numbers or Intervals as rows of Intervals."""
    if isinstance(rows, SparseMatrix):
        rows = rows.to_matrix()
    if isinstance(rows, Matrix):
        rows = rows.entries
    rows = [list(r) for r in rows]
    if not rows or any(len(r) != len(rows) for r in rows):
        raise ValueError(f"{what} must be square")
    return [[_interval(v) for v in r] for r in rows]


def _interval(v):
    if isinstance(v, Interval):
        return v
    v = Num(v)
    if not v.is_real():
        raise ValueError("this needs real numbers")
    return Interval(v)


def _middle(v):
    return v.midpoint


def _most(v):
    """The largest absolute value in an Interval."""
    return max(abs(v.lower), abs(v.upper))


def _up(numbers):
    """A bound from above for the sum of numbers that are 0 or more."""
    total = Interval(0)
    for v in numbers:
        total = total + Interval(v)
    return total.upper


def proven_solve(A, b):
    """Solve A x = b with intervals that are sure to hold the exact answer.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix of real numbers, or a list of rows that can have Intervals in them.
    b : Vector or list
        The right side, also with Intervals if you like.

    Returns
    -------
    list of Interval
        One for each unknown. With Intervals in A or b, they hold the answers for all numbers in these.

    Raises
    ------
    ArithmeticError
        If it can't be proven that A has an inverse. That can be because it has none, or its Intervals are too wide.
    ValueError
        If the sizes don't fit, or there are complex numbers.

    See Also
    --------
    solve : Without proof.
    proven_roots : For equations that aren't linear.

    Notes
    -----
    This also proves that A has an inverse. With an approximate inverse R, all sums of absolute values in the rows of 1 - R A are
    at most some q below 1. Then no number in x is further away from an approximate answer y than the largest number in
    R (b - A y), divided by 1 - q. All of that is worked out with Intervals, so rounding errors are included.

    Examples
    --------
    >>> x = proven_solve([[3, 1], [1, 2]], [1, 1])
    >>> Num("0.2") in x[0], x[0].width < Num("1e-48")
    (True, True)

    Numbers that are only known roughly:

    >>> x = proven_solve([[Interval("1.9", "2.1"), 0], [0, 4]], [1, Interval(1, 2)])
    >>> x[0].lower < Num(1)/Num("2.1"), x[0].upper < Num("0.56")
    (True, True)
    """
    b = list(b)
    with _MoreDigits(10):
        A = _intervals(A, "A")
        n = len(A)
        if len(b) != n:
            raise ValueError(f"b has {len(b)} parts, but it needs {n}")
        b = [_interval(v) for v in b]
        middle = Matrix([[_middle(v) for v in row] for row in A])
        try:
            R = inverse(middle).entries
        except ZeroDivisionError:
            raise ArithmeticError("this matrix seems to have no inverse") from None
        y = [sum((r * _middle(v) for r, v in zip(row, b)), Num(0)) for row in R]
        rest = [v - _row_times(row, y) for row, v in zip(A, b)]
        gap = [_most(_row_times(rest, row)) for row in R]
        columns = list(zip(*A))
        q = max(_up([_most((1 if i == j else 0) - _row_times(column, row)) for j, column in enumerate(columns)]) for i, row in enumerate(R))
        if not q < 1:
            raise ArithmeticError("couldn't prove that this matrix has an inverse. It may have none, or be known too roughly")
        # |x - y| <= |R rest| + |1 - R A| |x - y|, and the largest |x - y| is at most max(gap)/(1 - q)
        most = (Interval(max(gap)) / (1 - Interval(q))).upper
        out = []
        for i, row in enumerate(R):
            own = _up([_most((1 if i == j else 0) - _row_times(column, row)) for j, column in enumerate(columns)])
            r = (Interval(gap[i]) + Interval(own) * most).upper
            out.append((Interval(y[i]) - r).lower), out.append((Interval(y[i]) + r).upper)
    return [Interval(out[2 * i], out[2 * i + 1]) + 0 for i in range(n)]


def _row_times(intervals, numbers):
    total = Interval(0)
    for a, v in zip(intervals, numbers):
        if v:
            total = total + a * v
    return total


def proven_eigenvalues(A):
    """All eigenvalues of a real symmetric matrix, as intervals that are sure to hold them.

    Parameters
    ----------
    A : Matrix, SparseMatrix or list
        A symmetric matrix of real numbers.

    Returns
    -------
    list of Interval
        The smallest first. Each holds the eigenvalue at that place, so one that comes twice is there twice.

    Raises
    ------
    ArithmeticError
        If the approximate eigenvectors aren't good enough for a proof. More digits help.
    ValueError
        If the matrix isn't exactly symmetric, or not real.

    See Also
    --------
    eigenvalues : Without proof.
    gershgorin_disks : Rough bounds without any work.

    Notes
    -----
    With approximate eigenvectors as the columns of X, the matrix ``X.T A X`` is almost diagonal and ``X.T X`` is almost 1. Ostrowski's
    and Weyl's theorems then say how far the eigenvalues can be from that diagonal.

    Examples
    --------
    >>> low, high = proven_eigenvalues([[2, 1], [1, 2]])
    >>> 1 in low, 3 in high, high.width < Num("1e-45")
    (True, True, True)
    """
    from ..operator_theory.finite_operators import _hermitian_eigen
    with _MoreDigits(15):
        A = _intervals(A, "A")
        n = len(A)
        if any(v.lower != v.upper for row in A for v in row) or \
                any(A[i][j].lower != A[j][i].lower for i in range(n) for j in range(i)):
            raise ValueError("this needs a symmetric matrix of exact real numbers")
        # by (eigenvalue, vector), the smallest first
        pairs = sorted(((v.real, [Num(c).real for c in x]) for v, x in
                        _hermitian_eigen(Matrix([[v.lower for v in row] for row in A]))), key=lambda t: t[0])
        X = [x for _, x in pairs]
        moved = [[_row_times(row, x) for row in A] for x in X]                     # A x for each x
        gram, small = Num(0), Num(0)
        for i, x in enumerate(X):
            row, other = [], []
            for j, y in enumerate(X):
                row.append(_most(_row_times([Interval(v) for v in x], y) - (1 if i == j else 0)))
                other.append(_most(_row_times(moved[j], x) - (pairs[i][0] if i == j else 0)))
            gram, small = max(gram, _up(row)), max(small, _up(other))
        if not gram < 1:
            raise ArithmeticError("the approximate eigenvectors aren't good enough. Raise Num.precision")
        # the k-th eigenvalue of X.T A X is within small of pairs[k], and between (1 - gram) and (1 + gram) times that of A
        out = []
        for v, _ in pairs:
            near = Interval(v) + Interval(-small, small)
            ends = near / Interval((1 - Interval(gram)).lower, (1 + Interval(gram)).upper)
            out.append(ends)
    return [v + 0 for v in out]
