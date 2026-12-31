"""Matrices that are a product of a tall and a wide one."""

from ..core.matrix import _to_float, Matrix, solve
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector
from ..linear_algebra.linear_maps import _matrix_of
from ..numerical_algebra.sparse import SparseMatrix
from .plain_lists import _columns, _digits, _dot, _enough, _length, _matrix, _numbers, _orthogonal, _out, _out_vector, _singular, _tolerance

__all__ = ["LowRankMatrix", "cross_approximation", "solve_with_low_rank"]


def _crossed(row, column, n, m, tolerance, most, zero, first=0, careful=0):
    """(columns u, rows v, pivots) of a sum of u v that is close to the matrix, from only some of its rows and columns (adaptive cross approximation). row(i) and column(j) give
    those of the matrix. The pivots are the places (i, j) that it chose. With careful > 0 it looks for numbers that are the largest
    in both their row and column, and only stops after that many rows with nothing new."""
    us, vs, pivots, size = [], [], [], zero
    left_rows = set(range(n))
    i, quiet = first, 0
    half = 0.5 if isinstance(zero, float) else Num("0.5")
    patience = careful or 3
    noise = 1e-15 if isinstance(zero, float) else Num(10) ** (1 - Num.precision)

    def rest(line, k, across):
        """What is left of row k, or of column k. Where it is no more than rounding it counts as 0."""
        biggest = max(map(abs, line))
        for u, v in zip(us, vs):
            if not across:
                u, v = v, u
            f = u[k]
            if f:
                line = [a - f * b for a, b in zip(line, v)]
        for place in pivots:
            line[place[across]] = zero                    # it is 0 there without rounding
        limit = noise * biggest
        return [a if abs(a) > limit else zero for a in line]

    while left_rows and len(us) < most and quiet < patience:
        left_rows.discard(i)
        r = rest(list(row(i)), i, True)
        j = max(range(m), key=lambda j: abs(r[j]))
        if not r[j]:                                      # nothing is left in this row
            quiet += 1
            if left_rows:
                i = _spread_row(left_rows, n, quiet)
            continue
        c = rest(list(column(j)), j, False)
        start = i
        for _ in range(4 if careful else 0):
            better = max(range(n), key=lambda i: abs(c[i]))
            if abs(c[better]) <= abs(c[i]):
                break
            i = better
            r = rest(list(row(i)), i, True)
            other = max(range(m), key=lambda j: abs(r[j]))
            if other == j:
                break
            j = other
            c = rest(list(column(j)), j, False)
        if not r[j] or not c[i]:
            quiet += 1
            if left_rows:
                i = _spread_row(left_rows, n, quiet)
            continue
        v = [a / r[j] for a in r]
        big = _length(c, zero) * _length(v, zero)
        if big <= tolerance * size ** half:
            quiet += 1
            if left_rows:
                i = max(left_rows, key=lambda i: abs(c[i])) if quiet < 2 else _spread_row(left_rows, n, quiet)
            continue
        size = size + big ** 2 + 2 * abs(sum([abs(_dot(u, c, zero)) * abs(_dot(w, v, zero)) for u, w in zip(us, vs)], zero))
        us.append(c)
        vs.append(v)
        pivots.append((i, j))
        if i != start:                                    # that row still has something of its own
            left_rows.discard(i)
            left_rows.add(start)
        quiet = 0
        if left_rows:
            i = max(left_rows, key=lambda i: abs(c[i]))
    return us, vs, pivots


def _spread_row(left, n, k):
    """A row that was not looked at, somewhere else each time."""
    goal = (k * 382 % 1000) * n // 1000
    return min(left, key=lambda i: abs(i - goal))


def _shortest(us, vs, goal, zero, most=None):
    """The sum of u v with as few terms as possible, where goal is the error that is allowed. Afterwards the v are orthonormal, and the u orthogonal."""
    if not us:
        return us, vs
    qu, ru = _orthogonal(us, zero)
    qv, rv = _orthogonal([[x.conjugate() for x in v] for v in vs], zero)
    # sum u v = Qu Ru Rv^H Qv^H
    core = [[sum([ru[i][k] * rv[j][k].conjugate() for k in range(len(us))], zero) for i in range(len(qu))] for j in range(len(qv))]
    if not core or not core[0]:
        return [], []
    a, s, b = _singular(core, zero)
    noise = _tolerance(15, True) if isinstance(zero, float) else Num(10) ** (1 - Num.precision)
    noise = noise * _length([_length(r, zero) for r in ru], zero) * _length([_length(r, zero) for r in rv], zero)
    keep = _enough(s, max(goal * _length(s, zero), noise), zero)
    if most is not None:
        keep = min(keep, most)
    new_u = [[sum([a[k][i] * qu[i][x] for i in range(len(qu))], zero) * s[k] for x in range(len(us[0]))] for k in range(keep)]
    new_v = [[sum([b[k][j].conjugate() * qv[j][y].conjugate() for j in range(len(qv))], zero) for y in range(len(vs[0]))] for k in range(keep)]
    return new_u, new_v


def cross_approximation(entry, rows, columns, precision=10, rank=None, fast=None):
    """A matrix of low rank that is close to a large one, from only a few of its rows and columns.

    Parameters
    ----------
    entry : function
        entry(i, j) gives the number in row i and column j. Both count from 0.
    rows, columns : int
        The size of the matrix.
    precision : int, optional
        How many digits should be right, compared with the size of the whole matrix.
    rank : int, optional
        The highest rank that the answer may have.
    fast : bool, optional
        Use ordinary floats. If you leave it out, that depends on whether they have enough digits.

    Returns
    -------
    LowRankMatrix
        It has about the numbers of the matrix.

    Raises
    ------
    ValueError
        If a size or the precision is below 1.

    See Also
    --------
    LowRankMatrix.from_matrix : When you have all the numbers. That is safer.
    HierarchicalMatrix : For matrices where only parts have a low rank.

    Notes
    -----
    It takes a row, looks for its largest number, takes that column, looks for its largest number, and so on (adaptive cross approximation). For rank r it only sees about r rows
    and r columns. So it works very well for smooth matrices, but it can't know about a large number in a place where it never looked.

    Examples
    --------
    >>> A = cross_approximation(lambda i, j: 1/Num(i + j + 100), 1000, 1000)
    >>> A
    <1000x1000 matrix of rank 11, 22000 numbers instead of 1000000>
    >>> abs(A[500, 700] - Num(1)/1300) < Num("1e-12")
    True
    """
    if not callable(entry):
        raise TypeError("cross_approximation needs a function that gives the number at (i, j)")
    n, m = _whole_number(rows, "rows"), _whole_number(columns, "columns")
    if n < 1 or m < 1:
        raise ValueError("a matrix needs at least one row and one column")
    precision, fast = _digits(precision, fast)
    zero, old = 0.0 if fast else Num(0), Num.precision
    if not fast:
        Num.precision = max(old, precision) + 10
    try:
        number = _to_float if fast else Num
        most = min(n, m) if rank is None else _whole_number(rank, "rank") + 5
        us, vs, _ = _crossed(lambda i: [number(entry(i, j)) for j in range(m)], lambda j: [number(entry(i, j)) for i in range(n)], n, m, _tolerance(precision, fast) / 10, most, zero)
        us, vs = _shortest(us, vs, _tolerance(precision, fast), zero, rank)
    finally:
        Num.precision = old
    return LowRankMatrix._make(us, vs, (n, m), fast)


class LowRankMatrix:
    """A matrix that is kept as the product of a tall and a wide one, U @ V, which can take far less memory.

    Parameters
    ----------
    U : Matrix
        A matrix with few columns.
    V : Matrix
        A matrix with as many rows as U has columns.

    Raises
    ------
    ValueError
        If the sizes don't fit.

    See Also
    --------
    cross_approximation : Finds one without looking at the whole matrix.
    svd : The singular values say which rank is enough.
    solve_with_low_rank : Equations with such a matrix added.

    Notes
    -----
    For such matrices A and B of the same size and a number k, ``A + B``, ``A - B``, ``k*A``, ``A.T``, ``A.H``, ``A @ B``, ``A @ v`` and A[i, j] work. The rank of a sum is the
    sum of the ranks, and `LowRankMatrix.shortened` makes it as small as possible.

    Examples
    --------
    >>> A = LowRankMatrix(Matrix([[1], [2], [3]]), Matrix([[1, 0, 2, 0]]))
    >>> A
    <3x4 matrix of rank 1, 7 numbers instead of 12>
    >>> A @ Vector(1, 1, 1, 1)
    Vector(3, 6, 9)
    >>> (A + A).rank, (A + A).shortened().rank
    (2, 1)
    """

    __slots__ = ("_us", "_vs", "_shape", "_fast")

    def __init__(self, U, V):
        U, V = _matrix_of(U, fast=None), _matrix_of(V, fast=None)
        if U.shape[1] != V.shape[0]:
            raise ValueError(f"U has {U.shape[1]} columns, but V has {V.shape[0]} rows")
        fast = U.is_fast or V.is_fast
        self._us, self._vs, self._shape, self._fast = _columns(U, fast), _columns(V.T, fast), (U.shape[0], V.shape[1]), fast

    @classmethod
    def _make(cls, us, vs, shape, fast):
        self = object.__new__(cls)
        self._us, self._vs, self._shape, self._fast = us, vs, shape, fast
        return self

    @classmethod
    def from_matrix(cls, A, precision=10, rank=None):
        """The matrix of the lowest rank that is so close to A that this many digits are right, compared with the size of all of A. Or the closest one of a rank that you
        choose. By a theorem of Eckart and Young nothing of the same rank is closer.

        >>> H = Matrix([[1/Num(i + j + 1) for j in range(40)] for i in range(40)])
        >>> LowRankMatrix.from_matrix(H, precision=6)
        <40x40 matrix of rank 8, 640 numbers instead of 1600>
        """
        A = _matrix_of(A, fast=None)
        fast = A.is_fast
        zero, columns = 0.0 if fast else Num(0), _columns(A, fast)
        precision = _whole_number(precision, "precision")
        if rank is not None and _whole_number(rank, "rank") < 1:
            raise ValueError("the rank must be 1 or more")
        q, r = _orthogonal(columns, zero)
        if not q:
            return cls._make([], [], A.shape, fast)
        goal = zero if rank is not None else _tolerance(precision, fast)
        us, vs = _shortest(q, r, goal, zero, rank)
        return cls._make(us, vs, A.shape, fast)

    @property
    def shape(self):
        """(rows, columns)."""
        return self._shape

    @property
    def rank(self):
        """How many columns U has. The true rank can be lower."""
        return len(self._us)

    @property
    def is_fast(self):
        """Does it use ordinary floats?"""
        return self._fast

    @property
    def count(self):
        """How many numbers it keeps."""
        return self.rank * sum(self._shape)

    @property
    def U(self):
        """The tall matrix."""
        return _matrix(self._us or [[0] * self._shape[0]], self._fast)

    @property
    def V(self):
        """The wide matrix."""
        return Matrix(self._vs or [[0] * self._shape[1]], fast=self._fast)

    def _zero(self):
        return 0.0 if self._fast else Num(0)

    def _alike(self, other):
        """Both with floats or both with Nums."""
        def fast(A):
            return A if A._fast else A._make([list(map(_to_float, u)) for u in A._us], [list(map(_to_float, v)) for v in A._vs], A._shape, True)
        return (self, other) if self._fast == other._fast else (fast(self), fast(other))

    def shortened(self, precision=None, rank=None):
        """The same with a rank that is as low as possible, if this many digits are enough, or of at most this rank. Without a precision it only leaves out what is rounding."""
        zero = self._zero()
        goal = _tolerance(_whole_number(precision, "precision"), self._fast) if precision is not None else 1e-14 if self._fast else Num(10) ** (5 - Num.precision)
        us, vs = _shortest(self._us, self._vs, goal, zero, None if rank is None else _whole_number(rank, "rank"))
        return self._make(us, vs, self._shape, self._fast)

    def norm(self):
        """The root of the sum of the squares of all numbers."""
        zero = self._zero()
        total = sum([_dot(u, w, zero) * _dot(v, x, zero) for u, v in zip(self._us, self._vs) for w, x in zip(self._us, self._vs)], zero)
        return _out(abs(total) ** (0.5 if self._fast else Num("0.5")), self._fast)

    def trace(self):
        """The sum of the diagonal."""
        return _out(sum([a * b for u, v in zip(self._us, self._vs) for a, b in zip(u, v)], self._zero()), self._fast)

    def to_matrix(self):
        """All the numbers, as a Matrix."""
        if not self._us:
            return Matrix([[0] * self._shape[1]] * self._shape[0], fast=self._fast)
        return self.U @ self.V

    def __getitem__(self, place):
        try:
            i, j = place
        except TypeError:
            raise TypeError("use A[i, j] for one number") from None
        if not (-self._shape[0] <= i < self._shape[0] and -self._shape[1] <= j < self._shape[1]):
            raise IndexError(f"there is no place ({i}, {j})")
        return _out(sum([u[i] * v[j] for u, v in zip(self._us, self._vs)], self._zero()), self._fast)

    @property
    def T(self):
        """The transpose."""
        return self._make(self._vs, self._us, self._shape[::-1], self._fast)

    @property
    def H(self):
        """The conjugate transpose."""
        return self._make(*[[[x.conjugate() for x in c] for c in some] for some in (self._vs, self._us)], self._shape[::-1], self._fast)

    def __add__(self, other):
        if not isinstance(other, LowRankMatrix):
            return NotImplemented
        if self._shape != other._shape:
            raise ValueError(f"the shapes {self._shape} and {other._shape} don't fit")
        a, b = self._alike(other)
        return self._make(a._us + b._us, a._vs + b._vs, self._shape, a._fast)

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other if isinstance(other, LowRankMatrix) else NotImplemented

    def __mul__(self, k):
        if isinstance(k, (LowRankMatrix, Matrix, Vector)):
            return self @ k
        if not isinstance(k, (int, float, complex, Num)):
            return NotImplemented
        k = _to_float(k) if self._fast else Num(k)
        return self._make([[k * x for x in u] for u in self._us], self._vs, self._shape, self._fast)

    __rmul__ = __mul__

    def __truediv__(self, k):
        return self * (1 / Num(k))

    def _times(self, x):
        zero, out = self._zero(), [self._zero()] * self._shape[0]
        for u, v in zip(self._us, self._vs):
            k = sum([a * b for a, b in zip(v, x)], zero)
            out = [a + k * b for a, b in zip(out, u)]
        return out

    def __matmul__(self, other):
        n, m = self._shape
        if isinstance(other, (Vector, list, tuple)):
            return _out_vector(self._times(_numbers(other, m, self._fast)), self._fast)
        if isinstance(other, Matrix):
            if other.shape[0] != m:
                raise ValueError(f"can't multiply a {n}x{m} matrix by a {other.shape[0]}x{other.shape[1]} matrix")
            return LowRankMatrix(self.U, self.V @ other)
        if not isinstance(other, LowRankMatrix):
            return NotImplemented
        if other._shape[0] != m:
            raise ValueError(f"can't multiply a {n}x{m} matrix by a {other._shape[0]}x{other._shape[1]} matrix")
        a, b = self._alike(other)
        zero = a._zero()
        middle = [[sum([x * y for x, y in zip(v, u)], zero) for v in a._vs] for u in b._us]             # its columns
        us = [[sum([k * u[i] for k, u in zip(c, a._us)], zero) for i in range(n)] for c in middle]
        return self._make(us, b._vs, (n, other._shape[1]), a._fast)

    def __repr__(self):
        n, m = self._shape
        return f"<{n}x{m} matrix of rank {self.rank}, {self.count} numbers instead of {n * m}>"


def solve_with_low_rank(A, L, b):
    """Solve (A + L) x = b, where A is easy to solve with and L has a low rank.

    Parameters
    ----------
    A : SparseMatrix, Matrix, object with a solve method, or function
        A square matrix, the factors of one, such as ``A.lu()`` of a SparseMatrix, or a function that gives the solution of A x = b for a Vector b.
    L : LowRankMatrix
        What is added to it.
    b : Vector or list
        The right side.

    Returns
    -------
    Vector
        x.

    Raises
    ------
    ZeroDivisionError
        If A or A + L has no inverse.
    ValueError
        If the sizes don't fit.

    See Also
    --------
    SparseMatrix.lu : Keeps the work for many right sides.
    LowRankMatrix : Makes L.

    Notes
    -----
    This is the Woodbury formula. It solves with A once for each unit of the rank of L and once more for b, and then a small system with as many unknowns as the rank. A itself
    needs an inverse, also if A + L has one without that.

    Examples
    --------
    A chain where the first and the last point are also connected:

    >>> A = SparseMatrix.diagonals({-1: -1, 0: 3, 1: -1}, 100)
    >>> ends = Matrix([[1] + [0]*99, [0]*99 + [1]])
    >>> L = LowRankMatrix(ends.T, Matrix([[0]*99 + [-1], [-1] + [0]*99]))
    >>> x = solve_with_low_rank(A.lu(), L, [1]*100)
    >>> x[0], x[50]
    (1, 1)
    """
    if not isinstance(L, LowRankMatrix):
        raise TypeError("L must be a LowRankMatrix")
    b = b if isinstance(b, Vector) else Vector(list(b))
    n = len(b)
    if L.shape != (n, n):
        raise ValueError(f"L is {L.shape[0]}x{L.shape[1]}, but b has {n} parts")
    old, Num.precision = Num.precision, Num.precision + 10
    try:
        if isinstance(A, (list, tuple)):
            A = Matrix(A)
        if isinstance(A, SparseMatrix):
            A = A.lu()
        if isinstance(A, Matrix):
            if A.shape != (n, n):
                raise ValueError(f"A is {A.shape[0]}x{A.shape[1]}, but b has {n} parts")

            def easy(v, A=A):
                return solve(A, v)
        elif hasattr(A, "solve"):
            easy = A.solve
        elif callable(A):
            easy = A
        else:
            raise TypeError("A must be a matrix, something that solve or lu gave you, or a function")
        x = easy(b)
        if not L.rank:
            found = x
        else:
            us = [easy(L.U.column(k)) for k in range(L.rank)]
            V = L.V
            small = Matrix([[sum((p * q for p, q in zip(V[i], us[j])), Num(int(i == j))) for j in range(L.rank)] for i in range(L.rank)])
            k = solve(small, V @ x)
            found = x - Matrix.from_columns(us) @ k
    finally:
        Num.precision = old
    return Vector([v + 0 for v in found])
