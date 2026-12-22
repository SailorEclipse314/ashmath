"""Matrices, determinants, inverses and linear systems."""

from .num import Num
from .dual import _Dual
from .expressions import Expr
from .vector import Vector, _is_function

__all__ = ["Matrix", "det", "solve", "inverse"]


class Matrix:
    """A matrix of numbers: Matrix([[1, 2], [3, 4]]).

        A, B = Matrix([[1, 2], [3, 4]]), Matrix([[0, 1], [1, 0]])
        A + B, A - B, 2 * A, A / 2
        A * B  or  A @ B          # matrix product
        A * Vector(1, 1)          # matrix times vector: a Vector
        A ** 3, A ** -1           # powers (negative means inverse)
        A.T                       # transpose
        det(A), inverse(A), solve(A, Vector(5, 6))
        A[0, 1], A[0] (a row, as a Vector), A.shape
        Matrix.identity(3)
    """

    __slots__ = ("entries",)

    def __init__(self, rows):
        if isinstance(rows, Matrix):
            rows = rows.entries
        rows = [list(r) for r in rows]
        if not rows or not rows[0]:
            raise ValueError("a matrix needs at least one row and one column")
        if any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("all rows of a matrix must be the same length")
        self.entries = tuple(tuple(c if isinstance(c, (Num, _Dual, Expr)) else Num(c)
                                   for c in r) for r in rows)

    @staticmethod
    def identity(n):
        return Matrix([[1 if i == j else 0 for j in range(n)] for i in range(n)])

    @staticmethod
    def zeros(rows, cols=None):
        return Matrix([[0] * (rows if cols is None else cols) for _ in range(rows)])

    @staticmethod
    def from_columns(*columns):
        """The matrix with these vectors as its columns."""
        columns = [c if isinstance(c, Vector) else Vector(c) for c in
                   (columns[0] if len(columns) == 1 and isinstance(columns[0], (list, tuple))
                    and columns[0] and isinstance(columns[0][0], (Vector, list, tuple)) else columns)]
        return Matrix([[c[i] for c in columns] for i in range(len(columns[0]))])

    @staticmethod
    def diagonal(values, rows=None, cols=None):
        """A matrix with these values on its diagonal (rows x cols, square by default)."""
        values = list(values)
        rows = len(values) if rows is None else rows
        cols = rows if cols is None else cols
        return Matrix([[values[i] if i == j and i < len(values) else 0 for j in range(cols)]
                       for i in range(rows)])

    @property
    def H(self):
        """The conjugate transpose (the transpose, for real matrices)."""
        return Matrix([[c.conjugate() for c in r] for r in zip(*self.entries)])

    def _close(self, other):
        size = max([abs(c) for r in self.entries for c in r] + [Num(1)])
        return all(abs(a - b) <= size * Num(10) ** -(Num.precision - 5)
                   for r, s_ in zip(self.entries, other.entries) for a, b in zip(r, s_))

    def is_square(self):
        return self.shape[0] == self.shape[1]

    def is_symmetric(self):
        return self.is_square() and self._close(self.T)

    def is_hermitian(self):
        return self.is_square() and self._close(self.H)

    def is_orthogonal(self):
        """Real, with orthonormal columns: A.T A = I."""
        return self.is_square() and all(c.is_real() for r in self.entries for c in r) \
            and (self.T @ self)._close(Matrix.identity(self.shape[0]))

    def is_unitary(self):
        return self.is_square() and (self.H @ self)._close(Matrix.identity(self.shape[0]))

    def is_diagonal(self):
        return all(not c for i, r in enumerate(self.entries) for j, c in enumerate(r) if i != j)

    def is_upper_triangular(self):
        return all(not c for i, r in enumerate(self.entries) for j, c in enumerate(r) if i > j)

    def is_lower_triangular(self):
        return all(not c for i, r in enumerate(self.entries) for j, c in enumerate(r) if i < j)

    def is_positive_definite(self):
        """Hermitian with all eigenvalues positive."""
        from ..linear_algebra.decompositions import cholesky
        if not self.is_hermitian():
            return False
        try:
            cholesky(self)
            return True
        except ValueError:
            return False

    def is_invertible(self):
        from ..linear_algebra.row_reduction import rank
        return self.is_square() and rank(self) == self.shape[0]

    def rank(self):
        from ..linear_algebra.row_reduction import rank
        return rank(self)

    def rref(self):
        from ..linear_algebra.row_reduction import rref
        return rref(self)[0]

    # ---- looking inside ----

    @property
    def shape(self):
        return len(self.entries), len(self.entries[0])

    def __getitem__(self, index):
        if isinstance(index, tuple):
            i, j = index
            return self.entries[i][j]
        return Vector(self.entries[index])

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return (Vector(r) for r in self.entries)

    def column(self, j):
        return Vector([r[j] for r in self.entries])

    @property
    def T(self):
        return Matrix(list(zip(*self.entries)))

    def transpose(self):
        return self.T

    def __repr__(self):
        texts = [[str(c) for c in r] for r in self.entries]
        width = [max(len(texts[i][j]) for i in range(len(texts)))
                 for j in range(len(texts[0]))]
        lines = ["[" + ", ".join(t.rjust(w) for t, w in zip(r, width)) + "]" for r in texts]
        return "Matrix([" + (",\n        ".join(lines)) + "])"

    __str__ = __repr__

    def __eq__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.shape == other.shape and all(
            a == b for r, s in zip(self.entries, other.entries) for a, b in zip(r, s))

    __hash__ = None

    # ---- arithmetic ----

    def _same_shape(self, other, what):
        if not isinstance(other, Matrix):
            raise TypeError(f"can only {what} a matrix and a matrix")
        if other.shape != self.shape:
            raise ValueError(f"can't {what} matrices of shapes {self.shape} and {other.shape}")

    def __add__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        self._same_shape(other, "add")
        return Matrix([[a + b for a, b in zip(r, s)] for r, s in zip(self.entries, other.entries)])

    def __sub__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        self._same_shape(other, "subtract")
        return Matrix([[a - b for a, b in zip(r, s)] for r, s in zip(self.entries, other.entries)])

    def __neg__(self):
        return Matrix([[-a for a in r] for r in self.entries])

    def __pos__(self):
        return self

    def __matmul__(self, other):
        if isinstance(other, Matrix):
            n, m = self.shape
            m2, k = other.shape
            if m != m2:
                raise ValueError(f"can't multiply a {n}x{m} matrix by a {m2}x{k} matrix")
            cols = list(zip(*other.entries))
            return Matrix([[_sum_products(r, c) for c in cols] for r in self.entries])
        if isinstance(other, Vector):
            if len(other) != self.shape[1]:
                raise ValueError(f"can't multiply a {self.shape[0]}x{self.shape[1]} "
                                 f"matrix by a vector with {len(other)} parts")
            return Vector([_sum_products(r, other.parts) for r in self.entries])
        return NotImplemented

    def __rmatmul__(self, other):
        if isinstance(other, Vector):            # row vector times matrix
            return (Matrix([other.parts]) @ self)[0]
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, (Matrix, Vector)):
            return self @ other
        if _is_function(other):
            return NotImplemented
        return Matrix([[a * other for a in r] for r in self.entries])

    def __rmul__(self, other):
        if isinstance(other, Vector):
            return self.__rmatmul__(other)
        return Matrix([[other * a for a in r] for r in self.entries])

    def __truediv__(self, other):
        if isinstance(other, Matrix):
            raise TypeError("to divide by a matrix, multiply by inverse(A), or use solve(A, b)")
        return Matrix([[a / other for a in r] for r in self.entries])

    def __pow__(self, n):
        if not isinstance(n, int):
            raise TypeError("matrix powers must be whole numbers")
        rows, cols = self.shape
        if rows != cols:
            raise ValueError("only square matrices have powers")
        base = inverse(self) if n < 0 else self
        result = Matrix.identity(rows)
        n = abs(n)
        while n:
            if n & 1:
                result = result @ base
            n >>= 1
            if n:
                base = base @ base
        return result

    def trace(self):
        return sum(self.entries[i][i] for i in range(min(self.shape)))


def _sum_products(a, b):
    total = a[0] * b[0]
    for x, y in zip(a[1:], b[1:]):
        total = total + x * y
    return total


def _lu(A):
    """LU factorization with partial pivoting of a square list-of-lists.
    Returns (lu, order, sign) or raises ZeroDivisionError if singular."""
    n = len(A)
    lu = [list(r) for r in A]
    order = list(range(n))
    sign = 1
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(lu[i][k]))
        if not lu[p][k]:
            raise ZeroDivisionError("the matrix is singular (it has no inverse)")
        if p != k:
            lu[k], lu[p] = lu[p], lu[k]
            order[k], order[p] = order[p], order[k]
            sign = -sign
        pivot = lu[k][k]
        for i in range(k + 1, n):
            if lu[i][k]:
                factor = lu[i][k] / pivot
                lu[i][k] = factor
                row_i, row_k = lu[i], lu[k]
                for j in range(k + 1, n):
                    if row_k[j]:
                        row_i[j] = row_i[j] - factor * row_k[j]
    return lu, order, sign


def _lu_solve(lu, order, b):
    """Solve with a factorization from _lu; b is a list."""
    n = len(lu)
    y = [b[i] for i in order]
    for i in range(n):
        row = lu[i]
        for j in range(i):
            if row[j]:
                y[i] = y[i] - row[j] * y[j]
    for i in range(n - 1, -1, -1):
        row = lu[i]
        for j in range(i + 1, n):
            if row[j]:
                y[i] = y[i] - row[j] * y[j]
        y[i] = y[i] / row[i]
    return y


def _square(A, what):
    if not isinstance(A, Matrix):
        raise TypeError(f"{what} needs a Matrix")
    n, m = A.shape
    if n != m:
        raise ValueError(f"{what} needs a square matrix, not {n}x{m}")
    return n


def _extra_digits(f):
    """Run f() with 10 more working digits, then round back."""
    old = Num.precision
    Num.precision = old + 10
    try:
        result = f()
    finally:
        Num.precision = old
    return result


def _rounded(x):
    if isinstance(x, Num):
        return x + 0                     # rounds to the current precision
    if isinstance(x, Vector):
        return Vector([_rounded(c) for c in x])
    if isinstance(x, Matrix):
        return Matrix([[_rounded(c) for c in r] for r in x.entries])
    return x


def det(A):
    """The determinant of a square matrix."""
    from ..linear_algebra.linear_maps import _matrix_of
    A = _matrix_of(A)
    _square(A, "det")

    def work():
        try:
            lu, order, sign = _lu([list(r) for r in A.entries])
        except ZeroDivisionError:
            return Num(0)
        total = Num(sign)
        for i in range(len(lu)):
            total = total * lu[i][i]
        return total
    return _rounded(_extra_digits(work))


def solve(A, b):
    """Solve A x = b for x. b is a Vector (or a Matrix, column by column)."""
    from ..linear_algebra.linear_maps import _matrix_of
    A = _matrix_of(A)
    n = _square(A, "solve")
    if isinstance(b, (list, tuple)):
        b = Vector(b)
    if isinstance(b, Vector):
        if len(b) != n:
            raise ValueError(f"b has {len(b)} parts but A is {n}x{n}")
        return _rounded(_extra_digits(
            lambda: Vector(_lu_solve(*_lu([list(r) for r in A.entries])[:2], list(b)))))
    if isinstance(b, Matrix):
        if b.shape[0] != n:
            raise ValueError(f"b has {b.shape[0]} rows but A is {n}x{n}")

        def work():
            lu, order, _ = _lu([list(r) for r in A.entries])
            cols = [_lu_solve(lu, order, [r[j] for r in b.entries]) for j in range(b.shape[1])]
            return Matrix(list(zip(*cols)))
        return _rounded(_extra_digits(work))
    raise TypeError("b must be a Vector or a Matrix")


def inverse(A):
    """The inverse of a square matrix."""
    from ..linear_algebra.linear_maps import _matrix_of
    A = _matrix_of(A)
    n = _square(A, "inverse")
    return solve(A, Matrix.identity(n))


def _mat_mul(A, B):
    n, m, k = len(A), len(B), len(B[0])
    return [[sum((A[i][l] * B[l][j] for l in range(m) if A[i][l]), Num(0)) for j in range(k)]
            for i in range(n)]


def _mat_vec(A, v):
    return [sum((a * b for a, b in zip(row, v) if a), Num(0)) for row in A]
