"""Matrices, determinants, inverses and linear systems."""

from .num import Num
from .dual import _Dual
from .expressions import Expr
from .precision import _log10_size
from .vector import Vector, _is_function
from .floats import Floats

try:
    from .. import _native
    _native.matrix_multiply
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["Matrix", "det", "solve", "inverse"]


class Matrix:
    """A matrix of numbers: Matrix([[1, 2], [3, 4]]).

        A, B = Matrix([[1, 2], [3, 4]]), Matrix([[0, 1], [1, 0]])
        A + B, A - B, 2 * A, A / 2
        A * B  or  A @ B          # matrix product
        A * Vector(1, 1)          # matrix times vector: a Vector
        A ** 3, A ** -1           # powers (negative means inverse)
        A ** 0.5                  # other powers work too, see powm
        A.T                       # transpose
        det(A), inverse(A), solve(A, Vector(5, 6))
        A[0, 1], A[0] (a row, as a Vector), A.shape
        Matrix.identity(3)

    For big jobs where 15 digits are enough, Matrix(rows, fast=True) uses
    ordinary floats, whatever Num.precision is. That's much faster for + - * @,
    powers, det, solve, inverse and eigenvalues, and their results are fast
    matrices too, also when only one of the matrices was fast. Numbers you
    take out are Nums again, rounded to 15 digits. All other functions work,
    but at their usual speed. Matrix(A, fast=False) turns A back.
    """

    __slots__ = ("_entries", "_floats")

    def __init__(self, rows, fast=None):
        self._floats = None
        if isinstance(rows, Matrix):
            if fast is None or fast == rows.is_fast:
                self._entries, self._floats = rows._entries, rows._floats
                return
            rows = rows.entries
        rows = [list(r) for r in rows]
        if not rows or not rows[0]:
            raise ValueError("a matrix needs at least one row and one column")
        if any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("all rows of a matrix must be the same length")
        if fast:
            self._entries = None
            self._floats = Floats([[_to_float(c) for c in r] for r in rows])
            return
        self._entries = tuple(tuple(c if isinstance(c, (Num, _Dual, Expr)) else Num(c)
                                    for c in r) for r in rows)

    @staticmethod
    def _of_floats(floats):
        A = object.__new__(Matrix)
        A._entries, A._floats = None, floats
        return A

    @property
    def is_fast(self):
        """Made with fast=True, or worked out from a matrix that was?"""
        return self._floats is not None

    @property
    def entries(self):
        """The numbers, as a tuple of rows."""
        if self._entries is None:
            self._entries = tuple(tuple(_from_float(c) for c in r) for r in self._floats.rows())
        return self._entries

    def _as_floats(self):
        return Matrix(self, fast=True)._floats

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
        if self.is_fast:
            return Matrix._of_floats(self._floats.conjugate_transpose())
        return Matrix([[c.conjugate() for c in r] for r in zip(*self.entries)])

    def _close(self, other):
        size = max([abs(c) for r in self.entries for c in r] + [Num(1)])
        digits = min(Num.precision, 16) if self.is_fast or other.is_fast else Num.precision
        return all(abs(a - b) <= size * Num(10) ** -(digits - 5)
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
        if self.is_fast:
            return self._floats.shape
        return len(self.entries), len(self.entries[0])

    def __getitem__(self, index):
        if isinstance(index, tuple):
            i, j = index
            if self._entries is None and isinstance(i, int) and isinstance(j, int):
                return _from_float(self._floats.item(i, j))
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
        if self.is_fast:
            return Matrix._of_floats(self._floats.transpose())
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
        if self.is_fast or other.is_fast:
            return Matrix._of_floats(self._as_floats().add(other._as_floats()))
        return Matrix([[a + b for a, b in zip(r, s)] for r, s in zip(self.entries, other.entries)])

    def __sub__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        self._same_shape(other, "subtract")
        if self.is_fast or other.is_fast:
            return Matrix._of_floats(self._as_floats().subtract(other._as_floats()))
        return Matrix([[a - b for a, b in zip(r, s)] for r, s in zip(self.entries, other.entries)])

    def __neg__(self):
        if self.is_fast:
            return Matrix._of_floats(self._floats.scale(-1.0))
        return Matrix([[-a for a in r] for r in self.entries])

    def __pos__(self):
        return self

    def __matmul__(self, other):
        if isinstance(other, Matrix):
            n, m = self.shape
            m2, k = other.shape
            if m != m2:
                raise ValueError(f"can't multiply a {n}x{m} matrix by a {m2}x{k} matrix")
            if self.is_fast or other.is_fast:
                return Matrix._of_floats(self._as_floats().multiply(other._as_floats()))
            return Matrix(_products(self.entries, other.entries))
        if isinstance(other, Vector):
            if len(other) != self.shape[1]:
                raise ValueError(f"can't multiply a {self.shape[0]}x{self.shape[1]} "
                                 f"matrix by a vector with {len(other)} parts")
            if self.is_fast and _all_nums([other.parts]):
                return (self @ Matrix([[c] for c in other.parts])).column(0)
            return Vector([r[0] for r in _products(self.entries, [[c] for c in other.parts])])
        return NotImplemented

    def __rmatmul__(self, other):
        if isinstance(other, Vector):            # row vector times matrix
            return (Matrix([other.parts]) @ self)[0]
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, (Matrix, Vector)):
            return self @ other
        if _is_function(other) or getattr(other, "_matrix_like", False):
            return NotImplemented
        if self.is_fast and _is_number(other):
            return Matrix._of_floats(self._floats.scale(_to_float(other)))
        return Matrix([[a * other for a in r] for r in self.entries])

    def __rmul__(self, other):
        if isinstance(other, Vector):
            return self.__rmatmul__(other)
        if self.is_fast and _is_number(other):
            return self * other
        return Matrix([[other * a for a in r] for r in self.entries])

    def __truediv__(self, other):
        if isinstance(other, Matrix):
            raise TypeError("to divide by a matrix, multiply by inverse(A), or use solve(A, b)")
        if self.is_fast and _is_number(other):
            return self * (1 / Num(other))
        return Matrix([[a / other for a in r] for r in self.entries])

    def __pow__(self, n):
        if not _is_number(n):
            return NotImplemented
        rows, cols = self.shape
        if rows != cols:
            raise ValueError("only square matrices have powers")
        if not isinstance(n, int):
            from ..linear_algebra.matrix_functions import powm
            return Matrix(powm(self, n), fast=self.is_fast)
        base = inverse(self) if n < 0 else self
        result = Matrix(Matrix.identity(rows), fast=self.is_fast)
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


def _is_number(x):
    return isinstance(x, (Num, int, float, complex))


def _to_float(x):
    """A number as a Python float, or a complex if it isn't real."""
    if isinstance(x, (_Dual, Expr)):
        raise TypeError("a fast matrix can only hold numbers")
    if not isinstance(x, (float, complex)):
        x = Num(x)
        x = float(x) if x.is_real() else complex(x)
    if x - x != 0:
        raise OverflowError("that's too large for a fast matrix")
    return x


def _from_float(x):
    if isinstance(x, complex):
        return Num(_from_float(x.real), _from_float(x.imag))
    if x - x != 0:
        raise OverflowError("a number got too large for a fast matrix")
    return Num(f"{x:.15g}")


def _all_nums(rows):
    return all(type(c) is Num for r in rows for c in r)


def _products(a, b):
    """The product of two matrices given as lists of rows."""
    if _native and _all_nums(a) and _all_nums(b):
        return _native.matrix_multiply(a, b)
    columns = list(zip(*b))
    return [[_sum_products(r, c) for c in columns] for r in a]


def _sum_products(a, b):
    total = a[0] * b[0]
    for x, y in zip(a[1:], b[1:]):
        total = total + x * y
    return total


def _lu(A, smallest=0):
    """LU factorization with partial pivoting of a square list-of-lists.
    Returns (lu, order, sign), or raises ZeroDivisionError if singular: if
    some column has no pivot larger than smallest."""
    if _native and _all_nums(A):
        return _native.matrix_factor(A, Num(smallest))
    n = len(A)
    lu = [list(r) for r in A]
    order = list(range(n))
    sign = 1
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(lu[i][k]))
        if not abs(lu[p][k]) > smallest:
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
    return [r[0] for r in _lu_solve_rows(lu, order, [[v] for v in b])]


def _lu_solve_rows(lu, order, b):
    """The same for several right sides at once: b is a list of rows."""
    if _native and _all_nums(lu) and _all_nums(b):
        return _native.matrix_solve(lu, order, b)
    return list(zip(*[_lu_solve_column(lu, order, column) for column in zip(*b)]))


def _lu_solve_column(lu, order, b):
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


_PRIME = 2 ** 521 - 1


def _is_singular(rows):
    """Is the determinant exactly 0? Works with whole numbers modulo _PRIME, so
    nothing is rounded. (It could only be wrong for a determinant that _PRIME
    divides, which won't happen by chance.) Since _PRIME % 4 is 3, i works too."""
    def convert(x):                               # x is (m, e), meaning m * 10**e
        return int(x[0]) * pow(10, x[1], _PRIME) % _PRIME
    a = [[(convert(c._re), convert(c._im)) for c in r] for r in rows]
    n = len(a)
    for k in range(n):
        p = next((i for i in range(k, n) if a[i][k] != (0, 0)), None)
        if p is None:
            return True
        a[k], a[p] = a[p], a[k]
        x, y = a[k][k]
        size = pow(x * x + y * y, -1, _PRIME)
        x, y = x * size % _PRIME, -y * size % _PRIME               # 1 / pivot
        top = a[k]
        for row in a[k + 1:]:
            u, v = row[k]
            if u or v:
                u, v = (u * x - v * y) % _PRIME, (u * y + v * x) % _PRIME
                for j in range(k + 1, n):
                    s, t = top[j]
                    row[j] = ((row[j][0] - u * s + v * t) % _PRIME,
                              (row[j][1] - u * t - v * s) % _PRIME)
    return False


def _with_lu(A, f):
    """f(*_lu(A)), with enough extra digits to make up for the ones that
    cancel. When most of them cancel, the matrix is checked exactly, so a
    singular one always raises ZeroDivisionError."""
    rows = [list(r) for r in A.entries]
    old = Num.precision
    more, checked = 10, False
    numbers = _all_nums(rows)                     # with formulas, there's nothing to measure
    try:
        while True:
            Num.precision = old + more
            try:
                factors = _lu(rows)
                lost = _digits_lost(rows, factors[0]) if numbers else 0
            except ZeroDivisionError:
                if not numbers:
                    raise
                lost = Num.precision
            if lost > Num.precision // 2 and not checked:
                if _is_singular(rows):
                    raise ZeroDivisionError("the matrix is singular (it has no inverse)")
                checked = True
            if lost <= more - 5:
                return _rounded_to(old, f(*factors))
            more = max(lost + 10, 2 * more)
    finally:
        Num.precision = old


def _digits_lost(rows, lu):
    """Roughly how many digits cancel: how much smaller the pivots are than
    their columns were, and the columns than each other. Large losses add
    up; a few digits each time is normal."""
    sizes = [max(_log10_size(r[k]) for r in rows if r[k]) for k in range(len(lu))]
    lost = [size - _log10_size(lu[k][k]) for k, size in enumerate(sizes)]
    lost.append(max(sizes, default=0) - min(sizes, default=0))
    return 3 + sum(x - 3 for x in lost if x > 3)


def _rounded_to(digits, x):
    Num.precision = digits
    return _rounded(x)


def _rounded(x):
    if isinstance(x, Num):
        return x + 0                     # rounds to the current precision
    if isinstance(x, Vector):
        return Vector([_rounded(c) for c in x])
    if isinstance(x, Matrix) and not x.is_fast:
        return Matrix([[_rounded(c) for c in r] for r in x.entries])
    return x


def det(A):
    """The determinant of a square matrix."""
    from ..linear_algebra.linear_maps import _matrix_of
    A = _matrix_of(A, fast=None)
    _square(A, "det")
    if A.is_fast:
        f, e = A._floats.det()
        old = Num.precision
        Num.precision = 15
        try:
            return Num(f.real, f.imag) * Num(2) ** e + 0
        finally:
            Num.precision = old

    def work(lu, order, sign):
        total = Num(sign)
        for i in range(len(lu)):
            total = total * lu[i][i]
        return total
    try:
        return _with_lu(A, work)
    except ZeroDivisionError:
        return Num(0)


def solve(A, b):
    """Solve A x = b for x. b is a Vector (or a Matrix, column by column)."""
    from ..linear_algebra.linear_maps import _matrix_of
    A = _matrix_of(A, fast=None)
    n = _square(A, "solve")
    if isinstance(b, (list, tuple)):
        b = Vector(b)
    if isinstance(b, Vector):
        if len(b) != n:
            raise ValueError(f"b has {len(b)} parts but A is {n}x{n}")
        if A.is_fast and _all_nums([b.parts]):
            return solve(A, Matrix([[c] for c in b])).column(0)
        return _with_lu(A, lambda lu, order, _: Vector(_lu_solve(lu, order, list(b))))
    if isinstance(b, Matrix):
        if b.shape[0] != n:
            raise ValueError(f"b has {b.shape[0]} rows but A is {n}x{n}")
        if A.is_fast or b.is_fast:
            return Matrix._of_floats(A._as_floats().solve(b._as_floats()))
        return _with_lu(A, lambda lu, order, _: Matrix(_lu_solve_rows(lu, order, b.entries)))
    raise TypeError("b must be a Vector or a Matrix")


def inverse(A):
    """The inverse of a square matrix."""
    from ..linear_algebra.linear_maps import _matrix_of
    A = _matrix_of(A, fast=None)
    n = _square(A, "inverse")
    if A.is_fast:
        one = Floats([[float(i == j) for j in range(n)] for i in range(n)])
        return Matrix._of_floats(A._floats.solve(one))
    return solve(A, Matrix.identity(n))


def _mat_mul(A, B):
    if _native and _all_nums(A) and _all_nums(B):
        return _native.matrix_multiply(A, B)
    n, m, k = len(A), len(B), len(B[0])
    return [[sum((A[i][l] * B[l][j] for l in range(m) if A[i][l]), Num(0)) for j in range(k)]
            for i in range(n)]


def _mat_vec(A, v):
    if _native and _all_nums(A) and _all_nums([v]):
        return [r[0] for r in _native.matrix_multiply(A, [[c] for c in v])]
    return [sum((a * b for a, b in zip(row, v) if a), Num(0)) for row in A]
