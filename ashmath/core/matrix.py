"""Matrices, determinants, inverses and linear systems."""

from sys import _getframe

from .arithmetic import MAX_EXACT, _norm, _round, _top
from .num import Num
from .dual import _Dual
from .flows import _rounded_slopes, _slopes_of_det, _slopes_of_product, _slopes_of_solution
from .expressions import Expr
from .state import _floats
from .vector import Vector, _is_function
from .floats import Floats, product

try:
    from .. import _native
    _native.matrix_multiply
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["Matrix", "det", "solve", "inverse"]


class Matrix:
    """A matrix of numbers.

    Parameters
    ----------
    rows : list of lists of numbers, or Matrix
        The rows, which all have the same length.
    fast : bool, optional
        True uses ordinary floats with 15 digits, see below. False turns a fast matrix back.

    Raises
    ------
    ValueError
        If the rows have different lengths, or there is nothing in them.

    See Also
    --------
    det, inverse, solve : Determinants, inverses and linear systems.
    eigenvalues, eigenvectors : Its eigenvalues and eigenvectors.
    rref, rank : Row reduction and rank.
    Vector : A vector of numbers.
    use_device : Products of large fast matrices on a graphics card.

    Notes
    -----
    For matrices A and B and a number k:

    * ``A + B``, ``A - B``, ``k*A`` and ``A/k`` work number by number.
    * ``A*B`` and ``A @ B`` are the matrix product, and ``A*v`` multiplies by a Vector v.
    * ``A**3`` is a power, ``A**-1`` the inverse and ``A**0.5`` a square root.
    * A[0, 1] is the number in row 0 and column 1, and A[0] is row 0 as a Vector.

    **Fast matrices.** For big jobs where 15 digits are enough, Matrix(rows, fast=True) uses
    ordinary floats, whatever Num.precision is. That's much faster for ``+ - * @``, powers, det,
    solve, inverse and eigenvalues, and their results are fast matrices too, also when only one of
    the matrices was fast. With use_device("gpu"), a graphics card does large products. Numbers you take out are Nums again, rounded to 15 digits. All other
    functions work, but at their usual speed.

    Examples
    --------
    >>> A, B = Matrix([[1, 2], [3, 4]]), Matrix([[0, 1], [1, 0]])
    >>> A*B
    Matrix([[2, 1],
            [4, 3]])
    >>> A*Vector(1, 1)
    Vector(3, 7)
    >>> A**-1
    Matrix([[ -2,    1],
            [1.5, -0.5]])
    >>> A.T
    Matrix([[1, 3],
            [2, 4]])
    >>> A[0, 1], A[0], A.shape
    (2, Vector(1, 2), (2, 2))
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
        if fast is None and _floats[0] and not _getframe(1).f_globals.get("__name__", "").startswith("ashmath."):
            fast = all(isinstance(c, (Num, int, float, complex)) for r in rows for c in r)   # use_floats(), and the user makes it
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

    def __reduce__(self):      # for pickle and copy
        rows = self._floats.rows() if self.is_fast else self.entries
        return Matrix, (rows, self.is_fast)

    def _as_floats(self):
        return Matrix(self, fast=True)._floats

    @staticmethod
    def identity(n):
        """The n x n matrix with 1 on the diagonal and 0 elsewhere."""
        return Matrix([[1 if i == j else 0 for j in range(n)] for i in range(n)])

    @staticmethod
    def zeros(rows, cols=None):
        """A matrix of zeros, rows x cols, or square without cols."""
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

    def conjugate(self):
        """The matrix of the conjugates of its numbers, without turning it over as .H does."""
        return self.H.T

    def _close(self, other):
        size = max([abs(c) for r in self.entries for c in r] + [Num(1)])
        digits = min(Num.precision, 16) if self.is_fast or other.is_fast else Num.precision
        return all(abs(a - b) <= size * Num(10) ** -(digits - 5)
                   for r, s_ in zip(self.entries, other.entries) for a, b in zip(r, s_))

    def is_square(self):
        """Does it have as many rows as columns?"""
        return self.shape[0] == self.shape[1]

    def is_symmetric(self):
        """Is it the same as its transpose?"""
        return self.is_square() and self._close(self.T)

    def is_hermitian(self):
        """Is it the same as its conjugate transpose?"""
        return self.is_square() and self._close(self.H)

    def is_orthogonal(self):
        """Real, with orthonormal columns: A.T A = I."""
        return self.is_square() and all(c.is_real() for r in self.entries for c in r) \
            and (self.T @ self)._close(Matrix.identity(self.shape[0]))

    def is_unitary(self):
        """Is its conjugate transpose its inverse? For a real matrix, the same as is_orthogonal."""
        return self.is_square() and (self.H @ self)._close(Matrix.identity(self.shape[0]))

    def is_diagonal(self):
        """Are all numbers off the diagonal 0?"""
        return all(not c for i, r in enumerate(self.entries) for j, c in enumerate(r) if i != j)

    def is_upper_triangular(self):
        """Are all numbers below the diagonal 0?"""
        return all(not c for i, r in enumerate(self.entries) for j, c in enumerate(r) if i > j)

    def is_lower_triangular(self):
        """Are all numbers above the diagonal 0?"""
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
        """Is it square, with an inverse?"""
        from ..linear_algebra.row_reduction import rank
        return self.is_square() and rank(self) == self.shape[0]

    def rank(self):
        """How many of its rows are independent. The same as rank(A)."""
        from ..linear_algebra.row_reduction import rank
        return rank(self)

    def rref(self):
        """The reduced row echelon form, without the pivots that rref(A) also gives."""
        from ..linear_algebra.row_reduction import rref
        return rref(self)[0]

    # ---- looking inside ----

    @property
    def shape(self):
        """(rows, columns)."""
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
        """Column j as a Vector, counted from 0."""
        return Vector([r[j] for r in self.entries])

    @property
    def T(self):
        """The transpose: rows become columns."""
        if self.is_fast:
            return Matrix._of_floats(self._floats.transpose())
        return Matrix(list(zip(*self.entries)))

    def transpose(self):
        """The same as A.T."""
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
                return Matrix._of_floats(product(self._as_floats(), other._as_floats()))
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
        """The sum of the numbers on the diagonal."""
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


class _TooFar(Exception):
    """The numbers differ too much in size for _dot."""


_FAR = 10 ** 17                 # exponents like this are too far
_WIDEST = 30_000                # and so are digits that are spread out this much


def _dot(first, xs, ys, subtract=False):
    """first + the sum of x * y (or first minus it), all of them Nums. It is added up exactly and rounded once, which
    is faster than rounding each product. Digits that cancel aren't replaced: if the largest product is 10**d times
    larger than the sum, the sum gets d digits less, so that what is left of rounded numbers becomes 0."""
    re, im = ([], []) if first is None else ([(first._re, _ONE)], [(first._im, _ONE)])
    sign = -1 if subtract else 1
    for x, y in zip(xs, ys):
        (a, b), (c, d) = (x._re, x._im), (y._re, y._im)
        if a[0]:
            if c[0]:
                re.append((a, (sign * c[0], c[1])))
            if d[0]:
                im.append((a, (sign * d[0], d[1])))
        if b[0]:
            if d[0]:
                re.append((b, (-sign * d[0], d[1])))
            if c[0]:
                im.append((b, (sign * c[0], c[1])))
    return Num._make((_sum_of(re), _sum_of(im)))


_ONE = (1, 0)


def _sum_of(pairs):
    pairs = [(x, y) for x, y in pairs if x[0]]
    if not pairs:
        return (0, 0)
    top = max(_top(x) + _top(y) for x, y in pairs)
    low = min(x[1] + y[1] for x, y in pairs)
    if abs(top) > _FAR or top - low > _WIDEST:
        raise _TooFar
    total = _norm(sum(x[0] * y[0] * 10 ** (x[1] + y[1] - low) for x, y in pairs), low)
    if not total[0] or (top <= MAX_EXACT and all(x[1] >= 0 and y[1] >= 0 for x, y in pairs)):
        return total
    size = _top(total)
    digits = Num.precision - max(0, top - size)
    if digits > 0:
        return _round(total, digits)
    half = digits == 0 and 2 * abs(total[0]) > 10 ** (size + 1 - total[1])
    return (1 if total[0] > 0 else -1, size + 1) if half else (0, 0)


def _with_sums(by_sums, by_steps, *args):
    """by_sums(*args), but by_steps(*args) if the numbers are too far apart for _dot."""
    try:
        return by_sums(*args)
    except _TooFar:
        return by_steps(*args)


def _carries_slopes(*rows):
    """Is this inside derivative() or something like it, and only that?"""
    return any(isinstance(c, _Dual) for a in rows for r in a for c in r) and all(isinstance(c, (_Dual, Num, int)) for a in rows for r in a for c in r)


def _products(a, b):
    """The product of two matrices given as lists of rows."""
    if _all_nums(a) and _all_nums(b):
        return _mat_mul(a, b)
    if _carries_slopes(a, b):
        return _slopes_of_product(a, b, _of_any_numbers(_products))
    columns = list(zip(*b))
    return [[_sum_products(r, c) for c in columns] for r in a]


def _of_any_numbers(f):
    """f for rows that may also have plain whole numbers in them."""
    return lambda *rows: f(*[[[Num(c) if isinstance(c, int) else c for c in r] for r in a] for a in rows])


def _sum_products(a, b):
    total = a[0] * b[0]
    for x, y in zip(a[1:], b[1:]):
        total = total + x * y
    return total


def _lu(A, smallest=0):
    """LU factorization with partial pivoting of a square list-of-lists.
    Returns (lu, order, sign), or raises ZeroDivisionError if singular: if
    some column has no pivot larger than smallest."""
    if not _all_nums(A):
        return _lu_by_steps(A, smallest)
    if _native:
        return _native.matrix_factor(A, Num(smallest))
    return _with_sums(_lu_by_sums, _lu_by_steps, A, smallest)


_SINGULAR = "the matrix is singular (it has no inverse)"


def _lu_by_sums(A, smallest):
    """The method of Crout: each column of L and each row of U comes from sums of products."""
    n = len(A)
    lu = [list(r) for r in A]
    order = list(range(n))
    sign = 1
    for k in range(n):
        above = [lu[t][k] for t in range(k)]
        if k:
            for i in range(k, n):
                lu[i][k] = _dot(lu[i][k], lu[i][:k], above, True)
        p = max(range(k, n), key=lambda i: abs(lu[i][k]))
        if not abs(lu[p][k]) > smallest:
            raise ZeroDivisionError(_SINGULAR)
        if p != k:
            lu[k], lu[p] = lu[p], lu[k]
            order[k], order[p] = order[p], order[k]
            sign = -sign
        row = lu[k]
        for j in range(k + 1, n):
            if k:
                row[j] = _dot(row[j], row[:k], [lu[t][j] for t in range(k)], True)
            if lu[j][k]:
                lu[j][k] = lu[j][k] / row[k]
    return lu, order, sign


def _lu_by_steps(A, smallest):
    n = len(A)
    lu = [list(r) for r in A]
    order = list(range(n))
    sign = 1
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(lu[i][k]))
        if not abs(lu[p][k]) > smallest:
            raise ZeroDivisionError(_SINGULAR)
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
    if not (_all_nums(lu) and _all_nums(b)):
        return _solve_by_steps(lu, order, b)
    if _native:
        return _native.matrix_solve(lu, order, b)
    return _with_sums(_solve_by_sums, _solve_by_steps, lu, order, b)


def _solve_by_sums(lu, order, b):
    n = len(lu)
    columns = []
    for column in zip(*b):
        y = [column[i] for i in order]
        start = next((i for i in range(n) if y[i]), n)            # all are 0 before this
        for i in range(start + 1, n):
            y[i] = _dot(y[i], lu[i][start:i], y[start:i], True)
        for i in range(n - 1, -1, -1):
            if i + 1 < n:
                y[i] = _dot(y[i], lu[i][i + 1:], y[i + 1:], True)
            y[i] = y[i] / lu[i][i]
        columns.append(y)
    return list(zip(*columns))


def _solve_by_steps(lu, order, b):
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


def _solve_surely(A, b):
    """The rows of the solution of A x = b, or [[det(A)]] if b is None, in C++. The same as what _with_lu does. None if
    it has to be done in Python."""
    if not (_native and _all_nums(A.entries) and (b is None or _all_nums(b))):
        return None
    found = _native.matrix_solve_surely(A.entries, b, False)
    if found is None:                             # most of the digits cancel
        singular = _native.matrix_is_singular(A.entries)
        if _is_singular(A.entries) if singular is None else singular:
            raise ZeroDivisionError(_SINGULAR)
        found = _native.matrix_solve_surely(A.entries, b, True)
    return found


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
                    raise ZeroDivisionError(_SINGULAR)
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
    sizes = [max(_top_of(r[k]) for r in rows if r[k]) for k in range(len(lu))]
    lost = [size - _top_of(lu[k][k]) for k, size in enumerate(sizes)]
    lost.append(max(sizes, default=0) - min(sizes, default=0))
    return 3 + sum(x - 3 for x in lost if x > 3)


def _top_of(x):
    return max(_top(part) for part in (x._re, x._im) if part[0])


def _rounded_to(digits, x):
    Num.precision = digits
    return _rounded(x)


def _rounded(x):
    if isinstance(x, Num):
        return x + 0                     # rounds to the current precision
    if isinstance(x, _Dual):
        return _rounded_slopes(x)
    if isinstance(x, Vector):
        return Vector([_rounded(c) for c in x])
    if isinstance(x, Matrix) and not x.is_fast:
        return Matrix([[_rounded(c) for c in r] for r in x.entries])
    return x


def det(A):
    """The determinant of a square matrix.

    Parameters
    ----------
    A : Matrix or list of rows
        A square matrix.

    Returns
    -------
    Num
        The determinant. It is 0 exactly when the matrix has no inverse.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    inverse : The inverse.
    cofactor : The cofactors.
    Matrix.trace : The sum of the diagonal.

    Notes
    -----
    Worked out by LU factorization, with extra digits when many of them cancel. A matrix that seems
    to have no inverse is checked exactly.

    Examples
    --------
    >>> det(Matrix([[1, 2], [3, 4]]))
    -2
    >>> det(Matrix([[1, 2], [2, 4]]))
    0
    """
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

    if _carries_slopes(A.entries):
        def cofactors(rows):
            try:
                value, back = det(Matrix(rows)), inverse(Matrix(rows)).T
                return [[value * c for c in r] for r in back.entries]
            except ZeroDivisionError:
                from ..linear_algebra.decompositions import adjugate
                return adjugate(Matrix(rows)).T.entries
        return _slopes_of_det(A.entries, lambda rows: det(Matrix(rows)), cofactors)

    def work(lu, order, sign):
        total = Num(sign)
        for i in range(len(lu)):
            total = total * lu[i][i]
        return total
    try:
        found = _solve_surely(A, None)
        return found[0][0] if found else _with_lu(A, work)
    except ZeroDivisionError:
        return Num(0)


def solve(A, b):
    """Solve the linear system A x = b.

    Parameters
    ----------
    A : Matrix or list of rows
        A square matrix.
    b : Vector, list or Matrix
        The right side. A Matrix is solved column by column.

    Returns
    -------
    Vector or Matrix
        x, of the same kind as b.

    Raises
    ------
    ZeroDivisionError
        If A has no inverse, so that there isn't exactly one solution.
    ValueError
        If A isn't square, or b has the wrong size.

    See Also
    --------
    inverse : The inverse, to use for many right sides.
    least_squares : The closest answer when there is no solution.
    null_space : The solutions of A x = 0.
    find_root : Equations that aren't linear.

    Examples
    --------
    These are the equations 2x + y = 3 and x + 3y = 5:

    >>> A = Matrix([[2, 1], [1, 3]])
    >>> x = solve(A, Vector(3, 5))
    >>> x
    Vector(0.8, 1.4)
    >>> A*x
    Vector(3, 5)
    """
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
        if _carries_slopes(A.entries, [b.parts]):
            return solve(A, Matrix([[c] for c in b])).column(0)
        found = _solve_surely(A, [[c] for c in b])
        if found:
            return Vector([r[0] for r in found])
        return _with_lu(A, lambda lu, order, _: Vector(_lu_solve(lu, order, list(b))))
    if isinstance(b, Matrix):
        if b.shape[0] != n:
            raise ValueError(f"b has {b.shape[0]} rows but A is {n}x{n}")
        if A.is_fast or b.is_fast:
            return Matrix._of_floats(A._as_floats().solve(b._as_floats()))
        if _carries_slopes(A.entries, b.entries):
            return Matrix(_slopes_of_solution(A.entries, b.entries, _of_any_numbers(lambda a, b: solve(Matrix(a), Matrix(b)).entries), _of_any_numbers(_products)))
        found = _solve_surely(A, b.entries)
        return Matrix(found) if found else \
            _with_lu(A, lambda lu, order, _: Matrix(_lu_solve_rows(lu, order, b.entries)))
    raise TypeError("b must be a Vector or a Matrix")


def inverse(A):
    """The inverse of a square matrix.

    Parameters
    ----------
    A : Matrix or list of rows
        A square matrix.

    Returns
    -------
    Matrix
        The matrix whose product with A is the identity.

    Raises
    ------
    ZeroDivisionError
        If A has no inverse.
    ValueError
        If A isn't square.

    See Also
    --------
    solve : Faster and more direct for a single system.
    pinv : A stand-in for matrices that have no inverse.
    det : 0 exactly when there is no inverse.

    Examples
    --------
    >>> A = Matrix([[1, 2], [3, 4]])
    >>> inverse(A)
    Matrix([[ -2,    1],
            [1.5, -0.5]])
    >>> A*inverse(A)
    Matrix([[1, 0],
            [0, 1]])
    """
    from ..linear_algebra.linear_maps import _matrix_of
    A = _matrix_of(A, fast=None)
    n = _square(A, "inverse")
    if A.is_fast:
        one = Floats([[float(i == j) for j in range(n)] for i in range(n)])
        return Matrix._of_floats(A._floats.solve(one))
    return solve(A, Matrix.identity(n))


def _mat_mul(A, B):
    if not (_all_nums(A) and _all_nums(B)):
        return _product_by_steps(A, B)
    if _native:
        return _native.matrix_multiply(A, B)
    return _with_sums(_product_by_sums, _product_by_steps, A, B)


def _product_by_sums(A, B):
    columns = list(zip(*B))
    return [[_dot(None, r, c) for c in columns] for r in A]


def _product_by_steps(A, B):
    n, m, k = len(A), len(B), len(B[0])
    return [[sum((A[i][l] * B[l][j] for l in range(m) if A[i][l]), Num(0)) for j in range(k)]
            for i in range(n)]


def _mat_vec(A, v):
    if _all_nums(A) and _all_nums([v]):
        return [r[0] for r in _mat_mul(A, [[c] for c in v])]
    return [sum((a * b for a, b in zip(row, v) if a), Num(0)) for row in A]
