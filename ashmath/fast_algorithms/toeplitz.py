"""Matrices where each diagonal has one number, and those that also wrap around."""

from ..core.matrix import _to_float, det, Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import Vector
from ..transforms.fft import _roots, _transform
from .plain_lists import _fourier, _numbers, _out, _out_vector, _power_of_2

__all__ = ["ToeplitzMatrix", "CirculantMatrix"]


class _Trouble(Exception):
    """A smaller system in the corner has no solution."""


def _real(x):
    return not any(isinstance(v, complex) or isinstance(v, Num) and v.imag for v in x)


class ToeplitzMatrix:
    """A matrix with the same number along each diagonal, which only needs its first column and row.

    Parameters
    ----------
    column : list of number
        The first column.
    row : list of number, optional
        The first row. Its first number isn't used, as the column has it already. If you leave it out, the matrix is symmetric (Hermitian for complex numbers).
    fast : bool, optional
        Use ordinary floats.

    Raises
    ------
    ValueError
        If the column or row is empty.

    See Also
    --------
    CirculantMatrix : Wraps around, so that everything is even quicker.
    convolve : The same as a product with such a matrix.
    ToeplitzOperator : Infinite ones.

    Notes
    -----
    Such matrices belong to processes where only the time between two moments matters: filters, time series, and equations with constant coefficients on a grid.

    ``A @ v`` uses the fast Fourier transform and takes about n log(n) steps instead of n**2. `solve` uses Levinson's method, with n**2 steps instead of n**3. It goes through the
    square corners at the top left, so when one of those has no inverse, it uses elimination instead. `conjugate_gradient` and gmres also take such a matrix.

    Examples
    --------
    >>> A = ToeplitzMatrix([2, -1, 0, 0])
    >>> A.to_matrix()
    Matrix([[ 2, -1,  0,  0],
            [-1,  2, -1,  0],
            [ 0, -1,  2, -1],
            [ 0,  0, -1,  2]])
    >>> A.solve([1, 0, 0, 1])
    Vector(1, 1, 1, 1)
    >>> A.det()
    5
    >>> A = ToeplitzMatrix([1/Num(k + 1)**2 for k in range(1000)])
    >>> (A @ ([1]*1000))[0]
    1.6439345666815598031390580238222155896521034464937
    """

    __slots__ = ("_column", "_row", "_fast", "_known")

    def __init__(self, column, row=None, fast=False):
        self._fast, self._known = bool(fast), None
        self._column = _numbers(column, None, fast)
        self._row = [v.conjugate() for v in self._column] if row is None else _numbers(row, None, fast)
        if not self._column or not self._row:
            raise ValueError("a matrix needs at least one row and one column")
        self._row[0] = self._column[0]

    @property
    def shape(self):
        """(rows, columns)."""
        return len(self._column), len(self._row)

    @property
    def is_fast(self):
        """Does it use ordinary floats?"""
        return self._fast

    def _entry(self, i, j):
        return self._column[i - j] if i >= j else self._row[j - i]

    def __getitem__(self, place):
        try:
            i, j = place
        except TypeError:
            raise TypeError("use A[i, j] for one number") from None
        n, m = self.shape
        if not (-n <= i < n and -m <= j < m):
            raise IndexError(f"there is no place ({i}, {j})")
        return _out(self._entry(i % n, j % m), self._fast)

    def to_matrix(self):
        """All the numbers, as a Matrix."""
        n, m = self.shape
        return Matrix([[self._entry(i, j) for j in range(m)] for i in range(n)], fast=self._fast)

    @property
    def T(self):
        """The transpose."""
        return ToeplitzMatrix(self._row, self._column, self._fast)

    @property
    def H(self):
        """The conjugate transpose."""
        return ToeplitzMatrix([v.conjugate() for v in self._row], [v.conjugate() for v in self._column], self._fast)

    def __add__(self, other):
        if not isinstance(other, ToeplitzMatrix):
            return NotImplemented
        if self.shape != other.shape:
            raise ValueError(f"the shapes {self.shape} and {other.shape} don't fit")
        fast = self._fast or other._fast
        number = _to_float if fast else Num
        return ToeplitzMatrix([number(a) + number(b) for a, b in zip(self._column, other._column)], [number(a) + number(b) for a, b in zip(self._row, other._row)], fast)

    def __mul__(self, k):
        if not isinstance(k, (int, float, complex, Num)):
            return NotImplemented
        k = _to_float(k) if self._fast else Num(k)
        return ToeplitzMatrix([k * v for v in self._column], [k * v for v in self._row], self._fast)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other if isinstance(other, ToeplitzMatrix) else NotImplemented

    def _times(self, x):
        n, m = self.shape
        zero = 0.0 if self._fast else Num(0)
        if min(n, m) <= 40:                               # the direct way is as quick, and has no rounding for whole numbers
            c, r = self._column, self._row
            line = r[:0:-1] + c                           # place m - 1 + i - j
            return [sum([line[m - 1 + i - j] * x[j] for j in range(m) if x[j]], zero) for i in range(n)]
        size, digits = _power_of_2(n + m - 1), Num.precision
        old = digits
        Num.precision = digits + (0 if self._fast else 10 + len(str(size)))
        try:
            if self._known is None or self._known[0] < (0 if self._fast else digits):
                line = self._column + [zero] * (size - n - m + 1) + self._row[:0:-1]
                self._known = digits, _fourier(line, self._fast)
            back = _fourier([a * b for a, b in zip(self._known[1], _fourier(list(x) + [zero] * (size - m), self._fast))], self._fast, True)[:n]
            back = [v / size for v in back]
            if _real(x) and _real(self._column) and _real(self._row):
                back = [v.real for v in back]
            biggest = max(map(abs, back))
        finally:
            Num.precision = old
        return back if self._fast else [_round_to(v, biggest, old) for v in back]

    def __matmul__(self, x):
        if isinstance(x, Matrix):
            return Matrix.from_columns([self @ x.column(k) for k in range(x.shape[1])])
        return _out_vector(self._times(_numbers(x, self.shape[1], self._fast)), self._fast)

    def _levinson(self, b):
        """(x, det) with A x = b."""
        c, r, zero = self._column, self._row, 0.0 if self._fast else Num(0)
        tiny = 1e-9 if self._fast else Num(10) ** (12 - Num.precision)
        if not c[0]:
            raise _Trouble
        f, g, det = [1 / c[0]], [1 / c[0]], c[0]          # A f = (1, 0, .., 0) and A g = (0, .., 0, 1) for the corner
        x = [b[0] / c[0]]
        for n in range(1, len(c)):
            down = sum([c[n - i] * v for i, v in enumerate(f)], zero)
            up = sum([r[i + 1] * v for i, v in enumerate(g)], zero)
            left = 1 - down * up
            if abs(left) <= tiny:
                raise _Trouble
            f, g = f + [zero], [zero] + g
            f, g = [(v - down * w) / left for v, w in zip(f, g)], [(w - up * v) / left for v, w in zip(f, g)]
            det = det / f[0]
            miss = b[n] - sum([c[n - i] * v for i, v in enumerate(x)], zero)
            x = [v + miss * w for v, w in zip(x + [zero], g)]
        return x, det

    def _square(self):
        if len(self._column) != len(self._row):
            raise ValueError("this needs a square matrix")

    def solve(self, b):
        """The solution of A x = b, as a Vector."""
        self._square()
        b, old = _numbers(b, len(self._column), self._fast), Num.precision
        Num.precision = old + (0 if self._fast else 15)
        try:
            x = self._levinson(b)[0]
        except _Trouble:
            return solve(self.to_matrix(), Vector(b))
        finally:
            Num.precision = old
        return _out_vector(x, self._fast)

    def det(self):
        """The determinant."""
        self._square()
        old = Num.precision
        Num.precision = old + (0 if self._fast else 15)
        try:
            found = self._levinson([self._column[0]] * len(self._column))[1]
        except _Trouble:
            return det(self.to_matrix())
        finally:
            Num.precision = old
        return _out(found, self._fast)

    def __repr__(self):
        return f"<{self.shape[0]}x{self.shape[1]} Toeplitz matrix>"


class CirculantMatrix(ToeplitzMatrix):
    """A square matrix where each column is the one before, moved down by one place and around the end.

    Parameters
    ----------
    column : list of number
        The first column.
    fast : bool, optional
        Use ordinary floats.

    Raises
    ------
    ValueError
        If the column is empty.

    See Also
    --------
    ToeplitzMatrix : Without going around.
    fft : Gives the eigenvalues.
    conjugate_gradient : Takes the solve method of such a matrix as a preconditioner for a Toeplitz matrix.

    Notes
    -----
    The waves ``e**(2 pi i j k/n)`` are the eigenvectors of all of these matrices, so in the world of the Fourier transform each of them is only a list of n numbers. Products,
    solutions, determinants and inverses all take about n log(n) steps.

    Examples
    --------
    >>> C = CirculantMatrix([2, 1, 0, 1])
    >>> C.to_matrix()
    Matrix([[2, 1, 0, 1],
            [1, 2, 1, 0],
            [0, 1, 2, 1],
            [1, 0, 1, 2]])
    >>> C.eigenvalues()
    [4, 2, 0, 2]
    >>> CirculantMatrix([3, 1, 0, 0]).solve([4, 4, 4, 4])
    Vector(1, 1, 1, 1)
    >>> CirculantMatrix([3, 1, 0, 0]).det()
    80
    """

    __slots__ = ()

    def __init__(self, column, fast=False):
        column = list(column)
        super().__init__(column, column[:1] + column[:0:-1], fast)

    def _waves(self, x, back=False):
        """The transform of any length. Floats of an awkward length go through Nums."""
        n = len(x)
        left, p = n, 2
        while p < 50:
            while left % p == 0:
                left //= p
            p += 1
        if self._fast and left == 1:
            return [v / n for v in _fourier(x, True, True)] if back else _fourier(x, True)
        old, x = Num.precision, [Num(v) for v in x]
        Num.precision = 25 if self._fast else old
        try:
            roots = _roots(n)
            if back:
                x = [v.conjugate() / n for v in x]
            x = _transform(x, roots)
            if back:
                x = [v.conjugate() for v in x]
        finally:
            Num.precision = old
        return [complex(v) for v in x] if self._fast else x

    def _through(self, work):
        """work() with extra digits, rounded compared with the largest number."""
        old = Num.precision
        Num.precision = old + (0 if self._fast else 15 + len(str(len(self._column))))
        try:
            found = work()
            biggest = max(map(abs, found))
        finally:
            Num.precision = old
        return [_round_to(Num(v), Num(biggest), 14 if self._fast else old) for v in found]

    def eigenvalues(self):
        """The n eigenvalues, in the order of `fft`: number k belongs to the eigenvector ``e**(2 pi i j k/n)``."""
        return self._through(lambda: self._waves(self._column))

    def solve(self, b):
        """The solution of C x = b, as a Vector."""
        b = _numbers(b, len(self._column), self._fast)

        def work():
            mine = self._waves(self._column)
            if min(map(abs, mine)) <= max(map(abs, mine)) * (1e-14 if self._fast else Num(10) ** (12 - Num.precision)):
                raise ZeroDivisionError("the matrix has no inverse")
            x = self._waves([v / w for v, w in zip(self._waves(b), mine)], True)
            return [v.real for v in x] if _real(b) and _real(self._column) else x
        return Vector(self._through(work))

    def inverse(self):
        """The inverse, which is a CirculantMatrix too."""
        return CirculantMatrix(self.solve([1] + [0] * (len(self._column) - 1)), self._fast)

    def det(self):
        """The determinant: the product of the eigenvalues."""
        def work():
            product = 1.0 if self._fast else Num(1)
            for v in self._waves(self._column):
                product = product * v
            return [product.real if _real(self._column) else product]
        return self._through(work)[0]

    @property
    def T(self):
        """The transpose."""
        return CirculantMatrix(self._row, self._fast)

    @property
    def H(self):
        """The conjugate transpose."""
        return CirculantMatrix([v.conjugate() for v in self._row], self._fast)

    def __add__(self, other):
        out = super().__add__(other)
        return CirculantMatrix(out._column, out._fast) if isinstance(other, CirculantMatrix) else out

    def __mul__(self, k):
        out = super().__mul__(k)
        return out if out is NotImplemented else CirculantMatrix(out._column, self._fast)

    __rmul__ = __mul__

    def __matmul__(self, x):
        if isinstance(x, CirculantMatrix):
            return CirculantMatrix(self @ Vector([_out(v, x._fast) for v in x._column]), self._fast or x._fast)
        return super().__matmul__(x)

    def __repr__(self):
        return f"<{self.shape[0]}x{self.shape[1]} circulant matrix>"
