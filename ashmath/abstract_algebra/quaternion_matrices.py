"""Matrices of quaternions."""

from ..core.functions import sqrt
from ..core.matrix import Matrix, _is_number, det, solve
from ..core.num import Num
from ..core.vector import Vector
from ..linear_algebra.decompositions import expm
from ..linear_algebra.eigen import eigenvalues, eigenvectors
from ..linear_algebra.row_reduction import _round_all, null_space, rank
from .cayley_dickson import CayleyDickson, quaternion

__all__ = ["QuaternionMatrix"]


# ---------------------------------------------------------------------------
# With every quaternion a + bi + cj + dk written as the 2 x 2 complex matrix
#     [ a + bi   c + di]
#     [-c + di   a - bi]
# sums and products stay sums and products, so most of the work is done by the
# complex matrices. In what comes back every second row is enough, and every
# second vector of a null space: its row reduction goes in blocks of 2 x 2 too.
# ---------------------------------------------------------------------------

def _entry(x):
    if isinstance(x, CayleyDickson):
        if x.dimension > 4 or any(s != -1 for s in x.squares):
            raise ValueError("the entries must be quaternions")
        return x if x.dimension == 4 else quaternion(*x.parts)
    x = Num(x)
    return quaternion(x.real, x.imag)


def _halves(q):
    """(z, w) with q = z + w*j."""
    a, b, c, d = q.parts
    return Num(a, b), Num(c, d)


def _joined(z, w):
    return quaternion(z.real, z.imag, w.real, w.imag)


def _nearly_real(c):
    return abs(c.imag) <= (abs(c) + 1) * Num(10) ** -(Num.precision - 5)


class QuaternionMatrix:
    """A matrix of quaternions.

    Parameters
    ----------
    rows : list
        The rows, each a list of quaternions or numbers. A list that isn't a list of rows is one
        column.

    Raises
    ------
    ValueError
        If the rows differ in length, are empty, or have something else in them.

    See Also
    --------
    Matrix : Real and complex matrices.
    quaternion : Makes a quaternion.

    Notes
    -----
    ``+ - *`` and whole powers work, also with a quaternion or a Matrix. ``q * A`` and ``A * q``
    differ. .H is the conjugate transpose, and .T the transpose. The rule that the transpose of a
    product is the product of the transposes in the other order works for .H, but not for .T.

    Examples
    --------
    >>> i, j, k = quaternion(0, 1), quaternion(0, 0, 1), quaternion(0, 0, 0, 1)
    >>> A = QuaternionMatrix([[1, i], [j, k]])
    >>> A * A
    QuaternionMatrix([[ 1 + k,  i - j],
                      [-i + j, -1 - k]])
    >>> A.rank()
    2
    >>> QuaternionMatrix([[1, i], [j, 1]]).inverse()
    QuaternionMatrix([[  0.5 + 0.5k, -0.5i - 0.5j],
                      [-0.5i - 0.5j,   0.5 - 0.5k]])
    """

    __slots__ = {"entries": "The rows, a tuple of tuples of quaternions."}
    _matrix_like = True                     # so that Matrix * this comes to __rmul__

    def __init__(self, rows):
        if isinstance(rows, (QuaternionMatrix, Matrix)):
            rows = rows.entries
        rows = [list(r) if isinstance(r, (list, tuple, Vector)) else [r] for r in rows]
        if not rows or not rows[0]:
            raise ValueError("a matrix needs at least one row and one column")
        if any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("all rows of a matrix must be the same length")
        self.entries = tuple(tuple(_entry(x) for x in r) for r in rows)

    @staticmethod
    def identity(n):
        """The n x n matrix with 1s on its diagonal."""
        return QuaternionMatrix(Matrix.identity(n))

    @staticmethod
    def zeros(rows, cols=None):
        """A matrix with only zeros. It is square if you leave out cols."""
        return QuaternionMatrix(Matrix.zeros(rows, cols))

    @staticmethod
    def diagonal(values):
        """The square matrix with these values on its diagonal."""
        values = list(values)
        return QuaternionMatrix([[x if i == j else 0 for j in range(len(values))]
                                 for i, x in enumerate(values)])

    @staticmethod
    def from_columns(columns):
        """The columns of these matrices, or lists, next to each other."""
        columns = [c if isinstance(c, QuaternionMatrix) else QuaternionMatrix(c) for c in columns]
        if len({c.shape[0] for c in columns}) > 1:
            raise ValueError("all columns of a matrix must be the same length")
        return QuaternionMatrix([[x for r in rows for x in r]
                                 for rows in zip(*[c.entries for c in columns])])

    @staticmethod
    def from_complex(M):
        """The opposite of complex_matrix."""
        M = M if isinstance(M, Matrix) else Matrix(M)
        if M.shape[0] % 2 or M.shape[1] % 2:
            raise ValueError("the numbers of rows and columns must be even")
        A = QuaternionMatrix._of_rows(M.entries[::2])
        if not A.complex_matrix()._close(M):
            raise ValueError("this isn't made of blocks [[z, w], [-conjugate(w), conjugate(z)]]")
        return A

    @staticmethod
    def _of_rows(rows):
        """From every second row of its complex matrix."""
        return QuaternionMatrix([[_joined(z, w) for z, w in zip(r[::2], r[1::2])] for r in rows])

    @staticmethod
    def _of_column(v):
        """From the first column of its complex matrix."""
        return QuaternionMatrix([_joined(z, -w.conjugate()) for z, w in zip(v[::2], v[1::2])])

    def _complex_rows(self):
        """Every second row of the complex matrix."""
        return [[c for q in r for c in _halves(q)] for r in self.entries]

    def complex_matrix(self):
        """The complex matrix with a 2 x 2 block for each quaternion. Sums and
        products of matrices become sums and products of these."""
        rows = []
        for r in self._complex_rows():
            rows.append(r)
            rows.append([c for z, w in zip(r[::2], r[1::2]) for c in (-w.conjugate(), z.conjugate())])
        return Matrix(rows)

    # -- looking inside --
    @property
    def shape(self):
        """How many rows and columns it has."""
        return len(self.entries), len(self.entries[0])

    def __getitem__(self, index):
        """A[i, j] is a quaternion, A[i] a row as a tuple of them."""
        if isinstance(index, tuple):
            return self.entries[index[0]][index[1]]
        return self.entries[index]

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def column(self, j):
        """Column j, as a matrix with one column."""
        return QuaternionMatrix([r[j] for r in self.entries])

    def _map(self, f):
        return QuaternionMatrix([[f(x) for x in r] for r in self.entries])

    def conjugate(self):
        """The conjugate of each quaternion."""
        return self._map(lambda x: x.conjugate())

    @property
    def T(self):
        """The transpose."""
        return QuaternionMatrix(list(zip(*self.entries)))

    @property
    def H(self):
        """The conjugate transpose."""
        return self.T.conjugate()

    def trace(self):
        """The sum of the numbers on the diagonal."""
        self._square("trace")
        return sum((self.entries[i][i] for i in range(len(self))), quaternion(0))

    def _square(self, what):
        n, m = self.shape
        if n != m:
            raise ValueError(f"{what} needs a square matrix, not {n}x{m}")
        return n

    def is_square(self):
        """Does it have as many rows as columns?"""
        return self.shape[0] == self.shape[1]

    def is_hermitian(self):
        """The same as its conjugate transpose? Then the eigenvalues are real."""
        return self.is_square() and self.complex_matrix().is_hermitian()

    def is_unitary(self):
        """Is A.H * A = 1? These matrices are the compact group Sp(n)."""
        return self.is_square() and self.complex_matrix().is_unitary()

    def is_invertible(self):
        """Does it have an inverse?"""
        return self.is_square() and self.rank() == len(self)

    # -- arithmetic --
    def _other(self, other):
        if isinstance(other, QuaternionMatrix):
            return other
        return QuaternionMatrix(other) if isinstance(other, (Matrix, Vector)) else None

    def _combined(self, other, f):
        other = self._other(other)
        if other is None:
            return NotImplemented
        if other.shape != self.shape:
            raise ValueError(f"these matrices have different shapes: {self.shape} and {other.shape}")
        return QuaternionMatrix([[f(x, y) for x, y in zip(r, s)]
                                 for r, s in zip(self.entries, other.entries)])

    def __add__(self, other):
        return self._combined(other, lambda x, y: x + y)
    __radd__ = __add__

    def __sub__(self, other):
        return self._combined(other, lambda x, y: x - y)

    def __rsub__(self, other):
        return self._combined(other, lambda x, y: y - x)

    def __neg__(self):
        return self._map(lambda x: -x)

    def __pos__(self):
        return self

    def __matmul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        (n, m), (m2, k) = self.shape, other.shape
        if m != m2:
            raise ValueError(f"can't multiply a {n}x{m} matrix by a {m2}x{k} matrix")
        return QuaternionMatrix._of_rows(
            (Matrix(self._complex_rows()) @ other.complex_matrix()).entries)

    def __rmatmul__(self, other):
        return QuaternionMatrix(other) @ self if isinstance(other, Matrix) else NotImplemented

    def __mul__(self, other):
        if isinstance(other, CayleyDickson) or _is_number(other):
            other = _entry(other)
            return self._map(lambda x: x * other)
        return self.__matmul__(other)

    def __rmul__(self, other):
        if isinstance(other, CayleyDickson) or _is_number(other):
            other = _entry(other)
            return self._map(lambda x: other * x)
        return self.__rmatmul__(other)

    def __truediv__(self, other):
        """self * other**-1, for a number or a quaternion."""
        if isinstance(other, CayleyDickson) or _is_number(other):
            other = _entry(other)
            return self._map(lambda x: x / other)
        return NotImplemented

    def __pow__(self, n):
        if isinstance(n, Num) and n.is_integer():
            n = int(n)
        if not isinstance(n, int) or isinstance(n, bool):
            return NotImplemented
        self._square("a power")
        base, n = self if n >= 0 else self.inverse(), abs(n)
        out = QuaternionMatrix.identity(len(self))
        while n:
            if n & 1:
                out = out @ base
            n >>= 1
            if n:
                base = base @ base
        return out

    def __eq__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self.entries == other.entries

    __hash__ = None

    # -- linear algebra --
    def solve(self, b):
        """The x with self * x = b. b is a list, for one column, or a matrix."""
        n = self._square("solve")
        b = b if isinstance(b, QuaternionMatrix) else QuaternionMatrix(b)
        if len(b) != n:
            raise ValueError(f"b has {len(b)} rows but the matrix is {n}x{n}")
        return QuaternionMatrix._of_rows(
            solve(self.complex_matrix(), b.complex_matrix()).entries[::2])

    def inverse(self):
        """The inverse: the same from the left and from the right."""
        return self.solve(QuaternionMatrix.identity(self._square("inverse")))

    def rank(self):
        """How many columns are independent, with factors on their right (or
        rows, with factors on their left: that is the same number)."""
        return rank(self.complex_matrix()) // 2

    def null_space(self):
        """Columns x with self * x = 0. All others are sums of these times
        quaternions on the right."""
        return [QuaternionMatrix._of_column(v) for v in null_space(self.complex_matrix()).basis[::2]]

    def study_determinant(self):
        """Study's determinant, a real number that is never negative and is 0 only
        if there is no inverse. The one of A*B is the product of those of A and B.
        For one quaternion it is norm(), so for real matrices it is det(A)**2. Its
        square root is Dieudonne's determinant."""
        self._square("study_determinant")
        return abs(det(self.complex_matrix()).real)

    def eigenvalues(self):
        """The complex numbers c with A * x = x * c for some x that isn't 0, each as
        often as its multiplicity.

        If c is one, then so is c turned by any quaternion, q**-1 * c * q. Of these
        only the complex one with an imaginary part that isn't negative is listed,
        which makes n of them for n x n."""
        self._square("eigenvalues")
        found = eigenvalues(self.complex_matrix())
        real = sorted(c.real for c in found if _nearly_real(c))         # each is there twice
        return sorted(real[::2] + [c for c in found if c.imag > 0 and not _nearly_real(c)],
                      key=lambda c: (c.real, c.imag))

    def eigenvectors(self):
        """For each of the eigenvalues c: (c, its multiplicity, independent columns x
        with A * x = x * c). There can be fewer columns than the multiplicity."""
        self._square("eigenvectors")
        out = []
        for c, times, vectors in eigenvectors(self.complex_matrix()):
            if _nearly_real(c):
                c, times, vectors = c.real, times // 2, vectors[::2]
            elif c.imag < 0:                             # it comes with its conjugate
                continue
            out.append((c, times, [QuaternionMatrix._of_column(v) for v in vectors]))
        return sorted(out, key=lambda found: (found[0].real, found[0].imag))

    def diagonalize(self):
        """(P, D) with A = P * D * P**-1, and the eigenvalues on the diagonal of D."""
        found = self.eigenvectors()
        if any(len(vectors) < times for _, times, vectors in found):
            raise ValueError("this matrix isn't diagonalizable (an eigenvalue has too few "
                             "eigenvectors)")
        return (QuaternionMatrix.from_columns([x for _, _, vectors in found for x in vectors]),
                QuaternionMatrix.diagonal([c for c, times, _ in found for _ in range(times)]))

    def singular_values(self):
        """How much it stretches in each direction, largest first: the square roots
        of the eigenvalues of A.H * A."""
        A = self if self.shape[0] >= self.shape[1] else self.H
        old = Num.precision
        Num.precision = 2 * old + 10                     # the roots halve the digits
        try:
            squares = eigenvalues((A.H @ A).complex_matrix())
            sizes = [sqrt(abs(x.real)) for x in squares]
        finally:
            Num.precision = old
        return list(_round_all(Vector(sorted(sizes, reverse=True)[::2])))

    def exp(self):
        """e to the power of this matrix."""
        self._square("exp")
        return QuaternionMatrix._of_rows(expm(self.complex_matrix()).entries[::2])

    def __repr__(self):
        texts = [[repr(x) for x in r] for r in self.entries]
        width = [max(len(r[j]) for r in texts) for j in range(len(texts[0]))]
        lines = ["[" + ", ".join(t.rjust(w) for t, w in zip(r, width)) + "]" for r in texts]
        return "QuaternionMatrix([" + (",\n" + " " * 18).join(lines) + "])"
