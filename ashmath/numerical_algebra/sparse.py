"""Matrices that are mostly 0, and solving equations with them directly."""

from ..core.matrix import _from_float, _to_float, Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector

__all__ = ["SparseMatrix", "SparseLU"]


# ---------------------------------------------------------------------------
# The rows are dictionaries {column: number} without zeros. The numbers are Nums,
# or Python's floats and complex numbers in a fast matrix. All algorithms here and
# in the other files work on plain lists of either kind.
# ---------------------------------------------------------------------------

def _size(n, what):
    n = _whole_number(n, what)
    if n < 1:
        raise ValueError(f"{what} must be 1 or more")
    return n


class _MoreDigits:
    """with _MoreDigits(10): works with ten digits more."""

    def __init__(self, extra):
        self.extra = extra

    def __enter__(self):
        self.old = Num.precision
        Num.precision = self.old + self.extra

    def __exit__(self, *problem):
        Num.precision = self.old


def _as_sparse(A, fast=None):
    """A Matrix, list of rows or SparseMatrix as a SparseMatrix."""
    if isinstance(A, SparseMatrix):
        return A if fast is None or fast == A.is_fast else SparseMatrix(A, fast=fast)
    return SparseMatrix(A, fast=fast)


def _numbers(v, n, fast, what="b"):
    """A vector as a plain list of Nums or floats."""
    v = list(v)
    if len(v) != n:
        raise ValueError(f"{what} has {len(v)} parts, but it needs {n}")
    return [_to_float(x) if fast else Num(x) for x in v]


def _vector(x, fast):
    return Vector([_from_float(v) for v in x] if fast else [v + 0 for v in x])


def _times(rows, x, zero):
    """The rows times the list x."""
    return [sum([v * x[j] for j, v in row.items()], zero) for row in rows]


class SparseMatrix:
    """A matrix that keeps only the numbers that aren't 0, so it can have a million rows.

    Parameters
    ----------
    entries : dict, Matrix, SparseMatrix or list
        ``{(row, column): number}``, a list of (row, column, number) where the same place can come more than once and the
        numbers add up, or a Matrix or list of rows.
    shape : (int, int) or int, optional
        Rows and columns, or one number for a square matrix. If you leave it out, it's as small as possible.
    fast : bool, optional
        True uses ordinary floats with 15 digits. That is a few times faster. False turns it back.

    Raises
    ------
    ValueError
        If a place is outside of the shape.

    See Also
    --------
    Matrix : Keeps all numbers.
    conjugate_gradient, gmres : Solve equations without taking the matrix apart.
    sparse_eigenvalues : A few of its eigenvalues.

    Notes
    -----
    ``A + B``, ``A - B``, ``k*A``, ``A @ B``, ``A*B``, ``A @ v``, ``A**3``, ``A.T`` and ``A.H`` work as for a Matrix, and A[i, j] is the
    number in row i and column j. ``A.solve(b)`` solves equations, and ``A.lu()`` keeps the work for many right sides.

    Examples
    --------
    >>> A = SparseMatrix({(0, 0): 2, (1, 2): 5, (2, 1): 1})
    >>> A
    <3x3 sparse matrix with 3 numbers that aren't 0>
    >>> A @ Vector(1, 2, 3)
    Vector(2, 15, 2)
    >>> A.solve([2, 15, 2])
    Vector(1, 2, 3)

    A million equations fit easily, here with 2 on the diagonal and -1 next to it:

    >>> SparseMatrix.diagonals({-1: -1, 0: 2, 1: -1}, 10**4)
    <10000x10000 sparse matrix with 29998 numbers that aren't 0>
    """

    __slots__ = ("_rows", "_shape", "_fast", "_columns")

    def __init__(self, entries, shape=None, fast=None):
        if isinstance(entries, SparseMatrix):
            if shape is None:
                shape = entries.shape
            if fast is None:
                fast = entries._fast
            entries = {(i, j): v if entries._fast is fast else _from_float(v) if entries._fast else v
                       for i, row in enumerate(entries._rows) for j, v in row.items()}
        elif isinstance(entries, Matrix):
            shape = entries.shape if shape is None else shape
            fast = entries.is_fast if fast is None else fast
            entries = {(i, j): v for i, row in enumerate(entries.entries) for j, v in enumerate(row) if v}
        elif not isinstance(entries, dict):
            entries = list(entries)
            if entries and not (all(isinstance(t, tuple) and len(t) == 3 for t in entries)):
                rows = [list(r) for r in entries]
                if any(len(r) != len(rows[0]) for r in rows) or not rows[0]:
                    raise ValueError("give {(row, column): number}, a list of (row, column, number) or full rows")
                shape = (len(rows), len(rows[0])) if shape is None else shape
                entries = [(i, j, v) for i, r in enumerate(rows) for j, v in enumerate(r)]
        fast = bool(fast)
        triples = [(i, j, v) for (i, j), v in entries.items()] if isinstance(entries, dict) else entries
        if shape is None:
            if not triples:
                raise ValueError("an empty matrix needs a shape")
            shape = max(t[0] for t in triples) + 1, max(t[1] for t in triples) + 1
        elif not isinstance(shape, (tuple, list)):
            shape = shape, shape
        n, m = _size(shape[0], "the number of rows"), _size(shape[1], "the number of columns")
        rows = [{} for _ in range(n)]
        for i, j, v in triples:
            if not (isinstance(i, int) and isinstance(j, int) and 0 <= i < n and 0 <= j < m):
                raise ValueError(f"there is no place ({i}, {j}) in a {n}x{m} matrix")
            v = _to_float(v) if fast else Num(v)
            rows[i][j] = rows[i][j] + v if j in rows[i] else v
        self._set([{j: v for j, v in row.items() if v} for row in rows], (n, m), fast)

    def _set(self, rows, shape, fast):
        self._rows, self._shape, self._fast, self._columns = rows, shape, fast, None

    @classmethod
    def _make(cls, rows, shape, fast):
        self = object.__new__(cls)
        self._set(rows, shape, fast)
        return self

    # -- some to start with --
    @classmethod
    def identity(cls, n, fast=False):
        """The n x n matrix with 1 on the diagonal."""
        return cls.diagonals({0: 1}, n, fast=fast)

    @classmethod
    def diagonals(cls, values, n, fast=False):
        """The n x n matrix with these diagonals: 0 is the main one, 1 the one above it, -1 the one below. Each is one number, a
        list, or a function of the row.

        >>> SparseMatrix.diagonals({0: [1, 2, 3], 1: 7}, 3).to_matrix()
        Matrix([[1, 7, 0],
                [0, 2, 7],
                [0, 0, 3]])
        """
        n, entries = _size(n, "n"), {}
        for k, v in values.items():
            rows = range(max(0, -k), min(n, n - k))
            if isinstance(v, (list, tuple, Vector)):
                if len(v) != len(rows):
                    raise ValueError(f"diagonal {k} has {len(rows)} places, but {len(v)} numbers")
                v = dict(zip(rows, v)).__getitem__
            for i in rows:
                entries[i, i + k] = v(i) if callable(v) and not isinstance(v, Num) else v
        return cls(entries, n, fast=fast)

    @classmethod
    def grid_laplacian(cls, *sizes, spacing=1, fast=False):
        """Minus the second derivative on a grid of points, in 1, 2, 3 or more directions, where the function is 0 around the grid.
        It turns Poisson's equation into linear equations. Point (i, j) of a grid of n x m points has the number i*m + j.

        >>> SparseMatrix.grid_laplacian(2, 2).to_matrix()
        Matrix([[ 4, -1, -1,  0],
                [-1,  4,  0, -1],
                [-1,  0,  4, -1],
                [ 0, -1, -1,  4]])
        """
        sizes = [_size(n, "a size") for n in sizes]
        if not sizes:
            raise ValueError("give the number of points in each direction")
        total = 1
        for n in sizes:
            total *= n
        weight = 1 / Num(spacing)**2
        entries = {(k, k): 2 * len(sizes) * weight for k in range(total)}
        step = total
        for n in sizes:
            step //= n                         # how far apart neighbors in this direction are
            for k in range(total):
                if k // step % n < n - 1:
                    entries[k, k + step] = entries[k + step, k] = -weight
        return cls(entries, total, fast=fast)

    # -- looking inside --
    @property
    def shape(self):
        """(rows, columns)."""
        return self._shape

    @property
    def is_fast(self):
        """Does it use ordinary floats?"""
        return self._fast

    @property
    def count(self):
        """How many numbers aren't 0."""
        return sum(map(len, self._rows))

    @property
    def density(self):
        """The share of the numbers that aren't 0, from 0 to 1."""
        return Num(self.count) / (self._shape[0] * self._shape[1])

    def __getitem__(self, place):
        try:
            i, j = place
        except TypeError:
            raise TypeError("use A[i, j] for one number, or A.row(i)") from None
        if not (-self._shape[0] <= i < self._shape[0] and -self._shape[1] <= j < self._shape[1]):
            raise IndexError(f"there is no place ({i}, {j})")
        v = self._rows[i].get(j % self._shape[1], 0)
        return _from_float(v) if self._fast and v else Num(v)

    def items(self):
        """All that aren't 0, as a dictionary ``{(row, column): number}``."""
        return {(i, j): _from_float(v) if self._fast else v for i, row in enumerate(self._rows) for j, v in sorted(row.items())}

    def row(self, i):
        """The numbers of row i that aren't 0, as ``{column: number}``."""
        return {j: _from_float(v) if self._fast else v for j, v in sorted(self._rows[i].items())}

    def points(self):
        """Where the numbers are, as a list of (column, -row), which ``Plot().points`` shows like the matrix on paper."""
        return [(j, -i) for i, row in enumerate(self._rows) for j in sorted(row)]

    @property
    def bandwidth(self):
        """How far from the diagonal the numbers go: 0 for a diagonal matrix, 1 for three diagonals."""
        return max((abs(i - j) for i, row in enumerate(self._rows) for j in row), default=0)

    def to_matrix(self):
        """The same with all its zeros, as a Matrix."""
        n, m = self._shape
        return Matrix([[row.get(j, 0) for j in range(m)] for row in self._rows], fast=self._fast)

    def diagonal(self):
        """The numbers on the diagonal, as a Vector."""
        return Vector([self[i, i] for i in range(min(self._shape))])

    def trace(self):
        """The sum of the diagonal."""
        return sum(self.diagonal(), Num(0))

    def is_square(self):
        """Does it have as many rows as columns?"""
        return self._shape[0] == self._shape[1]

    def is_hermitian(self):
        """Is it the same as its conjugate transpose? For real numbers that means symmetric."""
        if not self.is_square():
            return False
        size = max((abs(v) for row in self._rows for v in row.values()), default=0)
        small = size * (1e-12 if self._fast else Num(10) ** (5 - Num.precision))
        for i, row in enumerate(self._rows):
            for j, v in row.items():
                if j <= i or i not in self._rows[j]:
                    if abs(v - self._rows[j].get(i, 0 * v).conjugate()) > small:
                        return False
        return True

    def norm(self, kind="fro"):
        """The size of the matrix: "fro" is the root of the sum of the squares, 1 the largest sum of a column, "inf" the largest
        sum of a row. The sums are of absolute values."""
        zero = 0.0 if self._fast else Num(0)
        if kind == "fro":
            v = sum([abs(v)**2 for row in self._rows for v in row.values()], zero)**(0.5 if self._fast else Num("0.5"))
        elif kind in ("inf", float("inf")):
            v = max(sum(map(abs, row.values()), zero) for row in self._rows)
        elif kind == 1:
            return self.T.norm("inf")
        else:
            raise ValueError('kind must be "fro", 1 or "inf". The 2-norm is the root of the largest eigenvalue of A.H @ A')
        return _from_float(v) if self._fast else v

    def __repr__(self):
        return f"<{self._shape[0]}x{self._shape[1]} sparse matrix with {self.count} number{'s' * (self.count != 1)} that " \
               f"{'isn' if self.count == 1 else 'aren'}'t 0>"

    def __eq__(self, other):
        if not isinstance(other, SparseMatrix):
            return NotImplemented
        if self._fast != other._fast:
            self, other = _as_sparse(self, True), _as_sparse(other, True)
        return self._shape == other._shape and self._rows == other._rows

    __hash__ = None

    # -- arithmetic --
    @property
    def T(self):
        """The transpose: rows become columns."""
        if self._columns is None:
            columns = [{} for _ in range(self._shape[1])]
            for i, row in enumerate(self._rows):
                for j, v in row.items():
                    columns[j][i] = v
            self._columns = columns
        return self._make(self._columns, self._shape[::-1], self._fast)

    @property
    def H(self):
        """The conjugate transpose."""
        return self._make([{j: v.conjugate() for j, v in row.items()} for row in self.T._rows], self._shape[::-1], self._fast)

    def _with(self, other, sign):
        if not isinstance(other, SparseMatrix):
            return NotImplemented
        if self._shape != other._shape:
            raise ValueError(f"the shapes {self._shape} and {other._shape} don't fit")
        if self._fast != other._fast:
            self, other = _as_sparse(self, True), _as_sparse(other, True)
        out = []
        for a, b in zip(self._rows, other._rows):
            row = dict(a)
            for j, v in b.items():
                row[j] = row[j] + sign * v if j in row else sign * v
            out.append({j: v for j, v in row.items() if v})
        return self._make(out, self._shape, self._fast)

    def __add__(self, other):
        return self._with(other, 1)

    def __sub__(self, other):
        return self._with(other, -1)

    def __neg__(self):
        return self * -1

    def __mul__(self, other):
        if isinstance(other, (SparseMatrix, Matrix, Vector)):
            return self @ other
        try:
            k = _to_float(other) if self._fast else Num(other)
        except (TypeError, ValueError):
            return NotImplemented
        return self._make([{j: w for j, v in row.items() for w in [v * k] if w} for row in self._rows], self._shape, self._fast)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * (1 / Num(other))

    def __matmul__(self, other):
        n, m = self._shape
        if isinstance(other, (Vector, list, tuple)):
            return _vector(_times(self._rows, _numbers(other, m, self._fast, "the vector"), 0.0 if self._fast else Num(0)), self._fast)
        if isinstance(other, Matrix):
            if other.shape[0] != m:
                raise ValueError(f"can't multiply a {n}x{m} matrix by a {other.shape[0]}x{other.shape[1]} matrix")
            return Matrix.from_columns(*[self @ c for c in other.T])
        if not isinstance(other, SparseMatrix):
            return NotImplemented
        if other._shape[0] != m:
            raise ValueError(f"can't multiply a {n}x{m} matrix by a {other._shape[0]}x{other._shape[1]} matrix")
        if self._fast != other._fast:
            self, other = _as_sparse(self, True), _as_sparse(other, True)
        out = []
        for row in self._rows:
            new = {}
            for k, a in row.items():
                for j, b in other._rows[k].items():
                    new[j] = new[j] + a * b if j in new else a * b
            out.append({j: v for j, v in new.items() if v})
        return self._make(out, (n, other._shape[1]), self._fast)

    def __pow__(self, k):
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("the power of a sparse matrix must be 0, 1, 2, ... Its inverse is hardly ever sparse: use A.solve(b)")
        if not self.is_square():
            raise ValueError("only a square matrix has powers")
        out, square = SparseMatrix.identity(self._shape[0], self._fast), self
        while k:
            if k & 1:
                out = out @ square
            k >>= 1
            if k:
                square = square @ square
        return out

    # -- changing the order --
    def permuted(self, rows, columns=None):
        """The rows and columns in another order: row i of the answer is row ``rows[i]`` of this one. Without columns they
        change the same way, for a square matrix."""
        if columns is None:
            if not self.is_square():
                raise ValueError("give an order for the columns too")
            columns = rows
        rows, columns = list(rows), list(columns)
        if sorted(rows) != list(range(self._shape[0])) or sorted(columns) != list(range(self._shape[1])):
            raise ValueError("an order must have each number from 0 exactly once")
        place = {j: k for k, j in enumerate(columns)}
        return self._make([{place[j]: v for j, v in self._rows[i].items()} for i in rows], self._shape, self._fast)

    def narrow_order(self):
        """An order of the rows and columns that brings the numbers close to the diagonal, for ``A.permuted(order)``
        (the reverse Cuthill-McKee method).

        >>> A = SparseMatrix({(0, 5): 1, (5, 0): 1, (5, 2): 1, (2, 5): 1, (2, 4): 1, (4, 2): 1}, 6)
        >>> A.bandwidth, A.permuted(A.narrow_order()).bandwidth
        (5, 1)
        """
        if not self.is_square():
            raise ValueError("this needs a square matrix")
        n = self._shape[0]
        near = [set(row) | set(column) for row, column in zip(self._rows, self.T._rows)]
        for i in range(n):
            near[i].discard(i)
        found, seen = [], [False] * n

        def levels(start):
            """The places by their distance from start, and how far the last one is."""
            order, far = [start], {start: 0}
            for i in order:
                for j in sorted(near[i] - far.keys(), key=lambda j: (len(near[j]), j)):
                    far[j] = far[i] + 1
                    order.append(j)
            return order, far
        for start in sorted(range(n), key=lambda i: (len(near[i]), i)):
            if seen[start]:
                continue
            order, far = levels(start)
            while True:                              # begin at an end, not in the middle
                last = [i for i in order if far[i] == far[order[-1]]]
                other, further = levels(min(last, key=lambda i: len(near[i])))
                if further[other[-1]] <= far[order[-1]]:
                    break
                order, far = other, further
            for i in order:
                seen[i] = True
            found += order
        return found[::-1]

    # -- equations --
    def lu(self):
        """The matrix taken apart as lower times upper triangle, for solving with many right sides: a SparseLU."""
        return SparseLU(self)

    def solve(self, b):
        """The x with A x = b, by elimination. b is a Vector, a list, or a Matrix with a right side in each column.

        >>> A = SparseMatrix.grid_laplacian(20, 20)
        >>> x = A.solve([1]*400)
        >>> round(norm(A @ x - Vector([1]*400)), 40)
        Num('0')
        """
        return self.lu().solve(b)

    def det(self):
        """The determinant."""
        try:
            return self.lu().det()
        except ZeroDivisionError:
            return Num(0)


class SparseLU:
    """A sparse matrix taken apart as lower times upper triangle, as ``A.lu()`` gives it.

    Rows and columns change places so that few new numbers appear (Markowitz' rule) and none is divided by a small one.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.

    Raises
    ------
    ZeroDivisionError
        If the matrix has no inverse.
    ValueError
        If it isn't square.

    See Also
    --------
    lu : For ordinary matrices.
    preconditioner : A quick, rough version.

    Examples
    --------
    >>> A = SparseMatrix.diagonals({-1: 1, 0: 3, 1: 1}, 5)
    >>> F = A.lu()
    >>> F
    <LU of a 5x5 sparse matrix, 13 numbers instead of 13>
    >>> F.solve([4, 5, 5, 5, 4])
    Vector(1, 1, 1, 1, 1)
    >>> F.det()
    Num('144')
    """

    def __init__(self, A):
        A = _as_sparse(A)
        if not A.is_square():
            raise ValueError(f"this needs a square matrix, not {A.shape[0]}x{A.shape[1]}")
        self._A, self._fast = A, A.is_fast
        self._digits = Num.precision
        with _MoreDigits(0 if A.is_fast else 10):
            self._eliminate()

    def _eliminate(self):
        """Steps: (pivot row, pivot column, pivot, [(row, factor)], the rest of the pivot row)."""
        A, n = self._A, self._A.shape[0]
        rows, columns = [dict(r) for r in A._rows], [set(c) for c in A.T._rows]
        size = max((abs(v) for r in rows for v in r.values()), default=0)
        tiny = size * (n * 1e-16 if self._fast else Num(10) ** (6 - self._digits))
        waiting = [set() for _ in range(n + 1)]      # the rows by how many numbers they have
        for i, r in enumerate(rows):
            waiting[len(r)].add(i)
        self._steps = []
        for _ in range(n):
            best = None
            looked = 0
            for count in range(1, n + 1):
                for i in waiting[count]:
                    row = rows[i]
                    top = max(map(abs, row.values()))
                    if top <= tiny:
                        raise ZeroDivisionError("this matrix has no inverse")
                    for j, v in row.items():
                        if 10 * abs(v) >= top:
                            cost = (count - 1) * (len(columns[j]) - 1), -(i == j), i, j
                            if best is None or cost < best:
                                best = cost
                    looked += 1
                    if looked == 4:
                        break
                if best is not None and (looked >= 4 or best[0] <= count * count):
                    break
            if best is None:
                raise ZeroDivisionError("this matrix has no inverse")
            _, _, i, j = best
            row = rows[i]
            waiting[len(row)].discard(i)
            pivot = row.pop(j)
            for k in row:
                columns[k].discard(i)
            columns[j].discard(i)
            factors = []
            for r in columns[j]:
                other = rows[r]
                waiting[len(other)].discard(r)
                f = other.pop(j) / pivot
                factors.append((r, f))
                for k, v in row.items():
                    if k in other:
                        other[k] = other[k] - f * v
                    else:
                        other[k] = -(f * v)
                        columns[k].add(r)
                if len(other):
                    waiting[len(other)].add(r)
                else:
                    raise ZeroDivisionError("this matrix has no inverse")
            columns[j] = set()
            self._steps.append((i, j, pivot, factors, row))

    @property
    def count(self):
        """How many numbers aren't 0 in both triangles together."""
        return sum(1 + len(factors) + len(row) for *_, factors, row in self._steps)

    def __repr__(self):
        n = self._A.shape[0]
        return f"<LU of a {n}x{n} sparse matrix, {self.count} numbers instead of {self._A.count}>"

    def _options(self):
        return ()

    def _solve(self, b):
        """For a list of Nums or floats."""
        b, x = list(b), [None] * len(b)
        for i, _, _, factors, _ in self._steps:
            v = b[i]
            if v:
                for r, f in factors:
                    b[r] = b[r] - f * v
        for i, j, pivot, _, row in reversed(self._steps):
            x[j] = (b[i] - sum([v * x[k] for k, v in row.items()], 0 * pivot)) / pivot
        return x

    def _solve_adjoint(self, b):
        """The solution of A^H x = b."""
        b, x = list(b), [None] * len(b)
        for i, j, pivot, _, row in self._steps:
            v = x[i] = b[j] / pivot.conjugate()
            if v:
                for k, u in row.items():
                    b[k] = b[k] - u.conjugate() * v
        for i, _, _, factors, _ in reversed(self._steps):
            x[i] = x[i] - sum([f.conjugate() * x[r] for r, f in factors], 0 * x[i])
        return x

    def solve(self, b):
        """The x with A x = b, for a Vector, a list, or a Matrix with a right side in each column."""
        if isinstance(b, Matrix):
            return Matrix.from_columns(*[self.solve(c) for c in b.T])
        b = _numbers(b, self._A.shape[0], self._fast)
        with _MoreDigits(0 if self._fast else 10):
            x = self._solve(b)
        return _vector(x, self._fast)

    def det(self):
        """The determinant of the matrix."""
        with _MoreDigits(0 if self._fast else 10):
            out = Num(1)
            for _, _, pivot, _, _ in self._steps:
                out *= _from_float(pivot) if self._fast else pivot
            rows, columns = [s[0] for s in self._steps], [s[1] for s in self._steps]
            out = out * _sign(rows) * _sign(columns)
        return out + 0


def _sign(order):
    """1 for an even permutation, -1 for an odd one."""
    seen, sign = set(), 1
    for i in range(len(order)):
        length = 0
        while i not in seen:
            seen.add(i)
            i = order[i]
            length += 1
        if length and length % 2 == 0:
            sign = -sign
    return sign
