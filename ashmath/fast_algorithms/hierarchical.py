"""Matrices of forces between points, where the parts for points that are far apart have a low rank."""

from operator import mul

from ..core.matrix import _to_float, Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..numerical_algebra.iterative import conjugate_gradient, gmres
from .low_rank import _crossed, _shortest
from .plain_lists import _digits, _numbers, _out, _out_vector, _root, _tolerance

__all__ = ["HierarchicalMatrix"]


class _Cluster:
    """Points order[start:end], in a box."""
    __slots__ = ("start", "end", "low", "high", "parts")

    def __init__(self, places, order, start, end, leaf):
        self.start, self.end, self.parts = start, end, ()
        some = [places[k] for k in order[start:end]]
        self.low, self.high = [min(c) for c in zip(*some)], [max(c) for c in zip(*some)]
        if end - start > leaf:
            wide = max(range(len(self.low)), key=lambda c: self.high[c] - self.low[c])
            if self.high[wide] > self.low[wide]:
                order[start:end] = sorted(order[start:end], key=lambda k: places[k][wide])
                half = (start + end) // 2
                self.parts = (_Cluster(places, order, start, half, leaf), _Cluster(places, order, half, end, leaf))

    def size(self):
        return _root(sum([(h - l) ** 2 for l, h in zip(self.low, self.high)]))

    def distance(self, other):
        return _root(sum([max(a - d, c - b, 0 * a) ** 2 for a, b, c, d in zip(self.low, self.high, other.low, other.high)]))


class _OwnBlocks:
    """A preconditioner: it solves the blocks on the diagonal, as if there was nothing else."""

    def __init__(self, A):
        self.is_fast, self._order, self._blocks = A._fast, A._order, []
        for i, j, block in A._full:
            if i == j:
                inverse = Matrix(block, fast=A._fast)**-1
                self._blocks.append((i, inverse._floats.rows() if A._fast else inverse.entries))

    def _eased(self, r):
        some, out = [r[k] for k in self._order], [0.0 if self.is_fast else Num(0)] * len(self._order)
        for i, inverse in self._blocks:
            part = some[i:i + len(inverse)]
            for k, row in enumerate(inverse, i):
                out[self._order[k]] = sum(map(mul, row, part))
        return out


class HierarchicalMatrix:
    """The matrix of ``kernel(points[i], others[j])``, kept so that its size only grows a little faster than the number of points.

    Parameters
    ----------
    kernel : function
        A function of two points, that is smooth when they are far apart, such as ``lambda x, y: 1/(1 + abs(x - y))``.
    points : list of number or of tuples of number
        One point for each row. The kernel gets them as they are here, with floats or Nums inside.
    others : list, optional
        One point for each column. If you leave it out, they are the same points.
    precision : int, optional
        How many digits should be right, in each part of the matrix.
    leaf : int, optional
        Groups with no more points than this aren't split.
    fast : bool, optional
        Use ordinary floats. If you leave it out, that depends on whether they have enough digits.

    Raises
    ------
    ValueError
        If there are no points, or they don't all have the same number of dimensions.

    See Also
    --------
    fast_multipole : For ln(distance) in the plane.
    LowRankMatrix : One part of it.
    conjugate_gradient : Takes such a matrix, and so do gmres and the others.

    Notes
    -----
    The points are put into boxes, the boxes are halved again and again, and for two boxes that are at least as far apart as the smaller one is large, the numbers form a block of
    low rank. `cross_approximation` finds it without calculating all of them. So for n points it takes about n log(n) steps to make the matrix and to multiply by it (Hackbusch,
    1999).

    Such matrices come from forces between particles, from integral equations, and from statistics with a covariance that depends on the distance.

    Examples
    --------
    >>> points = [k/1000 for k in range(1000)]
    >>> A = HierarchicalMatrix(lambda x, y: 1/(0.01 + abs(x - y)), points, precision=6)
    >>> A
    <1000x1000 hierarchical matrix with 250 blocks, rank up to 4, 15.9% of the numbers>
    >>> v = A @ ([1]*1000)
    >>> abs(v[0] - sum(1/(0.01 + k/1000) for k in range(1000))) < 0.01
    True
    """

    def __init__(self, kernel, points, others=None, precision=8, leaf=32, fast=None):
        if not callable(kernel):
            raise TypeError("the kernel must be a function of two points")
        self.precision, self._fast = _digits(precision, fast)
        leaf = _whole_number(leaf, "leaf")
        if leaf < 1:
            raise ValueError("leaf must be 1 or more")
        old, fast = Num.precision, self._fast
        if not fast:
            Num.precision = max(self.precision, 5) + 10
        try:
            rows, row_places = self._read(points)
            self._same = others is None
            columns, column_places = (rows, row_places) if self._same else self._read(others)
            if len(row_places[0]) != len(column_places[0]):
                raise ValueError("the points must all have the same number of dimensions")
            self._shape = len(rows), len(columns)
            self._order = list(range(len(rows)))
            tree = _Cluster(row_places, self._order, 0, len(rows), leaf)
            if self._same:
                self._other_order, other_tree = self._order, tree
            else:
                self._other_order = list(range(len(columns)))
                other_tree = _Cluster(column_places, self._other_order, 0, len(columns), leaf)
            self._sizes = []                              # (rows, columns) of those of low rank
            self._full, self._low = [], []                # (start of rows, start of columns, rows), and (the same, us, vs)
            self._build(kernel, rows, columns, tree, other_tree)
        finally:
            Num.precision = old

    def _read(self, points):
        number, whole, places = _to_float if self._fast else Num, [], []
        for p in points:
            if isinstance(p, (int, float, Num, str)):
                p = number(p)
                whole.append(p)
                places.append((p,))
            else:
                p = tuple([number(c) for c in p])
                whole.append(p)
                places.append(p)
        if not places:
            raise ValueError("there must be at least one point")
        if any(len(p) != len(places[0]) for p in places) or not places[0]:
            raise ValueError("the points must all have the same number of dimensions")
        return whole, places

    def _build(self, kernel, rows, columns, tree, other_tree):
        number, zero = (_to_float, 0.0) if self._fast else (Num, Num(0))
        tolerance = _tolerance(self.precision, self._fast)
        todo = [(tree, other_tree)]
        while todo:
            r, c = todo.pop()
            here, there = self._order[r.start:r.end], self._other_order[c.start:c.end]
            distance = r.distance(c)
            if distance and min(r.size(), c.size()) <= distance:
                n, m = len(here), len(there)
                us, vs, _ = _crossed(lambda i: [number(kernel(rows[here[i]], columns[j])) for j in there],
                                     lambda j: [number(kernel(rows[i], columns[there[j]])) for i in here], n, m, tolerance / 10, min(n, m), zero)
                us, vs = _shortest(us, vs, tolerance, zero)
                if len(us) * (n + m) < n * m:
                    self._low.append((r.start, c.start, us, vs))
                    self._sizes.append((n, m))
                    continue
                self._full.append((r.start, c.start, [[sum([u[i] * v[j] for u, v in zip(us, vs)], zero) for j in range(m)] for i in range(n)]))
            elif not r.parts and not c.parts:
                self._full.append((r.start, c.start, [[number(kernel(rows[i], columns[j])) for j in there] for i in here]))
            else:
                todo += [(p, q) for p in r.parts or [r] for q in c.parts or [c]]

    @property
    def shape(self):
        """(rows, columns)."""
        return self._shape

    @property
    def is_fast(self):
        """Does it use ordinary floats?"""
        return self._fast

    @property
    def rank(self):
        """The highest rank of a block that isn't kept in full."""
        return max((len(us) for _, _, us, _ in self._low), default=0)

    @property
    def count(self):
        """How many numbers it keeps."""
        return sum(len(b) * len(b[0]) for _, _, b in self._full) + sum(len(us) * (len(us[0]) + len(vs[0])) for _, _, us, vs in self._low if us)

    @property
    def blocks(self):
        """The blocks that the matrix consists of, as (first row, first column, rows, columns, rank). The rank is None for a block that is kept in full. Rows and columns are
        counted in the order of the boxes, where points that are close together are neighbors.

        >>> A = HierarchicalMatrix(lambda x, y: 1/(1 + abs(x - y)), [k/64 for k in range(64)], leaf=16)
        >>> A.blocks[:2]
        [(48, 48, 16, 16, None), (48, 32, 16, 16, None)]
        """
        return ([(i, j, len(b), len(b[0]), None) for i, j, b in self._full] +
                [(i, j, size[0], size[1], len(us)) for (i, j, us, vs), size in zip(self._low, self._sizes)])

    def _times(self, x):
        zero = 0.0 if self._fast else Num(0)
        x, y = [x[k] for k in self._other_order], [zero] * self._shape[0]
        for i, j, block in self._full:
            some = x[j:j + len(block[0])]
            for k, row in enumerate(block, i):
                y[k] += sum(map(mul, row, some), zero)
        for i, j, us, vs in self._low:
            if us:
                some = x[j:j + len(vs[0])]
                parts = [sum(map(mul, v, some), zero) for v in vs]
                for k, row in enumerate(zip(*us), i):
                    y[k] += sum(map(mul, row, parts), zero)
        out = [zero] * len(y)
        for k, v in zip(self._order, y):
            out[k] = v
        return out

    def __matmul__(self, x):
        if isinstance(x, Matrix):
            return Matrix.from_columns([self @ x.column(k) for k in range(x.shape[1])])
        return _out_vector(self._times(_numbers(x, self._shape[1], self._fast)), self._fast)

    def __getitem__(self, place):
        try:
            i, j = place
        except TypeError:
            raise TypeError("use A[i, j] for one number") from None
        n, m = self._shape
        if not (-n <= i < n and -m <= j < m):
            raise IndexError(f"there is no place ({i}, {j})")
        i, j = self._order.index(i % n), self._other_order.index(j % m)
        for a, b, block in self._full:
            if a <= i < a + len(block) and b <= j < b + len(block[0]):
                return _out(block[i - a][j - b], self._fast)
        for a, b, us, vs in self._low:
            if us and a <= i < a + len(us[0]) and b <= j < b + len(vs[0]):
                return _out(sum(u[i - a] * v[j - b] for u, v in zip(us, vs)), self._fast)
        return Num(0)

    def to_matrix(self):
        """All the numbers, as a Matrix."""
        zero = 0.0 if self._fast else Num(0)
        out = [[zero] * self._shape[1] for _ in range(self._shape[0])]
        rows, columns = self._order, self._other_order
        for a, b, block in self._full:
            for i, row in enumerate(block, a):
                for j, v in enumerate(row, b):
                    out[rows[i]][columns[j]] = v
        for a, b, us, vs in self._low:
            for i, row in enumerate(zip(*us), a):
                for j, c in enumerate(zip(*vs), b):
                    out[rows[i]][columns[j]] = sum(map(mul, row, c), zero)
        return Matrix(out, fast=self._fast)

    def solve(self, b, precision=None, steps=None, positive=False):
        """The solution of A x = b, as an IterativeSolution.

        It uses `gmres`, or `conjugate_gradient` if you say with positive=True that the matrix is symmetric and positive definite, as covariances are. The blocks on the diagonal
        are solved exactly to make that quicker. Without a precision it takes that of the matrix, as more digits would mean nothing.

        >>> points = [k/300 for k in range(300)]
        >>> A = HierarchicalMatrix(lambda x, y: exp(-abs(x - y)) + (x == y), points)
        >>> s = A.solve([1]*300, positive=True)
        >>> s.converged, abs((A @ s.x)[17] - 1) < 1e-7
        (True, True)
        """
        if self._shape[0] != self._shape[1]:
            raise ValueError("this needs a square matrix")
        precision = self.precision if precision is None else precision
        return (conjugate_gradient if positive else gmres)(self, b, precondition=_OwnBlocks(self) if self._same else None, precision=precision, steps=steps)

    def __repr__(self):
        n, m = self._shape
        return (f"<{n}x{m} hierarchical matrix with {len(self._full) + len(self._low)} blocks, rank up to {self.rank}, "
                f"{100 * self.count / (n * m):.3g}% of the numbers>")
