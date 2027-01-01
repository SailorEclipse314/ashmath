"""Tensor trains: tables with very many indices."""

from ..calculus.quadrature import gauss_rule
from ..calculus.series import _Infinity
from ..core.matrix import _to_float
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.randomness import Random
from .low_rank import _crossed
from .plain_lists import _digits, _enough, _length, _numbers, _orthogonal, _out, _root, _singular, _tolerance

__all__ = ["TensorTrain", "tensor_train_integral"]


def _left_columns(core):
    """The core as a matrix with rows (a, i): its columns."""
    return [list(c) for c in zip(*[right for left in core for right in left])]


def _from_left(columns, n):
    """The core back from such columns."""
    rows = [list(r) for r in zip(*columns)]
    return [rows[a:a + n] for a in range(0, len(rows), n)]


def _joined(M, core, zero):
    """The core with M (rows of lists) in front: sum over a of M[c][a] core[a][i][b]."""
    n, r = len(core[0]), len(core[0][0])
    return [[[sum([row[a] * core[a][i][b] for a in range(len(core))], zero) for b in range(r)] for i in range(n)] for row in M]


# ---------------------------------------------------------------------------
# Finding a train without looking at the whole table. Between any two
# neighbours k and k + 1 the table is a matrix: rows (i1..ik), columns
# (i(k+1)..id). For each cut we keep a few rows and columns that are enough for
# all others. A sweep improves them from one cut to the next, with a cross
# approximation of the small matrix from the rows and columns next to it.
# ---------------------------------------------------------------------------

def _find(f, shape, tolerance, most, zero, sweeps=30):
    d, seen, chance = len(shape), {}, Random(1)

    def value(place):
        v = seen.get(place)
        if v is None:
            v = seen[place] = f(place)
        return v

    def anywhere():
        return tuple([chance.randrange(n) for n in shape])

    if d == 1:
        return [[[[value((i,))] for i in range(shape[0])]]]
    tries = [(0,) * d, tuple([n // 2 for n in shape]), tuple([n - 1 for n in shape])]
    best = max(tries + [anywhere() for _ in range(30)], key=lambda p: abs(value(p)))
    for _ in range(3000):
        if value(best):
            break
        best = anywhere()
    if not value(best):
        return [[[[zero] for _ in range(n)]] for n in shape]
    anchor = [best]                                       # a place with a number that isn't 0, and that the next small matrix has too
    lefts, rights = [[best[:k]] for k in range(d + 1)], [[best[k:]] for k in range(d + 1)]

    def improve(k, patience):
        """New rows and columns between k and k + 1. It returns the matrix that gives all rows of the small one from those that were chosen."""
        rows = [a + (i,) for a in lefts[k] for i in range(shape[k])]
        columns = [(i,) + b for i in range(shape[k + 1]) for b in rights[k + 2]]
        us, _, pivots = _crossed(lambda i: [value(rows[i] + c) for c in columns], lambda j: [value(r + columns[j]) for r in rows], len(rows), len(columns), tolerance, most, zero,
                                 rows.index(anchor[0][:k + 1]), patience)
        anchor[0] = rows[pivots[0][0]] + columns[pivots[0][1]]
        for c in range(len(us) - 1, -1, -1):              # us has a triangle in the chosen rows
            u = us[c]
            for p in range(c + 1, len(us)):
                factor = u[pivots[p][0]]
                if factor:
                    u = [x - factor * y for x, y in zip(u, us[p])]
            us[c] = [x / u[pivots[c][0]] for x in u]
        lefts[k + 1], rights[k + 1] = [rows[i] for i, _ in pivots], [columns[j] for _, j in pivots]
        return us

    for turn in range(sweeps):
        for k in range(d - 2, -1, -1):
            improve(k, 3 << turn)
        cores = [_from_left(improve(k, 3 << turn), shape[k]) for k in range(d - 1)]
        cores.append([[[value(a + (i,))] for i in range(shape[-1])] for a in lefts[d - 1]])
        size, worst, where = max(map(abs, seen.values())), zero, None
        for _ in range(60):
            p = anywhere()
            off = abs(value(p) - _value(cores, p, zero))
            if off > abs(worst):
                worst, where = off, p
        if abs(worst) <= 100 * tolerance * size:
            return cores
        if any(len(some) >= most for some in lefts):
            return cores                                  # the rank that was asked for isn't enough
        for k in range(1, d):
            if where[:k] not in lefts[k]:
                lefts[k].append(where[:k])
            if where[k:] not in rights[k]:
                rights[k].append(where[k:])
    raise ValueError("no tensor train with a low rank was found. Allow a lower precision, or set a rank")


def _value(cores, place, zero):
    row = cores[0][0][place[0]]
    for core, i in zip(cores[1:], place[1:]):
        row = [sum([v * left[i][b] for v, left in zip(row, core)], zero) for b in range(len(core[0][0]))]
    return row[0]


class TensorTrain:
    """A table with very many indices, kept as a chain of small tables.

    Parameters
    ----------
    cores : list
        The small tables. ``cores[k][a][i][b]`` is a number, where i is the index of the big table, a runs over as many places as b in the one before, and in the first and last one
        a and b have only one place.
    fast : bool, optional
        Use ordinary floats.

    Raises
    ------
    ValueError
        If neighbours don't fit together.

    See Also
    --------
    tensor_train_integral : Integrals over many variables.
    LowRankMatrix : The same for two indices.

    Notes
    -----
    The number at (i, j, ..., m) is the product of matrices A(i) B(j) ... Z(m), one for each index. A table with 30 indices of 10 values each has 10**30 numbers, but as a train
    with ranks of 5 it needs fewer than 7500 (Oseledets, 2011). In physics it is called a matrix product state.

    For trains of the same shape ``S + T``, ``S - T``, ``S * T`` (place by place) and ``k * T`` work, and ``T[i, j, ..., m]`` is one number. Sums and products have larger ranks,
    and `TensorTrain.rounded` makes them as small as possible.

    Examples
    --------
    >>> T = TensorTrain.from_function(lambda *i: 1/(1 + sum(i)), (10,)*8)
    >>> T
    <tensor train 10x10x10x10x10x10x10x10, ranks 1, 9, 10, 10, 11, 10, 10, 9, 1, 6180 numbers instead of 100000000>
    >>> abs(T[1, 2, 3, 4, 5, 6, 7, 8] - Num(1)/37) < Num("1e-8")
    True
    >>> round(T.sum() / 10**8, 7)                     # the average
    0.028566
    """

    __slots__ = ("_cores", "_fast")

    def __init__(self, cores, fast=False):
        number, self._fast = _to_float if fast else Num, bool(fast)
        self._cores = [[[[number(v) for v in b] for b in a] for a in core] for core in cores]
        if not self._cores:
            raise ValueError("a tensor train needs at least one core")
        before = 1
        for core in self._cores:
            if len(core) != before or not core[0] or not core[0][0] or any(len(a) != len(core[0]) or any(len(b) != len(core[0][0]) for b in a) for a in core):
                raise ValueError("the cores don't fit together")
            before = len(core[0][0])
        if before != 1:
            raise ValueError("the last core must end with one place")

    @classmethod
    def _make(cls, cores, fast):
        self = object.__new__(cls)
        self._cores, self._fast = cores, fast
        return self

    @classmethod
    def from_function(cls, f, shape, precision=8, rank=None, fast=None):
        """The train of the table ``f(i, j, ...)``, where each index counts from 0 up to the number in shape.

        It only calls f at a small part of all places, and chooses them itself. At some more places it checks that the answer is right, so with a peak that is only seen from close
        by, it may miss that. The precision is compared with the largest number that it saw. The rank is a limit: if you set it, the answer can be less precise.

        With 2 values for each index you can keep a function on a very fine grid, where the indices are the digits of the place in base 2:

        >>> def f(*digits):
        ...     return exp(-sum(b * Num(2)**-(k + 1) for k, b in enumerate(digits)))
        >>> T = TensorTrain.from_function(f, (2,)*40, precision=20)         # 2**40 points between 0 and 1
        >>> max(T.ranks), T.count
        (1, 80)
        >>> abs(T.sum()/2**40 - (1 - exp(-1))) < Num("1e-12")
        True
        """
        if not callable(f):
            raise TypeError("this needs a function of the indices")
        shape = [_whole_number(n, "a size") for n in shape]
        if not shape or min(shape) < 1:
            raise ValueError("the shape needs at least one index, and each needs at least one value")
        precision, fast = _digits(precision, fast)
        old = Num.precision
        if not fast:
            Num.precision = precision + 10
        try:
            number = _to_float if fast else Num
            most = 1000 if rank is None else _whole_number(rank, "rank")
            if most < 1:
                raise ValueError("the rank must be 1 or more")
            tolerance, zero = _tolerance(precision, fast), 0.0 if fast else Num(0)
            found = cls._make(_find(lambda p: number(f(*p)), shape, max(tolerance / 100, 1e-14) if fast else tolerance / 100, most, zero), fast)
            return found._cut(tolerance / 10, zero, None)
        finally:
            Num.precision = old

    @classmethod
    def from_table(cls, table, precision=10, rank=None, fast=False):
        """The train of a table that you have in full, as lists in lists. No other train with the same ranks is much closer (by a factor of the root of the number of cuts).

        >>> TensorTrain.from_table([[[1, 2], [2, 4]], [[3, 6], [6, 12]]]).ranks
        [1, 1, 1, 1]
        """
        shape, level = [], table
        while isinstance(level, (list, tuple)):
            shape.append(len(level))
            level = level[0]

        def look(p):
            v = table
            for i in p:
                v = v[i]
            return v

        number, zero = (_to_float, 0.0) if fast else (Num, Num(0))
        # the exact train, with the table in the last core
        flat = [()]
        for n in shape[:-1]:
            flat = [p + (i,) for p in flat for i in range(n)]
        cores, one = [], zero + 1
        size = 1
        for n in shape[:-1]:
            cores.append([[[one if b == a * n + i else zero for b in range(size * n)] for i in range(n)] for a in range(size)])
            size *= n
        cores.append([[[number(look(p + (i,)))] for i in range(shape[-1])] for p in flat])
        return cls._make(cores, bool(fast)).rounded(precision, rank)

    @property
    def cores(self):
        """The small tables, as lists in lists."""
        return [[[[_out(v, self._fast) for v in b] for b in a] for a in core] for core in self._cores]

    @property
    def shape(self):
        """How many values each index has."""
        return tuple([len(core[0]) for core in self._cores])

    @property
    def ranks(self):
        """How many numbers go from one core to the next, with the 1 at each end."""
        return [1] + [len(core[0][0]) for core in self._cores]

    @property
    def is_fast(self):
        """Does it use ordinary floats?"""
        return self._fast

    @property
    def count(self):
        """How many numbers it keeps."""
        return sum(len(core) * len(core[0]) * len(core[0][0]) for core in self._cores)

    def _zero(self):
        return 0.0 if self._fast else Num(0)

    def __getitem__(self, place):
        place = place if isinstance(place, tuple) else (place,)
        shape = self.shape
        if len(place) != len(shape):
            raise IndexError(f"this needs {len(shape)} indices")
        if any(not -n <= i < n for i, n in zip(place, shape)):
            raise IndexError(f"there is no place {place}")
        return _out(_value(self._cores, place, self._zero()), self._fast)

    def to_table(self):
        """All numbers, as lists in lists. Only for small ones."""
        zero, shape = self._zero(), self.shape

        def level(row, k):
            if k == len(shape):
                return _out(row[0], self._fast)
            core = self._cores[k]
            return [level([sum([v * left[i][b] for v, left in zip(row, core)], zero) for b in range(len(core[0][0]))], k + 1) for i in range(shape[k])]
        return level([zero + 1], 0)

    def _alike(self, other):
        if self.shape != other.shape:
            raise ValueError(f"the shapes {self.shape} and {other.shape} don't fit")
        if self._fast == other._fast:
            return self, other
        return TensorTrain(self._cores, fast=True), TensorTrain(other._cores, fast=True)

    def __add__(self, other):
        if not isinstance(other, TensorTrain):
            return NotImplemented
        s, t = self._alike(other)
        zero, d = s._zero(), len(s._cores)
        if d == 1:
            return self._make([[[[a[0] + b[0]] for a, b in zip(s._cores[0][0], t._cores[0][0])]]], s._fast)
        cores = []
        for k, (x, y) in enumerate(zip(s._cores, t._cores)):
            if k == 0:
                cores.append([[a + b for a, b in zip(x[0], y[0])]])
            elif k == d - 1:
                cores.append(x + y)
            else:
                p, q = len(x[0][0]), len(y[0][0])
                cores.append([[b + [zero] * q for b in a] for a in x] + [[[zero] * p + b for b in a] for a in y])
        return self._make(cores, s._fast)

    def __mul__(self, other):
        if isinstance(other, TensorTrain):
            s, t = self._alike(other)
            return self._make([[[[v * w for v in a[i] for w in b[i]] for i in range(len(a))] for a in x for b in y] for x, y in zip(s._cores, t._cores)], s._fast)
        if not isinstance(other, (int, float, complex, Num)):
            return NotImplemented
        k = _to_float(other) if self._fast else Num(other)
        return self._make([[[[k * v for v in b] for b in a] for a in self._cores[0]]] + self._cores[1:], self._fast)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other if isinstance(other, TensorTrain) else NotImplemented

    def __truediv__(self, k):
        return self * (1 / Num(k))

    def weighted_sum(self, weights):
        """The sum of all numbers, each times weights[0][i] * weights[1][j] * ... One list for each index. This takes no longer than reading a few numbers of the table.

        >>> T = TensorTrain.from_function(lambda i, j, k: i + 2*j*k, (3, 3, 3), precision=30)
        >>> T.weighted_sum([[1, 1, 1], [0, 1, 0], [0, 0, 1]]) == sum(T[i, 1, 2] for i in range(3)) 
        True
        """
        if len(weights) != len(self._cores):
            raise ValueError(f"this needs {len(self._cores)} lists of weights")
        zero, row = self._zero(), [self._zero() + 1]
        for core, w in zip(self._cores, weights):
            w = _numbers(w, len(core[0]), self._fast, "a list of weights")
            row = [sum([v * sum([p * left[i][b] for i, p in enumerate(w) if p], zero) for v, left in zip(row, core)], zero) for b in range(len(core[0][0]))]
        return _out(row[0], self._fast)

    def sum(self):
        """The sum of all numbers."""
        return self.weighted_sum([[1] * n for n in self.shape])

    def dot(self, other):
        """The sum of conjugate(S[i, j, ...]) * T[i, j, ...]."""
        s, t = self._alike(other)
        return _out(s._dot(t), self._fast or other._fast)

    def _dot(self, other):
        zero = self._zero()
        table = [[zero + 1]]                              # [a][b]
        for x, y in zip(self._cores, other._cores):
            p, q = range(len(x[0][0])), range(len(y[0][0]))
            half = [[[sum([row[b] * y[b][i][c] for b in range(len(y))], zero) for c in q] for i in range(len(x[0]))] for row in table]
            table = [[sum([x[a][i][c].conjugate() * half[a][i][e] for a in range(len(x)) for i in range(len(x[0]))], zero) for e in q] for c in p]
        return table[0][0]

    def norm(self):
        """The root of the sum of the squares of all numbers."""
        return _out(_root(abs(self._dot(self))), self._fast)

    def rounded(self, precision=None, rank=None):
        """The same with ranks that are as low as possible, if this many digits are enough (compared with `norm`), or with ranks of at most this.

        >>> T = TensorTrain.from_function(lambda i, j, k: i + j + k, (5, 5, 5), precision=30)
        >>> S = T + T - T
        >>> S.ranks, S.rounded().ranks
        ([1, 6, 6, 1], [1, 2, 2, 1])
        """
        goal = (1e-13 if self._fast else Num(10) ** (5 - Num.precision)) if precision is None else _tolerance(_whole_number(precision, "precision"), self._fast)
        return self._cut(goal, self._zero(), None if rank is None else _whole_number(rank, "rank"))

    def _cut(self, goal, zero, most):
        cores, d = list(self._cores), len(self._cores)
        for k in range(d - 1, 0, -1):                     # so that everything to the right of a cut keeps lengths
            n, r = len(cores[k][0]), len(cores[k][0][0])
            q, up = _orthogonal([[v for right in left for v in right] for left in cores[k]], zero)
            if not q:
                return self._make([[[[zero] for _ in range(n)]] for n in self.shape], self._fast)
            cores[k] = [[u[i * r:(i + 1) * r] for i in range(n)] for u in q]
            cores[k - 1] = [[[sum([v * w for v, w in zip(right, row)], zero) for row in up] for right in left] for left in cores[k - 1]]
        for k in range(d - 1):
            columns = _left_columns(cores[k])
            u, s, v = _singular(columns, zero)
            if k == 0:
                goal = goal * _length(s, zero) / _root(zero + d - 1)
            keep = max(1, _enough(s, goal, zero))
            if most is not None:
                keep = min(keep, max(1, most))
            cores[k] = _from_left(u[:keep], len(cores[k][0]))
            cores[k + 1] = _joined([[s[c] * w.conjugate() for w in v[c]] for c in range(keep)], cores[k + 1], zero)
        return self._make(cores, self._fast)

    def __repr__(self):
        whole = 1
        for n in self.shape:
            whole *= n
        return f"<tensor train {'x'.join(map(str, self.shape))}, ranks {', '.join(map(str, self.ranks))}, {self.count} numbers instead of {whole}>"


def tensor_train_integral(f, *ranges, precision=8, points=None, fast=None):
    """The integral of a smooth function of many variables over a box, with many more digits than random points can give.

    Parameters
    ----------
    f : function
        A function of as many numbers as there are ranges.
    *ranges : (number, number)
        The ends for each variable.
    precision : int, optional
        How many digits should be right, compared with the largest value of f times the volume.
    points : int, optional
        How many points of Gauss's rule to use in each direction. If you leave it out, it takes more and more until two answers agree.
    fast : bool, optional
        Use ordinary floats. If you leave it out, that depends on whether they have enough digits.

    Returns
    -------
    Num
        The integral.

    Raises
    ------
    ValueError
        If the function needs ranks that are too high, or more than 60 points in each direction.

    See Also
    --------
    monte_carlo_integral : For functions with jumps, or without any structure.
    integral : For one variable.
    TensorTrain : How the values are kept.

    Notes
    -----
    A grid of 10 points in each of 10 directions has 10**10 points. This only calls f at a few thousands of them, chosen with a tensor train. That works for functions where each
    variable has only a little to do with the others across every cut through their list, so their order can matter.

    Examples
    --------
    >>> value = tensor_train_integral(lambda *x: exp(-sum(x)**2 / 10), *[(0, 1)]*6, precision=8)
    >>> round(value, 7)
    0.4208211
    """
    if not ranges:
        raise ValueError("give a range for each variable, such as (0, 1)")
    precision, fast = _digits(precision, fast)
    ends = []
    for r in ranges:
        a, b = r
        if isinstance(a, _Infinity) or isinstance(b, _Infinity):
            raise ValueError("the ranges must be finite. Substitute a variable such as x = t/(1 - t) first")
        ends.append((Num(a), Num(b)))
    old, Num.precision = Num.precision, max(precision, 5) + 10
    try:
        before = None
        for n in (6, 10, 16, 24, 36, 60) if points is None else (_whole_number(points, "points"),):
            nodes, weights = gauss_rule("legendre", n)
            grid, some = [], []
            for a, b in ends:
                xs, ws = [(a + b) / 2 + (b - a) / 2 * x for x in nodes], [(b - a) / 2 * w for w in weights]
                grid.append([_to_float(x) for x in xs] if fast else xs)
                some.append(ws)
            T = TensorTrain.from_function(lambda *p: f(*[g[i] for g, i in zip(grid, p)]), [n] * len(ends), precision=min(precision + 1, 13) if fast else precision + 2, fast=fast)
            value = T.weighted_sum(some)
            size = sum(abs(w) for w in some[0])
            for ws in some[1:]:
                size *= sum(abs(w) for w in ws)
            size *= T.norm() / Num(n) ** (Num(len(ends)) / 2)                     # volume times the usual size of f
            if points is not None or before is not None and abs(value - before) <= 3 * Num(10) ** -precision * size:
                break
            before = value
        else:
            raise ValueError("the function isn't smooth enough for this. Split a range, or use monte_carlo_integral")
    finally:
        Num.precision = old
    kept, Num.precision = Num.precision, min(old, precision + 3)
    try:
        return value + 0
    finally:
        Num.precision = kept
