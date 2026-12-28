"""Methods that turn a sequence into averages, as infinite matrices."""

from ..core.matrix import Matrix
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import _is_function

__all__ = ["SummationMethod"]


def _whole(n, least, what):
    if not isinstance(n, int) or n < least:
        raise ValueError(f"{what} must be a whole number, {least} or more")
    return n


class SummationMethod:
    """A way to average a sequence: the n-th average is the sum of a(n, k)*s(k) for k from 0 to n.

    Parameters
    ----------
    entry : function of n and k
        The number in row n and column k of the matrix, both from 0 on. Above the diagonal it isn't asked for.
    name : str, optional
        What to call it.

    Raises
    ------
    TypeError
        If entry isn't a function.

    See Also
    --------
    cesaro_sum, euler_sum : Sums from such averages.
    summability : Which methods work for a series.
    shanks, levin : Ways to get to a limit sooner, which aren't matrices.

    Notes
    -----
    A method is regular if it gives every sequence that converges its ordinary limit. By the theorem of Silverman and Toeplitz that is so if each column
    goes to 0, the row sums go to 1, and the sums of the absolute values in the rows stay bounded.

    ``A @ B`` is the method that takes the averages B first and then A of them.

    Examples
    --------
    The running totals of 1 - 1 + 1 - 1 + ... are 1, 0, 1, 0, ... Their averages:

    >>> C = SummationMethod.cesaro(1)
    >>> C
    <summation method (C, 1)>
    >>> [str(v) for v in C.means([1, 0, 1, 0, 1, 0])][1::2]
    ['0.5', '0.5', '0.5']
    >>> C.is_regular()
    True

    One that isn't regular, because it halves everything:

    >>> SummationMethod(lambda n, k: 0.5 if n == k else 0).why_not_regular()
    'the row sums go to about 0.5, not to 1'
    """

    def __init__(self, entry, name=None):
        if not _is_function(entry):
            raise TypeError("entry must be a function of n and k")
        self._make = lambda n: [Num(entry(n, k)) for k in range(n + 1)]
        self._name, self._rows, self._digits = name, [], 0

    @classmethod
    def _of(cls, make, name):
        out = cls(lambda n, k: 0, name)
        out._make = make
        return out

    def __repr__(self):
        return f"<summation method {self._name}>" if self._name else "<summation method>"

    # ---- the well-known ones ----

    @classmethod
    def cesaro(cls, order=1):
        """The averages (C, k) of Cesaro. The order k is a number above -1. For 1 they are the plain averages, and for 0 nothing is changed."""
        r = Num(order)
        if not r.is_real() or r <= -1:
            raise ValueError("the order must be a number above -1")

        def make(n):
            parts, whole = [Num(1)], Num(1)
            for j in range(1, n + 1):
                parts.append(parts[-1] * (j + r - 1) / j)
                whole = whole * (j + r) / j
            return [v / whole for v in reversed(parts)]
        return cls._of(make, f"(C, {r})")

    @classmethod
    def holder(cls, order=1):
        """The averages (H, k) of Holder: plain averages, k times one after the other. They sum the same series as (C, k), to the same values."""
        _whole(order, 0, "the order")

        def make(n):
            row = [Num(0)] * n + [Num(1)]
            for _ in range(order):                       # the row times the matrix with 1/(j + 1) in row j
                total, new = Num(0), []
                for j in range(n, -1, -1):
                    total += row[j] / (j + 1)
                    new.append(total)
                row = new[::-1]
            return row
        return cls._of(make, f"(H, {order})")

    @classmethod
    def euler(cls, q=1):
        """The averages (E, q) of Euler, with the weights of coins that fall: k heads among n, with a chance of 1/(1 + q) for heads. q is 0 or more."""
        q = Num(q)
        if not q.is_real() or q < 0:
            raise ValueError("q must be 0 or more")

        def make(n):
            if not q:
                return [Num(0)] * n + [Num(1)]
            row, c = [], (q / (1 + q)) ** n
            for k in range(n + 1):
                row.append(c)
                c = c * (n - k) / ((k + 1) * q)
            return row
        return cls._of(make, f"(E, {q})")

    @classmethod
    def riesz(cls, weights):
        """Averages where s(k) always has the same weight. weights is a function of k. With 1/(k + 1) they are the logarithmic averages."""
        return cls._weighted(weights, False, "Riesz")

    @classmethod
    def norlund(cls, weights):
        """Averages where the weight depends on how far back s(k) is: weights(0) is for the newest one, s(n)."""
        return cls._weighted(weights, True, "Norlund")

    @classmethod
    def _weighted(cls, weights, back, name):
        if not _is_function(weights):
            raise TypeError("weights must be a function")

        def make(n):
            row = [Num(weights(k)) for k in range(n + 1)]
            whole = sum(row, Num(0))
            if not whole:
                raise ZeroDivisionError(f"the first {n + 1} weights add up to 0")
            return [v / whole for v in (reversed(row) if back else row)]
        return cls._of(make, f"of {name}")

    @classmethod
    def hausdorff(cls, moments):
        """The method of Hausdorff for a sequence of moments, a function of n: a(n, k) = binomial(n, k) * (the difference of order n - k of the moments at k).

        All (C, k), (H, k) and (E, q) are of this kind, and any two of them can be swapped. For it to be regular, moments(n) must be the integral of
        x**n over a measure on [0, 1] with the total 1 and nothing at 0."""
        if not _is_function(moments):
            raise TypeError("moments must be a function of n")

        def make(n):
            old = Num.precision
            Num.precision = old + 2 * n // 3 + 5         # the differences cancel, and c is large
            try:
                values, row = [Num(moments(Num(j))) for j in range(n + 1)], [Num(0)] * (n + 1)
                c = Num(1)
                for m in range(n + 1):                   # values holds the differences of order m
                    row[n - m] = c * values[-1]
                    values = [a - b for a, b in zip(values, values[1:])]
                    c = c * (n - m) / (m + 1)
            finally:
                Num.precision = old
            return [v + 0 for v in row]
        return cls._of(make, "of Hausdorff")

    # ---- what it does ----

    def _row(self, n):
        if self._digits < Num.precision:
            self._rows, self._digits = {}, Num.precision
        if n not in self._rows:
            self._rows[n] = self._make(n)
        return self._rows[n]

    def matrix(self, n):
        """The first n rows and columns, as a Matrix."""
        _whole(n, 1, "n")
        return Matrix([self._rounded(lambda: self._row(i)) + [Num(0)] * (n - 1 - i) for i in range(n)])

    @staticmethod
    def _rounded(work):
        """A list of numbers that is worked out with a few more digits."""
        old = Num.precision
        Num.precision = old + 10
        try:
            values = work()
        finally:
            Num.precision = old
        return [v + 0 for v in values]

    def means(self, values):
        """The averages of a list of numbers, as a list of the same length. For a series, give its running totals."""
        values = [Num(v) for v in values]
        return self._rounded(lambda: [sum((a * v for a, v in zip(self._row(n), values)), Num(0)) for n in range(len(values))])

    def series_means(self, f, count, start=0):
        """The first ``count`` averages of the running totals of a series. f gives its n-th term."""
        totals, total = [], Num(0)
        for n in range(start, start + _whole(count, 1, "count")):
            total += Num(f(Num(n)))
            totals.append(total)
        return self.means(totals)

    def __matmul__(self, other):
        if not isinstance(other, SummationMethod):
            return NotImplemented

        def make(n):
            row, out = self._row(n), [Num(0)] * (n + 1)
            for j, v in enumerate(row):
                if v:
                    for k, w in enumerate(other._row(j)):
                        out[k] += v * w
            return out
        names = [m._name or "one of your own" for m in (self, other)]
        return SummationMethod._of(make, f"{names[0]} after {names[1]}")

    def why_not_regular(self):
        """What is wrong if the method isn't regular, or None if nothing is.

        It looks at rows up to number 400, so this is evidence and not a proof."""
        old = Num.precision
        Num.precision = min(old, 25)
        try:
            return _wrong([self._row(n) for n in (100, 200, 400)])
        finally:
            Num.precision = old

    def is_regular(self):
        """Does it give every sequence that converges its limit? It looks at rows up to number 400, so this is evidence and not a proof."""
        return self.why_not_regular() is None

    def includes(self, other, rows=64):
        """Does this method give every sequence that ``other`` can average to a limit the same limit?

        That is so if this method after the inverse of the other one is regular. It looks at rows up to number ``rows``, so this is evidence and not a proof."""
        _whole(rows, 16, "rows")
        if not isinstance(other, SummationMethod):
            raise TypeError("other must be a SummationMethod")
        old = Num.precision
        Num.precision = old + rows
        try:
            found = []
            for n in (rows // 4, rows // 2, rows):
                left, row = list(self._row(n)), [Num(0)] * (n + 1)
                for k in range(n, -1, -1):               # row * other = left, from the last column on
                    below = other._row(k)
                    if not below[k]:
                        raise ZeroDivisionError("the other method has a 0 on its diagonal, so it has no inverse")
                    row[k] = left[k] / below[k]
                    for j in range(k):
                        left[j] -= row[k] * below[j]
                found.append(row)
            return _wrong(found) is None
        finally:
            Num.precision = old


def _wrong(rows):
    """Which condition of Silverman and Toeplitz these three rows of a matrix don't seem to go along with, or None."""
    tiny = Num("1e-12")

    def shrinks(sizes):
        return sizes[2] <= tiny or sizes[2] <= sizes[0] * Num("0.9") and sizes[2] <= sizes[1]
    size = [sum(map(abs, row), Num(0)) for row in rows]
    if size[2] > size[1] * Num("1.05") and size[1] > size[0] * Num("1.05"):
        return "the sums of the absolute values in the rows seem to grow without end"
    total = [sum(row, Num(0)) for row in rows]
    if not shrinks([abs(v - 1) for v in total]):
        return f"the row sums go to about {_round_to(total[2], abs(total[2]) + 1, 3)}, not to 1"
    for k in range(5):
        if not shrinks([abs(row[k]) for row in rows]):
            return f"column {k} doesn't go to 0"
    return None
