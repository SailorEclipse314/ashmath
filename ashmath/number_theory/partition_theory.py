"""Partitions: the ways to write a whole number as a sum, ignoring the order."""

from collections import deque

from ..core.functions import cos, exp, floor, pi, sqrt
from ..core.integers import _isqrt
from ..core.num import Num
from ..core.precision import _whole_number

__all__ = ["partition", "partitions", "partition_series", "conjugate_partition", "partition_rank",
           "partition_crank", "partition_rank_counts", "partition_crank_counts", "durfee_square",
           "frobenius_symbol", "hook_lengths", "ferrers_diagram"]


# ---------------------------------------------------------------------------
# How many there are, without conditions
# ---------------------------------------------------------------------------

_known = [1]
_FEW = 3000                     # up to here the recurrence is used, and remembered


def _table(n):
    """[p(0), ..., p(n)] or longer, from Euler's pentagonal number recurrence."""
    p = _known
    while len(p) <= n:
        m = len(p)
        total, k = 0, 1
        while True:
            g1 = k * (3 * k - 1) // 2          # generalized pentagonal numbers
            if g1 > m:
                break
            sign = 1 if k % 2 else -1
            total += sign * p[m - g1]
            g2 = k * (3 * k + 1) // 2
            if g2 <= m:
                total += sign * p[m - g2]
            k += 1
        p.append(total)
    return p


def _by_formula(n):
    """p(n) from the Hardy-Ramanujan-Rademacher series:

        p(n) = 4/(24*n - 1) * (sum over k of A(k) * (cosh(c/k) - sinh(c/k)*k/c))

    with c = pi*sqrt(24*n - 1)/6, and A(k) a sum of cosines. Rademacher's bound
    for the rest says how many k are enough to be within 1/4 of p(n).
    """
    old = Num.precision
    try:
        Num.precision = 20
        last = _isqrt(n) // 4 + 40
        while True:
            up = exp(pi() * sqrt(Num(2 * n) / 3) / last)
            rest = 1.12 / sqrt(Num(last)) + Num("0.06") * sqrt(Num(last) / (n - 1)) * up / 2
            if rest < 0.25:
                break
            last += last // 10
        digits = int(pi() * sqrt(Num(24 * n)) / 6 / Num("2.3")) + 25
        Num.precision = digits
        full = pi() * sqrt(Num(24 * n - 1)) / 6
        total = Num(0)
        for k in range(1, last + 1):
            r, waves = n % k, []                # those l with l*(3*l + 1)/2 = -n modulo k
            for l in range(2 * k):
                if not r:
                    waves.append(l)
                r = (r + 3 * l + 2) % k
            if not waves:
                continue
            Num.precision = digits // k + 25    # the later terms are far smaller
            turn, c = pi() / (6 * k), full / k
            a = sum(((-1) ** l * cos((6 * l + 1) * turn) for l in waves), Num(0))
            up = exp(c)
            term = a * ((up + 1 / up) - (up - 1 / up) / c) / 2
            Num.precision = digits
            total += term
        return int(floor(total * 4 / (24 * n - 1) + Num("0.5")))
    finally:
        Num.precision = old


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

class _Rule:
    """Which partitions to take."""

    def __init__(self, parts, length, max_part, distinct, repeat, gap):
        self.length = self._least(length, "length", 0)
        self.max_part = self._least(max_part, "max_part", 0)
        self.repeat = self._least(repeat, "repeat", 1)
        self.gap = self._least(gap, "gap", 0) or 0
        if distinct or self.repeat == 1:
            self.gap = max(self.gap, 1)
        if parts is None or callable(parts):
            self.parts = parts
        else:
            self.parts = {self._least(k, "a part", 1) for k in parts}.__contains__

    @staticmethod
    def _least(k, what, least):
        if k is None:
            return None
        k = _whole_number(k, what)
        if k < least:
            raise ValueError(f"{what} must be {least} or more")
        return k

    def allowed(self, n):
        """The parts it can have, up to n."""
        most = n if self.max_part is None else min(n, self.max_part)
        return [k for k in range(1, most + 1) if self.parts is None or self.parts(k)]

    def count(self, n):
        """How many partitions of n."""
        free = self.parts is None and (self.repeat is None or self.gap)
        if free and self.max_part is None:
            if self.length is None and not self.gap:
                return _table(n)[n] if n < max(_FEW, len(_known)) else _by_formula(n)
            if self.length is not None:
                # Take 1 from every part, and also the gaps. What is left has at most
                # `length` parts, or turned around, no part above that.
                n -= self.length + self.gap * self.length * (self.length - 1) // 2
                return _Rule(None, None, self.length, False, None, 0).counts(n)[n] if n >= 0 else 0
        return self.counts(n)[n]

    def counts(self, n):
        """How many partitions of 0, 1, ..., n.

        The generating function up to q**n is one very long number, with `size` bits
        for each coefficient, so that multiplying by 1 + q**k is a shift and a sum.
        With a length there is one for each number of parts."""
        size = (4 * (_isqrt(n) + 1) // 8 + 1) * 8              # p(n) < 2**(3.71*sqrt(n))

        def shifted(x, k):
            return (x & ((1 << size * (n + 1 - k)) - 1)) << size * k if k <= n else 0

        by_length = self.length is not None
        rows = [1] + [0] * (self.length if by_length else 0)
        ks = self.allowed(n)
        if self.gap:
            # rows for parts up to k are those up to k - 1, and k put on top of those
            # up to k - gap.
            before = deque([rows] * self.gap, self.gap)        # up to k - gap, ..., k - 1
            chosen = set(ks)
            for k in range(1, ks[-1] + 1 if ks else 1):
                if k in chosen:
                    old = before[0]
                    if by_length:
                        rows = rows[:1] + [x + shifted(y, k) for x, y in zip(rows[1:], old)]
                    else:
                        rows = [rows[0] + shifted(old[0], k)]
                before.append(rows)
        else:
            for k in ks:
                limit = self.repeat
                if by_length:
                    for i in range(1, len(rows)):
                        rows[i] += shifted(rows[i - 1], k)
                    if limit:
                        for i in range(len(rows) - 1, limit, -1):
                            rows[i] -= shifted(rows[i - limit - 1], k * (limit + 1))
                else:                                          # 1 + q**k + q**(2*k) + ...
                    step = k
                    while step <= n:
                        rows[0] += shifted(rows[0], step)
                        step *= 2
                    if limit:
                        rows[0] -= shifted(rows[0], k * (limit + 1))
        data = rows[-1].to_bytes(size // 8 * (n + 1), "little")
        return [int.from_bytes(data[i:i + size // 8], "little") for i in range(0, len(data), size // 8)]

    def list(self, n):
        """The partitions of n, biggest parts first."""
        ks = self.allowed(n)[::-1]
        dead = set()                                           # where nothing was found

        def fill(n, i, left):
            """Those of n with the parts ks[i], ks[i + 1], ..., and `left` of them."""
            if not n:
                if not left:
                    yield ()
                return
            while i < len(ks) and ks[i] > n:
                i += 1
            if i == len(ks) or left == 0 or (n, i, left) in dead:
                return
            if left is not None and left * ks[i] < n:
                return
            found = False
            for j in range(i, len(ks)):
                k = ks[j]
                most = 1 if self.gap else n // k
                if self.repeat:
                    most = min(most, self.repeat)
                if left is not None:
                    most = min(most, left)
                after = j + 1
                while self.gap > 1 and after < len(ks) and ks[after] > k - self.gap:
                    after += 1
                for times in range(most, 0, -1):
                    for rest in fill(n - times * k, after, None if left is None else left - times):
                        found = True
                        yield (k,) * times + rest
            if not found:
                dead.add((n, i, left))
        return list(fill(n, 0, self.length))


def partition(n, parts=None, length=None, max_part=None, distinct=False, repeat=None, gap=None):
    """The partition function p(n): in how many ways n is a sum.

    More exactly, how many ways there are to write n as a sum of positive whole numbers when the
    order doesn't matter. You can add conditions, and then it only counts those that meet them all.

    Parameters
    ----------
    n : int
        The number to split. The answer is 0 if it is negative.
    parts : list or function, optional
        Which parts are allowed: a list of them, or a function that says yes or no to a part.
    length : int, optional
        Exactly how many parts.
    max_part : int, optional
        The largest a part can be.
    distinct : bool, optional
        If True, no part is used twice.
    repeat : int, optional
        How often a part can be used at most.
    gap : int, optional
        How far apart the parts must be at least.

    Returns
    -------
    int
        How many there are.

    Raises
    ------
    ValueError
        If n isn't a whole number, or a condition is a number that makes no sense.

    See Also
    --------
    partitions : Lists them.
    partition_series : The generating function.

    Notes
    -----
    Without conditions it uses Rademacher's exact series, which is quick for n up to about 10**7.
    With conditions it is quick for n up to some thousands.

    Examples
    --------
    p(4) = 5, from 4, 3+1, 2+2, 2+1+1 and 1+1+1+1:

    >>> partition(4)
    5
    >>> partition(1000)
    24061467864032622473692149727991

    In how many ways you can pay a dollar in coins:

    >>> partition(100, parts=[1, 5, 10, 25, 50])
    292

    As many partitions have only odd parts as have no part twice:

    >>> partition(100, parts=lambda k: k % 2)
    444793
    >>> partition(100, distinct=True)
    444793
    """
    n = _whole_number(n, "partition")
    rule = _Rule(parts, length, max_part, distinct, repeat, gap)
    return rule.count(n) if n >= 0 else 0


def partitions(n, parts=None, length=None, max_part=None, distinct=False, repeat=None, gap=None):
    """A list of all the ways to write n as a sum.

    Parameters
    ----------
    n : int
        The number to split.
    parts : list or function, optional
        Which parts are allowed: a list of them, or a function that says yes or no to a part.
    length : int, optional
        Exactly how many parts.
    max_part : int, optional
        The largest a part can be.
    distinct : bool, optional
        If True, no part is used twice.
    repeat : int, optional
        How often a part can be used at most.
    gap : int, optional
        How far apart the parts must be at least.

    Returns
    -------
    list of tuple
        The partitions. Each has its largest part first.

    Raises
    ------
    ValueError
        If n isn't a whole number, or a condition is a number that makes no sense.

    See Also
    --------
    partition : Only counts them, which works for much larger n.
    ferrers_diagram : Draws one.

    Notes
    -----
    The partitions of n also number the conjugacy classes and the irreducible representations of the
    symmetric group S_n.

    Examples
    --------
    >>> partitions(4)
    [(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]
    >>> partitions(6, distinct=True)
    [(6,), (5, 1), (4, 2), (3, 2, 1)]
    >>> partitions(6, length=2)
    [(5, 1), (4, 2), (3, 3)]
    """
    n = _whole_number(n, "partitions")
    rule = _Rule(parts, length, max_part, distinct, repeat, gap)
    return rule.list(n) if n >= 0 else []


def partition_series(parts=None, length=None, max_part=None, distinct=False, repeat=None, gap=None):
    """The generating function of partitions, as a power series in q.

    Parameters
    ----------
    parts : list or function, optional
        Which parts are allowed: a list of them, or a function that says yes or no to a part.
    length : int, optional
        Exactly how many parts.
    max_part : int, optional
        The largest a part can be.
    distinct : bool, optional
        If True, no part is used twice.
    repeat : int, optional
        How often a part can be used at most.
    gap : int, optional
        How far apart the parts must be at least.

    Returns
    -------
    PowerSeries
        The coefficient of ``q**n`` is how many partitions n has.

    Raises
    ------
    ValueError
        If a condition is a number that makes no sense.

    See Also
    --------
    partition : One coefficient.

    Examples
    --------
    >>> partition_series()
    1 + q + 2*q**2 + 3*q**3 + 5*q**4 + 7*q**5 + ...

    Euler proved that these two are the same. This looks at the first 200 coefficients:

    >>> distinct = partition_series(distinct=True)
    >>> odd = partition_series(parts=lambda k: k % 2)
    >>> distinct.agrees(odd, 200)
    True
    """
    from ..calculus.power_series import PowerSeries
    rule = _Rule(parts, length, max_part, distinct, repeat, gap)
    return PowerSeries._of(0, lambda n: (rule.counts(n - 1) if n else [], 1), "q")


# ---------------------------------------------------------------------------
# One partition
# ---------------------------------------------------------------------------

def _shape(p, what):
    p = tuple(_whole_number(k, what) for k in p)
    if any(k < 1 for k in p) or list(p) != sorted(p, reverse=True):
        raise ValueError(f"{what} needs a partition: positive whole numbers, biggest first")
    return p


def conjugate_partition(p):
    """A partition with the rows and columns of its diagram swapped.

    Parameters
    ----------
    p : tuple or list
        A partition: positive whole numbers, largest first.

    Returns
    -------
    tuple
        How many parts of p are at least 1, at least 2, and so on.

    Raises
    ------
    ValueError
        If p isn't a partition.

    See Also
    --------
    ferrers_diagram : Draws the diagram.

    Examples
    --------
    >>> conjugate_partition((4, 2, 1))
    (3, 2, 1, 1)
    """
    p = _shape(p, "conjugate_partition")
    out = []
    for i in range(len(p), 0, -1):                  # i parts are at least p[i - 1]
        out += [i] * (p[i - 1] - len(out))
    return tuple(out)


def partition_rank(p):
    """Dyson's rank of a partition.

    Parameters
    ----------
    p : tuple or list
        A partition: positive whole numbers, largest first.

    Returns
    -------
    int
        The largest part minus the number of parts.

    Raises
    ------
    ValueError
        If p isn't a partition.

    See Also
    --------
    partition_rank_counts : How many partitions have each rank.
    partition_crank : A related number.

    Examples
    --------
    >>> partition_rank((4, 2, 1))
    1
    """
    p = _shape(p, "partition_rank")
    return p[0] - len(p) if p else 0


def partition_crank(p):
    """The crank of a partition, by Andrews and Garvan.

    Parameters
    ----------
    p : tuple or list
        A partition: positive whole numbers, largest first.

    Returns
    -------
    int
        The largest part if there is no 1. Otherwise the number of parts larger than w, minus w,
        where w is how many 1s there are.

    Raises
    ------
    ValueError
        If p isn't a partition.

    See Also
    --------
    partition_crank_counts : How many partitions have each crank.
    partition_rank : A related number.

    Examples
    --------
    >>> partition_crank((4, 2, 1))
    1
    """
    p = _shape(p, "partition_crank")
    ones = p.count(1)
    if not ones:
        return p[0] if p else 0
    return sum(1 for k in p if k > ones) - ones


def _statistic(n, what, first):
    n = _whole_number(n, what)
    if n < 0:
        return {}
    if n < 2:                                       # (1,) is the only one
        return {0 if first == 3 else -n: 1}
    p, out = _table(n), {}
    for m in range(n + 1):
        total, k, sign = 0, 1, 1
        while True:                                 # the generating function of rank or crank m
            i = n - k * (first * k - 1) // 2 - m * k
            if i < 0:
                break
            total += sign * (p[i] - (p[i - k] if i >= k else 0))
            k, sign = k + 1, -sign
        if total:
            out[m] = out[-m] = total
    return {m: out[m] for m in sorted(out)}


def partition_rank_counts(n):
    """How many partitions of n have each rank.

    Parameters
    ----------
    n : int
        The number to split.

    Returns
    -------
    dict
        Each rank, with how many partitions have it.

    Raises
    ------
    ValueError
        If n isn't a whole number.

    See Also
    --------
    partition_rank : The rank of one partition.
    partition_crank_counts : The same for the crank.

    Notes
    -----
    The rank modulo 5 splits the partitions of 5*k + 4 in 5 groups of the same size, and modulo 7 it
    splits those of 7*k + 5 in 7. That is why p(5*k + 4) is a multiple of 5.

    Examples
    --------
    >>> partition_rank_counts(4)
    {-3: 1, -1: 1, 0: 1, 1: 1, 3: 1}
    """
    return _statistic(n, "partition_rank_counts", 3)


def partition_crank_counts(n):
    """How many partitions of n have each crank.

    Parameters
    ----------
    n : int
        The number to split.

    Returns
    -------
    dict
        Each crank, with how many partitions have it.

    Raises
    ------
    ValueError
        If n isn't a whole number.

    See Also
    --------
    partition_crank : The crank of one partition.
    partition_rank_counts : The same for the rank.

    Notes
    -----
    The crank does what the rank does modulo 5 and 7, and it also splits the partitions of 11*k + 6
    in 11 groups of the same size.

    Examples
    --------
    >>> partition_crank_counts(4)
    {-4: 1, -2: 1, 0: 1, 2: 1, 4: 1}
    """
    return _statistic(n, "partition_crank_counts", 1)


def durfee_square(p):
    """The side of the largest square that fits in the diagram of a partition.

    Parameters
    ----------
    p : tuple or list
        A partition: positive whole numbers, largest first.

    Returns
    -------
    int
        The side of the square.

    Raises
    ------
    ValueError
        If p isn't a partition.

    See Also
    --------
    ferrers_diagram : Draws the diagram.
    frobenius_symbol : Has this many columns.

    Examples
    --------
    >>> durfee_square((4, 3, 1))
    2
    """
    return sum(1 for i, k in enumerate(_shape(p, "durfee_square")) if k > i)


def frobenius_symbol(p):
    """The Frobenius symbol of a partition.

    Parameters
    ----------
    p : tuple or list
        A partition: positive whole numbers, largest first.

    Returns
    -------
    (tuple, tuple)
        For each box on the diagonal of the diagram, how many boxes are to its right, and how
        many are below it.

    Raises
    ------
    ValueError
        If p isn't a partition.

    See Also
    --------
    durfee_square : How many boxes are on the diagonal.

    Examples
    --------
    >>> frobenius_symbol((4, 3, 1))
    ((3, 1), (2, 0))
    """
    p = _shape(p, "frobenius_symbol")
    side = range(durfee_square(p))
    turned = conjugate_partition(p)
    return tuple(p[i] - i - 1 for i in side), tuple(turned[i] - i - 1 for i in side)


def hook_lengths(p):
    """The hook length of every box in the diagram of a partition.

    Parameters
    ----------
    p : tuple or list
        A partition: positive whole numbers, largest first.

    Returns
    -------
    list of list
        For each row, the hook lengths. A hook is the box itself, those to its right and those
        below it.

    Raises
    ------
    ValueError
        If p isn't a partition.

    See Also
    --------
    ferrers_diagram : Draws the diagram.

    Notes
    -----
    n! divided by all the hook lengths is the dimension of the irreducible representation of S_n
    that belongs to the partition.

    Examples
    --------
    >>> hook_lengths((4, 2, 1))
    [[6, 4, 2, 1], [3, 1], [1]]
    """
    p = _shape(p, "hook_lengths")
    turned = conjugate_partition(p)
    return [[k - j + turned[j] - i - 1 for j in range(k)] for i, k in enumerate(p)]


def ferrers_diagram(p, dot="*"):
    """Draw a partition with rows of dots.

    Parameters
    ----------
    p : tuple or list
        A partition: positive whole numbers, largest first.
    dot : str, optional
        What to use as a dot.

    Returns
    -------
    str
        The diagram, with a row for each part. Print it to see it.

    Raises
    ------
    ValueError
        If p isn't a partition.

    See Also
    --------
    conjugate_partition : Swaps the rows and columns.

    Examples
    --------
    >>> print(ferrers_diagram((4, 2, 1)))
    * * * *
    * *
    *
    >>> print(ferrers_diagram((3, 1), dot="o"))
    o o o
    o
    """
    return "\n".join(" ".join([dot] * k) for k in _shape(p, "ferrers_diagram"))
