"""Numbers that belong to a permutation, such as its descents and inversions, how they are spread, and permutations that avoid patterns."""

from itertools import combinations
from itertools import permutations as _orders

from ..abstract_algebra.permutations import Permutation
from ..core.integers import _binomial
from ..core.precision import _whole_number
from ..number_theory.sequences import stirling1

__all__ = ["permutation_statistics", "statistic_counts", "eulerian_number", "mahonian_number", "alternating_permutations",
           "contains_pattern", "avoiding_permutations", "count_avoiding"]


def _row(p, what="a permutation"):
    """p as a tuple of the numbers 1, ..., n in some order."""
    if isinstance(p, Permutation):
        return tuple(p.images())
    p = tuple(_whole_number(x, what) for x in p)
    if sorted(p) != list(range(1, len(p) + 1)):
        raise ValueError(f"{what} must have each of the numbers 1, 2, ..., n once, like [2, 3, 1]")
    return p


def _size(n):
    n = _whole_number(n, "n")
    if n < 0:
        raise ValueError("n can't be negative")
    return n


def _longest(p):
    """The length of the longest increasing subsequence: ends[k] is the smallest end of one with k + 1 numbers."""
    ends = []
    for x in p:
        k = next((k for k, y in enumerate(ends) if y > x), len(ends))
        ends[k:k + 1] = [x]
    return len(ends)


def _cycle_count(p):
    seen, count = set(), 0
    for x in range(1, len(p) + 1):
        if x not in seen:
            count += 1
            while x not in seen:
                seen.add(x)
                x = p[x - 1]
    return count


def _records(p):
    top = count = 0
    for x in p:
        if x > top:
            top, count = x, count + 1
    return count


_STATISTICS = {
    "inversions": lambda p: sum(x > y for i, x in enumerate(p) for y in p[i + 1:]),
    "major_index": lambda p: sum(i for i in range(1, len(p)) if p[i - 1] > p[i]),
    "descents": lambda p: sum(x > y for x, y in zip(p, p[1:])),
    "excedances": lambda p: sum(x > i for i, x in enumerate(p, 1)),
    "fixed_points": lambda p: sum(x == i for i, x in enumerate(p, 1)),
    "cycles": _cycle_count,
    "records": _records,
    "peaks": lambda p: sum(x < y > z for x, y, z in zip(p, p[1:], p[2:])),
    "longest_increasing": _longest,
}


def permutation_statistics(permutation):
    """The usual numbers that belong to a permutation.

    Parameters
    ----------
    permutation : list of int or Permutation
        The numbers 1, 2, ..., n in some order.

    Returns
    -------
    dict
        * "inversions": pairs where the larger number comes first
        * "major_index": the sum of the places i where the number at i is larger than the next
        * "descents": how many such places there are
        * "excedances": places i with a number larger than i
        * "fixed_points": places i with the number i
        * "cycles": also those of length 1
        * "records": numbers that are larger than all before them
        * "peaks": numbers that are larger than both neighbors
        * "longest_increasing": the most numbers that you can keep so that they go up

    Raises
    ------
    ValueError
        If it isn't a permutation of 1, ..., n.

    See Also
    --------
    statistic_counts : How many permutations have each value.
    robinson_schensted : A pair of tableaux, whose shape knows more about increasing parts.

    Examples
    --------
    >>> s = permutation_statistics([3, 1, 4, 2, 5])
    >>> s["inversions"], s["major_index"], s["descents"], s["records"], s["longest_increasing"]
    (3, 4, 2, 3, 3)
    """
    p = _row(permutation)
    return {name: f(p) for name, f in _STATISTICS.items()}


def eulerian_number(n, k):
    """The Eulerian number A(n, k): permutations of 1, ..., n with exactly k descents.

    Parameters
    ----------
    n : int
        How many numbers are permuted.
    k : int
        In how many places a number is larger than the next one.

    Returns
    -------
    int
        The number of permutations. As many have k excedances.

    Raises
    ------
    ValueError
        If n is negative.

    See Also
    --------
    eulernum : Euler's numbers, which are something else.
    mahonian_number : The same for inversions.
    statistic_counts : For other properties.

    Notes
    -----
    A(n, k)/n! is also the chance that n random numbers from 0 to 1 have a sum between k and k + 1.

    Examples
    --------
    >>> [eulerian_number(5, k) for k in range(5)]
    [1, 26, 66, 26, 1]
    """
    n, k = _size(n), _whole_number(k, "k")
    if n == 0 or not 0 <= k < n:
        return int(n == k == 0)
    return sum((-1) ** j * _binomial(n + 1, j) * (k + 1 - j) ** n for j in range(k + 1))


def _mahonian(n):
    row = [1]
    for m in range(2, n + 1):                               # times 1 + q + ... + q**(m - 1)
        new, window = [], 0
        for k in range(len(row) + m - 1):
            window += (row[k] if k < len(row) else 0) - (row[k - m] if k >= m else 0)
            new.append(window)
        row = new
    return row


def mahonian_number(n, k):
    """The Mahonian number: permutations of 1, ..., n with exactly k inversions.

    Parameters
    ----------
    n : int
        How many numbers are permuted.
    k : int
        How many pairs are in the wrong order.

    Returns
    -------
    int
        The number of permutations. As many have the major index k.

    Raises
    ------
    ValueError
        If n is negative.

    See Also
    --------
    q_factorial : The polynomial with these coefficients.
    eulerian_number : The same for descents.

    Examples
    --------
    >>> [mahonian_number(4, k) for k in range(7)]
    [1, 3, 5, 6, 5, 3, 1]
    """
    row, k = _mahonian(_size(n)), _whole_number(k, "k")
    return row[k] if 0 <= k < len(row) else 0


def statistic_counts(n, statistic):
    """How many permutations of 1, ..., n have each value of a statistic.

    Parameters
    ----------
    n : int
        How many numbers are permuted.
    statistic : str or function
        One of the names in `permutation_statistics`, or a function that gets a permutation as a tuple and gives a whole number.

    Returns
    -------
    dict
        {value: number of permutations}, for the values that occur.

    Raises
    ------
    ValueError
        If the name isn't known, or if n is above 10 where all permutations have to be tried.

    See Also
    --------
    permutation_statistics : The values for one permutation.

    Notes
    -----
    There are quick formulas for "descents", "excedances", "inversions", "major_index", "cycles", "records" and "fixed_points".

    Examples
    --------
    >>> statistic_counts(4, "peaks")
    {0: 8, 1: 16}
    >>> statistic_counts(5, "fixed_points")
    {0: 44, 1: 45, 2: 20, 3: 10, 5: 1}
    >>> statistic_counts(5, lambda p: p[0])
    {1: 24, 2: 24, 3: 24, 4: 24, 5: 24}
    """
    n = _size(n)
    if callable(statistic):
        f = statistic
    elif statistic in _STATISTICS:
        f = _STATISTICS[statistic]
    else:
        raise ValueError(f"there is no statistic {statistic!r}. The names are " + ", ".join(_STATISTICS))
    if n and statistic in ("descents", "excedances"):
        return {k: eulerian_number(n, k) for k in range(n)}
    if statistic in ("inversions", "major_index"):
        return dict(enumerate(_mahonian(n)))
    if n and statistic in ("cycles", "records"):
        return {k: abs(int(stirling1(n, k))) for k in range(1, n + 1)}
    if statistic == "fixed_points":
        none = [1]                                          # permutations without one
        for m in range(1, n + 1):
            none.append(m * none[-1] + (-1) ** m)
        return {k: _binomial(n, k) * none[n - k] for k in range(n + 1) if none[n - k]}
    if n > 10:
        raise ValueError("for this statistic all permutations have to be tried, which only works up to n = 10")
    out = {}
    for p in _orders(range(1, n + 1)):
        value = f(p)
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def alternating_permutations(n):
    """How many permutations of 1, ..., n go down, up, down, up, ...

    Parameters
    ----------
    n : int
        How many numbers are permuted.

    Returns
    -------
    int
        The number of permutations with p1 > p2 < p3 > p4 < ... As many begin by going up.

    Raises
    ------
    ValueError
        If n is negative.

    See Also
    --------
    eulernum : These numbers for even n, with signs.

    Notes
    -----
    Divided by n! they are the coefficients in the power series of sec(x) + tan(x) (André's theorem).

    Examples
    --------
    >>> [alternating_permutations(n) for n in range(9)]
    [1, 1, 1, 2, 5, 16, 61, 272, 1385]
    """
    row = [1]
    for _ in range(_size(n)):                               # each row has the running totals of the one before, read backwards
        total, new = 0, [0]
        for x in reversed(row):
            total += x
            new.append(total)
        row = new
    return row[-1]


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

def _shape(row):
    """The numbers replaced by 1, 2, ..., in the same order of size."""
    rank = {x: i for i, x in enumerate(sorted(row), 1)}
    return tuple(rank[x] for x in row)


def _patterns(patterns):
    if not patterns:
        raise ValueError("give at least one pattern, like [1, 3, 2]")
    out = {_row([int(c) for c in p] if isinstance(p, str) else p, "a pattern") for p in patterns}
    if () in out:
        raise ValueError("a pattern needs at least one number")
    return out


def _has(p, pattern, place=None):
    """Is the pattern in p? With place, only look at those that use the number at this place."""
    k = len(pattern)
    if k > len(p):
        return False
    if place is None:
        return any(_shape(some) == pattern for some in combinations(p, k))
    before, after = p[:place], p[place + 1:]
    where = pattern.index(k)                                # the new number is the largest, so it has to play the largest one
    for left in combinations(before, where):
        rest = pattern[:where]
        if where and _shape(left) != _shape(rest):
            continue
        if any(_shape(left + (p[place],) + right) == pattern for right in combinations(after, k - 1 - where)):
            return True
    return False


def contains_pattern(permutation, pattern):
    """Are there numbers in a permutation that are in the same order as a pattern?

    Parameters
    ----------
    permutation : list of int or Permutation
        The numbers 1, 2, ..., n in some order.
    pattern : list of int or str
        A shorter permutation, like ``[1, 3, 2]`` or ``"132"``.

    Returns
    -------
    bool
        True if some of the numbers, not always neighbors, go up and down like the pattern.

    Raises
    ------
    ValueError
        If one of the two isn't a permutation of 1, ..., n.

    See Also
    --------
    avoiding_permutations : Those without it.

    Examples
    --------
    In 3 1 5 2 4, the numbers 1 5 2 are a small, a large and a middle one:

    >>> contains_pattern([3, 1, 5, 2, 4], "132"), contains_pattern([3, 1, 5, 2, 4], "321")
    (True, False)
    """
    (pattern,) = _patterns([pattern])
    return _has(_row(permutation), pattern)


def _avoiding(n, patterns):
    found = _patterns(patterns)
    level = [()]
    for m in range(1, _size(n) + 1):
        # without its largest number, such a permutation still avoids them. So put m in all places of the shorter ones
        level = [new for p in level for i in range(m) for new in [p[:i] + (m,) + p[i:]] if not any(_has(new, q, i) for q in found)]
    return level


def avoiding_permutations(n, *patterns):
    """All permutations of 1, ..., n that have none of the patterns.

    Parameters
    ----------
    n : int
        How many numbers are permuted.
    *patterns : list of int or str
        The patterns, like ``[1, 3, 2]`` or ``"132"``.

    Returns
    -------
    list of tuple
        The permutations, in order.

    Raises
    ------
    ValueError
        If there is no pattern, or one isn't a permutation of 1, ..., k.

    See Also
    --------
    count_avoiding : Only how many there are.
    contains_pattern : What a pattern is.

    Notes
    -----
    Those that avoid 231 are the ones that you can sort with a single stack.

    Examples
    --------
    >>> avoiding_permutations(3, "231")
    [(1, 2, 3), (1, 3, 2), (2, 1, 3), (3, 1, 2), (3, 2, 1)]
    >>> len(avoiding_permutations(6, "123", "132"))
    32
    """
    return sorted(_avoiding(n, patterns))


def count_avoiding(n, *patterns):
    """How many permutations of 1, ..., n have none of the patterns.

    Parameters
    ----------
    n : int
        How many numbers are permuted.
    *patterns : list of int or str
        The patterns, like ``[1, 3, 2]`` or ``"132"``.

    Returns
    -------
    int
        The number of permutations.

    Raises
    ------
    ValueError
        If there is no pattern, or one isn't a permutation of 1, ..., k.

    See Also
    --------
    avoiding_permutations : The permutations themselves.
    catalan : The answer for each single pattern of 3 numbers.
    conjecture_formula : To guess a formula from the first ones.

    Notes
    -----
    For a single pattern of 3 numbers it uses Knuth's theorem. For all others it makes the permutations, so n can't be much above 10.

    Examples
    --------
    >>> [count_avoiding(n, "132") for n in range(8)]
    [1, 1, 2, 5, 14, 42, 132, 429]
    >>> [count_avoiding(n, "1342") for n in range(8)]
    [1, 1, 2, 6, 23, 103, 512, 2740]
    """
    found = _patterns(patterns)
    if len(found) == 1 and len(next(iter(found))) == 3:
        n = _size(n)
        return _binomial(2 * n, n) // (n + 1)
    return len(_avoiding(n, patterns))
