"""Tests that work for data of any shape, most of them by looking only at the order of the numbers."""

from itertools import combinations
from math import comb

from ..core.functions import exp, sqrt
from ..core.num import Num
from ..core.precision import _whole_number
from .descriptive import _whole_data
from .distributions import _real, chi_square_cdf, normal_cdf
from .hypothesis import _check_tail, _finished, _p_value
from .samples import random_sample

__all__ = ["mann_whitney_test", "wilcoxon_test", "kruskal_wallis_test", "kolmogorov_smirnov_test",
           "permutation_test"]


# ---------------------------------------------------------------------------
# Ranks
#
# Numbers that are the same share the middle of their places. Here all ranks are
# doubled, so they stay whole. How many choices give each sum of ranks is worked
# out as one huge whole number: the count for the sum s starts at bit s*size.
# Then adding a rank to all sums is just a shift, which Python does very fast.
# ---------------------------------------------------------------------------

def _doubled_ranks(values):
    """(twice the rank of each value, how many there are of each different one)."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks, ties, start = [0] * len(values), [], 0
    while start < len(order):
        end = start
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for i in order[start:end]:
            ranks[i] = start + end + 1
        ties.append(end - start)
        start = end
    return ranks, ties


def _at_most_and_least(ways, size, top, total, seen):
    """The chances of a sum of at most and at least seen, from the counts for all sums up to top."""
    mask = (1 << size) - 1
    counts = [ways >> s * size & mask for s in range(top + 1)]
    return Num(sum(counts[:seen + 1])) / total, Num(sum(counts[seen:])) / total


def _by_normal(gap, square, step):
    """The same for a sum that is about normal: gap is how far it is from its mean, square its variance, and
    step half the distance between two sums."""
    if not square:
        return Num(1), Num(1)
    sd = sqrt(square)
    return normal_cdf((gap + step) / sd), normal_cdf((gap - step) / sd, upper=True)


@_finished
def mann_whitney_test(xs, ys, tail="both"):
    """The Mann-Whitney U test: whether the numbers in one list tend to be higher than in the other.

    Parameters
    ----------
    xs, ys : list of number
        The data.
    tail : {"both", "upper", "lower"}, optional
        What would surprise you: any difference, only higher numbers in xs, or only lower ones.

    Returns
    -------
    TestResult
        It has .statistic (U, in how many of the pairs of an x and a y the x is higher, where equal
        ones count as half a pair) and .p_value. Its .df is None.

    Raises
    ------
    ValueError
        If a list is empty.

    See Also
    --------
    t_test : Better if the data is about normal.
    wilcoxon_test : For pairs, like before and after.
    kruskal_wallis_test : For more than two lists.

    Notes
    -----
    It only looks at the order of the numbers, so a few wild ones do no harm. It is also called the
    Wilcoxon rank-sum test. With up to 120 numbers in all, the p-value is exact, also if some are equal.
    With more it comes from the normal distribution.

    Examples
    --------
    >>> mann_whitney_test([19, 22, 16, 29, 24], [20, 11, 17, 12])
    TestResult(statistic=Num('17'), df=None, p_value=Num('0.11111111111111111111111111111111111111111111111111'))
    """
    _check_tail(tail)
    xs, ys = list(xs), list(ys)
    n, m = len(xs), len(ys)
    if not n or not m:
        raise ValueError("mann_whitney_test needs two lists of numbers")
    ranks, ties = _doubled_ranks(_whole_data(xs + ys, "mann_whitney_test")[0])
    seen, total = sum(ranks[:n]), n + m
    if total <= 120:
        size = comb(total, n).bit_length()
        ways = [1] + [0] * n                              # ways[k]: for k of the numbers
        for count, r in enumerate(ranks, 1):
            for k in range(min(count, n), 0, -1):
                ways[k] += ways[k - 1] << r * size
        below, above = _at_most_and_least(ways[n], size, sum(ranks), comb(total, n), seen)
    else:
        square = Num(n * m) / 12 * (total + 1 - Num(sum(t ** 3 - t for t in ties)) / (total * (total - 1)))
        below, above = _by_normal(Num(seen - n * (total + 1)) / 2, square, Num("0.5"))
    return Num(seen - n * (n + 1)) / 2, None, _p_value(tail, below, above)


@_finished
def wilcoxon_test(xs, ys=None, median=0, tail="both"):
    """The Wilcoxon signed-rank test: whether numbers lie evenly around a median, or pairs differ.

    Parameters
    ----------
    xs : list of number
        The data.
    ys : list of number, optional
        A partner for each number in xs, like before and after. Then it looks at x - y.
    median : number, optional
        The middle that you expect, of the numbers or of the differences.
    tail : {"both", "upper", "lower"}, optional
        What would surprise you: any other middle, only a higher one, or only a lower one.

    Returns
    -------
    TestResult
        It has .statistic (the sum of the ranks of the numbers above the median) and .p_value. Its .df
        is None.

    Raises
    ------
    ValueError
        If the lists have different lengths, or all numbers are equal to the median.

    See Also
    --------
    t_test : Better if the data is about normal.
    mann_whitney_test : For two lists that aren't pairs.

    Notes
    -----
    It expects something that is about symmetric around its middle. Numbers equal to the median are left
    out. The others are ranked by how far they are from it. With up to 200 numbers the p-value is exact,
    also if some are equally far. With more it comes from the normal distribution.

    Examples
    --------
    The same people before and after:

    >>> before, after = [125, 115, 130, 140, 140, 115, 140], [110, 122, 125, 120, 143, 124, 123]
    >>> wilcoxon_test(before, after)
    TestResult(statistic=Num('20'), df=None, p_value=Num('0.375'))
    """
    _check_tail(tail)
    expected, xs = _real(median, "median"), [Num(x) for x in xs]
    if ys is not None:
        ys = [Num(y) for y in ys]
        if len(xs) != len(ys):
            raise ValueError(f"pairs need lists of the same length ({len(xs)} and {len(ys)})")
        xs = [x - y for x, y in zip(xs, ys)]
    gaps = [g for g in _whole_data([x - expected for x in xs], "wilcoxon_test")[0] if g]
    n = len(gaps)
    if not n:
        raise ValueError("wilcoxon_test needs numbers that aren't all equal to the median")
    ranks, _ = _doubled_ranks([abs(g) for g in gaps])
    seen = sum(r for r, g in zip(ranks, gaps) if g > 0)
    if n <= 200:
        size, ways = n + 1, 1
        for r in ranks:
            ways += ways << r * size
        below, above = _at_most_and_least(ways, size, sum(ranks), 2 ** n, seen)
    else:
        below, above = _by_normal(Num(2 * seen - n * (n + 1)) / 4, Num(sum(r * r for r in ranks)) / 16, Num("0.5"))
    return Num(seen) / 2, None, _p_value(tail, below, above)


@_finished
def kruskal_wallis_test(*groups):
    """The Kruskal-Wallis test: whether the numbers in some lists tend to be higher than in others.

    Parameters
    ----------
    *groups : list of number
        The data, two lists or more. They can have different lengths.

    Returns
    -------
    TestResult
        It has .statistic (H), .df (the degrees of freedom) and .p_value.

    Raises
    ------
    ValueError
        If there are too few lists, one is empty, or all numbers are the same.

    See Also
    --------
    anova : Better if the data is about normal.
    mann_whitney_test : For two lists.

    Notes
    -----
    It only looks at the order of the numbers. The p-value comes from the chi-square distribution. That
    is an approximation, which is good if each list has 5 numbers or more.

    Examples
    --------
    >>> kruskal_wallis_test([6, 8, 4, 5, 3], [8, 12, 9, 11, 10], [13, 9, 14, 8, 7]).p_value
    Num('0.018073051215255062436531196591115776402506171586249')
    """
    groups = [list(group) for group in groups]
    if len(groups) < 2 or not all(groups):
        raise ValueError("kruskal_wallis_test needs at least 2 lists, none of them empty")
    values = _whole_data([x for group in groups for x in group], "kruskal_wallis_test")[0]
    n = len(values)
    ranks, ties = _doubled_ranks(values)
    if len(ties) == 1:
        raise ValueError("kruskal_wallis_test needs numbers that aren't all the same")
    total, start = Num(0), 0
    for group in groups:
        total += Num(sum(ranks[start:start + len(group)])) ** 2 / (4 * len(group))
        start += len(group)
    h = (12 * total / (n * (n + 1)) - 3 * (n + 1)) / (1 - Num(sum(t ** 3 - t for t in ties)) / (n ** 3 - n))
    df = Num(len(groups) - 1)
    return h, df, chi_square_cdf(max(h, Num(0)), df, upper=True)


# ---- Kolmogorov and Smirnov ----
def _limit(x):
    """The chance that the biggest gap times sqrt(n) is above x, for very many numbers."""
    if x < Num("0.2"):
        return Num(1)
    total, k = Num(0), 1
    while True:
        term = exp(-2 * (k * x) ** 2)
        total += term if k % 2 else -term
        if term < Num(10) ** -Num.precision:
            return min(2 * total, Num(1))
        k += 1


def _one_list(gap, n):
    """The chance of a gap of at least this much between n numbers and their distribution. This is the
    formula of Marsaglia, Tsang and Wang."""
    reach = n * gap
    k = int(reach) + 1
    h, m = k - reach, 2 * k - 1
    if n * m * m > 3_000_000:
        return _limit(gap * sqrt(Num(n)))
    if k > n:
        return Num(0) if gap >= 1 else 2 * (1 - gap) ** n
    # one row vector times the matrix, n times, with n!/n**n mixed in
    inverse = [Num(1)]
    for i in range(1, m + 1):
        inverse.append(inverse[-1] / i)
    powers = [Num(1)]
    for _ in range(m):
        powers.append(powers[-1] * h)

    def entry(i, j):
        if i - j + 1 < 0:
            return Num(0)
        if j == 0 and i == m - 1:
            corner = 1 - 2 * powers[m] + ((2 * h - 1) ** m if 2 * h > 1 else 0)
            return corner * inverse[m]
        if j == 0:
            return (1 - powers[i + 1]) * inverse[i + 1]
        if i == m - 1:
            return (1 - powers[m - j]) * inverse[m - j]
        return inverse[i - j + 1]
    columns = [[entry(i, j) for i in range(m)] for j in range(m)]
    row = [Num(int(i == k - 1)) for i in range(m)]
    for step in range(1, n + 1):
        row = [sum((row[i] * column[i] for i in range(max(0, j - 1), m)), Num(0)) * step / n
               for j, column in enumerate(columns)]
    return 1 - row[k - 1]


def _two_lists(n, m, reach, ends):
    """The chance of a gap of at least reach/(n m) between two lists: of all ways to mix them, how many have
    it. A way is a path of steps right and up. The gap only counts after the last of equal numbers."""
    row = [0] * (m + 1)
    for i in range(n + 1):
        for j in range(m + 1):
            if i == j == 0:
                row[0] = 1
            elif abs(i * m - j * n) >= reach and i + j in ends:
                row[j] = 0
            else:
                row[j] = (row[j] if i else 0) + (row[j - 1] if j else 0)
    return 1 - Num(row[m]) / comb(n + m, n)


@_finished
def kolmogorov_smirnov_test(data, against):
    """The Kolmogorov-Smirnov test: whether data comes from a distribution, or two lists from the same one.

    Parameters
    ----------
    data : list of number
        The data.
    against : RandomVariable, function or list of number
        What to compare it with: a random variable, a function that gives the chance of at most x, such as
        normal_cdf, or a second list.

    Returns
    -------
    TestResult
        It has .statistic (the biggest gap between the two distribution functions, from 0 to 1) and
        .p_value. Its .df is None.

    Raises
    ------
    ValueError
        If a list is empty, or the function gives something that isn't a chance.

    See Also
    --------
    chi_square_test : For counts.
    mann_whitney_test : Finds a difference of two lists more easily if one is just higher.
    fit_distribution : The distribution of a kind that fits data best.

    Notes
    -----
    The distribution must be one without jumps, and you must know it before you see the data. If you fitted
    it to the same data, the p-value is too high.

    The p-value is exact if the lists aren't very long. For long ones it is what it goes to for more and more numbers.

    Examples
    --------
    Is this data normal with mean 0 and standard deviation 1?

    >>> result = kolmogorov_smirnov_test([-0.3, 1.2, 0.8, 2.1, 0.4, 1.7], normal_cdf)
    >>> round(result.statistic, 4), round(result.p_value, 4)
    (Num('0.4888'), Num('0.0763'))

    Two lists:

    >>> kolmogorov_smirnov_test([1, 3, 4, 6, 8], [5, 7, 9, 10, 11, 12]).p_value
    Num('0.10822510822510822510822510822510822510822510822511')
    """
    data = [_real(x, "the data") for x in data]
    if not data:
        raise ValueError("kolmogorov_smirnov_test needs numbers")
    n = len(data)
    chance = getattr(against, "cdf", against)
    if callable(chance):
        gap = Num(0)
        for i, x in enumerate(sorted(data)):
            p = _real(chance(x), "a chance")
            if not 0 <= p <= 1:
                raise ValueError(f"the function must give chances from 0 to 1, not {p}")
            gap = max(gap, p - Num(i) / n, Num(i + 1) / n - p)
        return gap, None, _one_list(gap, n)
    other = list(against)
    m = len(other)
    if not m:
        raise ValueError("kolmogorov_smirnov_test needs two lists of numbers")
    values = _whole_data(data + other, "kolmogorov_smirnov_test")[0]
    order, reach, ends, i, j = sorted(range(n + m), key=values.__getitem__), 0, set(), 0, 0
    for place, which in enumerate(order, 1):
        i, j = (i + 1, j) if which < n else (i, j + 1)
        if place == n + m or values[order[place]] != values[which]:
            ends.add(place)
            reach = max(reach, abs(i * m - j * n))
    gap = Num(reach) / (n * m)
    if n * m <= 1_000_000:
        return gap, None, _two_lists(n, m, reach, ends) if reach else Num(1)
    return gap, None, _limit(gap * sqrt(Num(n * m) / (n + m)))


@_finished
def permutation_test(xs, ys, statistic=None, count=10000, tail="both"):
    """Whether two lists differ, found by mixing them up again and again.

    Parameters
    ----------
    xs, ys : list of number
        The data.
    statistic : function, optional
        What to compare: a function (xs, ys) that gives a number, which is about 0 if there is no
        difference. If left out, it is the difference of the means.
    count : int, optional
        How many mixes to try at most. If there are no more than this many in all, it tries each one, and
        the p-value is exact.
    tail : {"both", "upper", "lower"}, optional
        What would surprise you: a number far from 0, only a high one, or only a low one.

    Returns
    -------
    TestResult
        It has .statistic (its value for your lists) and .p_value. Its .df is None.

    Raises
    ------
    ValueError
        If a list is empty or count isn't positive.

    See Also
    --------
    t_test, mann_whitney_test : Faster, for the usual cases.
    bootstrap : How exact a number from data is.
    set_seed : Gives the same mixes every time.

    Notes
    -----
    If there is nothing to find, it doesn't matter which number is in which list. So the p-value is the part of all mixes
    that differ at least as much as your lists. It works for any shape of data and any statistic.

    Examples
    --------
    >>> permutation_test([12, 15, 14, 18], [9, 11, 13, 10])
    TestResult(statistic=Num('4'), df=None, p_value=Num('0.057142857142857142857142857142857142857142857142857'))

    With medians:

    >>> permutation_test([12, 15, 14, 18], [9, 11, 13, 10], lambda a, b: median(a) - median(b)).p_value
    Num('0.057142857142857142857142857142857142857142857142857')
    """
    _check_tail(tail)
    count, xs, ys = _whole_number(count, "count"), [Num(x) for x in xs], [Num(y) for y in ys]
    n, m = len(xs), len(ys)
    if not n or not m or count < 1:
        raise ValueError("permutation_test needs two lists of numbers, and a count of 1 or more")
    values, every, e = xs + ys, range(n + m), 0
    if statistic is None:                          # (m * sum of xs - n * sum of ys)/(n m), in whole numbers
        whole, e = _whole_data(values, "permutation_test")
        total = sum(whole)

        def value(chosen):
            return (n + m) * sum(whole[i] for i in chosen) - n * total
        close = 0
    else:
        def value(chosen):
            there = set(chosen)
            return _real(statistic([values[i] for i in chosen], [values[i] for i in every if i not in there]),
                         "the statistic")
        close = Num(10) ** (10 - Num.precision)
    seen = value(range(n))
    close = abs(seen) * close                      # equal ones count, whatever their last digit

    def as_far(v):
        if tail == "both":
            return abs(v) >= abs(seen) - close
        return v >= seen - close if tail == "upper" else v <= seen + close
    if comb(n + m, n) <= count:
        p = Num(sum(as_far(value(chosen)) for chosen in combinations(every, n))) / comb(n + m, n)
    else:                                          # your own lists are one of the mixes
        p = Num(1 + sum(as_far(value(random_sample(every, n))) for _ in range(count))) / (count + 1)
    return Num(seen) * Num(10) ** e / (n * m) if statistic is None else seen, None, p
