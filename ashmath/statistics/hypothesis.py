"""Hypothesis tests: could the data have come out like this by chance?"""

from collections import namedtuple
from functools import wraps
from math import comb

from ..core.num import Num
from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.precision import _special, _whole_number
from ..core.vector import Vector
from .descriptive import _deviations, _whole_data, correlation, mean as _mean, variance
from .distributions import _real, _trials, chi_square_cdf, f_cdf, t_cdf

__all__ = ["t_test", "chi_square_test", "variance_test", "anova", "correlation_test",
           "binomial_test", "fisher_exact_test", "adjust_p_values"]

TestResult = namedtuple("TestResult", ["statistic", "df", "p_value"])
TestResult.__doc__ = """What a test found.

statistic is the number that the test looks at, such as t or chi-square, and df its
degrees of freedom: a number, two for an F test, or None if the test has none. p_value
is the probability of data at least this far off if there is nothing to find."""


def _rounded(x):
    if x is None:
        return None
    return tuple(y + 0 for y in x) if isinstance(x, tuple) else x + 0


def _finished(test):
    """Let test work with extra digits, then round what it found."""
    worked_out = _special(test)

    @wraps(test)
    def inner(*args, **kwargs):
        return TestResult(*[_rounded(x) for x in worked_out(*args, **kwargs)])
    return inner


def _check_tail(tail):
    if tail not in ("both", "upper", "lower"):
        raise ValueError('tail must be "both", "upper" or "lower"')


def _p_value(tail, below, above):
    """The p-value from the chances of a value at most and at least as high as this one."""
    if tail == "both":
        return min(2 * min(below, above), Num(1))
    return above if tail == "upper" else below


@_finished
def t_test(xs, ys=None, mean=0, paired=False, equal_variances=False, tail="both"):
    """Student's t-test: whether a mean is what you think it is.

    Parameters
    ----------
    xs : list of number
        The data, at least 2 numbers.
    ys : list of number, optional
        More data, to compare xs with.
    mean : number, optional
        The mean you expect. With two lists, the difference you expect between their means.
    paired : bool, optional
        True if the numbers in xs and ys belong together in pairs, like before and after.
    equal_variances : bool, optional
        True if both lists come from something with the same variance. That is the classic test.
        If False, it is Welch's test.
    tail : {"both", "upper", "lower"}, optional
        Which means would surprise you: any other one, only a higher one, or only a lower one.

    Returns
    -------
    TestResult
        It has .statistic (the value of t), .df (the degrees of freedom) and .p_value.

    Raises
    ------
    ValueError
        If there are too few numbers, all are the same, or the options don't go together.

    See Also
    --------
    chi_square_test : For counts.
    anova : For the means of more than two lists.
    mann_whitney_test, wilcoxon_test : For data that isn't about normal.
    t_cdf : Where the p-value comes from.

    Notes
    -----
    The p-value is the chance of data at least this far off if the mean is what you say. A small
    one, such as below 0.05, makes that hard to believe. The test expects data that is about normal,
    or a lot of it.

    Examples
    --------
    Is 100 the mean of what this data comes from?

    >>> data = [101, 106, 98, 110, 104]
    >>> t_test(data, mean=100).p_value
    Num('0.13872017516352906955059858368398459802729305202824')

    Do these two have the same mean?

    >>> result = t_test([5, 7, 6, 8], [9, 8, 10, 11])
    >>> result.statistic
    Num('-3.2863353450309966807418186968048128037164681699879')
    >>> result.p_value
    Num('0.016689984315831457114037607656059906986585355727247')

    The same people before and after:

    >>> t_test([5, 7, 6, 8], [6, 9, 7, 8], paired=True).p_value
    Num('0.09172111331157191365245582888685071709510393278766')
    """
    _check_tail(tail)
    expected, xs = _real(mean, "mean"), list(xs)
    if ys is None:
        if paired or equal_variances:
            raise ValueError("paired and equal_variances need two lists")
    else:
        ys = list(ys)
        if paired:
            if equal_variances:
                raise ValueError("equal_variances means nothing for pairs")
            if len(xs) != len(ys):
                raise ValueError(f"pairs need lists of the same length ({len(xs)} and {len(ys)})")
            xs, ys = [Num(x) - Num(y) for x, y in zip(xs, ys)], None
    if min(len(xs), len(xs if ys is None else ys)) < 2:
        raise ValueError("t_test needs at least 2 numbers in each list")

    if ys is None:
        gap, df, square = _mean(xs), Num(len(xs) - 1), variance(xs) / len(xs)
    else:
        n, m, v, w = len(xs), len(ys), variance(xs), variance(ys)
        gap = _mean(xs) - _mean(ys)
        if equal_variances:
            df = Num(n + m - 2)
            square = ((n - 1) * v + (m - 1) * w) / df * (Num(1) / n + Num(1) / m)
        else:
            v, w = v / n, w / m
            square = v + w
            df = square ** 2 / (v ** 2 / (n - 1) + w ** 2 / (m - 1)) if square else None
    if not square:
        raise ValueError("t_test needs numbers that aren't all the same")
    t = (gap - expected) / sqrt(square)
    if tail == "both":
        return t, df, 2 * t_cdf(abs(t), df, upper=True)
    return t, df, t_cdf(t, df, upper=tail == "upper")


def _counts(row):
    row = [_real(x, "a count") for x in row]
    if any(x < 0 for x in row):
        raise ValueError("counts can't be negative")
    return row


@_finished
def chi_square_test(observed, expected=None, fitted=0):
    """The chi-square test: whether counts are what you expect.

    Parameters
    ----------
    observed : list of number, or a table
        How often each thing happened. A table is a list of rows, or a Matrix.
    expected : list of number, optional
        How often you expected each. They must have the same sum. Without it, all are expected
        to be equal.
    fitted : int, optional
        How many numbers you estimated from this data to work out expected, such as its mean.
        Each takes away a degree of freedom.

    Returns
    -------
    TestResult
        It has .statistic (chi-square), .df (the degrees of freedom) and .p_value.

    Raises
    ------
    ValueError
        If counts are negative, there are too few, or observed and expected don't fit together.

    See Also
    --------
    t_test : For means.
    fisher_exact_test : For a small table.
    chi_square_cdf : Where the p-value comes from.

    Notes
    -----
    For a table it tests if the rows and columns have nothing to do with each other. It doesn't use
    Yates's correction for 2 by 2 tables.

    The p-value is the chance of counts at least this far off if there is nothing to find. It is an
    approximation, which is good if the expected counts are about 5 or more.

    Examples
    --------
    Is this die fair?

    >>> chi_square_test([18, 22, 16, 25, 12, 27])
    TestResult(statistic=Num('8.1'), df=Num('5'), p_value=Num('0.15080986287012521404328854874162875593907970773425'))

    Do rows and columns have anything to do with each other?

    >>> chi_square_test([[20, 30], [35, 15]]).p_value
    Num('0.0025688315270227180954720341387367037209462992424403')
    """
    rows = list(observed.entries) if isinstance(observed, Matrix) else list(observed)
    if rows and isinstance(rows[0], (list, tuple, Vector)):
        if expected is not None or fitted:
            raise ValueError("expected and fitted are only for one list of counts")
        rows = [_counts(row) for row in rows]
        if len({len(row) for row in rows}) != 1:
            raise ValueError("the rows of the table must have the same length")
        across, down = [sum(row) for row in rows], [sum(column) for column in zip(*rows)]
        df = (len(across) - 1) * (len(down) - 1)
        if not all(across) or not all(down):
            raise ValueError("the table has a row or column with only zeros")
        seen = [x for row in rows for x in row]
        expected = [r * c / sum(across) for r in across for c in down]
    else:
        seen = _counts(rows)
        fitted = _whole_number(fitted, "fitted")
        if fitted < 0:
            raise ValueError("fitted must be 0 or more")
        df = len(seen) - 1 - fitted
        if expected is None:
            expected = [sum(seen) / len(seen)] * len(seen) if seen else []
        expected = _counts(expected)
        if len(expected) != len(seen):
            raise ValueError(f"there are {len(seen)} counts but {len(expected)} expected ones")
        if not all(expected):
            raise ValueError("the expected counts must be positive")
        if abs(sum(seen) - sum(expected)) > sum(expected) * Num("1e-8"):
            raise ValueError(f"the counts add up to {sum(seen)}, "
                             f"but the expected ones to {sum(expected)}")
    if df < 1:
        raise ValueError("there are too few counts for a test")
    total = sum(((x - e) ** 2 / e for x, e in zip(seen, expected)), Num(0))
    return total, Num(df), chi_square_cdf(total, df, upper=True)


@_finished
def variance_test(xs, ys, tail="both"):
    """The F test: whether two lists come from something with the same variance.

    Parameters
    ----------
    xs, ys : list of number
        The data, at least 2 numbers in each.
    tail : {"both", "upper", "lower"}, optional
        What would surprise you: any other variance, only a higher one for xs, or only a lower one.

    Returns
    -------
    TestResult
        It has .statistic (the variance of xs divided by that of ys), .df (a pair) and .p_value.

    Raises
    ------
    ValueError
        If there are too few numbers, or all in a list are the same.

    See Also
    --------
    t_test : For means.
    f_cdf : Where the p-value comes from.

    Notes
    -----
    This test only works for data that is close to normal, also if you have a lot of it.

    Examples
    --------
    >>> result = variance_test([5, 9, 2, 14, 7], [6, 7, 8, 7, 6])
    >>> result.statistic
    Num('29')
    >>> result.p_value
    Num('0.0065185185185185185185185185185185185185185185185185')
    """
    _check_tail(tail)
    xs, ys = list(xs), list(ys)
    if min(len(xs), len(ys)) < 2:
        raise ValueError("variance_test needs at least 2 numbers in each list")
    v, w = variance(xs), variance(ys)
    if not v or not w:
        raise ValueError("variance_test needs numbers that aren't all the same")
    df, f = (Num(len(xs) - 1), Num(len(ys) - 1)), v / w
    return f, df, _p_value(tail, f_cdf(f, *df), f_cdf(f, *df, upper=True))


@_finished
def anova(*groups):
    """Analysis of variance: whether several lists come from things with the same mean.

    Parameters
    ----------
    *groups : list of number
        The data, two lists or more. They can have different lengths.

    Returns
    -------
    TestResult
        It has .statistic (F, how much the means differ compared to the numbers in a list), .df (a
        pair) and .p_value.

    Raises
    ------
    ValueError
        If there are too few lists or numbers, or the numbers in each list are all the same.

    See Also
    --------
    t_test : For two lists.
    kruskal_wallis_test : For data that isn't about normal.
    f_cdf : Where the p-value comes from.

    Notes
    -----
    The test expects data that is about normal, with the same variance in each list. It doesn't
    say which mean is different. To find out, you can do a t_test for each pair and give the
    p-values to adjust_p_values.

    Examples
    --------
    >>> result = anova([6, 8, 4, 5, 3, 4], [8, 12, 9, 11, 6, 8], [13, 9, 11, 8, 7, 12])
    >>> result.statistic, result.df
    (Num('9.2647058823529411764705882352941176470588235294118'), (Num('2'), Num('15')))
    >>> result.p_value
    Num('0.0023987773293929083074253714258479987413111893677981')
    """
    groups = [list(group) for group in groups]
    if len(groups) < 2 or not all(groups):
        raise ValueError("anova needs at least 2 lists, none of them empty")
    count = sum(map(len, groups))
    df = Num(len(groups) - 1), Num(count - len(groups))
    if not df[1]:
        raise ValueError("anova needs more numbers than lists")
    means, middle = [_mean(group) for group in groups], _mean([x for group in groups for x in group])
    between = sum((len(group) * (m - middle) ** 2 for group, m in zip(groups, means)), Num(0))
    within = sum((_squares(group) for group in groups), Num(0))
    if not within:
        raise ValueError("anova needs lists whose numbers aren't all the same")
    f = (between / df[0]) / (within / df[1])
    return f, df, f_cdf(f, *df, upper=True)


def _squares(data):
    """The sum of (x - mean)**2."""
    whole, e = _whole_data(data, "anova")
    return Num(sum(d * d for d in _deviations(whole))) / len(whole) ** 2 * Num(10) ** (2 * e)


@_finished
def correlation_test(xs, ys, tail="both"):
    """Whether two things that you measured together have anything to do with each other.

    Parameters
    ----------
    xs, ys : list of number
        The data, at least 3 numbers. The first of xs belongs to the first of ys, and so on.
    tail : {"both", "upper", "lower"}, optional
        What would surprise you: any correlation, only a positive one, or only a negative one.

    Returns
    -------
    TestResult
        It has .statistic (a value of t), .df (the degrees of freedom) and .p_value.

    Raises
    ------
    ValueError
        If the lists have different lengths or too few numbers, all numbers in one are the same, or
        the points are exactly on a line.

    See Also
    --------
    correlation : How strong the connection is.
    linear_regression : The line that fits best.

    Notes
    -----
    A small p-value says that the correlation of all the things you could measure isn't 0. It doesn't
    say that one thing causes the other.

    Examples
    --------
    >>> hours, points = [1, 2, 3, 4, 5, 6], [52, 60, 57, 71, 68, 80]
    >>> round(correlation(hours, points), 3)
    Num('0.926')
    >>> correlation_test(hours, points).p_value
    Num('0.0079125712354608639922602047855460173244217827160376')
    """
    _check_tail(tail)
    xs, ys = list(xs), list(ys)
    if len(xs) < 3:
        raise ValueError("correlation_test needs at least 3 numbers in each list")
    r, df = correlation(xs, ys), Num(len(xs) - 2)
    rest = 1 - r * r
    if rest < Num(10) ** (10 - Num.precision):
        raise ValueError("the points are exactly on a line, so there is nothing to test")
    t = r * sqrt(df / rest)
    return t, df, _p_value(tail, t_cdf(t, df), t_cdf(t, df, upper=True))


@_finished
def binomial_test(successes, tries, p="0.5", tail="both"):
    """Whether the chance of a success is what you think it is.

    Parameters
    ----------
    successes : int
        How many tries succeeded.
    tries : int
        How many tries there were.
    p : number, optional
        The chance of a success that you expect.
    tail : {"both", "upper", "lower"}, optional
        What would surprise you: any other chance, only a higher one, or only a lower one.

    Returns
    -------
    TestResult
        It has .statistic (the part of the tries that succeeded) and .p_value. Its .df is None.

    Raises
    ------
    ValueError
        If successes isn't a whole number from 0 to tries, or p isn't from 0 to 1.

    See Also
    --------
    confidence_interval : Which chances fit with the data.
    chi_square_test : For more than two outcomes.

    Notes
    -----
    The p-value is exact. For both tails it is the chance of all the numbers of successes that are at
    most as likely as yours.

    Examples
    --------
    A coin shows heads 15 times in 20 throws. Is it fair?

    >>> binomial_test(15, 20).p_value
    Num('0.04138946533203125')

    Is this die loaded to show more sixes?

    >>> binomial_test(9, 30, Num(1)/6, tail="upper").p_value
    Num('0.050565558153769957988160423030622867529860155468801')
    """
    _check_tail(tail)
    n, p = _trials(tries, p)
    k = _whole_number(successes, "successes")
    if not 0 <= k <= n or not n:
        raise ValueError("successes must be from 0 to tries, and there must be a try")
    if p == 0 or p == 1:
        usual = n * int(p)
        chances = [Num(int(i == usual)) for i in range(n + 1)]
    else:
        ratio, chances = p / (1 - p), [Num(1)]
        for i in range(n):
            chances.append(chances[-1] * (n - i) / (i + 1) * ratio)
        chances = [c * (1 - p) ** n for c in chances]
    if tail == "both":
        most = chances[k] * (1 + Num(10) ** (10 - Num.precision))      # equal ones count, whatever their last digit
        found = [c for c in chances if c <= most]
    else:
        found = chances[k:] if tail == "upper" else chances[:k + 1]
    return Num(k) / n, None, min(sum(found, Num(0)), Num(1))


@_finished
def fisher_exact_test(table, tail="both"):
    """Fisher's exact test: whether the rows and columns of a small table have to do with each other.

    Parameters
    ----------
    table : list of 2 rows, or a Matrix
        How often each thing happened: two rows of two whole numbers.
    tail : {"both", "upper", "lower"}, optional
        What would surprise you: any connection, only a first number that is too high, or only one
        that is too low.

    Returns
    -------
    TestResult
        It has .statistic (the odds ratio a*d/(b*c)) and .p_value. Its .df is None, and its .statistic too
        if b*c is 0.

    Raises
    ------
    ValueError
        If it isn't a 2 by 2 table of counts, or a row or column has only zeros.

    See Also
    --------
    chi_square_test : For bigger tables and counts.

    Notes
    -----
    It compares the table with all others that have the same sums. The p-value is exact. For both tails
    it is the chance of all the tables that are at most as likely as yours.

    Examples
    --------
    A medicine helped 8 of 10 people. Without it, 1 of 6 got better:

    >>> result = fisher_exact_test([[8, 2], [1, 5]])
    >>> result.statistic
    Num('20')
    >>> result.p_value
    Num('0.034965034965034965034965034965034965034965034965035')
    """
    _check_tail(tail)
    rows = [list(row) for row in (table.entries if isinstance(table, Matrix) else table)]
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError("fisher_exact_test needs a table with 2 rows and 2 columns")
    (a, b), (c, d) = [[_whole_number(x, "a count") for x in _counts(row)] for row in rows]
    if not all((a + b, c + d, a + c, b + d)):
        raise ValueError("the table has a row or column with only zeros")
    row, column, n = a + b, a + c, a + b + c + d
    ways = {x: comb(row, x) * comb(n - row, column - x)
            for x in range(max(0, column - (n - row)), min(row, column) + 1)}
    if tail == "both":
        found = [w for w in ways.values() if w <= ways[a]]
    else:
        found = [w for x, w in ways.items() if (x >= a if tail == "upper" else x <= a)]
    return Num(a * d) / (b * c) if b * c else None, None, Num(sum(found)) / comb(n, column)


def adjust_p_values(p_values, method="holm"):
    """Make p-values higher because you did many tests at once.

    Parameters
    ----------
    p_values : list of number
        The p-values of the tests.
    method : {"holm", "bonferroni", "benjamini-hochberg"}, optional
        "holm" and "bonferroni" keep the chance of even one false alarm small. "benjamini-hochberg" keeps
        the part of your findings that are false alarms small, and finds more.

    Returns
    -------
    list of Num
        The new p-values, in the same order.

    Raises
    ------
    ValueError
        If a p-value isn't from 0 to 1, or there is no such method.

    See Also
    --------
    anova : One test for many means.

    Notes
    -----
    If you do 20 tests where there is nothing to find, about one has a p-value below 0.05. That is why you
    should compare these ones with 0.05 instead. Holm's method is always at least as good as Bonferroni's.

    Examples
    --------
    >>> adjust_p_values([0.01, 0.04, 0.03])
    [Num('0.03'), Num('0.06'), Num('0.06')]
    >>> adjust_p_values([0.01, 0.04, 0.03], "bonferroni")
    [Num('0.03'), Num('0.12'), Num('0.09')]
    >>> adjust_p_values([0.01, 0.04, 0.03], "benjamini-hochberg")
    [Num('0.03'), Num('0.04'), Num('0.04')]
    """
    ps = [_real(p, "a p-value") for p in p_values]
    if any(not 0 <= p <= 1 for p in ps):
        raise ValueError("p-values must be from 0 to 1")
    if method not in ("holm", "bonferroni", "benjamini-hochberg"):
        raise ValueError('method must be "holm", "bonferroni" or "benjamini-hochberg"')
    n = len(ps)
    if method == "bonferroni":
        return [min(n * p, Num(1)) for p in ps]
    up = method == "holm"
    new, last = [None] * n, Num(0 if up else 1)
    for place, i in enumerate(sorted(range(n), key=lambda i: ps[i], reverse=not up)):
        last = max(last, min((n - place) * ps[i], Num(1))) if up else min(last, n * ps[i] / (n - place))
        new[i] = last
    return new
