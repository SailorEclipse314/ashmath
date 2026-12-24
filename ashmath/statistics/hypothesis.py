"""Hypothesis tests: could the data have come out like this by chance?"""

from collections import namedtuple
from functools import wraps

from ..core.num import Num
from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.precision import _special, _whole_number
from ..core.vector import Vector
from .descriptive import mean as _mean, variance
from .distributions import _real, chi_square_cdf, t_cdf

__all__ = ["t_test", "chi_square_test"]

TestResult = namedtuple("TestResult", ["statistic", "df", "p_value"])
TestResult.__doc__ = """What a test found.

statistic is the t or chi-square value and df its degrees of freedom. p_value is
the probability of data at least this far off if there is nothing to find."""


def _finished(test):
    """Let test work with extra digits, then round what it found."""
    worked_out = _special(test)

    @wraps(test)
    def inner(*args, **kwargs):
        return TestResult(*[x + 0 for x in worked_out(*args, **kwargs)])
    return inner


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
    if tail not in ("both", "upper", "lower"):
        raise ValueError('tail must be "both", "upper" or "lower"')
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
