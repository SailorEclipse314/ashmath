"""Hypothesis tests: could the data have come out like this by chance?"""

from collections import namedtuple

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

    def inner(*args, **kwargs):
        return TestResult(*[x + 0 for x in worked_out(*args, **kwargs)])
    inner.__name__, inner.__doc__ = test.__name__, test.__doc__
    return inner


@_finished
def t_test(xs, ys=None, mean=0, paired=False, equal_variances=False, tail="both"):
    """Student's t-test, for whether a mean is what you think.

        t_test(data, mean=100)          # is the mean of what data comes from 100?
        t_test(xs, ys)                  # do xs and ys come from equal means?
        t_test(before, after, paired=True)      # the same, for pairs that belong together
        t_test(data, mean=100).p_value

    With two lists, mean is the difference you expect between them (xs minus ys).
    They may have different variances (Welch's t-test), unless you say
    equal_variances=True (the classic one).

    tail says which means would surprise you: "both" for any other mean,
    "upper" only for a higher one, "lower" only for a lower one.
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
    """The chi-square test, for counts of how often things happened.

        chi_square_test([18, 22, 16, 25, 12, 27])       # is this die fair?
        chi_square_test([90, 10], [75, 25])             # do counts fit these?
        chi_square_test([[20, 30], [35, 15]])           # do rows and columns matter
                                                        # to each other?

    With one list, expected holds the counts you expect, and they must have the
    same sum. Without it, all are expected to be equal. If you worked out the
    expected counts using numbers estimated from this data, such as its mean, say
    how many with fitted=, as each takes away a degree of freedom.

    With a table (a list of rows, or a Matrix) it tests if the rows and columns
    are independent. It doesn't use Yates's correction for 2 by 2 tables.

    The p-value is an approximation, good if the expected counts are about 5 or more.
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
