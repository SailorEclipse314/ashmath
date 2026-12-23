"""Mean, median, variance, correlation and other summaries of a list of numbers."""

from ..core.num import Num
from ..core.functions import sqrt
from ..core.precision import _special

__all__ = ["mean", "median", "mode", "quantile", "variance", "standard_deviation",
           "covariance", "correlation", "skewness", "kurtosis"]


# ---------------------------------------------------------------------------
# Every Num is a whole number times a power of 10, so the data can be written
# as whole numbers that share one power. The sums are then exact, and nothing
# is lost when the numbers are large but close together.
# ---------------------------------------------------------------------------

def _whole_data(data, what, least=1):
    """The data as (whole numbers, e), meaning each number times 10**e."""
    values = [Num(x) for x in data]
    if len(values) < least:
        raise ValueError(f"{what} needs at least {least} number{'s' if least > 1 else ''}")
    if not all(x.is_real() for x in values):
        raise ValueError(f"{what} needs real numbers")
    parts = [x._re for x in values]
    low = min((e for m, e in parts if m), default=0)
    return [int(m) * 10 ** (e - low) if m else 0 for m, e in parts], low


def _deviations(whole):
    """n * (x - mean) for each x, which is a whole number."""
    n, total = len(whole), sum(whole)
    return [n * x - total for x in whole]


@_special
def mean(data):
    """The average: mean([1, 2, 6]) is 3."""
    whole, e = _whole_data(data, "mean")
    return Num(sum(whole)) / len(whole) * Num(10) ** e


@_special
def median(data):
    """The middle number in order, or the average of the middle two."""
    whole, e = _whole_data(data, "median")
    whole.sort()
    n = len(whole)
    return Num(whole[(n - 1) // 2] + whole[n // 2]) / 2 * Num(10) ** e


def mode(data):
    """The number that occurs most often (the first of them if there's a tie)."""
    values = [Num(x) for x in data]
    if not values:
        raise ValueError("mode needs at least 1 number")
    counts = {}
    for x in values:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=counts.get)


@_special
def quantile(data, p):
    """The number that a fraction p of the data lies below, for 0 <= p <= 1.

        quantile([1, 2, 3, 4], 0.25)      # 1.75

    p = 0 is the smallest number, 0.5 the median and 1 the largest. In between,
    it goes in a straight line from one number to the next.
    """
    whole, e = _whole_data(data, "quantile")
    p = Num(p)
    if not (p.is_real() and 0 <= p <= 1):
        raise ValueError("quantile needs p between 0 and 1")
    whole.sort()
    place = (len(whole) - 1) * p
    k = int(place)
    value = Num(whole[k])
    if place != k:
        value += (place - k) * (whole[k + 1] - whole[k])
    return value * Num(10) ** e


def _variance(data, population, what):
    whole, e = _whole_data(data, what, 1 if population else 2)
    n = len(whole)
    total = sum(d * d for d in _deviations(whole))
    return Num(total) / (n * n * (n if population else n - 1)) * Num(10) ** (2 * e)


@_special
def variance(data, population=False):
    """The variance, from a sample: the sum of (x - mean)**2 over n - 1.
    population=True divides by n instead, for when data is everything there is."""
    return _variance(data, population, "variance")


@_special
def standard_deviation(data, population=False):
    """The square root of the variance (see variance for population)."""
    return sqrt(_variance(data, population, "standard_deviation"))


def _shape(data, k, what, least):
    """The average of (x - mean)**k over sd**k, where sd is the population's; and n."""
    whole, _ = _whole_data(data, what, least)
    deviations = _deviations(whole)
    n, square = len(whole), sum(d * d for d in deviations)
    if not square:
        raise ValueError(f"{what} needs numbers that aren't all the same")
    spread = Num(square) / n
    return Num(sum(d ** k for d in deviations)) / n / (spread * spread if k == 4 else
                                                      spread * sqrt(spread)), n


@_special
def skewness(data, population=False):
    """How lopsided the data is: 0 if it's symmetric, positive if the longer tail
    is on the right.

    From a sample, it is corrected for the sample's size (as SKEW in Excel).
    population=True leaves that out: the average of ((x - mean) / sd)**3.
    """
    value, n = _shape(data, 3, "skewness", 1 if population else 3)
    return value if population else value * sqrt(Num(n * (n - 1))) / (n - 2)


@_special
def kurtosis(data, population=False):
    """How heavy the tails are, compared with the normal distribution, which has 0
    (this is called excess kurtosis).

    From a sample, it is corrected for the sample's size (as KURT in Excel).
    population=True leaves that out: the average of ((x - mean) / sd)**4, minus 3.
    """
    value, n = _shape(data, 4, "kurtosis", 1 if population else 4)
    if population:
        return value - 3
    return ((n + 1) * value - 3 * (n - 1)) * (n - 1) / ((n - 2) * (n - 3))


def _pairs(xs, ys, what, least):
    """The deviations of both lists, and the power of 10 for their products."""
    xs, e = _whole_data(xs, what, least)
    ys, f = _whole_data(ys, what, least)
    if len(xs) != len(ys):
        raise ValueError(f"{what} needs lists of the same length ({len(xs)} and {len(ys)})")
    return _deviations(xs), _deviations(ys), e + f


@_special
def covariance(xs, ys, population=False):
    """The covariance of two lists of the same length: the sum of
    (x - mean of xs) * (y - mean of ys) over n - 1, or over n with population=True."""
    xs, ys, e = _pairs(xs, ys, "covariance", 1 if population else 2)
    n = len(xs)
    total = sum(x * y for x, y in zip(xs, ys))
    return Num(total) / (n * n * (n if population else n - 1)) * Num(10) ** e


@_special
def correlation(xs, ys):
    """Pearson's correlation of two lists of the same length, from -1 to 1."""
    xs, ys, _ = _pairs(xs, ys, "correlation", 2)
    size = sum(x * x for x in xs) * sum(y * y for y in ys)
    if not size:
        raise ValueError("correlation needs lists whose numbers aren't all the same")
    return sum(x * y for x, y in zip(xs, ys)) / sqrt(Num(size))
