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
    """The average of some numbers.

    Parameters
    ----------
    data : list of number
        The numbers, at least 1.

    Returns
    -------
    Num
        Their sum divided by how many there are.

    Raises
    ------
    ValueError
        If data is empty, or has something that isn't a real number.

    See Also
    --------
    median : The middle one, which outliers hardly change.

    Examples
    --------
    >>> mean([1, 2, 6])
    Num('3')
    """
    whole, e = _whole_data(data, "mean")
    return Num(sum(whole)) / len(whole) * Num(10) ** e


@_special
def median(data):
    """The middle number.

    Parameters
    ----------
    data : list of number
        The numbers, at least 1.

    Returns
    -------
    Num
        The middle one when they are in order. If there are two in the middle, their average.

    Raises
    ------
    ValueError
        If data is empty, or has something that isn't a real number.

    See Also
    --------
    mean : The average.
    quantile : Any other place in the order.

    Examples
    --------
    >>> median([5, 1, 100])
    Num('5')
    >>> median([1, 2, 3, 4])
    Num('2.5')
    """
    whole, e = _whole_data(data, "median")
    whole.sort()
    n = len(whole)
    return Num(whole[(n - 1) // 2] + whole[n // 2]) / 2 * Num(10) ** e


def mode(data):
    """The number that occurs most often.

    Parameters
    ----------
    data : list of number
        The numbers, at least 1.

    Returns
    -------
    Num
        The number. If several occur just as often, the one that comes first in the list.

    Raises
    ------
    ValueError
        If data is empty, or has something that isn't a number.

    See Also
    --------
    median, mean : Other ways to pick one number for all of them.

    Examples
    --------
    >>> mode([3, 1, 3, 2])
    Num('3')
    """
    values = [Num(x) for x in data]
    if not values:
        raise ValueError("mode needs at least 1 number")
    counts = {}
    for x in values:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=counts.get)


@_special
def quantile(data, p):
    """The number that a part p of the data lies below.

    Parameters
    ----------
    data : list of number
        The numbers, at least 1.
    p : number
        Which part, from 0 to 1. 0 gives the smallest number, 0.5 the median and 1 the largest.

    Returns
    -------
    Num
        The number. Between two numbers in order, it goes in a straight line from one to the
        next.

    Raises
    ------
    ValueError
        If data is empty, or p isn't from 0 to 1.

    See Also
    --------
    median : The same as p = 0.5.

    Notes
    -----
    There are several rules for this. This one is also the usual one in numpy, R and Excel
    (QUARTILE.INC).

    Examples
    --------
    >>> quantile([1, 2, 3, 4], 0.25)
    Num('1.75')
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
    """The variance: how spread out numbers are.

    Parameters
    ----------
    data : list of number
        The numbers, at least 2, or at least 1 if population is True.
    population : bool, optional
        True if data is everything there is, and False if it is a sample from something bigger.

    Returns
    -------
    Num
        The sum of ``(x - mean)**2``, divided by n - 1 for a sample, or by n for a population.

    Raises
    ------
    ValueError
        If there are too few numbers.

    See Also
    --------
    standard_deviation : The square root.
    covariance : For two lists.

    Notes
    -----
    numpy divides by n unless you say otherwise.

    Examples
    --------
    >>> variance([1, 2, 6])
    Num('7')
    >>> variance([1, 2, 6], population=True)
    Num('4.6666666666666666666666666666666666666666666666667')
    """
    return _variance(data, population, "variance")


@_special
def standard_deviation(data, population=False):
    """The standard deviation: how far numbers are from their mean.

    Parameters
    ----------
    data : list of number
        The numbers, at least 2, or at least 1 if population is True.
    population : bool, optional
        True if data is everything there is, and False if it is a sample from something bigger.

    Returns
    -------
    Num
        The square root of the variance.

    Raises
    ------
    ValueError
        If there are too few numbers.

    See Also
    --------
    variance : Its square.

    Examples
    --------
    >>> standard_deviation([2, 4, 4, 4, 5, 5, 7, 9], population=True)
    Num('2')
    >>> standard_deviation([2, 4, 4, 4, 5, 5, 7, 9])
    Num('2.1380899352993950774764278470380281724320113187307')
    """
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
    """How lopsided some numbers are.

    Parameters
    ----------
    data : list of number
        The numbers, at least 3, or fewer if population is True.
    population : bool, optional
        True if data is everything there is, and False if it is a sample.

    Returns
    -------
    Num
        0 if they are symmetric, and positive if the longer tail is on the right.

    Raises
    ------
    ValueError
        If there are too few numbers, or they are all the same.

    See Also
    --------
    kurtosis : How heavy the tails are.

    Notes
    -----
    For a population it is the average of ``((x - mean) / sd)**3``. For a sample that is corrected
    for its size, like SKEW in Excel.

    Examples
    --------
    >>> skewness([1, 2, 3])
    Num('0')
    >>> skewness([1, 2, 9])
    Num('1.6300591617118862314459627917480557174058047919844')
    """
    value, n = _shape(data, 3, "skewness", 1 if population else 3)
    return value if population else value * sqrt(Num(n * (n - 1))) / (n - 2)


@_special
def kurtosis(data, population=False):
    """How heavy the tails of some numbers are.

    Parameters
    ----------
    data : list of number
        The numbers, at least 4, or fewer if population is True.
    population : bool, optional
        True if data is everything there is, and False if it is a sample.

    Returns
    -------
    Num
        0 for the normal distribution, and positive if the tails are heavier. This is also
        called the excess kurtosis.

    Raises
    ------
    ValueError
        If there are too few numbers, or they are all the same.

    See Also
    --------
    skewness : How lopsided they are.

    Notes
    -----
    For a population it is the average of ``((x - mean) / sd)**4``, minus 3. For a sample that is
    corrected for its size, like KURT in Excel.

    Examples
    --------
    >>> kurtosis([1, 2, 3, 9])
    Num('3.0143600416233090530697190426638917793964620187305')
    >>> kurtosis([1, 2, 3, 9], population=True)
    Num('-0.7980853277835587929240374609781477627471383975026')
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
    """The covariance: whether two lists of numbers go up together.

    Parameters
    ----------
    xs, ys : list of number
        Two lists of the same length.
    population : bool, optional
        True if the data is everything there is, and False if it is a sample.

    Returns
    -------
    Num
        The sum of (x - mean of xs) (y - mean of ys), divided by n - 1 for a sample, or by n for
        a population.

    Raises
    ------
    ValueError
        If the lists differ in length, or there are too few numbers.

    See Also
    --------
    correlation : The same on a scale from -1 to 1.

    Examples
    --------
    >>> covariance([1, 2, 3], [2, 4, 9])
    Num('3.5')
    """
    xs, ys, e = _pairs(xs, ys, "covariance", 1 if population else 2)
    n = len(xs)
    total = sum(x * y for x, y in zip(xs, ys))
    return Num(total) / (n * n * (n if population else n - 1)) * Num(10) ** e


@_special
def correlation(xs, ys):
    """Pearson's correlation: how close two lists are to a straight line.

    Parameters
    ----------
    xs, ys : list of number
        Two lists of the same length.

    Returns
    -------
    Num
        From -1 to 1. It is 1 if all points are on a line that goes up, and -1 if it goes down.

    Raises
    ------
    ValueError
        If the lists differ in length, or all numbers in one of them are the same.

    See Also
    --------
    linear_regression : Finds the line.
    covariance : Without the scale.

    Examples
    --------
    >>> correlation([1, 2, 3, 4], [2, 4, 5, 9])
    Num('0.96476382123773213619204148317186917460277372462158')
    >>> correlation([1, 2, 3], [3, 2, 1])
    Num('-1')
    """
    xs, ys, _ = _pairs(xs, ys, "correlation", 2)
    size = sum(x * x for x in xs) * sum(y * y for y in ys)
    if not size:
        raise ValueError("correlation needs lists whose numbers aren't all the same")
    return sum(x * y for x, y in zip(xs, ys)) / sqrt(Num(size))
