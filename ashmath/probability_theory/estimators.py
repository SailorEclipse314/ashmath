"""Estimators: what data says about the unknown numbers behind it, and how sure you can be."""

from collections import namedtuple

from ..calculus.optimization import maximize
from ..calculus.roots import find_root
from ..calculus.series import inf
from ..core.functions import exp, ln, sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector
from ..special.gamma_family import digamma, gamma, loggamma
from ..statistics import descriptive as S
from ..statistics.distributions import (
    beta_quantile, binomial_cdf, chi_square_quantile, gamma_quantile, normal_quantile, t_quantile)
from ..statistics.samples import random_sample
from . import laws as L
from .engine import _chance, _density
from .integrating import _integrated
from .random_variables import _more_digits, RandomVariable

__all__ = ["confidence_interval", "maximum_likelihood", "fit_distribution", "bootstrap", "fisher_information"]


def _numbers(data, name, least=1):
    data = [Num(x) for x in data]
    if len(data) < least:
        raise ValueError(f"{name} needs at least {least} number{'s' if least > 1 else ''}")
    if not all(x.is_real() for x in data):
        raise ValueError(f"{name} needs real numbers")
    return data


def _rest(level):
    """How much is left out on each side."""
    level = Num(level)
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    return (1 - level) / 2


# ---- confidence intervals ----
def _of_mean(data, rest):
    n = len(data)
    reach = t_quantile(rest, n - 1, upper=True) * sqrt(S.variance(data) / n)
    middle = S.mean(data)
    return middle - reach, middle + reach


def _of_variance(data, rest):
    total = S.variance(data) * (len(data) - 1)
    return tuple(total / chi_square_quantile(rest, len(data) - 1, upper=up) for up in (True, False))


def _of_proportion(data, rest):
    if any(x not in (0, 1) for x in data):
        raise ValueError('for "proportion", the data must be 0 and 1')
    n, k = len(data), int(sum(data))
    return (beta_quantile(rest, k, n - k + 1) if k else Num(0),
            beta_quantile(rest, k + 1, n - k, upper=True) if k < n else Num(1))


def _of_poisson(data, rest):
    if any(not x.is_integer() or x < 0 for x in data):
        raise ValueError('for "poisson", the data must be counts')
    n, k = len(data), sum(data)
    return (gamma_quantile(rest, k) / n if k else Num(0)), gamma_quantile(rest, k + 1, upper=True) / n


def _of_median(data, rest):
    data, n, k = sorted(data), len(data), 0
    while binomial_cdf(k, n, "0.5") <= rest:            # the chance that at most k are below the median
        k += 1
    if not k:
        raise ValueError("there is too little data for an interval for the median at this level")
    return data[k - 1], data[n - k]


_INTERVALS = {"mean": (_of_mean, 2), "variance": (_of_variance, 2), "proportion": (_of_proportion, 1),
              "poisson": (_of_poisson, 1), "median": (_of_median, 1),
              "standard deviation": (lambda data, rest: tuple(map(sqrt, _of_variance(data, rest))), 2)}


def confidence_interval(data, of="mean", level="0.95"):
    """From where to where an unknown number can be, seeing this data.

    Parameters
    ----------
    data : list of number
        The data.
    of : {"mean", "variance", "standard deviation", "median", "proportion", "poisson"}, optional
        The unknown number. "proportion" is the chance of a 1, for data of 0 and 1. "poisson" is the
        mean of counts.
    level : number, optional
        How sure you want to be, such as 0.95 for 95 %.

    Returns
    -------
    tuple of Num
        The lower and the upper end.

    Raises
    ------
    ValueError
        If there are too few numbers, they don't fit the kind, or level isn't between 0 and 1.

    See Also
    --------
    t_test, binomial_test : Test one value.
    bootstrap : For any other number from data.
    posterior : With what you knew before.

    Notes
    -----
    If you do this again and again with new data, 95 % of the intervals have the real number in them.

    "mean", "variance" and "standard deviation" are for data that is about normal, but for the mean it is enough
    to have a lot of data. "proportion" and "poisson" are the exact intervals of Clopper and Pearson and of
    Garwood, and "median" works for any distribution. These three have at least the level you ask for,
    and usually a bit more.

    Examples
    --------
    >>> low, high = confidence_interval([101, 106, 98, 110, 104])
    >>> round(low, 2), round(high, 2)
    (Num('98.08'), Num('109.52'))

    7 of 10 people like tea. How many of all people?

    >>> [round(x, 3) for x in confidence_interval([1]*7 + [0]*3, "proportion")]
    [Num('0.348'), Num('0.933')]
    """
    if of not in _INTERVALS:
        raise ValueError(f"of must be one of {', '.join(_INTERVALS)}")
    work, least = _INTERVALS[of]
    data = _numbers(data, "confidence_interval", least)
    with _more_digits():
        low, high = work(data, _rest(level))
    return low + 0, high + 0


# ---- the most likely numbers ----
LikelihoodFit = namedtuple("LikelihoodFit", ["values", "errors", "log_likelihood"])
LikelihoodFit.__doc__ = """What maximum_likelihood found.

values are the most likely numbers, errors about how far each can be off (one standard
deviation), and log_likelihood is the logarithm of the chance of all data with these numbers."""


def maximum_likelihood(data, model, start, precision=15):
    """The unknown numbers in a model that make the data most likely.

    Parameters
    ----------
    data : list
        What you saw. The things must be independent of each other.
    model : function
        A function (x, a) or (x, a, b, ...) with the chance or density of x if the unknown numbers are a, b, ...
        It must be smooth in them.
    start : number, or list of number
        A guess for each unknown number.
    precision : int, optional
        How many digits to work out.

    Returns
    -------
    LikelihoodFit
        It has .values (a Num, or a Vector for several), .errors (their standard errors) and .log_likelihood.

    Raises
    ------
    ArithmeticError
        If it doesn't find a most likely value.
    ValueError
        If there is no data, or it can't happen with the numbers in start.

    See Also
    --------
    fit_distribution : For the usual distributions, without a guess.
    fisher_information : How much one number of data can say.
    posterior : With what you knew before.
    curve_fit : For points on a curve.

    Notes
    -----
    It goes uphill from start on the logarithm of the likelihood. The errors come from how fast that falls off
    around the top. They are good if there is a lot of data.

    To compare two models, look at 2*(number of unknowns) - 2*log_likelihood (Akaike's criterion): the lower
    one is better.

    Examples
    --------
    Times between buses that come at random:

    >>> fit = maximum_likelihood([3, 8, 1, 12, 6], lambda x, rate: rate*exp(-rate*x), start=1)
    >>> fit.values, round(fit.errors, 4)
    (Num('0.166666666666667'), Num('0.0745'))

    A normal distribution with two unknown numbers:

    >>> fit = maximum_likelihood([4, 7, 5, 8, 6], normal_pdf, start=[5, 1])
    >>> fit.values
    Vector(6, 1.4142135623731)
    """
    data = list(data)
    if not data:
        raise ValueError("maximum_likelihood needs data")
    precision = _whole_number(precision, "precision")
    if precision < 1:
        raise ValueError("precision must be 1 or more")
    several = isinstance(start, (list, tuple, Vector))
    guess = [Num(x) for x in (start if several else [start])]
    impossible = "this data can't happen with the numbers in start"

    def total(*unknown):
        return sum((ln(model(x, *unknown)) for x in data), Num(0))
    old = Num.precision
    Num.precision = precision + 15
    try:
        for x in data:
            p = Num(model(x, *guess))
            if not p.is_real() or p <= 0:
                raise ValueError(impossible)
        found, height = maximize(total, guess if several else guess[0], precision=precision + 5)
        found = list(found) if several else [found]
        Num.precision = 4 * precision + 30
        try:
            inverse = (-_bends(total, found, Num(10) ** -(precision + 5))) ** -1
            spread = [inverse[i, i] for i in range(len(found))]
        except (ValueError, ArithmeticError):
            spread = [Num(-1)]
        if any(v <= 0 for v in spread):
            raise ArithmeticError("the likelihood is flat there, so the data doesn't fix all of the unknown numbers")
        errors = [sqrt(v) for v in spread]
        Num.precision = precision
        found, errors, height = [x + 0 for x in found], [x + 0 for x in errors], height + 0
    finally:
        Num.precision = old
    return LikelihoodFit(Vector(*found), Vector(*errors), height) if several else LikelihoodFit(
        found[0], errors[0], height)


def _bends(f, at, step):
    """The matrix of second derivatives of f, from its values close by."""
    steps, middle = [step * max(abs(x), step) for x in at], f(*at)

    def moved(*changes):
        x = list(at)
        for i, times in changes:
            x[i] = x[i] + times * steps[i]
        return f(*x)

    def bend(i, j):
        if i == j:
            return (moved((i, 1)) + moved((i, -1)) - 2 * middle) / steps[i] ** 2
        return (moved((i, 1), (j, 1)) + moved((i, -1), (j, -1)) - moved((i, 1), (j, -1))
                - moved((i, -1), (j, 1))) / (4 * steps[i] * steps[j])
    lower = [[bend(i, j) for j in range(i + 1)] for i in range(len(at))]
    return Matrix([[lower[max(i, j)][min(i, j)] for j in range(len(at))] for i in range(len(at))])


# ---- distributions of a kind ----
def _above_0(data, kind, also_0=False):
    if any(x < 0 or not x and not also_0 for x in data):
        raise ValueError(f"for {kind!r}, the data must be {'0 or more' if also_0 else 'above 0'}")


def _root_of_log(f):
    """The k > 0 where f, which is monotone, is 0."""
    low, high = Num(-1), Num(1)
    left, right = f(exp(low)), f(exp(high))
    while (left > 0) == (right > 0):
        low, high = 2 * low, 2 * high
        if high > 60:
            raise ValueError("this data doesn't fit this kind of distribution")
        left, right = f(exp(low)), f(exp(high))
    return exp(find_root(lambda u: f(exp(u)), (low, high)))


def _spread(data):
    v = S.variance(data, population=True)
    if not v:
        raise ValueError("the data must not be all the same")
    return v


def _fit_normal(data, moments):
    return RandomVariable.normal(S.mean(data), sqrt(_spread(data)))


def _fit_exponential(data, moments):
    _above_0(data, "exponential", True)
    return RandomVariable.exponential(S.mean(data))


def _fit_gamma(data, moments):
    _above_0(data, "gamma")
    m, v = S.mean(data), _spread(data)
    if moments:
        return RandomVariable.gamma(m * m / v, v / m)
    gap = ln(m) - S.mean([ln(x) for x in data])
    k = _root_of_log(lambda k: ln(k) - digamma(k) - gap)
    return RandomVariable.gamma(k, m / k)


def _fit_beta(data, moments):
    if any(not 0 < x < 1 for x in data):
        raise ValueError("for 'beta', the data must be between 0 and 1")
    m, v = S.mean(data), _spread(data)
    size = m * (1 - m) / v - 1
    a, b = m * size, (1 - m) * size
    if moments:
        return RandomVariable.beta(a, b)
    logs, others = S.mean([ln(x) for x in data]), S.mean([ln(1 - x) for x in data])

    def height(u, w):
        a, b = exp(u), exp(w)
        return (a - 1) * logs + (b - 1) * others - loggamma(a) - loggamma(b) + loggamma(a + b)
    u, w = maximize(height, [ln(a), ln(b)], precision=Num.precision - 15).x
    return RandomVariable.beta(exp(u), exp(w))


def _fit_uniform(data, moments):
    if moments:
        m, half = S.mean(data), sqrt(3 * _spread(data))
        return RandomVariable.uniform(m - half, m + half)
    _spread(data)
    return RandomVariable.uniform(min(data), max(data))


def _fit_laplace(data, moments):
    v = _spread(data)
    if moments:
        return RandomVariable.laplace(S.mean(data), sqrt(v / 2))
    middle = S.median(data)
    return RandomVariable.laplace(middle, S.mean([abs(x - middle) for x in data]))


def _fit_lognormal(data, moments):
    _above_0(data, "lognormal")
    if moments:
        m, v = S.mean(data), _spread(data)
        square = ln(1 + v / m ** 2)
        return RandomVariable.lognormal(ln(m) - square / 2, sqrt(square))
    logs = [ln(x) for x in data]
    return RandomVariable.lognormal(S.mean(logs), sqrt(_spread(logs)))


def _fit_pareto(data, moments):
    _above_0(data, "pareto")
    m, v = S.mean(data), _spread(data)
    if moments:
        shape = 1 + sqrt(1 + m * m / v)
        return RandomVariable.pareto(shape, m * (shape - 1) / shape)
    low = min(data)
    return RandomVariable.pareto(1 / S.mean([ln(x / low) for x in data]), low)


def _fit_weibull(data, moments):
    _above_0(data, "weibull")
    m, v = S.mean(data), _spread(data)
    if moments:
        # goes down from very high to 0
        k = _root_of_log(lambda k: ln(gamma(1 + 2 / k)) - 2 * ln(gamma(1 + 1 / k)) - ln(1 + v / m ** 2))
        return RandomVariable.weibull(k, m / gamma(1 + 1 / k))
    logs, top = [ln(x) for x in data], ln(max(data))
    middle = S.mean(logs)

    def gap(k):
        weights = [exp(k * (y - top)) for y in logs]
        return sum(w * y for w, y in zip(weights, logs)) / sum(weights) - 1 / k - middle
    k = _root_of_log(gap)
    return RandomVariable.weibull(k, exp(top + ln(S.mean([exp(k * (y - top)) for y in logs])) / k))


def _fit_counts(kind, least, made):
    def fit(data, moments):
        if any(not x.is_integer() or x < least for x in data) or kind == "coin" and max(data) > 1:
            raise ValueError(f"for {kind!r}, the data must be "
                             + ("0 and 1" if kind == "coin" else f"whole numbers of {least} or more"))
        return made(S.mean(data))
    return fit


_FITS = {"normal": _fit_normal, "exponential": _fit_exponential, "gamma": _fit_gamma, "beta": _fit_beta,
         "uniform": _fit_uniform, "laplace": _fit_laplace, "lognormal": _fit_lognormal, "pareto": _fit_pareto,
         "weibull": _fit_weibull, "poisson": _fit_counts("poisson", 0, RandomVariable.poisson),
         "geometric": _fit_counts("geometric", 1, lambda m: RandomVariable.geometric(1 / m)),
         "coin": _fit_counts("coin", 0, RandomVariable.coin)}


def fit_distribution(data, kind, method="likelihood"):
    """The distribution of a kind that fits data best.

    Parameters
    ----------
    data : list of number
        The data.
    kind : str
        "normal", "exponential", "gamma", "beta", "uniform", "laplace", "lognormal", "pareto", "weibull",
        "poisson", "geometric" or "coin", named like the ways to make a RandomVariable.
    method : {"likelihood", "moments"}, optional
        "likelihood" makes the data as likely as possible. "moments" gives it the mean and variance of the
        data, which is simpler but usually less good.

    Returns
    -------
    RandomVariable
        A random variable with this distribution.

    Raises
    ------
    ValueError
        If there is too little data, it can't come from this kind, or there is no such kind or method.

    See Also
    --------
    maximum_likelihood : For any other model.
    kolmogorov_smirnov_test : Whether data comes from a distribution.

    Notes
    -----
    The variance here is the average square, not the one divided by n - 1.

    Examples
    --------
    >>> fit_distribution([4, 7, 5, 8, 6], "normal")
    <random variable: normal(6, 1.41421)>
    >>> waits = fit_distribution([3, 8, 1, 12, 6], "exponential")
    >>> round(probability(waits > 10), 4)
    Num('0.1889')
    >>> fit_distribution([2.1, 3.7, 1.4, 5.2, 2.8], "gamma")
    <random variable: gamma(5.21894, 0.582494)>
    """
    if kind not in _FITS:
        raise ValueError(f"kind must be one of {', '.join(_FITS)}")
    if method not in ("likelihood", "moments"):
        raise ValueError('method must be "likelihood" or "moments"')
    data = _numbers(data, "fit_distribution")
    with _more_digits():
        return _FITS[kind](data, method == "moments")


# ---- resampling ----
Bootstrap = namedtuple("Bootstrap", ["value", "error", "interval"])
Bootstrap.__doc__ = """What bootstrap found: the value for the data, about how far it can be off (its standard
error) and a confidence interval, which is a pair."""


def bootstrap(data, statistic, count=1000, level="0.95"):
    """How exact a number that you worked out from data is, for any such number.

    Parameters
    ----------
    data : list
        The data. For pairs, give a list of pairs.
    statistic : function
        A function that gives a number from a list of data, such as median.
    count : int, optional
        How many times to try, at least 2.
    level : number, optional
        How sure the interval should be.

    Returns
    -------
    Bootstrap
        It has .value (for your data), .error (its standard error) and .interval (a pair).

    Raises
    ------
    ValueError
        If there are fewer than 2 things, count is below 2, or level isn't between 0 and 1.

    See Also
    --------
    confidence_interval : Better for a mean, variance or median.
    permutation_test : Compares two lists in a similar way.
    set_seed : Gives the same answer every time.

    Notes
    -----
    It makes new lists as long as yours by picking from your data, where the same thing can be picked again, and
    looks how much the number changes. The interval leaves out the lowest and the highest few. With little data
    it is too narrow, and more tries don't help against that.

    Examples
    --------
    >>> set_seed(1)
    >>> result = bootstrap([12, 15, 9, 22, 14, 17, 11, 30, 13], median, count=200)
    >>> result.value
    Num('14')
    >>> result.interval
    (Num('11.975'), Num('22'))
    """
    data, count = list(data), _whole_number(count, "count")
    if len(data) < 2 or count < 2:
        raise ValueError("bootstrap needs at least 2 things and a count of at least 2")
    rest = _rest(level)
    value = Num(statistic(data))
    found = [Num(statistic(random_sample(data, len(data), repeat=True))) for _ in range(count)]
    return Bootstrap(value, S.standard_deviation(found), (S.quantile(found, rest), S.quantile(found, 1 - rest)))


# ---- information ----
def _heights(X):
    """The chances or the density of a random variable, as a function that remembers its values."""
    known = {}

    def height(x):
        if x not in known:
            if X.is_discrete():
                value, exact = _chance((X == x)._condition, X._sources)
            else:
                value, exact = _density(X._tree, x, True, X._sources)
            if not exact:
                raise ValueError("fisher_information needs a variable whose distribution has a formula, not such a mix")
            known[x] = value
        return known[x]
    return height


def fisher_information(kind, *at):
    """The Fisher information: how much one number of data says about the unknown numbers.

    Parameters
    ----------
    kind : function
        A function that takes the unknown numbers and gives a RandomVariable, such as RandomVariable.poisson. The
        values that it can have must not depend on them.
    *at : number
        The unknown numbers.

    Returns
    -------
    Num or Matrix
        The information, a Matrix if there are several unknown numbers. It has about 12 digits.

    Raises
    ------
    ValueError
        If the values that the variable can have depend on the unknown numbers.

    See Also
    --------
    maximum_likelihood : Finds the unknown numbers from data.

    Notes
    -----
    It is the mean of (d ln p/d a)**2, where p is the chance or density. No unbiased estimator from n independent
    numbers has a variance below 1/(n * information): that is the Cramer-Rao bound.

    Examples
    --------
    >>> fisher_information(RandomVariable.poisson, 4)
    Num('0.25')
    >>> fisher_information(RandomVariable.normal, 0, 2)
    Matrix([[0.25,   0],
            [   0, 0.5]])

    So the mean of 100 numbers with standard deviation 2 can't be known better than with this standard error:

    >>> sqrt(1 / (100 * fisher_information(lambda m: RandomVariable.normal(m, 2), 0)))
    Num('0.2')
    """
    if not at:
        raise ValueError("give the unknown numbers too")
    at = [Num(x) for x in at]
    if not isinstance(kind(*at), RandomVariable):
        raise TypeError("kind must give a RandomVariable")
    old = Num.precision
    Num.precision = 45
    try:
        middle, moved = kind(*at), []
        ends = middle.support()
        for i, a in enumerate(at):
            h = Num("1e-20") * max(abs(a), Num("1e-3"))
            sides = [kind(*at[:i], a + sign * h, *at[i + 1:]) for sign in (1, -1)]
            if any(side.support() != ends for side in sides):
                raise ValueError("the values that the variable can have depend on the unknown numbers, "
                                 "so it has no Fisher information")
            moved.append((h, *map(_heights, sides)))
        height, n = _heights(middle), len(at)

        def product(x, i, j):
            p = height(x)
            if not p:
                return Num(0)
            slope = {k: (moved[k][1](x) - moved[k][2](x)) / (2 * moved[k][0]) for k in {i, j}}
            return slope[i] * slope[j] / p
        law = middle._law()
        if middle.is_discrete():
            places = [Num(x) for x in (law or middle._table_law()).values(20)]

            def add_up(i, j):
                return sum((product(x, i, j) for x in places), Num(0))
        else:
            low, high = [None if x in (inf, -inf) else x for x in ends]
            marks = law.marks() if law is not None else L._marked(middle.quantile)

            def add_up(i, j):
                return _integrated(lambda x: product(x, i, j), low, high, marks)
        rows = [[None] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                rows[i][j] = rows[j][i] = add_up(i, j)
        Num.precision = 12
        sizes = [sqrt(rows[i][i]) for i in range(n)]
        rows = [[Num(0) if abs(x) < Num("1e-11") * sizes[i] * sizes[j] else x + 0 for j, x in enumerate(row)]
                for i, row in enumerate(rows)]
    finally:
        Num.precision = old
    return Matrix(rows) if n > 1 else rows[0][0]
