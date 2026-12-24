"""The normal, gamma, beta, t, chi-square, F, exponential, uniform, binomial and
Poisson distributions.

Each has a density (pdf), the probability of being at most x (cdf), and the
quantile, which undoes the cdf. The last two are for counts, so they have the
probability of exactly k (pmf) in place of a density. With upper=True, the cdf gives the probability
of being above x and the quantile undoes that. It keeps every digit when that
probability is tiny, where 1 - cdf would lose them.
"""

from ..core.arithmetic import _top
from ..core.integers import _binomial
from ..core.num import Num
from ..core.functions import exp, ln, sqrt
from ..core.precision import _special, _whole_number
from ..special.error_functions import erfc
from ..special.gamma_family import _beta_fraction, loggamma, lower_gamma, upper_gamma
from .drawn import _drawn

__all__ = ["normal_pdf", "normal_cdf", "normal_quantile", "gamma_pdf", "gamma_cdf",
           "gamma_quantile", "beta_pdf", "beta_cdf", "beta_quantile", "t_pdf", "t_cdf",
           "t_quantile", "chi_square_pdf", "chi_square_cdf", "chi_square_quantile", "f_pdf",
           "f_cdf", "f_quantile", "exponential_pdf", "exponential_cdf", "exponential_quantile",
           "uniform_pdf", "uniform_cdf", "uniform_quantile", "binomial_pmf", "binomial_cdf",
           "binomial_quantile", "poisson_pmf", "poisson_cdf", "poisson_quantile"]


# ---- checking and precision ----
def _real(x, what):
    x = Num(x)
    if not x.is_real():
        raise ValueError(f"{what} must be real")
    return x


def _positive(x, what):
    x = _real(x, what)
    if x <= 0:
        raise ValueError(f"{what} must be positive")
    return x


def _more_digits(*sizes):
    """Work with enough extra digits for exponents of these sizes: exp(x) loses
    as many digits as x has before its point. (_special puts the precision back.)"""
    Num.precision += sum(max(0, _top(x._re)) for x in sizes if x)


def _both_tails(p, upper):
    """(probability below, probability above), given one of them."""
    p = _real(p, "p")
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    return (1 - p, p) if upper else (p, 1 - p)


# ---------------------------------------------------------------------------
# Quantiles
#
# Newton's method on the logarithm of the smaller tail. In the variables used
# below that logarithm bends only one way, so Newton's method can't get lost:
# after the first step it closes in on the answer from one side.
# ---------------------------------------------------------------------------

def _newton(step, x):
    """Follow x -> x + step(x) until it settles, first with few digits."""
    full = Num.precision
    try:
        for digits in (min(full, 30), full):
            Num.precision = digits
            for _ in range(500):
                change = step(x)
                x = x + change
                if abs(change) <= Num(10) ** -(digits * 2 // 3) * max(abs(x), Num(1)):
                    break
            else:
                raise ArithmeticError("the quantile didn't settle")
        return x
    finally:
        Num.precision = full


def _gamma_solve(k, below, above):
    """x > 0 where the gamma distribution (scale 1) has these tails."""
    _more_digits(k, 1 / k)
    lower = below <= above
    tail, goal = (lower_gamma, below) if lower else (upper_gamma, above)
    log_goal, log_gamma = ln(goal), loggamma(k)

    def gap(x):
        """How far ln(tail) is from the goal, over its slope in ln x."""
        value = tail(k, x, regularized=True)
        slope = exp(k * ln(x) - x - log_gamma) / value
        return (log_goal - ln(value)) / (slope if lower else -slope)

    start = max(k, Num(1))
    if not lower and upper_gamma(k, start, regularized=True) >= goal:
        return _newton(lambda x: gap(x) * x, start)       # far out, ln(tail) is about -x
    return exp(_newton(lambda u: gap(exp(u)), ln(start)))


def _log_beta(a, b):
    return loggamma(a) + loggamma(b) - loggamma(a + b)


def _beta_below(a, b, x, y, log_beta):
    """The regularized incomplete beta function I_x(a, b), given y = 1 - x too,
    so that no digits are lost when either one is tiny."""
    front = exp(a * ln(x) + b * ln(y) - log_beta)
    if x < (a + 1) / (a + b + 2):
        return front * _beta_fraction(a, b, x) / a
    return 1 - front * _beta_fraction(b, a, y) / b


def _beta_solve(a, b, below, above):
    """ln(x / (1 - x)) where the beta distribution has these tails."""
    _more_digits(a, b, 1 / a, 1 / b)
    if below > above:                          # swap x and 1 - x
        return -_beta_solve(b, a, above, below)
    log_goal, log_beta = ln(below), _log_beta(a, b)

    def step(u):
        x, y = 1 / (1 + exp(-u)), 1 / (1 + exp(u))
        value = _beta_below(a, b, x, y, log_beta)
        return (log_goal - ln(value)) * value / exp(a * ln(x) + b * ln(y) - log_beta)

    return _newton(step, ln(a / b))


# ---- normal ----
def _standard(x, mean, sd):
    """(x - mean) / sd, with enough digits to square it."""
    x, mean, sd = _real(x, "x"), _real(mean, "mean"), _positive(sd, "sd")
    z = (x - mean) / sd
    _more_digits(z * z)
    return (x - mean) / sd


@_drawn
@_special
def normal_pdf(x, mean=0, sd=1):
    """The density of the normal distribution.

    Parameters
    ----------
    x : number
        Where to work it out.
    mean : number, optional
        The mean.
    sd : number, optional
        The standard deviation, above 0. It is the square root of the variance.

    Returns
    -------
    Num
        The height of the density at x.

    Raises
    ------
    ValueError
        If sd isn't positive.

    See Also
    --------
    normal_cdf : The chance of being at most x.
    normal_sample : Random numbers.

    Notes
    -----
    It is ``e**(-((x - mean)/sd)**2 / 2) / (sd sqrt(2 pi))``, the bell curve.

    Examples
    --------
    >>> normal_pdf(0)
    Num('0.39894228040143267793994605993438186847585863116493')
    >>> normal_pdf(110, 100, 15)
    Num('0.021296533701490147339332182562963326642181424229629')
    """
    z = _standard(x, mean, sd)
    return exp(-z * z / 2) / (Num(sd) * sqrt(2 * Num.pi()))


@_drawn
@_special
def normal_cdf(x, mean=0, sd=1, upper=False):
    """The chance that a variable with the normal distribution is at most x.

    Parameters
    ----------
    x : number
        The largest value to count.
    mean : number, optional
        The mean.
    sd : number, optional
        The standard deviation, above 0. It is the square root of the variance.
    upper : bool, optional
        If True, you get the chance of being above x instead. That keeps all its digits when it
        is tiny.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If sd isn't positive.

    See Also
    --------
    normal_quantile : The opposite.
    normal_pdf : The density.

    Examples
    --------
    >>> normal_cdf(1) - normal_cdf(-1)
    Num('0.6826894921370858971704650912640758449558259334532')
    >>> normal_cdf(40, upper=True)
    Num('3.6558935409150297037489858026882836650539446199774e-350')
    """
    z = _standard(x, mean, sd)
    return erfc((z if upper else -z) / sqrt(Num(2))) / 2


@_special
def normal_quantile(p, mean=0, sd=1, upper=False):
    """The x that the normal distribution stays below with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1 but not 0 or 1 itself.
    mean : number, optional
        The mean.
    sd : number, optional
        The standard deviation, above 0. It is the square root of the variance.
    upper : bool, optional
        If True, p is the chance of being above x.

    Returns
    -------
    Num
        The x with normal_cdf(x, ...) = p.

    Raises
    ------
    ValueError
        If p isn't between 0 and 1, or sd isn't positive.

    See Also
    --------
    normal_cdf : The opposite.

    Examples
    --------
    >>> normal_quantile(0.975)
    Num('1.9599639845400542355245944305205515279555500778695')
    """
    mean, sd = _real(mean, "mean"), _positive(sd, "sd")
    below, above = _both_tails(p, upper)
    if not below or not above:
        raise ValueError("normal_quantile needs 0 < p < 1")
    if below == above:
        return mean
    # z**2 / 2 has the gamma distribution with shape 1/2
    tail = min(below, above)
    z = sqrt(2 * _gamma_solve(Num("0.5"), 1 - 2 * tail, 2 * tail))
    return mean + sd * (z if above < below else -z)


# ---- gamma ----
@_drawn
@_special
def gamma_pdf(x, shape, scale=1):
    """The density of the gamma distribution.

    Parameters
    ----------
    x : number
        Where to work it out.
    shape : number
        The shape, above 0.
    scale : number, optional
        The scale, above 0. If you have a rate, it is 1/rate.

    Returns
    -------
    Num
        The height of the density at x.

    Raises
    ------
    ValueError
        If shape or scale isn't positive. It is also raised at x = 0 if shape is below 1, where
        the density is infinite.

    See Also
    --------
    gamma_cdf : The chance of being at most x.
    gamma_sample : Random numbers.

    Notes
    -----
    It is ``x**(shape - 1) e**(-x/scale) / (Gamma(shape) scale**shape)`` for x above 0, and 0 for x
    below 0. The mean is shape times scale.

    Examples
    --------
    >>> gamma_pdf(2, 3)
    Num('0.27067056647322538378799898994496880681526309181915')
    """
    x, k, scale = _real(x, "x"), _positive(shape, "shape"), _positive(scale, "scale")
    if x < 0 or not x and k > 1:
        return Num(0)
    if not x:
        if k < 1:
            raise ValueError("the gamma density is infinite at 0 when shape < 1")
        return 1 / scale
    _more_digits(k, x / scale)
    x = x / scale
    return exp((k - 1) * ln(x) - x - loggamma(k)) / scale


@_drawn
@_special
def gamma_cdf(x, shape, scale=1, upper=False):
    """The chance that a variable with the gamma distribution is at most x.

    Parameters
    ----------
    x : number
        The largest value to count.
    shape : number
        The shape, above 0.
    scale : number, optional
        The scale, above 0. If you have a rate, it is 1/rate.
    upper : bool, optional
        If True, you get the chance of being above x instead. That keeps all its digits when it
        is tiny.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If shape or scale isn't positive.

    See Also
    --------
    gamma_quantile : The opposite.
    gamma_pdf : The density.

    Examples
    --------
    >>> gamma_cdf(2, 3)
    Num('0.32332358381693654053000252513757798296184227045212')
    """
    x, k, scale = _real(x, "x"), _positive(shape, "shape"), _positive(scale, "scale")
    if x <= 0:
        return Num(1 if upper else 0)
    _more_digits(k, x / scale)
    return (upper_gamma if upper else lower_gamma)(k, x / scale, regularized=True)


@_special
def gamma_quantile(p, shape, scale=1, upper=False):
    """The x that the gamma distribution stays below with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1.
    shape : number
        The shape, above 0.
    scale : number, optional
        The scale, above 0. If you have a rate, it is 1/rate.
    upper : bool, optional
        If True, p is the chance of being above x.

    Returns
    -------
    Num
        The x with gamma_cdf(x, ...) = p.

    Raises
    ------
    ValueError
        If p is below 0 or above 1, or the answer is infinite, or shape or scale isn't positive.

    See Also
    --------
    gamma_cdf : The opposite.

    Examples
    --------
    >>> gamma_quantile(0.5, 3)
    Num('2.6740603137235603179134572645916949896227877950278')
    """
    k, scale = _positive(shape, "shape"), _positive(scale, "scale")
    below, above = _both_tails(p, upper)
    if not below:
        return Num(0)
    if not above:
        raise ValueError("gamma_quantile is infinite where nothing is left above")
    return scale * _gamma_solve(k, below, above)


# ---- beta ----
@_drawn
@_special
def beta_pdf(x, a, b):
    """The density of the beta distribution.

    Parameters
    ----------
    x : number
        Where to work it out.
    a, b : number
        The two shapes, above 0.

    Returns
    -------
    Num
        The height of the density at x.

    Raises
    ------
    ValueError
        If a or b isn't positive. It is also raised at an end where the density is infinite.

    See Also
    --------
    beta_cdf : The chance of being at most x.
    beta_sample : Random numbers.

    Notes
    -----
    It is ``x**(a - 1) (1 - x)**(b - 1) / B(a, b)`` for x from 0 to 1, and 0 for other x. The mean
    is a/(a + b).

    Examples
    --------
    >>> beta_pdf(0.5, 2, 3)
    Num('1.5')
    """
    x, a, b = _real(x, "x"), _positive(a, "a"), _positive(b, "b")
    if x < 0 or x > 1:
        return Num(0)
    for end, power, other in ((0, a, b), (1, b, a)):
        if x == end:
            if power < 1:
                raise ValueError(f"the beta density is infinite at {end} "
                                 f"when {'b' if end else 'a'} < 1")
            return other if power == 1 else Num(0)
    _more_digits(a, b)
    return exp((a - 1) * ln(x) + (b - 1) * ln(1 - x) - _log_beta(a, b))


@_drawn
@_special
def beta_cdf(x, a, b, upper=False):
    """The chance that a variable with the beta distribution is at most x.

    Parameters
    ----------
    x : number
        The largest value to count.
    a, b : number
        The two shapes, above 0.
    upper : bool, optional
        If True, you get the chance of being above x instead. That keeps all its digits when it
        is tiny.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If a or b isn't positive.

    See Also
    --------
    beta_quantile : The opposite.
    beta_pdf : The density.

    Examples
    --------
    >>> beta_cdf(0.5, 2, 3)
    Num('0.6875')
    """
    x, a, b = _real(x, "x"), _positive(a, "a"), _positive(b, "b")
    if x <= 0 or x >= 1:
        return Num(1 if (x >= 1) != bool(upper) else 0)
    _more_digits(a, b)
    if upper:
        return _beta_below(b, a, 1 - x, x, _log_beta(a, b))
    return _beta_below(a, b, x, 1 - x, _log_beta(a, b))


@_special
def beta_quantile(p, a, b, upper=False):
    """The x that the beta distribution stays below with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1.
    a, b : number
        The two shapes, above 0.
    upper : bool, optional
        If True, p is the chance of being above x.

    Returns
    -------
    Num
        The x with beta_cdf(x, ...) = p.

    Raises
    ------
    ValueError
        If p is below 0 or above 1, or a or b isn't positive.

    See Also
    --------
    beta_cdf : The opposite.

    Examples
    --------
    >>> beta_quantile(0.5, 2, 3)
    Num('0.3857275681323895482755027511573532671779041772407')
    """
    a, b = _positive(a, "a"), _positive(b, "b")
    below, above = _both_tails(p, upper)
    if not below or not above:
        return Num(1 if below else 0)
    return 1 / (1 + exp(-_beta_solve(a, b, below, above)))


# ---- Student's t ----
@_drawn
@_special
def t_pdf(x, df):
    """The density of Student's t distribution.

    Parameters
    ----------
    x : number
        Where to work it out.
    df : number
        The degrees of freedom. Any positive number.

    Returns
    -------
    Num
        The height of the density at x.

    Raises
    ------
    ValueError
        If df isn't positive.

    See Also
    --------
    t_cdf : The chance of being at most x.
    t_sample : Random numbers.

    Notes
    -----
    It looks like the normal distribution with heavier tails, and gets closer to it as df grows.

    Examples
    --------
    >>> t_pdf(1, 10)
    Num('0.23036198922913864710786926844885719462177197024718')
    """
    x, df = _real(x, "x"), _positive(df, "df")
    _more_digits(df)
    half = Num("0.5")
    return exp(-(df + 1) / 2 * ln(1 + x * x / df) - _log_beta(df / 2, half)) / sqrt(df)


@_drawn
@_special
def t_cdf(x, df, upper=False):
    """The chance that a variable with Student's t distribution is at most x.

    Parameters
    ----------
    x : number
        The largest value to count.
    df : number
        The degrees of freedom. Any positive number.
    upper : bool, optional
        If True, you get the chance of being above x instead. That keeps all its digits when it
        is tiny.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If df isn't positive.

    See Also
    --------
    t_quantile : The opposite.
    t_pdf : The density.

    Examples
    --------
    A two-sided p-value:

    >>> 2 * t_cdf(2.5, 10, upper=True)
    Num('0.031446844236608804249439706275906867879949939234862')
    """
    x, df = _real(x, "x"), _positive(df, "df")
    if not x:
        return Num("0.5")
    _more_digits(df)
    half, square = Num("0.5"), x * x
    whole = df + square
    log_beta = _log_beta(df / 2, half)
    if (x > 0) == bool(upper):                 # the smaller tail
        return _beta_below(df / 2, half, df / whole, square / whole, log_beta) / 2
    return half + _beta_below(half, df / 2, square / whole, df / whole, log_beta) / 2


@_special
def t_quantile(p, df, upper=False):
    """The x that Student's t distribution stays below with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1 but not 0 or 1 itself.
    df : number
        The degrees of freedom. Any positive number.
    upper : bool, optional
        If True, p is the chance of being above x.

    Returns
    -------
    Num
        The x with t_cdf(x, ...) = p.

    Raises
    ------
    ValueError
        If p isn't between 0 and 1, or df isn't positive.

    See Also
    --------
    t_cdf : The opposite.

    Examples
    --------
    >>> t_quantile(0.975, 10)
    Num('2.2281388519862747483954906632018067178560193664167')
    """
    df = _positive(df, "df")
    below, above = _both_tails(p, upper)
    if not below or not above:
        raise ValueError("t_quantile needs 0 < p < 1")
    if below == above:
        return Num(0)
    # df / (df + x**2) has the beta distribution with a = df/2, b = 1/2
    tail = min(below, above)
    u = _beta_solve(df / 2, Num("0.5"), 2 * tail, 1 - 2 * tail)
    x = sqrt(df) * exp(-u / 2)
    return x if above < below else -x


# ---- chi-square ----
@_drawn
@_special
def chi_square_pdf(x, df):
    """The density of the chi-square distribution.

    Parameters
    ----------
    x : number
        Where to work it out.
    df : number
        The degrees of freedom. Any positive number.

    Returns
    -------
    Num
        The height of the density at x.

    Raises
    ------
    ValueError
        If df isn't positive. It is also raised at x = 0 if df is below 2, where the density is
        infinite.

    See Also
    --------
    chi_square_cdf : The chance of being at most x.
    chi_square_sample : Random numbers.

    Notes
    -----
    The sum of the squares of df independent normal variables has this distribution. It is a gamma
    distribution with shape df/2 and scale 2.

    Examples
    --------
    >>> chi_square_pdf(3, 2)
    Num('0.11156508007421491446664023538200626067108581468054')
    """
    return gamma_pdf(x, _positive(df, "df") / 2, 2)


@_drawn
@_special
def chi_square_cdf(x, df, upper=False):
    """The chance that a variable with the chi-square distribution is at most x.

    Parameters
    ----------
    x : number
        The largest value to count.
    df : number
        The degrees of freedom. Any positive number.
    upper : bool, optional
        If True, you get the chance of being above x instead. That keeps all its digits when it
        is tiny.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If df isn't positive.

    See Also
    --------
    chi_square_quantile : The opposite.
    chi_square_pdf : The density.

    Examples
    --------
    >>> chi_square_cdf(3.84, 1, upper=True)
    Num('0.050043521248705098947663664162414410269172615337063')
    """
    return gamma_cdf(x, _positive(df, "df") / 2, 2, upper)


@_special
def chi_square_quantile(p, df, upper=False):
    """The x that the chi-square distribution stays below with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1.
    df : number
        The degrees of freedom. Any positive number.
    upper : bool, optional
        If True, p is the chance of being above x.

    Returns
    -------
    Num
        The x with chi_square_cdf(x, ...) = p.

    Raises
    ------
    ValueError
        If p is below 0 or above 1, or the answer is infinite, or df isn't positive.

    See Also
    --------
    chi_square_cdf : The opposite.

    Examples
    --------
    >>> chi_square_quantile(0.95, 1)
    Num('3.8414588206941259583613754373625968462133681420148')
    """
    return gamma_quantile(p, _positive(df, "df") / 2, 2, upper)


# ---- F ----
@_drawn
@_special
def f_pdf(x, df1, df2):
    """The density of the F distribution.

    Parameters
    ----------
    x : number
        Where to work it out.
    df1, df2 : number
        The degrees of freedom above and below the line. Any positive numbers.

    Returns
    -------
    Num
        The height of the density at x.

    Raises
    ------
    ValueError
        If df1 or df2 isn't positive. It is also raised at x = 0 if df1 is below 2, where the
        density is infinite.

    See Also
    --------
    f_cdf : The chance of being at most x.
    f_sample : Random numbers.

    Notes
    -----
    It is the distribution of a ratio of two estimates of the same variance.

    Examples
    --------
    >>> f_pdf(1, 3, 20)
    Num('0.4308535315946513298445414339245388357629776340383')
    """
    x, a, b = _real(x, "x"), _positive(df1, "df1") / 2, _positive(df2, "df2") / 2
    if x < 0 or not x and a > 1:
        return Num(0)
    if not x:
        if a < 1:
            raise ValueError("the F density is infinite at 0 when df1 < 2")
        return Num(1)
    _more_digits(a, b, x)
    ratio = a / b * x                          # x/(1-x) of a beta variable
    return exp(a * ln(ratio) - (a + b) * ln(1 + ratio) - _log_beta(a, b)) / x


@_drawn
@_special
def f_cdf(x, df1, df2, upper=False):
    """The chance that a variable with the F distribution is at most x.

    Parameters
    ----------
    x : number
        The largest value to count.
    df1, df2 : number
        The degrees of freedom above and below the line. Any positive numbers.
    upper : bool, optional
        If True, you get the chance of being above x instead. That keeps all its digits when it
        is tiny.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If df1 or df2 isn't positive.

    See Also
    --------
    f_quantile : The opposite.
    f_pdf : The density.

    Examples
    --------
    The p-value of F = 4:

    >>> f_cdf(4, 3, 20, upper=True)
    Num('0.022076999662362429188208110423954521654702309026547')
    """
    x, a, b = _real(x, "x"), _positive(df1, "df1") / 2, _positive(df2, "df2") / 2
    if x <= 0:
        return Num(1 if upper else 0)
    _more_digits(a, b)
    whole = a * x + b
    low, high = a * x / whole, b / whole
    if upper:
        return _beta_below(b, a, high, low, _log_beta(a, b))
    return _beta_below(a, b, low, high, _log_beta(a, b))


@_special
def f_quantile(p, df1, df2, upper=False):
    """The x that the F distribution stays below with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1.
    df1, df2 : number
        The degrees of freedom above and below the line. Any positive numbers.
    upper : bool, optional
        If True, p is the chance of being above x.

    Returns
    -------
    Num
        The x with f_cdf(x, ...) = p.

    Raises
    ------
    ValueError
        If p is below 0 or above 1, or the answer is infinite, or df1 or df2 isn't positive.

    See Also
    --------
    f_cdf : The opposite.

    Examples
    --------
    >>> f_quantile(0.95, 3, 20)
    Num('3.0983912121407800993316724445926578378389313389362')
    """
    a, b = _positive(df1, "df1") / 2, _positive(df2, "df2") / 2
    below, above = _both_tails(p, upper)
    if not below:
        return Num(0)
    if not above:
        raise ValueError("f_quantile is infinite where nothing is left above")
    return b / a * exp(_beta_solve(a, b, below, above))


# ---- exponential ----
@_drawn
@_special
def exponential_pdf(x, scale=1):
    """The density of the exponential distribution.

    Parameters
    ----------
    x : number
        Where to work it out.
    scale : number, optional
        The mean, above 0. If you have a rate, it is 1/rate.

    Returns
    -------
    Num
        The height of the density at x.

    Raises
    ------
    ValueError
        If scale isn't positive.

    See Also
    --------
    exponential_cdf : The chance of being at most x.
    exponential_sample : Random numbers.

    Notes
    -----
    It is ``e**(-x/scale) / scale`` for x of 0 or more. It is how long you wait for something that
    can happen at any time.

    Examples
    --------
    >>> exponential_pdf(1, 2)
    Num('0.30326532985631671180189976749559022672095906774359')
    """
    return gamma_pdf(x, 1, scale)


@_drawn
@_special
def exponential_cdf(x, scale=1, upper=False):
    """The chance that a variable with the exponential distribution is at most x.

    Parameters
    ----------
    x : number
        The largest value to count.
    scale : number, optional
        The mean, above 0. If you have a rate, it is 1/rate.
    upper : bool, optional
        If True, you get the chance of being above x instead. That keeps all its digits when it
        is tiny.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If scale isn't positive.

    See Also
    --------
    exponential_quantile : The opposite.
    exponential_pdf : The density.

    Examples
    --------
    >>> exponential_cdf(1, 2)
    Num('0.39346934028736657639620046500881954655808186451281')
    """
    return gamma_cdf(x, 1, scale, upper)


@_special
def exponential_quantile(p, scale=1, upper=False):
    """The x that the exponential distribution stays below with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1.
    scale : number, optional
        The mean, above 0. If you have a rate, it is 1/rate.
    upper : bool, optional
        If True, p is the chance of being above x.

    Returns
    -------
    Num
        The x with exponential_cdf(x, ...) = p.

    Raises
    ------
    ValueError
        If p is below 0 or above 1, or the answer is infinite, or scale isn't positive.

    See Also
    --------
    exponential_cdf : The opposite.

    Examples
    --------
    >>> exponential_quantile(0.5, 2)
    Num('1.3862943611198906188344642429163531361510002687205')
    """
    scale = _positive(scale, "scale")
    below, above = _both_tails(p, upper)
    if not above:
        raise ValueError("exponential_quantile is infinite where nothing is left above")
    if above > Num("0.5"):                     # ln loses digits close to 1
        _more_digits(1 / below if below else 1)
        above = 1 - below
    return -scale * ln(above)


# ---- uniform ----
def _ends(a, b):
    a, b = _real(a, "a"), _real(b, "b")
    if a >= b:
        raise ValueError("the uniform distribution from a to b needs a < b")
    return a, b


@_drawn
@_special
def uniform_pdf(x, a=0, b=1):
    """The density of the uniform distribution.

    Parameters
    ----------
    x : number
        Where to work it out.
    a, b : number, optional
        The ends, with a below b.

    Returns
    -------
    Num
        The height of the density at x.

    Raises
    ------
    ValueError
        If a isn't below b.

    See Also
    --------
    uniform_cdf : The chance of being at most x.
    uniform_sample : Random numbers.

    Notes
    -----
    It is 1/(b - a) between a and b, and 0 outside.

    Examples
    --------
    >>> uniform_pdf(1, 0, 4)
    Num('0.25')
    """
    x, (a, b) = _real(x, "x"), _ends(a, b)
    return 1 / (b - a) if a <= x <= b else Num(0)


@_drawn
@_special
def uniform_cdf(x, a=0, b=1, upper=False):
    """The chance that a variable with the uniform distribution is at most x.

    Parameters
    ----------
    x : number
        The largest value to count.
    a, b : number, optional
        The ends, with a below b.
    upper : bool, optional
        If True, you get the chance of being above x instead. That keeps all its digits when it
        is tiny.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If a isn't below b.

    See Also
    --------
    uniform_quantile : The opposite.
    uniform_pdf : The density.

    Examples
    --------
    >>> uniform_cdf(1, 0, 4)
    Num('0.25')
    """
    x, (a, b) = _real(x, "x"), _ends(a, b)
    x = min(max(x, a), b)
    return (b - x if upper else x - a) / (b - a)


@_special
def uniform_quantile(p, a=0, b=1, upper=False):
    """The x that the uniform distribution stays below with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1.
    a, b : number, optional
        The ends, with a below b.
    upper : bool, optional
        If True, p is the chance of being above x.

    Returns
    -------
    Num
        The x with uniform_cdf(x, ...) = p.

    Raises
    ------
    ValueError
        If p is below 0 or above 1, or a isn't below b.

    See Also
    --------
    uniform_cdf : The opposite.

    Examples
    --------
    >>> uniform_quantile(0.25, 0, 4)
    Num('1')
    """
    a, b = _ends(a, b)
    below, above = _both_tails(p, upper)
    return a + (b - a) * below


# ---------------------------------------------------------------------------
# Counts
#
# The chance of at most k is a value of the incomplete beta function (binomial)
# or incomplete gamma function (Poisson), so nothing is added up one by one.
# ---------------------------------------------------------------------------

def _count(k):
    """k rounded down to a whole number (-1 for anything negative)."""
    k = _real(k, "k")
    return int(k) if k >= 0 else -1


def _whole_quantile(cdf, p, upper, start, step, top=None):
    """The smallest whole number k >= 0 where cdf(k) is at least p, or, with
    upper=True, where at most p is left above k. It looks from start outwards,
    in steps that double."""
    slack = Num(10) ** (22 - Num.precision)    # p may be a rounded cdf(k)

    def enough(k):
        if top is not None and k >= top:
            return True
        return cdf(k, True) <= p * (1 + slack) if upper else cdf(k, False) >= p * (1 - slack)

    if enough(start):
        low, high = start - step, start
        while low >= 0 and enough(low):
            step *= 2
            low, high = low - step, low
        low = max(low, -1)
    else:
        low, high = start, start + step
        while not enough(high):
            step *= 2
            low, high = high, high + step
    while high - low > 1:                      # low isn't enough, high is
        middle = (low + high) // 2
        if enough(middle):
            high = middle
        else:
            low = middle
    return high if top is None else min(high, top)


# ---- binomial ----
def _trials(n, p):
    n, p = _whole_number(n, "n"), _real(p, "p")
    if n < 0:
        raise ValueError("n must be 0 or more")
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    return n, p


@_drawn
@_special
def binomial_pmf(k, n, p):
    """The chance of exactly k successes in n tries.

    Parameters
    ----------
    k : number
        How many successes.
    n : int
        How many tries, 0 or more.
    p : number
        The chance that a try succeeds, from 0 to 1.

    Returns
    -------
    Num
        The chance. It is 0 if k isn't a whole number from 0 to n.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more, or p isn't from 0 to 1.

    See Also
    --------
    binomial_cdf : At most k successes.
    binomial : The binomial coefficient.

    Notes
    -----
    It is ``C(n, k) p**k (1 - p)**(n - k)``.

    Examples
    --------
    >>> binomial_pmf(3, 10, 0.5)
    Num('0.1171875')
    """
    k, (n, p) = _real(k, "k"), _trials(n, p)
    if not k.is_integer() or not 0 <= k <= n:
        return Num(0)
    k = int(k)
    if not p or p == 1:
        return Num(1 if k == (n if p else 0) else 0)
    _more_digits(Num(n), 1 / p)
    q, few = 1 - p, min(k, n - k)
    if few <= 1000:
        ways = ln(Num(_binomial(n, few)))
    else:
        ways = -ln(Num(n + 1)) - _log_beta(Num(k + 1), Num(n - k + 1))
    return exp(ways + k * ln(p) + (n - k) * ln(q))


@_drawn
@_special
def binomial_cdf(k, n, p, upper=False):
    """The chance of at most k successes in n tries.

    Parameters
    ----------
    k : number
        The largest number of successes to count.
    n : int
        How many tries, 0 or more.
    p : number
        The chance that a try succeeds, from 0 to 1.
    upper : bool, optional
        If True, you get the chance of more than k instead.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more, or p isn't from 0 to 1.

    See Also
    --------
    binomial_quantile : The opposite.
    binomial_pmf : Exactly k successes.

    Examples
    --------
    >>> binomial_cdf(3, 10, 0.5)
    Num('0.171875')

    60 or more heads in 100 throws of a coin:

    >>> binomial_cdf(59, 100, 0.5, upper=True)
    Num('0.028443966820490395835182151563638523119210886038704')
    """
    k, (n, p) = _count(k), _trials(n, p)
    if k < 0 or k >= n or not p or p == 1:
        sure = k >= 0 and (k >= n or not p)    # that there are at most k
        return Num(1 if sure != bool(upper) else 0)
    _more_digits(Num(n), 1 / p)
    q, a, b = 1 - p, Num(n - k), Num(k + 1)
    if upper:
        return _beta_below(b, a, p, q, _log_beta(a, b))
    return _beta_below(a, b, q, p, _log_beta(a, b))


@_special
def binomial_quantile(p_value, n, p, upper=False):
    """The number of successes that you get at most, with chance p_value.

    Parameters
    ----------
    p_value : number
        The chance, from 0 to 1.
    n : int
        How many tries, 0 or more.
    p : number
        The chance that a try succeeds, from 0 to 1.
    upper : bool, optional
        If True, p_value is the chance of getting more.

    Returns
    -------
    int
        The smallest k where binomial_cdf(k, n, p) is p_value or more. If upper is True, the
        smallest k where the chance of more than k is p_value or less.

    Raises
    ------
    ValueError
        If p_value or p isn't from 0 to 1, or n isn't a whole number of 0 or more.

    See Also
    --------
    binomial_cdf : The opposite.

    Examples
    --------
    >>> binomial_quantile(0.975, 100, 0.5)
    60
    """
    n, p = _trials(n, p)
    below, above = _both_tails(p_value, upper)
    if not below or not p:
        return 0
    if not above:
        return n
    return _whole_quantile(lambda k, up: binomial_cdf(k, n, p, up), above if upper else below,
                           upper, int(n * p), int(sqrt(n * p * (1 - p))) + 1, n)


# ---- Poisson ----
@_drawn
@_special
def poisson_pmf(k, mean):
    """The chance of exactly k events when you know the mean.

    Parameters
    ----------
    k : number
        How many events.
    mean : number
        How many there are on average, above 0.

    Returns
    -------
    Num
        The chance. It is 0 if k isn't a whole number of 0 or more.

    Raises
    ------
    ValueError
        If mean isn't positive.

    See Also
    --------
    poisson_cdf : At most k events.
    exponential_pdf : The time between two events.

    Notes
    -----
    It is ``e**(-mean) mean**k / k!``. It fits events that happen on their own, such as calls that
    come in during an hour.

    Examples
    --------
    >>> poisson_pmf(0, 2)
    Num('0.13533528323661269189399949497248440340763154590958')
    >>> exp(-2)
    Num('0.13533528323661269189399949497248440340763154590958')
    """
    k, mean = _real(k, "k"), _positive(mean, "mean")
    if not k.is_integer() or k < 0:
        return Num(0)
    _more_digits(k, mean)
    return exp(k * ln(mean) - mean - loggamma(k + 1))


@_drawn
@_special
def poisson_cdf(k, mean, upper=False):
    """The chance of at most k events when you know the mean.

    Parameters
    ----------
    k : number
        The largest number of events to count.
    mean : number
        How many there are on average, above 0.
    upper : bool, optional
        If True, you get the chance of more than k instead.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If mean isn't positive.

    See Also
    --------
    poisson_quantile : The opposite.
    poisson_pmf : Exactly k events.

    Examples
    --------
    >>> poisson_cdf(1, 2)
    Num('0.40600584970983807568199848491745321022289463772873')
    >>> poisson_cdf(1, 2, upper=True)
    Num('0.59399415029016192431800151508254678977710536227127')
    """
    k, mean = _count(k), _positive(mean, "mean")
    if k < 0:
        return Num(1 if upper else 0)
    _more_digits(Num(k), mean)
    return (lower_gamma if upper else upper_gamma)(Num(k + 1), mean, regularized=True)


@_special
def poisson_quantile(p, mean, upper=False):
    """The number of events that you get at most, with chance p.

    Parameters
    ----------
    p : number
        The chance, from 0 to 1.
    mean : number
        How many events there are on average, above 0.
    upper : bool, optional
        If True, p is the chance of getting more.

    Returns
    -------
    int
        The smallest k where poisson_cdf(k, mean) is p or more. If upper is True, the smallest k
        where the chance of more than k is p or less.

    Raises
    ------
    ValueError
        If p isn't from 0 to 1, the answer is infinite, or mean isn't positive.

    See Also
    --------
    poisson_cdf : The opposite.

    Examples
    --------
    >>> poisson_quantile(0.95, 2)
    5
    """
    mean = _positive(mean, "mean")
    below, above = _both_tails(p, upper)
    if not below:
        return 0
    if not above:
        raise ValueError("poisson_quantile is infinite where nothing is left above")
    return _whole_quantile(lambda k, up: poisson_cdf(k, mean, up), above if upper else below,
                           upper, int(mean), int(sqrt(mean)) + 1)
