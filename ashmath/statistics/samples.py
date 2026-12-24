"""Random numbers from each distribution, and random picks from a list."""

from os import urandom

from ..core.num import Num
from ..core.functions import exp, ln, sqrt
from ..core.precision import _whole_number
from .distributions import _ends, _more_digits, _positive, _real, _trials

__all__ = ["set_seed", "random_sample", "normal_sample", "gamma_sample", "beta_sample",
           "t_sample", "chi_square_sample", "f_sample", "exponential_sample", "uniform_sample",
           "binomial_sample", "poisson_sample"]


# ---------------------------------------------------------------------------
# Random bits
#
# This is the generator PCG64 (XSL RR 128/64) by M. O'Neill: a 128-bit number
# is multiplied and added to over and over, and each time its two halves are
# mixed into 64 random bits. It is fine for statistics, but not for secrets.
# ---------------------------------------------------------------------------

_64, _128 = 2 ** 64 - 1, 2 ** 128 - 1
_MULTIPLIER = 0x2360ED051FC65DA44385DF649FCCF645
_STEP = 0x5851F42D4C957F2D14057B7EF767814F


class _Generator:
    def __init__(self, seed):
        self.state = 0
        self.bits()
        while True:                            # seeds of any size count in full
            self.state = (self.state + seed) & _128
            self.bits()
            seed >>= 128
            if not seed:
                break

    def bits(self):
        """The next 64 random bits."""
        s = self.state = (self.state * _MULTIPLIER + _STEP) & _128
        mixed, turn = (s >> 64) ^ (s & _64), s >> 122
        return (mixed >> turn | mixed << (64 - turn)) & _64

    def below(self, n):
        """A random whole number from 0 to n - 1, all equally likely."""
        size = (n - 1).bit_length()
        while True:
            x = 0
            for _ in range((size + 63) // 64):
                x = x << 64 | self.bits()
            x >>= -size % 64
            if x < n:
                return x


_generator = [_Generator(int.from_bytes(urandom(16), "little"))]


def set_seed(seed):
    """Start the random numbers from a fixed place, so you get the same ones each time.

    Parameters
    ----------
    seed : int
        Any whole number of 0 or more. Every seed gives other numbers.

    Returns
    -------
    None
        Nothing. It changes what the sample functions give next.

    Raises
    ------
    ValueError
        If seed isn't a whole number of 0 or more.

    See Also
    --------
    random_sample, normal_sample, uniform_sample : Make random numbers.

    Notes
    -----
    Without it you get other numbers each time you start Python. The numbers come from the generator
    PCG64. That is good for statistics, but don't use it for passwords.

    Examples
    --------
    >>> set_seed(1)
    >>> uniform_sample(2)
    [Num('0.48865584901724372676292612143428256504465664553123'), Num('0.5650827136416502943739636726788589807975863946314')]
    >>> set_seed(1)
    >>> uniform_sample(2)
    [Num('0.48865584901724372676292612143428256504465664553123'), Num('0.5650827136416502943739636726788589807975863946314')]
    """
    seed = _whole_number(seed, "set_seed")
    if seed < 0:
        raise ValueError("set_seed needs a whole number, 0 or more")
    _generator[0] = _Generator(seed)


def _size(count):
    count = _whole_number(count, "count")
    if count < 0:
        raise ValueError("count must be 0 or more")
    return count


def _draw(count, one, *sizes):
    """count random numbers, each made by one() with some extra digits."""
    count, old = _size(count), Num.precision
    Num.precision = old + 10
    try:
        _more_digits(*sizes)
        drawn = [one() for _ in range(count)]
    finally:
        Num.precision = old
    return [x + 0 for x in drawn]


# ---- one at a time ----
#
# These give the exact distributions, not approximations to them, apart from
# rounding to the digits in use.

def _uniform():
    """Between 0 and 1, ends not included."""
    whole = 10 ** Num.precision
    return Num(_generator[0].below(whole - 1) + 1) / whole


def _exponential():
    return -ln(_uniform())


def _normal():
    """Marsaglia's polar method: a random point in a circle."""
    while True:
        x, y = 2 * _uniform() - 1, 2 * _uniform() - 1
        s = x * x + y * y
        if 0 < s < 1:
            return x * sqrt(-2 * ln(s) / s)


def _gamma(k):
    """Marsaglia and Tsang's method: a power of a normal variable, sometimes
    refused so that the rest come out right."""
    if k < 1:
        return _gamma(k + 1) * exp(ln(_uniform()) / k)
    d = k - Num(1) / 3
    c = 1 / (3 * sqrt(d))
    while True:
        x = _normal()
        v = 1 + c * x
        if v > 0:
            v = v * v * v
            if ln(_uniform()) < x * x / 2 + d * (1 - v + ln(v)):
                return d * v


def _beta(a, b):
    x, y = _gamma(a), _gamma(b)
    return x / (x + y)


def _binomial(n, p):
    """The middle one of n uniform numbers in order has a beta distribution. That
    says how many are on one side of p, at least, and leaves half as many to do."""
    k = 0
    while n > 30:
        a = n // 2 + 1
        x = _beta(Num(a), Num(n + 1 - a))
        if x >= p:
            n, p = a - 1, p / x
        else:
            k, n, p = k + a, n - a, (p - x) / (1 - x)
    return k + sum(_uniform() < p for _ in range(n))


def _poisson(mean):
    """Counts events one by one. If there are many, it first jumps to the time of
    event number m, which has a gamma distribution."""
    k = 0
    while mean > 20:
        m = int(mean * 7 / 8)
        time = _gamma(Num(m))
        if time > mean:                        # the m - 1 before it are spread evenly
            return k + _binomial(m - 1, mean / time)
        k, mean = k + m, mean - time
    time = _exponential()
    while time < mean:
        k += 1
        time += _exponential()
    return k


# ---- for you ----
def random_sample(data, count, repeat=False):
    """Pick random things from a list.

    Parameters
    ----------
    data : list
        What to pick from. It can hold anything.
    count : int
        How many to pick.
    repeat : bool, optional
        If True, the same thing can be picked again.

    Returns
    -------
    list
        What was picked, in random order.

    Raises
    ------
    ValueError
        If count is negative, or more than there are and repeat is False.

    See Also
    --------
    uniform_sample : Random numbers.
    set_seed : Gives the same picks every time.

    Examples
    --------
    >>> set_seed(1)
    >>> random_sample(range(1, 50), 6)
    [49, 7, 22, 18, 12, 28]
    >>> random_sample(["heads", "tails"], 5, repeat=True)
    ['heads', 'heads', 'tails', 'heads', 'heads']

    To shuffle a list, pick all of it:

    >>> random_sample([1, 2, 3, 4, 5], 5)
    [5, 2, 1, 3, 4]
    """
    data, count, below = list(data), _size(count), _generator[0].below
    if repeat:
        if count and not data:
            raise ValueError("there is nothing to pick from")
        return [data[below(len(data))] for _ in range(count)]
    if count > len(data):
        raise ValueError(f"can't pick {count} from {len(data)} without repeat=True")
    for i in range(count):
        j = i + below(len(data) - i)
        data[i], data[j] = data[j], data[i]
    return data[:count]


def normal_sample(count, mean=0, sd=1):
    """Random numbers from the normal distribution.

    Parameters
    ----------
    count : int
        How many you want.
    mean : number, optional
        The mean.
    sd : number, optional
        The standard deviation, above 0. It is the square root of the variance.

    Returns
    -------
    list of Num
        The numbers.

    Raises
    ------
    ValueError
        If count is negative, or sd isn't positive.

    See Also
    --------
    normal_pdf : The density.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> normal_sample(3, 100, 15)
    [Num('92.67121287254676751659236809892024201855261394684'), Num('116.06471055385090218747732173876659548879556878874'), Num('95.489479207180099359837160449592213932488171665454')]
    """
    mean, sd = _real(mean, "mean"), _positive(sd, "sd")
    return _draw(count, lambda: mean + sd * _normal())


def gamma_sample(count, shape, scale=1):
    """Random numbers from the gamma distribution.

    Parameters
    ----------
    count : int
        How many you want.
    shape : number
        The shape, above 0.
    scale : number, optional
        The scale, above 0. If you have a rate, it is 1/rate.

    Returns
    -------
    list of Num
        The numbers.

    Raises
    ------
    ValueError
        If count is negative, or shape or scale isn't positive.

    See Also
    --------
    gamma_pdf : The density.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> gamma_sample(3, 2)
    [Num('1.1121310656697096376996469770290435470898159648976'), Num('0.27394385254635485723612011121873178749221154908477'), Num('0.75390704117392839619869414438383891654998208075852')]
    """
    k, scale = _positive(shape, "shape"), _positive(scale, "scale")
    return _draw(count, lambda: scale * _gamma(k), k)


def beta_sample(count, a, b):
    """Random numbers from the beta distribution.

    Parameters
    ----------
    count : int
        How many you want.
    a, b : number
        The two shapes, above 0.

    Returns
    -------
    list of Num
        The numbers.

    Raises
    ------
    ValueError
        If count is negative, or a or b isn't positive.

    See Also
    --------
    beta_pdf : The density.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> beta_sample(3, 2, 3)
    [Num('0.61127524299798981746291121170410780268728884250289'), Num('0.25036872406344693928114875808573152522342073181377'), Num('0.19269067830115665926251249028709194797600155433407')]
    """
    a, b = _positive(a, "a"), _positive(b, "b")
    return _draw(count, lambda: _beta(a, b), a, b)


def t_sample(count, df):
    """Random numbers from Student's t distribution.

    Parameters
    ----------
    count : int
        How many you want.
    df : number
        The degrees of freedom. Any positive number.

    Returns
    -------
    list of Num
        The numbers.

    Raises
    ------
    ValueError
        If count is negative, or df isn't positive.

    See Also
    --------
    t_pdf : The density.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> t_sample(3, 10)
    [Num('-0.40205964823820561799488128501901905915709692126851'), Num('-0.95077955033714250808837442212366204436683840485345'), Num('-0.91495580104906748244731052670226806882875495270294')]
    """
    half = _positive(df, "df") / 2
    return _draw(count, lambda: _normal() * sqrt(half / _gamma(half)), half)


def chi_square_sample(count, df):
    """Random numbers from the chi-square distribution.

    Parameters
    ----------
    count : int
        How many you want.
    df : number
        The degrees of freedom. Any positive number.

    Returns
    -------
    list of Num
        The numbers.

    Raises
    ------
    ValueError
        If count is negative, or df isn't positive.

    See Also
    --------
    chi_square_pdf : The density.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> chi_square_sample(3, 5)
    [Num('3.0482503336776181158425739462750014852235143747974'), Num('0.95188268163129073933824407628897640478038447741839'), Num('2.1872407045626471222922238327193744524165868364629')]
    """
    return gamma_sample(count, _positive(df, "df") / 2, 2)


def f_sample(count, df1, df2):
    """Random numbers from the F distribution.

    Parameters
    ----------
    count : int
        How many you want.
    df1, df2 : number
        The degrees of freedom above and below the line. Any positive numbers.

    Returns
    -------
    list of Num
        The numbers.

    Raises
    ------
    ValueError
        If count is negative, or df1 or df2 isn't positive.

    See Also
    --------
    f_pdf : The density.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> f_sample(3, 3, 20)
    [Num('0.023447692449604080894814780950326164864487008250115'), Num('0.31786315371077847415686154851508449143592774555467'), Num('0.090341309391347193838351650849926372466332033732347')]
    """
    a, b = _positive(df1, "df1") / 2, _positive(df2, "df2") / 2
    return _draw(count, lambda: b * _gamma(a) / (a * _gamma(b)), a, b)


def exponential_sample(count, scale=1):
    """Random numbers from the exponential distribution.

    Parameters
    ----------
    count : int
        How many you want.
    scale : number, optional
        The mean, above 0. If you have a rate, it is 1/rate.

    Returns
    -------
    list of Num
        The numbers.

    Raises
    ------
    ValueError
        If count is negative, or scale isn't positive.

    See Also
    --------
    exponential_pdf : The density.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> exponential_sample(3, 2)
    [Num('1.4321936450423350201448006898498361143942882889536'), Num('1.1415663254491791699340648800481757016993469606005'), Num('0.85663963685450904059362863475585604554716436044188')]
    """
    scale = _positive(scale, "scale")
    return _draw(count, lambda: scale * _exponential())


def uniform_sample(count, a=0, b=1):
    """Random numbers from the uniform distribution.

    Parameters
    ----------
    count : int
        How many you want.
    a, b : number, optional
        The ends, with a below b.

    Returns
    -------
    list of Num
        The numbers.

    Raises
    ------
    ValueError
        If count is negative, or a isn't below b.

    See Also
    --------
    uniform_pdf : The density.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> uniform_sample(3, 0, 10)
    [Num('4.8865584901724372676292612143428256504465664553123'), Num('5.650827136416502943739636726788589807975863946314'), Num('6.516029868285138390519175616041230291680755494081')]
    """
    a, b = _ends(a, b)
    return _draw(count, lambda: a + (b - a) * _uniform())


def binomial_sample(count, n, p):
    """Random numbers of successes in n tries.

    Parameters
    ----------
    count : int
        How many numbers you want.
    n : int
        How many tries for each, 0 or more.
    p : number
        The chance that a try succeeds, from 0 to 1.

    Returns
    -------
    list of int
        The numbers, each from 0 to n.

    Raises
    ------
    ValueError
        If count or n is negative, or p isn't from 0 to 1.

    See Also
    --------
    binomial_pmf : The chance of each number.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> binomial_sample(5, 10, 0.5)
    [6, 4, 4, 6, 6]
    """
    n, p = _trials(n, p)
    return _draw(count, lambda: _binomial(n, p), Num(n))


def poisson_sample(count, mean):
    """Random numbers of events when you know the mean.

    Parameters
    ----------
    count : int
        How many numbers you want.
    mean : number
        How many events there are on average, above 0.

    Returns
    -------
    list of int
        The numbers.

    Raises
    ------
    ValueError
        If count is negative or mean isn't positive.

    See Also
    --------
    poisson_pmf : The chance of each number.
    set_seed : Gives the same numbers every time.

    Examples
    --------
    >>> set_seed(1)
    >>> poisson_sample(5, 4)
    [5, 5, 5, 2, 5]
    """
    mean = _positive(mean, "mean")
    return _draw(count, lambda: _poisson(mean), mean)
