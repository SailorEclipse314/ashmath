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
    """Start the random numbers from a fixed place, so that you get the same ones
    every time. seed is any whole number, 0 or more.

        set_seed(1)
        normal_sample(3)        # the same three numbers after each set_seed(1)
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
    """count random picks from a list, in random order. Each thing is picked at
    most once, unless repeat=True.

        random_sample(range(1, 50), 6)          # lottery numbers
        random_sample(cards, len(cards))        # shuffled
        random_sample(["heads", "tails"], 10, repeat=True)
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
    """A list of random numbers from the normal distribution.

        normal_sample(5, 100, 15)
    """
    mean, sd = _real(mean, "mean"), _positive(sd, "sd")
    return _draw(count, lambda: mean + sd * _normal())


def gamma_sample(count, shape, scale=1):
    """A list of random numbers from the gamma distribution (see gamma_pdf)."""
    k, scale = _positive(shape, "shape"), _positive(scale, "scale")
    return _draw(count, lambda: scale * _gamma(k), k)


def beta_sample(count, a, b):
    """A list of random numbers from the beta distribution."""
    a, b = _positive(a, "a"), _positive(b, "b")
    return _draw(count, lambda: _beta(a, b), a, b)


def t_sample(count, df):
    """A list of random numbers from Student's t distribution."""
    half = _positive(df, "df") / 2
    return _draw(count, lambda: _normal() * sqrt(half / _gamma(half)), half)


def chi_square_sample(count, df):
    """A list of random numbers from the chi-square distribution."""
    return gamma_sample(count, _positive(df, "df") / 2, 2)


def f_sample(count, df1, df2):
    """A list of random numbers from the F distribution."""
    a, b = _positive(df1, "df1") / 2, _positive(df2, "df2") / 2
    return _draw(count, lambda: b * _gamma(a) / (a * _gamma(b)), a, b)


def exponential_sample(count, scale=1):
    """A list of random numbers from the exponential distribution with mean scale."""
    scale = _positive(scale, "scale")
    return _draw(count, lambda: scale * _exponential())


def uniform_sample(count, a=0, b=1):
    """A list of random numbers between a and b, all equally likely."""
    a, b = _ends(a, b)
    return _draw(count, lambda: a + (b - a) * _uniform())


def binomial_sample(count, n, p):
    """A list of random whole numbers: each is how many of n tries succeed, when
    one succeeds with probability p."""
    n, p = _trials(n, p)
    return _draw(count, lambda: _binomial(n, p), Num(n))


def poisson_sample(count, mean):
    """A list of random whole numbers: each is a number of events, when there are
    `mean` on average."""
    mean = _positive(mean, "mean")
    return _draw(count, lambda: _poisson(mean), mean)
