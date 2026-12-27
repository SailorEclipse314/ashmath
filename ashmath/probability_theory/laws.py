"""What is known about each distribution: chances, moments and how it changes. RandomVariable is built on these.

A law has low and high, the ends of where it lives (None: no end), pdf(x) with the density or the chance of x,
cdf(x, upper), quantile(p, upper) and draw(n). power(r) is the mean of x**r. tilt(a) gives the mean of e**(a x),
and the law whose density has that factor, so that the mean of x**r e**(a x) is their product.
"""

from ..core.functions import atan, exp, ln, sqrt, tan
from ..core.num import Num
from ..core.precision import _special
from ..special.gamma_family import loggamma
from ..statistics import distributions as D, samples as S
from .integrating import _integrated, _where

__all__ = []

HALF = Num("0.5")


def _infinite(what="mean"):
    raise ArithmeticError(f"this {what} is infinite, or there is none")


def _whole(r):
    return r.is_integer() and r >= 0


def _second_kind(n):
    """Stirling's numbers S(n, 0), ..., S(n, n), which turn factorial moments into ordinary ones."""
    row = [1]
    for k in range(1, n + 1):
        row = [0] + [row[j - 1] + (j * row[j] if j < k else 0) for j in range(1, k + 1)]
    return row


class _Law:
    lattice = table = False       # on whole numbers only; finitely many values
    low = high = None
    exact = True                  # are pdf and cdf right to all digits?

    def __repr__(self):
        return f"{self.name}({', '.join(_short(p) for p in self.parameters)})"

    def power(self, r):
        return None               # not known: add it up

    def tilt(self, a):
        return None

    def affine(self, a, b):
        """The law of a x + b if it has a name, else None."""
        return None

    # The formulas of e**(t x) and z**x, for symbols too
    mgf = pgf = None
    edge = None                   # the first t above 0 where the mean of e**(t x) is infinite

    def middle(self):
        """Some place where it lives."""
        return self.quantile(HALF)

    def marks(self):
        """Places that show how wide it is."""
        if not hasattr(self, "_marks"):
            self._marks = _marked(self.quantile)
        return self._marks

    def mass(self, a, b):
        """The chance to be above a and at most b, which keeps the digits of small ones. None: no end."""
        if a is None:
            return Num(1) if b is None else self.cdf(b)
        if b is None:
            return self.cdf(a, True)
        if not hasattr(self, "_half"):
            self._half = self.quantile(HALF)
        if a >= self._half:
            return self.cdf(a, True) - self.cdf(b, True)
        return self.cdf(b) - self.cdf(a)


def _marked(quantile):
    """The marks of a law. If it has a long tail, there are more of them on the way out."""
    a, b, middle, c, d = [quantile(Num(p), up) for p, up in (
        ("1e-9", False), ("0.02", False), ("0.5", False), ("0.02", True), ("1e-9", True))]
    marks = {a, b, middle, c, d}
    for near, far in ((b, a), (c, d)):
        near, far = near - middle, far - middle
        while near and far / near > 200:
            near = near * 20
            marks.add(middle + near)
    return sorted(marks)


def _short(p):
    p = Num(p)
    return str(p) if len(str(p)) <= 12 else f"{float(p):.6g}"


# ---------------------------------------------------------------------------
# With a density
# ---------------------------------------------------------------------------

class Normal(_Law):
    name = "normal"

    def __init__(self, mean, sd):
        self.mean, self.sd = self.parameters = D._real(mean, "mean"), D._positive(sd, "sd")

    def pdf(self, x):
        return D.normal_pdf(x, self.mean, self.sd)

    def cdf(self, x, upper=False):
        return D.normal_cdf(x, self.mean, self.sd, upper)

    def quantile(self, p, upper=False):
        return D.normal_quantile(p, self.mean, self.sd, upper)

    def draw(self, n):
        return S.normal_sample(n, self.mean, self.sd)

    def power(self, r):
        if not _whole(r):
            return None
        before, now = Num(0), Num(1)
        for k in range(int(r)):
            before, now = now, self.mean * now + k * self.sd ** 2 * before
        return now

    def tilt(self, a):
        return self.mgf(a), Normal(self.mean + a * self.sd ** 2, self.sd)

    def affine(self, a, b):
        return Normal(a * self.mean + b, abs(a) * self.sd)

    def mgf(self, t):
        return exp(self.mean * t + self.sd ** 2 * t ** 2 / 2)


class Gamma(_Law):
    low = Num(0)

    def __init__(self, shape, scale, name="gamma"):
        self.shape, self.scale = D._positive(shape, "shape"), D._positive(scale, "scale")
        self.name = "exponential" if self.shape == 1 else name
        self.parameters = {"gamma": (self.shape, self.scale), "exponential": (self.scale,),
                           "chi_square": (2 * self.shape,)}[self.name]
        self.edge = 1 / self.scale

    def pdf(self, x):
        if self.shape == 1:                         # quicker
            return exp(-x / self.scale) / self.scale if x >= 0 else Num(0)
        return D.gamma_pdf(x, self.shape, self.scale)

    def cdf(self, x, upper=False):
        return D.gamma_cdf(x, self.shape, self.scale, upper)

    def quantile(self, p, upper=False):
        if self.shape == 1:
            return D.exponential_quantile(p, self.scale, upper)
        return D.gamma_quantile(p, self.shape, self.scale, upper)

    def draw(self, n):
        return S.gamma_sample(n, self.shape, self.scale)

    def power(self, r):
        if self.shape + r <= 0:
            _infinite()
        if _whole(r):
            value = Num(1)
            for k in range(int(r)):
                value *= self.shape + k
            return value * self.scale ** r
        return exp(loggamma(self.shape + r) - loggamma(self.shape)) * self.scale ** r

    def tilt(self, a):
        if a * self.scale >= 1:
            _infinite()
        return self.mgf(a), Gamma(self.shape, self.scale / (1 - a * self.scale))

    def affine(self, a, b):
        return Gamma(self.shape, a * self.scale) if a > 0 and not b else None

    def mgf(self, t):
        return 1 / (1 - self.scale * t) ** self.shape


class Beta(_Law):
    name, low, high = "beta", Num(0), Num(1)

    def __init__(self, a, b):
        self.a, self.b = self.parameters = D._positive(a, "a"), D._positive(b, "b")

    def pdf(self, x):
        return D.beta_pdf(x, self.a, self.b)

    def cdf(self, x, upper=False):
        return D.beta_cdf(x, self.a, self.b, upper)

    def quantile(self, p, upper=False):
        return D.beta_quantile(p, self.a, self.b, upper)

    def draw(self, n):
        return S.beta_sample(n, self.a, self.b)

    def power(self, r):
        if self.a + r <= 0:
            _infinite()
        if _whole(r):
            value = Num(1)
            for k in range(int(r)):
                value *= (self.a + k) / (self.a + self.b + k)
            return value
        return exp(D._log_beta(self.a + r, self.b) - D._log_beta(self.a, self.b))

    def affine(self, a, b):
        return Beta(self.b, self.a) if a == -1 and b == 1 else None


class T(_Law):
    name = "t"

    def __init__(self, df):
        self.df, = self.parameters = (D._positive(df, "df"),)

    def pdf(self, x):
        return D.t_pdf(x, self.df)

    def cdf(self, x, upper=False):
        return D.t_cdf(x, self.df, upper)

    def quantile(self, p, upper=False):
        return D.t_quantile(p, self.df, upper)

    def draw(self, n):
        return S.t_sample(n, self.df)

    def power(self, r):
        if not _whole(r):
            return None
        if r >= self.df:
            _infinite()
        if int(r) % 2:
            return Num(0)
        value = Num(1)                          # the next even one is this times (k + 1) df / (df - k - 2)
        for k in range(0, int(r), 2):
            value *= (k + 1) * self.df / (self.df - k - 2)
        return value

    def tilt(self, a):
        _infinite()

    def affine(self, a, b):
        return self if a == -1 and not b else None


class F(_Law):
    name, low = "f", Num(0)

    def __init__(self, df1, df2):
        self.df1, self.df2 = self.parameters = D._positive(df1, "df1"), D._positive(df2, "df2")

    def pdf(self, x):
        return D.f_pdf(x, self.df1, self.df2)

    def cdf(self, x, upper=False):
        return D.f_cdf(x, self.df1, self.df2, upper)

    def quantile(self, p, upper=False):
        return D.f_quantile(p, self.df1, self.df2, upper)

    def draw(self, n):
        return S.f_sample(n, self.df1, self.df2)

    def power(self, r):
        a, b = self.df1 / 2, self.df2 / 2
        if a + r <= 0 or b - r <= 0:
            _infinite()
        if _whole(r):
            value = Num(1)
            for k in range(int(r)):
                value *= (a + k) / (b - k - 1)
            return value * (b / a) ** r
        return exp(loggamma(a + r) + loggamma(b - r) - loggamma(a) - loggamma(b)) * (b / a) ** r

    def tilt(self, a):
        return None if a <= 0 else _infinite()


class Uniform(_Law):
    name = "uniform"

    def __init__(self, a, b):
        self.low, self.high = self.parameters = D._ends(a, b)

    def pdf(self, x):
        return 1 / (self.high - self.low) if self.low <= x <= self.high else Num(0)

    def cdf(self, x, upper=False):
        return D.uniform_cdf(x, self.low, self.high, upper)

    def quantile(self, p, upper=False):
        return D.uniform_quantile(p, self.low, self.high, upper)

    def marks(self):
        return []

    def draw(self, n):
        return S.uniform_sample(n, self.low, self.high)

    def power(self, r):
        if not _whole(r):
            if self.low < 0 or not self.low and r <= -1:
                return None if self.low < 0 else _infinite()
            if r == -1:
                return ln(self.high / self.low) / (self.high - self.low)
        return (self.high ** (r + 1) - self.low ** (r + 1)) / ((r + 1) * (self.high - self.low))

    def affine(self, a, b):
        return Uniform(*sorted((a * self.low + b, a * self.high + b)))

    def mgf(self, t):
        return (exp(self.high * t) - exp(self.low * t)) / ((self.high - self.low) * t)


class Cauchy(_Law):
    name = "cauchy"

    def __init__(self, middle, scale):
        self.center, self.scale = self.parameters = D._real(middle, "middle"), D._positive(scale, "scale")

    def pdf(self, x):
        return self.scale / (Num.pi() * (self.scale ** 2 + (x - self.center) ** 2))

    def cdf(self, x, upper=False):
        z = (x - self.center) / self.scale * (-1 if upper else 1)
        return atan(-1 / z) / Num.pi() if z < -1 else HALF + atan(z) / Num.pi()

    def quantile(self, p, upper=False):
        below, above = D._both_tails(p, upper)
        if not below or not above:
            raise ValueError("this quantile is infinite")
        small = min(below, above)
        z = 0 if below == above else 1 / tan(Num.pi() * small)
        return self.center + self.scale * (z if above < below else -z)

    def draw(self, n):
        return [self.center + self.scale * tan(Num.pi() * (u - HALF)) for u in S.uniform_sample(n)]

    def power(self, r):
        return Num(1) if not r else _infinite()

    def tilt(self, a):
        _infinite()

    def affine(self, a, b):
        return Cauchy(a * self.center + b, abs(a) * self.scale)


class UniformSum(_Law):
    """The sum of independent uniform variables, whose density is made of polynomials."""

    name = "sum of uniforms"
    parameters = ()

    def __init__(self, ends):
        self.ends = ends
        self.low, self.high = sum((a for a, _ in ends), Num(0)), sum((b for _, b in ends), Num(0))
        corners = {Num(0): 1}                       # inclusion and exclusion over the corners of the box
        for a, b in ends:
            for at, count in list(corners.items()):
                corners[at + b - a] = corners.get(at + b - a, 0) - count
        self.corners = sorted((at, c) for at, c in corners.items() if c)
        self.volume = Num(1)
        for a, b in ends:
            self.volume *= b - a

    def __repr__(self):
        return " + ".join(f"uniform({_short(a)}, {_short(b)})" for a, b in self.ends)

    @staticmethod
    def _falling(n):
        value = 1
        for k in range(2, n + 1):
            value *= k
        return value

    def _sum(self, x, n):
        old, Num.precision = Num.precision, Num.precision + 5 * len(self.ends)
        try:
            return sum((c * (x - at) ** n for at, c in self.corners if at < x), Num(0)) / self._falling(n) / self.volume
        finally:
            Num.precision = old

    def pdf(self, x):
        x = min(x - self.low, self.high - x)        # it is symmetric, and the lower half has fewer terms
        return self._sum(x, len(self.ends) - 1) if x > 0 else Num(0)

    def cdf(self, x, upper=False):
        if not self.low < x < self.high:
            return Num(int((x >= self.high) != upper))
        below, above = x - self.low, self.high - x
        if upper:
            below, above = above, below
        n = len(self.ends)
        return self._sum(below, n) if below <= above else 1 - self._sum(above, n)

    def marks(self):
        return [self.low + at for at, _ in self.corners] if len(self.corners) < 40 else _Law.marks(self)

    def quantile(self, p, upper=False):
        below, above = D._both_tails(p, upper)
        if not below or not above:
            return self.high if below else self.low
        if below == above:
            return (self.low + self.high) / 2
        return _where(lambda x: self.cdf(x) - below if below <= above else above - self.cdf(x, True), self.low, self.high)

    def draw(self, n):
        return [sum(row, Num(0)) for row in zip(*(S.uniform_sample(n, a, b) for a, b in self.ends))]

    def affine(self, a, b):
        ends = [tuple(sorted((a * p, a * q))) for p, q in self.ends]
        return UniformSum([(ends[0][0] + b, ends[0][1] + b)] + ends[1:])


class Density(_Law):
    """A density that someone gives, as a function. Its integrals are worked out in numbers."""

    name, parameters, exact = "density", (), False

    def __init__(self, f, low, high, points=(), total=None, text=None):
        self.f, self.low, self.high, self.points = f, low, high, list(points)
        self.text, self.known = text, {}
        self.size = Num(1)
        self.size = total if total is not None else self._add_up(lambda x: x * 0 + 1)
        if not self.size > 0:
            raise ValueError("a density must be 0 or more, and not 0 everywhere")

    def __repr__(self):
        return self.text or f"density on {_between(self.low, self.high)}"

    def _add_up(self, g, a=None, b=None):
        a, b = self.low if a is None else a, self.high if b is None else b
        return _integrated(lambda x: self.pdf(x) * g(x), a, b, self.points)

    def pdf(self, x):
        if self.low is not None and x < self.low or self.high is not None and x > self.high:
            return Num(0)
        value = Num(self.f(x))
        if not value.is_real() or value < 0:
            raise ValueError(f"the density is {value} at {x}, but it must be 0 or more")
        return value / self.size

    def cdf(self, x, upper=False):
        if self.low is not None and x <= self.low:
            return Num(int(upper))
        if self.high is not None and x >= self.high:
            return Num(int(not upper))
        if (x, upper) not in self.known:
            if len(self.known) > 5000:
                self.known.clear()
            # from the nearest place where it is known, if there is one
            near = min((k for k, up in self.known if up == upper), key=lambda k: abs(k - x), default=None)
            one = lambda y: 1                                                    # noqa: E731
            if near is None or self.known[near, upper] < Num("1e-3"):
                value = self._add_up(one, x, None) if upper else self._add_up(one, None, x)
            else:
                low, high = sorted((near, x))
                sign = 1 if (x > near) != upper else -1
                value = self.known[near, upper] + sign * self._add_up(one, low, high)
            self.known[x, upper] = value
        return self.known[x, upper]

    def marks(self):
        return self.points or _Law.marks(self)

    def quantile(self, p, upper=False):
        return _quantile_by_search(self, p, upper)

    def draw(self, n):
        return [self.quantile(u) for u in S.uniform_sample(n)]


def _between(low, high):
    return f"({'-inf' if low is None else _short(low)}, {'inf' if high is None else _short(high)})"


def _quantile_by_search(law, p, upper=False, start=None, digits=14):
    """Where the cdf of a law reaches p, for a law without a formula for that."""
    below, above = D._both_tails(p, upper)
    if not below or not above:
        end = law.high if below else law.low
        if end is None:
            raise ValueError("this quantile is infinite")
        return end
    small, up = min(below, above), above < below

    def gap(x):                                   # goes up, and doesn't lose digits in a tail
        value = law.cdf(x, up)
        return small - value if up else value - small
    a, b = law.low, law.high
    if a is None or b is None:
        points = getattr(law, "points", None) or [Num(0)]
        center = start if start is not None else a if a is not None else b if b is not None else points[len(points) // 2]
        step = Num(1)
        while a is None:
            a = center - step if gap(center - step) < 0 else None
            step *= 2
        step = Num(1)
        while b is None:
            b = center + step if gap(center + step) > 0 else None
            step *= 2
    return _where(gap, a, b, digits)


# ---------------------------------------------------------------------------
# On whole numbers, and finitely many values
# ---------------------------------------------------------------------------

class _Lattice(_Law):
    lattice, low = True, Num(0)

    def _factorial_moment(self, j):
        raise NotImplementedError

    def power(self, r):
        if not _whole(r):
            return None
        return sum((Num(s) * self._factorial_moment(j) for j, s in enumerate(_second_kind(int(r))) if s), Num(0))

    def middle(self):
        return Num(self.quantile(HALF))

    def values(self, digits=None):
        """All values that matter: the chance to be past them is below this many digits."""
        tiny = Num(10) ** -(digits or Num.precision + 10)
        low, high = self.quantile(tiny), self.quantile(tiny, True)
        low = 0 if low < 200 else int(low)
        return range(low, int(high) + 1)


class Binomial(_Lattice):
    name = "binomial"

    def __init__(self, n, p):
        self.n, self.p = self.parameters = D._trials(n, p)
        self.high = Num(self.n)

    def pdf(self, k):
        return D.binomial_pmf(k, self.n, self.p)

    def cdf(self, k, upper=False):
        return D.binomial_cdf(k, self.n, self.p, upper)

    def quantile(self, p, upper=False):
        return Num(D.binomial_quantile(p, self.n, self.p, upper))

    def draw(self, n):
        return [Num(k) for k in S.binomial_sample(n, self.n, self.p)]

    def _factorial_moment(self, j):
        value = Num(1)
        for i in range(j):
            value *= (self.n - i) * self.p
        return value

    def values(self, digits=None):
        return range(self.n + 1) if self.n <= 300 else _Lattice.values(self, digits)

    def tilt(self, a):
        grown = self.p * exp(a)
        return (1 - self.p + grown) ** self.n, Binomial(self.n, grown / (1 - self.p + grown))

    def mgf(self, t):
        return (1 - self.p + self.p * exp(t)) ** self.n

    def pgf(self, z):
        return (1 - self.p + self.p * z) ** self.n


class Poisson(_Lattice):
    name = "poisson"

    def __init__(self, mean):
        self.mean, = self.parameters = (D._positive(mean, "mean"),)

    def pdf(self, k):
        return D.poisson_pmf(k, self.mean)

    def cdf(self, k, upper=False):
        return D.poisson_cdf(k, self.mean, upper)

    def quantile(self, p, upper=False):
        return Num(D.poisson_quantile(p, self.mean, upper))

    def draw(self, n):
        return [Num(k) for k in S.poisson_sample(n, self.mean)]

    def _factorial_moment(self, j):
        return self.mean ** j

    def tilt(self, a):
        return self.mgf(a), Poisson(self.mean * exp(a))

    def mgf(self, t):
        return exp(self.mean * (exp(t) - 1))

    def pgf(self, z):
        return exp(self.mean * (z - 1))


class NegativeBinomial(_Lattice):
    """How many failures come before success number r."""

    name = "negative_binomial"

    def __init__(self, r, p):
        self.r, self.p = self.parameters = D._positive(r, "successes"), D._real(p, "p")
        if not 0 < self.p <= 1:
            raise ValueError("p must be above 0, and at most 1")
        self.edge = -ln(1 - self.p) if self.p < 1 else None

    @_special
    def pdf(self, k):
        if not k.is_integer() or k < 0:
            return Num(0)
        if self.p == 1:
            return Num(int(not k))
        if self.r == 1:
            return self.p * (1 - self.p) ** k
        D._more_digits(k, self.r)
        return exp(loggamma(k + self.r) - loggamma(self.r) - loggamma(k + 1) + self.r * ln(self.p) + k * ln(1 - self.p))

    def cdf(self, k, upper=False):
        k = Num(D._count(k))
        if k < 0 or self.p == 1:
            return Num(int((k < 0) == upper))
        if self.r == 1:
            above = (1 - self.p) ** (k + 1)
            return above if upper else 1 - above
        return D.beta_cdf(self.p, self.r, k + 1, upper)

    def quantile(self, p, upper=False):
        below, above = D._both_tails(p, upper)
        if not below or self.p == 1:
            return Num(0)
        if not above:
            raise ValueError("this quantile is infinite")
        mean = self.r * (1 - self.p) / self.p
        return Num(D._whole_quantile(lambda k, up: self.cdf(Num(k), up), above if upper else below, upper,
                                     int(mean), int(sqrt(mean / self.p)) + 1))

    def draw(self, n):
        if self.p == 1:
            return [Num(0)] * n
        means = S.gamma_sample(n, self.r, (1 - self.p) / self.p)
        return [Num(S.poisson_sample(1, m)[0]) if m else Num(0) for m in means]

    def _factorial_moment(self, j):
        value = Num(1)
        for i in range(j):
            value *= (self.r + i) * (1 - self.p) / self.p
        return value

    def tilt(self, a):
        shrunk = (1 - self.p) * exp(a)
        if shrunk >= 1:
            _infinite()
        return (self.p / (1 - shrunk)) ** self.r, NegativeBinomial(self.r, 1 - shrunk)

    def mgf(self, t):
        return (self.p / (1 - (1 - self.p) * exp(t))) ** self.r

    def pgf(self, z):
        return (self.p / (1 - (1 - self.p) * z)) ** self.r


class Table(_Law):
    """Finitely many values with their chances."""

    lattice = table = True

    def __init__(self, chances, text=None):
        self.chances = {x: chances[x] for x in sorted(chances) if chances[x]}
        self.text = text
        self.low, self.high = next(iter(self.chances)), next(reversed(self.chances))

    def __repr__(self):
        if self.text:
            return self.text
        shown = [f"{_short(x)}: {_short(p)}" for x, p in self.chances.items()]
        return "{" + ", ".join(shown if len(shown) <= 8 else shown[:3] + ["..."] + shown[-1:]) + "}"

    def pdf(self, x):
        return self.chances.get(x, Num(0))

    def cdf(self, x, upper=False):
        return sum((p for y, p in self.chances.items() if (y > x if upper else y <= x)), Num(0))

    def quantile(self, p, upper=False):
        # the smallest x with P(X <= x) >= p. The room is for chances that were rounded, like 1/3
        below, above = D._both_tails(p, upper)
        total, room = Num(0), Num(10) ** (5 - Num.precision)
        for x, q in self.chances.items():
            total += q
            if total >= below - room:
                return x
        return self.high

    def middle(self):
        return self.low

    def values(self, digits=None):
        return self.chances

    def draw(self, n):
        ends, total = [], Num(0)
        for x, p in self.chances.items():
            total += p
            ends.append((total, x))
        out = []
        for u in S.uniform_sample(n):
            low, high = 0, len(ends) - 1
            while low < high:
                middle = (low + high) // 2
                low, high = (low, middle) if u <= ends[middle][0] else (middle + 1, high)
            out.append(ends[low][1])
        return out

    def power(self, r):
        return sum((p * x ** r for x, p in self.chances.items()), Num(0))

    def tilt(self, a):
        weights = {x: p * exp(a * x) for x, p in self.chances.items()}
        total = sum(weights.values(), Num(0))
        return total, Table({x: w / total for x, w in weights.items()})

    def affine(self, a, b):
        return Table({a * x + b: p for x, p in self.chances.items()})

    def mgf(self, t):
        return sum((p * exp(x * t) for x, p in self.chances.items()), Num(0))

    def pgf(self, z):
        return sum((p * z ** x for x, p in self.chances.items()), Num(0))


# ---------------------------------------------------------------------------
# Sums of independent ones
# ---------------------------------------------------------------------------

def _as_table(law):
    """The law as a Table if it has only a few values, else None."""
    if law.table:
        return law
    if isinstance(law, Binomial) and law.n <= 300:
        return Table({Num(k): law.pdf(Num(k)) for k in law.values()})
    return None


def _summed(parts):
    """[(factor, law), ...] with fewer parts whose sum has the same law, for independent ones."""
    out, normals, cauchys, uniforms, gammas, counts, tables = [], [], [], [], {}, {}, []
    for r, law in parts:
        if isinstance(law, Normal):
            normals.append(law.affine(r, 0))
        elif isinstance(law, Cauchy):
            cauchys.append(law.affine(r, 0))
        elif isinstance(law, Uniform):
            uniforms.append(tuple(sorted((r * law.low, r * law.high))))
        elif isinstance(law, UniformSum):
            uniforms += law.affine(r, 0).ends
        elif isinstance(law, Gamma):
            gammas.setdefault((r > 0, abs(r) * law.scale), []).append((r, law))
        elif isinstance(law, Poisson):
            counts.setdefault(("poisson", r), []).append(law)
        elif isinstance(law, Binomial):
            counts.setdefault(("binomial", r, law.p), []).append(law)
        elif isinstance(law, NegativeBinomial):
            counts.setdefault(("negative", r, law.p), []).append(law)
        elif law.table:
            tables.append((r, law))
        else:
            out.append((r, law))
    if normals:
        out.append((Num(1), Normal(sum((n.mean for n in normals), Num(0)),
                                   sqrt(sum((n.sd ** 2 for n in normals), Num(0))))))
    if cauchys:
        out.append((Num(1), Cauchy(sum((c.center for c in cauchys), Num(0)), sum((c.scale for c in cauchys), Num(0)))))
    for k in range(0, len(uniforms), 12):        # more than 12 at once would take long
        some = uniforms[k:k + 12]
        out.append((Num(1), UniformSum(some) if len(some) > 1 else Uniform(*some[0])))
    for (up, scale), same in gammas.items():
        if len(same) == 1:
            out.append(same[0])
        else:
            out.append((Num(1 if up else -1), Gamma(sum((law.shape for _, law in same), Num(0)), scale)))
    for (kind, r, *_), same in counts.items():
        first = same[0]
        law = first if len(same) == 1 else \
            Poisson(sum((x.mean for x in same), Num(0))) if kind == "poisson" else \
            Binomial(sum(x.n for x in same), first.p) if kind == "binomial" else \
            NegativeBinomial(sum((x.r for x in same), Num(0)), first.p)
        small = _as_table(law) if tables or len(counts) > 1 else None
        if small:
            tables.append((r, small))
        else:
            out.append((r, law))
    while len(tables) > 1:
        tables.sort(key=lambda part: -len(part[1].chances))
        (r, one), (s, other) = tables[-2:]
        if len(one.chances) * len(other.chances) > 300000:
            break
        found = {}
        for x, p in one.chances.items():
            for y, q in other.chances.items():
                z = r * x + s * y
                found[z] = found.get(z, Num(0)) + p * q
        tables[-2:] = [(Num(1), Table(found))]
    return out + tables
