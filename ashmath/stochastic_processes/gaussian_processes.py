"""Brownian motion, and other random curves whose values are normal."""

from math import sqrt as _root

from ..core.functions import acos, exp, pi, sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..probability_theory.joint import JointDistribution
from ..probability_theory.random_variables import RandomVariable
from ..statistics.distributions import normal_cdf
from .chances import _count_of, _Digits, _done, _positive_number, _randomness, _short

__all__ = ["BrownianMotion", "GaussianProcess"]


class BrownianMotion:
    """A particle that is pushed at random all the time: X(t) = start + drift*t + sd*W(t), where W is the Wiener process.

    Parameters
    ----------
    drift : number, optional
        How far it goes for each unit of time on average.
    sd : number, optional
        The standard deviation after one unit of time. Some books call it sigma or volatility.
    start : number, optional
        Where it is at the time 0.

    Raises
    ------
    ValueError
        If sd isn't above 0.

    See Also
    --------
    ItoProcess : Where the drift and the pushes depend on the place.
    GaussianProcess : Other curves with normal values.
    RandomWalk : The same in steps.
    PoissonProcess : Jumps in place of small pushes.

    Notes
    -----
    What happens after a time t doesn't depend on what was before. The curve has no gaps, but it is so rough that it has no slope anywhere.

    Examples
    --------
    >>> X = BrownianMotion(drift=1, sd=2)
    >>> X.at(9)
    <random variable: normal(9, 6)>
    >>> X.chance_to_hit(-3), X.chance_before(5, -5)
    (Num('0.22313016014842982893328047076401252134217162936108'), Num('0.92414181997875644880669382335375222686928796033922'))
    >>> W = BrownianMotion()
    >>> probability(W.maximum(1) < 1), W.zero_chance(1, 2)
    (Num('0.68268949213708589717046509126407584495582593345321'), Num('0.5'))
    """

    def __init__(self, drift=0, sd=1, start=0):
        self.drift, self.start, self.sd = Num(drift), Num(start), _positive_number(sd, "sd")
        if not self.drift.is_real() or not self.start.is_real():
            raise ValueError("drift and start must be real")

    def at(self, time):
        """Where it is at this time, as a RandomVariable."""
        time = _positive_number(time, "the time")
        return RandomVariable.normal(self.start + self.drift * time, self.sd * sqrt(time))

    def joint(self, *times):
        """The places at several times, as a JointDistribution."""
        times = [_positive_number(t, "the time") for t in times]
        if len(set(times)) < len(times):
            raise ValueError("the times must be different")
        return JointDistribution.normal([self.start + self.drift * t for t in times], [[self.sd ** 2 * min(s, t) for t in times] for s in times])

    def covariance(self, s, t):
        """How the places at two times go together: sd**2 times the smaller time."""
        return self.sd ** 2 * min(_positive_number(s, "the time", True), _positive_number(t, "the time", True))

    # ----- how far does it get? -----

    def maximum(self, time):
        """The highest place until this time, as a RandomVariable."""
        return self._highest(time, self.drift, 1)

    def minimum(self, time):
        """The lowest place until this time, as a RandomVariable."""
        return self._highest(time, -self.drift, -1)

    def _highest(self, time, m, sign):
        time = _positive_number(time, "the time")
        if not m:                                        # the reflection principle: it's like abs(X)
            return self.start + sign * abs(RandomVariable.normal(0, self.sd * sqrt(time)))
        s, v = self.sd * sqrt(time), self.sd ** 2

        def density(x):
            x = sign * (x - self.start)
            a, b = (x - m * time) / s, (x + m * time) / s
            return 2 / (s * sqrt(2 * pi())) * exp(-a * a / 2) - 2 * m / v * exp(2 * m * x / v) * normal_cdf(b, upper=True)
        middle = self.start + self.drift * time
        inf = _inf()
        on = (self.start, inf) if sign > 0 else (-inf, self.start)
        return RandomVariable(density, on=on, breaks=[middle] if sign * (middle - self.start) > 0 else [self.start + sign * s])

    def chance_to_exceed(self, level, time):
        """The chance to get to this level before the time is over. The level can also be below the start."""
        time, gap = _positive_number(time, "the time"), Num(level) - self.start
        if not gap:
            return Num(1)
        with _Digits():
            m = self.drift if gap > 0 else -self.drift
            x, s = abs(gap), self.sd * sqrt(time)
            out = normal_cdf((x - m * time) / s, upper=True) + exp(2 * m * x / self.sd ** 2) * normal_cdf((x + m * time) / s, upper=True)
        return out + 0

    def chance_to_hit(self, level):
        """The chance to get to this level some time."""
        gap = Num(level) - self.start
        with _Digits():
            power = 2 * self.drift * gap / self.sd ** 2
            out = Num(1) if power >= 0 else exp(power)
        return out + 0

    def hitting_time(self, level):
        """When it first gets to this level, as a RandomVariable. If it may never get there, this is the time for the case that it does."""
        gap = abs(Num(level) - self.start)
        if not gap:
            raise ValueError("it is there from the beginning")
        m, v = abs(self.drift), self.sd ** 2
        if not m:                                        # like (gap/N)**2 for a normal N
            return gap ** 2 / v / RandomVariable.normal() ** 2

        def density(t):
            return gap / sqrt(2 * pi() * v * t ** 3) * exp(-(gap - m * t) ** 2 / (2 * v * t))
        top = (sqrt(9 * v * v / 4 + gap ** 2 * m ** 2) - 3 * v / 2) / m ** 2
        return RandomVariable(density, on=(0, _inf()), breaks=[top, gap / m] if gap / m > top else [top])

    def _ends(self, high, low):
        high, low = Num(high) - self.start, self.start - Num(low)
        if high <= 0 or low <= 0:
            raise ValueError("one place must be above the start and the other one below")
        return high, low

    def chance_before(self, high, low):
        """The chance to get to high before it gets to low."""
        up, down = self._ends(high, low)
        with _Digits():
            c = -2 * self.drift / self.sd ** 2
            if not c:
                out = down / (up + down)
            elif c > 0:                                  # both ways are the same, but one has no huge numbers
                out = (exp(-c * up) - exp(-c * (up + down))) / (1 - exp(-c * (up + down)))
            else:
                out = (1 - exp(c * down)) / (1 - exp(c * (up + down)))
        return out + 0

    def time_between(self, high, low):
        """How long it takes on average to get to one of these two places."""
        up, down = self._ends(high, low)
        with _Digits():
            if not self.drift:
                out = up * down / self.sd ** 2
            else:
                p = self.chance_before(high, low)
                out = (p * up - (1 - p) * down) / self.drift
        return out + 0

    # ----- zeros -----

    def zero_chance(self, a, b):
        """The chance to come back to the start between two times, without a drift (the arcsine law)."""
        a, b = _positive_number(a, "the time"), _positive_number(b, "the time")
        if self.drift or not a < b:
            raise ValueError("this needs a motion without drift, and the earlier time first")
        with _Digits():
            out = 2 / pi() * acos(sqrt(a / b))
        return out + 0

    def last_zero(self, time):
        """When it was at the start for the last time before this time, as a RandomVariable, without a drift. How long it was above the start, and when it was highest,
        have the same distribution."""
        if self.drift:
            raise ValueError("this needs a motion without drift")
        return _positive_number(time, "the time") * RandomVariable.beta("0.5", "0.5")

    # ----- paths -----

    def simulate(self, time, steps=1000, seed=None):
        """A random path: a list of (time, place) for this many steps and the start, as floats. The places have exactly the right distribution at these times."""
        rng, end, steps = _randomness(seed), float(_positive_number(time, "the time")), _count_of(steps, "steps", 1)
        x, h = float(self.start), end / steps
        m, s, out = float(self.drift) * h, float(self.sd) * _root(h), [(0.0, x)]
        for k in range(1, steps + 1):
            x += m + s * rng.gauss(0, 1)
            out.append((end * k / steps, x))
        return out

    def __repr__(self):
        parts = [f"{name} {_short(v)}" for name, v in (("drift", self.drift), ("sd", self.sd), ("start", self.start)) if v or name == "sd"]
        return f"<Brownian motion with {', '.join(parts)}>"


def _inf():
    from ..calculus.series import inf
    return inf


# ---------------------------------------------------------------------------
# Any mean and covariance
# ---------------------------------------------------------------------------

class GaussianProcess:
    """A random curve whose values at any times are normal together. It is known from the mean and the covariance.

    Parameters
    ----------
    covariance : function
        covariance(s, t) for the values at two times.
    mean : function or number, optional
        The mean at each time, 0 if you leave it out.

    Raises
    ------
    TypeError
        If covariance isn't a function.

    See Also
    --------
    BrownianMotion : The best known one, with formulas.
    ReproducingKernelSpace : The same kernels as spaces of functions.
    JointDistribution : The values at a few times.

    Notes
    -----
    Ready-made ones are ``GaussianProcess.brownian(sd)``, ``.bridge(end, sd)``, which comes back to 0, ``.ornstein_uhlenbeck(pull, sd)``, which is pulled to 0,
    ``.fractional_brownian(hurst)``, which goes on in the same direction if hurst is above 1/2, and ``.smooth(width, sd)`` for curves without corners.

    .given(times, values) is the process when you know some values. This is a way to put a curve through data, and to say how sure it is in between.

    Examples
    --------
    >>> bridge = GaussianProcess.bridge(1)
    >>> bridge.at("0.5").variance()
    Num('0.25')
    >>> curve = GaussianProcess.smooth(1).given([0, 1, 3], [1, 2, 0])
    >>> curve.at(0)
    Num('1')
    >>> round(curve.mean(2), 6), round(curve.sd(2), 6)
    (Num('1.140673'), Num('0.539936'))
    """

    def __init__(self, covariance, mean=0):
        if not callable(covariance):
            raise TypeError("covariance must be a function of two times")
        self._k = covariance
        self._m = mean if callable(mean) and not isinstance(mean, Num) else (lambda t, m=Num(mean): m)
        self._known = None

    # ----- ready-made ones -----

    @classmethod
    def brownian(cls, sd=1):
        """Brownian motion from 0."""
        v = _positive_number(sd, "sd") ** 2
        return cls(lambda s, t: v * min(s, t))

    @classmethod
    def bridge(cls, end=1, sd=1):
        """Brownian motion from 0 that is 0 again at the end."""
        v, end = _positive_number(sd, "sd") ** 2, _positive_number(end, "the end")
        return cls(lambda s, t: v * (min(s, t) - s * t / end))

    @classmethod
    def ornstein_uhlenbeck(cls, pull=1, sd=1):
        """Brownian motion that is pulled back to 0, after a long time. sd is the standard deviation of the value at any time."""
        v, pull = _positive_number(sd, "sd") ** 2, _positive_number(pull, "pull")
        return cls(lambda s, t: v * exp(-pull * abs(s - t)))

    @classmethod
    def fractional_brownian(cls, hurst):
        """Fractional Brownian motion with a Hurst exponent between 0 and 1. 1/2 is the usual one, below it is rougher, and above it is smoother."""
        h = 2 * Num(hurst)
        if not 0 < h < 2:
            raise ValueError("the Hurst exponent must be between 0 and 1")

        def power(x):
            return abs(x) ** h if x else Num(0)
        return cls(lambda s, t: (power(s) + power(t) - power(s - t)) / 2)

    @classmethod
    def smooth(cls, width=1, sd=1):
        """Curves without corners. Values that are much further apart than width don't depend on each other."""
        v, w = _positive_number(sd, "sd") ** 2, _positive_number(width, "the width")
        return cls(lambda s, t: v * exp(-(s - t) ** 2 / (2 * w * w)))

    # ----- values -----

    def _pull(self, t):
        """The covariances of the value at t with those that are known."""
        return Vector([self._k(s, t) for s in self._known[0]])

    def mean(self, time):
        """The mean at this time."""
        time = Num(time)
        with _Digits():
            out = Num(self._m(time))
            if self._known:
                out += self._pull(time).dot(self._known[1])
        return _done(out)

    def covariance(self, s, t):
        """The covariance of the values at two times."""
        s, t = Num(s), Num(t)
        with _Digits():
            out = Num(self._k(s, t))
            if self._known:
                out -= self._pull(s).dot(self._known[2] @ self._pull(t))
        return _done(out) if abs(out) > Num(10) ** (8 - Num.precision) else Num(0)

    def sd(self, time):
        """The standard deviation at this time."""
        v = self.covariance(time, time)
        return sqrt(v) if v > 0 else Num(0)

    def at(self, time):
        """The value at this time, as a RandomVariable, or a Num if it is known for sure."""
        m, s = self.mean(time), self.sd(time)
        return RandomVariable.normal(m, s) if s else m

    def joint(self, *times):
        """The values at several times, as a JointDistribution."""
        return JointDistribution.normal([self.mean(t) for t in times], self._matrix(times))

    def _matrix(self, times):
        n = len(times)
        half = [[self.covariance(times[i], times[j]) for j in range(i + 1)] for i in range(n)]
        return [[half[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)]

    def given(self, times, values, sd=0):
        """The process when you know its values at some times. sd is the error of the values, one for all or a list."""
        times, values = [Num(t) for t in times], [Num(v) for v in values]
        if len(times) != len(values) or not times:
            raise ValueError("give as many values as times, and at least one")
        errors = [Num(v) for v in sd] if isinstance(sd, (list, tuple)) else [Num(sd)] * len(times)
        if len(errors) != len(times):
            raise ValueError("give as many errors as times")
        if self._known:
            old_times, old_values, old_errors = self._data
            times, values, errors = old_times + times, old_values + values, old_errors + errors
        from ..core.matrix import inverse
        with _Digits(25):
            K = Matrix([[self._k(s, t) + (e * e if i == j else 0) for j, t in enumerate(times)] for i, (s, e) in enumerate(zip(times, errors))])
            try:
                back = inverse(K)
            except ZeroDivisionError:
                raise ValueError("these values depend on each other. Leave out times that occur twice, or give an error") from None
            weights = back @ Vector([v - Num(self._m(t)) for t, v in zip(times, values)])
        out = GaussianProcess(self._k, self._m)
        out._known, out._data = (times, weights, back), (times, values, errors)
        return out

    def log_chance(self, times, values, sd=0):
        """The logarithm of the density of these values, to compare processes with data. sd is the error of the values."""
        from ..core.functions import ln
        from ..core.matrix import det, inverse
        times, error = [Num(t) for t in times], Num(sd) ** 2
        with _Digits(25):
            K = self._matrix(times)
            for i in range(len(times)):
                K[i][i] += error
            K, gap = Matrix(K), Vector([Num(v) - self.mean(t) for t, v in zip(times, values)])
            out = -(gap.dot(inverse(K) @ gap) + ln(det(K)) + len(times) * ln(2 * pi())) / 2
        return out + 0

    def simulate(self, times, seed=None):
        """A random curve: a list of (time, value) at these times, as floats. For up to a few hundred times."""
        rng, times = _randomness(seed), [Num(t) for t in times]
        old = Num.precision
        try:
            Num.precision = 20
            C = [[float(v) for v in row] for row in self._matrix(times)]
            means = [float(self.mean(t)) for t in times]
        finally:
            Num.precision = old
        size = max([row[i] for i, row in enumerate(C)] + [0.0])
        L = []                                           # Cholesky's method. A tiny bit more variance keeps the roots real
        for i, row in enumerate(C):
            new = []
            for j, other in enumerate(L):
                d = other[j]
                new.append((row[j] - sum(a * b for a, b in zip(new, other))) / d if d else 0.0)
            rest = row[i] * (1 + 1e-10) - sum(a * a for a in new)
            if rest < -1e-6 * size:
                raise ValueError("this covariance can't be right: some sum of the values has a variance below 0")
            new.append(_root(rest) if rest > 1e-14 * size else 0.0)
            L.append(new)
        z = [rng.gauss(0, 1) for _ in times]
        return [(float(t), m + sum(a * b for a, b in zip(row, z))) for t, m, row in zip(times, means, L)]

    def __repr__(self):
        return f"<Gaussian process{f' with {len(self._known[0])} known values' if self._known else ''}>"
