"""Things that happen at random times: Poisson processes, and processes that begin anew each time."""

import heapq
from math import isfinite

from ..core.expressions import _trace
from ..core.functions import exp
from ..core.num import Num
from ..probability_theory.random_variables import RandomVariable
from .chances import _as_number, _checked_chances, _count_of, _Digits, _done, _Picker, _positive_number, _randomness, _short, _to_num

__all__ = ["PoissonProcess", "RenewalProcess"]


class PoissonProcess:
    """Things that happen at random times, independent of each other, such as calls, raindrops or decays.

    Parameters
    ----------
    rate : number or function
        How many there are for each unit of time: a number, or a function of the time.
    jumps : dict or RandomVariable, optional
        How much each one counts, for the total: the chances of whole numbers, or a random variable. 1 if you leave it out.

    Raises
    ------
    ValueError
        If the rate isn't positive.

    See Also
    --------
    RenewalProcess : Any random time between one and the next.
    Queue : Customers that come like this and have to wait.
    poisson_pmf : The distribution of the number.

    Notes
    -----
    .count(a, b) is how many there are between two times, a RandomVariable. ``P + Q`` has the things of both, and P.thinned(p) keeps each one with the chance p.
    With jumps it is called a compound Poisson process.

    Examples
    --------
    3 calls an hour:

    >>> calls = PoissonProcess(3)
    >>> calls.count(0, 2)
    <random variable: poisson(6)>
    >>> round(probability(calls.arrival_time(1) > 1), 10), round(exp(-3), 10)
    (Num('0.0497870684'), Num('0.0497870684'))

    More and more, and most of them in the evening:

    >>> visitors = PoissonProcess(lambda t: 2*t)
    >>> visitors.mean(0, 5), visitors.mean(4, 5)
    (Num('25'), Num('9'))

    An insurance that pays 1 or 5 each time:

    >>> damage = PoissonProcess(2, {1: "0.9", 5: "0.1"})
    >>> damage.total_mean(10), damage.total_variance(10)
    (Num('28'), Num('68'))
    """

    def __init__(self, rate, jumps=None):
        self._f = rate if callable(rate) and not isinstance(rate, Num) else None
        self.rate = rate if self._f else _positive_number(rate, "the rate")
        self._table = self._X = None
        if isinstance(jumps, RandomVariable):
            self._X = jumps
        elif jumps is not None:
            values = _checked_chances([_as_number(p) for p in jumps.values()])
            self._table = {Num(k): _to_num(p) for k, p in zip(jumps, values) if p}
            self._X = RandomVariable(self._table)

    def mean(self, a, b=None):
        """How many there are on average from a to b, or from 0 to a."""
        a, b = (Num(0), Num(a)) if b is None else (Num(a), Num(b))
        if a > b:
            raise ValueError("the first time must be before the second one")
        if self._f is None:
            return self.rate * (b - a)
        from ..calculus.integrals import integral
        out = integral(a, b, self._f) if a < b else Num(0)
        if out < 0:
            raise ValueError("the rate must not be below 0")
        return out

    def count(self, a, b=None):
        """How many there are from a to b, or from 0 to a, as a RandomVariable."""
        return RandomVariable.poisson(self.mean(a, b))

    def arrival_time(self, k=1):
        """When number k happens, as a RandomVariable. This needs a rate that is a number."""
        if self._f is not None:
            raise ValueError("this needs a rate that stays the same. For others, .count says how many there are until a time")
        return RandomVariable.gamma(_count_of(k, "k", 1), 1 / self.rate)

    def thinned(self, p):
        """The process that keeps each one with this chance. p is a number, or a function of the time."""
        f, q = self._f, p
        if f is None and not callable(p):
            p = Num(p)
            if not 0 < p <= 1:
                raise ValueError("the chance must be above 0 and at most 1")
            return PoissonProcess(self.rate * p, self._X)
        first = f or (lambda t: self.rate)
        second = q if callable(q) else (lambda t: Num(q))
        return PoissonProcess(lambda t: first(t) * second(t), self._X)

    def __add__(self, other):
        if not isinstance(other, PoissonProcess):
            return NotImplemented
        if self._X is not None or other._X is not None:
            raise ValueError("processes with jumps can't be added here")
        if self._f is None and other._f is None:
            return PoissonProcess(self.rate + other.rate)
        f, g = (P._f or (lambda t, r=P.rate: r) for P in (self, other))
        return PoissonProcess(lambda t: f(t) + g(t))

    def _jump(self):
        return self._X if self._X is not None else RandomVariable({1: 1})

    def total_mean(self, a, b=None):
        """The average of the sum of all jumps in this time."""
        return self.mean(a, b) * self._jump().mean()

    def total_variance(self, a, b=None):
        """The variance of the sum of all jumps in this time."""
        return self.mean(a, b) * self._jump().moment(2)

    def total_chances(self, time, most):
        """The chances that the sum of all jumps from 0 to this time is 0, 1, ..., most, as a list (Panjer). The jumps must be whole numbers above 0."""
        most = _count_of(most, "most")
        table = {1: Num(1)} if self._X is None else self._table
        if table is None or any(k != int(k) or k < 1 for k in table):
            raise ValueError("this needs a dict with the chances of jumps that are whole numbers above 0")
        with _Digits():
            m = self.mean(time)
            out = [exp(-m)]
            for n in range(1, most + 1):
                out.append(m / n * sum((k * p * out[n - int(k)] for k, p in table.items() if k <= n), Num(0)))
        return [_done(v) for v in out]

    def simulate(self, time, seed=None):
        """Random times from 0 to this time when something happens, in order, as a list of floats. With jumps, a list of (time, jump)."""
        rng, end, now, out = _randomness(seed), float(_positive_number(time, "the time")), 0.0, []
        if self._f is None:
            rate = float(self.rate)
            now = rng.expovariate(rate)
            while now < end:
                out.append(now)
                now += rng.expovariate(rate)
        else:
            # On each of 1000 short pieces the rate is taken as a straight line.
            f, n = _as_floats(self._f), 1000
            heights = [f(end * k / n) for k in range(n + 1)]
            if min(heights) < 0:
                raise ValueError("the rate must not be below 0")
            for k, (a, b) in enumerate(zip(heights, heights[1:])):
                top = max(a, b)
                if top:
                    x = rng.expovariate(top * end / n)
                    while x < 1:
                        if rng.random() * top < a + (b - a) * x:
                            out.append((k + x) * end / n)
                        x += rng.expovariate(top * end / n)
        if self._X is None:
            return out
        if self._table is not None:
            values, pick = [float(v) for v in self._table], _Picker(self._table.values())
            return [(t, values[pick(rng)]) for t in out]
        return [(t, float(v)) for t, v in zip(out, self._X.sample(len(out)))]

    def __repr__(self):
        kind = "Poisson process" if self._X is None else "compound Poisson process"
        if self._f is None:
            return f"<{kind} with rate {_short(self.rate)}>"
        tree, var = _trace(self._f)
        from ..core.expressions import _Formula
        return f"<{kind} with rate {_Formula(tree, var).text}>" if tree is not None else f"<{kind} with a rate that changes>"


def _as_floats(f):
    """f as a function from floats to floats, as fast as possible."""
    from ..calculus.float_code import _float_function, _NoCode, _outputs
    trees = _outputs(f, 1)
    if trees is not None and len(trees) == 1:
        try:
            fast = _float_function(trees, 1)
            fast(0.5)
            return lambda x: fast(x)[0]
        except (_NoCode, ArithmeticError, ValueError):
            pass
    return lambda x: float(Num(f(Num(x))))


class RenewalProcess:
    """Something that happens again and again, with any random time from one to the next, such as light bulbs that burn out and are replaced.

    Parameters
    ----------
    wait : RandomVariable
        The time from one to the next. It must be 0 or more.

    Raises
    ------
    ValueError
        If the time can be below 0.

    See Also
    --------
    PoissonProcess : When the time is exponential.

    Notes
    -----
    If you come at a random time, you are more likely to come in a long gap than in a short one. So the average gap around you, .gap_around(), is longer than the
    average gap, and you wait for .wait_from_now() on average, which can be more than half of a gap.

    Examples
    --------
    Buses come every 10 minutes on average, but at very irregular times:

    >>> bus = RenewalProcess(RandomVariable({2: "0.5", 18: "0.5"}))
    >>> bus.rate, bus.gap_around(), bus.wait_from_now()
    (Num('0.1'), Num('16.4'), Num('8.2'))
    """

    def __init__(self, wait):
        if not isinstance(wait, RandomVariable):
            raise TypeError("wait must be a RandomVariable, like RandomVariable.uniform(1, 2)")
        low = Num(wait.support()[0]) if isfinite(float(wait.support()[0])) else Num(-1)
        if low < 0 or not wait.mean():
            raise ValueError("the time from one to the next can't be below 0")
        self.wait = wait

    @property
    def rate(self):
        """How many there are for each unit of time in the long run."""
        return 1 / self.wait.mean()

    def gap_around(self):
        """How long the gap is on average that a random time falls into."""
        return self.wait.moment(2) / self.wait.mean()

    def wait_from_now(self):
        """How long you wait on average for the next one, from a random time."""
        return self.gap_around() / 2

    def count_limit(self, time):
        """The normal distribution that the number until a long time is close to, as a RandomVariable."""
        time, m = _positive_number(time, "the time"), self.wait.mean()
        from ..core.functions import sqrt
        return RandomVariable.normal(time / m, sqrt(self.wait.variance() * time / m ** 3))

    def mean(self, time, parts=1000):
        """How many there are on average until this time, with about 5 digits. It solves the renewal equation M(t) = F(t) + integral of M(t - s) dF(s) in this many
        parts, where F is the chance that the gap is at most t."""
        time, parts = _positive_number(time, "the time"), _count_of(parts, "parts", 10)
        X, old = self.wait, Num.precision
        try:
            Num.precision = 20
            if X.is_discrete():
                chances = [(float(k), float(p)) for k, p in _chances_up_to(X, time)]
                total, now = 0.0, {0.0: 1.0}
                waiting = [0.0]
                while waiting:                           # the chance that there is one at each time
                    t = heapq.heappop(waiting)
                    p = now.pop(t)
                    for k, q in chances:
                        new = round(t + k, 9)
                        if new <= float(time) + 1e-9:
                            if new not in now:
                                now[new] = 0.0
                                heapq.heappush(waiting, new)
                            now[new] += p * q
                            total += p * q
                    if len(now) > 100000:
                        raise ValueError("there are too many possible times")
                return Num(f"{total:.12g}")

            def solved(n):
                F = [float(X.cdf(time * k / n)) for k in range(n + 1)]
                M, steps = [0.0], [b - a for a, b in zip(F, F[1:])]
                for k in range(1, n + 1):                # the average of M on each part, by its ends
                    known = F[k] + sum(steps[j] * (M[k - j] + M[k - j - 1]) for j in range(1, k)) / 2 + steps[0] * M[k - 1] / 2
                    M.append(known / (1 - steps[0] / 2))
                return M[-1]
            a, b = solved(parts // 2), solved(parts // 2 * 2)
            return Num(f"{(4 * b - a) / 3:.6g}")         # the errors get 4 times smaller with twice as many parts
        finally:
            Num.precision = old

    def simulate(self, time, seed=None):
        """Random times from 0 to this time when it happens, in order, as a list of Nums. The numbers come from the generator of set_seed, and seed sets it."""
        if seed is not None:
            from ..statistics.samples import set_seed
            set_seed(seed)
        time, now, out = _positive_number(time, "the time"), Num(0), []
        many = int(time * self.rate) + 10
        while True:
            for w in self.wait.sample(many):
                now += w
                if now > time:
                    return out
                out.append(now)

    def __repr__(self):
        return f"<renewal process with {_short(self.wait.mean())} from one to the next on average>"


def _chances_up_to(X, time):
    """[(value, chance)] of a discrete variable, up to a time."""
    try:
        return [(k, p) for k, p in X.chances().items() if k <= time]
    except ValueError:                                   # endlessly many: whole numbers
        return [(Num(k), X.pmf(k)) for k in range(int(time) + 1) if X.pmf(k)]
