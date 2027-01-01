"""Integrals and averages by random points, with error bars."""

from ..calculus.float_code import _float_function, _NoCode, _outputs, _TROUBLE
from ..core.expressions import _arity
from ..core.float_functions import fsum, isfinite, sqrt as _root, tan as _tan, pi as _pi
from ..core.num import Num
from ..core.vector import Vector
from ..probability_theory.joint import JointDistribution
from ..probability_theory.random_variables import RandomVariable
from ..statistics.distributions import normal_quantile, t_quantile
from ..stochastic_processes.chances import _as_number, _count_of, _positive_number, _randomness, _to_num
from .even_points import _sobol

__all__ = ["MonteCarloEstimate", "monte_carlo_integral", "monte_carlo_mean", "importance_sampling", "rejection_sample", "multilevel_monte_carlo"]


class MonteCarloEstimate:
    """A number that comes from random points, with its error.

    Parameters
    ----------
    value : number
        The estimate.
    error : number
        The standard error: in about two of three cases the true number is at most this far away, and in 95 of 100 cases at most twice as far.
    count : int
        How many points were used.

    See Also
    --------
    monte_carlo_integral, monte_carlo_mean : Make them.

    Examples
    --------
    >>> pi_from_darts = 4*monte_carlo_integral(lambda x, y: 1, (0, 1), (0, 1), where=lambda x, y: x*x + y*y < 1, method="random", seed=1)
    >>> pi_from_darts
    <3.1378 +- 0.0052 from 100000 points>
    >>> low, high = pi_from_darts.interval()
    >>> low < pi() < high
    True
    """

    def __init__(self, value, error, count, freedom=None):
        self.value, self.error, self.count, self._freedom = _from_any(value), _from_any(error), count, freedom

    def interval(self, level="0.95"):
        """The two ends between which the true number is with this chance."""
        rest = (1 - _to_num(_as_number(level))) / 2
        if not 0 < rest < Num("0.5"):
            raise ValueError("the level must be between 0 and 1")
        far = (normal_quantile(rest, upper=True) if self._freedom is None else t_quantile(rest, self._freedom, upper=True)) * self.error
        return self.value - far, self.value + far

    def __mul__(self, k):
        if not isinstance(k, (int, float, Num)):
            return NotImplemented
        return MonteCarloEstimate(self.value * Num(k), self.error * abs(Num(k)), self.count, self._freedom)

    __rmul__ = __mul__

    def __truediv__(self, k):
        return self * (1 / Num(k)) if isinstance(k, (int, float, Num)) else NotImplemented

    def __add__(self, other):
        """Adds a number, or another estimate that was made with other random points."""
        if isinstance(other, MonteCarloEstimate):
            return MonteCarloEstimate(self.value + other.value, _root(float(self.error) ** 2 + float(other.error) ** 2), self.count + other.count)
        if not isinstance(other, (int, float, Num)):
            return NotImplemented
        return MonteCarloEstimate(self.value + Num(other), self.error, self.count, self._freedom)

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other if isinstance(other, (int, float, Num, MonteCarloEstimate)) else NotImplemented

    def __rsub__(self, other):
        return -self + other

    def __float__(self):
        return float(self.value)

    def __repr__(self):
        v, e = float(self.value), float(self.error)
        if not e or not isfinite(e):
            return f"<{v:.10g} from {self.count} points>"
        from ..core.float_functions import floor, log10
        digits = 1 - floor(log10(e))
        if 0 <= digits <= 14 and abs(v) < 1e9 and max(abs(v), e) >= 1e-4:
            shown = f"{v:.{digits}f} +- {e:.{digits}f}"
        else:
            shown = f"{v:.{max(floor(log10(abs(v))) + digits + 1, 1) if v else 2}g} +- {e:.2g}"
        return f"<{shown} from {self.count} points>"


def _from_any(v):
    return v if isinstance(v, Num) else Num(f"{v:.15g}")


def _fast(f, n):
    """f as a function of n floats that gives a float."""
    trees = _outputs(f, n)
    if trees is not None and len(trees) == 1:
        try:
            code = _float_function(trees, n)
            return lambda *x: code(*x)[0]
        except _NoCode:
            pass
    return lambda *x: float(f(*x))


def _summed(values):
    """(average, standard error of it)"""
    n = len(values)
    m = fsum(values) / n
    return m, _root(fsum((v - m) ** 2 for v in values) / (n - 1) / n) if n > 1 else float("inf")


def _side(a, b):
    """(function from 0..1 to the side, its slope) for one side of a box, which can be endless."""
    a, b = _end(a, -1), _end(b, 1)
    if not a < b:
        raise ValueError("each range needs a lower and a higher number")
    if isfinite(a) and isfinite(b):
        return lambda u: a + (b - a) * u, lambda u: b - a
    if isfinite(a):
        return lambda u: a + u / (1 - u), lambda u: 1 / (1 - u) ** 2
    if isfinite(b):
        return lambda u: b - (1 - u) / u, lambda u: 1 / u ** 2
    return lambda u: _tan(_pi * (u - 0.5)), lambda u: _pi * (1 + _tan(_pi * (u - 0.5)) ** 2)


def _end(v, sign):
    from ..calculus.series import _Infinity, inf
    if isinstance(v, _Infinity):
        return float("inf") if v is inf or v == inf else float("-inf")
    return float(Num(v).real) if not isinstance(v, float) else v


def monte_carlo_integral(f, *ranges, where=None, count=100000, method="sobol", seed=None):
    """Integrate a function over a box or another region with many points.

    Parameters
    ----------
    f : function
        A function of one or more numbers.
    *ranges : (number, number)
        The ends for each variable. inf is allowed.
    where : function, optional
        A condition: only points where it holds count, such as ``lambda x, y: x + y < 1``.
    count : int, optional
        How many points.
    method : str, optional
        "sobol" for points that are spread evenly, "random" for independent ones, "antithetic" for pairs on opposite sides, or "vegas", which learns where the function
        is large and puts more points there.
    seed : int, optional
        The same seed gives the same answer.

    Returns
    -------
    MonteCarloEstimate
        .value and .error.

    Raises
    ------
    ValueError
        If a range or the method doesn't make sense, or f has no value at a point.

    See Also
    --------
    integral, gauss_quadrature : Many more digits, for a few variables.
    monte_carlo_mean : Averages of random things.
    importance_sampling : If you know where the function is large.

    Notes
    -----
    The error of random points shrinks like 1/sqrt(count) for any number of variables: for one more digit you need 100 times as many. With "sobol" it is often close
    to 1/count. There, 16 sets of points with different random shifts are used, and how much they differ gives the error. The number in each
    set is a power of 2, so it can use fewer points than count. "sobol" works for up to 21 variables.

    It calculates with floats.

    Examples
    --------
    >>> monte_carlo_integral(lambda x, y: exp(-x*y), (0, 1), (0, 1), seed=1)
    <0.7966110 +- 0.0000083 from 65536 points>
    >>> monte_carlo_integral(lambda x, y: exp(-x*y), (0, 1), (0, 1), method="random", seed=1)
    <0.79644 +- 0.00050 from 100000 points>

    The ball in 6 dimensions, where usual methods need too many points:

    >>> ball = monte_carlo_integral(lambda *x: 1, *[(-1, 1)]*6, where=lambda *x: sum(v*v for v in x) < 1, seed=1)
    >>> ball, round(pi()**3/6, 4)
    (<5.180 +- 0.025 from 65536 points>, 5.1677)
    """
    n = len(ranges)
    if not n:
        raise ValueError("give a range like (0, 1) for each variable")
    count = _count_of(count, "count", 32)
    sides, rng = [_side(*r) for r in ranges], _randomness(seed)
    if _arity(f) not in (0, n):
        raise ValueError(f"f has {_arity(f)} variables, so it needs as many ranges")
    g = _fast(f, n)

    def value(u):
        x = [place(v) for (place, _), v in zip(sides, u)]
        if where is not None and not where(*x):
            return 0.0
        size = 1.0
        for (_, slope), v in zip(sides, u):
            size *= slope(v)
        try:
            out = g(*x) * size
        except _TROUBLE as problem:
            raise ValueError(f"the function has no value at {tuple(float(f'{v:.6g}') for v in x)}: {problem}") from None
        if out != out:
            raise ValueError("the function has no value somewhere in the box")
        return out
    if method == "sobol":
        if n > 21:
            raise ValueError('"sobol" works for up to 21 variables. Take "random"')
        each = 1 << (count // 16).bit_length() - 1       # Sobol's points are most even for a power of 2
        means = [fsum(map(value, _sobol(each, n, rng))) / each for _ in range(16)]
        return MonteCarloEstimate(*_summed(means), 16 * each, 15)
    uniform = rng.random

    def point():
        while True:                                      # 0 can be the place of something infinite
            u = [uniform() for _ in range(n)]
            if all(u):
                return u
    if method == "random":
        return MonteCarloEstimate(*_summed([value(point()) for _ in range(count)]), count)
    if method == "antithetic":
        pairs = []
        for _ in range(count // 2):
            u = point()
            pairs.append((value(u) + value([1 - v for v in u])) / 2)
        return MonteCarloEstimate(*_summed(pairs), 2 * len(pairs))
    if method == "vegas":
        return _vegas(value, n, count, point)
    raise ValueError('method must be "sobol", "random", "antithetic" or "vegas"')


def _vegas(value, n, count, point):
    """Lepage's method: each side is cut into 50 pieces with as many points in each, and after each round the pieces get narrower where the function is large."""
    bins, rounds = 50, 10
    edges = [[k / bins for k in range(bins + 1)] for _ in range(n)]
    each, found = max(count // rounds, 16), []
    for r in range(rounds):
        weights, values = [[0.0] * bins for _ in range(n)], []
        for _ in range(each):
            u, x, size, where = point(), [], 1.0, []
            for v, side in zip(u, edges):
                k = min(int(v * bins), bins - 1)
                wide = side[k + 1] - side[k]
                x.append(side[k] + (v * bins - k) * wide)
                size *= wide * bins
                where.append(k)
            v = value(x) * size
            values.append(v)
            for w, k in zip(weights, where):
                w[k] += v * v
        found.append(_summed(values))
        for d, w in enumerate(weights):                  # new edges, so that each piece has as much of the total
            w = [(2 * w[k] + (w[k - 1] if k else w[k]) + (w[k + 1] if k < bins - 1 else w[k])) / 4 for k in range(bins)]
            total = sum(w)
            if not total:
                continue
            w = [(v / total) ** 0.75 + 1e-6 for v in w]
            part, old, new, k, rest = sum(w) / bins, edges[d], [0.0], 0, 0.0
            for _ in range(bins - 1):
                while rest < part:
                    rest += w[k]
                    k += 1
                rest -= part
                new.append(old[k] - (old[k] - old[k - 1]) * rest / w[k - 1])
            edges[d] = new + [1.0]
    good = found[3:]                                     # the first rounds only learn
    if any(not e for _, e in good):
        m, e = _summed([v for v, _ in good])
        return MonteCarloEstimate(m, e, each * len(good))
    total = sum(e ** -2 for _, e in good)
    return MonteCarloEstimate(sum(v * e ** -2 for v, e in good) / total, total ** -0.5, each * len(good))


def _drawn(source, count):
    """count random things from a RandomVariable, a JointDistribution, a function or a list, as tuples of numbers for a function."""
    old = Num.precision
    if isinstance(source, (RandomVariable, JointDistribution)):
        try:
            Num.precision = 17
            found = source.sample(count)
        finally:
            Num.precision = old
        found = [tuple(map(float, v)) if isinstance(v, Vector) else (float(v),) for v in found]
    elif callable(source):
        found = [v if isinstance(v, tuple) else (v,) for v in source(count)]
    else:
        found = [v if isinstance(v, tuple) else (v,) for v in source]
    if len(found) < 2:
        raise ValueError("this needs at least two random values")
    return found


def monte_carlo_mean(f, source, count=10000, control=None, control_mean=None):
    """The average of a function of random things.

    Parameters
    ----------
    f : function
        What to average. It takes one value, or several if the things are tuples.
    source : RandomVariable, JointDistribution, function or list
        Where the random things come from. A function gets the count and returns a list, such as ``lambda count: X.sample(1, 100, count)`` for an ItoProcess X.
    count : int, optional
        How many.
    control : function, optional
        Another function of the same things that goes up and down with f, and whose average you know.
    control_mean : number, optional
        That average.

    Returns
    -------
    MonteCarloEstimate
        .value and .error.

    Raises
    ------
    ValueError
        If there are fewer than two values, or only one of control and control_mean is given.

    See Also
    --------
    expectation : Exact, where that is possible.
    multilevel_monte_carlo : Faster for stochastic differential equations.
    set_seed : The same random numbers each time.

    Notes
    -----
    With a control, the part of the error that both functions share is taken away. f must have a finite variance, or the error means nothing.

    Examples
    --------
    >>> set_seed(1)
    >>> X = RandomVariable.normal(0, "0.5")
    >>> monte_carlo_mean(exp, X)
    <1.1337 +- 0.0060 from 10000 points>
    >>> monte_carlo_mean(exp, X, control=lambda x: x + x**2/2, control_mean="0.125")
    <1.13193 +- 0.00054 from 10000 points>
    >>> round(exp(Num("0.125")), 5)
    1.13315
    """
    if (control is None) != (control_mean is None):
        raise ValueError("control and control_mean belong together")
    things = _drawn(source, _count_of(count, "count", 2))
    n = len(things[0])
    g = _numbers_only(f, n)
    values = [g(*x) for x in things]
    if control is not None:
        c, known = _numbers_only(control, n), float(Num(control_mean))
        others = [c(*x) for x in things]
        m, k = fsum(values) / len(values), fsum(others) / len(others)
        spread = fsum((v - k) ** 2 for v in others)
        slope = fsum((a - m) * (b - k) for a, b in zip(values, others)) / spread if spread else 0.0
        values = [a - slope * (b - known) for a, b in zip(values, others)]
    return MonteCarloEstimate(*_summed(values), len(values))


def _numbers_only(f, n):
    """f for floats, if it is a formula, or for whatever the things are."""
    fast = _fast(f, n)

    def value(*x):
        try:
            return fast(*x)
        except _TROUBLE as problem:
            raise ValueError(f"the function has no value at {x if n > 1 else x[0]}: {problem}") from None
    return value


def importance_sampling(f, density, source, count=10000, scaled=False):
    """The average of f for one distribution, with random values from another one that comes more often to where it matters.

    Parameters
    ----------
    f : function
        What to average.
    density : function or RandomVariable
        The density of the distribution that you mean.
    source : RandomVariable
        Where the random values come from. Its density must be above 0 wherever f times density isn't 0.
    count : int, optional
        How many.
    scaled : bool, optional
        True if the density is only known but for a factor. Then the weights are divided by their average.

    Returns
    -------
    MonteCarloEstimate
        .value and .error.

    Raises
    ------
    ValueError
        If all weights are 0.

    See Also
    --------
    monte_carlo_mean : Without weights.
    metropolis : If you know no distribution that is close.

    Notes
    -----
    Each value gets the weight density/(density of the source). A source with thinner tails than the density is dangerous: few values have huge weights then, and the
    error looks smaller than it is.

    Examples
    --------
    How often is a normal variable above 5? Of a million, not even one would be:

    >>> set_seed(1)
    >>> X = RandomVariable.normal()
    >>> importance_sampling(lambda x: 1 if x > 5 else 0, X, RandomVariable.normal(5, 1))
    <2.916e-07 +- 6.9e-09 from 10000 points>
    >>> float(round(probability(X > 5), 12))
    2.86652e-07
    """
    if not isinstance(source, RandomVariable):
        raise TypeError("source must be a RandomVariable")
    old, xs = Num.precision, [x for x, in _drawn(source, _count_of(count, "count", 2))]
    g = _numbers_only(f, 1)
    try:
        Num.precision = 17
        p = density.pdf if isinstance(density, RandomVariable) else density
        weights = [float(p(x)) / float(source.pdf(x)) for x in map(Num, xs)]
    finally:
        Num.precision = old
    if not any(weights):
        raise ValueError("all weights are 0, so the source never comes to where the density is")
    values = [g(x) if w else 0.0 for x, w in zip(xs, weights)]
    if not scaled:
        return MonteCarloEstimate(*_summed([v * w for v, w in zip(values, weights)]), len(xs))
    total = fsum(weights)
    m = fsum(v * w for v, w in zip(values, weights)) / total
    error = _root(fsum((w * (v - m)) ** 2 for v, w in zip(values, weights))) / total
    return MonteCarloEstimate(m, error, len(xs))


def rejection_sample(density, *ranges, count=1000, height=None, seed=None):
    """Random points with any density in a box, by throwing darts below its graph.

    Parameters
    ----------
    density : function
        A function of one or more numbers, 0 or more. It doesn't have to be divided by its total.
    *ranges : (number, number)
        The ends for each variable.
    count : int, optional
        How many points.
    height : number, optional
        A number that the density is never above. If you leave it out, it looks for the highest place itself, and can miss a narrow peak.
    seed : int, optional
        The same seed gives the same points.

    Returns
    -------
    list
        Floats, or tuples of them.

    Raises
    ------
    ValueError
        If the density is below 0 or above the height somewhere, or 0 almost everywhere.

    See Also
    --------
    metropolis : For more variables, or high and narrow peaks.
    RandomVariable : One variable, with everything that can be worked out.

    Notes
    -----
    The points are independent and have exactly the right distribution.

    Examples
    --------
    >>> points = rejection_sample(lambda x: x*(1 - x), (0, 1), count=5000, seed=1)
    >>> abs(sum(points)/5000 - 0.5) < 0.01
    True
    """
    n, rng = len(ranges), _randomness(seed)
    if not n:
        raise ValueError("give a range like (0, 1) for each variable")
    box = [(_end(a, -1), _end(b, 1)) for a, b in ranges]
    if any(not a < b or not isfinite(a) or not isfinite(b) for a, b in box):
        raise ValueError("each range needs a lower and a higher number")
    g, count = _fast(density, n), _count_of(count, "count")

    def value(x):
        v = g(*x)
        if not v >= 0:
            raise ValueError("a density can't be below 0")
        return v
    sure = height is not None
    if sure:
        top = float(_positive_number(height, "the height"))
    else:
        best, top = None, 0.0
        for u in _sobol(4096, n, rng):
            x = [a + (b - a) * v for (a, b), v in zip(box, u)]
            v = value(x)
            if v > top:
                best, top = x, v
        if best is None:
            raise ValueError("the density is 0 almost everywhere")
        size = 0.05
        while size > 1e-6:                               # up to the top from the best place
            moved = [min(max(x + size * (b - a) * rng.uniform(-1, 1), a), b) for x, (a, b) in zip(best, box)]
            v = value(moved)
            if v > top:
                best, top = moved, v
            else:
                size *= 0.95
        top *= 1.01
    out, tries = [], 0
    while len(out) < count:
        x = [a + (b - a) * rng.random() for a, b in box]
        v = value(x)
        if v > top * (1 + 1e-12):
            if sure:
                raise ValueError(f"the density is {v:.6g} somewhere, which is above the height")
            out, top = [], v * 1.1                       # what was found so far is wrong, so begin again
            continue
        if rng.random() * top < v:
            out.append(x[0] if n == 1 else tuple(x))
        tries += 1
        if tries > 100000 and len(out) * 20000 < tries:
            raise ValueError("almost no point is taken, because the density is so narrow. metropolis works better here")
    return out


def multilevel_monte_carlo(process, payoff, time, start, error, seed=None):
    """The average of a function of an ItoProcess at some time, to the error that you want, with few and many steps together (Giles).

    Parameters
    ----------
    process : ItoProcess
        The process.
    payoff : function
        A function of X at that time, or of all its variables.
    time : number
        The time.
    start : number or list
        Where the process begins.
    error : number
        The error that you want.
    seed : int, optional
        The same seed gives the same answer.

    Returns
    -------
    MonteCarloEstimate
        .value and .error, and .levels has how many paths were used with 2, 4, 8, ... steps.

    Raises
    ------
    ArithmeticError
        If more than 2**14 steps would be needed.

    See Also
    --------
    ItoProcess.expected : With a formula, where there is one.
    monte_carlo_mean : With paths that all have the same number of steps.

    Notes
    -----
    Most paths have only a few steps, which is quick but wrong. Fewer pairs of paths, with the same random pushes and twice as many steps in one of them, say how wrong
    it is. For an error e it takes about 1/e**2 steps in total, not 1/e**3.

    Examples
    --------
    >>> stock = ItoProcess.geometric("0.05", "0.2")
    >>> price = multilevel_monte_carlo(stock, lambda S: exp(-0.05)*max(S - 100, 0), 1, 100, error="0.05", seed=1)
    >>> abs(price.value - black_scholes(100, 100, 1, "0.05", "0.2").value) < 0.2
    True
    """
    goal, T = float(_positive_number(error, "the error")), float(_positive_number(time, "the time"))
    begin, rng = [float(v) for v in process._start(start)], _randomness(seed)
    step, pay, motions = process._stepper(None), _fast(payoff, process.n), range(process.motions)
    gauss = rng.gauss

    def pair(level):
        """The payoff with 2**(level + 1) steps, minus that with half as many and the same pushes."""
        n = 2 ** (level + 1)
        h = T / n
        size, fine, coarse, before = _root(h), begin, begin, None
        for k in range(n):
            w = [gauss(0.0, size) for _ in motions]
            fine = step(k * h, fine, h, w)
            if level:
                if k % 2:
                    coarse = step((k - 1) * h, coarse, 2 * h, [a + b for a, b in zip(before, w)])
                before = w
        return pay(*fine) - pay(*coarse) if level else pay(*fine)
    found = []                                           # for each level: how many, sum, sum of squares

    def more(level, count):
        n, s, q = found[level]
        try:
            for _ in range(count):
                v = pair(level)
                n, s, q = n + 1, s + v, q + v * v
        except _TROUBLE:
            raise ArithmeticError("a path came to a place where the equation or the payoff has no value") from None
        found[level] = n, s, q

    def variance(level):
        n, s, q = found[level]
        return max(q / n - (s / n) ** 2, 0.0) * n / (n - 1)
    for level in range(3):
        found.append((0, 0.0, 0.0))
        more(level, 400)
    while True:
        while True:                                      # as many on each level as makes the total work the smallest
            spread = [max(variance(k), 1e-300) for k in range(len(found))]
            total = sum(_root(v * 2 ** k) for k, v in enumerate(spread))
            wanted = [int(2 / goal ** 2 * _root(v / 2 ** k) * total) + 1 for k, v in enumerate(spread)]
            missing = [max(w - f[0], 0) for w, f in zip(wanted, found)]
            if not any(m > 0.01 * f[0] for m, f in zip(missing, found)):
                break
            for k, m in enumerate(missing):
                more(k, min(m, 9 * found[k][0]))
        left = max(abs(found[-1][1] / found[-1][0]), abs(found[-2][1] / found[-2][0]) / 2)        # about what the next levels add
        if left < goal / _root(2):
            break
        if len(found) >= 14:
            raise ArithmeticError("this needs too many steps")
        found.append((0, 0.0, 0.0))
        more(len(found) - 1, 400)
    value = sum(s / n for n, s, _ in found)
    out = MonteCarloEstimate(value, _root(sum(variance(k) / f[0] for k, f in enumerate(found)) + left ** 2 / 3), sum(n for n, _, _ in found))
    out.levels = [n for n, _, _ in found]
    return out
