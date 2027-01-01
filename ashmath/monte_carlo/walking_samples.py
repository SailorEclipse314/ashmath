"""Random points from any density, by walks that come more often to where it is large."""

from ..calculus.float_code import _float_function, _NoCode, _outputs, _slopes_of, _TROUBLE
from ..core.expressions import _arity
from ..core.float_functions import exp as _exp, fsum, isfinite, log as _log, sqrt as _root
from ..core.num import Num
from ..core.vector import Vector
from ..probability_theory.random_variables import RandomVariable
from ..stochastic_processes.chances import _as_number, _count_of, _positive_number, _randomness, _to_num
from .averages import MonteCarloEstimate

__all__ = ["metropolis", "hamiltonian_sample", "gibbs_sample", "SampledChain", "gelman_rubin"]


class SampledChain:
    """Random points from a walk, which depend on those before them, as metropolis gives them.

    Parameters
    ----------
    points : list
        The points in their order: numbers, or tuples of them.
    accepted : float, optional
        Which part of the steps was taken.

    Raises
    ------
    ValueError
        If there are fewer than four points.

    See Also
    --------
    metropolis, hamiltonian_sample, gibbs_sample : Make them.
    gelman_rubin : Do several of them agree?

    Notes
    -----
    Points that are close in the walk are alike. So 1000 of them say as much as .effective_size() independent ones, and .mean() has the error that goes with that.

    Examples
    --------
    >>> chain = metropolis(lambda x: -x**2/2, 0, seed=1)
    >>> chain
    <chain of 10000 points, worth 2179 independent ones>
    >>> chain.mean()
    <0.026 +- 0.021 from 10000 points>
    """

    def __init__(self, points, accepted=None):
        self.points, self.accepted = list(points), accepted
        if len(self.points) < 4:
            raise ValueError("this needs at least four points")
        self.n = len(self.points[0]) if isinstance(self.points[0], tuple) else None

    def __len__(self):
        return len(self.points)

    def __iter__(self):
        return iter(self.points)

    def __getitem__(self, k):
        return self.points[k]

    def _values(self, f):
        """f of the points as floats. f can also be the number of a variable."""
        if f is None:
            if self.n is not None:
                raise ValueError("the points have several numbers, so say which: a number from 0, or a function of all")
            return self.points
        if isinstance(f, int) and not isinstance(f, bool):
            return [p[f] for p in self.points]
        return [float(f(*p)) for p in self.points] if self.n is not None else [float(f(p)) for p in self.points]

    def autocorrelation(self, lag, f=None):
        """How much points are alike that are this many steps apart: 1 if they are the same, 0 if they don't depend on each other. f is the number of a variable, or a
        function of the points."""
        return _likeness(self._values(f), _count_of(lag, "lag"))

    def correlation_time(self, f=None):
        """How many steps it takes until a point is about independent."""
        return len(self.points) / self.effective_size(f)

    def effective_size(self, f=None):
        """How many independent points would say as much about the average. With several variables and without f, for the one that is worst."""
        if f is None and self.n is not None:
            return min(self.effective_size(k) for k in range(self.n))
        values = self._values(f)
        n = len(values)
        m = fsum(values) / n
        rest = [v - m for v in values]
        spread = fsum(v * v for v in rest)
        if not spread:
            return float(n)
        total, last = -1.0, float("inf")
        for k in range(0, n - 1, 2):                     # Geyer: the sums of two neighbors go down and stay above 0
            pair = (_product(rest, k) + _product(rest, k + 1)) / spread
            if pair <= 0:
                break
            last = min(pair, last)
            total += 2 * last
        return min(n / max(total, 1e-3), float(n) * 5)

    def mean(self, f=None):
        """The average as a MonteCarloEstimate, of a variable or of a function of the points. With several variables and without f, a list with one for each."""
        if f is None and self.n is not None:
            return [self.mean(k) for k in range(self.n)]
        values = self._values(f)
        m = fsum(values) / len(values)
        spread = fsum((v - m) ** 2 for v in values) / (len(values) - 1)
        return MonteCarloEstimate(m, _root(spread / self.effective_size(f if f is not None else None)), len(values))

    def sd(self, f=None):
        """The standard deviation of a variable, or of a function of the points."""
        values = self._values(f)
        m = fsum(values) / len(values)
        return _root(fsum((v - m) ** 2 for v in values) / (len(values) - 1))

    def interval(self, level="0.95", f=None):
        """The two ends between which this part of the points is, with as many below as above."""
        rest = float((1 - _to_num(_as_number(level))) / 2)
        if not 0 < rest < 0.5:
            raise ValueError("the level must be between 0 and 1")
        values = sorted(self._values(f))
        last = len(values) - 1
        return values[round(rest * last)], values[round((1 - rest) * last)]

    def __repr__(self):
        return f"<chain of {len(self.points)} points, worth {self.effective_size():.0f} independent ones>"


def _product(rest, lag):
    return fsum([a * b for a, b in zip(rest, rest[lag:])]) if lag else fsum([a * a for a in rest])


def _likeness(values, lag):
    m = fsum(values) / len(values)
    rest = [v - m for v in values]
    spread = _product(rest, 0)
    return _product(rest, lag) / spread if spread else 1.0


def gelman_rubin(chains, f=None):
    """Do several chains from different starts agree? Close to 1 if they do.

    Parameters
    ----------
    chains : list of SampledChain
        At least two chains with the same number of points.
    f : int or function, optional
        The number of a variable, or a function of the points, if they have several numbers.

    Returns
    -------
    float
        How much larger the spread of all points together is than that inside the chains. Above 1.01 they should be longer.

    Raises
    ------
    ValueError
        If there are fewer than two chains, or they have different lengths.

    See Also
    --------
    SampledChain.effective_size : How much one of them is worth.

    Notes
    -----
    Each chain is cut into two halves, so that also a slow drift shows (Gelman and Rubin's R).

    Examples
    --------
    >>> good = [metropolis(lambda x: -x**2/2, x, count=5000, seed=x + 9) for x in (-3, 0, 3)]
    >>> gelman_rubin(good) < 1.01
    True

    Two peaks that are far apart, where no walk finds the other one:

    >>> peaks = lambda x: -(abs(x) - 20)**2
    >>> gelman_rubin([metropolis(peaks, x, count=1000, seed=1) for x in (-20, 20)]) > 10
    True
    """
    parts = []
    for chain in chains:
        values = chain._values(f)
        half = len(values) // 2
        parts += [values[:half], values[-half:]]
    if len(parts) < 4 or len({len(p) for p in parts}) != 1:
        raise ValueError("this needs at least two chains with the same number of points")
    n, means = len(parts[0]), [fsum(p) / len(p) for p in parts]
    inside = fsum(fsum((v - m) ** 2 for v in p) / (n - 1) for p, m in zip(parts, means)) / len(parts)
    m = fsum(means) / len(means)
    between = fsum((v - m) ** 2 for v in means) / (len(means) - 1)
    if not inside:
        return float("inf") if between else 1.0
    return _root(((n - 1) / n * inside + between) / inside)


def _log_function(f, n):
    """f for a list of floats. Where it has no value, the density is 0."""
    trees = _outputs(f, n)
    code = None
    if trees is not None and len(trees) == 1:
        try:
            code = _float_function(trees, n)
        except _NoCode:
            pass

    def value(x):
        try:
            v = code(*x)[0] if code else f(*x)
            v = float("-inf") if v is None else float(v)
        except _TROUBLE:
            return float("-inf")
        return v if v == v else float("-inf")
    return value, trees


def _beginning(start, f):
    x = [float(Num(v)) for v in start] if isinstance(start, (list, tuple, Vector)) else [float(Num(start))]
    if _arity(f) not in (0, len(x)):
        raise ValueError(f"the function has {_arity(f)} variables, so the start needs as many numbers")
    return x, isinstance(start, (list, tuple, Vector))


def metropolis(log_density, start, count=10000, warmup=None, step=None, seed=None):
    """Random points from any density, by a random walk that rather goes up than down (Metropolis).

    Parameters
    ----------
    log_density : function
        The logarithm of the density, as a function of one or more numbers. A constant that is added doesn't matter, so you don't have to know the total. Where it has
        no value or gives -inf or None, the density is 0.
    start : number or list
        Where the walk begins. The density must be above 0 there.
    count : int, optional
        How many points.
    warmup : int, optional
        How many steps are left out at the beginning, a quarter of count if you leave it out. In them it also learns how far to go.
    step : number or list, optional
        How far it goes in each direction, if it shouldn't learn that.
    seed : int, optional
        The same seed gives the same points.

    Returns
    -------
    SampledChain
        .points, .mean(), .interval() and so on.

    Raises
    ------
    ValueError
        If the density is 0 at the start.

    See Also
    --------
    hamiltonian_sample : Better for many variables, if the density is smooth.
    gibbs_sample : If you know each variable when the others are given.
    posterior : One unknown number, without chance.
    rejection_sample : Independent points, for a few variables.

    Notes
    -----
    A step to where the density is larger is always taken, others with the chance new/old. In the long run the walk is at each place as often as the density says. If
    there are several peaks far apart, it can stay at one. Start from different places and use gelman_rubin to see that.

    Examples
    --------
    What are the mean and the standard deviation behind these data?

    >>> data = [4.1, 5.2, 6.3, 4.8, 5.6, 5.0]
    >>> def log_density(m, s):
    ...     if s <= 0:
    ...         return None
    ...     return -len(data)*ln(s) - sum((x - m)**2 for x in data)/(2*s**2)
    >>> chain = metropolis(log_density, [5, 1], count=5000, seed=1)
    >>> round(chain.mean(0).value, 1), 0.6 < chain.mean(1).value < 1.4
    (5.2, True)
    """
    x, several = _beginning(start, log_density)
    n, count = len(x), _count_of(count, "count", 4)
    value, _ = _log_function(log_density, n)
    now, rng = value(x), _randomness(seed)
    if now == float("-inf"):
        raise ValueError("the density is 0 at the start")
    if now == float("inf"):
        raise ValueError("the density is infinite at the start")
    warmup = max(count // 4, 200) if warmup is None else _count_of(warmup, "warmup")
    gauss, uniform = rng.gauss, rng.random
    if step is not None:
        sizes = [float(_positive_number(v, "the step")) for v in (step if isinstance(step, (list, tuple)) else [step] * n)]
        if len(sizes) != n:
            raise ValueError("step needs a number for each variable")
        L = [[sizes[i] if i == j else 0.0 for j in range(i + 1)] for i in range(n)]
    else:
        L = [[0.1 * (abs(x[i]) or 1.0) if i == j else 0.0 for j in range(i + 1)] for i in range(n)]
    scale, goal, taken, points = 1.0, 0.44 if n == 1 else 0.3 if n < 5 else 0.24, 0, []
    middle, spread = list(x), [[0.0] * n for _ in range(n)]
    seen = 0
    for k in range(warmup + count):
        z = [gauss(0.0, scale) for _ in range(n)]
        new = [v + sum([a * b for a, b in zip(row, z)]) for v, row in zip(x, L)]
        there = value(new)
        chance = 1.0 if there >= now else _exp(there - now) if there > float("-inf") else 0.0
        if chance == 1.0 or uniform() < chance:
            x, now = new, there
            taken += k >= warmup
        if k >= warmup:
            points.append(tuple(x) if several else x[0])
        elif step is None:                               # learn the size, and in the second part the shape (Haario). Rounded, so that every computer gets the same
            scale *= _exp((round(chance, 6) - goal) * min(1.0, 8.0 / _root(k + 1)))
            if k >= warmup // 4:
                seen += 1
                before = [v - m for v, m in zip(x, middle)]
                middle = [m + d / seen for m, d in zip(middle, before)]
                after = [v - m for v, m in zip(x, middle)]
                for i in range(n):
                    for j in range(i + 1):
                        spread[i][j] += before[i] * after[j]
                if k == warmup // 2 or k == warmup * 3 // 4:
                    root = _lower([[v / seen for v in row] for row in spread])
                    if root is not None:
                        L, scale = root, 2.4 / _root(n)
    return SampledChain(points, taken / count)


def _lower(C):
    """Cholesky's root of a symmetric matrix, given by its lower half, or None."""
    L = []
    for i, row in enumerate(C):
        new = []
        for j in range(i):
            new.append((row[j] - sum(a * b for a, b in zip(new, L[j]))) / L[j][j])
        rest = row[i] * (1 + 1e-9) - sum(a * a for a in new)
        if not rest > 1e-12 * abs(row[i]) or not isfinite(rest):
            return None
        L.append(new + [_root(rest)])
    return L


def hamiltonian_sample(log_density, start, count=2000, warmup=None, length=None, seed=None):
    """Random points from a smooth density, by a ball that rolls over its hills (Hamiltonian Monte Carlo).

    Parameters
    ----------
    log_density : function
        The logarithm of the density, without if statements, because its slopes are needed. A constant that is added doesn't matter.
    start : number or list
        Where it begins.
    count : int, optional
        How many points.
    warmup : int, optional
        How many points are left out at the beginning, half of count if you leave it out. In them it learns how large the steps can be.
    length : int, optional
        At most how many small steps the ball rolls for each point, 40 if you leave it out.
    seed : int, optional
        The same seed gives the same points.

    Returns
    -------
    SampledChain
        .points, .mean(), .interval() and so on.

    Raises
    ------
    ValueError
        If the density is 0 at the start, or it can't be written as a formula.

    See Also
    --------
    metropolis : For any density.
    Hamiltonian : The mechanics behind it.

    Notes
    -----
    Each time the ball gets a push in a random direction. With minus the logarithm as its height, it rolls far, but the energy stays almost the same, so nearly all
    points are taken. The next point has little to do with the one before.

    Examples
    --------
    Two variables that almost lie on a line:

    >>> narrow = lambda x, y: -x**2/2 - 50*(y - x)**2
    >>> chain = hamiltonian_sample(narrow, [0, 0], seed=1)
    >>> chain.effective_size() > 4*metropolis(narrow, [0, 0], count=2000, seed=1).effective_size()
    True
    """
    x, several = _beginning(start, log_density)
    n, count, rng = len(x), _count_of(count, "count", 4), _randomness(seed)
    value, trees = _log_function(log_density, n)
    if trees is None or len(trees) != 1:
        raise ValueError("this needs a density that can be written as a formula. metropolis works for others")
    try:
        slopes = _float_function(_slopes_of(trees, n)[0], n)
    except _NoCode:
        raise ValueError("the slopes of this function can't be worked out here. metropolis works without them") from None
    warmup, most = max(count // 2, 200) if warmup is None else _count_of(warmup, "warmup"), 40 if length is None else _count_of(length, "length", 1)
    now = value(x)
    if not isfinite(now):
        raise ValueError("the density must be above 0 at the start, and finite")
    sizes, gauss = [1.0] * n, rng.gauss

    def roll(x, p, h, steps):
        """The leapfrog method. None if it falls out of where the density is."""
        try:
            g = slopes(*x)
            for _ in range(steps):
                p = [a + h / 2 * s * b for a, s, b in zip(p, sizes, g)]
                x = [a + h * s * b for a, s, b in zip(x, sizes, p)]
                g = slopes(*x)
                p = [a + h / 2 * s * b for a, s, b in zip(p, sizes, g)]
        except _TROUBLE:
            return None
        return x, p
    h, points, taken = 0.1, [], 0
    # Nesterov's averaging finds the step for which 8 of 10 points are taken (Hoffman and Gelman)
    behind, smooth, center, count_h, learned = 0.0, _log(h), _log(10 * h), 0, []
    for k in range(warmup + count):
        p = [gauss(0.0, 1.0) for _ in range(n)]
        steps = rng.randint(max(most // 2, 1), most)
        found, chance = roll(x, p, h, steps), 0.0
        if found is not None:
            new, q = found
            there = value(new)
            gain = there - now + (sum(v * v for v in p) - sum(v * v for v in q)) / 2
            chance = (1.0 if gain >= 0 else _exp(gain)) if there > float("-inf") and gain == gain else 0.0
        if chance and rng.random() < chance:
            x, now = new, there
            taken += k >= warmup
        if k >= warmup:
            points.append(tuple(x) if several else x[0])
            continue
        count_h += 1
        behind += (0.8 - round(chance, 6) - behind) / (count_h + 10)
        here = center - _root(count_h) / 0.05 * behind
        smooth += count_h ** -0.75 * (here - smooth)
        h = _exp(max(min(here, 50.0), -50.0))
        if k >= warmup // 5:
            learned.append(x)
        if k == warmup // 2 and len(learned) > 20:       # the size of each variable, and then the step again
            means = [sum(v) / len(learned) for v in zip(*learned)]
            spread = [_root(sum((a - m) ** 2 for a in v) / len(learned)) for v, m in zip(zip(*learned), means)]
            if all(s > 0 for s in spread):
                sizes = spread
                h, behind, count_h = 0.1, 0.0, 0
                smooth, center = _log(h), _log(10 * h)
        if k == warmup - 1:
            h = _exp(max(min(smooth, 50.0), -50.0))
    return SampledChain(points, taken / count)


def gibbs_sample(conditionals, start, count=2000, warmup=None, seed=None):
    """Random points for several variables, by drawing one after the other while the rest stays as it is (Gibbs).

    Parameters
    ----------
    conditionals : list of function
        One for each variable. It gets the values of all variables and returns the distribution of this one when the others are known, as a RandomVariable. It can also
        return a random number itself.
    start : list
        Where it begins.
    count : int, optional
        How many points.
    warmup : int, optional
        How many points are left out at the beginning, a tenth of count if you leave it out.
    seed : int, optional
        The same as set_seed(seed) before.

    Returns
    -------
    SampledChain
        .points, .mean(), .interval() and so on.

    Raises
    ------
    ValueError
        If the start doesn't have a number for each function.

    See Also
    --------
    metropolis : If you only know the density.
    IsingModel.simulate : Spins, in this way.

    Examples
    --------
    Two normal variables with the correlation 0.8:

    >>> one = lambda x, y: RandomVariable.normal(0.8*y, 0.6)
    >>> other = lambda x, y: RandomVariable.normal(0.8*x, 0.6)
    >>> chain = gibbs_sample([one, other], [0, 0], seed=1)
    >>> abs(chain.mean(lambda x, y: x*y).value - 0.8) < 0.15
    True
    """
    from ..statistics.samples import set_seed
    x = [float(Num(v)) for v in start]
    if len(x) != len(conditionals) or not x:
        raise ValueError("the start needs a number for each function")
    if seed is not None:
        set_seed(seed)
    count, points, old = _count_of(count, "count", 4), [], Num.precision
    warmup = count // 10 if warmup is None else _count_of(warmup, "warmup")
    try:
        Num.precision = 17
        for k in range(warmup + count):
            for i, f in enumerate(conditionals):
                v = f(*x)
                x[i] = float(v.sample(1)[0] if isinstance(v, RandomVariable) else v)
            if k >= warmup:
                points.append(tuple(x))
    finally:
        Num.precision = old
    return SampledChain(points)
