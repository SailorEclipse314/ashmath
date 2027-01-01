"""Chance that helps to search: annealing, and following something that you can't see."""

from bisect import bisect_right
from itertools import accumulate

from ..calculus.optimization import Extremum
from ..core.float_functions import exp as _exp, fsum, log as _log, sqrt as _root
from ..core.num import Num
from ..stochastic_processes.chances import _count_of, _positive_number, _randomness

__all__ = ["simulated_annealing", "particle_filter", "ParticleTrack"]


def simulated_annealing(cost, change, start, steps=100000, hot=None, cold=None, seed=None):
    """Look for the best of very many things, by small random changes that also go uphill at first.

    Parameters
    ----------
    cost : function
        What should become small, a function of the thing.
    change : function
        change(x, random) returns a thing that is a bit different, and leaves x as it is. random is a generator like Python's random module, with .random(),
        .randrange(n), .sample(list, k) and so on.
    start : object
        What to begin with: a list, a tuple, a number or anything else.
    steps : int, optional
        How many changes to try.
    hot : number, optional
        The temperature at the beginning. A change that costs this much more is still taken in 37 of 100 cases. It is chosen for you if you leave it out.
    cold : number, optional
        The temperature at the end.
    seed : int, optional
        The same seed gives the same answer.

    Returns
    -------
    Extremum
        x, the best thing that was found, and value, its cost.

    Raises
    ------
    ValueError
        If the temperatures aren't positive, or hot is below cold.

    See Also
    --------
    global_minimum : For functions of a few numbers.
    metropolis : The same walk, at one temperature.
    knapsack, assignment, linear_program : Problems with exact ways to the best answer.

    Notes
    -----
    Like a metal that cools down slowly, it ends in a state with a low energy. It is rarely the very best one, but often close, and it works for almost anything.

    Examples
    --------
    The shortest way around 12 places on a circle, if you begin in a wild order:

    >>> places = [(cos(k*pi()/6), sin(k*pi()/6)) for k in range(12)]
    >>> places = [(float(x), float(y)) for x, y in places]
    >>> def length(order):
    ...     return sum(((places[a][0] - places[b][0])**2 + (places[a][1] - places[b][1])**2)**0.5 for a, b in zip(order, order[1:] + order[:1]))
    >>> def turn_a_part(order, random):
    ...     a, b = sorted(random.sample(range(12), 2))
    ...     return order[:a] + order[a:b + 1][::-1] + order[b + 1:]
    >>> best = simulated_annealing(length, turn_a_part, [0, 5, 10, 3, 8, 1, 6, 11, 4, 9, 2, 7], steps=5000, seed=1)
    >>> round(best.value, 6)
    6.211657
    """
    rng, steps = _randomness(seed), _count_of(steps, "steps", 1)
    x, now = start, float(cost(start))
    if hot is None:                                      # so that most changes for the worse are taken at first
        more, y, before = [], x, now
        for _ in range(100):
            y = change(y, rng)
            v = float(cost(y))
            more.append(abs(v - before))
            before = v
        hot = 2 * sum(more) / len(more) or 1.0
    else:
        hot = float(_positive_number(hot, "hot"))
    cold = hot / 10000 if cold is None else float(_positive_number(cold, "cold"))
    if cold > hot:
        raise ValueError("hot must be above cold")
    best, lowest, T, factor = x, now, hot, (cold / hot) ** (1 / steps)
    for _ in range(steps):
        new = change(x, rng)
        v = float(cost(new))
        if v <= now or rng.random() < _exp((now - v) / T):
            x, now = new, v
            if now < lowest:
                best, lowest = x, now
        T *= factor
    return Extremum(best, Num(f"{lowest:.12g}"))


class ParticleTrack:
    """What a cloud of particles says about something hidden, as particle_filter gives it.

    Parameters
    ----------
    means : list
        The average of the hidden thing after each signal, a float or a tuple.
    sds : list
        The standard deviations.
    log_chance : float
        The logarithm of the density of all signals, to compare models.

    See Also
    --------
    particle_filter : Makes it.

    Examples
    --------
    >>> track = particle_filter(lambda x, random: x + random.gauss(0, 1), lambda y, x: exp(-(y - x)**2/2), [1, 2, 3], lambda random: 0.0, seed=1)
    >>> track
    <track after 3 signals: now 2.3 +- 0.8>
    """

    def __init__(self, means, sds, log_chance):
        self.means, self.sds, self.log_chance = means, sds, log_chance

    def __repr__(self):
        m, s = self.means[-1], self.sds[-1]
        shown = f"{m:.2g} +- {s:.1g}" if not isinstance(m, tuple) else "(" + ", ".join(f"{a:.2g} +- {b:.1g}" for a, b in zip(m, s)) + ")"
        return f"<track after {len(self.means)} signal{'s' * (len(self.means) > 1)}: now {shown}>"


def particle_filter(move, weight, seen, start, count=1000, seed=None):
    """Follow something hidden that moves at random, from signals with errors.

    Parameters
    ----------
    move : function
        move(x, random) returns where it is one step later. random is a generator like Python's random module, with .gauss(mean, sd) and so on.
    weight : function
        weight(y, x) is the chance or the density of the signal y if it is at x.
    seen : list
        The signals, one for each step.
    start : function
        start(random) returns a random place for the beginning, one step before the first signal.
    count : int, optional
        How many particles.
    seed : int, optional
        The same seed gives the same answer.

    Returns
    -------
    ParticleTrack
        .means, .sds and .log_chance.

    Raises
    ------
    ValueError
        If no particle fits with a signal.

    See Also
    --------
    HiddenMarkovModel : Exact, for finitely many states.
    GaussianProcess : If everything is normal and nothing moves in jumps.

    Notes
    -----
    A place is a number, or a tuple of them. Many particles move like the hidden thing does. After each signal those that fit well are copied, and others vanish.

    Examples
    --------
    A ship goes 1 further each hour, more or less, and the radar is off by about 2:

    >>> def move(x, random):
    ...     return x + 1 + random.gauss(0, 0.3)
    >>> def weight(y, x):
    ...     return exp(-(y - x)**2/8)
    >>> track = particle_filter(move, weight, [2.5, 0.8, 4.1, 3.0, 6.2, 5.9, 8.4, 7.1], lambda random: random.gauss(0, 1), seed=1)
    >>> 7 < track.means[-1] < 9, track.sds[-1] < 1.2
    (True, True)
    """
    from .averages import _fast
    from ..core.expressions import _arity
    rng, count, seen = _randomness(seed), _count_of(count, "count", 2), list(seen)
    if not seen:
        raise ValueError("give at least one signal")
    cloud = [start(rng) for _ in range(count)]
    several = isinstance(cloud[0], tuple)
    simple = not several and all(isinstance(y, (int, float, Num)) for y in seen) and _arity(weight) == 2
    chance = _fast(weight, 2) if simple else lambda y, x: float(weight(y, x))
    means, sds, total = [], [], 0.0
    for k, y in enumerate(seen):
        cloud = [move(x, rng) for x in cloud]
        y = float(y) if simple else y
        weights = [chance(y, x) for x in cloud]
        size = fsum(weights)
        if not size > 0:
            raise ValueError(f"no particle fits with signal number {k + 1}. More of them can help, or a larger error")
        total += _log(size / count)
        columns = list(zip(*cloud)) if several else [cloud]
        m = [fsum(w * v for w, v in zip(weights, c)) / size for c in columns]
        s = [_root(fsum(w * (v - a) ** 2 for w, v in zip(weights, c)) / size) for c, a in zip(columns, m)]
        means.append(tuple(m) if several else m[0])
        sds.append(tuple(s) if several else s[0])
        ends, first = list(accumulate(weights)), rng.random()      # evenly spaced picks, which add the least chance
        cloud = [cloud[min(bisect_right(ends, (first + i) / count * ends[-1]), count - 1)] for i in range(count)]
    return ParticleTrack(means, sds, total)
