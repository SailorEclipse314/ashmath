"""Random walks on the whole numbers and on grids."""

from fractions import Fraction

from ..core.functions import pi, sqrt
from ..core.num import Num
from .chances import _as_number, _checked_chances, _count_of, _Digits, _done, _Picker, _randomness, _short, _solve, _to_num

__all__ = ["RandomWalk", "lattice_return_chance"]


class RandomWalk:
    """Someone who starts at 0 and goes on by a random whole number at each step.

    Parameters
    ----------
    steps : dict, optional
        The chance of each step, ``{1: "1/2", -1: "1/2"}`` if you leave it out.

    Raises
    ------
    ValueError
        If the chances don't add up to 1, or a step isn't a whole number.

    See Also
    --------
    BrownianMotion : What it looks like from far away.
    MarkovChain.random_walk : A walk on a graph.
    lattice_return_chance : Walks in two, three and more dimensions.
    RandomWalkSimulation : Many of them, to watch.

    Notes
    -----
    The answers are exact fractions if the chances are.

    Examples
    --------
    >>> walk = RandomWalk()
    >>> walk.after(4)
    {-4: Fraction(1, 16), -2: Fraction(1, 4), 0: Fraction(3, 8), 2: Fraction(1, 4), 4: Fraction(1, 16)}
    >>> walk.first_returns(6)
    [Fraction(0, 1), Fraction(1, 2), Fraction(0, 1), Fraction(1, 8), Fraction(0, 1), Fraction(1, 16)]

    Roulette, with one of 37 numbers against you: the chance to win 10 before you lose 10, and to ever be 10 ahead:

    >>> roulette = RandomWalk({1: "18/37", -1: "19/37"})
    >>> print(f"{float(roulette.chance_before(10, -10)):.4}, {roulette.ever_reaches(10):.4}")
    0.368, 0.5824
    """

    def __init__(self, steps=None):
        steps = {1: Fraction(1, 2), -1: Fraction(1, 2)} if steps is None else steps
        if not isinstance(steps, dict):
            raise TypeError('steps must be a dict of steps and their chances, like {1: "1/2", -1: "1/2"}')
        values, found = _checked_chances([_as_number(p) for p in steps.values()]), {}
        for k, p in zip(steps, values):
            k = _whole(k)
            found[k] = found.get(k, p * 0) + p
        self.steps = {k: p for k, p in sorted(found.items()) if p}
        self._zero = values[0] * 0

    @property
    def mean(self):
        """How far it goes in one step on average."""
        return _done(sum((k * p for k, p in self.steps.items()), self._zero))

    @property
    def variance(self):
        """The variance of one step."""
        with _Digits():
            m = sum((k * p for k, p in self.steps.items()), self._zero)
            out = sum(((k - m) ** 2 * p for k, p in self.steps.items()), self._zero)
        return _done(out)

    def _moved(self, now):
        out = {}
        for x, v in now.items():
            for k, p in self.steps.items():
                out[x + k] = out.get(x + k, self._zero) + v * p
        return out

    def after(self, n):
        """The chance of each place after n steps, as a dict."""
        now = {0: self._zero + 1}
        with _Digits():
            for _ in range(_count_of(n, "n")):
                now = self._moved(now)
        return {x: _done(now[x]) for x in sorted(now)}

    def returns(self, n):
        """The chances to be at 0 after 1, 2, ..., n steps, as a list."""
        now, out = {0: self._zero + 1}, []
        with _Digits():
            for _ in range(_count_of(n, "n")):
                now = self._moved(now)
                out.append(now.get(0, self._zero))
        return [_done(v) for v in out]

    def first_returns(self, n):
        """The chances to be back at 0 for the first time after 1, 2, ..., n steps, as a list."""
        return self.first_passage(0, n)

    def first_passage(self, place, n):
        """The chances to be at a place for the first time after 1, 2, ..., n steps, as a list."""
        place, now, out = _whole(place), {0: self._zero + 1}, []
        with _Digits():
            for _ in range(_count_of(n, "n")):
                now = self._moved(now)
                out.append(now.pop(place, self._zero))
        return [_done(v) for v in out]

    def maximum(self, n):
        """The chance of each highest place in the first n steps, as a dict. The start counts too, so it is 0 or more."""
        now = {(0, 0): self._zero + 1}
        with _Digits():
            for _ in range(_count_of(n, "n")):
                new = {}
                for (x, top), v in now.items():
                    for k, p in self.steps.items():
                        key = x + k, max(top, x + k)
                        new[key] = new.get(key, self._zero) + v * p
                now = new
            out = {}
            for (_, top), v in now.items():
                out[top] = out.get(top, self._zero) + v
        return {x: _done(out[x]) for x in sorted(out)}

    def _between(self, high, low, right):
        """Solves v(x) = (average of v after a step) + right for the places between, with v = 1 at high or beyond if right is 0."""
        high, low = _whole(high), _whole(low)
        if not low < 0 < high:
            raise ValueError("one place must be above 0 and the other one below")
        if set(self.steps) == {0}:
            raise ValueError("this walk never moves")
        inside = range(low + 1, high)
        A = [[self._zero] * len(inside) for _ in inside]
        b = [self._zero + right for _ in inside]
        for i, x in enumerate(inside):
            A[i][i] = A[i][i] + 1
            for k, p in self.steps.items():
                if low < x + k < high:
                    A[i][x + k - low - 1] = A[i][x + k - low - 1] - p
                elif x + k >= high and not right:
                    b[i] = b[i] + p
        return _solve(A, b)[-low - 1]

    def chance_before(self, high, low):
        """The chance to get to high or beyond before it gets to low or beyond."""
        with _Digits():
            out = self._between(high, low, 0)
        return _done(out)

    def time_between(self, high, low):
        """How many steps it takes on average to get to one of these two places or beyond."""
        with _Digits():
            out = self._between(high, low, 1)
        return _done(out)

    def ever_reaches(self, place):
        """The chance to get to a place some time, for walks that can't jump over it: they go by at most 1 in its direction."""
        place = _whole(place)
        if place == 0:
            return Num(1)
        up = place > 0
        chances = {k if up else -k: _to_num(p) for k, p in self.steps.items()}
        if max(chances) > 1:
            raise ValueError("this walk can jump over the place")
        if max(chances) < 1:
            return Num(0)
        mean = sum((k * p for k, p in chances.items()), Num(0))
        if mean >= -Num(10) ** (5 - Num.precision):
            return Num(1)
        with _Digits():
            # The chance x to get one further is the root below 1 of x = p1 + p0*x + p(-1)*x**2 + ...
            x, small = Num(0), Num(10) ** -(Num.precision - 5)
            for _ in range(500):
                value = sum((p * x ** (1 - k) for k, p in chances.items()), Num(0))
                slope = sum(((1 - k) * p * x ** -k for k, p in chances.items() if k < 1), Num(0))
                step = (value - x) / (1 - slope)
                x += step
                if abs(step) < small:
                    break
            out = x ** abs(place)
        return out + 0

    def simulate(self, n, seed=None):
        """A random walk: the places after 0, 1, ..., n steps, as a list."""
        rng, steps, x, out = _randomness(seed), list(self.steps), 0, [0]
        pick = _Picker(self.steps.values())
        for _ in range(_count_of(n, "n")):
            x += steps[pick(rng)]
            out.append(x)
        return out

    def __repr__(self):
        shown = ", ".join(f"{k:+} with chance {_short(p)}" for k, p in list(self.steps.items())[:5])
        return f"<random walk: {shown}{', ...' * (len(self.steps) > 5)}>"


def _whole(k):
    if isinstance(k, bool) or Num(k) != int(Num(k)):
        raise ValueError("steps and places must be whole numbers")
    return int(Num(k))


def lattice_return_chance(dimensions):
    """The chance that a random walk on a grid ever comes back to where it started (Pólya).

    Parameters
    ----------
    dimensions : int
        1 for a line, 2 for a square grid, 3 for a cubic one, and so on. Each step goes to one of the neighbors.

    Returns
    -------
    Num
        The chance: 1 in one and two dimensions. For 4 and more dimensions it has 15 digits.

    Raises
    ------
    ValueError
        If dimensions isn't a whole number of 1 or more.

    See Also
    --------
    RandomWalk : One dimension, with any steps.

    Notes
    -----
    A drunk man finds his way home, but a drunk bird may be lost for ever.

    Examples
    --------
    >>> [round(lattice_return_chance(d), 10) for d in (1, 2, 3, 4)]
    [Num('1'), Num('1'), Num('0.3405373296'), Num('0.1932016732')]
    """
    d = _count_of(dimensions, "dimensions", 1)
    if d <= 2:
        return Num(1)
    if d == 3:                                           # Watson's integral
        from ..special.gamma_family import gamma
        with _Digits():
            visits = sqrt(Num(6)) / (32 * pi() ** 3)
            for k in (1, 5, 7, 11):
                visits *= gamma(Num(k) / 24)
            out = 1 - 1 / visits
        return out + 0
    # The visits are the integral of (exp(-t) I0(t))**d * d over t from 0 to inf. For large t the function is a series in 1/t.
    from ..calculus.integrals import integral
    from ..special.bessel import besseli
    from ..core.functions import exp
    with _Digits(0):
        Num.precision = 30
        far = Num(60)
        near = integral(0, far, lambda t: (exp(-t) * besseli(0, t)) ** d, precision=20)
        series, c = [Num(1)], Num(1)
        for k in range(1, 25):
            c = c * (2 * k - 1) ** 2 / (8 * k)
            series.append(c)
        power = [Num(1)] + [Num(0)] * 24
        for _ in range(d):
            power = [sum((power[i] * series[k - i] for i in range(k + 1)), Num(0)) for k in range(25)]
        s = Num(d) / 2
        tail = sum((c * far ** (1 - s - k) / (s + k - 1) for k, c in enumerate(power)), Num(0)) / (2 * pi()) ** s
        out = 1 - 1 / (d * (near + tail))
    return Num(f"{out:.15}")
