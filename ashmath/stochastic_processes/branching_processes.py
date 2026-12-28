"""Families that grow or die out."""

from math import lcm

from ..core.expressions import _Formula, _K, _simplify, Expr
from ..core.num import Num
from ..probability_theory.random_variables import RandomVariable
from .chances import _as_number, _checked_chances, _count_of, _Digits, _done, _Picker, _randomness, _short, _to_num

__all__ = ["BranchingProcess"]


class BranchingProcess:
    """A family in which everyone has a random number of children, independent of the others (Galton and Watson).

    Parameters
    ----------
    children : dict, list or RandomVariable
        The chance of each number of children: ``{0: "1/4", 2: "3/4"}``, or a list for 0, 1, 2, and so on, or a RandomVariable such as
        ``RandomVariable.poisson(2)``.

    Raises
    ------
    ValueError
        If the chances don't add up to 1, or a number of children isn't a whole number of 0 or more.

    See Also
    --------
    BirthDeathProcess : With births and deaths at any time.

    Notes
    -----
    The family dies out for sure if the average number of children is 1 or less, unless everyone has exactly one. In all other cases the chance is the smallest x with
    f(x) = x, where f is the generating function of the chances.

    It works for neutrons, for how a virus spreads, and for family names.

    Examples
    --------
    >>> family = BranchingProcess({0: "1/4", 1: "1/4", 2: "1/2"})
    >>> family.mean, family.extinction_chance()
    (Num('1.25'), Num('0.5'))
    >>> family.generating_function()
    lambda z: (2*z**2 + z + 1)/4
    >>> [family.extinct_by(n) for n in (1, 2)]
    [Num('0.25'), Num('0.34375')]
    >>> virus = BranchingProcess(RandomVariable.poisson(2))
    >>> round(virus.extinction_chance(), 10)
    Num('0.20318787')
    """

    def __init__(self, children):
        self._chances = None
        if isinstance(children, RandomVariable):
            self._X = children
            if not children.is_discrete():
                raise ValueError("the number of children must be a whole number")
            low = children.support()[0]
            if Num(low) < 0:
                raise ValueError("the number of children can't be below 0")
            self._f = children.probability_generating_function()
        else:
            pairs = list(children.items()) if isinstance(children, dict) else list(enumerate(children))
            values = _checked_chances([_as_number(p) for _, p in pairs])
            found = {}
            for (k, _), p in zip(pairs, values):
                k = _count_of(k, "the number of children")
                found[k] = found.get(k, p * 0) + p
            self._chances = {k: p for k, p in sorted(found.items()) if p}
            self._X = RandomVariable({k: _to_num(p) for k, p in self._chances.items()})
            z, tree = Expr("x", 0), _K(0)
            bottom = 1 if isinstance(values[0], Num) else lcm(*(p.denominator for p in self._chances.values()))
            for k, p in self._chances.items():
                tree = tree + _to_num(p * bottom) * z ** k if k else tree + _to_num(p * bottom)
            self._f = _Formula(_simplify(tree) / bottom if bottom > 1 else _simplify(tree), ["z"])

    @property
    def mean(self):
        """How many children there are on average."""
        return self._X.mean()

    @property
    def variance(self):
        """The variance of the number of children."""
        return self._X.variance()

    def generating_function(self):
        """The sum of the chance of k children times z**k, as a function of z."""
        return self._f

    def _at(self, z):
        if self._chances is None:
            return Num(self._f(z))
        return sum((_to_num(p) * z ** k for k, p in self._chances.items()), Num(0))

    def extinction_chance(self, start=1):
        """The chance that the family dies out some time, if it begins with this many."""
        start, m = _count_of(start, "start"), self.mean
        if start == 0:
            return Num(1)
        if not self._at(Num(0)):
            return Num(0)
        if m <= 1:
            return Num(1)
        from ..calculus.derivatives import derivative
        slope = derivative(self._f)
        with _Digits():
            x, small = Num(0), Num(10) ** -(Num.precision - 5)
            for _ in range(500):                         # Newton's method from 0 never goes too far, since f bends upward
                step = (self._at(x) - x) / (1 - Num(slope(x)))
                x = x + step
                if abs(step) < small:
                    break
            out = x ** start
        return out + 0

    def extinct_by(self, generation, start=1):
        """The chance that nobody is left in this generation. The start is generation 0."""
        with _Digits():
            x = Num(0) if start else Num(1)
            for _ in range(_count_of(generation, "the generation")):
                x = self._at(x)
            out = x ** _count_of(start, "start")
        return out + 0

    def generation_mean(self, n, start=1):
        """How many there are on average in generation n."""
        return start * self.mean ** _count_of(n, "n")

    def generation_variance(self, n, start=1):
        """The variance of the size of generation n."""
        n, m, v = _count_of(n, "n"), self.mean, self.variance
        if m == 1:
            return start * n * v
        with _Digits():
            out = start * v * m ** (n - 1) * (m ** n - 1) / (m - 1) if n else Num(0)
        return out + 0

    def _table(self, size):
        """The chances of 0 to size - 1 children."""
        if self._chances is not None:
            zero = next(iter(self._chances.values())) * 0
            return [self._chances.get(k, zero) for k in range(size)]
        return [self._X.pmf(k) for k in range(size)]

    def generation_chances(self, n, most, start=1):
        """The chances that generation n has 0, 1, ..., most members, as a list. They are exact if the chances of the children are."""
        size, table = _count_of(most, "most") + 1, None
        n, start = _count_of(n, "n"), _count_of(start, "start")
        with _Digits():
            # f_n(z) = f(f_(n-1)(z)) up to z**most. Here the constant part isn't 0, so all powers matter.
            zero = self._table(1)[0] * 0
            now = [zero + (k == 1) for k in range(size)]
            if self._chances is None:
                top = int(self._X.quantile(Num(10) ** -(Num.precision), upper=True)) + 5
                table = self._table(top + 1)
            else:
                table = self._table(max(self._chances) + 1)
            for _ in range(n):
                out = [zero] * size
                for p in reversed(table):
                    out = _times(out, now, size)
                    out[0] = out[0] + p
                now = out
            total = [zero + (k == 0) for k in range(size)]
            for _ in range(start):
                total = _times(total, now, size)
        return [_done(v) for v in total]

    def total_chances(self, most, start=1):
        """The chances that the whole family ever has 0, 1, ..., most members, as a list (Otter and Dwass). They add up to less than 1 if it can grow for ever."""
        most, start = _count_of(most, "most"), _count_of(start, "start", 1)
        with _Digits():
            table = self._table(most + 1)
            power, out = [table[0] * 0 + (k == 0) for k in range(most + 1)], [table[0] * 0]
            for n in range(1, most + 1):
                power = _times(power, table, most + 1)
                out.append(power[n - start] * start / n if n >= start else table[0] * 0)
        return [_done(v) for v in out]

    def simulate(self, generations, start=1, seed=None, most=1000000):
        """The sizes of the generations of a random family, as a list. It stops when nobody is left, or when there are more than most."""
        rng, now = _randomness(seed), _count_of(start, "start")
        if self._chances is not None:
            values, chances = list(self._chances), list(self._chances.values())
        else:
            top = int(self._X.quantile(Num("1e-12"), upper=True)) + 1
            values, chances = list(range(top + 1)), self._table(top + 1)
        pick, out = _Picker(chances), [now]
        for _ in range(_count_of(generations, "generations")):
            if not 0 < now <= most:
                break
            now = sum(values[pick(rng)] for _ in range(now))
            out.append(now)
        return out

    def __repr__(self):
        return f"<branching process with {_short(self.mean)} child{'' if self.mean == 1 else 'ren'} on average>"


def _times(a, b, size):
    """The product of two power series up to z**(size - 1)."""
    out = [a[0] * 0] * size
    for i, v in enumerate(a[:size]):
        if v:
            for j, w in enumerate(b[:size - i]):
                if w:
                    out[i + j] = out[i + j] + v * w
    return out
