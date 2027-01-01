"""Brownian motion that you can look at more and more closely, without changing what you saw before."""

from bisect import bisect_left

from ..core.float_functions import sqrt as _root
from ..core.matrix import Matrix
from ..core.num import Num
from ..stochastic_processes.chances import _count_of, _positive_number, _randomness

__all__ = ["BrownianPath"]


class BrownianPath:
    """One random path of Brownian motion, or of several together. It can be looked up at any time, and it remembers what it was.

    Parameters
    ----------
    motions : int, optional
        How many Brownian motions.
    seed : int, optional
        The same seed gives the same path, if you look at the same times in the same order.
    correlation : number or Matrix, optional
        How they belong together: a number for two motions, or the matrix of all correlations.

    Raises
    ------
    ValueError
        If there is no Brownian motion with these correlations.

    See Also
    --------
    solve_sde : Solves an equation along such a path.
    BrownianMotion : Chances and formulas.

    Notes
    -----
    Between two times where it is known, a Brownian motion is a Brownian bridge: normal, around the straight line. So new values can be drawn that fit to the old ones.
    That is how an equation can be solved with smaller and smaller steps for the same noise.

    Examples
    --------
    >>> W = BrownianPath(seed=1)
    >>> W(0), W(1) == W(1)
    (0.0, True)
    >>> before = W(1)
    >>> between = W(0.5)
    >>> W(1) == before
    True
    >>> two = BrownianPath(2, seed=1, correlation="0.9")
    >>> len(two(3))
    2
    """

    def __init__(self, motions=1, seed=None, correlation=None):
        self.motions = m = _count_of(motions, "motions", 1)
        self._rng = _randomness(seed)
        self._times, self._values = [0.0], [(0.0,) * m]
        self._mix = None
        if correlation is not None:
            if isinstance(correlation, (Matrix, list, tuple)):
                rows = correlation.entries if isinstance(correlation, Matrix) else correlation
                rows = [[float(Num(v)) for v in row] for row in rows]
            else:
                rows = [[1.0, float(Num(correlation))], [float(Num(correlation)), 1.0]]
            self._mix = _half(rows, m)

    def _mixed(self, z):
        return z if self._mix is None else [sum([a * b for a, b in zip(row, z)]) for row in self._mix]

    def at(self, times):
        """The values at many times, which must be in order, as a list of tuples of floats."""
        gauss, motions, known, values = self._rng.gauss, range(self.motions), self._times, self._values
        new_times, new_values, out, k = [], [], [], 0
        last, here = 0.0, values[0]
        for t in times:
            if not t >= last:
                raise ValueError("the times must be in order, and not below 0")
            while k < len(known) and known[k] <= t:
                last, here = known[k], values[k]
                new_times.append(last)
                new_values.append(here)
                k += 1
            if t > last:
                z = self._mixed([gauss(0.0, 1.0) for _ in motions])
                if k < len(known):
                    after, part = known[k], (t - last) / (known[k] - last)
                    size = _root(part * (after - t))
                    here = tuple([a + part * (b - a) + size * v for a, b, v in zip(here, values[k], z)])
                else:
                    size = _root(t - last)
                    here = tuple([a + size * v for a, v in zip(here, z)])
                last = t
                new_times.append(t)
                new_values.append(here)
            out.append(here)
        self._times, self._values = new_times + known[k:], new_values + values[k:]
        return out

    def __call__(self, t):
        t = float(_positive_number(t, "the time", zero=True))
        k = bisect_left(self._times, t)
        here = self._values[k] if k < len(self._times) and self._times[k] == t else self.at([t])[0]
        return here[0] if self.motions == 1 else here

    def __repr__(self):
        return f"<{'a path' if self.motions == 1 else f'{self.motions} paths'} of Brownian motion, known at {len(self._times)} time{'s' * (len(self._times) > 1)}>"


def _half(rows, m):
    """L with L times its transpose = the matrix of correlations (Cholesky)."""
    if len(rows) != m or any(len(r) != m for r in rows) or any(abs(rows[i][j] - rows[j][i]) > 1e-12 for i in range(m) for j in range(m)) or \
            any(abs(rows[i][i] - 1) > 1e-12 for i in range(m)):
        raise ValueError(f"the correlations need a symmetric {m} x {m} matrix with 1 on the diagonal")
    L = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1):
            rest = rows[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if rest < -1e-12:
                    raise ValueError("there are no motions with these correlations")
                L[i][i] = _root(max(rest, 0.0))
            elif L[j][j] > 1e-9:
                L[i][j] = rest / L[j][j]
            elif abs(rest) > 1e-9:
                raise ValueError("there are no motions with these correlations")
    return L
