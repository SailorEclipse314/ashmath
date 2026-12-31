"""Differential equations that are split into slices of time."""

from ..core.expressions import _arity
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector
from ..parallel_computing.many_cores import parallel_map

__all__ = ["parareal", "PararealRun"]


class _Steps:
    """Runge-Kutta's method of order 4 for y' = f(t, y), with so many steps from one time to another."""

    def __init__(self, f, count, digits):
        self.f, self.count, self.digits = f, count, digits

    def slope(self, t, y):
        out = self.f(t, *y)
        out = list(out) if isinstance(out, (Vector, list, tuple)) else [out]
        if len(out) != len(y):
            raise ValueError(f"f returns {len(out)} numbers, but there are {len(y)} unknowns")
        return [Num(v) for v in out]

    def __call__(self, a, b, y):
        old, Num.precision = Num.precision, self.digits
        try:
            h, t = (b - a) / self.count, a
            for k in range(self.count):
                k1 = self.slope(t, y)
                k2 = self.slope(t + h / 2, [v + h / 2 * s for v, s in zip(y, k1)])
                k3 = self.slope(t + h / 2, [v + h / 2 * s for v, s in zip(y, k2)])
                t = a + (k + 1) * h
                k4 = self.slope(t, [v + h * s for v, s in zip(y, k3)])
                y = [v + h / 6 * (p + 2 * q + 2 * r + s) for v, p, q, r, s in zip(y, k1, k2, k3, k4)]
            return y
        finally:
            Num.precision = old


class PararealRun:
    """The solution of a differential equation at the ends of the slices of time. `parareal` makes it.

    Parameters
    ----------
    times : list of Num
        The ends of the slices.
    history : list of list
        The values there after the rough start and after each round.
    changes : list of Num
        How much the values changed at most in each round.
    fine, coarse : int
        How many steps there are in a slice.
    converged : bool
        Did they settle?

    See Also
    --------
    parareal : Makes it.

    Examples
    --------
    >>> run = parareal(lambda t, y: -y, 1, 0, 2, slices=8)
    >>> run.rounds, run.values[-1]
    (3, 0.135335283236701)
    """

    def __init__(self, times, history, changes, fine, coarse, converged):
        self.times, self.history, self.changes, self.fine, self.coarse, self.converged = times, history, changes, fine, coarse, converged

    @property
    def values(self):
        """The solution at each of the times: numbers, or Vectors for several unknowns."""
        return self.history[-1]

    @property
    def rounds(self):
        """How many rounds it took."""
        return len(self.changes)

    @property
    def speedup(self):
        """How many times as fast this is as the fine steps one after the other, if each slice has a processor and sending costs nothing."""
        slices = len(self.times) - 1
        return Num(slices * self.fine) / (slices * self.coarse + self.rounds * (self.fine + slices * self.coarse))

    def __repr__(self):
        n = self.rounds
        return f"<{len(self.times) - 1} slices of time, {n} round{'s' * (n != 1)}, last change {self.changes[-1]:.2}>"


def parareal(f, initial, t0, t1, slices=16, fine=100, coarse=1, precision=10, rounds=None):
    """Solve a differential equation on many processors at the same time, although each moment depends on the one before.

    Parameters
    ----------
    f : function
        The right side of y' = f(t, y), or f(t, y1, y2, ...), which returns a Vector then.
    initial : number or list
        The values at t0.
    t0, t1 : number
        The start and the end.
    slices : int, optional
        Into how many slices the time is cut.
    fine : int, optional
        How many steps each slice gets in the end.
    coarse : int, optional
        How many steps it gets in the rough solution.
    precision : int, optional
        It stops when nothing changes by more than ``10**-precision``, or that times the largest value.
    rounds : int, optional
        It gives up after so many. After as many rounds as slices the answer is always that of the fine steps.

    Returns
    -------
    PararealRun
        With .times, .values, .rounds and .speedup.

    Raises
    ------
    ValueError
        If f doesn't fit the initial values, or a number of steps is below 1.

    See Also
    --------
    solve_ode : With all digits, on one core.
    parallel_map : What it runs the slices with.

    Notes
    -----
    A rough solution gives each slice a value to start from. Then all slices are worked out with fine steps at once, and another rough pass carries the corrections along. It
    settles on what the fine steps would give one after the other. All steps are those of Runge and Kutta, of order 4.

    Smooth motions that lose energy settle in a few rounds. Waves and long swings need more, so there the speedup is small.

    Examples
    --------
    >>> run = parareal(lambda t, y: y*cos(t), 1, 0, 6, slices=12)
    >>> run
    <12 slices of time, 3 rounds, last change 7.6e-12>
    >>> abs(run.values[-1] - exp(sin(6))) < Num("1e-9")
    True
    >>> round(run.speedup, 2)
    3.45
    """
    if not callable(f):
        raise TypeError("parareal needs a function, like lambda t, y: -y")
    several = isinstance(initial, (list, tuple, Vector))
    y = [Num(v) for v in initial] if several else [Num(initial)]
    if _arity(f) not in (0, 1 + len(y)):
        raise ValueError(f"f must take t and {len(y)} unknown{'s' * (len(y) != 1)}, but it takes {_arity(f)} numbers")
    slices, fine, coarse, precision = [_whole_number(v, name) for v, name in ((slices, "slices"), (fine, "fine"), (coarse, "coarse"), (precision, "precision"))]
    if min(slices, fine, coarse, precision) < 1:
        raise ValueError("slices, fine, coarse and precision must be 1 or more")
    rounds = slices if rounds is None else min(_whole_number(rounds, "rounds"), slices)
    digits = precision + 10
    rough, exact = _Steps(f, coarse, digits), _Steps(f, fine, digits)
    old, Num.precision = Num.precision, digits
    try:
        t0, t1 = Num(t0), Num(t1)
        times = [t0 + (t1 - t0) * k / slices for k in range(slices + 1)]
        values = [y]
        for a, b in zip(times, times[1:]):
            values.append(rough(a, b, values[-1]))
        guesses, history, changes = values[1:], [values], []
        converged = False
        while not converged and len(changes) < rounds:
            done = len(changes)                              # the slices before this one are final
            better = parallel_map(exact, times[done:-1], times[done + 1:], values[done:-1])
            new, now = values[:done + 1], []
            for k in range(done, slices):
                guess = rough(times[k], times[k + 1], new[k])
                new.append([g + b - old_guess for g, b, old_guess in zip(guess, better[k - done], guesses[k])])
                now.append(guess)
            guesses = guesses[:done] + now
            changes.append(max(abs(u - v) for x, z in zip(new, values) for u, v in zip(x, z)))
            size = max(max(abs(v) for x in new for v in x), Num(1))
            values = new
            history.append(values)
            converged = changes[-1] <= size * Num(10) ** -precision or len(changes) == slices
    finally:
        Num.precision = old
    kept = min(old, precision + 5)
    Num.precision = kept
    try:
        history = [[Vector([v + 0 for v in x]) if several else x[0] + 0 for x in line] for line in history]
        return PararealRun([t + 0 for t in times], history, [c + 0 for c in changes], fine, coarse, converged)
    finally:
        Num.precision = old
