"""A pulse of light that runs into glass, water or metal, step by step."""

from array import array

from ..core import float_functions as floats
from ..core.num import Num
from .electromagnetism import Medium
from .given import to_si, whole

__all__ = ["simulate_light"]


class _LightRun:
    """What simulate_light gives: the electric field, a function of x and t."""

    def __init__(self, shots, times, dx, weights):
        self._shots, self._times, self._dx, self._weights = shots, times, dx, weights

    def __repr__(self):
        return f"<electric field for x from 0 to {self.length:.4} m and t from 0 to {self.time:.4} s>"

    @property
    def length(self):
        """How far x goes, in m."""
        return Num(self._dx * (len(self._weights) - 1))

    @property
    def time(self):
        """How far t goes, in s."""
        return Num(self._times[-1])

    def _shot(self, t):
        """The two stored times around t, and how far t is between them."""
        t, last = float(to_si(t, "s", "the time")), self._times[-1]
        if not 0 <= t <= last * (1 + 1e-12):
            raise ValueError(f"the time must be from 0 to {last:.4g} s")
        step = self._times[1]
        k = min(int(t / step), len(self._times) - 2)
        return self._shots[k], self._shots[k + 1], t / step - k

    def __call__(self, x, t):
        """The electric field at a place in m and a time in s."""
        x = float(to_si(x, "m", "the place")) / self._dx
        if not 0 <= x <= (len(self._weights) - 1) * (1 + 1e-12):
            raise ValueError(f"the place must be from 0 to {self.length:.4} m")
        i = min(int(x), len(self._weights) - 2)
        a, b, part = self._shot(t)
        left, right = (a[k] + (b[k] - a[k]) * part for k in (i, i + 1))
        return Num(left + (right - left) * (x - i))

    def energy(self, low, high, t):
        """The part of the energy at the start that is between two places at a time.

        Parameters
        ----------
        low, high : str, Quantity or number
            The two places, in m.
        t : str, Quantity or number
            The time, in s.

        Returns
        -------
        Num
            From 0 to 1. It is worked out from the electric field, so it is right only while no two
            pulses are on top of each other there.
        """
        low, high = (float(to_si(x, "m", "a place")) / self._dx for x in (low, high))

        def total(shot, a, b):
            return sum(w * e * e for k, (w, e) in enumerate(zip(self._weights, shot)) if a <= k <= b)
        a, b, part = self._shot(t)
        now = b if part > 0.5 else a
        return Num(total(now, low, high) / total(self._shots[0], 0, len(self._weights)))


def simulate_light(pulse, length, time, epsilon_r=1, conductivity=0, points=1000):
    """Solve Maxwell's equations for light that goes along x through different materials.

    Parameters
    ----------
    pulse : function
        The electric field at the start in V/m, a function of x in m. It moves to larger x.
    length : str, Quantity or number
        The light can be from x = 0 to here, in m. It leaves at both ends and doesn't come back.
    time : str, Quantity or number
        How long to go on, in s.
    epsilon_r : function or number, optional
        The relative permittivity at x, 1 or more. It is the square of the index of refraction.
    conductivity : function or number, optional
        The conductivity at x, in S/m. Light gets weaker there.
    points : int, optional
        How many places to use. There should be 20 or more in each wavelength.

    Returns
    -------
    result
        The electric field in V/m: call it with x in m and t in s. ``.energy(low, high, t)`` gives the
        part of the energy that is between two places.

    Raises
    ------
    ValueError
        If epsilon_r is below 1, or the pulse is 0 everywhere.

    See Also
    --------
    solve_maxwell : In all three directions, in one material.
    thin_films : How much light layers reflect, exactly.

    Notes
    -----
    This is the method of Yee: the electric and the magnetic field take turns, and each gives the next step
    of the other. It uses 16-digit numbers. The error gets about 4 times smaller with twice the points,
    or 2 times where the material jumps.

    Examples
    --------
    A pulse meets glass with an index of 1.5 at x = 2 m. 4% of it comes back:

    >>> glass = lambda x: 2.25 if x > 2 else 1
    >>> light = simulate_light(lambda x: exp(-(x - 1)**2/0.01), 4, "7 ns", glass)
    >>> f"{light.energy(0, 2, '7 ns'):.2}"
    '0.04'
    """
    length, time = to_si(length, "m", "the length", above=0), to_si(time, "s", "the time", above=0)
    n = whole(points, "points", 10)
    empty = Medium()
    dx = float(length) / n
    dt = dx / float(empty.speed)
    steps = max(2, floats.ceil(float(time) / dt))

    def at(f, x):
        return float(Num(f(Num(x)) if callable(f) else f))
    eps = [at(epsilon_r, i * dx) for i in range(n + 1)]
    if min(eps) < 1:
        raise ValueError("epsilon_r must be 1 or more")
    loss = [at(conductivity, i * dx) * dt / (2 * float(empty.epsilon) * e) for i, e in enumerate(eps)]
    if min(loss) < 0:
        raise ValueError("the conductivity can't be negative")
    keep, gain = [(1 - s) / (1 + s) for s in loss], [1 / (e * (1 + s)) for e, s in zip(eps, loss)]
    E = [at(pulse, i * dx) for i in range(n + 1)]
    if not any(E):
        raise ValueError("the pulse is 0 everywhere")
    # H, times 377 ohms, is half a place and half a step away from E, and follows from a pulse
    # that moves to the right.
    index = [e ** 0.5 for e in eps]
    H = [index[i] * at(pulse, (i + 0.5 + 0.5 / index[i]) * dx) for i in range(n)]
    ends = [(1 / index[k] - 1) / (1 / index[k] + 1) for k in (0, n)]
    every = max(1, steps // 400)
    steps += -steps % every
    shots, times = [array("d", E)], [0.0]
    for step in range(1, steps + 1):
        H = [h - (b - a) for h, a, b in zip(H, E, E[1:])]
        inside = [k * e - g * (b - a) for k, e, g, a, b in zip(keep[1:], E[1:], gain[1:], H, H[1:])]
        first = E[1] + ends[0] * (inside[0] - E[0])
        last = E[-2] + ends[1] * (inside[-1] - E[-1])
        E = [first, *inside, last]
        if step % every == 0:
            shots.append(array("d", E))
            times.append(step * dt)
    return _LightRun(shots, times, dx, eps)
