"""Motions step by step, with steps that are symplectic maps themselves."""

from ..calculus.float_code import _float_function, _NoCode, _TROUBLE
from ..core.expressions import _diff
from ..core.num import Num
from ..core.vector import Vector
from ..physics.hamiltonian import _is_zero, Hamiltonian
from ..physics.lagrangian import _constants, _in_order

__all__ = ["symplectic_flow", "SymplecticPath"]


def _shares(order):
    """The lengths of the steps of order 2 that make one step of a higher order (Yoshida, and Suzuki for 4)."""
    if order == 2:
        return [1.0]
    if order == 4:
        a = 0.41449077179437573714                        # 1/(4 - 4**(1/3))
        return [a, a, 1 - 4 * a, a, a]
    b = [0.78451361047755726382, 0.23557321335935813368, -1.17767998417887100695]
    return b + [1 - 2 * sum(b)] + b[::-1]


class SymplecticPath:
    """The motion that `symplectic_flow` works out.

    See Also
    --------
    symplectic_flow : How to get one.

    Notes
    -----
    ``.times`` are the times and ``.points`` the coordinates and momenta there, each a Vector, in the order of ``.names``. ``.energies`` has the value of H at
    each of them.

    Examples
    --------
    >>> path = symplectic_flow(lambda q, p: (p**2 + q**2)/2, [1, 0], time=10, steps=100)
    >>> path
    <motion of q, p until t = 10 in 100 steps, energy right to 3.6e-7>
    >>> len(path.points), abs(path.end[0] - cos(10)) < 1e-4
    (101, True)
    """

    def __init__(self, names, times, points, energies):
        self.names, self._times, self._points, self._energies, self._made = names, times, points, energies, {}

    def __repr__(self):
        return (f"<motion of {', '.join(self.names)} until t = {Num(self._times[-1])} in {len(self._times) - 1} steps, "
                f"energy right to {float(self.energy_error()):.1e}>").replace("e-0", "e-")

    def _once(self, name, make):
        if name not in self._made:
            self._made[name] = make()
        return self._made[name]

    @property
    def times(self):
        """The times."""
        return self._once("times", lambda: [Num(t) for t in self._times])

    @property
    def points(self):
        """The coordinates and momenta at each time."""
        return self._once("points", lambda: [Vector(list(x)) for x in self._points])

    @property
    def end(self):
        """The last point."""
        return Vector(list(self._points[-1]))

    @property
    def energies(self):
        """The value of H at each time."""
        return self._once("energies", lambda: [Num(v) for v in self._energies])

    def energy_error(self):
        """How far the energy ever gets from its first value."""
        return Num(max(abs(v - self._energies[0]) for v in self._energies))

    def __getitem__(self, name):
        """All values of one coordinate or momentum, such as path["q"], or of the time t."""
        if name == "t":
            return self.times
        if name not in self.names:
            raise KeyError(f"there is no {name}, only t, {', '.join(self.names)}")
        k = self.names.index(name)
        return [Num(x[k]) for x in self._points]


def symplectic_flow(H, start, time, steps=1000, order=4, pairs=None, constants=None):
    """Work out a motion with steps that keep the symplectic form, so that the energy stays right for a very long time.

    Parameters
    ----------
    H : function or Hamiltonian
        The energy, a function of coordinates, momenta and constants. It can't depend on the time.
    start : list or dict
        The coordinates and then the momenta at the start, or their values by name.
    time : number
        How long. It can be negative.
    steps : int, optional
        How many steps.
    order : {4, 2, 6}, optional
        How fast the error goes down with shorter steps: like the length of a step to this power.
    pairs : str, optional
        Which momentum goes with which coordinate, as for Hamiltonian.
    constants : dict, optional
        The values of the constants, like {"m": 1}.

    Returns
    -------
    SymplecticPath
        All points of the motion.

    Raises
    ------
    ArithmeticError
        If the steps are too long, or the motion goes to infinity.
    ValueError
        If the arguments don't fit together.

    See Also
    --------
    Hamiltonian.solve : With as many digits as you like, for shorter times.
    SymplecticManifold.flow : For other forms than the standard one.

    Notes
    -----
    Other methods lose or gain a bit of energy with each step, and after many steps planets fall into the sun. A symplectic step is the exact motion of a
    slightly different energy, so the error goes up and down but doesn't grow. If H is a function of the momenta plus one of the coordinates, a step moves them
    in turn (leapfrog). Otherwise it is the implicit midpoint rule. It calculates with floats.

    Examples
    --------
    A planet with a long orbit, 100 times around the sun:

    >>> planet = lambda x, y, px, py: (px**2 + py**2)/2 - 1/sqrt(x**2 + y**2)
    >>> path = symplectic_flow(planet, [1, 0, 0, 1.2], time=1500, steps=30000)
    >>> path.energy_error() < 1e-6
    True

    An energy that isn't such a sum:

    >>> path = symplectic_flow(lambda q, p: (q**2 + 1)*(p**2 + 1)/2, [0, 2], time=100, steps=5000)
    >>> path.energy_error() < 1e-5
    True
    """
    system = H if isinstance(H, Hamiltonian) else Hamiltonian(H, pairs)
    if system._t is not None:
        raise ValueError("H must not depend on the time")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a whole number, 1 or more")
    if order not in (2, 4, 6):
        raise ValueError("order must be 2, 4 or 6")
    names, n = system.coordinates + system.momenta, len(system.coordinates)
    x = [float(Num(v).real) for v in _in_order(start, names, "start")]
    span, values = Num(time), _constants(constants, system.constants)
    if not span.is_real() or not span:
        raise ValueError("time must be a real number that isn't 0")
    tree = system._numbered(system._tree, values)         # variable 0 is the time, which isn't there
    slopes = [_diff(tree, {}, k + 1) for k in range(2 * n)]
    separate = all(_is_zero(_diff(slopes[i], {}, n + j + 1), 2 * n + 1) for i in range(n) for j in range(n))
    try:
        energy = _float_function([tree], 2 * n + 1)
        pull = _float_function([-t for t in slopes[:n]], 2 * n + 1)
        speed = _float_function(slopes[n:], 2 * n + 1)
    except _NoCode:
        raise ValueError("H has a function that this can't work with, or complex numbers") from None
    h = float(span) / steps
    shares = [h * c for c in _shares(order)]
    step = _leapfrog(pull, speed, shares, n) if separate else _midpoint(pull, speed, shares, n)
    times, points, energies = [0.0], [tuple(x)], []
    try:
        energies.append(energy(0.0, *x)[0])
        for k in range(steps):
            x = step(x)
            times.append(h * (k + 1))
            points.append(tuple(x))
            energies.append(energy(0.0, *x)[0])
            if not abs(energies[-1]) < 1e100:
                raise OverflowError
    except _TROUBLE:
        raise ArithmeticError(f"this breaks down at about t = {times[-1]:.6g}. Take more steps, or a shorter time") from None
    times[-1] = float(span)
    return SymplecticPath(names, times, points, energies)


def _leapfrog(pull, speed, shares, n):
    # half a step for the momenta, a whole one for the coordinates, half a step for the momenta. Halves that meet are put together
    halves = [a / 2 + b / 2 for a, b in zip([0.0] + shares, shares + [0.0])]

    def step(x):
        q, p = list(x[:n]), list(x[n:])
        for k, half in enumerate(halves):
            p = [a + half * f for a, f in zip(p, pull(0.0, *q, *p))]
            if k < len(shares):
                q = [a + shares[k] * v for a, v in zip(q, speed(0.0, *q, *p))]
        return q + p
    return step


def _midpoint(pull, speed, shares, n):
    def step(x):
        for h in shares:
            middle = x
            for _ in range(100):
                slopes = speed(0.0, *middle) + pull(0.0, *middle)
                new = [a + h / 2 * v for a, v in zip(x, slopes)]
                off = max(abs(a - b) for a, b in zip(new, middle))
                middle = new
                if off <= 1e-15 * max(1.0, *map(abs, new)):
                    break
            else:
                if off > 1e-12 * max(1.0, *map(abs, middle)):
                    raise OverflowError
            x = [2 * m - a for m, a in zip(middle, x)]
        return x
    return step
