"""Three and more bodies that attract each other."""

from ..constants.physical import gravitational_constant, PhysicalConstant
from ..core.expressions import _CantWrite, Expr
from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.state import _wanted
from ..core.vector import Vector
from ..calculus.roots import find_root
from ..differential_equations.ode import solve_ode
from ..linear_algebra.eigen import eigenvalues
from .lagrangian import _Along, _si, Motion
from .orbits import _plain, _pull
from .quantities import Quantity

__all__ = ["RestrictedThreeBody", "NBodySystem"]


def _gravity(places, pulls, k, axes):
    """The acceleration of body k, from the places of all bodies and their G*M."""
    out = [Num(0)] * axes
    for j, pull in enumerate(pulls):
        if j != k and pull:
            gap = [b - a for a, b in zip(places[k], places[j])]
            square = gap[0] * gap[0]
            for d in gap[1:]:
                square = square + d * d
            share = pull / (square * sqrt(square))
            out = [a + d * share for a, d in zip(out, gap)]
    return out


def _three(v, what):
    v = v if isinstance(v, Vector) else Vector([_si(p) for p in v])
    if len(v) not in (2, 3):
        raise ValueError(f"{what} needs 2 or 3 parts")
    return v if len(v) == 3 else Vector(list(v) + [0])


class RestrictedThreeBody:
    """Two bodies on circles around each other, and a third one that is too light to move them, such as a
    spacecraft between the Earth and the Moon.

    Parameters
    ----------
    m1, m2 : number, str or CelestialBody
        The masses of the two: numbers, names such as "earth" and "moon", or masses with units.

    Raises
    ------
    ValueError
        If a mass isn't positive.

    See Also
    --------
    NBodySystem : Any number of bodies, which all move.
    Orbit : Only one center.

    Notes
    -----
    The axes turn with the two bodies, so that these stay in place on the x axis: the first one at -mu, and the
    second one at 1 - mu, with their center of mass at 0. .mu is the second mass divided by both.

    The unit of length is the distance between the two, and in the unit of time they go around once in
    2 pi. So multiply lengths by the distance, and times by the period divided by 2 pi.

    Examples
    --------
    >>> system = RestrictedThreeBody("earth", "moon")
    >>> f"{system.mu:.6}"
    '0.0121506'
    >>> f"{system.lagrange_points()['L1'][0]:.6}"
    '0.836915'
    """

    def __init__(self, m1, m2):
        masses = [_pull(m)[0] for m in (m1, m2)]
        if _pull(m1)[1] != _pull(m2)[1]:
            raise ValueError("give both masses with units, or none")
        self.mu = masses[1] / (masses[0] + masses[1])

    def __repr__(self):
        return f"<RestrictedThreeBody: mu={self.mu:.6}>"

    def _push(self, x, y, z):
        """The slopes of the effective potential, with the other sign: gravity and the centrifugal force."""
        mu = self.mu
        r1 = (x + mu)**2 + y*y + z*z
        r2 = (x - 1 + mu)**2 + y*y + z*z
        a, b = (1 - mu) / (r1 * sqrt(r1)), mu / (r2 * sqrt(r2))
        return x - a * (x + mu) - b * (x - 1 + mu), y - (a + b) * y, -(a + b) * z

    def effective_potential(self, x, y, z=0):
        """The potential energy of gravity and of the centrifugal force together, for each unit of mass.

        Examples
        --------
        >>> RestrictedThreeBody(1, 1).effective_potential(0, 0)
        Num('-2')
        """
        mu = self.mu
        return -(x*x + y*y) / 2 - (1 - mu) / sqrt((x + mu)**2 + y*y + z*z) - mu / sqrt((x - 1 + mu)**2 + y*y + z*z)

    def lagrange_points(self):
        """The five places where the third body can stay.

        Returns
        -------
        dict
            A Vector for each of "L1" (between the two), "L2" (behind the second one), "L3" (behind the
            first one), and "L4" and "L5", which form triangles with equal sides with them. L4 goes ahead of
            the second body.

        Examples
        --------
        >>> RestrictedThreeBody(1, 1).lagrange_points()["L1"]
        Vector(0, 0)
        """
        mu, old = self.mu, Num.precision
        Num.precision = old + 10
        try:
            def push(x):
                return self._push(x, Num(0), Num(0))[0]
            tiny = Num(10) ** -8 * mu
            spots = [find_root(push, (-mu + tiny, 1 - mu - tiny)), find_root(push, (1 - mu + tiny, Num(2))),
                     find_root(push, (Num(-2), -mu - tiny * tiny))]
            places = [[x, Num(0)] for x in spots]
            high = sqrt(Num(3)) / 2
            places += [[Num(1) / 2 - mu, high], [Num(1) / 2 - mu, -high]]
        finally:
            Num.precision = old
        small = Num(10) ** -old
        return {f"L{k + 1}": Vector([Num(0) if abs(v) < small else v + 0 for v in place])
                for k, place in enumerate(places)}

    def is_stable(self, point):
        """Does something stay near a Lagrange point if it is pushed a little?

        L1, L2 and L3 are never stable. L4 and L5 are if the first body is more than 24.96 times as heavy as the
        second one, or the other way around.

        Parameters
        ----------
        point : str
            "L1" to "L5".

        Returns
        -------
        bool
            Whether it is stable.

        Raises
        ------
        ValueError
            If there is no such point.

        Examples
        --------
        >>> system = RestrictedThreeBody("sun", "jupiter")
        >>> system.is_stable("L1"), system.is_stable("L4")
        (False, True)
        """
        if point not in ("L1", "L2", "L3", "L4", "L5"):
            raise ValueError("the points are L1, L2, L3, L4 and L5")
        return point in ("L4", "L5") and 27 * self.mu * (1 - self.mu) < 1

    def growth(self, point):
        """How fast something moves away from a Lagrange point, or swings around it, in the plane.

        Parameters
        ----------
        point : str
            "L1" to "L5".

        Returns
        -------
        list of Num
            Four eigenvalues. A real one above 0 is how fast a small distance grows, and an imaginary one is
            the angular frequency of a swing.

        Raises
        ------
        ValueError
            If there is no such point.

        Examples
        --------
        >>> [f"{v:.4}" for v in RestrictedThreeBody("earth", "moon").growth("L1") if v.is_real() and v > 0]
        ['2.932']
        """
        self.is_stable(point)
        x, y = self.lagrange_points()[point]
        mu, old = self.mu, Num.precision
        Num.precision = old + 10
        try:
            xx, xy, yy = Num(1), Num(0), Num(1)
            for m, d in ((1 - mu, x + mu), (mu, x - 1 + mu)):
                r = sqrt(d * d + y * y)
                xx += m * (3 * d * d / r**5 - 1 / r**3)
                yy += m * (3 * y * y / r**5 - 1 / r**3)
                xy += 3 * m * d * y / r**5
            found = eigenvalues(Matrix([[0, 0, 1, 0], [0, 0, 0, 1], [xx, xy, 0, 2], [xy, yy, -2, 0]]))
            found = [v for pair in found for v in ([pair[0]] * pair[1] if isinstance(pair, tuple) else [pair])]
        finally:
            Num.precision = old
        return [v + 0 for v in found]

    def jacobi(self, position, velocity=(0, 0, 0)):
        """The Jacobi constant, which stays the same along every path.

        Parameters
        ----------
        position, velocity : Vector or list
            Two or three parts each, in the axes that turn.

        Returns
        -------
        Num
            Minus twice the effective potential, minus the square of the speed. The third body can't get to
            places where this would need a speed below 0.

        Examples
        --------
        >>> RestrictedThreeBody(1, 1).jacobi([0, 0])
        Num('4')
        """
        r, v = _three(position, "the position"), _three(velocity, "the velocity")
        return -2 * self.effective_potential(*r) - v.dot(v)

    def solve(self, position, velocity=(0, 0, 0), t0=0, precision=15):
        """Work out how the third body moves.

        Parameters
        ----------
        position, velocity : Vector or list
            Two or three parts each at the start, in the axes that turn.
        t0 : number, optional
            The time at the start.
        precision : int, optional
            How many significant digits you want.

        Returns
        -------
        Motion
            With two parts, the motion has the names x and y, and with three also z.

        Raises
        ------
        ArithmeticError
            When you call it for a time after a collision.

        Examples
        --------
        An orbit that comes back to its start after 17 time units, found by R. Arenstorf for the Apollo
        flights:

        >>> system = RestrictedThreeBody("0.987722529", "0.012277471")
        >>> path = system.solve([0.994, 0], [0, "-2.00158510637908252240537862224"])
        >>> f"{path('17.0652165601579625588917206249')[0]:.8}"
        '0.994'
        """
        r = position if isinstance(position, Vector) else Vector([_si(p) for p in position])
        flat = len(r) == 2 and len(velocity) == 2 or len(r) == 2 and not any(velocity)
        r, v = _three(r, "the position"), _three(velocity, "the velocity")
        n = 2 if flat else 3

        def slopes(t, *state):
            x, y = state[:2]
            u, w = state[n:n + 2]
            z = Num(0) if flat else state[2]
            a, b, c = self._push(x, y, z)
            return Vector([a + 2 * w, b - 2 * u] + ([] if flat else [c]))
        slopes._names = ["t"] + [f"x{i}" for i in range(2 * n)]
        solution = solve_ode(slopes, _si(t0), list(r)[:n] + list(v)[:n], precision=precision)
        solution.problem.may_be_stiff = False
        names = ["x", "y", "z"][:n]
        names += [name + "'" for name in names]

        def work_out(f):
            return lambda t, state: Num(f(*state))
        return Motion(solution, names, n, work_out)


class NBodySystem:
    """Bodies that attract each other, such as the sun with planets, or a cluster of stars.

    Parameters
    ----------
    masses : list
        The masses. They can also be names such as "sun" and "earth".
    positions, velocities : list
        A place and a velocity for each body at t = 0, with two or three parts each.
    G : number, optional
        The gravitational constant. Without it that is 1, or the real one if something has a unit.
    precision : int, optional
        How many significant digits you want.

    Raises
    ------
    ValueError
        If the lists don't fit together, two bodies are at the same place, or a unit doesn't fit.

    See Also
    --------
    Orbit : Exact, for two bodies.
    RestrictedThreeBody : When the third body is very light.

    Notes
    -----
    With units, plain numbers are taken in SI units, and answers are Quantities in SI units.

    The motion of three or more bodies is often chaotic: after some time, a tiny change at the start changes
    everything. Every digit is still checked, but this then takes longer and longer.

    Examples
    --------
    Three equal masses that chase each other along a figure eight:

    >>> x, y, u, v = "0.97000436", "-0.24308753", "0.466203685", "0.43236573"
    >>> eight = NBodySystem([1, 1, 1], [(x, y), (-Num(x), -Num(y)), (0, 0)],
    ...                     [(u, v), (u, v), (-2*Num(u), -2*Num(v))])
    >>> [f"{part:.4f}" for part in eight.positions("6.32591398")[0]]
    ['0.9700', '-0.2431']
    >>> eight.energy(0) - eight.energy(3)
    Num('0')
    """

    def __init__(self, masses, positions, velocities, G=None, precision=15):
        masses, positions, velocities = list(masses), list(positions), list(velocities)
        if not masses or not len(masses) == len(positions) == len(velocities):
            raise ValueError("there must be a mass, a place and a velocity for each body")
        self._units = any(_has_unit(v) for v in masses + positions + velocities)
        units, self.precision = self._units, precision
        if G is not None and units:
            raise ValueError("with units, the gravitational constant is known, so leave out G")
        self.G = Num(1) if G is None else Num(G)
        old = Num.precision
        Num.precision = max(old, precision + 15)
        try:
            if units:
                self.G = gravitational_constant.value
                self._pulls = [_mass_pull(m) for m in masses]
            else:
                self._pulls = [self.G * Num(m) for m in masses]
            places = [_plain(r, "m", units) for r in positions]
            speeds = [_plain(v, "m/s", units) for v in velocities]
        finally:
            Num.precision = old
        sizes = {len(v) for v in places + speeds}
        if len(sizes) != 1 or sizes - {2, 3}:
            raise ValueError("all places and velocities must have 2 parts, or all 3")
        if any(p < 0 or not p.is_real() for p in self._pulls):
            raise ValueError("a mass can't be negative")
        if any(a == b for i, a in enumerate(places) for b in places[:i]):
            raise ValueError("two bodies are at the same place")
        self._n, self._axes = len(masses), sizes.pop()
        n, axes, pulls = self._n, self._axes, self._pulls

        def slopes(t, *state):
            spots = [state[k * axes:(k + 1) * axes] for k in range(n)]
            return Vector([a for k in range(n) for a in _gravity(spots, pulls, k, axes)])
        slopes._names = ["t"] + [f"x{i}" for i in range(2 * n * axes)]
        start = [p for v in places + speeds for p in v]
        self.solution = solve_ode(slopes, 0, start, precision=precision)
        self.solution.problem.may_be_stiff = False

    def __repr__(self):
        return f"<NBodySystem: {self._n} bodies>"

    def _state(self, t, more=0):
        """(places, velocities) at the time t, as plain Vectors."""
        t = _plain(t, "s", self._units)
        old, _wanted[0] = _wanted[0], max(_wanted[0] or 0, self.precision + more)
        try:
            state = self.solution.state(t)
        finally:
            _wanted[0] = old
        rows = [Vector(state[k:k + self._axes]) for k in range(0, len(state), self._axes)]
        return rows[:self._n], rows[self._n:]

    def _out(self, v, unit):
        old, Num.precision = Num.precision, self.precision
        try:
            v = v + 0 if isinstance(v, Num) else Vector([p + 0 for p in v])
        finally:
            Num.precision = old
        return Quantity(v, unit) if self._units else v

    @property
    def masses(self):
        """The masses."""
        return [self._out(p / self.G, "kg") for p in self._pulls]

    def positions(self, t):
        """The places of all bodies at the time t, as a list."""
        return [self._out(r, "m") for r in self._state(t)[0]]

    def velocities(self, t):
        """The velocities of all bodies at the time t, as a list."""
        return [self._out(v, "m/s") for v in self._state(t)[1]]

    def path(self, k, unit=None):
        """The way of one body, for plots.

        Parameters
        ----------
        k : int
            Which body: 0 is the first one.
        unit : str, optional
            The unit of length, like "au". Without it, meters.

        Returns
        -------
        function
            A function of the time (in seconds, if there are units) that gives a Vector.

        Examples
        --------
        >>> pair = NBodySystem([1, 1], [(1, 0), (-1, 0)], [(0, 0.5), (0, -0.5)])
        >>> pair.path(1)(0)
        Vector(-1, 0)
        """
        if not isinstance(k, int) or not -self._n <= k < self._n:
            raise ValueError(f"there are {self._n} bodies: 0 to {self._n - 1}")

        def at(t):
            if isinstance(t, Expr):
                raise _CantWrite
            r = self._out(self._state(t)[0][k], "m")
            return r if unit is None and not self._units else r.to(unit or "m").value
        return _Along(at, f"the place of body {k}")

    # ---- what stays the same ----

    def _sum(self, parts):
        return sum(parts[1:], parts[0]) / self.G

    def energy(self, t=0):
        """The kinetic plus the potential energy at the time t. It stays the same."""
        old, Num.precision = Num.precision, self.precision + 15
        try:
            r, v = self._state(t, 5)
            parts = [p * w.dot(w) / 2 for p, w in zip(self._pulls, v)]
            parts += [-self._pulls[i] * self._pulls[j] / abs(r[i] - r[j]) for i in range(self._n) for j in range(i)]
            total = self._sum(parts)
        finally:
            Num.precision = old
        return self._out(total, "J")

    def momentum(self, t=0):
        """The total momentum at the time t. It stays the same."""
        return self._out(self._sum([v * p for p, v in zip(self._pulls, self._state(t, 5)[1])]), "kg m/s")

    def angular_momentum(self, t=0):
        """The total angular momentum around the origin at the time t, a Vector with three parts. It stays the
        same."""
        r, v = self._state(t, 5)
        r, v = ([_three(w, "a vector") for w in rows] for rows in (r, v))
        return self._out(self._sum([a.cross(b) * p for p, a, b in zip(self._pulls, r, v)]), "kg m^2/s")

    def center_of_mass(self, t=0):
        """The center of mass at the time t. It moves on a straight line."""
        r = self._state(t, 5)[0]
        return self._out(self._sum([a * p for p, a in zip(self._pulls, r)]) * self.G / sum(self._pulls, Num(0)), "m")


def _has_unit(v):
    """Does something that was put in have a unit?"""
    from .solar_system import CelestialBody
    if isinstance(v, (Quantity, CelestialBody, PhysicalConstant)):
        return True
    if isinstance(v, str):
        try:
            Num(v)
            return False
        except ValueError:
            return True
    return isinstance(v, (list, tuple)) and any(_has_unit(p) for p in v)


def _mass_pull(m):
    """G times a mass in SI units, where plain numbers are kilograms."""
    if _has_unit(m):
        return _pull(m)[0]
    return Num(m) * gravitational_constant.value
