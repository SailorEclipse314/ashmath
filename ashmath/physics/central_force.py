"""Motion around a center that pulls or pushes: orbits and scattering."""

from ..core.functions import cos, pi, sin, sqrt
from ..core.num import Num
from .hamiltonian import _crossing, _edge, _smooth
from .lagrangian import _si

__all__ = ["CentralForce"]


class CentralForce:
    """A particle and a center, with a potential energy that only depends on the distance.

    Parameters
    ----------
    V : function
        The potential energy at the distance r, such as ``lambda r: -1/r``.
    mass : number, optional
        The mass of the particle. For two bodies that both move, take m1*m2/(m1 + m2).
    precision : int, optional
        How many significant digits you want.

    Raises
    ------
    TypeError
        If V isn't a function.
    ValueError
        If the mass isn't positive.

    See Also
    --------
    Orbit : Orbits in gravity, in space and with dates.
    Lagrangian : For the motion as a function of time.

    Notes
    -----
    Energies and angular momenta are for the particle, in units that fit V and the mass.

    Examples
    --------
    Gravity, where every orbit closes after one turn. So the angle from the closest to the farthest
    point is pi:

    >>> gravity = CentralForce(lambda r: -1/r)
    >>> gravity.turning_points(energy=-0.3, L=1)
    [Num('0.612574113277207'), Num('2.72075922005613')]
    >>> gravity.apsidal_angle(energy=-0.3, L=1)
    Num('3.14159265358979')

    Rutherford's experiment, where a charge flies past another one:

    >>> CentralForce(lambda r: 1/r).scattering_angle(energy=1, b=0.5)
    Num('1.5707963267949')
    """

    def __init__(self, V, mass=1, precision=15):
        if not callable(V) or isinstance(V, Num):
            raise TypeError("V must be a function, like lambda r: -1/r")
        self.V, self.mass, self.precision = V, _si(mass), precision
        if not (self.mass.is_real() and self.mass > 0):
            raise ValueError("the mass must be positive")

    def __repr__(self):
        return f"<CentralForce: mass {self.mass}>"

    def _with_digits(self, work):
        """work(), with more digits, and its answers rounded."""
        old = Num.precision
        Num.precision = 2 * self.precision + 20
        try:
            out = work()
            Num.precision = self.precision
            return [v + 0 for v in out] if isinstance(out, list) else out + 0
        finally:
            Num.precision = old

    def effective_potential(self, L):
        """The potential energy together with what the angular momentum adds.

        The distance changes as if the particle moved on a line in this potential.

        Parameters
        ----------
        L : number
            The angular momentum.

        Returns
        -------
        function
            V(r) + L**2/(2*m*r**2), as a function of r.

        Examples
        --------
        >>> CentralForce(lambda r: -1/r).effective_potential(1)(2)
        Num('-0.375')
        """
        L, m, V = _si(L), self.mass, self.V
        return lambda r: V(r) + L**2 / (2 * m * r**2)

    def _speed(self, energy, L):
        """The square of the velocity away from the center, as a function of r."""
        inside = self.effective_potential(L)
        return lambda r: 2 * (energy - inside(r)) / self.mass

    def circular_orbit(self, L, near=1):
        """The distance of a round orbit with this angular momentum.

        Parameters
        ----------
        L : number
            The angular momentum.
        near : number, optional
            A guess for the distance.

        Returns
        -------
        Num
            The distance where the effective potential is lowest.

        Raises
        ------
        ArithmeticError
            If there is no lowest place.

        Examples
        --------
        >>> CentralForce(lambda r: r**2/2).circular_orbit(4)
        Num('2')
        """
        L, near = _si(L), _si(near)
        if not L:
            raise ValueError("a round orbit needs an angular momentum that isn't 0")

        def work():
            U = self.effective_potential(L)
            r, step = near, near / 8
            value = U(r)
            for _ in range(2000):                       # go down until it goes up again
                for next_ in (r + step, r - step):
                    if next_ > 0 and U(next_) < value:
                        r, value = next_, U(next_)
                        step = step * Num("1.5")
                        break
                else:
                    if step < r / 1000:
                        break
                    step = step / 4
                if r < near * Num(10) ** -12 or r > near * Num(10) ** 12:
                    raise ArithmeticError("the effective potential has no lowest place")
            tiny = Num(10) ** (-Num.precision // 3)

            def slope(x):
                return (U(x + x * tiny) - U(x - x * tiny)) / (2 * x * tiny)
            a, b = r - 8 * step, r + 8 * step
            while a <= 0:
                a = (a + r) / 2
            if not slope(a) < 0 < slope(b):
                raise ArithmeticError("the effective potential has no lowest place near there")
            return _crossing(lambda x: -slope(x), a, b)
        return self._with_digits(work)

    def _ends(self, energy, L, inside):
        """(closest, farthest), where farthest is None if it gets away."""
        speed = self._speed(energy, L)
        if inside is None:
            inside = self._place(speed)
        near = _edge_inward(speed, inside)
        try:
            far = _edge(speed, inside, 1, first=inside / 64)
        except ArithmeticError:
            far = None
        return near, far

    @staticmethod
    def _place(speed):
        """A distance that it can have, looked for from 1 on to both sides."""
        best = None
        for k in range(1600):
            for r in (Num("1.02") ** k, Num("1.02") ** -k):
                try:
                    v = speed(r)
                except (ZeroDivisionError, ValueError):
                    continue
                if v.is_real() and v > 0:
                    return r
                if best is None or v > best:
                    best = v
        raise ValueError("no distance was found that it can have with this energy and angular momentum. "
                         "If there is one, give it as inside=")

    def turning_points(self, energy, L, inside=None):
        """The closest and the farthest distance.

        Parameters
        ----------
        energy, L : number
            The energy and the angular momentum.
        inside : number, optional
            A distance that it has at some time. Without it, one is looked for.

        Returns
        -------
        list of Num
            Both distances, or only the closest one if the particle gets away.

        Raises
        ------
        ValueError
            If no such orbit is found.
        ArithmeticError
            If it falls into the center.

        Examples
        --------
        >>> CentralForce(lambda r: -1/r).turning_points(energy=0, L=1)
        [Num('0.5')]
        """
        energy, L = _si(energy), _si(L)
        return self._with_digits(lambda: [r for r in self._ends(energy, L, _maybe(inside)) if r is not None])

    def _bound(self, energy, L, inside, f):
        """The integral of f(r, radial speed) dr from the closest to the farthest point."""
        near, far = self._ends(energy, L, inside)
        if far is None:
            raise ArithmeticError("the particle gets away with this energy")
        speed, middle, half = self._speed(energy, L), (near + far) / 2, (far - near) / 2

        def inner(s):
            r = middle + half * sin(s)
            return half * cos(s) * f(r, sqrt(speed(r)))
        return _smooth(inner, -pi() / 2, pi() / 2, self.precision)

    def radial_period(self, energy, L, inside=None):
        """The time from one closest point to the next.

        Parameters
        ----------
        energy, L : number
            The energy and the angular momentum.
        inside : number, optional
            A distance that it has at some time.

        Returns
        -------
        Num
            The time.

        Raises
        ------
        ValueError
            If no such orbit is found.
        ArithmeticError
            If the particle gets away, or falls into the center.

        Examples
        --------
        >>> CentralForce(lambda r: -1/r).radial_period(energy=-0.5, L=0.8)
        Num('6.28318530717959')
        """
        energy, L = _si(energy), _si(L)
        return self._with_digits(lambda: 2 * self._bound(energy, L, _maybe(inside), lambda r, v: 1 / v))

    def apsidal_angle(self, energy, L, inside=None):
        """The angle between the closest point and the next farthest one.

        If it is pi times a fraction, the orbit closes. Otherwise it turns a bit each time around.

        Parameters
        ----------
        energy, L : number
            The energy and the angular momentum.
        inside : number, optional
            A distance that it has at some time.

        Returns
        -------
        Num
            The angle in radians.

        Raises
        ------
        ValueError
            If no such orbit is found.
        ArithmeticError
            If the particle gets away, or falls into the center.

        Examples
        --------
        On a spring, the orbit is an ellipse around its middle:

        >>> CentralForce(lambda r: r**2/2).apsidal_angle(energy=3, L=1)
        Num('1.5707963267949')
        """
        energy, L = _si(energy), _si(L)
        return self._with_digits(
            lambda: abs(L) / self.mass * self._bound(energy, L, _maybe(inside), lambda r, v: 1 / (r**2 * v)))

    def _turned(self, energy, b):
        """The angle by which it is turned: pi - 2*b*integral of du/sqrt(1 - b**2*u**2 - V(1/u)/E),
        where u is 1/r."""
        if not b:
            return pi() if self._stops(energy) else Num(0)

        def rest(u):
            return 1 - b**2 * u**2 - self.V(1 / u) / energy
        start = 1 / b
        while not rest(start) > 0:                      # the first turning point from outside
            start = start / 2
            if start < Num(10) ** -60 / b:
                raise ArithmeticError("V must go to 0 far away")
        # From far away inward there may be a barrier before that
        for k in range(1, 400):
            u = start * k / 400
            if not rest(u) > 0:
                start = start * (k - 1) / 400
                break
        if not start:
            raise ArithmeticError("V must go to 0 far away")
        try:
            end = _edge(rest, start, 1, first=start / 64)
        except ArithmeticError:
            raise ArithmeticError("the particle falls into the center") from None

        def inner(s):
            return end * cos(s) / sqrt(rest(end * sin(s)))
        return pi() - 2 * b * _smooth(inner, Num(0), pi() / 2, self.precision)

    def _stops(self, energy):
        try:
            return any(self.V(Num(10) ** -k) > energy for k in range(0, 40))
        except (ZeroDivisionError, ValueError):
            return False

    def scattering_angle(self, energy, b):
        """How far a particle that comes from far away is turned.

        Parameters
        ----------
        energy : number
            The energy, which must be positive. V must go to 0 far away.
        b : number
            The impact parameter: how far it would miss the center on a straight line.

        Returns
        -------
        Num
            The angle in radians: 0 if it goes straight on, and pi if it comes back. It is negative if
            the center pulls it around.

        Raises
        ------
        ValueError
            If the energy isn't positive, or b is negative.
        ArithmeticError
            If the particle falls into the center.

        Examples
        --------
        >>> CentralForce(lambda r: 1/r**2).scattering_angle(energy=1, b=1)
        Num('0.92015118451061')
        """
        energy, b = self._incoming(energy, b)
        return self._with_digits(lambda: self._turned(energy, b))

    @staticmethod
    def _incoming(energy, b):
        energy, b = _si(energy), _si(b)
        if not energy > 0:
            raise ValueError("the energy must be positive, so that it can come from far away")
        if b < 0:
            raise ValueError("b must be 0 or more")
        return energy, b

    def cross_section(self, energy, b):
        """The differential cross section, at the angle that belongs to this impact parameter.

        It is the area that particles must hit to be turned into a small cone, divided by the size of the
        cone. If several values of b give the same angle, add up theirs.

        Parameters
        ----------
        energy : number
            The energy, which must be positive. V must go to 0 far away.
        b : number
            The impact parameter, more than 0.

        Returns
        -------
        Num
            The area for each steradian. It has about 10 digits less than the angle, but never less
            than 6.

        Raises
        ------
        ValueError
            If the energy or b isn't positive.
        ArithmeticError
            If the particle falls into the center.

        Examples
        --------
        Rutherford's formula gives 1/(16*sin(a/2)**4), which is 1/4 at the angle a = pi/2:

        >>> f"{CentralForce(lambda r: 1/r).cross_section(energy=1, b=0.5):.6}"
        '0.25'
        """
        energy, b = self._incoming(energy, b)
        if not b:
            raise ValueError("b must be more than 0")
        old, digits = self.precision, max(self.precision, 18)
        try:
            self.precision = digits

            def work():
                h = b * Num(10) ** (-digits // 5)
                angles = [self._turned(energy, b + k * h) for k in (-2, -1, 0, 1, 2)]
                slope = (angles[0] - 8 * angles[1] + 8 * angles[3] - angles[4]) / (12 * h)
                return b / abs(sin(angles[2]) * slope)
            value = self._with_digits(work)
            self.precision = max(old - 10, 6)
            return self._with_digits(lambda: value)
        finally:
            self.precision = old


def _maybe(v):
    return None if v is None else _si(v)


def _edge_inward(f, inside):
    """The closest distance: as _edge, but in steps that get smaller, as it must stay above 0."""
    if not f(inside) > 0:
        raise ValueError(f"with this energy and angular momentum it can't be at {inside:.6}")
    near = inside
    for _ in range(4000):
        far = near * Num("0.98")
        try:
            v = f(far)
            stop = not v.is_real() or v <= 0
        except (ZeroDivisionError, ValueError):
            stop = True
        if stop:
            return _crossing(f, near, far)
        near = far
    raise ArithmeticError("the particle falls into the center")
