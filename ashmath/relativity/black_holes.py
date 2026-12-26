"""Black holes with units: horizons, orbits, shadows, bent light and Hawking's radiation."""

from ..calculus.integrals import integral
from ..calculus.roots import polyroots
from ..constants.physical import (
    boltzmann_constant, gravitational_constant, reduced_planck_constant, speed_of_light, stefan_boltzmann_constant)
from ..core.functions import acos, cos, pi, sin, sqrt
from ..core.num import Num
from ..physics.given_exactly import angle, exact, in_unit, positive
from ..physics.quantities import Quantity
from .geometric_units import _has_unit, _shorter, to_geometric

__all__ = ["BlackHole"]


def _length(unit="m"):
    """A property or method whose answer in geometric units gets this unit, if the mass had one."""
    def make(f):
        work = exact(f)

        def with_unit(self, *args, **options):
            return self._out(work(self, *args, **options), unit)
        with_unit.__doc__, with_unit.__name__ = f.__doc__, f.__name__
        return with_unit
    return make


class BlackHole:
    """A black hole, which can spin and have a charge.

    Parameters
    ----------
    mass : str, Quantity, PhysicalConstant or number
        Its mass, like "10 Msun". A plain number is in geometric units, and then all answers are too.
    spin : number, optional
        From -1 to 1: the angular momentum divided by the greatest one for this mass, G*M**2/c.
    charge : number, str or Quantity, optional
        From -1 to 1 in the same way, or in coulombs with a unit.

    Raises
    ------
    ValueError
        If the mass isn't above 0, or spin and charge are too large for a black hole.

    See Also
    --------
    kerr_newman_spacetime : Its spacetime, for everything else.
    CompactBinary : Two of them.
    physics_equations : Has the topics "black holes" and "light in curved space".

    Notes
    -----
    Distances are the coordinate r of Boyer and Lindquist, which is the usual one without spin. So a circle
    around a hole that doesn't spin is 2*pi*r long.

    Orbits are circles around the equator, prograde unless you say otherwise: they go the way the hole
    spins. Hawking's temperature, entropy and so on for a plain mass are in Planck units.

    Examples
    --------
    The one in the middle of our galaxy:

    >>> sgr = BlackHole("4.3e6 Msun")
    >>> f"{sgr.horizon.to('au'):.3}, {sgr.isco().to('au'):.3}, {sgr.temperature:.3}"
    '0.0849 au, 0.255 au, 1.43e-14 K'

    Matter that falls into a hole that spins as fast as it can gives off much more energy:

    >>> f"{BlackHole(1).efficiency():.4}, {BlackHole(1, spin=1).efficiency():.4}"
    '0.05719, 0.4226'

    How far it bends light that would pass at a distance of 10 M:

    >>> f"{BlackHole(1).light_deflection(10):.5}"
    '33.827 deg'
    """

    def __init__(self, mass, spin=0, charge=0):
        self._units = _has_unit(mass)
        self._given = Quantity(mass) if self._units else None
        self._read(mass, spin, charge)

    @exact
    def _read(self, mass, spin, charge):
        self._M = to_geometric(positive(mass, "kg", "the mass") * Quantity("1 kg")) if self._units \
            else positive(mass, "", "the mass")
        self._a = in_unit(spin, "", "the spin") * self._M
        if _has_unit(charge):
            if not self._units:
                raise ValueError("give the mass a unit too, if the charge has one")
            self._Q = to_geometric(Quantity(in_unit(charge, "C", "the charge"), "C"))
        else:
            self._Q = in_unit(charge, "", "the charge") * self._M
        rest = self._M**2 - self._a**2 - self._Q**2
        if rest < 0:
            raise ValueError("this much spin and charge leaves no horizon, so it isn't a black hole")
        self._root = sqrt(rest)

    def __repr__(self):
        text = f"{self._given:.6}" if self._units else f"{self._M:.6}"
        more = [f", {what} = {part/self._M:.4}" for what, part in (("spin", self._a), ("charge", self._Q)) if part]
        return f"<BlackHole of {text}{''.join(more)}>"

    def _out(self, value, unit):
        """A number in meters, or meters to a power, with its unit."""
        if not self._units:
            return value
        c = speed_of_light.value
        factors = {"m": 1, "m^2": 1, "s": 1 / c, "rad/s": c, "m/s^2": c**2, "": 1}
        return Quantity(value * factors[unit], unit)

    def _in(self, r, what="the distance"):
        """A distance in meters, or in the unit of the mass."""
        if self._units:
            if not _has_unit(r):
                raise ValueError(f'{what} needs a unit, like "10 km"')
            return positive(r, "m", what)
        return positive(r, "", what)

    # ---- what it is like ----

    @property
    def mass(self):
        """Its mass."""
        return self._given if self._units else self._M

    @property
    @exact
    def spin(self):
        """The spin, from -1 to 1."""
        return self._a / self._M

    @property
    @exact
    def charge(self):
        """The charge, from -1 to 1."""
        return self._Q / self._M

    @property
    @_length()
    def horizon(self):
        """The radius of the event horizon. Nothing comes back from there."""
        return self._M + self._root

    @property
    @_length()
    def inner_horizon(self):
        """The radius of the second horizon inside. It is 0 without spin and charge."""
        return self._M - self._root

    @_length()
    def ergosphere(self, theta=90):
        """The radius where everything must begin to turn with the hole, at this angle from its axis."""
        return self._M + sqrt(self._M**2 - self._Q**2 - self._a**2 * cos(angle(theta))**2)

    def _area(self):
        return 4 * pi() * ((self._M + self._root)**2 + self._a**2)

    @property
    @_length("m^2")
    def area(self):
        """The area of the horizon. It never gets smaller without quantum physics."""
        return self._area()

    @property
    @exact
    def irreducible_mass(self):
        """The mass that is left if all energy of the spin and the charge is taken out."""
        part = sqrt(self._area() / (16 * pi())) / self._M
        return self.mass * part

    @property
    @_length("rad/s")
    def angular_velocity(self):
        """How fast the horizon turns, as seen from far away."""
        return self._a / ((self._M + self._root)**2 + self._a**2)

    def _kappa(self):
        return self._root / ((self._M + self._root)**2 + self._a**2)

    @property
    @_length("m/s^2")
    def surface_gravity(self):
        """The force for each kilogram at the horizon, as someone far away feels it on a long rope."""
        return self._kappa()

    def spacetime(self):
        """Its spacetime, with numbers for all constants. With units, they are in meters."""
        from .ready_made import (
            kerr_newman_spacetime, kerr_spacetime, reissner_nordstrom_spacetime, schwarzschild_spacetime)
        if self._a and self._Q:
            return kerr_newman_spacetime(self._M, self._a, self._Q)
        if self._a:
            return kerr_spacetime(self._M, self._a)
        return reissner_nordstrom_spacetime(self._M, self._Q) if self._Q else schwarzschild_spacetime(self._M)

    # ---- quantum physics ----

    @property
    @exact
    def temperature(self):
        """The temperature of Hawking's radiation."""
        T = self._kappa() / (2 * pi())
        if not self._units:
            return T
        return Quantity(T * reduced_planck_constant.value * speed_of_light.value / boltzmann_constant.value, "K")

    @property
    @exact
    def entropy(self):
        """The entropy, a quarter of the area."""
        S = self._area() / 4
        if not self._units:
            return S
        return Quantity(S * boltzmann_constant.value * speed_of_light.value**3
                        / (gravitational_constant.value * reduced_planck_constant.value), "J/K")

    @property
    @exact
    def luminosity(self):
        """The power of its radiation, if it shines like a black body as large as the horizon."""
        T = self.temperature
        if not self._units:
            return pi()**2 / 60 * self._area() * T**4
        return Quantity(stefan_boltzmann_constant.value * self._area() * T.value**4, "W")

    @property
    @exact
    def lifetime(self):
        """How long it takes to radiate all of its mass away with .luminosity. It must have no spin and no
        charge, and nothing may fall into it."""
        self._plain("the lifetime")
        t = 5120 * pi() * self._M**3
        if not self._units:
            return t
        return Quantity(t * speed_of_light.value**2 / (gravitational_constant.value * reduced_planck_constant.value),
                        "s")

    def _plain(self, what):
        if self._a or self._Q:
            raise ValueError(f"{what} is only there for black holes without spin and charge")

    # ---- orbits. With s = sqrt(M*r - Q**2) their conditions are polynomials ----

    def _way(self, prograde):
        """The spin along the orbit, with M = 1, and the charge."""
        a = abs(self._a) / self._M
        return a if prograde else -a, self._Q / self._M

    def _largest(self, coefficients):
        """M*r for the largest s that solves this polynomial in s."""
        Q = self._Q / self._M
        roots = polyroots(coefficients)
        tiny = Num(10)**(-Num.precision // 4)              # double roots have fewer digits
        s = max((z.real for z in roots if abs(z.imag) < tiny), default=Num(0))
        return max(s**2 + Q**2, 1 + self._root / self._M) * self._M

    def _photon(self, prograde):
        a, Q = self._way(prograde)
        # r**2 - 3*r + 2*Q**2 + 2*a*s = 0 with r = s**2 + Q**2
        return self._largest([1, 0, 2 * Q**2 - 3, 2 * a, Q**4 - Q**2])

    @_length()
    def photon_orbit(self, prograde=True):
        """Where light can go around in a circle. It doesn't stay there for long."""
        return self._photon(prograde)

    @_length()
    def isco(self, prograde=True):
        """The smallest circle on which something can stay, the innermost stable circular orbit."""
        return self._stable(prograde)

    def _stable(self, prograde):
        a, Q = self._way(prograde)
        q = Q**2
        # r*(6*r - r**2 - 9*q + 3*a**2) + 4*q*(q - a**2) - 8*a*s**3 = 0 with r = s**2 + q
        return self._largest([-1, 0, 6 - 3 * q, -8 * a, -3 * q**2 + 3 * q + 3 * a**2, 0,
                              -q**3 + q**2 - a**2 * q])

    def _circle(self, r, prograde):
        """(energy, angular momentum, turns) of a circle, for each unit of mass, with M = 1."""
        a, Q = self._way(prograde)
        r = r / self._M
        if r <= self._photon(prograde) / self._M:
            raise ValueError("no circle is possible this close, not even for light")
        s = sqrt(r - Q**2)
        size = sqrt(r**2 - 3 * r + 2 * Q**2 + 2 * a * s)
        return ((r**2 - 2 * r + Q**2 + a * s) / (r * size),
                (s * (r**2 + a**2 - 2 * a * s) - a * Q**2) / (r * size), s / (r**2 + a * s))

    @exact
    def orbital_energy(self, r, prograde=True):
        """The energy of something on a circle, divided by the one of its mass. Below 1 it is bound."""
        return self._circle(self._in(r), prograde)[0]

    @_length()
    def orbital_angular_momentum(self, r, prograde=True):
        """Its angular momentum for each kilogram, divided by c, so that it is a length."""
        return self._circle(self._in(r), prograde)[1] * self._M

    @_length("rad/s")
    def orbital_frequency(self, r, prograde=True):
        """How fast something goes around on a circle, as seen from far away."""
        return self._circle(self._in(r), prograde)[2] / self._M

    @_length("s")
    def orbital_period(self, r, prograde=True):
        """How long one turn takes, as seen from far away."""
        return 2 * pi() * self._M / self._circle(self._in(r), prograde)[2]

    @exact
    def efficiency(self, prograde=True):
        """The part of the mass that matter gives off as energy on its way to the last stable circle."""
        r = self._stable(prograde)
        if r <= self._photon(prograde) * (1 + Num(10)**(-Num.precision // 5)):     # only at the greatest spin
            return 1 - 1 / sqrt(Num(3))
        return 1 - self._circle(r, prograde)[0]

    # ---- clocks and falling ----

    @exact
    def clock_rate(self, r, theta=90):
        """How fast a clock at rest goes there, compared to one far away."""
        r, turn = self._in(r), angle(theta)
        left = 1 - (2 * self._M * r - self._Q**2) / (r**2 + self._a**2 * cos(turn)**2)
        if left <= 0:
            raise ValueError("nothing can stay at rest there")
        return sqrt(left)

    @exact
    def redshift(self, r, theta=90):
        """How much redder light from something at rest there is far away: its wavelength grows by 1 + z."""
        return 1 / self.clock_rate(r, theta) - 1

    @_length("s")
    def fall_time(self, start, end=None):
        """The time on the clock of something that falls straight in from rest, from one distance to another. Without
        an end it is the time until the singularity. Only without spin and charge."""
        self._plain("this")
        r = self._in(start)
        to = Num(0) if end is None else self._in(end)
        if to > r:
            raise ValueError("things fall in, so the end must be closer")
        half = acos(sqrt(to / r))
        return sqrt(r**3 / (2 * self._M)) * (half + sin(half) * cos(half))

    # ---- light ----

    def _critical(self):
        """The least distance at which light can pass, for a hole that doesn't spin."""
        r = self._photon(True)
        return r**2 / sqrt(r**2 - 2 * self._M * r + self._Q**2)

    @exact
    def light_deflection(self, impact, precision=15):
        """How far light is bent on its way past. impact is how far it would miss the middle by if it
        went straight. The hole must not spin.

            BlackHole("1 Msun").light_deflection("696000 km").to("arcsec")       # 1.75: light at the sun's edge
        """
        if self._a:
            raise ValueError("this is only there for black holes without spin. Use spacetime().light_ray")
        b = self._in(impact, "the impact parameter") / self._M
        if b <= self._critical() / self._M:
            raise ValueError("light that comes this close falls in")
        q = (self._Q / self._M)**2
        # with u = 1/r the way is du/dphi = sqrt(P), P = 1/b**2 - u**2 + 2*u**3 - q*u**4
        roots = polyroots([-q, 2, -1, 0, 1 / b**2] if q else [2, -1, 0, 1 / b**2])
        tiny = Num(10)**(-Num.precision // 3)
        near = min(z.real for z in roots if abs(z.imag) < tiny and z.real > 0)
        # P = (near - u)*(c3*u**3 + c2*u**2 + c1*u + c0)
        c3 = q
        c2 = q * near - 2
        c1 = 1 + near * c2
        c0 = near * c1

        def f(x):                                          # u = near*(1 - x**2) takes the root away
            u = near * (1 - x**2)
            return 2 * near / sqrt(near * (((c3 * u + c2) * u + c1) * u + c0))
        whole = integral(0, 1, f, precision=precision + 5)
        return Quantity(_shorter((2 * whole - pi()) * 180 / pi(), precision), "deg")

    @_length()
    def shadow_radius(self):
        """How large its shadow looks: light that comes closer than this falls in. The hole must not spin."""
        if self._a:
            raise ValueError("the shadow of a hole that spins isn't round. Use .shadow")
        return self._critical()

    @exact
    def shadow(self, inclination=90, points=100):
        """The edge of its shadow, as seen from far away, by Bardeen.

        inclination is the angle between its axis and the way to us. It gives a list of points (x, y) in
        units of G*M/c**2, for a hole whose axis points up.

            p = Plot(equal=True)
            p.points(BlackHole(1, spin=0.99).shadow(), line=True)
        """
        turn = angle(inclination, "the inclination")
        if not 0 <= turn <= pi():
            raise ValueError("the inclination goes from 0 to 180 degrees")
        half = max(2, points // 2)
        a, q = self._a / self._M, (self._Q / self._M)**2
        s, c = sin(turn), cos(turn)
        if abs(a) < Num("1e-6") or abs(s) < Num("1e-6"):
            r = self._from_above(abs(a), q) if abs(a) >= Num("1e-6") else None
            size = self._critical() / self._M if r is None else 4 * r * sqrt(r**2 - 2 * r + a**2 + q) / (2 * r - 2)
            return [(size * cos(pi() * k / half), size * sin(pi() * k / half)) for k in range(2 * half + 1)]

        def ray(r):
            """The x and y**2 of light that circles at this r."""
            D, slope = r**2 - 2 * r + a**2 + q, 2 * r - 2
            L = (r**2 + a**2 - 4 * r * D / slope) / a
            K = 16 * r**2 * D / slope**2                   # Carter's constant plus (L - a)**2
            return -L / s, K - (L - a)**2 + a**2 * c**2 - (L * c / s)**2
        # at the greatest spin the first one is at the horizon r = 1, and the shadow has a straight side
        ends = [max(self._photon(way) / self._M, 1 + Num(10)**(-Num.precision // 3)) for way in (True, False)]
        middle = self._from_above(abs(a), q)
        low, high = (self._edge(ray, end, middle) for end in ends)
        upper = []
        for k in range(half + 1):
            x, y2 = ray((low + high) / 2 - (high - low) / 2 * cos(pi() * k / half))
            upper.append((x, sqrt(max(Num(0), y2)) if 0 < k < half else Num(0)))
        return upper + [(x, -y) for x, y in reversed(upper[:-1])]

    @staticmethod
    def _edge(ray, outside, inside):
        """Where y**2 becomes 0 between a circle around the equator and the r whose light has no turn."""
        if ray(outside)[1] >= 0:
            return outside
        for _ in range(4 * Num.precision):
            middle = (inside + outside) / 2
            if ray(middle)[1] >= 0:
                inside = middle
            else:
                outside = middle
        return inside

    def _from_above(self, a, q):
        """Where light circles that has no angular momentum around the axis, with M = 1."""
        low, high = (max(self._photon(way) / self._M, 1 + Num(10)**(-Num.precision // 3)) for way in (True, False))
        for _ in range(4 * Num.precision):
            r = (low + high) / 2
            turn = r**2 + a**2 - 4 * r * (r**2 - 2 * r + a**2 + q) / (2 * r - 2)
            low, high = (r, high) if turn > 0 else (low, r)
        return r
