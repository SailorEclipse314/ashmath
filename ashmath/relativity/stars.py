"""Stars so heavy that Newton's gravity isn't enough: the equations of Tolman, Oppenheimer and Volkoff."""

from ..constants.physical import gravitational_constant, neutron_mass, reduced_planck_constant, speed_of_light
from ..core.functions import asinh, exp, ln, pi, sqrt
from ..core.num import Num
from ..core.vector import Vector
from ..differential_equations.ode import solve_ode
from ..physics.given_exactly import exact, in_unit, positive
from ..physics.quantities import Quantity
from .geometric_units import _has_unit, _shorter, from_geometric, to_geometric

__all__ = ["RelativisticStar"]


# ---------------------------------------------------------------------------
# With h, the logarithm of the enthalpy, as the variable, the star ends at h = 0
# instead of at a radius that isn't known yet (Lindblom 1992). The unknowns are
# w = r**2 and y = m/r**3, which are smooth in the middle:
#     dw/dh = -2*(1 - 2*w*y)/(y + 4*pi*p),   dy/dh = (2*pi*rho - 3*y/2)/w * dw/dh
# ---------------------------------------------------------------------------

class RelativisticStar:
    """A star or neutron star that gravity holds together, by general relativity.

    Make one with .constant_density, .polytrope or .neutron_gas.

    Raises
    ------
    ValueError
        If a density or pressure isn't above 0.

    See Also
    --------
    BlackHole : What becomes of it if it is too heavy.
    star_interior_spacetime : The spacetime in a star with the same density everywhere.
    perfect_fluid : What it is made of.

    Notes
    -----
    It solves the Tolman-Oppenheimer-Volkoff equations, which are Einstein's equations for a ball of fluid at
    rest. Densities are energy densities divided by c**2.

    With units, .radius is in km, .mass in solar masses, and distances need a unit. Plain numbers are in geometric
    units. The answers are right to about 10 digits.

    Examples
    --------
    A star of neutrons that only their own quantum pressure holds up, as Oppenheimer and Volkoff did it in
    1939:

    >>> star = RelativisticStar.neutron_gas("4e18 kg/m^3")
    >>> f"{star.mass:.3}, {star.radius:.3}, {star.surface_redshift:.2}"
    '0.71 Msun, 9.27 km, 0.14'

    With units where c = G = 1, a usual test:

    >>> star = RelativisticStar.polytrope(K=100, gamma=2, central_density="1.28e-3")
    >>> f"{star.mass:.5}, {star.radius:.4}"
    '1.4002, 9.586'
    """

    def __init__(self, matter, top, units, about):
        self._matter, self._top, self._units, self._about = matter, top, units, about
        self._solve()

    # ---- the matter: h gives the density and the pressure ----

    @staticmethod
    def constant_density(density, central_pressure):
        """A star with the same density everywhere. Schwarzschild found its exact solution in 1916."""
        units = _has_unit(density) or _has_unit(central_pressure)
        rho = _geometric_density(density, units)
        p = to_geometric(Quantity(positive(central_pressure, "Pa", "the pressure"), "Pa")) if units \
            else positive(central_pressure, "", "the pressure")
        return RelativisticStar(lambda h: (rho, rho * (exp(h) - 1)), ln(1 + p / rho), units, "constant density")

    @staticmethod
    def polytrope(K, gamma, central_density):
        """A star of matter with the pressure p = K*rho**gamma, where rho is the mass per volume without the
        energy of the heat. That adds p/(gamma - 1).

        With a unit for the central density, K is for SI units: p in Pa and rho in kg/m^3.
        """
        units = _has_unit(central_density)
        K, gamma = positive(K, "", "K"), in_unit(gamma, "", "gamma")
        if gamma <= 1:
            raise ValueError("gamma must be more than 1")
        rho = positive(central_density, "kg/m^3" if units else "", "the density")
        if units:
            c2 = speed_of_light.value**2
            scale = to_geometric("1 kg/m^3")               # p = K*rho**gamma in meters too
            K = K / c2 * scale**(1 - gamma)
            rho = rho * scale
        k = K * gamma / (gamma - 1)

        def matter(h):
            if h <= 0:
                return Num(0), Num(0)
            mass = ((exp(h) - 1) / k)**(1 / (gamma - 1))
            p = K * mass**gamma
            return mass + p / (gamma - 1), p
        return RelativisticStar(matter, ln(1 + k * rho**(gamma - 1)), units, f"polytrope with gamma = {gamma:.4}")

    @staticmethod
    def neutron_gas(central_density):
        """A star of cold neutrons that don't pull or push each other. Its heaviest one has 0.71 solar masses.
        Real neutrons push, so real neutron stars can be heavier. The density needs a unit."""
        rho = _geometric_density(positive(central_density, "kg/m^3", "the density"), True, plain=True)
        hbar = reduced_planck_constant.value * gravitational_constant.value / speed_of_light.value**3
        m = to_geometric(neutron_mass)
        unit = m**4 / hbar**3 / (8 * pi()**2)              # m**4*c**5/(8*pi**2*hbar**3) in 1/m^2

        def matter(h):                                     # h = ln(sqrt(1 + x**2)), x = p/(m*c)
            if h <= 0:
                return Num(0), Num(0)
            root = exp(h)
            x = sqrt(root**2 - 1)
            if x < Num("1e-3"):                            # the two parts nearly cancel
                p = unit * x**5 * (Num(8) / 15 - Num(4) / 21 * x**2 + x**4 / 9)
            else:
                p = unit * (x * root * (2 * x**2 / 3 - 1) + asinh(x))
            return unit * 8 * x**3 * root / 3 - p, p
        low, high = Num(0), Num(10)
        for _ in range(100):
            h = (low + high) / 2
            low, high = (h, high) if matter(h)[0] < rho else (low, h)
        return RelativisticStar(matter, h, True, "free neutrons")

    # ---- the solution ----

    def _solve(self):
        old, Num.precision = Num.precision, 25
        try:
            top = self._top + 0
            rho, p = self._matter(top)
            self._central = rho, p
            # lengths in units of this, so that w and y are both about 1
            self._size = size = 1 / sqrt(4 * pi() * rho)

            def matter(s):
                return [part * size**2 for part in self._matter(top - s)]
            small = top * Num("1e-7")
            (rho, p), less = matter(Num(0)), matter(small)[0]
            y = 4 * pi() * rho / 3
            grow = 2 / (y + 4 * pi() * p)                  # w grows by this while h falls
            more = 4 * pi() * (less - rho) / 5             # and y by this
            w = grow * small * (1 - grow * y * small + (4 * pi() * (rho + p) * small - more) * grow / 4)

            def f(s, w, y):
                rho, p = matter(s)
                rate = 2 * (1 - 2 * w * y) / (y + 4 * pi() * p)
                return Vector(rate, (2 * pi() * rho - 3 * y / 2) / w * rate)
            self._way = solve_ode(f, small, [w, y + more], precision=12, method="extrapolation")
            self._start = small
            w, y = self._way(top)
            self._R = sqrt(w) * size
            self._M = y * w * self._R
        finally:
            Num.precision = old

    def __repr__(self):
        return f"<RelativisticStar of {self._about}: mass {self.mass:.4}, radius {self.radius:.4}>"

    @staticmethod
    def _digits(x):
        return _shorter(x, 11)

    def _with_unit(self, x, unit):
        return Quantity(self._digits(from_geometric(x, unit).value), unit) if self._units else self._digits(x)

    @property
    def radius(self):
        """Its radius: a circle around it is 2*pi times that long."""
        return self._with_unit(self._R, "km")

    @property
    def mass(self):
        """The mass that others feel."""
        return self._with_unit(self._M, "Msun")

    @property
    def compactness(self):
        """2*G*M/(c**2*R). A black hole has 1, and a star at most 8/9."""
        return self._digits(2 * self._M / self._R)

    @property
    def surface_redshift(self):
        """How much redder its light is far away: the wavelength grows by 1 + z."""
        return self._digits(1 / sqrt(1 - 2 * self._M / self._R) - 1)

    @property
    def central_density(self):
        """The density in the middle."""
        return self._with_unit(self._central[0], "kg/m^3")

    @property
    def central_pressure(self):
        """The pressure in the middle."""
        return self._with_unit(self._central[1], "Pa")

    def _at(self, r):
        """(h, w, y) at this distance from the middle."""
        r = positive(r, "m", "the distance") if self._units and _has_unit(r) else None if self._units \
            else positive(r, "", "the distance")
        if r is None:
            raise ValueError('the distance needs a unit, like "5 km"')
        if r > self._R:
            raise ValueError("this is outside of the star")
        w = (r / self._size)**2
        low, high = self._start, self._top
        if self._way(low)[0] >= w:
            return self._top, w, 4 * pi() * self._central[0] * self._size**2 / 3
        for _ in range(45):
            middle = (low + high) / 2
            low, high = (middle, high) if self._way(middle)[0] < w else (low, middle)
        return self._top - middle, w, self._way(middle)[1]

    def density(self, r):
        """The density at this distance from the middle."""
        return self._with_unit(self._matter(self._at(r)[0])[0], "kg/m^3")

    def pressure(self, r):
        """The pressure at this distance from the middle."""
        return self._with_unit(self._matter(self._at(r)[0])[1], "Pa")

    def mass_inside(self, r):
        """The mass closer to the middle than this."""
        _, w, y = self._at(r)
        return self._with_unit(y * w * sqrt(w) * self._size, "Msun")

    def clock_rate(self, r):
        """How fast a clock inside goes, compared to one far away."""
        return self._digits(sqrt(1 - 2 * self._M / self._R) / exp(self._at(r)[0]))


@exact
def _geometric_density(density, units, plain=False):
    if units and (plain or _has_unit(density)):
        return to_geometric(Quantity(positive(density, "kg/m^3", "the density"), "kg/m^3"))
    if units:
        raise ValueError("the density and the pressure both need a unit")
    return positive(density, "", "the density")
