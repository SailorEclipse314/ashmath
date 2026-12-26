"""The expanding universe: its age, its distances and its future."""

from ..calculus.integrals import integral
from ..calculus.series import inf
from ..constants.physical import gravitational_constant, speed_of_light
from ..core.functions import log, pi, sin, sinh, sqrt
from ..core.num import Num
from ..physics.given_exactly import exact, in_unit, positive
from ..physics.quantities import Quantity
from .geometric_units import _shorter

__all__ = ["Universe"]


class Universe:
    """A universe that is the same everywhere, by Friedmann's equations.

    Parameters
    ----------
    hubble : str, Quantity or number, optional
        How fast it expands today. A plain number is in km/s for each megaparsec.
    matter : number, optional
        The matter today, as a part of the critical density. Dark matter counts too.
    dark_energy : number, optional
        The dark energy in the same way. Without it, there is as much as makes space flat.
    radiation : number, optional
        Light and neutrinos in the same way.
    w : number, optional
        The pressure of the dark energy divided by its energy density. -1 is a cosmological constant.

    Raises
    ------
    ValueError
        If hubble isn't above 0, or a part is below 0.

    See Also
    --------
    friedmann_spacetime : Its spacetime, with formulas.
    hubble_constant : The one of the Planck satellite.
    physics_equations : Has the topic "cosmology".

    Notes
    -----
    Without inputs it is our universe, as the Planck satellite measured it in 2018.

    z is the redshift of light: its wavelength has grown by 1 + z on its way to us. A larger z is longer ago. Times
    are right to about 12 digits.

    Examples
    --------
    >>> ours = Universe()
    >>> f"{ours.age().to('Gyr'):.4}, {ours.lookback_time(1).to('Gyr'):.3}"
    '13.79 Gyr, 7.95 Gyr'
    >>> f"{ours.luminosity_distance(1).to('Gpc'):.3}, {ours.angular_distance(1).to('Gpc'):.3}"
    '6.8 Gpc, 1.7 Gpc'

    A flat one with nothing but matter has 2/3 of the Hubble time behind it:

    >>> simple = Universe(70, matter=1, radiation=0)
    >>> f"{simple.age()/simple.hubble_time:.6}"
    '0.666667'
    """

    def __init__(self, hubble="67.4", matter="0.315", dark_energy=None, radiation="9.2e-5", w=-1):
        self._set(hubble, matter, dark_energy, radiation, w)

    @exact
    def _set(self, hubble, matter, dark_energy, radiation, w):
        self._H = Quantity(positive(hubble, "km/s/Mpc", "the Hubble constant"), "km/s/Mpc").to("1/s").value
        self._m, self._r = in_unit(matter, "", "matter"), in_unit(radiation, "", "radiation")
        if self._m < 0 or self._r < 0:
            raise ValueError("matter and radiation can't be below 0")
        self._d = 1 - self._m - self._r if dark_energy is None else in_unit(dark_energy, "", "the dark energy")
        self._k = 1 - self._m - self._r - self._d          # below 0 if space is closed like a sphere
        if abs(self._k) < Num(10)**(5 - Num.precision):
            self._k = Num(0)
        self._w = in_unit(w, "", "w")

    def __repr__(self):
        return (f"Universe({self.hubble().value:.6}, matter={self._m:.6}, dark_energy={self._d:.6}, "
                f"radiation={self._r:.6}, w={self._w:.6})")

    # ---- how fast it grows ----

    def _square(self, a):
        """a**4 times the square of H/H0, at the scale factor a."""
        dark = self._d * a**(1 - 3 * self._w) if self._d else 0
        return self._r + self._m * a + self._k * a**2 + dark

    def _dark(self, a):
        return self._d * a**(-3 * (1 + self._w)) if self._d else Num(0)

    def _rate(self, a):
        """a*H/H0, which doesn't blow up for matter in the integrals."""
        square = self._square(a)
        if square <= 0:
            raise ValueError("this universe never had this size: it was larger, and shrank before")
        return sqrt(square) / a

    @staticmethod
    def _a(z):
        z = in_unit(z, "", "the redshift")
        if z <= -1:
            raise ValueError("a redshift is more than -1")
        return 1 / (1 + z)

    @exact
    def hubble(self, z=0):
        """How fast it expands at this redshift, in km/s for each megaparsec."""
        a = self._a(z)
        return Quantity(self._H * self._rate(a) / a, "1/s").to("km/s/Mpc")

    @property
    @exact
    def hubble_time(self):
        """1 divided by the Hubble constant."""
        return Quantity(1 / self._H, "s")

    @property
    @exact
    def hubble_distance(self):
        """How far light gets in that time."""
        return Quantity(speed_of_light.value / self._H, "m")

    @exact
    def parts(self, z=0):
        """What it is made of at this redshift, as parts of the critical density then. "curvature" is what is
        missing to 1."""
        a = self._a(z)
        shares = {"matter": self._m / a**3, "dark energy": self._dark(a), "radiation": self._r / a**4,
                  "curvature": self._k / a**2}
        whole = sum(shares.values())
        return {name: part / whole for name, part in shares.items()}

    @exact
    def critical_density(self, z=0):
        """The density that makes space flat at this redshift."""
        a = self._a(z)
        H = self._H * self._rate(a) / a
        return Quantity(3 * H**2 / (8 * pi() * gravitational_constant.value), "kg/m^3")

    @exact
    def deceleration(self, z=0):
        """How much the expansion slows down, q = -a*a''/a'**2. It is below 0 if it speeds up."""
        parts = self.parts(z)
        return parts["matter"] / 2 + parts["radiation"] + parts["dark energy"] * (1 + 3 * self._w) / 2

    @property
    @exact
    def curvature_radius(self):
        """The radius of curvature of space today, or infinity if it is flat."""
        if not self._k:
            return inf
        return Quantity(speed_of_light.value / self._H / sqrt(abs(self._k)), "m")

    # ---- times ----

    def _time(self, a):
        """The time since the start at the scale factor a, in units of 1/H0."""
        # with a = x**2 the start is smooth for matter: dt = da/(a*H) = 2*x*dx/(rate)
        return integral(0, sqrt(a), lambda x: 2 * x / self._rate(x**2), precision=15)

    def age(self, z=0):
        """How old it was at this redshift, or how old it is today."""
        return Quantity(_shorter(self._time(self._a(z)) / self._H, 15), "s")

    def lookback_time(self, z):
        """How long the light has been on its way."""
        now, then = self._time(Num(1)), self._time(self._a(z))
        return Quantity(_shorter((now - then) / self._H, 13), "s")

    def scale_factor(self, time):
        """How large it is at this time after its start. Today it is 1."""
        t = positive(time, "s", "the time") * self._H
        low, high = Num(0), Num(1)
        while self._time(high) < t:
            low, high = high, 2 * high
            if high > 10**9:
                raise ArithmeticError("the universe is too large to follow at this time")
        a, digits = (low + high) / 2, Num("1e-13")
        for _ in range(100):                               # Newton, inside the bounds
            gap = self._time(a) - t
            low, high = (low, a) if gap > 0 else (a, high)
            new = a - gap * self._rate(a)
            new = new if low < new < high else (low + high) / 2
            if abs(new - a) <= digits * a:
                break
            a = new
        return _shorter(new, 13)

    # ---- distances ----

    def _way(self, a, b=1):
        """How far light gets between two scale factors, in units of c/H0 and as it is today."""
        return integral(sqrt(Num(a)), sqrt(Num(b)), lambda x: 2 / (x * self._rate(x**2)) if x else
                        2 / sqrt(self._r + self._m * x**2) if self._r else 2 / sqrt(self._m), precision=15)

    def _far(self, x):
        return Quantity(_shorter(x * speed_of_light.value / self._H, 15), "m")

    def comoving_distance(self, z):
        """How far away something with this redshift is today."""
        return self._far(self._way(self._a(z)))

    def _across(self, z):
        """The distance that says how large things look, before it is divided by 1 + z."""
        x = self._way(self._a(z))
        if not self._k:
            return x
        root = sqrt(abs(self._k))
        return (sinh(root * x) if self._k > 0 else sin(root * x)) / root

    def luminosity_distance(self, z):
        """The distance by how bright it looks: the brightness is power/(4*pi*distance**2)."""
        return self._far(self._across(z) / self._a(z))

    def angular_distance(self, z):
        """The distance by how large it looks: the angle is size/distance."""
        return self._far(self._across(z) * self._a(z))

    def distance_modulus(self, z):
        """How many magnitudes fainter it is than from 10 parsecs away."""
        return 5 * log(self.luminosity_distance(z).to("pc").value / 10)

    def particle_horizon(self, z=0):
        """How far away the farthest things are that can be seen, as it is at that time."""
        a = self._a(z)
        return self._far(self._way(0, a) * a)

    def event_horizon(self):
        """How far away the farthest things are whose light of today will ever get here."""
        if not (self._d > 0 and self._w < Num(-1) / 3):
            raise ValueError("there is none if the expansion doesn't speed up: all light gets here one day")
        # with a = 1/u
        return self._far(integral(0, 1, lambda u: 1 / (u * self._rate(1 / u)) if u else Num(0), precision=12))

    @exact
    def temperature(self, z=0):
        """The temperature of the cosmic microwave background at this redshift."""
        return Quantity(Num("2.7255") / self._a(z), "K")
