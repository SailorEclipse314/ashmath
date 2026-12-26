"""Two stars or black holes that orbit each other, and the gravitational waves they send out."""

from ..calculus.integrals import integral
from ..constants.physical import gravitational_constant, speed_of_light
from ..core.functions import cos, pi, root, sin, sqrt
from ..core.num import Num
from ..physics.given_exactly import angle, exact, in_unit, positive
from ..physics.quantities import Quantity
from .geometric_units import _shorter

__all__ = ["CompactBinary"]


class CompactBinary:
    """Two heavy things that orbit each other and come closer, as they lose energy to gravitational waves.

    Parameters
    ----------
    first, second : str, Quantity, PhysicalConstant or number
        Their masses. A plain number is in kg.
    separation : str, Quantity or number, optional
        How far apart they are: the semi-major axis. A plain number is in m.
    period : str, Quantity or number, optional
        How long one turn takes, in place of the separation. A plain number is in s.
    frequency : str, Quantity or number, optional
        The frequency of the waves, in place of the separation. They have two peaks in each turn. A plain number is
        in Hz.
    eccentricity : number, optional
        How stretched the orbit is, from 0 for a circle to below 1.

    Raises
    ------
    TypeError
        If not exactly one of separation, period and frequency is given.
    ValueError
        If something isn't above 0, or the eccentricity isn't from 0 to 1.

    See Also
    --------
    BlackHole : One of them.
    gravitational_wave_spacetime : What the waves do to spacetime.
    physics_equations : Has the topic "gravitational waves".

    Notes
    -----
    It uses Newton's orbits and Einstein's quadrupole formula, by Peters and Mathews. That is good until shortly before
    they touch, at about .last_frequency.

    Examples
    --------
    The first waves that were ever measured, GW150914, when they came to 35 Hz:

    >>> pair = CompactBinary("36 Msun", "29 Msun", frequency="35 Hz")
    >>> f"{pair.chirp_mass.to('Msun'):.4}, {pair.time_to_merger().to('s'):.2}, {pair.strain('410 Mpc'):.2}"
    '28.1 Msun, 0.19 s, 8.1e-22'

    The pulsar of Hulse and Taylor. Its period gets shorter by 2.4 picoseconds each second:

    >>> pulsar = CompactBinary("1.438 Msun", "1.390 Msun", period="27906.98 s", eccentricity="0.61713")
    >>> f"{pulsar.period_change:.3}, {pulsar.time_to_merger().to('Myr'):.3}"
    '-2.4e-12, 301 Myr'
    """

    def __init__(self, first, second, separation=None, period=None, frequency=None, eccentricity=0):
        if sum(x is not None for x in (separation, period, frequency)) != 1:
            raise TypeError("give one of separation, period and frequency")
        self._set(first, second, separation, period, frequency, eccentricity)

    @exact
    def _set(self, first, second, separation, period, frequency, eccentricity):
        self._m1, self._m2 = positive(first, "kg", "a mass"), positive(second, "kg", "a mass")
        self._G, self._c = gravitational_constant.value, speed_of_light.value
        self._mu = self._G * (self._m1 + self._m2)
        if separation is None:
            turn = positive(period, "s", "the period") if frequency is None else \
                2 / positive(frequency, "Hz", "the frequency")
            self._d = root(self._mu * (turn / (2 * pi()))**2, 3)
        else:
            self._d = positive(separation, "m", "the separation")
        self._e = in_unit(eccentricity, "", "the eccentricity")
        if not 0 <= self._e < 1:
            raise ValueError("the eccentricity must be from 0 to below 1")

    def __repr__(self):
        masses = [f"{Quantity(m, 'kg').to('Msun'):.4}" for m in (self._m1, self._m2)]
        return f"<CompactBinary of {masses[0]} and {masses[1]}: {self.wave_frequency:.4}>"

    # ---- the orbit ----

    @property
    def total_mass(self):
        """Both masses together."""
        return Quantity(self._m1 + self._m2, "kg")

    @property
    @exact
    def reduced_mass(self):
        """The product of the masses divided by their sum."""
        return Quantity(self._m1 * self._m2 / (self._m1 + self._m2), "kg")

    @property
    @exact
    def chirp_mass(self):
        """The mass that says how fast the frequency goes up."""
        return Quantity(self._chirp(), "kg")

    def _chirp(self):
        product, total = self._m1 * self._m2, self._m1 + self._m2
        return root(product**3 / total, 5)

    @property
    def separation(self):
        """How far apart they are on average, the semi-major axis."""
        return Quantity(self._d, "m")

    @property
    def eccentricity(self):
        """How stretched the orbit is."""
        return self._e

    def _turns(self):
        """The mean angular speed."""
        return sqrt(self._mu / self._d**3)

    @property
    @exact
    def period(self):
        """How long one turn takes."""
        return Quantity(2 * pi() / self._turns(), "s")

    @property
    @exact
    def wave_frequency(self):
        """The frequency of the waves, twice the one of the orbit."""
        return Quantity(self._turns() / pi(), "Hz")

    @property
    @exact
    def last_frequency(self):
        """The frequency of the waves at the last stable circle, r = 6*G*M/c**2. After that they fall together."""
        return Quantity(self._c**3 / (6 * sqrt(Num(6)) * pi() * self._mu), "Hz")

    @property
    @exact
    def precession(self):
        """How far the closest point moves on with each turn."""
        return Quantity(6 * self._mu / (self._c**2 * self._d * (1 - self._e**2)) * 180, "deg")

    @property
    @exact
    def energy(self):
        """The energy of the orbit. It is below 0, as they hold each other."""
        return Quantity(-self._G * self._m1 * self._m2 / (2 * self._d), "J")

    # ---- the waves ----

    def _stretched(self):
        """How much more a stretched orbit radiates (Peters and Mathews)."""
        e2 = self._e**2
        return (1 + 73 * e2 / 24 + 37 * e2**2 / 96) / ((1 - e2)**3 * sqrt(1 - e2))

    @property
    @exact
    def power(self):
        """The power of the waves."""
        return Quantity(self._power(), "W")

    def _power(self):
        return (32 * self._G**4 / (5 * self._c**5) * (self._m1 * self._m2)**2 * (self._m1 + self._m2)
                / self._d**5 * self._stretched())

    @property
    @exact
    def period_change(self):
        """How much the period changes in each second. It is below 0."""
        return -3 * self._power() * self._d / (self._G * self._m1 * self._m2) * 2 * pi() / self._turns()

    @property
    @exact
    def frequency_change(self):
        """How fast the frequency of the waves goes up."""
        rate = 3 * self._power() * self._d / (self._G * self._m1 * self._m2)
        return Quantity(rate * self._turns() / pi(), "Hz/s")

    def _beta(self):
        return 64 * self._G**3 * self._m1 * self._m2 * (self._m1 + self._m2) / (5 * self._c**5)

    def time_to_merger(self):
        """How long it takes until they meet."""
        if not self._e:
            return Quantity(self._circle_time(), "s")
        e0 = self._e
        # Peters 1964: a(e) = c0*e**(12/19)/(1 - e**2)*(1 + 121/304*e**2)**(870/2299). With e = x**(19/48) the
        # power of e in the integral, 29/19, gets smooth
        size = lambda e: (1 + 121 * e**2 / 304)
        c0 = self._d * (1 - e0**2) / (e0**(Num(12) / 19) * size(e0)**(Num(870) / 2299))

        def f(x):
            e = x**(Num(19) / 48)
            return Num(19) / 48 * size(e)**(Num(1181) / 2299) / ((1 - e**2) * sqrt(1 - e**2))
        whole = integral(0, e0**(Num(48) / 19), f, precision=15)
        return Quantity(_shorter(Num(12) / 19 * c0**4 / self._beta() * whole, 15), "s")

    @exact
    def _circle_time(self):
        return self._d**4 / (4 * self._beta())

    @exact
    def after(self, time):
        """The two after some time. Only for circles."""
        self._round()
        left = 1 - in_unit(time, "s", "the time") / self._circle_time()
        if left <= 0:
            raise ValueError("they have already met by then")
        return CompactBinary(Quantity(self._m1, "kg"), Quantity(self._m2, "kg"),
                             separation=Quantity(self._d * sqrt(sqrt(left)), "m"))

    def _round(self):
        if self._e:
            raise ValueError("this is only there for orbits that are circles")

    @exact
    def strain(self, distance):
        """How much the waves stretch and squeeze space at this distance: the amplitude for someone who looks
        along the axis of the orbit. Only for circles."""
        self._round()
        return self._strain(positive(distance, "m", "the distance"))

    def _strain(self, r):
        return 4 * self._G**2 * self._m1 * self._m2 / (self._c**4 * self._d * r)

    @exact
    def waveform(self, distance, inclination=0):
        """The two polarizations over time, as functions (plus, cross) of the time in seconds. Only for circles.

        inclination is the angle between the axis of the orbit and the way to us. The functions start now, with the
        frequency of now, and end when the two meet.

            plus, cross = pair.waveform("410 Mpc")
            p = Plot(x=(0, 0.19)); p.function(plus); p.show()
        """
        self._round()
        h, c = self._strain(positive(distance, "m", "the distance")), cos(angle(inclination, "the inclination"))
        end, speed = self._circle_time(), self._turns()

        def part(size, wave):
            def strain(t):
                left = 1 - t / end
                quarter = left**(Num(1) / 4)
                turned = Num(16) / 5 * speed * end * (1 - left**(Num(5) / 8))      # twice the angle of the orbit
                return -size * wave(turned) / quarter
            return strain
        return part(h * (1 + c**2) / 2, cos), part(h * c, sin)
