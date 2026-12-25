"""Waves on strings, water and drums, and how wave packets spread."""

from ..calculus.antiderivatives import antiderivative
from ..calculus.derivatives import derivative
from ..calculus.integrals import integral
from ..calculus.roots import find_root
from ..calculus.vector_calculus import _formula_n, _n_part
from ..constants.physical import reduced_planck_constant, speed_of_light, standard_gravity
from ..core.functions import cos, exp, pi, real, sin, sqrt, tanh
from ..core.num import I, Num
from ..core.vector import _is_function
from ..special.bessel import besselj
from .given import to_si, whole
from .quantities import Quantity

__all__ = ["traveling_waves", "DispersionRelation", "Drum"]


def traveling_waves(shape, velocity=0, speed=1):
    """How a wave on a long string goes on from its start, by d'Alembert's formula.

    Parameters
    ----------
    shape : function
        The height of the string at time 0, a function of x.
    velocity : function or number, optional
        How fast each place moves up at time 0, a function of x.
    speed : str, Quantity or number, optional
        The speed of the waves, in m/s.

    Returns
    -------
    function
        The height, a function of x and t. It is a formula if the start is one.

    See Also
    --------
    solve_pde : Strings with ends, and many other equations.
    solve_maxwell : Waves of light in space.

    Examples
    --------
    A bump splits in two halves, which go to the left and to the right:

    >>> u = traveling_waves(lambda x: exp(-x**2), speed=3)
    >>> u
    lambda x, t: (exp(-(x - 3*t)**2) + exp(-(x + 3*t)**2))/2

    A string that is hit:

    >>> traveling_waves(lambda x: 0, cos)
    lambda x, t: (sin(x + t) - sin(x - t))/2
    """
    if not callable(shape):
        shape = _constant(shape)
    if not callable(velocity):
        velocity = _constant(velocity)
    c = to_si(speed, "m/s", "the speed", above=0)
    try:
        moved = antiderivative(velocity)
    except ValueError:                              # it has no formula
        def moved(x):
            raise NotImplementedError

    def by_formula(x, t):
        return (shape(x - c * t) + shape(x + c * t)) / 2 + (moved(x + c * t) - moved(x - c * t)) / (2 * c)

    def by_numbers(x, t):
        x, t = Num(x), Num(t)
        pushed = integral(x - c * t, x + c * t, velocity) if t else Num(0)
        return (shape(x - c * t) + shape(x + c * t)) / 2 + pushed / (2 * c)
    try:
        moved(Num(0))
    except NotImplementedError:
        return by_numbers
    except (ValueError, ZeroDivisionError):
        pass
    return _formula_n(_n_part(by_formula, ["x", "t"]))


def _constant(value):
    value = Num(value)
    return lambda x: value


class DispersionRelation:
    """How the frequency of a wave depends on its wavelength, and so how fast it goes.

    Parameters
    ----------
    omega : function
        The angular frequency in rad/s, a function of the wave number k in rad/m.

    Raises
    ------
    TypeError
        If omega isn't a function.

    See Also
    --------
    physics_equation : "water wave dispersion", "lattice wave" and others.
    OpticalMaterial : Light in glass.

    Notes
    -----
    ``.water()``, ``.plasma()``, ``.atoms()`` and ``.matter()`` make the usual ones. k is 2 pi divided by the
    wavelength, and omega is 2 pi times the frequency. Call it with k to get omega.

    Examples
    --------
    On deep water the crests go twice as fast as a group of waves:

    >>> sea = DispersionRelation.water()
    >>> k = 2*pi()/100                                     # waves of 100 m
    >>> f"{sea.phase_velocity(k):.4}", f"{sea.group_velocity(k):.4}"
    ('12.49 m/s', '6.247 m/s')

    One of your own:

    >>> DispersionRelation(lambda k: k**2).group_velocity(3)
    Quantity('6 m/s')
    """

    def __init__(self, omega):
        if not _is_function(omega):
            raise TypeError("omega must be a function of k")
        self._omega = omega

    def __call__(self, k):
        return self._omega(to_si(k, "rad/m", "k") if not hasattr(k, "tag") else k)

    def __repr__(self):
        return "<dispersion relation>"

    @staticmethod
    def water(depth=None, surface_tension=0, density=1000):
        """Waves on water.

        Parameters
        ----------
        depth : str, Quantity or number, optional
            How deep it is, in m. Without it that is very deep.
        surface_tension : str, Quantity or number, optional
            In N/m. It matters only for ripples below a few cm. For clean water it is 0.0728.
        density : str, Quantity or number, optional
            In kg/m^3.

        Returns
        -------
        DispersionRelation
            omega = sqrt((g k + tension k**3/density) tanh(k depth)).

        Examples
        --------
        A tsunami in 4 km of water, with waves of 200 km:

        >>> speed = DispersionRelation.water("4 km").phase_velocity(2*pi()/200000)
        >>> f"{speed.to('km/h'):.4}"
        '711.1 km/h'
        """
        h = None if depth is None else to_si(depth, "m", "the depth", above=0)
        s = to_si(surface_tension, "N/m", "the surface tension", low=0) / to_si(density, "kg/m^3", "the density", above=0)
        g = standard_gravity.value

        def omega(k):
            inside = g * k + s * k ** 3
            return sqrt(inside if h is None else inside * tanh(k * h))
        return DispersionRelation(omega)

    @staticmethod
    def plasma(frequency):
        """Radio waves in a plasma, or waves in a waveguide with this cutoff.

        Parameters
        ----------
        frequency : str, Quantity or number
            The lowest frequency that gets through, in Hz.

        Returns
        -------
        DispersionRelation
            omega = sqrt(omega_0**2 + c**2 k**2).
        """
        w, c = 2 * pi() * to_si(frequency, "Hz", "the frequency", low=0), speed_of_light.value
        return DispersionRelation(lambda k: sqrt(w ** 2 + c ** 2 * k ** 2))

    @staticmethod
    def atoms(stiffness, mass, distance):
        """Sound in a row of atoms, for k from 0 to pi/distance.

        Parameters
        ----------
        stiffness : str, Quantity or number
            That of the bond between two atoms, in N/m.
        mass : str, Quantity or number
            The mass of one atom, in kg.
        distance : str, Quantity or number
            From one atom to the next, in m.

        Returns
        -------
        DispersionRelation
            omega = 2 sqrt(stiffness/mass) sin(k distance/2).
        """
        top = 2 * sqrt(to_si(stiffness, "N/m", "the stiffness", above=0) / to_si(mass, "kg", "the mass", above=0))
        a = to_si(distance, "m", "the distance", above=0)
        return DispersionRelation(lambda k: top * sin(k * a / 2))

    @staticmethod
    def matter(mass):
        """The quantum waves of a particle that is slow and free.

        Parameters
        ----------
        mass : str, Quantity, PhysicalConstant or number
            The mass, in kg.

        Returns
        -------
        DispersionRelation
            omega = hbar k**2/(2 mass).

        Examples
        --------
        The group goes as fast as the particle, momentum divided by mass:

        >>> electron = DispersionRelation.matter(electron_mass)
        >>> k = electron_mass.value * 1000 / reduced_planck_constant.value
        >>> f"{electron.group_velocity(k):.6}"
        '1000 m/s'
        """
        m, hbar = to_si(mass, "kg", "the mass", above=0), reduced_planck_constant.value
        return DispersionRelation(lambda k: hbar * k ** 2 / (2 * m))

    def _slope(self, k, n):
        return derivative(self._omega, n)(to_si(k, "rad/m", "k"))

    def phase_velocity(self, k):
        """How fast the crests go.

        Parameters
        ----------
        k : str, Quantity or number
            The wave number, in rad/m.

        Returns
        -------
        Quantity
            omega/k, in m/s.
        """
        k = to_si(k, "rad/m", "k")
        if not k:
            raise ValueError("k can't be 0")
        return Quantity(self._omega(k) / k, "m/s")

    def group_velocity(self, k):
        """How fast a group of waves goes, with its energy.

        Parameters
        ----------
        k : str, Quantity or number
            The wave number, in rad/m.

        Returns
        -------
        Quantity
            The derivative of omega, in m/s.
        """
        return Quantity(self._slope(k, 1), "m/s")

    def spreading(self, k):
        """How fast a group of waves gets wider.

        Parameters
        ----------
        k : str, Quantity or number
            The wave number, in rad/m.

        Returns
        -------
        Quantity
            The second derivative of omega, in m^2/s.
        """
        return Quantity(self._slope(k, 2), "m^2/s")

    def wave_number(self, frequency):
        """The wave number for a frequency.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency, in Hz.

        Returns
        -------
        Quantity
            The smallest k, in rad/m.

        Raises
        ------
        ValueError
            If no wave has this frequency, as below the cutoff of a plasma.

        Examples
        --------
        Waves on the sea that come every 10 seconds are 156 m long:

        >>> k = DispersionRelation.water().wave_number("0.1 Hz")
        >>> f"{2*pi()/k.value:.4}"
        '156.1'
        """
        w = 2 * pi() * to_si(frequency, "Hz", "the frequency", above=0)

        def gap(k):
            return self._omega(k) / w - 1
        places = [Num(2) ** n for n in range(-60, 61)]
        values = [gap(k) for k in places]
        for a, b, low, high in zip(places, places[1:], values, values[1:]):
            if low <= 0 <= high:
                return Quantity(find_root(gap, [a, b]), "rad/m")
        raise ValueError("no wave has this frequency")

    def packet(self, k, width):
        """A group of waves that moves and gets wider.

        Parameters
        ----------
        k : str, Quantity or number
            The wave number in its middle, in rad/m.
        width : str, Quantity or number
            How wide it is at the start, in m: at this distance from the middle its height is
            exp(-1/2). It should be longer than a few waves.

        Returns
        -------
        function
            The height, 1 at the start in the middle, a function of x in m and t in s. It uses the group
            velocity and the spreading, and leaves out higher derivatives of omega.

        Examples
        --------
        >>> group = DispersionRelation(lambda k: k**2).packet(5, 2)
        >>> group(0, 0), f"{group(10, 1):.4}"
        (Num('1'), '0.8836')
        """
        k, s = to_si(k, "rad/m", "k"), to_si(width, "m", "the width", above=0)
        w, v, b = self._omega(k), self._slope(k, 1), self._slope(k, 2)

        def height(x, t):
            grown = 1 + I * (b * t / s ** 2)
            return real(exp(I * (k * x - w * t) - (x - v * t) ** 2 / (2 * s ** 2 * grown)) / sqrt(grown))
        return height


class Drum:
    """The notes of a round drum.

    Parameters
    ----------
    radius : str, Quantity or number
        Its radius, in m.
    speed : str, Quantity or number
        The speed of waves on the skin, in m/s: the square root of the tension for each meter, divided by the
        mass for each square meter.

    Raises
    ------
    ValueError
        If one of them isn't more than 0.

    See Also
    --------
    Room : The notes of a room.
    besselj : The shape of the waves.

    Notes
    -----
    A mode has two numbers: how many lines through the middle stay still, 0 or more, and how many
    circles, 1 or more with the edge.

    Examples
    --------
    The notes don't fit together like those of a string, 1, 2, 3 and so on:

    >>> drum = Drum("20 cm", "100 m/s")
    >>> f"{drum.frequency(0, 1):.4}"
    '191.4 Hz'
    >>> [f"{f / drum.frequency(0, 1):.4}" for f, lines, circles in drum.modes(4)]
    ['1', '1.593', '2.136', '2.295']
    """

    def __init__(self, radius, speed):
        self._r, self._v = to_si(radius, "m", "the radius", above=0), to_si(speed, "m/s", "the speed", above=0)

    def __repr__(self):
        return f"Drum('{self._r} m', '{self._v} m/s')"

    def _k(self, lines, circles):
        return bessel_zero(whole(lines, "lines"), whole(circles, "circles", 1)) / self._r

    def frequency(self, lines, circles):
        """The frequency of a mode.

        Parameters
        ----------
        lines, circles : int
            How many lines and circles stay still.

        Returns
        -------
        Quantity
            The frequency, in Hz.
        """
        return Quantity(self._k(lines, circles) * self._v / (2 * pi()), "Hz")

    def modes(self, count=5):
        """The lowest modes.

        Parameters
        ----------
        count : int, optional
            How many.

        Returns
        -------
        list of tuple
            (frequency, lines, circles) for each, the lowest first.
        """
        count, found, lines = whole(count, "count", 1), [], 0
        while True:
            # the first note with this many lines is higher than with fewer
            first = bessel_zero(lines, 1)
            found = sorted(found)[:count]
            if len(found) == count and first > found[-1][0]:
                return [(Quantity(z * self._v / (2 * pi() * self._r), "Hz"), m, n) for z, m, n in found]
            circles = 1
            while True:
                z = bessel_zero(lines, circles)
                if len(found) >= count and z > sorted(found)[count - 1][0]:
                    break
                found.append((z, lines, circles))
                circles += 1
            lines += 1

    def shape(self, lines, circles):
        """How a mode moves.

        Parameters
        ----------
        lines, circles : int
            How many lines and circles stay still.

        Returns
        -------
        function
            The height, a function of the distance r from the middle in m, the angle theta in radians and
            the time t in s.

        Examples
        --------
        >>> move = Drum(1, 1).shape(0, 1)
        >>> move(0, 0, 0), abs(move(1, 0, 0)) < Num("1e-45")
        (Num('1'), True)
        """
        k = self._k(lines, circles)
        return lambda r, theta, t: besselj(lines, k * r) * cos(lines * theta) * cos(k * self._v * t)


_ZEROS = {}


def bessel_zero(m, n):
    """The n-th place above 0 where besselj(m, x) is 0."""
    key = m, n, Num.precision
    if key not in _ZEROS:
        digits = Num.precision
        Num.precision = 20
        try:
            # Neighboring zeros are more than 2.4 apart, so steps of 1/2 can't miss a pair.
            # The first zero is above m.
            x, value, left = Num(m) + Num("0.5"), None, n
            while left:
                now = besselj(m, x)
                if value is not None and (now < 0) != (value < 0):
                    left -= 1
                value, x = now, x + Num("0.5")
        finally:
            Num.precision = digits
        _ZEROS[key] = find_root(lambda x: besselj(m, x), [x - 1, x - Num("0.5")])
    return _ZEROS[key]
