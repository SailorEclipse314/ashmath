"""Clocks on their way through flat spacetime, and rockets."""

from ..calculus.integrals import integral
from ..constants.physical import speed_of_light
from ..core.functions import asinh, cosh, exp, sinh, sqrt, tanh
from ..core.num import Num
from ..core.vector import _vector_function_of, Vector
from ..physics.given_exactly import exact, in_unit, positive
from ..physics.quantities import Quantity
from .four_vectors import FourVector

__all__ = ["WorldLine", "RelativisticRocket"]


class WorldLine:
    """The way of something through flat spacetime, and the time on its clock.

    Parameters
    ----------
    position : function
        Its place at the time t, as a list of up to three numbers or as one number. Units are those where
        c = 1, like years and light-years.

    Raises
    ------
    TypeError
        If position isn't a function of one variable.

    See Also
    --------
    RelativisticRocket : A rocket that always pushes as hard.
    Spacetime.geodesic : Ways in curved spacetimes.

    Notes
    -----
    Something faster than light raises a ValueError when you ask for its clock.

    Examples
    --------
    A twin flies around in a circle at 0.8 c, and is younger after the trip:

    >>> twin = WorldLine(lambda t: [cos(0.8*t), sin(0.8*t)])
    >>> twin.proper_time(0, 10)
    Num('6')
    >>> twin.proper_acceleration(3)
    Num('1.7777777777777777777777777777777777777777777777778')
    """

    def __init__(self, position):
        if not callable(position):
            raise TypeError("the position must be a function of the time, like lambda t: [t/2, 0, 0]")

        def as_vector(t):
            place = position(t)
            return Vector(list(place) if isinstance(place, (list, tuple, Vector)) else [place])
        place = _vector_function_of(as_vector, probe=Num(1))
        if place is None:
            raise TypeError("the position must be a list of numbers, or one number")
        if len(place) > 3:
            raise ValueError("a position has up to 3 parts")
        self._place, self._speed, self._push = place, place.derivative(), place.derivative().derivative()

    def _padded(self, f, t):
        parts = list(f(Num(t)))
        return Vector(parts + [Num(0)] * (3 - len(parts)))

    def position(self, t):
        """Where it is at the time t, as a FourVector."""
        return FourVector(t, *self._padded(self._place, t))

    def velocity(self, t):
        """Its velocity at the time t, in parts of c."""
        return self._padded(self._speed, t)

    def gamma(self, t):
        """The Lorentz factor at the time t."""
        return 1 / self._rate(t)

    def _rate(self, t):
        left = 1 - sum(c**2 for c in self._speed(t))
        if left <= 0:
            raise ValueError(f"at t = {Num(t):.6} this isn't slower than light")
        return sqrt(left)

    def proper_time(self, start, end, precision=15):
        """The time that passes on its clock from the time `start` to `end`."""
        return integral(start, end, self._rate, precision=precision)

    @exact
    def four_velocity(self, t):
        """Its four-velocity, in units of c."""
        g = self.gamma(t)
        return FourVector(g, *[g * c for c in self.velocity(t)])

    @exact
    def four_acceleration(self, t):
        """How its four-velocity changes by the time on its clock."""
        g, v, a = self.gamma(t), self.velocity(t), self._padded(self._push, t)
        along = g**4 * sum(x * y for x, y in zip(v, a))
        return FourVector(along, *[g**2 * y + along * x for x, y in zip(v, a)])

    @exact
    def proper_acceleration(self, t):
        """The acceleration that something on board feels."""
        a = self.four_acceleration(t)
        return sqrt(max(Num(0), a.interval))


class RelativisticRocket:
    """A rocket that always pushes as hard for those on board, and starts at rest.

    Parameters
    ----------
    acceleration : str, Quantity or number, optional
        The acceleration that they feel. A plain number is in m/s^2. Without it, that is the one of gravity
        on earth.

    Raises
    ------
    ValueError
        If it isn't above 0.

    See Also
    --------
    WorldLine : Any other way.
    rindler_spacetime : Spacetime as they see it.

    Notes
    -----
    Every method takes the time on board, and .at_distance and .at_time give that time.

    Examples
    --------
    To the middle of the galaxy in 20 years on board, if the rocket turns around halfway to stop there. On
    earth 26000 years go by:

    >>> rocket = RelativisticRocket()
    >>> trip = rocket.trip("26000 ly")
    >>> f"{trip['on board'].to('yr'):.3}, {trip['on earth'].to('yr'):.5}"
    '19.8 yr, 26002 yr'
    """

    def __init__(self, acceleration="9.80665 m/s^2"):
        self._a = positive(acceleration, "m/s^2", "the acceleration")

    def __repr__(self):
        return f"RelativisticRocket('{self._a:.6} m/s^2')"

    @property
    def acceleration(self):
        """What they feel on board."""
        return Quantity(self._a, "m/s^2")

    def _turn(self, time):
        """The rapidity after this time on board."""
        return self._a * in_unit(time, "s", "the time") / speed_of_light.value

    @exact
    def time(self, on_board):
        """The time on earth."""
        return Quantity(speed_of_light.value / self._a * sinh(self._turn(on_board)), "s")

    @exact
    def distance(self, on_board):
        """How far it has come, as seen from earth."""
        half = sinh(self._turn(on_board) / 2)
        return Quantity(2 * speed_of_light.value**2 / self._a * half**2, "m")

    @exact
    def speed(self, on_board):
        """How fast it is, as seen from earth."""
        return Quantity(tanh(self._turn(on_board)), "c")

    @exact
    def gamma(self, on_board):
        """Its Lorentz factor."""
        return cosh(self._turn(on_board))

    @exact
    def fuel(self, on_board):
        """The mass at the start divided by what is left, if the engine turns all of its fuel into light."""
        return exp(self._turn(on_board))

    @exact
    def at_distance(self, distance):
        """The time on board when it has come this far."""
        x = in_unit(distance, "m", "the distance")
        if x < 0:
            raise ValueError("the distance can't be below 0")
        c = speed_of_light.value
        return Quantity(c / self._a * 2 * asinh(sqrt(self._a * x / 2) / c), "s")

    @exact
    def at_time(self, time):
        """The time on board when this much time has gone by on earth."""
        c = speed_of_light.value
        return Quantity(c / self._a * asinh(self._a * in_unit(time, "s", "the time") / c), "s")

    @exact
    def trip(self, distance):
        """A trip that turns around halfway, to stop at the end.

        It gives a dict with the times "on board" and "on earth", the "top speed", and the "fuel" for an engine
        that turns it into light, as in .fuel.
        """
        half = self.at_distance(Quantity(in_unit(distance, "m", "the distance") / 2, "m"))
        return {"on board": 2 * half, "on earth": 2 * self.time(half), "top speed": self.speed(half),
                "fuel": self.fuel(half)**2}
