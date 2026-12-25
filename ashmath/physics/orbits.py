"""Orbits: Kepler's laws, and getting from one orbit to another."""

from collections import namedtuple

from ..constants.physical import PhysicalConstant, gravitational_constant
from ..core.dual import _Dual
from ..core.expressions import _CantWrite, Expr
from ..core.functions import asinh, atan2, cos, cosh, floor, ln, pi, sin, sinh, sqrt, tan
from ..core.num import Num
from ..core.vector import Vector
from .quantities import Quantity

__all__ = ["Orbit", "solve_kepler", "Transfer", "hohmann_transfer", "bi_elliptic_transfer"]


# ---------------------------------------------------------------------------
# With and without units
#
# An orbit around "earth" or "sun", or around a mass, has units: what goes in may have any, plain
# numbers are taken in SI units, and what comes out is in SI units. If `around` is a plain number
# (the gravitational constant times the mass), everything is a plain number.
# ---------------------------------------------------------------------------


def _pull(around):
    """(G*M as a Num, whether there are units)."""
    from .solar_system import CelestialBody, celestial_body
    if isinstance(around, CelestialBody):
        return around.gm.value, True
    if isinstance(around, str):
        try:
            around = Quantity(around)
        except ValueError:
            return celestial_body(around).gm.value, True
    if isinstance(around, PhysicalConstant):
        around = Quantity(around)
    if isinstance(around, Quantity) and around.dimension:
        if around.dimension == "mass":
            return _positive(around.si().value * gravitational_constant.value), True
        return _positive(around.to("m^3/s^2").value), True
    return _positive(Num(around.value if isinstance(around, Quantity) else around)), False


def _positive(v):
    if not (v.is_real() and v > 0):
        raise ValueError("the center must have a positive mass")
    return v


def _plain(v, unit, units):
    """Something that was put in, as a plain number (or Vector) in this SI unit. Angles are in radians."""
    if isinstance(v, (Expr, _Dual)):
        raise _CantWrite("this needs a number")
    if isinstance(v, PhysicalConstant):
        v = Quantity(v)
    if isinstance(v, str):
        try:
            v = Num(v)
        except ValueError:
            v = Quantity(v)
    if isinstance(v, (list, tuple)):
        parts = [_plain(p, unit, units) for p in v]
        return Vector(parts)
    if isinstance(v, Quantity):
        if unit == "deg":
            return v.to("rad").value
        if not units:
            raise ValueError(f"{v} has a unit, but the center was given as a plain number. "
                             'Say what it is, like around="earth"')
        return v.to(unit).value
    return v if isinstance(v, (Num, Vector)) else Num(v)


def _given(v, unit, units):
    """An answer, with its unit if there are units. v is in SI units, and angles in radians."""
    if not units:
        return v + 0 if isinstance(v, Num) else Vector([p + 0 for p in v])
    if unit == "deg":
        return Quantity(v, "rad").to("deg")
    return Quantity(v + 0 if isinstance(v, Num) else Vector([p + 0 for p in v]), unit)


def _lost(e):
    """How many digits the formulas lose for this eccentricity."""
    gap, count = abs(1 - e), 0
    while gap and gap < 1:
        gap, count = gap * 10, count + 2
    return count


class _MoreDigits:
    """with _MoreDigits(): works with 15 digits more, or for an eccentricity close to 1 with as many as its
    formulas lose."""

    def __init__(self, e=0):
        self.more = 15 + _lost(e)

    def __enter__(self):
        self.old = Num.precision
        Num.precision = self.old + self.more

    def __exit__(self, *problem):
        Num.precision = self.old


def _zeroed(v, size=1):
    """v, or 0 if it is only a rounding error (inside _MoreDigits)."""
    return Num(0) if abs(v) < size * Num(10) ** (10 - Num.precision) else v


# ---------------------------------------------------------------------------
# Kepler's equation
# ---------------------------------------------------------------------------

def solve_kepler(M, e):
    """Solve Kepler's equation E - e*sin(E) = M, which says where on its orbit something is.

    Parameters
    ----------
    M : number
        The mean anomaly in radians. It goes up evenly with time, by 2 pi for each turn.
    e : number
        The eccentricity: 0 or more, but not 1. Above 1, this solves e*sinh(H) - H = M for a hyperbola.

    Returns
    -------
    Num
        The eccentric anomaly E or H, to all digits.

    Raises
    ------
    ValueError
        If e is negative or 1, or something isn't real.

    See Also
    --------
    Orbit : Whole orbits, which use this.

    Examples
    --------
    >>> E = solve_kepler(1, 0.5)
    >>> E
    Num('1.4987011335178483140579854972562399015906955525474')
    >>> E - 0.5*sin(E)
    Num('1')
    """
    M, e = Num(M), Num(e)
    if not (M.is_real() and e.is_real()) or e < 0 or e == 1:
        raise ValueError("M and e must be real, and e can't be negative or 1")
    if M < 0:
        return -solve_kepler(-M, e)
    with _MoreDigits(e):
        x = _elliptic(M, e) if e < 1 else _hyperbolic(M, e)
    return x + 0


def _newton(x, e, step):
    """Newton's method from the side where it goes down to the answer."""
    small = Num(10) ** (5 + _lost(e) - Num.precision)
    for _ in range(1000):
        d = step(x)
        x = x - d
        if abs(d) <= small * max(abs(x), small):
            return x
    raise ArithmeticError("Kepler's equation wasn't solved")


def _elliptic(M, e):
    turns = floor(M / (2 * pi()) + Num("0.5"))
    whole = 2 * pi() * turns
    M = M - whole
    sign, M = (-1, -M) if M < 0 else (1, M)
    if not M:
        return whole
    x = _newton(min(M + e, pi()), e, lambda x: (x - e * sin(x) - M) / (1 - e * cos(x)))
    return whole + sign * x


def _hyperbolic(M, e):
    if not M:
        return M
    start = asinh(M / (e - 1))
    other = ln(2 * M / e + Num("1.8")) + 1             # smaller, if e is close to 1
    if other < start and e * sinh(other) - other > M:
        start = other
    return _newton(start, e, lambda x: (e * sinh(x) - x - M) / (e * cosh(x) - 1))


# ---------------------------------------------------------------------------
# Orbits
# ---------------------------------------------------------------------------

class Orbit:
    """An orbit in the gravity of one body: a circle, an ellipse, a parabola or a hyperbola.

    Parameters
    ----------
    a : number, str or Quantity, optional
        Half of the long axis, like "7000 km". For a circle that is the radius. It is negative for a
        hyperbola.
    e : number, optional
        The eccentricity: 0 for a circle, below 1 for an ellipse, 1 for a parabola, and above 1 for a
        hyperbola.
    inclination : number or str, optional
        The angle between the orbit and the xy plane, like "51.6 deg". Plain numbers are radians.
    node : number or str, optional
        The angle from the x axis to where the orbit comes up through the xy plane.
    periapsis : number or str, optional
        The angle from there to the closest point, along the orbit.
    mean_anomaly : number or str, optional
        Where it is at t = 0: how much time went by since the closest point, as an angle where a whole
        period is 360 degrees.
    closest : number, str or Quantity, optional
        The smallest distance from the center. You can give it instead of a, and must for a parabola.
    around : str, CelestialBody, Quantity or number
        The center: a name such as "sun", "earth" or "mars", a mass such as "5e24 kg", or, to work
        without units, a plain number for the gravitational constant times the mass.

    Raises
    ------
    ValueError
        If there is no such orbit, or a unit doesn't fit.
    TypeError
        If neither a nor closest is given, or both are.

    See Also
    --------
    Orbit.from_state : The orbit from a position and a velocity.
    Orbit.through : The orbit from one place to another in a given time.
    celestial_body : The planets and their orbits.
    hohmann_transfer : From one round orbit to another.

    Notes
    -----
    With a center that has a name or a mass, answers are Quantities in SI units, and angles in degrees.
    Plain numbers are taken in SI units. With a plain number as the center, everything is a plain
    number, and angles are in radians.

    .a, .e, .inclination, .node, .periapsis, .mean_anomaly, .closest and .farthest describe the orbit. For
    a circle, the closest point is where it comes up through the plane, and if the orbit is in the plane, that
    is on the x axis.

    It is the exact motion of two bodies, where the smaller one has no mass worth mentioning.

    Examples
    --------
    The space station:

    >>> station = Orbit("6790 km", inclination="51.6 deg", around="earth")
    >>> f"{station.period.to('min'):.4}"
    '92.8 min'
    >>> f"{station.speed(0).to('km/s'):.4}"
    '7.662 km/s'

    Halley's comet, 10 years after it was closest to the sun:

    >>> halley = Orbit("17.834 au", e=0.96714, around="sun")
    >>> f"{halley.closest.to('au'):.3}, {halley.distance('10 yr').to('au'):.4}"
    '0.586 au, 21.42 au'

    Without units:

    >>> Orbit(1, e=0.5, around=1).period
    Num('6.2831853071795864769252867665590057683943387987502')
    """

    def __init__(self, a=None, e=0, inclination=0, node=0, periapsis=0, mean_anomaly=0, closest=None, around=None):
        if around is None:
            raise TypeError('say what the orbit goes around, like around="earth" or around=1')
        if (a is None) == (closest is None):
            raise TypeError("give either a or closest")
        self._mu, self._units = _pull(around)
        self.e = Num(e)
        if not self.e.is_real() or self.e < 0:
            raise ValueError("the eccentricity must be 0 or more")
        if a is not None:
            a = _plain(a, "m", self._units)
            if self.e == 1:
                raise ValueError("a parabola has no a, so give closest")
            if not a or (a > 0) != (self.e < 1):
                raise ValueError("a must be positive for an ellipse (e < 1) and negative for a hyperbola (e > 1)")
            with _MoreDigits():
                self._q = a * (1 - self.e)
        else:
            self._q = _plain(closest, "m", self._units)
            if not self._q > 0:
                raise ValueError("closest must be positive")
        self._angles = [_plain(v, "deg", self._units) for v in (inclination, node, periapsis, mean_anomaly)]
        if not all(isinstance(v, Num) and v.is_real() for v in self._angles + [self._q]):
            raise ValueError("sizes and angles must be real numbers")

    # ---- other ways to make one ----

    @classmethod
    def from_state(cls, position, velocity, around):
        """The orbit of something at a place with a velocity.

        Parameters
        ----------
        position, velocity : list, Vector or Quantity
            Three parts each, or two for an orbit in the xy plane.
        around : str, CelestialBody, Quantity or number
            The center, as for Orbit.

        Returns
        -------
        Orbit
            It is at that place at t = 0.

        Raises
        ------
        ValueError
            If it moves straight to or away from the center, or a unit doesn't fit.

        Examples
        --------
        >>> orbit = Orbit.from_state(["7000 km", 0, 0], [0, "9 km/s", 0], around="earth")
        >>> f"{orbit.e:.4}, {orbit.farthest.to('km'):.6}"
        '0.4225, 17241.5 km'
        """
        mu, units = _pull(around)
        with _MoreDigits():
            r, v = _plain(position, "m", units), _plain(velocity, "m/s", units)
            r, v = (Vector(list(w) + [0]) if len(w) == 2 else w for w in (r, v))
            if len(r) != 3 or len(v) != 3:
                raise ValueError("a position and a velocity need 2 or 3 parts")
            far, h = abs(r), r.cross(v)
            if not far or abs(h) <= far * abs(v) * Num(10) ** (12 - Num.precision):
                raise ValueError("it moves straight to or away from the center, which isn't an orbit")
            up, size = h / abs(h), h.dot(h) / mu
            pointing = v.cross(h) / mu - r / far               # to the closest point, with length e
            tiny = Num(10) ** (20 - Num.precision)             # what rounding can do to the input
            e = abs(pointing)
            if e < tiny:
                e = Num(0)
            if abs(e - 1) < tiny:
                e = Num(1)
            flat = sqrt(up[0]**2 + up[1]**2)
            flat = Num(0) if flat < tiny else flat
            i = atan2(flat, up[2])
            node = atan2(up[0], -up[1]) if flat else Num(0)
            x = Vector(cos(node), sin(node), 0)                # to the node, and a right angle on from it
            y = up.cross(x)
            w = atan2(pointing.dot(y), pointing.dot(x)) if e else Num(0)
            now = atan2(r.dot(y), r.dot(x)) - w
            orbit = object.__new__(cls)
            orbit._mu, orbit._units, orbit.e, orbit._q = mu, units, e, size / (1 + e)
        # From the rounded e and size, so that they go together
        orbit.e, orbit._q = orbit.e + 0, orbit._q + 0
        with _MoreDigits(orbit.e):
            M = orbit._mean_from_true(now)
        orbit._angles = [v + 0 for v in (i, _turned(node), _turned(w), M)]
        return orbit

    @classmethod
    def through(cls, start, end, time, around, backwards=False):
        """The orbit that goes from one place to another in a given time: Lambert's problem.

        Parameters
        ----------
        start, end : list, Vector or Quantity
            The places, with three parts each, or two in the xy plane.
        time : number, str or Quantity
            How long it takes.
        around : str, CelestialBody, Quantity or number
            The center, as for Orbit.
        backwards : bool, optional
            Orbits go around counterclockwise, seen from the positive z axis, as the planets do. With True
            it goes the other way.

        Returns
        -------
        Orbit
            It is at the start at t = 0, and at the end after that time, before it has gone around once.

        Raises
        ------
        ValueError
            If the places and the center are on a line, so that the plane of the orbit isn't known, or
            the time isn't positive.

        Examples
        --------
        >>> orbit = Orbit.through([1, 0], [0, 2], 2, around=1)
        >>> orbit.velocity(0)
        Vector(0.049585453364392452640147053425261535939650833477821, 1.3654971298035837684948039531534610296336106242996, 0)
        >>> f"{orbit.position(2)[1]:.10}"
        '2'
        """
        mu, units = _pull(around)
        with _MoreDigits():
            a, b, time = _plain(start, "m", units), _plain(end, "m", units), _plain(time, "s", units)
            a, b = (Vector(list(w) + [0]) if len(w) == 2 else w for w in (a, b))
            if not time > 0:
                raise ValueError("the time must be positive")
            v = _lambert(a, b, time, mu, backwards)
            return cls.from_state(_given(a, "m", units), _given(v, "m/s", units),
                                  Quantity(mu, "m^3/s^2") if units else mu)

    # ---- what it looks like ----

    def _out(self, v, unit):
        return _given(v, unit, self._units)

    @property
    def kind(self):
        """'circle', 'ellipse', 'parabola' or 'hyperbola'."""
        return "circle" if not self.e else "ellipse" if self.e < 1 else "parabola" if self.e == 1 else "hyperbola"

    @property
    def a(self):
        """Half of the long axis. It is negative for a hyperbola."""
        if self.e == 1:
            raise ValueError("a parabola has no a")
        return self._out(self._a(), "m")

    def _a(self):
        return self._q / (1 - self.e)

    @property
    def closest(self):
        """The smallest distance from the center."""
        return self._out(self._q, "m")

    @property
    def farthest(self):
        """The largest distance from the center."""
        self._closed("it has no farthest point")
        return self._out(self._a() * (1 + self.e), "m")

    def _closed(self, what):
        if self.e >= 1:
            raise ValueError(f"this orbit is a {self.kind}, so {what}")

    inclination = property(lambda self: self._out(self._angles[0], "deg"),
                           doc="The angle between the orbit and the xy plane.")
    node = property(lambda self: self._out(self._angles[1], "deg"),
                    doc="The angle from the x axis to where it comes up through the xy plane.")
    periapsis = property(lambda self: self._out(self._angles[2], "deg"),
                         doc="The angle from there to the closest point, along the orbit.")
    mean_anomaly = property(lambda self: self._out(_turned(self._angles[3]) if self.e < 1 else self._angles[3], "deg"),
                            doc="The mean anomaly at t = 0.")

    @property
    def period(self):
        """The time for one turn."""
        self._closed("it never comes back")
        return self._out(2 * pi() / self._rate(), "s")

    def _rate(self):
        """How fast the mean anomaly goes up."""
        if self.e == 1:
            return sqrt(self._mu / (2 * self._q**3))
        return sqrt(self._mu / abs(self._a())**3)

    @property
    def energy(self):
        """Kinetic plus potential energy, for each kilogram."""
        v = -self._mu * (1 - self.e) / (2 * self._q)
        return Quantity(v, "J/kg") if self._units else v

    @property
    def angular_momentum(self):
        """The angular momentum for each kilogram, as a number."""
        return self._out(sqrt(self._mu * self._size()), "m^2/s")

    def _size(self):
        return self._q * (1 + self.e)

    def __repr__(self):
        def short(q):
            return f"{q:.6}" if isinstance(q, (Quantity, Num)) else str(q)
        size = f"closest={short(self.closest)}" if self.e >= 1 else f"a={short(self.a)}"
        return f"<{self.kind}: {size}, e={self.e:.6}, inclination={short(self.inclination)}>"

    # ---- where it is ----

    def _mean_from_true(self, nu):
        e = self.e
        if e == 1:
            D = tan(nu / 2)
            return D + D**3 / 3
        if e < 1:
            E = atan2(sqrt(1 - e**2) * sin(nu), e + cos(nu))
            return E - e * sin(E)
        nu = atan2(sin(nu), cos(nu))
        if 1 + e * cos(nu) <= 0:
            raise ValueError("a hyperbola doesn't reach this angle")
        x = tan(nu / 2) * sqrt((e - 1) / (e + 1))
        H = ln((1 + x) / (1 - x))
        return e * sinh(H) - H

    def _mean(self, t):
        return self._angles[3] + self._rate() * _plain(t, "s", self._units)

    def _flat(self, t):
        """(x, y, x', y') in the plane of the orbit, with the closest point on the x axis."""
        M, e, q, mu = self._mean(t), self.e, self._q, self._mu
        if e == 1:
            # D + D^3/3 = M, with D the tangent of half the angle
            w = asinh(3 * M / 2) / 3
            D = 2 * sinh(w)
            r, speed = q * (1 + D * D), sqrt(2 * mu / q)
            return q * (1 - D * D), 2 * q * D, -speed * D * q / r, speed * q / r
        a, n = self._a(), self._rate()
        if e < 1:
            E = -_elliptic(-M, e) if M < 0 else _elliptic(M, e)
            c, s, b = cos(E), sin(E), a * sqrt(1 - e**2)
            rate = n / (1 - e * c)
            return a * (c - e), b * s, -a * s * rate, b * c * rate
        H = -_hyperbolic(-M, e) if M < 0 else _hyperbolic(M, e)
        c, s, b = cosh(H), sinh(H), -a * sqrt(e**2 - 1)
        rate = n / (e * c - 1)
        return a * (c - e), b * s, a * s * rate, b * c * rate

    def _directions(self):
        """The unit vectors to the closest point, and at a right angle to it in the plane of the orbit."""
        i, node, w, _ = self._angles
        ci, si, cn, sn, cw, sw = cos(i), sin(i), cos(node), sin(node), cos(w), sin(w)
        return (Vector(cn * cw - sn * sw * ci, sn * cw + cn * sw * ci, sw * si),
                Vector(-cn * sw - sn * cw * ci, -sn * sw + cn * cw * ci, cw * si))

    def _state(self, t):
        small = Num(10) ** (2 - Num.precision)
        with _MoreDigits(self.e):
            x, y, vx, vy = self._flat(t)
            p, q = self._directions()
            r, v = p * x + q * y, p * vx + q * vy
            # A time like pi()/2 is rounded, so parts that are this small mean nothing
            return tuple(Vector([Num(0) if abs(c) < small * abs(w) else c for c in w]) for w in (r, v))

    def position(self, t):
        """Where it is at the time t.

        Parameters
        ----------
        t : number, str or Quantity
            The time, like "3 h".

        Returns
        -------
        Vector or Quantity
            Three parts, seen from the center.

        Examples
        --------
        >>> Orbit(1, around=1).position(pi()/2)
        Vector(0, 1, 0)
        """
        return self._out(self._state(t)[0], "m")

    def velocity(self, t):
        """Its velocity at the time t.

        Parameters
        ----------
        t : number, str or Quantity
            The time.

        Returns
        -------
        Vector or Quantity
            Three parts.

        Examples
        --------
        >>> Orbit(1, around=1).velocity(pi())
        Vector(0, -1, 0)
        """
        return self._out(self._state(t)[1], "m/s")

    def distance(self, t):
        """The distance from the center at the time t."""
        with _MoreDigits(self.e):
            x, y, _, _ = self._flat(t)
            r = sqrt(x * x + y * y)
        return self._out(r, "m")

    def speed(self, t):
        """How fast it is at the time t."""
        with _MoreDigits(self.e):
            _, _, vx, vy = self._flat(t)
            v = sqrt(vx * vx + vy * vy)
        return self._out(v, "m/s")

    def true_anomaly(self, t):
        """The angle from the closest point to where it is at the time t, seen from the center.

        It is from 0 to 360 degrees, or for a parabola or hyperbola negative before the closest point."""
        with _MoreDigits(self.e):
            x, y, _, _ = self._flat(t)
            nu = atan2(y, x)
            nu = _turned(nu) if self.e < 1 else nu
        return self._out(nu, "deg")

    def time_at(self, true_anomaly):
        """When it is at an angle from the closest point.

        Parameters
        ----------
        true_anomaly : number, str or Quantity
            The angle, seen from the center.

        Returns
        -------
        Num or Quantity
            The first such time after t = 0, or for a parabola or hyperbola the only one.

        Raises
        ------
        ValueError
            If a hyperbola doesn't reach this angle.

        Examples
        --------
        >>> Orbit(1, e=0.5, around=1).time_at(pi())
        Num('3.1415926535897932384626433832795028841971693993751')
        """
        with _MoreDigits(self.e):
            M = self._mean_from_true(_plain(true_anomaly, "deg", self._units)) - self._angles[3]
            if self.e < 1:
                M = _turned(M)
            t = M / self._rate()
        return self._out(t, "s")

    def curve(self, unit=None, dimensions=3):
        """The shape of the orbit, to plot it.

        Parameters
        ----------
        unit : str, optional
            The unit of length, like "au". Without it, meters.
        dimensions : int, optional
            3, or 2 for only x and y.

        Returns
        -------
        VectorFunction
            The place for each angle from the closest point, in radians.

        Examples
        --------
        >>> Orbit("1 au", e=0.5, around="sun").curve("au")(0)
        Vector(0.5, 0, 0)
        """
        if dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        size, e = self._size(), self.e
        if unit is not None:
            if not self._units:
                raise ValueError("this orbit has no units")
            size = Quantity(size, "m").to(unit).value
        with _MoreDigits():
            p, q = self._directions()
            p, q = Vector([_zeroed(c) for c in p]), Vector([_zeroed(c) for c in q])

        def part(k):
            return lambda angle: size * (p[k] * cos(angle) + q[k] * sin(angle)) / (1 + e * cos(angle))
        return Vector(*[part(k) for k in range(dimensions)])

    def relativistic_precession(self):
        """How far the closest point moves on during each turn, by general relativity.

        Returns
        -------
        Quantity
            The angle.

        Raises
        ------
        ValueError
            If the orbit isn't closed, or has no units.

        Examples
        --------
        For Mercury, the famous 43 arcseconds in a century:

        >>> mercury = celestial_body("mercury").orbit
        >>> f"{mercury.relativistic_precession().to('arcsec') * (Quantity('100 yr')/mercury.period):.4}"
        '42.98 arcsec'
        """
        self._closed("it only comes by once")
        if not self._units:
            raise ValueError("this needs an orbit with units")
        return self._out(6 * pi() * self._mu / (Num(299792458)**2 * self._size()), "deg")


def _turned(angle):
    """The same angle, from 0 to 2 pi."""
    turn = 2 * pi()
    angle = angle - turn * floor(angle / turn)
    return Num(0) if turn - angle < Num(10) ** (10 - Num.precision) else angle


# ---------------------------------------------------------------------------
# Lambert's problem, with a universal variable z: for an ellipse it is the square of how much the
# eccentric anomaly changes, and for a hyperbola minus that. The time goes up with z.
# ---------------------------------------------------------------------------

def _stumpff(z):
    """(1 - cos(sqrt(z)))/z and (sqrt(z) - sin(sqrt(z)))/sqrt(z)**3, also for z <= 0."""
    if abs(z) < 1:
        C, S, term, k = Num(0), Num(0), Num(1) / 2, 2
        while abs(term) > Num(10) ** (-Num.precision - 3):
            C += term
            S += term / (k + 1)
            term = -term * z / ((k + 1) * (k + 2))
            k += 2
            if not z:
                break
        return C, S
    if z > 0:
        s = sqrt(z)
        return (1 - cos(s)) / z, (s - sin(s)) / s**3
    s = sqrt(-z)
    return (1 - cosh(s)) / z, (sinh(s) - s) / s**3


def _lambert(a, b, time, mu, backwards):
    """The velocity at a."""
    ra, rb = abs(a), abs(b)
    if not ra or not rb:
        raise ValueError("a place can't be the center itself")
    normal = a.cross(b)
    if abs(normal) <= ra * rb * Num(10) ** (12 - Num.precision):
        raise ValueError("the places and the center are on a line, so the plane of the orbit isn't known. "
                         "For an orbit to the other side, move one of them a little")
    c = a.dot(b) / (ra * rb)
    short = (normal[2] >= 0) != backwards               # does it go around by less than half a turn?
    A = sqrt(ra * rb * (1 + c)) * (1 if short else -1)

    def y_at(z):
        C, S = _stumpff(z)
        return ra + rb + A * (z * S - 1) / sqrt(C), C, S

    def gap(z):
        """The time for this z minus the wanted one, or None if z is too small."""
        y, C, S = y_at(z)
        if y <= 0:
            return None
        x = sqrt(y / C)
        return (x**3 * S + A * sqrt(y)) / sqrt(mu) - time
    high = (2 * pi())**2
    low = -Num(1)
    while True:
        g = gap(low)
        if g is None or g < 0:
            break
        low = low * 2
    # Bisection until the ends are close together, then steps with the secant
    top = high
    for k in range(60):
        middle = (low + top) / 2
        g = gap(middle)
        if g is None or g < 0:
            low = middle
        else:
            top = middle
    z0, z1 = low, top
    g0, g1 = gap(z0), gap(z1)
    small = Num(10) ** (5 - Num.precision)
    for _ in range(60):
        if g0 is None or g1 == g0 or not g1:
            break
        z0, z1, g0 = z1, z1 - g1 * (z1 - z0) / (g1 - g0), g1
        g1 = gap(z1)
        if g1 is None:
            raise ArithmeticError("this orbit wasn't found")
        if abs(z1 - z0) <= small * max(abs(z1), Num(1)):
            break
    y, _, _ = y_at(z1)
    return (b - a * (1 - y / ra)) / (A * sqrt(y / mu))


# ---------------------------------------------------------------------------
# From one round orbit to another
# ---------------------------------------------------------------------------

class Transfer(namedtuple("Transfer", "burns total time orbits")):
    """A way from one round orbit to another.

    See Also
    --------
    hohmann_transfer : The cheapest way with two burns.
    bi_elliptic_transfer : With three burns.

    Notes
    -----
    .burns are the changes of speed in the direction of flight, in order, and .total is the sum of their
    sizes. .time is how long it takes, and .orbits are the parts of the way.

    Examples
    --------
    >>> way = hohmann_transfer(1, 4, around=1)
    >>> way.orbits
    [<ellipse: a=2.5, e=0.6, inclination=0>]
    """

    __slots__ = ()


def _transfer(sizes, around):
    """A Transfer through ellipses that touch round orbits with these radii."""
    mu, units = _pull(around)
    with _MoreDigits():
        r = [_plain(v, "m", units) for v in sizes]
        if not all(v.is_real() and v > 0 for v in r):
            raise ValueError("the radii must be positive")
        speeds = [(sqrt(mu / r[0]), sqrt(mu / r[-1]))]
        burns, time, last = [], Num(0), speeds[0][0]
        ellipses = []
        for a, b in zip(r, r[1:]):
            half = (a + b) / 2
            burns.append(sqrt(mu * (2 / a - 1 / half)) - last)
            last = sqrt(mu * (2 / b - 1 / half))
            time += pi() * sqrt(half**3 / mu)
            ellipses.append((half, abs(a - b) / (a + b), a > b))
        burns.append(speeds[0][1] - last)
    center = Quantity(mu, "m^3/s^2") if units else mu
    turned, orbits = Num(0), []
    for half, e, inward in ellipses:                    # each one starts where the last one ended
        w = turned + (pi() if inward else 0)
        orbits.append(Orbit(_given(half, "m", units), e + 0, periapsis=w if w < 2 * pi() else 0,
                            mean_anomaly=pi() if inward else 0, around=center))
        turned = pi() - turned
    return Transfer([_given(v, "m/s", units) for v in burns], _given(sum(map(abs, burns), Num(0)), "m/s", units),
                    _given(time, "s", units), orbits)


def hohmann_transfer(r1, r2, around):
    """The way from one round orbit to another with half an ellipse, which needs the least fuel of all
    ways with two burns.

    Parameters
    ----------
    r1, r2 : number, str or Quantity
        The radii of the two orbits, like "7000 km". That is from the center, not from the ground.
    around : str, CelestialBody, Quantity or number
        The center, as for Orbit.

    Returns
    -------
    Transfer
        With .burns, .total, .time and .orbits.

    Raises
    ------
    ValueError
        If a radius isn't positive, or a unit doesn't fit.

    See Also
    --------
    bi_elliptic_transfer : Can be cheaper, if one orbit is more than 11.94 times as large.
    Orbit.through : When you want to be there at another time.

    Examples
    --------
    From a low orbit around the Earth to where satellites stay above the same place:

    >>> way = hohmann_transfer("6678 km", "42164 km", around="earth")
    >>> [f"{burn.to('km/s'):.4}" for burn in way.burns]
    ['2.426 km/s', '1.467 km/s']
    >>> f"{way.time.to('h'):.3}"
    '5.28 h'
    """
    return _transfer([r1, r2], around)


def bi_elliptic_transfer(r1, r2, far, around):
    """The way from one round orbit to another with two half ellipses, by way of a point farther out.

    Parameters
    ----------
    r1, r2 : number, str or Quantity
        The radii of the two orbits.
    far : number, str or Quantity
        How far out it goes in between.
    around : str, CelestialBody, Quantity or number
        The center, as for Orbit.

    Returns
    -------
    Transfer
        With .burns, .total, .time and .orbits.

    Raises
    ------
    ValueError
        If a radius isn't positive, or a unit doesn't fit.

    See Also
    --------
    hohmann_transfer : With only one ellipse.

    Notes
    -----
    It saves fuel if one orbit is more than 15.58 times as large as the other, and between 11.94 and that if
    far is large enough. But it takes much longer.

    Examples
    --------
    >>> f"{hohmann_transfer(1, 20, around=1).total:.4}, {bi_elliptic_transfer(1, 20, 100, around=1).total:.4}"
    '0.5347, 0.5159'
    """
    return _transfer([r1, far, r2], around)
