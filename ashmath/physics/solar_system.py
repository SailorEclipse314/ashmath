"""The sun, the planets and the large moons: their sizes, and where they are on a date."""

import re

from ..constants.physical import gravitational_constant
from ..core.functions import pi, root, sqrt
from ..core.num import Num
from .orbits import _MoreDigits, _turned, Orbit
from .quantities import Quantity

__all__ = ["CelestialBody", "celestial_body", "celestial_bodies", "julian_date"]


# ---------------------------------------------------------------------------
# From the Jet Propulsion Laboratory (ssd.jpl.nasa.gov): the masses of DE440, and the mean radii and
# rotations of the planets. A minus is for those that turn the other way. For the planets that have
# moons, except the Earth, the mass is with the moons.
# name: (G*M in km^3/s^2, mean radius in km, days for one turn)
# ---------------------------------------------------------------------------

_BODIES = {
    "sun": ("132712440041.279419", "695700", "25.05"),
    "mercury": ("22031.868551", "2439.4", "58.6462"),
    "venus": ("324858.592", "6051.8", "-243.018"),
    "earth": ("398600.435507", "6371.0084", "0.99726968"),
    "moon": ("4902.800118", "1737.4", None),
    "mars": ("42828.375816", "3389.5", "1.02595676"),
    "jupiter": ("126712764.1", "69911", "0.41354"),
    "saturn": ("37940584.8418", "58232", "0.44401"),
    "uranus": ("5794556.4", "25362", "-0.71833"),
    "neptune": ("6836527.10058", "24622", "0.67125"),
    "pluto": ("975.5", "1188.3", "-6.3872"),
    "phobos": ("0.0007087", "11.08", None),
    "deimos": ("0.0000962", "6.2", None),
    "io": ("5959.91547", "1821.49", None),
    "europa": ("3202.7121", "1560.8", None),
    "ganymede": ("9887.83275", "2631.2", None),
    "callisto": ("7179.2834", "2410.3", None),
    "titan": ("8978.1371", "2574.76", None),
    "triton": ("1428.49546", "1352.6", None),
}

# Planet: what it goes around, half of the long axis in km, eccentricity. The moons turn once in each orbit.
_MOONS = {
    "moon": ("earth", "384400", "0.0554"), "phobos": ("mars", "9375", "0.015"),
    "deimos": ("mars", "23457", "0"), "io": ("jupiter", "421800", "0.004"),
    "europa": ("jupiter", "671100", "0.009"), "ganymede": ("jupiter", "1070400", "0.001"),
    "callisto": ("jupiter", "1882700", "0.007"), "titan": ("saturn", "1221900", "0.029"),
    "triton": ("neptune", "354800", "0"),
}

# E. M. Standish, "Approximate positions of the planets", table 1, for the years 1800 to 2050:
# a in au, e, inclination, mean longitude, longitude of the closest point and of the node, in degrees,
# on 2000 January 1 at noon, and how much they change in 100 years. The Earth is the center of
# mass of the Earth and the Moon.
_ELEMENTS = {
    "mercury": ("0.38709927 0.20563593 7.00497902 252.25032350 77.45779628 48.33076593",
                "0.00000037 0.00001906 -0.00594749 149472.67411175 0.16047689 -0.12534081"),
    "venus": ("0.72333566 0.00677672 3.39467605 181.97909950 131.60246718 76.67984255",
              "0.00000390 -0.00004107 -0.00078890 58517.81538729 0.00268329 -0.27769418"),
    "earth": ("1.00000261 0.01671123 -0.00001531 100.46457166 102.93768193 0",
              "0.00000562 -0.00004392 -0.01294668 35999.37244981 0.32327364 0"),
    "mars": ("1.52371034 0.09339410 1.84969142 -4.55343205 -23.94362959 49.55953891",
             "0.00001847 0.00007882 -0.00813131 19140.30268499 0.44441088 -0.29257343"),
    "jupiter": ("5.20288700 0.04838624 1.30439695 34.39644051 14.72847983 100.47390909",
                "-0.00011607 -0.00013253 -0.00183714 3034.74612775 0.21252668 0.20469106"),
    "saturn": ("9.53667594 0.05386179 2.48599187 49.95424423 92.59887831 113.66242448",
               "-0.00125060 -0.00050991 0.00193609 1222.49362201 -0.41897216 -0.28867794"),
    "uranus": ("19.18916464 0.04725744 0.77263783 313.23810451 170.95427630 74.01692503",
               "-0.00196176 -0.00004397 -0.00242939 428.48202785 0.40805281 0.04240589"),
    "neptune": ("30.06992276 0.00859048 1.77004347 -55.12002969 44.96476227 131.78422574",
                "0.00026291 0.00005105 0.00035372 218.45945325 -0.32241464 -0.00508664"),
    "pluto": ("39.48211675 0.24882730 17.14001206 238.92903833 224.06891629 110.30393684",
              "-0.00031596 0.00005170 0.00004818 145.20780515 -0.04062942 -0.01183482"),
}


def julian_date(date):
    """The Julian date: how many days went by since noon on January 1 of the year -4712.

    Parameters
    ----------
    date : str
        Like "2026-12-25" or "2026-12-25 18:30". Without a time it is noon.

    Returns
    -------
    Num
        The days. The difference of two of them is the time in between.

    Raises
    ------
    ValueError
        If there is no such date.

    See Also
    --------
    CelestialBody.position : Where a planet is on a date.

    Notes
    -----
    Up to October 4, 1582, dates are taken in the Julian calendar, and from October 15 in the one we use
    now. There are none in between. The year 0 is 1 BC, and -1 is 2 BC.

    Examples
    --------
    >>> julian_date("2000-01-01")
    Num('2451545')
    >>> julian_date("2026-12-25") - julian_date("2026-01-01")
    Num('358')
    """
    match = re.fullmatch(r"\s*(-?\d+)-(\d\d?)-(\d\d?)(?:[T ]+(\d\d?):(\d\d)(?::(\d\d(?:\.\d+)?))?)?\s*", str(date))
    if not match:
        raise ValueError(f'write the date like "2026-12-25" or "2026-12-25 18:30", not {date!r}')
    year, month, day = (int(v) for v in match.groups()[:3])
    hour, minute = int(match[4] or 12), int(match[5] or 0)
    second = Num(match[6] or 0)
    new = (year, month, day) >= (1582, 10, 15)
    leap = year % 4 == 0 and (not new or year % 100 != 0 or year % 400 == 0)
    days = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if not 1 <= month <= 12 or not 1 <= day <= days[month - 1] or hour > 24 or minute > 59 or second >= 60 \
            or (1582, 10, 4) < (year, month, day) < (1582, 10, 15):
        raise ValueError(f"there is no date {date}")
    y, m = (year, month) if month > 2 else (year - 1, month + 12)     # March is the first month
    count = 365 * y + y // 4 + (153 * (m - 3) + 2) // 5 + day + 1721117
    count += y // 400 - y // 100 + 2 if new else 0
    return count + (Num(hour) - 12) / 24 + Num(minute) / 1440 + second / 86400


class CelestialBody:
    """The sun, a planet or a moon.

    See Also
    --------
    celestial_body : How to get one.
    Orbit : Orbits around it.

    Notes
    -----
    All answers are Quantities.

    .name is its name, .mass the mass, .gm the gravitational constant times the mass (which is known much better
    than the mass), .radius the mean radius, .day the time in which it turns once relative to the stars, and
    .center the name of what it goes around.

    For planets with moons, apart from the Earth, the mass includes the moons.

    Examples
    --------
    >>> mars = celestial_body("mars")
    >>> f"{mars.gravity:.3}, {mars.escape_speed.to('km/s'):.3}"
    '3.73 m/s^2, 5.03 km/s'
    >>> f"{mars.orbit.period.to('day'):.4}"
    '687 day'
    >>> f"{mars.distance_to('earth', '2027-02-19').to('au'):.3}"
    '0.678 au'
    """

    def __init__(self, name, gm, radius, day, center):
        self.name, self.center = name, center
        self.gm, self.radius = Quantity(gm, "km^3/s^2").to("m^3/s^2"), Quantity(radius, "km").to("m")
        self._day = day

    def __repr__(self):
        return f"<{self.name}: radius {self.radius.to('km'):.4}, G*M {self.gm.to('km^3/s^2'):.4}>"

    @property
    def mass(self):
        """The mass."""
        return Quantity(self.gm.value / gravitational_constant.value, "kg")

    @property
    def day(self):
        """The time for one turn, relative to the stars. It is negative if it turns the other way."""
        if self._day is None:
            return self.orbit.period                    # a moon always shows the same side
        return Quantity(self._day, "day").to("s")

    @property
    def density(self):
        """The mean density."""
        return Quantity(3 * self.mass.value / (4 * pi() * self.radius.value**3), "kg/m^3")

    @property
    def gravity(self):
        """The acceleration of falling things on the surface."""
        return Quantity(self.gm.value / self.radius.value**2, "m/s^2")

    @property
    def escape_speed(self):
        """The speed that is enough to never fall back."""
        return Quantity(sqrt(2 * self.gm.value / self.radius.value), "m/s")

    @property
    def synchronous_radius(self):
        """The radius of the round orbit that takes as long as one turn, so that a satellite there stays above
        the same place."""
        return Quantity(root(self.gm.value * (self.day.value / (2 * pi()))**2, 3), "m")

    @property
    def hill_radius(self):
        """How far away moons can be without being lost to what this one goes around."""
        orbit, center = self._needs_center(), celestial_body(self.center)
        return Quantity(orbit.closest.value * root(self.gm.value / (3 * center.gm.value), 3), "m")

    @property
    def sphere_of_influence(self):
        """How far away a spacecraft is more in its hold than in that of what it goes around."""
        orbit, center = self._needs_center(), celestial_body(self.center)
        return Quantity(orbit.a.value * (self.gm.value / center.gm.value) ** Num("0.4"), "m")

    def _needs_center(self):
        if self.center is None:
            raise ValueError(f"the {self.name} doesn't go around anything here")
        return self.orbit

    @property
    def orbit(self):
        """Its orbit, where t = 0 is noon on January 1, 2000. For a moon it only has the right size and
        shape, not the right directions."""
        if self.center is None:
            raise ValueError(f"the {self.name} doesn't go around anything here")
        if self.name in _MOONS:
            _, a, e = _MOONS[self.name]
            return Orbit(Quantity(a, "km"), e, around=self.center)
        return self.orbit_on("2000-01-01")

    def orbit_on(self, date):
        """The orbit of a planet as it is on a date. The other planets change it slowly.

        Parameters
        ----------
        date : str
            From 1800 to 2050, like "2026-12-25".

        Returns
        -------
        Orbit
            Around the sun, with t = 0 on that date. The xy plane is the one of the Earth's orbit in the year
            2000, and the x axis points to where the sun is at the start of spring.

        Raises
        ------
        ValueError
            If it isn't a planet, or the date is too far away.

        Examples
        --------
        >>> f"{celestial_body('mars').orbit_on('2026-12-25').e:.4}"
        '0.09342'
        """
        if self.name not in _ELEMENTS:
            raise ValueError(f"only the planets have dates, not the {self.name}")
        days = julian_date(date) - 2451545
        if not -73049 <= days <= 18628:
            raise ValueError("the positions of the planets are only for the years 1800 to 2050")
        with _MoreDigits():
            a, e, i, L, w, node = (Num(v) + Num(change) * days / 36525
                                   for v, change in zip(*(row.split() for row in _ELEMENTS[self.name])))
            turn = pi() / 180
            angles = [i * turn, _turned(node * turn), _turned((w - node) * turn), _turned((L - w) * turn)]
        i, node, w, M = (v + 0 for v in angles)
        return Orbit(Quantity(a + 0, "au"), e + 0, i, node, w, M, around="sun")

    def position(self, date):
        """Where a planet is on a date, seen from the sun.

        Parameters
        ----------
        date : str
            From 1800 to 2050, like "2026-12-25" or "2026-12-25 18:30".

        Returns
        -------
        Quantity
            A vector, in the axes that orbit_on describes. Seen from the sun, its direction is right to about
            0.02 degrees, or 0.2 degrees for Jupiter and Saturn.

        Raises
        ------
        ValueError
            If it isn't a planet, or the date is too far away.

        Examples
        --------
        >>> place = celestial_body("earth").position("2000-03-20 07:35")
        >>> f"{place.to('au'):.3f}"
        'Vector(-0.996, 0.000, 0.000) au'
        """
        if self.name == "sun":
            julian_date(date)
            return Quantity([0, 0, 0], "m")
        return self.orbit_on(date).position(0)

    def distance_to(self, other, date):
        """The distance to another planet or the sun on a date.

        Parameters
        ----------
        other : str or CelestialBody
            The other one.
        date : str
            From 1800 to 2050.

        Returns
        -------
        Quantity
            The distance between the centers.

        Raises
        ------
        ValueError
            If one of them isn't a planet or the sun, or the date is too far away.

        Examples
        --------
        >>> f"{celestial_body('jupiter').distance_to('saturn', '2020-12-21').to('au'):.3}"
        '4.88 au'
        """
        other = other if isinstance(other, CelestialBody) else celestial_body(other)
        return abs(self.position(date) - other.position(date))


_ALL = {name: CelestialBody(name, *row, _MOONS[name][0] if name in _MOONS else None if name == "sun" else "sun")
        for name, row in _BODIES.items()}


def celestial_body(name):
    """The sun, a planet or a large moon, by its name.

    Parameters
    ----------
    name : str
        Such as "sun", "earth", "moon" or "titan".

    Returns
    -------
    CelestialBody
        With its mass, size and orbit.

    Raises
    ------
    ValueError
        If ashmath doesn't know it. The error lists those that it knows.

    See Also
    --------
    celestial_bodies : All of them.
    Orbit : Takes these names as the center.

    Notes
    -----
    The data are from the Jet Propulsion Laboratory: the masses of its ephemeris DE440, and the orbits from
    E. M. Standish, "Approximate positions of the planets".

    Examples
    --------
    >>> celestial_body("moon")
    <moon: radius 1737 km, G*M 4903 km^3/s^2>
    >>> f"{celestial_body('earth').synchronous_radius.to('km'):.5}"
    '42164 km'
    """
    key = str(name).lower().strip()
    key = key[4:] if key.startswith("the ") else key
    if key not in _ALL:
        raise ValueError(f"{name!r} isn't known. There are {', '.join(_ALL)}")
    return _ALL[key]


def celestial_bodies(around=None):
    """All celestial bodies that ashmath knows.

    Parameters
    ----------
    around : str, optional
        Only those that go around this one.

    Returns
    -------
    list of CelestialBody
        The bodies. It is empty if none go around it.

    See Also
    --------
    celestial_body : One of them.

    Examples
    --------
    >>> [body.name for body in celestial_bodies("jupiter")]
    ['io', 'europa', 'ganymede', 'callisto']
    """
    center = None if around is None else celestial_body(around).name
    return [body for body in _ALL.values() if center in (None, body.center)]
