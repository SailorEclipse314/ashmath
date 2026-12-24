"""Coordinate systems: polar, cylindrical, spherical, and others, also your own."""

from array import array

from ..core.functions import (acos, acosh, atan2, cos, cosh, exp, floor, imag, ln, pi, real, sign, sin, sinh,
                              sqrt)
from ..core.num import Num
from ..core.vector import Vector
from .drawing import _Function, _names_of, _parts

__all__ = ["Coordinates"]


# ---- the ready-made ones ----

def _positive_angle(t):
    """From 0 to 2 pi instead of from -pi to pi."""
    return t - 2 * pi() * floor(t / (2 * pi()))


def _size(*x):
    return sqrt(sum(v**2 for v in x))


def _between(x, low, high):
    """x, but not outside, where rounding may have put it."""
    x = (x + low + abs(x - low)) / 2
    return x if high is None else (x + high - abs(x - high)) / 2


def _side(y):
    """1 for y >= 0 and -1 below."""
    return 2 * sign(sign(y) + 1) - 1


def _polar(r, theta):
    return [r * cos(theta), r * sin(theta)]


def _find_polar(x, y):
    return [_size(x, y), _positive_angle(atan2(y, x))]


def _elliptic(u, v, a):
    return [a * cosh(u) * cos(v), a * sinh(u) * sin(v)]


def _find_elliptic(x, y, a):
    left, right = _size(x + a, y), _size(x - a, y)
    v = acos(_between((left - right) / (2 * a), -1, 1))
    return [acosh(_between((left + right) / (2 * a), 1, None)), pi() + _side(y) * (v - pi())]


def _parabolic(u, v):
    return [(u**2 - v**2) / 2, u * v]


def _find_parabolic(x, y):
    r = _size(x, y)
    return [_side(y) * sqrt(r + x), sqrt(r - x)]


def _bipolar(sigma, tau, a):
    below = cosh(tau) - cos(sigma)
    return [a * sinh(tau) / below, a * sin(sigma) / below]


def _find_bipolar(x, y, a):
    return [atan2(2 * a * y, x**2 + y**2 - a**2), ln(_size(x + a, y) / _size(x - a, y))]


def _spherical(r, theta, phi):
    return [r * sin(theta) * cos(phi), r * sin(theta) * sin(phi), r * cos(theta)]


def _find_spherical(x, y, z):
    return [_size(x, y, z), atan2(_size(x, y), z), _positive_angle(atan2(y, x))]


def _turned(place, find, upright):
    """The 2D system, turned around the z axis. upright: is its first axis the z axis?"""
    def around(u, v, phi, *constants):
        p, q = place(u, v, *constants)
        z, r = (p, q) if upright else (q, p)
        return [r * cos(phi), r * sin(phi), z]

    def back(x, y, z, *constants):
        r = _size(x, y)
        return find(*((z, r) if upright else (r, z)), *constants) + [_positive_angle(atan2(y, x))]
    return around, back


# For each name: the names of its coordinates, their usual ranges, the way to x, y and z and the
# way back, and whether it has a constant a. A string means units of pi.
_SYSTEMS = {
    "polar": ("r theta", [(0, 5), "0 2"], _polar, _find_polar, False),
    "log-polar": ("rho theta", [(-1, 2), "0 2"], lambda rho, theta: _polar(exp(rho), theta),
                  lambda x, y: [ln(_size(x, y)), _find_polar(x, y)[1]], False),
    "elliptic": ("u v", [(0, 2), "0 2"], _elliptic, _find_elliptic, True),
    "parabolic": ("u v", [(-3, 3), (0, 3)], _parabolic, _find_parabolic, False),
    "bipolar": ("sigma tau", ["-1 1", (-3, 3)], _bipolar, _find_bipolar, True),
    "cylindrical": ("r theta z", [(0, 5), "0 2", (-5, 5)], lambda r, theta, z: _polar(r, theta) + [z],
                    lambda x, y, z: _find_polar(x, y) + [z], False),
    "spherical": ("r theta phi", [(0, 5), "0 1", "0 2"], _spherical, _find_spherical, False),
    "spherical-math": ("r theta phi", [(0, 5), "0 2", "0 1"],
                       lambda r, theta, phi: _spherical(r, phi, theta),
                       lambda x, y, z: [_find_spherical(x, y, z)[k] for k in (0, 2, 1)], False),
    "paraboloidal": ("u v phi", [(0, 3), (0, 3), "0 2"], *_turned(_parabolic, _find_parabolic, True), False),
    "prolate": ("u v phi", [(0, 2), "0 1", "0 2"], *_turned(_elliptic, _find_elliptic, True), True),
    "oblate": ("u v phi", [(0, 2), "-0.5 0.5", "0 2"], *_turned(
        _elliptic, lambda x, y, a: [_find_elliptic(x, abs(y), a)[0],
                                    _side(y) * _find_elliptic(x, abs(y), a)[1]], False), True),
    "toroidal": ("sigma tau phi", ["-1 1", (0, 3), "0 2"], *_turned(_bipolar, _find_bipolar, False), True),
    "bispherical": ("sigma tau phi", ["0 1", (-3, 3), "0 2"], *_turned(_bipolar, _find_bipolar, True), True),
}


class Coordinates:
    """A coordinate system for plots: a ready-made one by its name, or one of your own.

    Parameters
    ----------
    system : str or function
        The name of a ready-made system, see Notes. Or a function that gives the point [x, y] or
        [x, y, z] for the coordinates. Or a complex function of one number z = x + i*y, which gives
        the point of the plane where z goes.
    find : function, optional
        For a system of your own, the way back: the coordinates of the point x, y (, z). Only heat
        maps, equations, contours and the like need it.
    a : number, optional
        The size of the systems that have one, such as "elliptic".
    **ranges : optional
        From where to where each coordinate usually goes, by its name, like u=(0, 1).

    Raises
    ------
    ValueError
        If there is no system with this name.

    See Also
    --------
    Plot : Its polar, cylindrical, spherical and in_coordinates draw functions in these.
    Metric.from_map : Distances and curvature in your own coordinates.

    Notes
    -----
    In the plane:

    - "polar": r and theta. "log-polar": rho = ln(r) and theta.
    - "elliptic": u and v. Ellipses and hyperbolas around the points (-a, 0) and (a, 0).
    - "parabolic": u and v. Two families of parabolas, x = (u**2 - v**2)/2 and y = u*v.
    - "bipolar": sigma and tau. Circles through or around the points (-a, 0) and (a, 0).

    In space:

    - "cylindrical": r, theta and z.
    - "spherical": r, theta and phi, where theta is the angle from the z axis and phi goes around
      it, as in physics and in ashmath's spherical_harmonic. In "spherical-math" it's the other way
      around, as in most calculus books.
    - "paraboloidal", "prolate", "oblate", "toroidal" and "bispherical": the systems in the plane,
      turned around an axis.

    Those in the plane also work in space, where z is their third coordinate.

    Examples
    --------
    >>> c = Coordinates("spherical")
    >>> c
    <spherical coordinates r, theta, phi>
    >>> c(2, 0, 0)
    Vector(0, 0, 2)
    >>> c.find(0, 3, 0)[0]
    Num('3')

    One of your own, where the axes aren't at a right angle:

    >>> skew = Coordinates(lambda u, v: [u + v/2, v], find=lambda x, y: [x - y/2, y])
    >>> skew(1, 2)
    Vector(2, 2)

    Then ``p.grid_lines(skew)`` shows its lines in a plot, and ``p.in_coordinates(skew, sin)`` the
    points where u = sin(v).
    """

    def __init__(self, system, find=None, a=1, **ranges):
        self.name, self._find = None, find
        if isinstance(system, str):
            if system not in _SYSTEMS:
                raise ValueError(f"there are no coordinates {system!r}, only {', '.join(_SYSTEMS)}, "
                                 f"or a function of your own")
            names, usual, place, back, sized = _SYSTEMS[system]
            if find is not None:
                raise ValueError("find is only for coordinates of your own")
            self.name, self.names = system, names.split()
            usual = [r if isinstance(r, tuple) else tuple(float(v) * Num.pi() for v in r.split())
                     for r in usual]
            if sized:
                if not Num(a) > 0:
                    raise ValueError("a must be above 0")
                self.place = lambda *x: place(*x, a)
                self._find = lambda *x: back(*x, a)
            else:
                self.place, self._find = place, back
        elif callable(system) and not isinstance(system, Coordinates):
            self.names = _names_of(system)
            usual = [(-2, 2)] * len(self.names)
            self.place = system
            if len(self.names) == 1:                  # a complex function
                self.names = ["x", "y"]
                usual = [(-2, 2)] * 2
                self.place = lambda x, y: _two(system(x + Num(0, 1) * y))
                if find is not None:
                    self._find = lambda x, y: _two(find(x + Num(0, 1) * y))
            elif len(self.names) > 3:
                raise ValueError("coordinates are functions of 2 or 3 numbers, or of a complex one")
        else:
            raise TypeError("coordinates are a name, like \"polar\", or a function")
        self.dimensions = len(self.names)
        self.ranges = dict(zip(self.names, usual))
        for name, given in ranges.items():
            if name not in self.names:
                raise TypeError(f"these coordinates are {', '.join(self.names)}, not {name}")
            self.ranges[name] = given

    def __repr__(self):
        return f"<{self.name or 'own'} coordinates {', '.join(self.names)}>"

    def __call__(self, *x):
        """The point with these coordinates."""
        self._count(x)
        return Vector(_parts(self.place(*x)))

    def find(self, *point):
        """The coordinates of a point."""
        self._count(point)
        if self._find is None:
            raise ValueError("this needs the way back from x and y to your coordinates: "
                             "Coordinates(f, find=...)")
        return Vector(_parts(self._find(*point)))

    def _count(self, x):
        if len(x) != self.dimensions:
            raise ValueError(f"these coordinates are {self.dimensions} numbers, not {len(x)}")

    def _in(self, dimensions):
        """The same system in a plot of so many dimensions, where z may be added."""
        if self.dimensions == dimensions:
            return self
        if self.dimensions > dimensions:
            raise ValueError(f"{self.name or 'these'} coordinates are for 3D plots, "
                             f"use Plot(dimensions=3)")
        new = object.__new__(Coordinates)
        name = "w" if "z" in self.names else "z"
        new.name, new.names, new.dimensions = self.name, self.names + [name], 3
        new.ranges = dict(self.ranges, **{name: (-5, 5)})
        new.place = lambda u, v, z: _parts(self.place(u, v)) + [z]
        new._find = None if self._find is None else lambda x, y, z: _parts(self._find(x, y)) + [z]
        return new

    def _of_places(self, f):
        """f, a function of the coordinates, as a function of x, y (and z)."""
        if self._find is None:
            self.find(*[0] * self.dimensions)              # says what is missing

        def whole(*x):
            return f(*_parts(self._find(*x)))
        whole._names = ["x", "y", "z"][:self.dimensions]
        return whole

    def _field(self, f):
        """f gives the parts of a vector along each coordinate, and this its parts along x, y, z."""
        def whole(*x):
            at = _parts(self._find(*x))
            total = [0] * self.dimensions
            parts, small = _parts(f(*at)), Num("1e-5")
            if len(parts) != self.dimensions:
                raise ValueError(f"the field must return {self.dimensions} numbers")
            for d, part in enumerate(parts):
                ends = [_parts(self.place(*[v + s if k == d else v for k, v in enumerate(at)]))
                        for s in (small, -small)]
                way = [p - q for p, q in zip(*ends)]
                long = _size(*way)
                total = [t + part * w / long for t, w in zip(total, way)]
            return total
        if self._find is None:
            self.find(*[0] * self.dimensions)
        whole._names = ["x", "y", "z"][:self.dimensions]
        return whole


def _two(w):
    return [real(w), imag(w)]


def _coordinates(given, dimensions):
    """What the user gave as coordinates, for a plot of so many dimensions."""
    made = given if isinstance(given, Coordinates) else Coordinates(given)
    return made._in(dimensions)


def _moved(system, numbers):
    """Lists of coordinates as lists of x, y (and z)."""
    n = system.dimensions

    def place(*x):
        return system.place(*x)
    place._names = system.names
    function = _Function(place, n, n, {})
    given = array("d", [v for point in zip(*numbers) for v in point])
    out = array("d")
    out.frombytes(function.drawer.values(given.tobytes(), n, function.slider_values()))
    return [list(out[d::n]) for d in range(n)]
