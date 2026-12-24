"""Euclidean and analytic geometry: lines, circles, triangles, polygons, planes and spheres."""

from ..calculus.derivatives import formula
from ..core.functions import atan2, cos, pi, sin, sqrt
from ..core.num import Num
from ..core.vector import cross, dot, Vector
from .shapes import (_across, _alike, _alike_around, _Flat, _number, _point, _points, _positive, _same, _size, _square,
                     _zero)

__all__ = ["Line", "Segment", "Ray", "Circle", "Polygon", "Triangle", "Plane", "Sphere"]


def _between(u, v):
    """The angle between two vectors. atan2 keeps all digits, also close to 0 and pi."""
    u, v = u.unit(), v.unit()
    return 2 * atan2(abs(u - v), abs(u + v))


def _corner(p):
    """p in space, with 0 as its height if it's in the plane."""
    return p if len(p) == 3 else Vector(p[0], p[1], 0)


def _spin(u, v):
    """The cross product, also of vectors in the plane."""
    return cross(_corner(u), _corner(v))


class _Straight(_Flat):
    """A Line, Segment or Ray: first + t*direction, for t from _low to _high."""

    _low = _high = None

    def __init__(self, first, second):
        self.first, self.second = _points([first, second])
        if _same(self.first, self.second):
            raise ValueError("the two points must be different")
        self.direction = self.second - self.first

    def _matches(self, other):
        if len(self.first) != len(other.first):
            return False
        ends = [[p for p, end in ((s.first, s._low), (s.second, s._high)) if end is not None] for s in (self, other)]
        return self.line().contains(other.first) and self.line().contains(other.second) and _alike(*ends) and (
            len(ends[0]) != 1 or dot(self.direction, other.direction) > 0)

    def _inputs(self):
        return self.first, self.second

    def _mapped(self, f):
        return type(self)(f(self.first), f(self.second))

    def _place(self, p):
        """The t of the closest point of the whole line."""
        return dot(p - self.first, self.direction) / _square(self.direction)

    def _holds(self, t):
        """Is this t on it?"""
        return (self._low is None or t >= self._low or _zero(t - self._low, 1)) and \
            (self._high is None or t <= self._high or _zero(t - self._high, 1))

    def __call__(self, t):
        """The point first + t*(second - first)."""
        return self.first + self.direction * _number(t)

    def line(self):
        """The whole Line that it's on."""
        return Line(self.first, self.second)

    def closest(self, p):
        """Its point closest to p."""
        t = self._place(_point(p, len(self.first)))
        if self._low is not None and t < self._low:
            t = self._low
        if self._high is not None and t > self._high:
            t = self._high
        return self(t)

    def contains(self, p):
        """Is the point p on it?"""
        p = _point(p, len(self.first))
        return _zero(abs(p - self.closest(p)), _size(p, self.first, self.second))

    def distance(self, other):
        """The shortest distance to a point, or to another Line, Segment or Ray."""
        if not isinstance(other, _Straight):
            p = _point(other, len(self.first))
            return abs(p - self.closest(p))
        if len(other.first) != len(self.first):
            raise ValueError("they must be in the same space")
        u, v, w = self.direction, other.direction, self.first - other.first
        a, b, c = _square(u), dot(u, v), _square(v)
        rest = a * c - b * b
        if not _zero(rest, a * c):                  # the closest points of the whole lines
            s, t = (b * dot(v, w) - c * dot(u, w)) / rest, (a * dot(v, w) - b * dot(u, w)) / rest
            if self._holds(s) and other._holds(t):
                found = abs(self(s) - other(t))
                return Num(0) if _zero(found, _size(self.first, self.second, other.first, other.second)) else found
        elif self._low is None or other._low is None:       # two that are parallel, one of them a whole line
            whole, part = (self, other) if self._low is None else (other, self)
            return abs(part.first - whole.closest(part.first))
        ends = [(self, other(t)) for t in (other._low, other._high) if t is not None] + \
            [(other, self(t)) for t in (self._low, self._high) if t is not None]
        return min(abs(p - shape.closest(p)) for shape, p in ends)

    def angle(self, other):
        """The angle to another line or to a Plane, from 0 to pi/2."""
        if isinstance(other, Plane):
            return other.angle(self)
        a = _between(self.direction, other.direction)
        return min(a, pi() - a)

    def is_parallel(self, other):
        """Is it parallel to another line, or to a Plane? A line is parallel to itself."""
        if isinstance(other, Plane):
            return other.is_parallel(self)
        u, v = self.direction.unit(), other.direction.unit()
        return _zero(min(abs(u - v), abs(u + v)))

    def is_perpendicular(self, other):
        """Is it at a right angle to another line, or to a Plane? In space they don't have to meet."""
        if isinstance(other, Plane):
            return other.is_perpendicular(self)
        return _zero(dot(self.direction.unit(), other.direction.unit()))


class Line(_Straight):
    """The line through two points, in the plane, in space or in more dimensions.

    Parameters
    ----------
    first, second : Vector, tuple or list
        Two different points of it.

    Raises
    ------
    ValueError
        If the points are the same, or have different numbers of coordinates.

    See Also
    --------
    Segment, Ray : A part of a line.
    Plane : A plane in space.
    ProjectiveLine : A line that also has a point at infinity.
    Plot.draw : Draws it.

    Notes
    -----
    line(t) is the point ``first + t*(second - first)``.

    Examples
    --------
    >>> l = Line((0, 1), (2, 5))
    >>> l.equation()
    lambda x, y: 4*x - 2*y + 2
    >>> l.slope()
    Num('2')
    >>> l.distance((0, 6))
    Num('2.2360679774997896964091736687312762354406183596115')
    >>> l.intersection(Line((0, 3), (1, 3)))
    [Vector(1, 3)]
    >>> l.perpendicular((3, 3))
    Line((3, 3), (-1, 5))
    """

    @classmethod
    def from_equation(cls, a, b, c):
        """The line a*x + b*y + c = 0 in the plane."""
        a, b, c = _number(a), _number(b), _number(c)
        if not a and not b:
            raise ValueError("a and b can't both be 0")
        start = Vector(0, -c / b) if b else Vector(-c / a, 0)
        return cls(start, start + Vector(b, -a))

    @classmethod
    def from_slope(cls, slope, height=0):
        """The line y = slope*x + height."""
        slope, height = _number(slope), _number(height)
        return cls((0, height), (1, slope + height))

    def _flat(self):
        if len(self.first) != 2:
            raise ValueError("this is only for lines in the plane")

    def coefficients(self):
        """The numbers (a, b, c) of its equation a*x + b*y + c = 0."""
        self._flat()
        a, b = self.direction[1], -self.direction[0]
        return a, b, -a * self.first[0] - b * self.first[1]

    def equation(self):
        """The function of x and y that is 0 on the line."""
        a, b, c = self.coefficients()
        return formula(lambda x, y: a * x + b * y + c)

    def slope(self):
        """How far it goes up when x goes up by 1. An upright line has none, so that raises a
        ZeroDivisionError."""
        self._flat()
        if _zero(self.direction[0], abs(self.direction)):
            raise ZeroDivisionError("an upright line has no slope")
        return self.direction[1] / self.direction[0]

    def reflect(self, p):
        """The mirror image of the point p."""
        p = _point(p, len(self.first))
        return 2 * self.closest(p) - p

    def parallel(self, p):
        """The parallel line through the point p."""
        p = _point(p, len(self.first))
        return Line(p, p + self.direction)

    def perpendicular(self, p):
        """The line through p at a right angle to this one. In space, p can't be on the line."""
        p = _point(p, len(self.first))
        if len(p) == 2:
            return Line(p, p + _across(self.direction))
        if self.contains(p):
            raise ValueError("in space a line has many perpendiculars at its own points")
        return Line(p, self.closest(p))


class Segment(_Straight):
    """The straight piece between two points.

    Parameters
    ----------
    first, second : Vector, tuple or list
        Its ends.

    Raises
    ------
    ValueError
        If the points are the same, or have different numbers of coordinates.

    See Also
    --------
    Line, Ray : Without ends, or with one.

    Examples
    --------
    >>> s = Segment((0, 0), (4, 2))
    >>> s.midpoint()
    Vector(2, 1)
    >>> s.length()
    Num('4.4721359549995793928183473374625524708812367192231')
    >>> s.distance((5, 2))
    Num('1')
    >>> s.perpendicular_bisector()
    Line((2, 1), (0, 5))
    """

    _low, _high = Num(0), Num(1)

    def length(self):
        """How long it is."""
        return abs(self.direction)

    def midpoint(self):
        """The point halfway."""
        return (self.first + self.second) / 2

    def perpendicular_bisector(self):
        """The points equally far from both ends: a Line, or in space a Plane."""
        if len(self.first) == 3:
            return Plane(self.midpoint(), self.direction)
        if len(self.first) != 2:
            raise ValueError("this is only for the plane and for space")
        middle = self.midpoint()
        return Line(middle, middle + _across(self.direction))


class Ray(_Straight):
    """Half a line: it starts at a point, and goes through another one without an end.

    Parameters
    ----------
    first : Vector, tuple or list
        Where it starts.
    second : Vector, tuple or list
        Another point of it.

    Raises
    ------
    ValueError
        If the points are the same, or have different numbers of coordinates.

    See Also
    --------
    Line, Segment : Without ends, or with two.

    Examples
    --------
    >>> r = Ray((0, 0), (1, 1))
    >>> r.contains((5, 5)), r.contains((-1, -1))
    (True, False)
    >>> r.distance((-3, -4))
    Num('5')
    """

    _low = Num(0)


class Circle(_Flat):
    """A circle in the plane or in space.

    Parameters
    ----------
    center : Vector, tuple or list
        Its center.
    radius : number
        Its radius.
    normal : Vector, tuple or list, optional
        Only in space: a vector at a right angle to the circle.

    Raises
    ------
    ValueError
        If the radius isn't above 0, or if the normal is missing or 0.

    See Also
    --------
    Conic : Ellipses, parabolas and hyperbolas.
    Sphere : The same in space.
    circle : A circle as a path for contour_integral.

    Notes
    -----
    contains(p) says if p is on the circle, and encloses(p) if it is inside.

    Examples
    --------
    >>> c = Circle((0, 0), 5)
    >>> c.contains((3, 4)), c.encloses((3, 4))
    (True, False)
    >>> c.intersection(Line((0, 3), (1, 3)))
    [Vector(-4, 3), Vector(4, 3)]
    >>> Circle.through((1, 0), (0, 1), (-1, 0))
    Circle((0, 0), 1)
    >>> c.power((13, 0))
    Num('144')
    """

    def __init__(self, center, radius, normal=None):
        self.center, self.radius = _point(center, (2, 3)), _positive(radius, "the radius")
        self.normal = None
        if len(self.center) == 3:
            if normal is None:
                raise ValueError("a circle in space needs its normal too")
            self.normal = _point(normal, 3).unit()
        elif normal is not None:
            raise ValueError("a circle in the plane has no normal")

    def _matches(self, other):
        return _same(self.center, other.center) and _zero(self.radius - other.radius, self.radius) and (
            self.normal is None or self.plane().is_parallel(other.plane()))

    def _inputs(self):
        return (self.center, self.radius) + (() if self.normal is None else (self.normal,))

    def _flat(self):
        if self.normal is not None:
            raise ValueError("this is only for circles in the plane")

    @classmethod
    def through(cls, p, q, r):
        """The circle through three points, which can't be on one line."""
        return Triangle(p, q, r).circumcircle()

    def _directions(self):
        """Two vectors of length 1 in its plane, at a right angle."""
        if self.normal is None:
            return Vector(1, 0), Vector(0, 1)
        n = self.normal
        small = min(range(3), key=lambda k: abs(n[k]))
        first = cross(n, Vector([int(k == small) for k in range(3)])).unit()
        return first, cross(n, first)

    def __call__(self, angle):
        """The point at an angle. In the plane that's counted from the x axis."""
        u, v = self._directions()
        return self.center + (u * cos(angle) + v * sin(angle)) * self.radius

    def area(self):
        """The area inside."""
        return pi() * self.radius ** 2

    def circumference(self):
        """The length around it."""
        return 2 * pi() * self.radius

    def plane(self):
        """The Plane of a circle in space."""
        if self.normal is None:
            raise ValueError("this is only for circles in space")
        return Plane(self.center, self.normal)

    def contains(self, p):
        """Is the point p on the circle?"""
        p = _point(p, len(self.center))
        return (self.normal is None or self.plane().contains(p)) and \
            _zero(abs(p - self.center) - self.radius, _size(p, self.center, [self.radius]))

    def encloses(self, p):
        """Is the point p inside, and not on the circle?"""
        p = _point(p, len(self.center))
        return (self.normal is None or self.plane().contains(p)) and \
            abs(p - self.center) < self.radius and not self.contains(p)

    def equation(self):
        """The function of x and y that is 0 on the circle."""
        return self.conic().equation()

    def conic(self):
        """The same circle as a Conic."""
        from .conics import Conic
        self._flat()
        x, y = self.center
        return Conic(1, 0, 1, -2 * x, -2 * y, x * x + y * y - self.radius ** 2)

    def power(self, p):
        """The power of a point: the square of the distance to the center, minus that of the radius.
        It's 0 on the circle and below 0 inside. Outside, its square root is the length of a tangent."""
        self._flat()
        return _square(_point(p, 2) - self.center) - self.radius ** 2

    def tangents(self, p):
        """The tangents through the point p, as a list of lines: 2 outside, 1 on the circle, 0 inside."""
        self._flat()
        p = _point(p, 2)
        if self.contains(p):
            return [Line(p, p + _across(p - self.center))]
        power = self.power(p)
        if power < 0:
            return []
        way = p - self.center
        long = _square(way)
        middle = self.center + way * (self.radius ** 2 / long)
        side = _across(way) * (self.radius * sqrt(power) / long)
        return [Line(p, middle + side), Line(p, middle - side)]

    def invert(self, p):
        """The inversion of a point: on the same ray from the center, so that the two distances from
        there multiply to the square of the radius. The center itself has none."""
        self._flat()
        way = _point(p, 2) - self.center
        long = _square(way)
        if not long:
            raise ZeroDivisionError("the center goes to infinity")
        return self.center + way * (self.radius ** 2 / long)

    def radical_axis(self, other):
        """The Line of the points with the same power for both circles. If the circles meet, it goes
        through those points."""
        self._flat()
        other._flat()
        way = other.center - self.center
        if _zero(abs(way), _size(self.center, other.center)):
            raise ValueError("circles with the same center have no radical axis")
        t = (_square(way) + self.radius ** 2 - other.radius ** 2) / (2 * _square(way))
        middle = self.center + way * t
        return Line(middle, middle + _across(way))


class Polygon(_Flat):
    """A polygon, from its corners.

    Parameters
    ----------
    *points : Vector, tuple or list
        The corners in their order, at least 3, or one list of them. In space they must lie in one plane.

    Raises
    ------
    ValueError
        If there are fewer than 3 corners, two that follow each other are the same, or they aren't
        in one plane.

    See Also
    --------
    Triangle : With its centers and circles.
    convex_hull : The smallest convex polygon around points.
    GeodesicPolygon : A polygon on a sphere or in the hyperbolic plane.

    Notes
    -----
    contains(p) says if p is on the edge, and encloses(p) if it is inside.

    Examples
    --------
    >>> house = Polygon((0, 0), (4, 0), (4, 3), (2, 5), (0, 3))
    >>> house.area()
    Num('16')
    >>> house.is_convex()
    True
    >>> house.centroid()
    Vector(2, 2.0416666666666666666666666666666666666666666666667)
    >>> house.encloses((1, 1)), house.encloses((0, 5))
    (True, False)
    >>> Polygon.regular(6).perimeter()
    Num('6')
    """

    def __init__(self, *points):
        if len(points) == 1:
            points = points[0]
        self.points = _points(points, (2, 3))
        if len(self.points) < 3:
            raise ValueError("a polygon needs at least 3 corners")
        if any(_same(p, q) for p, q in self._pairs()):
            raise ValueError("corners that follow each other must be different")
        if len(self.points[0]) == 3 and len(self.points) > 3:
            normal, size = self._turn(), _size(*self.points)
            if abs(normal) and any(not _zero(dot(p - self.points[0], normal.unit()), size) for p in self.points):
                raise ValueError("the corners must lie in one plane")

    def _kind(self):
        return Polygon                                    # a Triangle can be equal to a Polygon

    def _matches(self, other):
        return _alike_around(self.points, other.points)

    def _inputs(self):
        return tuple(self.points)

    def _mapped(self, f):
        return type(self)(*[f(p) for p in self.points])

    def _pairs(self):
        return list(zip(self.points, self.points[1:] + self.points[:1]))

    def _turn(self):
        """A vector at a right angle to it, twice as long as the area."""
        first = self.points[0]
        total = Vector(0, 0, 0)
        for p, q in self._pairs():
            total = total + _spin(p - first, q - first)
        return total

    @classmethod
    def regular(cls, n, center=(0, 0), radius=1, angle=None):
        """The regular polygon with n corners on a circle. angle is that of the first corner, from the
        x axis. Without it, one side lies flat at the bottom."""
        if not isinstance(n, int) or n < 3:
            raise ValueError("a polygon needs at least 3 corners")
        center, radius = _point(center, 2), _positive(radius, "the radius")
        angle = -pi() / 2 - pi() / n if angle is None else _number(angle)
        points = [center + Vector(cos(a), sin(a)) * radius for a in (angle + 2 * pi() * k / n for k in range(n))]
        return Polygon(*points)

    def sides(self):
        """The sides, as a list of Segments."""
        return [Segment(p, q) for p, q in self._pairs()]

    def area(self):
        """The area inside, if the sides don't cross."""
        return abs(self._turn()) / 2

    def perimeter(self):
        """The length around it."""
        return sum((abs(q - p) for p, q in self._pairs()), Num(0))

    def centroid(self):
        """The center of mass of the shape."""
        normal = self._turn()
        if _zero(abs(normal), _size(*self.points) ** 2):
            raise ValueError("a polygon without an area has no centroid")
        first, total = self.points[0], self.points[0] * 0
        for p, q in self._pairs():
            total = total + (p + q - 2 * first) * dot(_spin(p - first, q - first), normal)
        return first + total / (3 * _square(normal))

    def angles(self):
        """The angle inside at each corner, in the order of the corners."""
        normal, found = self._turn(), []
        for k, p in enumerate(self.points):
            to, back = self.points[(k + 1) % len(self.points)] - p, self.points[k - 1] - p
            a = _between(to, back)
            found.append(2 * pi() - a if dot(_spin(to, back), normal) < 0 else a)
        return found

    def is_convex(self):
        """Does it hold the straight line between any two of its points?"""
        n, normal = len(self.points), self._turn()
        size = abs(normal)
        if not size:
            return False
        turns = [dot(_spin(q - p, self.points[(k + 2) % n] - q), normal) / size
                 for k, (p, q) in enumerate(self._pairs())]
        # The angles that a convex one turns by add up to one full turn.
        return all(t >= 0 or _zero(t, size) for t in turns) and \
            _zero(sum(self.angles(), Num(0)) - (n - 2) * pi(), n)

    def is_regular(self):
        """Are all sides and all angles the same, and is it convex?"""
        sides, angles = [abs(q - p) for p, q in self._pairs()], self.angles()
        return self.is_convex() and all(_zero(s - sides[0], sides[0]) for s in sides) and \
            all(_zero(a - angles[0]) for a in angles)

    def contains(self, p):
        """Is the point p on the edge?"""
        return any(s.contains(p) for s in self.sides())

    def encloses(self, p):
        """Is the point p inside, and not on the edge?"""
        p = _point(p, len(self.points[0]))
        if self.contains(p):
            return False
        i, j = 0, 1
        if len(p) == 3:                             # look at it from the side where it's largest
            normal = self._turn()
            if not abs(normal) or not Plane(self.points[0], normal).contains(p):
                return False
            i, j = [k for k in range(3) if k != max(range(3), key=lambda k: abs(normal[k]))]
        inside = False
        for a, b in self._pairs():
            if (a[j] > p[j]) != (b[j] > p[j]) and p[i] < a[i] + (b[i] - a[i]) * (p[j] - a[j]) / (b[j] - a[j]):
                inside = not inside
        return inside


class Triangle(Polygon):
    """A triangle, with its centers and circles. It's a Polygon too.

    Parameters
    ----------
    a, b, c : Vector, tuple or list
        The corners, in the plane or in space.

    Raises
    ------
    ValueError
        If the corners are on one line.

    See Also
    --------
    Polygon : What it can do besides.
    barycentric : Coordinates that belong to a triangle.
    GeodesicPolygon : Triangles on a sphere or in the hyperbolic plane.

    Notes
    -----
    side_lengths() gives a, b and c, where a is opposite the first corner and so on.

    Examples
    --------
    >>> t = Triangle((0, 0), (4, 0), (0, 3))
    >>> t.side_lengths()
    (Num('5'), Num('3'), Num('4'))
    >>> t.describe()
    'right triangle'
    >>> t.incircle()
    Circle((1, 1), 1)
    >>> t.circumcircle()
    Circle((2, 1.5), 2.5)
    >>> t.orthocenter()
    Vector(0, 0)
    >>> Triangle.from_sides(5, 5, 6).area()
    Num('12')
    """

    def __init__(self, a, b, c):
        super().__init__(a, b, c)
        a, b, c = self.points
        if _zero(abs(_spin(b - a, c - a)), abs(b - a) * abs(c - a)):
            raise ValueError("the corners of a triangle can't be on one line")

    @classmethod
    def from_sides(cls, a, b, c):
        """The triangle with sides of these lengths. The first corner, opposite a, is at (0, 0), and the
        second one is on the x axis."""
        a, b, c = (_positive(s, "a side") for s in (a, b, c))
        if 2 * max(a, b, c) >= a + b + c:
            raise ValueError("no triangle has these sides, because one is as long as the others together, or longer")
        x = (b * b + c * c - a * a) / (2 * c)
        return cls((0, 0), (c, 0), (x, sqrt(b * b - x * x)))

    def side_lengths(self):
        """The lengths (a, b, c) of the sides opposite each corner."""
        a, b, c = self.points
        return abs(c - b), abs(a - c), abs(b - a)

    def describe(self):
        """What kind it is: equilateral, isosceles, right, or right isosceles."""
        sides = sorted(self.side_lengths())
        same = [_zero(p - q, q) for p, q in zip(sides, sides[1:])]
        if all(same):
            return "equilateral triangle"
        right = _zero(sides[0] ** 2 + sides[1] ** 2 - sides[2] ** 2, sides[2] ** 2)
        words = ["right"] * right + ["isosceles"] * any(same)
        return " ".join(words + ["triangle"])

    def _weighted(self, *weights):
        """The point with these barycentric coordinates."""
        a, b, c = self.points
        u, v, w = weights
        return a + ((b - a) * v + (c - a) * w) / (u + v + w)

    def _squares(self):
        a, b, c = self.points
        return _square(c - b), _square(a - c), _square(b - a)

    def centroid(self):
        """Where the medians meet."""
        return self._weighted(1, 1, 1)

    def circumcenter(self):
        """The center of the circle through the corners."""
        a, b, c = self._squares()
        return self._weighted(a * (b + c - a), b * (c + a - b), c * (a + b - c))

    def incenter(self):
        """The center of the circle that touches the sides, where the angle bisectors meet."""
        return self._weighted(*self.side_lengths())

    def orthocenter(self):
        """Where the altitudes meet."""
        a, b, c = self._squares()
        return self._weighted((c + a - b) * (a + b - c), (a + b - c) * (b + c - a), (b + c - a) * (c + a - b))

    def _circle(self, center, radius):
        return Circle(center, radius, None if len(center) == 2 else self._turn())

    def circumcircle(self):
        """The Circle through the corners."""
        center = self.circumcenter()
        return self._circle(center, abs(self.points[0] - center))

    def incircle(self):
        """The Circle inside that touches the sides."""
        return self._circle(self.incenter(), 2 * self.area() / self.perimeter())

    def excircles(self):
        """The three circles outside that touch one side and the lines of the others. The first is
        opposite the first corner."""
        sides, twice = self.side_lengths(), 2 * self.area()
        found = []
        for k in range(3):
            weights = [-s if j == k else s for j, s in enumerate(sides)]
            found.append(self._circle(self._weighted(*weights), twice / sum(weights)))
        return found

    def nine_point_circle(self):
        """The Circle through the middles of the sides, the feet of the altitudes, and the points halfway
        from the corners to the orthocenter."""
        a, b, c = self.points
        return Triangle((b + c) / 2, (c + a) / 2, (a + b) / 2).circumcircle()

    def euler_line(self):
        """The Line through the centroid, the circumcenter and the orthocenter. An equilateral triangle
        has none."""
        p, q = self.circumcenter(), self.orthocenter()
        if _zero(abs(q - p), _size(*self.points)):
            raise ValueError("in an equilateral triangle these centers are all the same point")
        return Line(p, q)

    def medians(self):
        """The Segments from each corner to the middle of the opposite side."""
        a, b, c = self.points
        return [Segment(a, (b + c) / 2), Segment(b, (c + a) / 2), Segment(c, (a + b) / 2)]

    def altitudes(self):
        """The Lines through each corner at a right angle to the opposite side."""
        found = []
        for k, p in enumerate(self.points):
            side = Line(self.points[k - 2], self.points[k - 1])
            foot = side.closest(p)
            # At a right angle the corner is the foot itself, and the altitude is the other side.
            found.append(Line(p, foot if not _same(p, foot) else self.points[k - 2] if _zero(
                dot((self.points[k - 2] - p).unit(), side.direction.unit())) else self.points[k - 1]))
        return found

    def angle_bisectors(self):
        """The Segments that cut each angle in half, from the corner to the opposite side."""
        (a, b, c), (p, q, r) = self.side_lengths(), self.points
        return [Segment(p, (q * b + r * c) / (b + c)), Segment(q, (r * c + p * a) / (c + a)),
                Segment(r, (p * a + q * b) / (a + b))]

    def is_similar(self, other):
        """Does the other triangle have the same angles, in any order?"""
        ours, theirs = sorted(self.side_lengths()), sorted(other.side_lengths())
        return all(_zero(a / ours[2] - b / theirs[2]) for a, b in zip(ours, theirs))

    def is_congruent(self, other):
        """Does the other triangle have the same sides, in any order?"""
        return all(_zero(a - b, a) for a, b in zip(sorted(self.side_lengths()), sorted(other.side_lengths())))


class Plane(_Flat):
    """A plane in space.

    Parameters
    ----------
    point : Vector, tuple or list
        A point of it.
    normal : Vector, tuple or list
        A vector at a right angle to it.

    Raises
    ------
    ValueError
        If the normal is 0.

    See Also
    --------
    Line, Sphere : Other shapes in space.
    AffineSubspace : Flat spaces of any dimension.

    Examples
    --------
    >>> p = Plane.through((1, 0, 0), (0, 1, 0), (0, 0, 1))
    >>> p.equation()
    lambda x, y, z: x + y + z - 1
    >>> p.distance((1, 1, 1))
    Num('1.1547005383792515290182975610039149112952035025402')
    >>> p.intersection(Line((0, 0, 0), (1, 1, 2)))
    [Vector(0.25, 0.25, 0.5)]
    >>> p.intersection(Plane((0, 0, 0), (0, 0, 1)))
    [Line((0, 1, 0), (1, 0, 0))]
    """

    def __init__(self, point, normal):
        self.point, self.normal = _point(point, 3), _point(normal, 3)
        if not abs(self.normal):
            raise ValueError("the normal can't be 0")

    def _matches(self, other):
        return self.is_parallel(other) and self.contains(other.point)

    def _inputs(self):
        return self.point, self.normal

    @classmethod
    def through(cls, p, q, r):
        """The plane through three points, which can't be on one line."""
        p, q, r = _points([p, q, r], 3)
        normal = cross(q - p, r - p)
        if _zero(abs(normal), abs(q - p) * abs(r - p)):
            raise ValueError("three points on one line don't fix a plane")
        return cls(p, normal)

    @classmethod
    def from_equation(cls, a, b, c, d):
        """The plane a*x + b*y + c*z + d = 0."""
        normal, d = _point((a, b, c)), _number(d)
        if not abs(normal):
            raise ValueError("a, b and c can't all be 0")
        k = next(k for k in range(3) if normal[k])
        return cls([-d / normal[k] if j == k else 0 for j in range(3)], normal)

    def coefficients(self):
        """The numbers (a, b, c, d) of its equation a*x + b*y + c*z + d = 0."""
        return tuple(self.normal) + (-dot(self.normal, self.point),)

    def equation(self):
        """The function of x, y and z that is 0 on the plane."""
        a, b, c, d = self.coefficients()
        return formula(lambda x, y, z: a * x + b * y + c * z + d)

    def _height(self, p):
        """How far p is above it, where the normal points up."""
        return dot(_point(p, 3) - self.point, self.normal) / abs(self.normal)

    def contains(self, p):
        """Is it on the plane? p is a point, or a Line, Segment or Ray."""
        if isinstance(p, _Straight):
            return self.contains(p.first) and self.contains(p.second)
        return _zero(self._height(p), _size(_point(p, 3), self.point))

    def closest(self, p):
        """Its point closest to p."""
        p = _point(p, 3)
        return p - self.normal * (self._height(p) / abs(self.normal))

    def reflect(self, p):
        """The mirror image of the point p."""
        return 2 * self.closest(p) - _point(p, 3)

    def distance(self, other):
        """The distance to a point, a Line, Segment or Ray, or another Plane."""
        if isinstance(other, Plane):
            return self.distance(other.point) if self.is_parallel(other) else Num(0)
        if isinstance(other, _Straight):
            a, b = self._height(other.first), self._height(other.second)
            if self.is_parallel(other):
                return abs(a)
            if other._holds(a / (a - b)):
                return Num(0)
            return min(abs(self._height(other(t))) for t in (other._low, other._high) if t is not None)
        return abs(self._height(other))

    def angle(self, other):
        """The angle to another Plane or to a line, from 0 to pi/2."""
        if isinstance(other, _Straight):
            a = _between(self.normal, other.direction)
            return abs(pi() / 2 - a)
        a = _between(self.normal, other.normal)
        return min(a, pi() - a)

    def is_parallel(self, other):
        """Is it parallel to another Plane or to a line?"""
        if isinstance(other, _Straight):
            return _zero(dot(self.normal.unit(), other.direction.unit()))
        u, v = self.normal.unit(), other.normal.unit()
        return _zero(min(abs(u - v), abs(u + v)))

    def is_perpendicular(self, other):
        """Is it at a right angle to another Plane or to a line?"""
        if isinstance(other, _Straight):
            u, v = self.normal.unit(), other.direction.unit()
            return _zero(min(abs(u - v), abs(u + v)))
        return _zero(dot(self.normal.unit(), other.normal.unit()))

    def perpendicular(self, p):
        """The Line through the point p at a right angle to the plane."""
        p = _point(p, 3)
        return Line(p, p + self.normal)


class Sphere(_Flat):
    """A sphere in space.

    Parameters
    ----------
    center : Vector, tuple or list
        Its center.
    radius : number
        Its radius.

    Raises
    ------
    ValueError
        If the radius isn't above 0.

    See Also
    --------
    SphericalPlane : Geometry on the sphere itself.
    sphere : The metric of a sphere of any dimension.
    Quadric : Ellipsoids, hyperboloids and others.

    Notes
    -----
    contains(p) says if p is on the sphere, and encloses(p) if it is inside.

    Examples
    --------
    >>> s = Sphere((0, 0, 0), 5)
    >>> s.volume()
    Num('523.5987755982988730771072305465838140328615665625')
    >>> s.intersection(Plane((0, 0, 3), (0, 0, 1)))
    [Circle((0, 0, 3), 4, (0, 0, 1))]
    >>> s.intersection(Line((0, 0, 0), (0, 3, 4)))
    [Vector(0, -3, -4), Vector(0, 3, 4)]
    >>> Sphere.through((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, 0, 1))
    Sphere((0, 0, 0), 1)
    """

    def __init__(self, center, radius):
        self.center, self.radius = _point(center, 3), _positive(radius, "the radius")

    def _matches(self, other):
        return _same(self.center, other.center) and _zero(self.radius - other.radius, self.radius)

    def _inputs(self):
        return self.center, self.radius

    @classmethod
    def through(cls, p, q, r, s):
        """The sphere through four points, which can't be in one plane."""
        p, q, r, s = _points([p, q, r, s], 3)
        ways = [q - p, r - p, s - p]
        u, v, w = ways
        volume = dot(u, cross(v, w))
        if _zero(volume, abs(u) * abs(v) * abs(w)):
            raise ValueError("four points in one plane don't fix a sphere")
        way = (cross(v, w) * _square(u) + cross(w, u) * _square(v) + cross(u, v) * _square(w)) / (2 * volume)
        return cls(p + way, abs(way))

    def area(self):
        """The area of its surface."""
        return 4 * pi() * self.radius ** 2

    def volume(self):
        """The volume inside."""
        return 4 * pi() * self.radius ** 3 / 3

    def contains(self, p):
        """Is the point p on the sphere?"""
        p = _point(p, 3)
        return _zero(abs(p - self.center) - self.radius, _size(p, self.center, [self.radius]))

    def encloses(self, p):
        """Is the point p inside, and not on the sphere?"""
        return abs(_point(p, 3) - self.center) < self.radius and not self.contains(p)

    def equation(self):
        """The function of x, y and z that is 0 on the sphere."""
        a, b, c = self.center
        rest = _square(self.center) - self.radius ** 2
        return formula(lambda x, y, z: x**2 + y**2 + z**2 - 2 * a * x - 2 * b * y - 2 * c * z + rest)

    def tangent_plane(self, p):
        """The Plane that touches the sphere at its point p."""
        if not self.contains(p):
            raise ValueError("the point must be on the sphere")
        p = _point(p, 3)
        return Plane(p, p - self.center)
