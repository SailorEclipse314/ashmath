"""Non-Euclidean geometry: lines, triangles, circles and tilings on a sphere and in the hyperbolic plane.

Both are worked out in the same way. A point is a vector (x, y, w), which on the sphere has
x**2 + y**2 + w**2 = 1, and in the hyperbolic plane x**2 + y**2 - w**2 = -1 with w > 0. A line is where a
plane through the origin cuts that surface, and is kept as the pole n of this plane, which has n . n = 1. The
product here is the one with + or - before w*w.
"""

from heapq import heappop, heappush

from ..core.functions import acosh, asin, asinh, atan, atan2, cos, cosh, cot, exp, pi, sin, sinh, sqrt
from ..core.num import Num
from ..core.vector import Vector
from .shapes import _alike_around, _number, _point, _positive, _same, _Shape, _show, _zero

__all__ = ["HyperbolicPlane", "SphericalPlane", "GeodesicLine", "GeodesicSegment", "GeodesicPolygon",
           "GeodesicCircle", "GeodesicMotion"]

_MODELS = ("disk", "half", "klein", "hyperboloid")


def _crossed(p, q):
    return Vector(p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0])


def _det(p, q, r):
    s = _crossed(q, r)
    return p[0] * s[0] + p[1] * s[1] + p[2] * s[2]


class _CurvedPlane:
    """What the sphere (_sign = 1) and the hyperbolic plane (_sign = -1) share. The methods with _ work
    with vectors (x, y, w) and lengths for the radius 1."""

    _sign = 1
    elliptic = False
    __hash__ = None

    def __eq__(self, other):
        return type(other) is type(self) and self._key() == other._key()

    # ---- with vectors ----

    def _dot(self, p, q):
        return p[0] * q[0] + p[1] * q[1] + self._sign * p[2] * q[2]

    def _pole(self, p, q):
        """The vector that p and q are both at a right angle to."""
        n = _crossed(p, q)
        return Vector(n[0], n[1], self._sign * n[2])

    def _c(self, t):
        return cos(t) if self._sign > 0 else cosh(t)

    def _s(self, t):
        return sin(t) if self._sign > 0 else sinh(t)

    def _unit(self, v):
        """v with v . v = 1."""
        return v / sqrt(self._dot(v, v))

    def _on(self, p):
        """p, which is only nearly on the surface, put back on it."""
        return p / sqrt(self._sign * self._dot(p, p))

    def _near(self, p, q):
        """On the elliptic plane p and -p are the same point. This is the q that is closer to p."""
        return -q if self.elliptic and self._dot(p, q) < 0 else q

    def _far(self, p, q):
        q = self._near(p, q)
        d, s = p - q, p + q
        if self._sign > 0:
            return 2 * atan2(abs(d), abs(s))
        return 2 * asinh(sqrt(max(self._dot(d, d), Num(0))) / 2)

    def _way(self, p, q):
        """The direction at p towards q, of length 1."""
        q = self._near(p, q)
        t = q - p * (self._sign * self._dot(p, q))
        size = self._dot(t, t)
        if size <= 0 or _zero(sqrt(size), max(abs(c) for c in q)):
            raise ValueError("these points don't fix a direction, because they are the same or opposite each other")
        return t / sqrt(size)

    def _go(self, p, way, t):
        return p * self._c(t) + way * self._s(t)

    def _some_way(self, p):
        """A direction at p."""
        k = 0 if abs(p[0]) <= abs(p[1]) or self._sign < 0 else 1
        e = Vector([int(j == k) for j in range(3)])
        return self._unit(e - p * (self._sign * self._dot(p, e)))

    def _left(self, p, way):
        """The direction at p that is a quarter turn to the left of way."""
        v = self._pole(p, way)
        return v if _det(p, way, v) > 0 else -v

    def _turn(self, p, u, v):
        """The angle at p from the direction u to the left until v, from -pi to pi."""
        return atan2(self._dot(self._left(p, u), v), self._dot(u, v))

    def _mirror(self, n, p):
        """p on the other side of the line with pole n."""
        return p - n * (2 * self._dot(p, n))

    # ---- with points as the user gives them ----

    def distance(self, p, q):
        """The distance between two points, along the shortest way."""
        return self._far(self._in(p), self._in(q)) * self.radius

    def midpoint(self, p, q):
        """The point halfway along the shortest way."""
        p, q = self._in(p), self._in(q)
        if _zero(self._far(p, q)):
            return self._out(p)
        return self._out(self._go(p, self._way(p, q), self._far(p, q) / 2))

    def line(self, p, q):
        """The GeodesicLine through two points. On a sphere that's a great circle."""
        p, q = self._in(p), self._in(q)
        self._way(p, q)                                   # is there one?
        return GeodesicLine(self, self._unit(self._pole(p, q)))

    def segment(self, p, q):
        """The GeodesicSegment between two points, the shortest way."""
        return GeodesicSegment(self, self._in(p), self._in(q))

    def polygon(self, *points):
        """The GeodesicPolygon with these corners."""
        points = points[0] if len(points) == 1 else points
        return GeodesicPolygon(self, [self._in(p) for p in points])

    def triangle(self, a, b, c):
        """The triangle with these corners, a GeodesicPolygon."""
        return self.polygon(a, b, c)

    def circle(self, center, radius):
        """The GeodesicCircle with all points at this distance from the center."""
        return GeodesicCircle(self, self._in(center), _positive(radius, "the radius") / self.radius)

    def angle(self, p, corner, q):
        """The angle at the corner between the ways to p and to q, from 0 to pi."""
        p, corner, q = self._in(p), self._in(corner), self._in(q)
        return abs(self._turn(corner, self._way(corner, p), self._way(corner, q)))

    def _start(self):
        """Where the regular polygons and tilings start."""
        return Vector(0, 0, 1)

    def regular_polygon(self, n, angle):
        """The regular polygon with n corners, each with this angle, around the origin. On a sphere the
        origin is the north pole. The angle fixes the size: there are no two of different sizes with the same
        angle."""
        if not isinstance(n, int) or n < 3:
            raise ValueError("a polygon needs at least 3 corners")
        angle = _positive(angle, "the angle")
        flat = pi() * (n - 2) / n
        if not (flat < angle < pi() if self._sign > 0 else angle < flat):
            raise ValueError(f"with {n} corners, each angle must be {'more' if self._sign > 0 else 'less'} than "
                             f"in a flat plane, which is {float(flat):.6g}")
        c = cot(pi() / n) * cot(angle / 2)
        far = atan2(sqrt(1 - c * c), c) if self._sign > 0 else acosh(c)
        p = self._start()
        u, v = Vector(1, 0, 0), Vector(0, 1, 0)
        turns = [-pi() / 2 - pi() / n + 2 * pi() * k / n for k in range(n)]
        return GeodesicPolygon(self, [self._go(p, u * cos(a) + v * sin(a), far) for a in turns])

    def _third(self, a, b, c):
        """Corners with the angles a at the start, b along the x axis, and c."""
        if self._sign > 0:
            fits = a + b + c > pi() and all(x + y - z < pi() for x, y, z in ((a, b, c), (b, c, a), (c, a, b)))
        else:
            fits = a + b + c < pi()
        if not fits or min(a, b, c) <= 0 or max(a, b, c) >= pi():
            raise ValueError(f"no triangle here has these angles. They must add up to {'more' if self._sign > 0 else 'less'} than pi")

        def side(x, y, z):                                # opposite x
            t = (cos(x) + cos(y) * cos(z)) / (sin(y) * sin(z))
            return atan2(sqrt(max(1 - t * t, Num(0))), t) if self._sign > 0 else acosh(t)
        p, u, v = self._start(), Vector(1, 0, 0), Vector(0, 1, 0)
        return [p, self._go(p, u, side(c, a, b)), self._go(p, u * cos(a) + v * sin(a), side(b, c, a))]

    def triangle_from_angles(self, a, b, c):
        """The triangle with these angles, with the first corner at the origin. Here the angles fix the size
        too."""
        return GeodesicPolygon(self, self._third(*[_number(x, "an angle") for x in (a, b, c)]))

    def triangle_from_sides(self, a, b, c):
        """The triangle with sides of these lengths, opposite the first corner and so on."""
        a, b, c = (_positive(s, "a side") / self.radius for s in (a, b, c))
        if 2 * max(a, b, c) >= a + b + c or self._sign > 0 and a + b + c >= 2 * pi():
            raise ValueError("no triangle here has these sides")
        # The cosine rule for half of the angle, which doesn't lose digits.
        s = (a + b + c) / 2
        angle = 2 * atan2(sqrt(self._s(s - b) * self._s(s - c)), sqrt(self._s(s) * self._s(s - a)))
        p, u, v = self._start(), Vector(1, 0, 0), Vector(0, 1, 0)
        return GeodesicPolygon(self, [p, self._go(p, u, c), self._go(p, u * cos(angle) + v * sin(angle), b)])

    # ---- motions ----

    def _moves(self, f):
        return GeodesicMotion(self, [f(Vector([int(i == j) for i in range(3)])) for j in range(3)])

    def translation(self, p, q):
        """The GeodesicMotion that moves p to q along the line through both."""
        p, q = self._in(p), self._in(q)
        if _zero(self._far(p, q)):
            return self._moves(lambda x: x)
        middle = self._go(p, self._way(p, q), self._far(p, q) / 2)

        def half(c, x):                                   # half a turn around c
            return c * (2 * self._sign * self._dot(x, c)) - x
        return self._moves(lambda x: half(middle, half(p, x)))

    def rotation(self, center, angle):
        """The GeodesicMotion that turns everything around a point, to the left if the angle is above 0."""
        c, angle = self._in(center), _number(angle)
        u = self._some_way(c)
        v = self._left(c, u)
        a, b = cos(angle), sin(angle)

        def f(x):
            p, q = self._dot(x, u), self._dot(x, v)
            return c * (self._sign * self._dot(x, c)) + u * (p * a - q * b) + v * (p * b + q * a)
        return self._moves(f)

    def reflection(self, line):
        """The GeodesicMotion that takes everything to the other side of a GeodesicLine."""
        return self._moves(lambda x: self._mirror(line._n, x))

    # ---- tilings ----

    def _tiles(self, first, count):
        """Copies of a polygon by reflections in its sides, the closest to it first, each with whether it is
        a mirror image."""
        def middle(points):
            return self._on(sum(points[1:], points[0]))

        def key(p):
            return tuple(int(round(c * 10**8)) for c in p)
        center = middle(first)
        found, waiting, seen, n = [], [(0.0, 0, first, False)], {key(center)}, 0
        while waiting and len(found) < count:
            _, _, points, mirrored = heappop(waiting)
            found.append((points, mirrored))
            own = middle(points)
            for p, q in zip(points, points[1:] + points[:1]):
                pole = self._unit(self._pole(p, q))
                other = self._mirror(pole, own)
                place = key(other)
                if place in seen:
                    continue
                seen.add(place)
                n += 1
                far = round(float(self._far(center, other)), 9)
                heappush(waiting, (far, n, [self._mirror(pole, r) for r in points], not mirrored))
        return found

    @staticmethod
    def _count(count):
        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be a whole number, 1 or more")
        return count

    def tiling(self, p, q, count=100):
        """Tiles that cover the plane: regular polygons with p corners, q of them around each corner.

        The list has the count tiles closest to the origin, as GeodesicPolygons, or all of them on a sphere,
        where there are only a few. On a sphere (p - 2)*(q - 2) must be below 4, which gives the five Platonic
        solids, and in the hyperbolic plane above 4."""
        for v in (p, q):
            if not isinstance(v, int) or v < 3:
                raise ValueError("p and q must be whole numbers, 3 or more")
        if ((p - 2) * (q - 2) - 4) * self._sign >= 0:
            raise ValueError(f"(p - 2)*(q - 2) must be {'below' if self._sign > 0 else 'above'} 4 here")
        first = self.regular_polygon(p, 2 * pi() / q)
        return [GeodesicPolygon(self, points) for points, _ in self._tiles(first._points, self._count(count))]

    def triangle_tiling(self, p, q, r, count=200):
        """The tiling by triangles with the angles pi/p, pi/q and pi/r, each the mirror image of those next
        to it. This gives two lists, the first triangle with all those that are like it, and the mirror images.

        1/p + 1/q + 1/r must be above 1 on a sphere, and below 1 in the hyperbolic plane."""
        for v in (p, q, r):
            if not isinstance(v, int) or v < 2:
                raise ValueError("p, q and r must be whole numbers, 2 or more")
        if (q * r + p * r + p * q - p * q * r) * self._sign <= 0:
            raise ValueError(f"1/p + 1/q + 1/r must be {'above' if self._sign > 0 else 'below'} 1 here")
        first = self._third(pi() / p, pi() / q, pi() / r)
        both = [], []
        for points, mirrored in self._tiles(first, self._count(count)):
            both[mirrored].append(GeodesicPolygon(self, points))
        return both


class HyperbolicPlane(_CurvedPlane):
    """The hyperbolic plane, where a point beside a line has many parallels to it.

    Parameters
    ----------
    model : {"disk", "half", "klein", "hyperboloid"}, optional
        How its points are written: in Poincare's disk or in Klein's, which both have the radius 1, in
        the half-plane y > 0, or as (x, y, w) on the hyperboloid w**2 - x**2 - y**2 = 1.
    radius : number, optional
        The curvature is ``-1/radius**2``.

    Raises
    ------
    ValueError
        If there is no such model, or the radius isn't above 0.

    See Also
    --------
    SphericalPlane : The other non-Euclidean geometry.
    hyperbolic_space : The metric of hyperbolic space of any dimension.
    Plot.draw : Draws it and what is in it.

    Notes
    -----
    The disk and the half-plane show angles as they are, and lines as parts of circles. Klein's disk shows
    lines as straight ones. convert() changes points from one to another.

    Examples
    --------
    >>> H = HyperbolicPlane()
    >>> H.distance((0, 0), (0.5, 0))
    Num('1.0986122886681096913952452369225257046474905578227')
    >>> t = H.triangle((0, 0), (0.5, 0), (0, 0.5))
    >>> sum(t.angles()) < pi()
    True
    >>> l = H.line((-0.5, 0.5), (0.5, 0.5))
    >>> len(H.parallels(l, (0, 0)))
    2
    >>> H.convert((0, 0), "half")
    Vector(0, 1)
    >>> len(H.tiling(7, 3, count=50))
    50
    """

    _sign = -1

    def __init__(self, model="disk", radius=1):
        if model not in _MODELS:
            raise ValueError(f"the model must be one of {', '.join(_MODELS)}")
        self.model, self.radius = model, _positive(radius, "the radius")

    def _key(self):
        return self.model, self.radius

    def _made_by(self):
        return "HyperbolicPlane", self._key()

    def __repr__(self):
        return f"HyperbolicPlane({self.model!r}{'' if self.radius == 1 else f', {self.radius}'})"

    def _in(self, p, model=None):
        """The vector (x, y, w) of a point."""
        model = model or self.model
        if model == "hyperboloid":
            p = _point(p, 3)
            if p[2] <= 0 or not _zero(self._dot(p, p) + 1, p[2] ** 2):
                raise ValueError("a point of the hyperboloid needs w**2 - x**2 - y**2 = 1 and w > 0")
            return p
        x, y = _point(p, 2)
        size = x * x + y * y
        if model == "half":
            if y <= 0:
                raise ValueError("a point of the half-plane needs y > 0")
            return Vector((size - 1) / (2 * y), -x / y, (size + 1) / (2 * y))
        if size >= 1:
            raise ValueError("a point of the disk must be closer than 1 to the origin")
        if model == "klein":
            return Vector(x, y, 1) / sqrt(1 - size)
        return Vector(2 * x, 2 * y, 1 + size) / (1 - size)

    def _out(self, p, model=None):
        """The point of a vector. It may also be one at infinity, with p . p = 0."""
        model = model or self.model
        x, y, w = p
        if model == "hyperboloid":
            return p
        if model == "half":
            below = w - x                                 # 0 for the point far up
            if self._dot(p, p) == 0:
                return Vector(-y / below, 0)
            return Vector(-y / below, 1 / below)
        if model == "klein" or self._dot(p, p) == 0:
            return Vector(x / w, y / w)
        return Vector(x / (1 + w), y / (1 + w))

    def convert(self, point, model):
        """The same point in another model."""
        if model not in _MODELS:
            raise ValueError(f"the model must be one of {', '.join(_MODELS)}")
        return self._out(self._in(point), model)

    def parallels(self, line, point):
        """The two lines through a point that meet a GeodesicLine only at infinity. All lines between
        them don't meet it at all."""
        p = self._in(point)
        if line.contains(point):
            raise ValueError("the point is on the line")
        return [GeodesicLine(self, self._unit(self._pole(p, e))) for e in line._ends()]

    def angle_of_parallelism(self, distance):
        """The angle between the perpendicular from a point to a line and its parallels to that line,
        which depends on the distance to the line. In a flat plane it is always pi/2."""
        return 2 * atan(exp(-_number(distance) / self.radius))


class SphericalPlane(_CurvedPlane):
    """Geometry on a sphere, where the lines are great circles and there are no parallels.

    Parameters
    ----------
    radius : number, optional
        The radius of the sphere, which is around the origin.
    elliptic : bool, optional
        True makes opposite points of the sphere the same point. This is the elliptic plane, where two
        lines meet only once.

    Raises
    ------
    ValueError
        If the radius isn't above 0.

    See Also
    --------
    HyperbolicPlane : The other non-Euclidean geometry.
    sphere : The metric of a sphere of any dimension.
    Plot.draw : Draws it and what is in it, in 3D.

    Notes
    -----
    A point is a vector (x, y, z). It goes along the ray from the center to the sphere, so (1, 1, 0) will do
    for any radius. at(latitude, longitude) gives a point from two angles.

    Examples
    --------
    >>> S = SphericalPlane()
    >>> t = S.triangle((1, 0, 0), (0, 1, 0), (0, 0, 1))
    >>> t.angles() == [pi()/2]*3
    True
    >>> abs(t.area() - 4*pi()/8) < 1e-45
    True
    >>> len(S.tiling(5, 3))
    12
    >>> earth = SphericalPlane(6371)
    >>> london, tokyo = earth.at(51.5, -0.1, degrees=True), earth.at(35.7, 139.7, degrees=True)
    >>> round(earth.distance(london, tokyo))
    9558
    """

    def __init__(self, radius=1, elliptic=False):
        self.radius, self.elliptic = _positive(radius, "the radius"), bool(elliptic)

    def _key(self):
        return self.radius, self.elliptic

    def _made_by(self):
        return "SphericalPlane", self._key()

    def __repr__(self):
        words = ([str(self.radius)] if self.radius != 1 else []) + (["elliptic=True"] if self.elliptic else [])
        return f"SphericalPlane({', '.join(words)})"

    def _in(self, p):
        p = _point(p, 3)
        if not abs(p):
            raise ValueError("the center isn't on the sphere")
        return p.unit()

    def _out(self, p):
        return p * self.radius

    def at(self, latitude, longitude, degrees=False):
        """The point with this latitude, from the equator to the north, and longitude, to the east."""
        a, b = _number(latitude), _number(longitude)
        if degrees:
            a, b = a * pi() / 180, b * pi() / 180
        return self._out(Vector(cos(a) * cos(b), cos(a) * sin(b), sin(a)))

    def latitude_longitude(self, point, degrees=False):
        """The latitude and the longitude of a point."""
        x, y, z = self._in(point)
        found = atan2(z, sqrt(x * x + y * y)), atan2(y, x)
        return tuple(a * 180 / pi() for a in found) if degrees else found

    def antipode(self, point):
        """The opposite point."""
        return self._out(-self._in(point))


class _Geodesic(_Shape):
    """Something in one of these planes."""

    def __init__(self, plane):
        self.plane = plane

    def __repr__(self):
        return f"{self.plane}.{self._how}({', '.join(map(_show, self._inputs()))})"

    def _made_by(self):
        return (self.plane, self._how), self._inputs()

    def __eq__(self, other):
        """Are they the same, apart from rounding?"""
        if type(other) is not type(self):
            return NotImplemented
        return other.plane == self.plane and self._matches(other)

    __hash__ = None

    def _same(self, p, q):
        """Are these vectors the same point?"""
        return _same(p, q) or self.plane.elliptic and _same(p, -q)

    def _check(self, other):
        if not isinstance(other, _Geodesic) or other.plane != self.plane:
            raise ValueError("this needs something in the same plane")


class GeodesicLine(_Geodesic):
    """A whole line on a sphere or in the hyperbolic plane. The line method of the plane makes it.

    See Also
    --------
    HyperbolicPlane, SphericalPlane : Where it comes from.
    GeodesicSegment : The part between two points.

    Examples
    --------
    >>> H = HyperbolicPlane("half")
    >>> l = H.line((-1, 1), (1, 1))
    >>> l.contains((0, sqrt(2)))
    True
    >>> l.ends()
    [Vector(-1.414213562373095048801688724209698078569671875377, 0), Vector(1.414213562373095048801688724209698078569671875377, 0)]
    >>> l.intersection(H.line((0, 1), (0, 2)))
    [Vector(0, 1.414213562373095048801688724209698078569671875377)]
    >>> l.is_perpendicular(H.line((0, 1), (0, 2)))
    True
    """

    _how = "line"

    def __init__(self, plane, pole):
        super().__init__(plane)
        self._n = pole

    def _inputs(self):
        p = self._middle()
        return self.plane._out(p), self.plane._out(self.plane._go(p, self._direction(p), Num(1)))

    def _middle(self):
        """Its point closest to where the plane starts."""
        p = self.plane._start()
        way = p - self._n * self.plane._dot(p, self._n)
        size = self.plane._sign * self.plane._dot(way, way)
        if _zero(size):                                   # the equator, as seen from the pole
            return Vector(1, 0, 0)
        return way / sqrt(size)

    def _direction(self, p):
        return self.plane._unit(self.plane._pole(self._n, p))

    def _ends(self):
        """The two ends at infinity, for a hyperbolic line."""
        p = self._middle()
        way = self._direction(p)
        return [p - way, p + way]

    def ends(self):
        """Its two points at infinity, in the hyperbolic plane. In the half-plane one of them can be far up,
        and isn't in the list then."""
        if self.plane._sign > 0:
            raise ValueError("a line on a sphere has no ends")
        found, plane = [], self.plane
        if plane.model == "hyperboloid":
            raise ValueError("the hyperboloid has no points at infinity")
        for e in self._ends():
            x, y, w = e
            if plane.model == "half":
                if not _zero(w - x, w):
                    found.append(Vector(-y / (w - x), 0))
            else:
                found.append(Vector(x / w, y / w))
        return sorted(found, key=lambda p: (p[0], p[1]))

    def _height(self, p):
        return self.plane._dot(p, self._n)

    def contains(self, p):
        """Is the point p on it?"""
        p = self.plane._in(p)
        return _zero(self._height(p), max(abs(c) for c in p) * max(abs(c) for c in self._n))

    def distance(self, other):
        """The distance to a point, or in the hyperbolic plane to another line."""
        plane = self.plane
        if isinstance(other, GeodesicLine):
            self._check(other)
            c = abs(plane._dot(self._n, other._n))
            return acosh(c) * plane.radius if plane._sign < 0 and c > 1 and not _zero(c - 1, c) else Num(0)
        t = abs(self._height(plane._in(other)))
        return (asin(min(t, Num(1))) if plane._sign > 0 else asinh(t)) * plane.radius

    def closest(self, p):
        """Its point closest to p."""
        p = self.plane._in(p)
        way = p - self._n * self._height(p)
        if _zero(abs(way)):
            raise ValueError("all points of the line are equally close")
        return self.plane._out(self.plane._on(way))

    def reflect(self, p):
        """The mirror image of the point p."""
        return self.plane._out(self.plane._mirror(self._n, self.plane._in(p)))

    def perpendicular(self, p):
        """The line through the point p at a right angle to this one."""
        p = self.plane._in(p)
        n = self.plane._pole(p, self._n)
        if _zero(abs(n)):
            raise ValueError("every line through this point is at a right angle to it")
        return GeodesicLine(self.plane, self.plane._unit(n))

    def intersection(self, other):
        """Where it meets another line, as a list of points: two on a sphere, one on the elliptic plane, and
        at most one in the hyperbolic plane."""
        self._check(other)
        plane = self.plane
        p = plane._pole(self._n, other._n)
        most = max(abs(c) for c in self._n) * max(abs(c) for c in other._n)
        if _zero(abs(p), most):
            raise ValueError("these are the same line")
        size = plane._sign * plane._dot(p, p)
        if size <= 0 or plane._sign < 0 and _zero(size, max(p[2] ** 2, Num(1))):
            return []
        p = p / sqrt(size)
        if plane._sign < 0:
            return [plane._out(p if p[2] > 0 else -p)]
        return [plane._out(p)] if plane.elliptic else [plane._out(p), plane._out(-p)]

    def is_parallel(self, other):
        """Do they never meet? That only happens in the hyperbolic plane."""
        return not self.intersection(other)

    def is_perpendicular(self, other):
        """Do they meet at a right angle?"""
        self._check(other)
        return _zero(self.plane._dot(self._n, other._n), max(abs(c) for c in self._n) * max(abs(c) for c in other._n))

    def angle(self, other):
        """The angle between two lines that meet, from 0 to pi/2."""
        self._check(other)
        c = abs(self.plane._dot(self._n, other._n))
        if c > 1 and not _zero(c - 1, c):
            raise ValueError("these lines don't meet")
        return atan2(sqrt(max(1 - c * c, Num(0))), c)

    def _moved(self, f):
        return GeodesicLine(self.plane, f(self._n))

    def _matches(self, other):
        return _same(self._n, other._n) or _same(self._n, -other._n)


class GeodesicSegment(_Geodesic):
    """The shortest way between two points on a sphere or in the hyperbolic plane. The segment method of the
    plane makes it.

    See Also
    --------
    HyperbolicPlane, SphericalPlane : Where it comes from.
    GeodesicLine : The whole line.

    Examples
    --------
    >>> s = HyperbolicPlane("half").segment((0, 1), (0, 4))
    >>> s.midpoint()
    Vector(0, 2)
    >>> s.length()
    Num('1.3862943611198906188344642429163531361510002687205')
    """

    _how = "segment"

    def __init__(self, plane, first, second):
        super().__init__(plane)
        self._p, self._q = first, plane._near(first, second)
        self._way = plane._way(first, second)

    def _inputs(self):
        return self.first, self.second

    @property
    def first(self):
        """The point where it starts."""
        return self.plane._out(self._p)

    @property
    def second(self):
        """The point where it stops."""
        return self.plane._out(self._q)

    def length(self):
        """How long it is."""
        return self.plane._far(self._p, self._q) * self.plane.radius

    def midpoint(self):
        """The point halfway."""
        return self(Num(1) / 2)

    def __call__(self, t):
        """The point at a part t of the way, from 0 to 1."""
        return self.plane._out(self.plane._go(self._p, self._way, _number(t) * self.plane._far(self._p, self._q)))

    def line(self):
        """The whole GeodesicLine that it's on."""
        return GeodesicLine(self.plane, self.plane._unit(self.plane._pole(self._p, self._q)))

    def perpendicular_bisector(self):
        """The GeodesicLine of the points equally far from both ends."""
        return GeodesicLine(self.plane, self.plane._unit(self._q - self._p))

    def _moved(self, f):
        return GeodesicSegment(self.plane, f(self._p), f(self._q))

    def _matches(self, other):
        return any(self._same(self._p, p) and self._same(self._q, q) for p, q in ((other._p, other._q), (other._q, other._p)))


class GeodesicPolygon(_Geodesic):
    """A polygon on a sphere or in the hyperbolic plane. The polygon and triangle methods of the plane make it.

    See Also
    --------
    HyperbolicPlane, SphericalPlane : Where it comes from.
    Polygon, Triangle : In the flat plane.

    Notes
    -----
    Its angles add up to more than in a flat plane on a sphere, and to less in the hyperbolic plane. The
    difference is its area divided by the square of the radius.

    Examples
    --------
    >>> t = HyperbolicPlane().triangle_from_angles(pi()/2, pi()/3, pi()/7)
    >>> abs(t.area() - pi()/42) < 1e-45
    True
    >>> cube = SphericalPlane().regular_polygon(4, 2*pi()/3)
    >>> abs(cube.area() - 4*pi()/6) < 1e-45
    True
    """

    _how = "polygon"

    def __init__(self, plane, points):
        super().__init__(plane)
        points = list(points)
        if len(points) < 3:
            raise ValueError("a polygon needs at least 3 corners")
        for k in range(1, len(points)):
            points[k] = plane._near(points[k - 1], points[k])
        for p, q in zip(points, points[1:] + points[:1]):
            plane._way(p, q)
        self._points = points

    def _inputs(self):
        return tuple(self.points)

    @property
    def points(self):
        """The corners, as a list."""
        return [self.plane._out(p) for p in self._points]

    def sides(self):
        """The sides, as a list of GeodesicSegments."""
        return [GeodesicSegment(self.plane, p, q) for p, q in zip(self._points, self._points[1:] + self._points[:1])]

    def side_lengths(self):
        """The lengths of the sides. For a triangle the first is opposite the first corner, and so on. For
        others it starts at the first corner."""
        found = [s.length() for s in self.sides()]
        return tuple(found[1:] + found[:1]) if len(found) == 3 else tuple(found)

    def perimeter(self):
        """The length around it."""
        return sum(self.side_lengths(), Num(0))

    def angles(self):
        """The angle inside at each corner. On a sphere the inside is the smaller part."""
        plane, points, whole = self.plane, self._points, 2 * pi()
        found = []
        for k, p in enumerate(points):
            to, back = plane._way(p, points[(k + 1) % len(points)]), plane._way(p, points[k - 1])
            a = plane._turn(p, to, back)
            found.append(a if a >= 0 else a + whole)
        if sum(found, Num(0)) > pi() * len(points):       # it goes around to the right
            found = [whole - a for a in found]
        return found

    def area(self):
        """The area inside."""
        extra = sum(self.angles(), Num(0)) - (len(self._points) - 2) * pi()
        return abs(extra) * self.plane.radius ** 2

    def _moved(self, f):
        return GeodesicPolygon(self.plane, [f(p) for p in self._points])

    def _matches(self, other):
        return _alike_around(self._points, other._points, self._same)


class GeodesicCircle(_Geodesic):
    """A circle on a sphere or in the hyperbolic plane. The circle method of the plane makes it.

    See Also
    --------
    HyperbolicPlane, SphericalPlane : Where it comes from.
    Circle : In the flat plane.

    Examples
    --------
    >>> c = HyperbolicPlane().circle((0, 0), 1)
    >>> c.circumference() > 2*pi()
    True
    >>> c.contains((tanh(0.5), 0))
    True
    >>> SphericalPlane().circle((0, 0, 1), pi()/2).circumference() == 2*pi()
    True
    """

    _how = "circle"

    def __init__(self, plane, center, radius):
        super().__init__(plane)
        if plane._sign > 0 and radius >= (pi() / 2 if plane.elliptic else pi()):
            raise ValueError("this radius is too large for the sphere")
        self._p, self._r = center, radius

    def _inputs(self):
        return self.center, self.radius

    @property
    def center(self):
        """The center."""
        return self.plane._out(self._p)

    @property
    def radius(self):
        """The distance from the center, measured in the plane that it's in."""
        return self._r * self.plane.radius

    def circumference(self):
        """The length around it: less than 2*pi*radius on a sphere, and more in the hyperbolic plane."""
        return 2 * pi() * self.plane._s(self._r) * self.plane.radius

    def area(self):
        """The area inside."""
        half = self.plane._s(self._r / 2)
        return 4 * pi() * half * half * self.plane.radius ** 2

    def __call__(self, angle):
        """The point at an angle around the center."""
        u = self.plane._some_way(self._p)
        v, angle = self.plane._left(self._p, u), _number(angle)
        return self.plane._out(self.plane._go(self._p, u * cos(angle) + v * sin(angle), self._r))

    def contains(self, p):
        """Is the point p on the circle?"""
        return _zero(self.plane._far(self._p, self.plane._in(p)) - self._r, max(self._r, Num(1)))

    def encloses(self, p):
        """Is the point p inside, and not on the circle?"""
        return self.plane._far(self._p, self.plane._in(p)) < self._r and not self.contains(p)

    def _moved(self, f):
        return GeodesicCircle(self.plane, f(self._p), self._r)

    def _matches(self, other):
        return self._same(self._p, other._p) and _zero(self._r - other._r)


class GeodesicMotion(_Geodesic):
    """A motion of a sphere or of the hyperbolic plane, which keeps all distances. The translation, rotation and
    reflection methods of the plane make it.

    See Also
    --------
    HyperbolicPlane, SphericalPlane : Where it comes from.
    AffineMap : Motions of the flat plane, and other maps.

    Notes
    -----
    f(p) moves a point, and f(shape) a line, segment, polygon or circle of the same plane. ``f @ g`` does g
    first and then f.

    Examples
    --------
    >>> H = HyperbolicPlane("half")
    >>> f = H.translation((0, 1), (0, 2))
    >>> f((3, 1))
    Vector(6, 2)
    >>> (f @ f)((0, 1))
    Vector(0, 4)
    >>> f.is_reflection()
    False
    """

    def __init__(self, plane, columns):
        super().__init__(plane)
        self._columns = columns

    def __repr__(self):
        return f"<{'reflection' if self.is_reflection() else 'motion'} of {self.plane}>"

    def _apply(self, v):
        a, b, c = self._columns
        return a * v[0] + b * v[1] + c * v[2]

    def __call__(self, thing):
        if isinstance(thing, (Vector, tuple, list)):
            found = self._apply(self.plane._in(thing))
            return self.plane._out(found)
        self._check(thing)
        if isinstance(thing, GeodesicMotion):
            raise TypeError("use f @ g to do one motion after another")
        return thing._moved(self._apply)

    def __matmul__(self, other):
        if not isinstance(other, GeodesicMotion):
            return NotImplemented
        self._check(other)
        return GeodesicMotion(self.plane, [self._apply(c) for c in other._columns])

    def inverse(self):
        """The motion that goes back."""
        k, m = self.plane._sign, self._columns
        signs = 1, 1, k
        return GeodesicMotion(self.plane, [Vector([signs[i] * signs[j] * m[i][j] for i in range(3)]) for j in range(3)])

    def is_reflection(self):
        """Does it swap left and right?"""
        return _det(*self._columns) < 0

    def _matches(self, other):
        return all(map(_same, self._columns, other._columns))
