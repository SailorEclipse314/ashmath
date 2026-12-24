"""Where two shapes meet."""

from ..core.functions import sqrt
from ..core.num import Num
from ..core.vector import cross, dot, Vector
from .conics import _shared, Conic, Quadric
from .euclidean import _Straight, Circle, Line, Plane, Polygon, Sphere
from .shapes import _across, _different, _quadratic, _size, _square, _zero

__all__ = []

_SAME = "these lie on top of each other, so they have more than single points in common"


def _meeting(a, b):
    """What two shapes have in common, as a list."""
    for first, second in ((a, b), (b, a)):
        for kinds, work in _PAIRS:
            if isinstance(first, kinds[0]) and isinstance(second, kinds[1]):
                if _dimensions(first) != _dimensions(second):
                    raise ValueError("one of these is in the plane and the other in space")
                return work(first, second)
    raise TypeError(f"can't work out where a {type(a).__name__} and a {type(b).__name__} meet")


def _dimensions(shape):
    if isinstance(shape, _Straight):
        return len(shape.first)
    if isinstance(shape, Polygon):
        return len(shape.points[0])
    if isinstance(shape, Circle):
        return len(shape.center)
    return 2 if isinstance(shape, Conic) else 3


def _two_lines(a, b):
    u, v, w = a.direction, b.direction, b.first - a.first
    uu, uv, vv = _square(u), dot(u, v), _square(v)
    rest = uu * vv - uv * uv
    if _zero(rest, uu * vv):
        if abs(a.line().closest(b.first) - b.first) > 0 and not a.line().contains(b.first):
            return []
        # On the same line. Two pieces may still share one end.
        found = _different([p for p in [a(t) for t in (a._low, a._high) if t is not None] if b.contains(p)] +
                           [p for p in [b(t) for t in (b._low, b._high) if t is not None] if a.contains(p)])
        if len(found) > 1 or a._low is None or b._low is None or a._high is None and b._high is None and dot(u, v) > 0:
            raise ValueError(_SAME)
        return found
    s = (dot(u, w) * vv - dot(v, w) * uv) / rest
    t = (dot(u, w) * uv - dot(v, w) * uu) / rest
    p = a(s)
    if not _zero(abs(p - b(t)), _size(a.first, a.second, b.first, b.second)):
        return []                                    # they pass each other in space
    return [p] if a._holds(s) and b._holds(t) else []


def _along(line, shape):
    """The numbers of a*t**2 + b*t + c, which is 0 where the line is on the shape."""
    p, u = line.first, line.direction
    if isinstance(shape, (Conic, Quadric)):
        return shape._along(p, u)
    way = p - shape.center
    return _square(u), 2 * dot(way, u), _square(way) - shape.radius ** 2


def _line_and_curve(line, shape):
    if isinstance(shape, Circle) and shape.normal is not None:
        plane = shape.plane()
        if plane.contains(line):
            found = _line_and_curve(line, Sphere(shape.center, shape.radius))
        else:
            found = _line_and_plane(line, plane)
        return [p for p in found if shape.contains(p)]
    a, b, c = _along(line, shape)
    if _zero(max(abs(a), abs(b), abs(c)), _size(line.first, line.second) ** 2):
        raise ValueError(_SAME)
    reach = _size(line.first, line.second) / abs(line.direction)
    return [line(t) for t in _quadratic(a, b, c, reach) if line._holds(t)]


def _line_and_plane(line, plane):
    a, b = plane._height(line.first), plane._height(line.second)
    if plane.is_parallel(line):
        if plane.contains(line.first):
            raise ValueError("the line lies in the plane")
        return []
    t = a / (a - b)
    return [line(t)] if line._holds(t) else []


def _with_polygon(polygon, other):
    """A polygon counts as its edge."""
    found = []
    for side in polygon.sides():
        found += _meeting(side, other)
    return _different(found)


def _two_round(a, b):
    """The middle, the radius and the direction of the circle, or of two points, where two circles
    or spheres meet. None if they don't."""
    way = b.center - a.center
    long = abs(way)
    size = max(a.radius, b.radius, long)
    if _zero(long, size):
        if _zero(a.radius - b.radius, size):
            raise ValueError(_SAME)
        return None
    far = (long * long + a.radius ** 2 - b.radius ** 2) / (2 * long)
    rest = a.radius ** 2 - far * far
    if _zero(rest, size * size):
        rest = Num(0)
    if rest < 0:
        return None
    return a.center + way * (far / long), sqrt(rest), way / long


def _two_circles(a, b):
    if a.normal is not None:
        planes = a.plane(), b.plane()
        if not planes[0].is_parallel(planes[1]):
            line, = _two_planes(*planes)
            return [p for p in _line_and_curve(line, a) if b.contains(p)]
        if not planes[0].contains(b.center):
            return []
    found = _two_round(a, b)
    if found is None:
        return []
    middle, radius, way = found
    if not radius:
        return [middle]
    side = _across(way) if a.normal is None else cross(a.normal, way)
    return [middle - side * radius, middle + side * radius]


def _two_spheres(a, b):
    found = _two_round(a, b)
    if found is None:
        return []
    middle, radius, way = found
    return [Circle(middle, radius, way)] if radius else [middle]


def _sphere_and_plane(sphere, plane):
    center = plane.closest(sphere.center)
    far = abs(center - sphere.center)
    if _zero(far - sphere.radius, _size(sphere.center, [sphere.radius])):
        return [center]
    if far > sphere.radius:
        return []
    return [Circle(center, sqrt(sphere.radius ** 2 - far * far), plane.normal)]


def _two_planes(a, b):
    if a.is_parallel(b):
        if a.contains(b.point):
            raise ValueError("these are the same plane")
        return []
    way = cross(a.normal, b.normal)
    p, q = dot(a.normal, a.point), dot(b.normal, b.point)
    # The easiest point of it: one coordinate is 0.
    k = max(range(3), key=lambda k: abs(way[k]))
    i, j = [n for n in range(3) if n != k]
    below = a.normal[i] * b.normal[j] - a.normal[j] * b.normal[i]
    start = [Num(0)] * 3
    start[i] = (p * b.normal[j] - q * a.normal[j]) / below
    start[j] = (a.normal[i] * q - b.normal[i] * p) / below
    return [Line(start, Vector(start) + way)]


def _circle_and_conic(circle, conic):
    return _shared(circle.conic(), conic, _SAME)


_ROUND = (Circle, Conic, Sphere, Quadric)
_PAIRS = [((Polygon, (_Straight, Polygon, Plane) + _ROUND), _with_polygon),
          ((_Straight, _Straight), _two_lines), ((_Straight, _ROUND), _line_and_curve),
          ((_Straight, Plane), _line_and_plane), ((Circle, Circle), _two_circles),
          ((Circle, Conic), _circle_and_conic),
          ((Conic, Conic), lambda a, b: _shared(a, b, _SAME)),
          ((Sphere, Sphere), _two_spheres), ((Sphere, Plane), _sphere_and_plane),
          ((Plane, Plane), _two_planes)]
