"""Tests for ashmath.geometry: Euclidean and analytic geometry, with conics and quadrics.

Run with: python tests/test_euclidean.py [--python] [names of tests]"""

import random

from checks import close, raises, run

from ashmath import (Circle, Conic, cos, det, Line, Num, pi, Plane, Polygon, Quadric, Ray, Segment, sin, Sphere,
                     sqrt, Triangle, Vector)


def places(rng, count, dimensions=2):
    return [Vector([Num(rng.randint(-50, 50)) / 7 for _ in range(dimensions)]) for _ in range(count)]


def crossings(found, right, digits=40):
    """The points must be these, in any order."""
    assert len(found) == len(right), f"{found} is not {right}"
    for p in right:
        assert any(abs(p - q) < Num(10) ** -digits for q in found), f"{p} is not in {found}"


def test_lines():
    line = Line((0, 0), (2, 2))
    close(line.distance((0, 2)), sqrt(2))
    close(line.closest((0, 2)), [1, 1])
    close(line.reflect((0, 2)), [2, 0])
    close(line.slope(), 1)
    close(Line.from_slope(3, 1).intersection(Line.from_equation(1, 0, -2)), [2, 7])
    close(Line((0, 0), (1, 0)).angle(Line((0, 0), (1, sqrt(3)))), pi() / 3)
    assert line.contains((5, 5)) and not line.contains((5, 6))
    assert line.is_parallel(Line((0, 1), (1, 2))) and line.is_perpendicular(Line((0, 1), (1, 0)))
    assert line.intersection(Line((0, 1), (1, 2))) == []
    assert line == Line((5, 5), (3, 3)) and line != Line((5, 5), (3, 4))
    # skew lines in space
    close(Line((0, 0, 0), (1, 0, 0)).distance(Line((0, 0, 2), (0, 1, 2))), 2)
    assert Line((0, 0, 0), (1, 0, 0)).intersection(Line((0, 0, 2), (0, 1, 2))) == []
    raises(ValueError, Line, (1, 1), (1, 1))
    raises(ValueError, Line, (1, 1), (1, 1, 2))


def test_segments_and_rays():
    s = Segment((0, 0), (4, 0))
    close(s.length(), 4)
    close(s.midpoint(), [2, 0])
    close(s.distance((7, 4)), 5)
    assert s.perpendicular_bisector() == Line((2, 0), (2, 1))
    assert s.intersection(Segment((5, -1), (5, 1))) == []
    close(s.intersection(Segment((3, -1), (3, 1))), [3, 0])
    ray = Ray((0, 0), (1, 1))
    assert ray.contains((9, 9)) and not ray.contains((-1, -1))
    close(ray.distance((-3, -4)), 5)


def test_equal():
    """The same set of points, however it was made."""
    assert Segment((0, 0), (1, 1)) == Segment((1, 1), (0, 0)) != Segment((0, 0), (2, 2))
    assert Ray((0, 0), (1, 1)) == Ray((0, 0), (5, 5)) and Ray((0, 0), (1, 1)) != Ray((0, 0), (-1, -1))
    assert Line((0, 0), (1, 1)) != Segment((0, 0), (1, 1)) and Line((0, 0), (1, 1)) != Line((0, 0, 0), (1, 1, 1))
    assert Polygon((0, 0), (1, 0), (0, 1)) == Triangle((0, 1), (1, 0), (0, 0))
    assert Polygon((0, 0), (1, 0), (1, 1), (0, 1)) != Polygon((0, 0), (1, 1), (1, 0), (0, 1))
    assert Plane((0, 0, 0), (0, 0, 1)) == Plane((1, 1, 0), (0, 0, -2)) != Plane((0, 0, 1), (0, 0, 1))
    assert Circle((0, 0, 0), 1, (0, 0, 1)) == Circle((0, 0, 0), 1, (0, 0, -3)) != Circle((0, 0, 0), 1, (0, 1, 0))
    assert Conic(lambda x, y: x**2 + y**2 - 1) == Conic(lambda x, y: 3 - 3 * x**2 - 3 * y**2) == Circle((0, 0), 1).conic()
    assert Line((0, 0), (1, 1)) != 3


def test_circles():
    c = Circle((1, 2), 5)
    close(c.area(), 25 * pi())
    close(c.circumference(), 10 * pi())
    crossings(c.intersection(Line((1, 2), (4, 6))), [Vector(4, 6), Vector(-2, -2)])
    crossings(Circle((0, 0), 5).intersection(Circle((8, 0), 5)), [Vector(4, 3), Vector(4, -3)])
    crossings(Circle((0, 0), 1).intersection(Circle((3, 0), 2)), [Vector(1, 0)], 20)       # they touch
    assert Circle((0, 0), 1).intersection(Circle((9, 0), 2)) == []
    assert Circle.through((5, 0), (0, 5), (-5, 0)) == Circle((0, 0), 5)
    for line in Circle((0, 0), 3).tangents((5, 0)):
        close(line.distance((0, 0)), 3)
        close(line.distance((5, 0)), 0)
    close(Circle((0, 0), 2).invert((4, 0)), [1, 0])
    close(Circle((0, 0), 2).power((3, 0)), 5)
    assert Circle((0, 0), 5).radical_axis(Circle((8, 0), 5)) == Line((4, 0), (4, 1))
    assert c.encloses((1, 2)) and not c.encloses((6, 2)) and c.contains((6, 2))
    raises(ValueError, Circle, (0, 0), -1)
    raises(ValueError, Circle.through, (0, 0), (1, 1), (2, 2))


def test_triangle_centers():
    rng = random.Random(1)
    for _ in range(10):
        t = Triangle(*places(rng, 3))
        a, b, c = t.points
        o, h, g = t.circumcenter(), t.orthocenter(), t.centroid()
        close(g, (a + b + c) / 3)
        for p in (b, c):
            close(abs(o - p), abs(o - a), 40)
        close((h - a).dot(b - c), 0, 40)
        close((h - b).dot(c - a), 0, 40)
        close(o + 2 * (g - o) + (g - o), h, 40)                     # Euler: OH = 3 OG
        inside = t.incircle()
        for side in t.sides():
            close(side.line().distance(inside.center), inside.radius, 40)
        close(inside.radius * t.perimeter() / 2, t.area(), 40)
        for outside in t.excircles():                               # Feuerbach
            close(abs(outside.center - t.nine_point_circle().center), outside.radius + t.nine_point_circle().radius, 40)
        close(sum(t.angles(), Num(0)), pi(), 40)
        for p in [side.midpoint() for side in t.sides()]:
            assert t.nine_point_circle().contains(p)
        close(t.circumcircle().radius * 2 * sin(t.angles()[0]), abs(b - c), 40)       # the law of sines
    close(sorted(Triangle.from_sides(3, 4, 5).angles())[2], pi() / 2)
    raises(ValueError, Triangle.from_sides, 1, 2, 4)
    raises(ValueError, Triangle, (0, 0), (1, 1), (2, 2))
    assert Triangle((0, 0), (3, 0), (0, 4)).is_similar(Triangle((0, 0), (8, 0), (0, 6)))
    assert not Triangle((0, 0), (3, 0), (0, 4)).is_congruent(Triangle((0, 0), (8, 0), (0, 6)))


def test_polygons():
    close(Polygon((0, 0), (4, 0), (4, 3), (0, 3)).area(), 12)
    star = Polygon((0, 0), (4, 0), (4, 4), (2, 1), (0, 4))
    assert not star.is_convex() and star.encloses((2, Num(1) / 2)) and not star.encloses((2, 2))
    close(sum(star.angles(), Num(0)), 3 * pi())
    five = Polygon.regular(5)
    assert five.is_regular() and five.is_convex()
    close(five.area(), Num(5) / 2 * sin(2 * pi() / 5))
    close(five.centroid(), [0, 0])


def test_planes_and_spheres():
    p = Plane((0, 0, 1), (0, 0, 1))
    close(p.distance((3, 4, 5)), 4)
    close(p.reflect((3, 4, 5)), [3, 4, -3])
    close(p.intersection(Line((0, 0, 0), (1, 1, 1))), [1, 1, 1])
    assert Plane.through((0, 0, 1), (1, 0, 1), (0, 1, 1)) == p
    line, = p.intersection(Plane((0, 0, 0), (1, 0, 0)))
    assert line == Line((0, 0, 1), (0, 1, 1))
    ball = Sphere((0, 0, 0), 2)
    cut, = ball.intersection(p)
    assert cut.contains((sqrt(3), 0, 1))
    close(cut.radius, sqrt(3))
    crossings(ball.intersection(Line((0, 0, 0), (0, 0, 1))), [Vector(0, 0, 2), Vector(0, 0, -2)])
    close(ball.volume(), 32 * pi() / 3)
    assert Sphere.through((2, 0, 0), (0, 2, 0), (0, 0, 2), (0, 0, -2)) == ball
    assert ball.tangent_plane((0, 0, 2)) == Plane((0, 0, 2), (0, 0, 1))
    both, = ball.intersection(Sphere((2, 0, 0), 2))
    close(both.radius, sqrt(3))


def test_conics():
    e = Conic.ellipse((1, 2), 5, 3, Num("0.3"))
    assert e.describe() == "ellipse"
    close(e.semi_axes(), [5, 3], 40)
    close(e.eccentricity(), Num(4) / 5, 40)
    close(e.area(), 15 * pi(), 40)
    f, g = e.foci()
    rng = random.Random(2)
    for _ in range(5):                                               # the sum of the distances to the foci is 2a
        t = Num(rng.randint(0, 600)) / 100
        x, y, c, s = 5 * cos(t), 3 * sin(t), cos(Num("0.3")), sin(Num("0.3"))
        p = Vector(1 + c * x - s * y, 2 + s * x + c * y)
        assert e.contains(p)
        close(abs(p - f) + abs(p - g), 10, 40)
        assert len(e.intersection(e.polar(p))) == 1                  # the polar of a point on it touches it
    h = Conic.hyperbola((0, 0), 3, 4)
    close(h.eccentricity(), Num(5) / 3, 40)
    crossings(h.foci(), [Vector(5, 0), Vector(-5, 0)])
    assert sorted(line.slope() for line in h.asymptotes())[1] > 0
    p = Conic.parabola((0, 0), (0, 1))
    assert p.describe() == "parabola" and p.contains((2, 1)) and p.contains((4, 4))
    assert p.directrices()[0] == Line((0, -1), (1, -1))
    assert Conic(lambda x, y: x**2 + y**2 - 4).describe() == "circle"
    assert Conic(lambda x, y: (x - y) * (x + y - 1)).describe() == "two crossing lines"
    assert Conic(lambda x, y: x**2 + y**2 + 1).describe() == "nothing"


def test_conic_through_five_points():
    five = [Vector(3, 0), Vector(-3, 0), Vector(0, 2), Vector(0, -2), Vector(Num(9) / 5, Num(8) / 5)]
    c = Conic.through(*five)
    close(c.semi_axes(), [3, 2], 40)
    assert all(c.contains(p) for p in five)
    for line in c.tangents((5, 5)):
        assert line.contains((5, 5)) and len(c.intersection(line)) == 1
    pole = c.pole(c.polar((5, 5)))
    close(pole, [5, 5], 40)


def test_where_conics_meet():
    e, h = Conic.ellipse((0, 0), 2, 1), Conic(lambda x, y: x * y - Num(1) / 2)
    for p in e.intersection(h):
        assert e.contains(p) and h.contains(p)
    assert len(e.intersection(h)) == 4
    crossings(Conic.ellipse((0, 0), 2, 1).intersection(Conic.ellipse((0, 0), 1, 2)),
              [Vector(x * 2 / sqrt(5), y * 2 / sqrt(5)) for x in (1, -1) for y in (1, -1)])
    assert e.intersection(Conic.ellipse((9, 0), 2, 1)) == []


def test_quadrics():
    for f, name in [(lambda x, y, z: x**2 + 2 * y**2 + 3 * z**2 - 6, "ellipsoid"),
                    (lambda x, y, z: x**2 + y**2 - z**2 - 1, "hyperboloid of one sheet"),
                    (lambda x, y, z: x**2 + y**2 - z**2 + 1, "hyperboloid of two sheets"),
                    (lambda x, y, z: x**2 - y**2 - z, "hyperbolic paraboloid")]:
        assert Quadric(f).describe() == name, Quadric(f).describe()
    q = Quadric(lambda x, y, z: x**2 + 2 * y**2 + 3 * z**2 - 6)
    close(sorted(q.semi_axes()), [sqrt(2), sqrt(3), sqrt(6)], 40)
    assert q.tangent_plane((1, 1, 1)) == Plane((1, 1, 1), (1, 2, 3))
    close(det(q.matrix()), -36)


if __name__ == "__main__":
    run(globals())
