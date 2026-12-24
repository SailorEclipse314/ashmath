"""Tests for ashmath.geometry: affine and projective geometry.

Run with: python tests/test_affine_projective.py [--python] [names of tests]"""

import random

from checks import close, raises, run

from ashmath import (affine_combination, AffineMap, AffineSubspace, barycentric, Circle, Conic, convex_hull, cross_ratio,
                     desargues, harmonic_conjugate, Line, Num, pascal_line, pi, Polygon, ProjectiveLine, ProjectiveMap,
                     ProjectivePlane, ProjectivePoint, Segment, sqrt, Triangle, Vector)


def places(rng, count, dimensions=2):
    return [Vector([Num(rng.randint(-50, 50)) / 7 for _ in range(dimensions)]) for _ in range(count)]


# ---- affine ----

def test_affine_maps():
    rng = random.Random(3)
    f = AffineMap([[1, 2], [3, 4]], (5, 6))
    g = AffineMap.rotation(pi() / 3, (1, 2))
    for p in places(rng, 4):
        close((f @ g)(p), f(g(p)), 40)
        close(f.inverse()(f(p)), p, 40)
    close(g((1, 2)), [1, 2])
    a, b, c = places(rng, 3)
    close(f(affine_combination([a, b, c], [2, -3, 2])), affine_combination([f(a), f(b), f(c)], [2, -3, 2]), 40)
    corners = [(0, 0), (1, 0), (0, 1)]
    h = AffineMap.from_points(corners, [a, b, c])
    for p, q in zip(corners, (a, b, c)):
        close(h(p), q, 40)
    assert g.is_isometry() and not f.is_isometry()
    assert AffineMap.scaling(2, 2).is_similarity() and not AffineMap.scaling(2, 3).is_similarity()
    close(AffineMap.reflection(Line((0, 0), (1, 1)))((3, 1)), [1, 3])
    close(f.det(), -2)
    raises(ValueError, affine_combination, [a, b], [1, -1])
    raises((ValueError, ZeroDivisionError), AffineMap([[1, 1], [1, 1]]).inverse)


def test_affine_images():
    f = AffineMap([[2, 1], [0, 1]], (1, 0))
    t = Triangle((0, 0), (2, 0), (0, 2))
    close(f(t).area(), 2 * t.area())
    assert f(Line((0, 0), (1, 1))) == Line(f((0, 0)), f((1, 1)))
    assert f(Segment((0, 0), (1, 1))) == Segment(f((0, 0)), f((1, 1)))
    image = f(Circle((0, 0), 1))
    assert image.describe() == "ellipse" and image.contains(f((0, 1)))
    close(image.area(), 2 * pi(), 40)


def test_affine_subspaces():
    p = AffineSubspace.through((1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert p.dimension == 2 and p.contains((Num(1) / 3, Num(1) / 3, Num(1) / 3)) and not p.contains((1, 1, 1))
    close(p.distance((0, 0, 0)), 1 / sqrt(3))
    q = AffineSubspace.through((0, 0, 0), (1, 1, 1))
    assert p.intersection(q).dimension == 0
    close(p.intersection(q).point, [Num(1) / 3] * 3)
    assert p.span(q).dimension == 3
    # two planes in four dimensions can share only a point
    one, two = AffineSubspace((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)), AffineSubspace((1, 2, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    close(one.intersection(two).point, [1, 2, 0, 0])


def test_barycentric_and_hull():
    corners = [(0, 0), (4, 0), (0, 4)]
    weights = barycentric((1, 1), corners)
    close(weights, [Num(1) / 2, Num(1) / 4, Num(1) / 4])
    close(affine_combination(corners, weights), [1, 1])
    hull = convex_hull([(0, 0), (2, 0), (1, 1), (2, 2), (0, 2), (1, 0)])
    assert isinstance(hull, Polygon) and len(hull.points) == 4
    close(hull.area(), 4)
    rng = random.Random(4)
    points = places(rng, 30)
    hull = convex_hull(points)
    assert hull.is_convex() and all(hull.contains(p) or hull.encloses(p) for p in points)


# ---- projective ----

def test_projective_points_and_lines():
    a, b = ProjectiveLine.of(Line((0, 0), (1, 1))), ProjectiveLine.of(Line((0, 1), (1, 2)))
    end = a.meet(b)                                              # parallel lines meet at infinity
    assert end.is_infinite() and end == ProjectivePoint(1, 1, 0) and end == ProjectivePoint(-3, -3, 0)
    close(ProjectivePoint(2, 4, 2).affine(), [1, 2])
    assert ProjectivePoint(0, 0, 1).join(ProjectivePoint(1, 1, 1)) == a
    assert ProjectivePoint(1, 0, 0).join(ProjectivePoint(0, 1, 0)).is_infinite()
    raises(ValueError, ProjectivePoint, 0, 0, 0)


def test_cross_ratio():
    close(cross_ratio(*[(k, 0) for k in (0, 1, 2, 3)]), cross_ratio(*[(k, 5) for k in (0, 1, 2, 3)]))
    rng = random.Random(5)
    f = ProjectiveMap([[1, 2, 0], [0, 1, 1], [1, 0, 3]])
    a, b = places(rng, 2)
    four = [ProjectivePoint.at(a + k * (b - a)) for k in (0, 1, 3, 7)]
    close(cross_ratio(*map(f, four)), cross_ratio(*four), 40)
    d = harmonic_conjugate(*four[:3])
    close(cross_ratio(*four[:3], d), -1, 40)


def test_projective_maps():
    rng = random.Random(6)
    before, after = [(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 0), (5, 1), (4, 4), (1, 3)]
    f = ProjectiveMap.from_points(before, after)
    for p, q in zip(before, after):
        assert f(ProjectivePoint.at(p)) == ProjectivePoint.at(q)
        assert f.inverse()(ProjectivePoint.at(q)) == ProjectivePoint.at(p)
    p, q = [ProjectivePoint.at(v) for v in places(rng, 2)]
    assert f(p.join(q)) == f(p).join(f(q))
    assert ProjectiveMap.of(AffineMap([[1, 2], [3, 4]], (5, 6))).is_affine() and not f.is_affine()
    raises(ValueError, ProjectiveMap.from_points, [(0, 0), (1, 0), (2, 0), (0, 1)], after)


def test_pascal_and_desargues():
    c = Conic.ellipse((0, 0), 3, 2)
    points = [p for k in (0, 1, -2) for p in c.intersection(Line((k, 0), (k + 1, 3)))]
    line = pascal_line(*points)
    a, b, c_, d, e, f = [ProjectivePoint.at(p) for p in points]
    for one, two in [((a, b), (d, e)), ((b, c_), (e, f)), ((c_, d), (f, a))]:
        assert line.contains(one[0].join(one[1]).meet(two[0].join(two[1])))
    center, corners = Vector(0, 0), [Vector(1, 0), Vector(0, 1), Vector(-1, -2)]
    pairs = [Triangle(*corners), Triangle(*[center + k * p for k, p in zip((2, 3, 5), corners)])]
    point, axis = desargues(*pairs)
    assert point == ProjectivePoint(0, 0, 1)
    for i, j in ((0, 1), (1, 2), (0, 2)):
        sides = [ProjectivePoint.at(t.points[i]).join(ProjectivePoint.at(t.points[j])) for t in pairs]
        assert axis.contains(sides[0].meet(sides[1]))


def test_finite_projective_planes():
    for q in (2, 3, 4, 5):
        plane = ProjectivePlane(q)
        n = q * q + q + 1
        assert len(plane.points) == len(plane.lines) == n
        m = plane.incidence_matrix()
        for i in range(n):                           # any two lines share exactly one point
            assert sum(m[i]) == q + 1
            for j in range(i):
                assert sum(x * y for x, y in zip(m[i], m[j])) == 1
    raises(ValueError, ProjectivePlane, 6)


if __name__ == "__main__":
    run(globals())
