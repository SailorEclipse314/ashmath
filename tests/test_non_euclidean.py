"""Tests for ashmath.geometry: the hyperbolic plane, spheres and the elliptic plane.

Run with: python tests/test_non_euclidean.py [--python] [names of tests]"""

from checks import close, raises, run

from ashmath import acosh, atan, cos, cosh, exp, HyperbolicPlane, ln, Num, pi, sin, sinh, SphericalPlane, tanh, Vector

MODELS = ("disk", "half", "klein", "hyperboloid")
POINTS = [(Num("0.1"), Num("0.2")), (Num("-0.5"), Num("0.3")), (Num("0.4"), Num("-0.6"))]       # in the disk


def test_distances():
    close(HyperbolicPlane("half").distance((0, 1), (0, 5)), ln(5))
    close(HyperbolicPlane().distance((0, 0), (Num(1) / 2, 0)), ln(3))
    disk = HyperbolicPlane()
    for model in MODELS:                             # all models agree
        plane = HyperbolicPlane(model)
        p, q, r = [disk.convert(p, model) for p in POINTS]
        close(plane.distance(p, q), disk.distance(*POINTS[:2]), 40)
        close(plane.angle(p, q, r), disk.angle(*POINTS), 40)
        close(plane.triangle(p, q, r).area(), disk.triangle(*POINTS).area(), 40)
    close(HyperbolicPlane(radius=3).distance((0, 0), (Num(1) / 2, 0)), 3 * ln(3))
    ball = SphericalPlane(2)
    close(ball.distance((2, 0, 0), (0, 2, 0)), pi())
    close(SphericalPlane().distance((1, 0, 0), (-1, 0, 0)), pi())
    close(SphericalPlane(elliptic=True).distance((1, 0, 0), (-1, 0, 0)), 0)
    raises(ValueError, disk.distance, (0, 0), (1, 1))
    raises(ValueError, HyperbolicPlane, "flat")


def test_triangles():
    """The angles, the area and the laws of cosines."""
    disk = HyperbolicPlane()
    for plane, points, sign in ((disk, POINTS, -1), (SphericalPlane(), [(1, 0, 0), (0, 1, 0), (1, 1, 5)], 1)):
        if sign > 0:
            points = [Vector(p).unit() for p in points]
        t = plane.triangle(*points)
        angles, (c, a, b) = t.angles(), [plane.distance(points[i], points[(i + 1) % 3]) for i in range(3)]
        close(t.area(), sign * (sum(angles, Num(0)) - pi()), 40)
        if sign > 0:
            close(cos(c), cos(a) * cos(b) + sin(a) * sin(b) * cos(angles[2]), 40)
        else:
            close(cosh(c), cosh(a) * cosh(b) - sinh(a) * sinh(b) * cos(angles[2]), 40)
    t = disk.triangle_from_angles(pi() / 2, pi() / 3, pi() / 7)
    close(sorted(t.angles()), [pi() / 7, pi() / 3, pi() / 2], 40)
    close(t.area(), pi() / 42, 40)
    s = disk.triangle_from_sides(1, 2, Num("2.5"))
    close(sorted(s.side_lengths()), [1, 2, Num("2.5")], 40)
    close(SphericalPlane().triangle_from_angles(*[pi() / 2] * 3).area(), pi() / 2, 40)
    raises(ValueError, disk.triangle_from_angles, pi() / 2, pi() / 2, pi() / 3)
    raises(ValueError, SphericalPlane().triangle_from_angles, pi() / 3, pi() / 3, pi() / 3)


def test_lines_and_parallels():
    for model in MODELS[:3]:
        plane = HyperbolicPlane(model)
        p, q, r = [HyperbolicPlane().convert(p, model) for p in POINTS]
        line = plane.line(p, q)
        far = line.distance(r)
        foot = line.closest(r)
        assert line.contains(foot) and line.contains(plane.midpoint(p, q))
        close(plane.distance(foot, r), far, 40)
        close(plane.distance(line.reflect(r), r), 2 * far, 40)
        up = line.perpendicular(r)
        assert up.is_perpendicular(line)
        close(up.angle(line), pi() / 2, 40)
        close(plane.angle_of_parallelism(far), 2 * atan(exp(-far)), 40)
        both = plane.parallels(line, r)
        assert len(both) == 2
        for other in both:                           # the angle of parallelism
            assert other.contains(r) and other.intersection(line) == [] and other.is_parallel(line)
            close(other.angle(up), plane.angle_of_parallelism(far), 20)
    ball = SphericalPlane()
    one, two = ball.line((1, 0, 0), (0, 1, 0)), ball.line((1, 0, 0), (0, 0, 1))
    assert plane.line(p, q) == plane.line(q, p) != plane.line(p, r)
    assert plane.triangle(p, q, r) == plane.triangle(q, p, r) and plane.segment(p, q) == plane.segment(q, p)
    assert not one.is_parallel(two)                  # on a sphere all lines meet
    close(one.angle(two), pi() / 2)


def test_circles():
    disk, ball = HyperbolicPlane(), SphericalPlane()
    c = disk.circle((Num("0.3"), 0), 2)
    close(c.circumference(), 2 * pi() * sinh(2), 40)
    close(c.area(), 2 * pi() * (cosh(2) - 1), 40)
    s = ball.circle((0, 0, 1), 1)
    close(s.circumference(), 2 * pi() * sin(1), 40)
    close(s.area(), 2 * pi() * (1 - cos(1)), 40)
    assert c.encloses((Num("0.3"), 0)) and c.contains((tanh(1), 0)) is (disk.distance((Num("0.3"), 0), (tanh(1), 0)) == 2)


def test_motions():
    for plane, points in ((HyperbolicPlane(), POINTS), (HyperbolicPlane("half"), [(1, 2), (3, 1), (-1, 1)]),
                          (SphericalPlane(), [(1, 0, 0), (0, 1, 0), (0, 0, 1)])):
        a, b, c = points
        for motion in (plane.translation(a, b), plane.rotation(a, 1), plane.reflection(plane.line(a, b))):
            close(plane.distance(motion(a), motion(c)), plane.distance(a, c), 40)
            close(motion.inverse()(motion(c)), c, 40)
        close(plane.translation(a, b)(a), b, 40)
        close(plane.rotation(a, 1)(a), a, 40)
        close(plane.angle(b, a, plane.rotation(a, 1)(b)), 1, 40)
        assert plane.reflection(plane.line(a, b)).is_reflection() and not plane.rotation(a, 1).is_reflection()


def test_tilings():
    ball = SphericalPlane()
    for p, q, count in ((3, 3, 4), (4, 3, 6), (3, 4, 8), (5, 3, 12), (3, 5, 20)):       # the Platonic solids
        tiles = ball.tiling(p, q)
        assert len(tiles) == count
        close(sum((t.area() for t in tiles), Num(0)), 4 * pi(), 35)
    tiles = HyperbolicPlane().tiling(7, 3, 30)
    assert len(tiles) == 30
    for t in tiles[:3] + tiles[-2:]:
        close(t.angles(), [2 * pi() / 3] * 7, 30)
    one, two = ball.triangle_tiling(2, 3, 5)
    assert len(one) == len(two) == 60
    raises(ValueError, HyperbolicPlane().tiling, 4, 4)
    raises(ValueError, HyperbolicPlane().tiling, 3, 5)
    raises(ValueError, ball.tiling, 7, 3)


def test_places_on_a_sphere():
    earth = SphericalPlane(6371)
    p = earth.at(30, 60, degrees=True)
    close(earth.latitude_longitude(p, degrees=True), [30, 60], 40)
    close(earth.distance(p, earth.antipode(p)), 6371 * pi(), 40)
    close(earth.distance(earth.at(0, 0), earth.at(0, 1)), 6371, 40)


def test_convert():
    disk = HyperbolicPlane()
    for model in MODELS:
        for p in POINTS:
            close(HyperbolicPlane(model).convert(disk.convert(p, model), "disk"), p, 45)
    close(disk.convert((0, 0), "half"), [0, 1])
    close(disk.convert((Num(1) / 2, 0), "klein"), [Num(4) / 5, 0])
    close(acosh(disk.convert((Num(1) / 2, 0), "hyperboloid")[2]), ln(3), 45)


if __name__ == "__main__":
    run(globals())
