"""Tests for Plot.draw: the objects of geometry in a plot. It needs the C++ core.

Run with: python tests/test_plotting_geometry.py [names of tests]"""

import os
import re
import shutil
import tempfile
from array import array
from math import cos, hypot, isclose, log, pi
from random import Random

from checks import raises, run
from test_plotting import drawn, FLAT, open_pages, SPACE

from ashmath import (AffineMap, AffineSubspace, busy_beaver, Circle, Conic, cosh, DirectedGraph, FiniteAutomaton, FiniteMetricSpace,
                     Grammar, Graph, HyperbolicPlane, Hydra, inf, Line, LinearSequent, ln, MetricBall, MultitapeTuringMachine, NondeterministicTuringMachine,
                     Num, OracleTuringMachine, ParaconsistentLogic, Plane, Plot, Polygon, Poset, ProbabilisticTuringMachine,
                     ProjectiveLine, ProjectiveMap, ProjectivePlane, ProjectivePoint, PushdownAutomaton, Quadric, QuantumTuringMachine, Ray, Segment,
                     sinh, Sphere, SphericalPlane, sqrt, Triangle, TuringMachine, Vector)
from ashmath.plotting.layers import _Bytes
from ashmath.plotting.tapes import _Run


def on(layer, view=FLAT):
    """The places on its lines."""
    return [p for p in drawn(layer, view) if p is not None]


def about(layer, view=FLAT):
    return layer.points(view, _Bytes())


def marks(layer, view=FLAT):
    """Its dots."""
    part = about(layer, view)
    return [tuple(v / s + c for v, s, c in zip(p, part["scale"], part["center"])) for p in part.get("marks", [])]


def near(p, q, tiny=1e-4):
    return all(isclose(a, float(b), abs_tol=tiny) for a, b in zip(p, q))


def test_flat_objects():
    p = Plot()
    assert all(isclose(hypot(x - 1, y - 2), 3, abs_tol=1e-4) for x, y in on(p.draw(Circle((1, 2), 3))))
    line = on(p.draw(Line((0, 0), (1, 1))))
    assert all(isclose(x, y, abs_tol=1e-4) for x, y in line)
    assert min(x for x, _ in line) < -6 and max(x for x, _ in line) > 6           # out of the view on both sides
    ray = p.draw(Ray((1, 0), (2, 0)))
    assert near(min(on(ray)), (1, 0)) and max(on(ray))[0] > 10 and near(marks(ray)[0], (1, 0))
    part = p.draw(Segment((1, 0), (2, 0)))
    assert near(min(on(part)), (1, 0)) and near(max(on(part)), (2, 0)) and len(marks(part)) == 2
    corners = [(0, 0), (4, 0), (1, 3)]
    assert all(any(near(p, q) for q in corners) for p in on(p.draw(Triangle(*corners))))
    assert "fill" in about(p.layers[-1]) and p.layers[-1].kind == "shape"
    for conic in (Conic.ellipse((0, 0), 4, 2, 1), Conic.hyperbola((0, 1), 1, 2), Conic.parabola((0, 0), (1, 1)),
                  Conic(lambda x, y: (x - y) * (x + y - 1))):
        points = on(p.draw(conic))
        assert len(points) >= 4
        for x, y in points:
            if abs(x) < 10 and abs(y) < 6:
                a, b, c, d, e, f = map(float, conic.numbers)
                assert abs(a*x*x + b*x*y + c*y*y + d*x + e*y + f) < 1e-3 * max(
                    1, abs(a) * x * x, abs(c) * y * y)
    dots = p.draw([(1, 2), Vector(3, 4)])
    assert dots.kind == "points" and near(on(dots)[1], (3, 4))
    two = p.draw(Circle((0, 0), 1), Line((0, 0), (1, 1)), color="red")
    assert [layer.kind for layer in two] == ["shape", "shape"]


def test_in_space():
    p = Plot(3)
    points, corners = drawn(p.draw(Sphere((1, 0, 0), 2)), SPACE)
    assert all(isclose(hypot(x - 1, y, z), 2, abs_tol=1e-4) for (x, y, z), _ in points) and len(corners) > 500
    points, _ = drawn(p.draw(Plane((0, 0, 1), (1, 1, 1))), SPACE)
    assert all(isclose(sum(q), 1, abs_tol=1e-4) for q, _ in points)
    assert all(isclose(x + y + z, 1, abs_tol=1e-4)
               for x, y, z in on(p.draw(Line((1, 0, 0), (0, 1, 0))), SPACE))
    circle, = Sphere((0, 0, 0), 2).intersection(Plane((0, 0, 1), (0, 0, 1)))
    assert all(isclose(z, 1, abs_tol=1e-4) for _, _, z in on(p.draw(circle), SPACE))
    # a corner that points in, so that a fan of triangles from the first corner would be wrong
    points, corners = drawn(p.draw(Polygon((2, 1, 0), (4, 4, 0), (0, 4, 0), (0, 0, 0), (4, 0, 0))), SPACE)
    areas = []
    for i, j, k in corners:
        (ax, ay, _), (bx, by, _), (cx, cy, _) = [points[n][0] for n in (i, j, k)]
        areas.append(((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2)
    assert isclose(sum(map(abs, areas)), 12, abs_tol=1e-3) and isclose(abs(sum(areas)), 12, abs_tol=1e-3), areas
    assert p.draw(Quadric(lambda x, y, z: x**2 + y**2 - z**2 - 1)).kind == "equation"
    assert p.draw(AffineMap([[1, 0, 0], [0, 2, 0], [0, 0, 3]])).kind == "surface"


def test_affine_and_projective():
    p = Plot()
    points = on(p.draw(AffineMap([[1, 1], [0, 1]], (1, 0))))
    assert any(near(q, (11, 5)) for q in points) and any(near(q, (-9, -5)) for q in points)          # the corners of the grid
    horizon = p.draw(ProjectiveMap([[1, 0, 0], [0, 1, 0], [0, 1, 1]]))            # y goes to y/(1 + y)
    drawn(horizon, FLAT)
    assert on(p.draw(AffineSubspace.through((0, 0), (1, 1))))
    assert near(marks(p.draw([ProjectivePoint(2, 4, 2), Circle((0, 0), 1)]))[0], (1, 2))
    assert on(p.draw(ProjectiveLine(1, 1, 1)))
    fano = about(p.draw(ProjectivePlane(2)))
    assert len(fano["marks"]) == 7 and len(fano["words"]) == 7
    q = Plot(3)
    assert all(near((x, 2 * x, 3 * x), (x, y, z)) for x, y, z in on(q.draw(ProjectivePoint(1, 2, 3)), SPACE))
    points, _ = drawn(q.draw(ProjectiveLine(1, 2, 3)), SPACE)
    assert all(abs(x + 2 * y + 3 * z) < 1e-3 for (x, y, z), _ in points)


def test_hyperbolic():
    disk, half = HyperbolicPlane(), HyperbolicPlane("half")
    p = Plot()
    assert all(isclose(hypot(*q), 1, abs_tol=1e-4) for q in on(p.draw(disk)))
    line = half.line((-1, 1), (1, 1))                                             # a half circle around 0
    points = on(p.draw(line))
    assert all(isclose(hypot(*q), 2**0.5, abs_tol=1e-4) for q in points)
    assert all(any(near(q, (x, 0)) for q in points) for x in (-2**0.5, 2**0.5))       # up to the edge
    assert all(abs(x - 3) < 1e-4 for x, _ in on(p.draw(half.line((3, 1), (3, 2)))))
    center = disk.circle((Num("0.3"), 0), 1)
    for x, y in on(p.draw(center))[::20]:
        assert isclose(float(disk.distance((Num("0.3"), 0), (x, y))), 1, abs_tol=1e-3)
    tiles = p.draw(disk.tiling(7, 3, 30))
    assert "30 hyperbolic polygons" in str(tiles) and all(hypot(*q) < 1 for q in on(tiles))
    q = Plot(3)
    sheet = HyperbolicPlane("hyperboloid")
    points, _ = drawn(q.draw(sheet), SPACE)
    assert all(isclose(z * z - x * x - y * y, 1, abs_tol=1e-3) for (x, y, z), _ in points)
    assert q.draw(sheet.line((0, 0, 1), (sinh(1), 0, cosh(1)))).kind == "curve"
    raises(ValueError, q.draw, disk)
    raises(ValueError, p.draw, sheet)


def test_spheres():
    p, ball = Plot(3), SphericalPlane(2)
    assert all(isclose(hypot(*q), 2, abs_tol=0.01) for q in on(p.draw(ball.line((2, 0, 0), (0, 2, 0))), SPACE))
    points, _ = drawn(p.draw(ball.triangle((2, 0, 0), (0, 2, 0), (0, 0, 2))), SPACE)
    assert all(isclose(hypot(*q), 2, abs_tol=0.01) and min(q) > -1e-3 for q, _ in points)
    one, two = p.draw(*ball.triangle_tiling(2, 3, 5))
    assert one.kind == two.kind == "surface"
    cap = on(p.draw(ball.circle((0, 0, 2), pi / 3)), SPACE)                        # 1/6 of the way around
    assert all(isclose(z, 2 * cos(pi / 6), abs_tol=0.01) for _, _, z in cap)


def test_metric():
    p = Plot()
    for power, inside, outside in ((1, (0.45, 0.45), (0.6, 0.6)), (inf, (0.95, 0.95), (1.1, 0))):
        ball = p.draw(MetricBall((0, 0), 1, power))
        assert ball.kind == "region" and MetricBall((0, 0), 1, power).contains(inside)
        assert not MetricBall((0, 0), 1, power).contains(outside)
        about(ball)
        reach = [max(map(abs, side)) for side in ball.some_points(FLAT["ranges"], FLAT.get("axes") or _ordinary())]
        assert all(1 <= r <= 1.5 for r in reach)
    tree = FiniteMetricSpace.from_graph([("a", "b"), ("b", "c"), ("b", "d", 2), ("d", "e"), ("d", "f")])
    part = about(p.draw(tree))
    assert [w[2] for w in part["words"]] == list("abcdef") and len(part["marks"]) == 6
    places = marks(p.layers[-1])
    assert all(not near(a, b, 0.3) for i, a in enumerate(places) for b in places[:i])          # no two in one place
    placed = FiniteMetricSpace([(0, 0), (3, 0), (0, 4)])                          # points that have places stay there
    layer = p.draw(placed)
    assert near(marks(layer)[2], (0, 4)) and "words" not in about(layer)


def _ordinary():
    from ashmath.plotting.axes import ORDINARY
    return ORDINARY


def test_live():
    p = Plot()
    A, B, C = p.point("A", (0, 0)), p.point("B", (4, 0)), p.point("C", (0, 3))
    r = p.slider("r", 1, 0, 5)
    circle = p.draw(lambda A, B, C: Triangle(A, B, C).circumcircle())
    ball = p.draw(lambda A, r: MetricBall(A, r, 1))
    round_ = p.draw(lambda A, r: Circle(A, r))
    assert all(isclose(hypot(x - 2, y - 1.5), 2.5, abs_tol=1e-4) for x, y in on(circle))
    C.value = 4, 3
    B.value = 0, 3
    A.value = 8, 0
    x, y = map(float, Triangle((8, 0), (0, 3), (4, 3)).circumcenter())
    size = hypot(x - 4, y - 3)
    assert all(isclose(hypot(a - x, b - y), size, abs_tol=1e-3) for a, b in on(circle))
    r.value = 2
    assert all(isclose(hypot(x - 8, y), 2, abs_tol=1e-4) for x, y in on(round_))
    about(ball)
    C.value = 4, Num("1.5")                                                      # all on one line: nothing to draw
    assert on(circle) == []
    r.value = 0
    assert on(round_) == []
    about(ball)
    r.value, C.value = 1, (4, 3)
    assert on(circle) and on(round_)
    raises(ValueError, p.draw, lambda Q: Circle(Q, 1))
    raises(TypeError, p.draw, lambda A: Circle(A, B.x))
    raises(TypeError, Circle, A, 1)


def test_mistakes_and_view():
    p = Plot()
    count = len(p.layers)
    raises(ValueError, p.draw)
    raises(TypeError, p.draw, 5)
    raises(TypeError, p.draw, "circle")
    raises(ValueError, p.draw, [])
    raises(ValueError, p.draw, Circle((0, 0), 1), Sphere((0, 0, 0), 1))           # nothing is added
    raises(TypeError, p.draw, Circle((0, 0), 1), wdth=3)
    raises(ValueError, p.draw, [MetricBall((0, 0), 1), MetricBall((1, 1), 1)])
    raises(ValueError, Plot(3).draw, [Sphere((0, 0, 0), 1), Line((0, 0, 0), (1, 1, 1))])
    assert len(p.layers) == count
    p.draw(Circle((3, 4), 1))
    (x, y), equal = p._start()
    assert x[0] <= 2 and x[1] >= 4 and (y is None or y[0] <= 3 and y[1] >= 5) and equal
    assert Plot(x=(0, 1), y=(0, 9)).draw(Circle((3, 4), 1)).plot._start()[1]       # round, also in this view
    # on an axis with another scale, straight lines bend
    logs = Plot(x=(1, 100), y=(1, 100))
    logs.scale(y=ln)
    view = {"ranges": [(1.0, 10.0), (0.0, 3.0)], "size": [1000, 600], "rough": False, "axes": logs._axes_now()}
    points = [q for q in on(logs.draw(Line((0, 0), (1, 1))), view) if 1 < q[0] < 10]
    assert len(points) > 5 and all(isclose(y, log(x), abs_tol=1e-3) for x, y in points)


def step(A):
    return Circle(A, 2)


def test_machines_and_trees():
    p = Plot()
    a = FiniteAutomaton({("odd", "a"): "even", ("even", "a"): "odd", ("even", "b"): "even"}, "even", "even")
    words = [word[2] for word in about(p.draw(a), FLAT)["words"]]
    assert sorted(words) == ["a", "a", "b", "even", "odd"]
    trees = about(p.draw(Hydra("((()))").play()), FLAT)
    assert [word[2] for word in trees["words"]] == [str(h.ordinal()) for h in Hydra("((()))").play()]
    assert [word[2] for word in about(p.draw(Grammar("S -> a S | b").parse("ab")), FLAT)["words"]] == ["S", "a", "S", "b"]
    for thing in (a, busy_beaver(2), Hydra("(())")):
        raises(ValueError, Plot(3).draw, thing)


def test_tapes():
    """The cells and the head of Plot.tape against the history of the machine."""
    add = [("right", "0", "0", "R", "right"), ("right", "1", "1", "R", "right"), ("right", "_", "_", "L", "carry"),
           ("carry", "1", "0", "L", "carry"), ("carry", "0", "1", "N", "done"), ("carry", "_", "1", "N", "done")]
    add = TuringMachine(add, accept="done")

    def shown(layer, view):
        """({(x, y): sign}, the rows as (x, y, state, step)), without blank cells."""
        out = _Bytes()
        part = layer.points(view, out)
        numbers = array("f")
        start, long = part["cells"]
        numbers.frombytes(b"".join(out.pieces)[start:start + long])
        (sx, sy), (cx, cy) = part["scale"], part["center"]
        cells = {}
        for a, b, y, sign in zip(*[iter(numbers)] * 4):
            for x in range(round(a / sx + cx + 0.5), round(b / sx + cx + 0.5)):
                cells[x, round(y / sy + cy)] = layer.signs[int(sign)]
        return cells, [(round(x / sx + cx), round(y / sy + cy), *more) for x, y, *more in part["rows"]], part

    view = {"ranges": [(-30, 30), (-30, 5)], "size": [1000, 600], "rough": False}
    for machine, word, steps in ((add, "1011", 50), (add, "", 50), (busy_beaver(3), "", 50), (busy_beaver(2, 3), "", 20)):
        history = machine.history(word, steps)
        p = Plot()
        cells, rows, part = shown(p.tape(machine, word, steps), view)
        assert not p._settings["grid"] and not p._settings["x_axis"]
        low = rows[0][0] - history[0][1]
        assert cells == {(low + k, -n): c for n, (_, _, row) in enumerate(history) for k, c in enumerate(row) if c != machine.blank}
        assert rows == [(low + head, -n, state, n) for n, (state, head, _) in enumerate(history)]
        assert ("halts" in part["end"]) == machine.run(word, steps).halted
        p = machine.animate(word, steps)
        step = p.sliders["step"]
        assert step.high == len(history) - 1
        for n, (state, head, row) in enumerate(history):         # wherever the tape is, the head sees the same around it
            step.value = n
            cells, ((x, y, name, k),), part = shown(p.layers[0], view)
            assert (y, name, k) == (0, state, n)
            assert all(cells.get((x + d, 0), machine.blank) == (row[head + d] if 0 <= head + d < len(row) else machine.blank)
                       for d in range(-4, 5) if abs(x + d) <= 4)
            assert [s[2] for s in part["one"]["states"] if s[3]] == [state]
            rule = machine.rules.get((state, row[head]))
            assert sum(edge[4] for edge in part["one"]["edges"]) == (rule is not None)
            assert part["one"]["text"][1].startswith("Halted" if rule is None else "In ")
    assert part["one"]["text"][0] == "Step 20"
    # rows of less than a pixel are left out, and so is what can't be seen
    long = Plot().tape(busy_beaver(5), steps=2000)
    assert len(shown(long, dict(view, ranges=[(-100, 100), (-2000, 0)]))[1]) <= 1100 and long.uneven
    assert len(shown(long, dict(view, ranges=[(-100, 100), (-1010, -1000)]))[1]) < 25
    one = Plot(grid=True)
    one.function(cosh)
    one.tape(add, "1", at=0, states=False)
    assert one._settings["grid"] and "states" not in shown(one.layers[1], view)[2]["one"]
    raises(TypeError, Plot().tape, "1RB1LB_1LA1RZ")
    raises(ValueError, Plot(3).tape, add)
    raises(ValueError, Plot().tape, add, steps=-1)
    raises(ValueError, Plot().tape, add, at=-1)


def test_tapes_without_a_limit():
    def look(layer, x, y):
        out = _Bytes()
        part = layer.points({"ranges": [x, y], "size": [1000, 600], "rough": False}, out)
        numbers = array("f")
        numbers.frombytes(b"".join(out.pieces))
        return part, list(zip(*[iter(numbers)] * 4))

    def all_of(layer, x, y):
        """As the page does it: ask again as long as there is more to work out."""
        part, cells = look(layer, x, y)
        while part.get("more"):
            part, cells = look(layer, x, y)
        return part, cells
    five = Plot().tape(busy_beaver(5))
    assert five.run.last is None and five.some_points([None, None], None)[1][1] > -200
    part, _ = all_of(five, (-50, 50), (-3_000_100, -3_000_000))
    steps = [row[3] for row in part["rows"]]
    assert steps[0] <= 3_000_000 and steps[-1] >= 3_000_100 and part["end"] == ""
    # back and forth, and near both ends of the run, it is where a simple run is
    machine, slider = busy_beaver(5), Plot().slider("step", 0, low=0, high=100)
    layer = Plot().tape(machine, at=slider)
    for k in (60_000, 5, 4097, 4096, 4095, 59_999, 0, 33_333):
        run = machine.run(steps=k)
        slider.value = k
        part, cells = all_of(layer, (-10, 10), (-3, 10))
        (_, _, state, step), = part["rows"]
        assert (step, state) == (k, run.state)
        found = {}
        for a, b, _, sign in cells:
            for x in range(round(a / part["scale"][0] + 0.5), round(b / part["scale"][0] + 0.5)):
                found[x] = layer.signs[int(sign)]
        near = {d: run.cells[run.head - run.left + d] for d in range(-9, 10) if 0 <= run.head - run.left + d < len(run.cells)}
        assert found == {d: c for d, c in near.items() if c != "0"}, k
    slider.value = 1e300                                         # no matter how far, it ends where the machine halts
    part, _ = all_of(layer, (-10, 10), (-3, 10))
    assert part["one"]["last"] == 47_176_870 and part["one"]["text"] == ["Step 47176870", "Halted in Z"]
    whole = Plot().tape(machine, steps=50_000_000)
    part, cells = all_of(whole, (-13_000, 1000), (-48_000_000, 0))
    assert part["end"] == "halts after 47176870 steps" and 300 < len(part["rows"]) < 1300 and len(cells) < 1_000_000
    p = machine.animate()
    assert (p.sliders["step"].high, p.sliders["step"].end) == (100, "grow")
    p = busy_beaver(4).animate()
    assert (p.sliders["step"].high, p.sliders["step"].end) == (107, "loop")
    # the slider can go on after the steps it was made for
    p = machine.animate(steps=50)
    step, layer = p.sliders["step"], p.layers[0]
    assert (step.high, step.end) == (50, "loop")
    step.end, step.value = "grow", 1000
    part, _ = all_of(layer, (-10, 10), (-3, 10))
    assert part["one"]["text"][0] == "Step 1000" and part["one"]["last"] is None
    # all of the tape, or more or less of it
    def seen(part):
        (x0, _), (x1, _) = part["area"]
        wide = part["scale"][0] * part["size"][0]
        return round((x1 - x0) / wide), round((part["rows"][0][0] - x0) / wide - 0.5)      # how many cells, and which has the head
    assert seen(part) == (19, 9) and part["size"] == [1, 1]
    for k in (0, 1000, 60_000, 1_000_000):
        step.value, run = k, machine.run(steps=k)
        layer.style(full=True, cells=None)
        part, cells = all_of(layer, (-10, 10), (-3, 10))
        many, head = seen(part)
        assert many >= max(19, len(run.cells)) and many <= max(27, 1.4 * len(run.cells))
        assert (part["area"][1][0] - part["area"][0][0]) / part["scale"][0] <= 19.001 and part["size"][1] >= 0.4
        if k == 1000:
            wide, left = part["scale"][0] * part["size"][0], part["area"][0][0]
            row = {x: layer.signs[int(sign)] for a, b, _, sign in cells for x in range(round((a - left) / wide), round((b - left) / wide))}
            first = head - (run.head - run.left)
            assert row == {first + x: c for x, c in enumerate(run.cells) if c != "0"}
        layer.style(full=False, cells=51)
        assert seen(all_of(layer, (-10, 10), (-3, 10))[0]) == (51, 25)
    layer.style(cells=5)
    part, _ = all_of(layer, (-10, 10), (-3, 10))
    assert seen(part) == (5, 2) and part["size"] == [1, 1]
    for cells in (0, 2.5, "3", 10**6, True):
        raises(ValueError, layer.style, cells=cells)
    p = busy_beaver(4).animate(full=True, cells=9)
    assert p.layers[0]._style["full"] and p.layers[0]._style["cells"] == 9
    # one that never halts, and gets only as far as it is asked to
    right = Plot().tape(TuringMachine({("A", "_"): ("x", "R", "A")}))
    part, _ = all_of(right, (999_990, 1_000_010), (-1_000_010, -999_990))
    assert next(row for row in part["rows"] if row[3] == 1_000_000)[0] == 0 and right.run.last is None
    # many signs and states, against the history
    random = Random(5)
    for _ in range(100):
        signs, states = random.randint(2, 5), random.randint(1, 5)
        machine = TuringMachine([(q, a, random.randrange(signs), random.choice("LRN"), random.randrange(states))
                                 for q in range(states) for a in range(signs) if random.random() < 0.95 or not q + a], 0, blank=0)
        word = [random.randrange(signs) for _ in range(random.randint(0, 6))]
        run, history = _Run(machine, word, 300), machine.history(word, 300)
        assert run.last == len(history) - 1
        for k in random.sample(range(len(history)), min(20, len(history))):
            step, state, head, low, high, reads, halted, _ = run.go(k)
            name, place, cells = history[k]
            assert (step, machine.states[state], run.signs[reads]) == (k, name, cells[place])
            shown = [0] * len(cells)
            for a, b, sign in zip(*[iter(run.cells(head - place, head - place + len(cells) - 1, 1))] * 3):
                for x in range(int(a), int(b) + 1):
                    shown[x - head + place] = run.signs[int(sign)]
            assert tuple(shown) == cells and halted == ((name, cells[place]) not in machine.rules)


def test_saving():
    p = Plot(title="Geometry")
    A = p.point("A", (0, 0))
    disk = HyperbolicPlane()
    p.draw(lambda A: Circle(A, 3), color="red")
    p.draw(step)
    p.draw(lambda A: Circle(A, 4), lambda A: Circle(A, 5),
           lambda A: [Circle(A, k)                                                 # more than one line
                      for k in (6, 7)])
    p.draw(Conic.ellipse((0, 0), Num(1) / 3, 2), Polygon((0, 0), (1, 0), (0, 1)), fill=0.5)
    p.draw([(1, 2), (3, 4)], size=5)
    p.draw(disk, disk.line((0, 0), (Num(1) / 2, 0)), disk.triangle((0, 0), (Num(1) / 2, 0), (0, Num(1) / 2)))
    p.draw(MetricBall((0, 0), 1, inf), ProjectivePlane(3), AffineMap([[1, 2], [3, 4]], (1, 1)))
    p.draw(FiniteMetricSpace.from_graph([("a", "b"), ("b", "c", 2)]), FiniteMetricSpace([(0, 0), (1, 1)], 1), Poset.divisors(12),
           Poset.subsets("ab"))
    p.draw(Graph([("a", "b", 2), ("b", "c", 2.5)], on="abcd"), DirectedGraph([(1, 2, 2), (2, 3), (3, 2), (3, 3), (1, 2)]),
           Graph.hypercube(3).subgraph(["000", "001"]))
    even = FiniteAutomaton({("odd", "a"): "even", ("even", "a"): "odd", ("even", "b"): "even"}, "even", "even")
    stack = PushdownAutomaton([(0, "a", "", 0, "A"), (0, "b", "A", 1, ""), (1, "", "Z", 1, "")], 0)
    p.draw(even, stack, FiniteAutomaton.divisible_by(5, 2), busy_beaver(3),
           Grammar("S -> a S b | ε").parse("aabb"), Hydra("((()))").play())
    h = 1 / sqrt(Num(2))
    p.draw(MultitapeTuringMachine([("A", "0_", "00", "RR", "A")]), OracleTuringMachine([("A", "__", "__", "NN", "ask")], {"1"}, accept="yes"),
           NondeterministicTuringMachine([("A", "0", "0", "R", "A"), ("A", "0", "1", "L", "B")], accept="B"),
           ProbabilisticTuringMachine([("A", "0", "1/3", "0", "R", "A"), ("A", "0", "2/3", "1", "L", "B")]),
           QuantumTuringMachine([("A", "0", h, "0", "R", "A"), ("A", "0", h, "1", "R", "A")]),
           LinearSequent("A * B |- B * A").proof(), ParaconsistentLogic("LP").proof("p and q", "q or r"))
    p.tape(busy_beaver(3), "11", steps=30)
    p.tape(busy_beaver(5))
    A.value = 1, 1
    space = Plot(3)
    ball = SphericalPlane(2)
    space.draw(Sphere((0, 0, 0), 1), Quadric(lambda x, y, z: x * y - z), ball.circle((0, 0, 2), 1), ball)
    space.draw(ball.tiling(3, 3))
    cube = Graph.solid("cube")
    space.draw(cube, cube.minimum_spanning_tree(), DirectedGraph([(1, 2), (1, 2), (2, 3), (3, 3)]))
    folder = tempfile.mkdtemp()
    try:
        for plot in (p, space):
            one, two = os.path.join(folder, "one.py"), os.path.join(folder, "two.py")
            plot.save(one)
            again = Plot.open(one)
            again.save(two)
            with open(one, encoding="utf-8") as first, open(two, encoding="utf-8") as second:
                texts = [re.sub(r"(\.\d{45})\d+", r"\1", file.read()) for file in (first, second)]     # rounding
                assert texts[0] == texts[1]
            assert [str(layer) for layer in again.layers] == [str(layer) for layer in plot.layers]
            view = FLAT if plot is p else SPACE
            for a, b in zip(plot.layers, again.layers):
                if "fill" not in about(a, view) and a.kind not in ("region", "tape"):
                    assert drawn(a, view) == drawn(b, view), a
            page = os.path.join(folder, "page.html")
            plot.save(page, steps=0)
            assert os.path.getsize(page) > 10000
        size = 3
        p.draw(lambda A: Circle(A, size))                                        # size is not in the file
        raises(ValueError, p.save, one)
    finally:
        shutil.rmtree(folder)


def test_pages():
    p, q = Plot(), Plot(3)
    p.point("A", (0, 0))
    p.draw(lambda A: Circle(A, 3), Triangle((0, 0), (1, 0), (0, 1)), HyperbolicPlane().tiling(7, 3, 20), ProjectivePlane(2),
           [(1, 2), (3, 4)], MetricBall((0, 0), 1, 1), Segment((0, 0), (1, 1)))
    q.draw(Sphere((0, 0, 0), 1), Plane((0, 0, 0), (0, 0, 1)), Line((0, 0, 0), (1, 1, 1)), (1, 1, 1),
           SphericalPlane().tiling(3, 5), Quadric(lambda x, y, z: x * y - z), MetricBall((0, 0, 0), 1, 1))
    p.tape(busy_beaver(4), steps=30)
    open_pages(p, q, busy_beaver(3).animate(theme="dark"))


if __name__ == "__main__":
    run(globals())
