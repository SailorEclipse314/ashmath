"""Plots: points that can be dragged, tangents, sums, inequalities, dynamical systems, plots beside each other,
and the numbers along the axes.

Run: python tests/test_plotting_more.py [names of tests]   (needs the C++ core)
"""

import json
import os
import struct
import tempfile
import threading
import time
from array import array
from math import cos as fcos, isclose, pi as PI, sin as fsin, sqrt as fsqrt

from checks import raises, run
from test_plotting import ask, drawn, FLAT, open_pages

from ashmath import cos, exp, log, Num, pi, Plot, sin, sqrt
from ashmath.plotting.layers import _Bytes

SPACE = {"ranges": [(-5.0, 5.0)] * 3, "size": [900, 600], "rough": False}


def lorenz(x, y, z):
    return [10*(y - x), x*(28 - z) - y, x*y - 8*z/3]


def near(a, b, error=1e-6):
    return all(isclose(v, w, abs_tol=error) for v, w in zip(a, b))


def told(layer, view=FLAT):
    """What the page gets about a layer, and its numbers."""
    out = _Bytes()
    about = layer.points(dict(view), out)
    return about, b"".join(out.pieces)


def shade(layer, view=FLAT):
    """The picture of a layer, as a function of x and y that gives the nearest value."""
    about, data = told(layer, view)
    picture, = about["pictures"]
    (columns, rows), (start, length) = picture["counts"], picture["values"]
    values = array("f", data[start:start + length])
    (a, b), (low, high) = picture["box"]

    def at(x, y):
        i, j = int((x - a) / (b - a) * columns), int((y - low) / (high - low) * rows)
        return values[j * columns + i]
    return at


# ---- points that can be dragged ----

def test_points_to_drag():
    p = Plot()
    A = p.point("A", (1, 2))
    B = p.point("B", 1, on=lambda x: x**2)
    line = p.function(lambda x: A.y + (x - A.x) * 2)
    assert tuple(A.value) == (1, 2) and tuple(B.value) == (1, 1)
    assert set(p.sliders) == {"A_x", "A_y", "B_x"}
    x, y = drawn(line, FLAT)[0]
    assert abs(y - (2 + (x - 1) * 2)) < 1e-4
    A.value = 3, -1
    B.value = [2]
    x, y = drawn(line, FLAT)[0]
    assert abs(y - (-1 + (x - 3) * 2)) < 1e-4 and tuple(B.value) == (2, 4)
    assert near(drawn(B, FLAT)[0], (2, 4), 1e-5)
    assert line.text() == "A_y + 2*(x - A_x)"
    c, d = A
    assert p.function(lambda x: c * x + d).text() == "A_x*x + A_y"
    space = Plot(3)
    C = space.point("C", (1, 2), on=lambda x, y: x * y)
    assert tuple(C.value) == (1, 2, 2) and len(tuple(space.point("D", (1, 2, 3)).value)) == 3
    raises(ValueError, p.point, "A", (1, 2))
    raises(ValueError, p.point, "E", (1, 2, 3))
    raises(ValueError, p.point, "not a name", (1, 2))
    raises(ValueError, setattr, A, "value", (1, 2, 3))


def test_dragging():
    p = Plot()
    A, seen = p.point("A", (1, 2)), []
    B = p.point("B", 1, on=lambda x: x**2)
    p.on("slider", lambda name, value: seen.append((name, value)))
    p.scale(x=2)
    p.show(wait=False, browser=False)
    try:
        about = json.loads(ask(p._server.address + "about", {}))
        assert [layer.get("drag") for layer in about["layers"]] == [["A_x", "A_y"], ["B_x"]]
        assert all(slider["point"] for slider in about["sliders"])
        answer = json.loads(ask(p._server.address + "event", {"event": "drag", "point": 0, "place": [6, 5], "sliders": {}}))
        assert answer["sliders"]["A_x"] == 3 and tuple(A.value) == (3, 5)
        ask(p._server.address + "event", {"event": "drag", "point": 1, "place": [4, -9], "sliders": {}})
        assert tuple(B.value) == (2, 4)
        assert [name for name, value in seen] == ["A", "B"] and tuple(seen[0][1]) == (3, 5)
    finally:
        p.close()


# ---- calculus ----

def test_tangents():
    p = Plot()
    a = p.slider("a", 1, low=-3, high=3)
    t = p.tangent(sin, a)
    for now in (1, -2.5):
        a.value = now
        for x, y in drawn(t, FLAT):
            assert abs(y - (fsin(now) + fcos(now) * (x - now))) < 1e-4
        assert f"slope {fcos(now):.4g}" in told(t)[0]["label"]
    assert "no tangent" in told(p.tangent(sqrt, -1))[0]["label"]
    space = Plot(3)
    plane = space.tangent(lambda x, y: x**2 * y, (1, 2))
    assert told(plane, SPACE)[0]["label"].endswith("slopes 4 and 1")
    raises(ValueError, space.tangent, sin, 1)
    raises(ValueError, p.tangent, sin, (1, 2))


def test_taylor_polynomials():
    p = Plot()
    n = p.slider("n", 3, low=0, high=20, step=1)
    t = p.taylor(exp, 0, degree=n)
    for degree in (3, 6):
        n.value = degree
        for x, y in drawn(t, dict(FLAT, ranges=[(-2.0, 2.0), (-10.0, 10.0)])):
            total = term = 1.0
            for k in range(1, degree + 1):
                term *= x / k
                total += term
            assert abs(y - total) < 1e-4
        assert told(t)[0]["label"].endswith(f"degree {degree}")
    # A polynomial that gets far away doesn't choose the view.
    p.function(sin)
    assert p._start()[0][0] == (-10, 10)
    raises(ValueError, Plot(3).taylor, sin)


def test_riemann_sums():
    p = Plot()
    n = p.slider("n", 10, low=1, high=100, step=1)
    x = [k / 10 for k in range(11)]
    right = {"left": sum(v**2 for v in x[:-1]) / 10, "right": sum(v**2 for v in x[1:]) / 10,
             "middle": sum((v + 0.05)**2 for v in x[:-1]) / 10}
    right["trapezoid"] = (right["left"] + right["right"]) / 2
    for rule, value in right.items():
        layer = p.riemann(lambda x: x**2, x=(0, 1), n=n, rule=rule)
        assert isclose(layer.sum(), value, rel_tol=1e-12), rule
        assert f"{value:.6g}" in told(layer)[0]["label"]
    n.value = 100
    assert abs(layer.sum() - 1 / 3) < 1e-4
    boxes = Plot(3).riemann(lambda x, y: x * y, x=(0, 1), y=(0, 2), n=8, rule="middle")
    assert isclose(boxes.sum(), 1) and len(boxes.bars()) == 64
    raises(ValueError, p.riemann, sin, x=(0, 1), rule="best")
    raises(ValueError, p.riemann, sin, x=(0, 1), n=0)
    raises(ValueError, Plot(3).riemann, lambda x, y: x, x=(0, 1), y=(0, 1), rule="trapezoid")


# ---- inequalities ----

def test_regions():
    p = Plot()
    a = p.slider("a", 2)
    disk = p.region(lambda x, y: x**2 + y**2 < a**2)
    at = shade(disk)
    assert at(0, 0) > 0 and at(1.8, 0.5) > 0 and at(1.8, 1.8) < 0 and at(-3, 0) < 0
    a.value = 5
    assert shade(disk)(-3, 0) > 0
    assert disk.text() == "x^2 + y^2 < a^2" and disk._style["dash"] == "dashed"
    edge = [q for q in drawn(disk, FLAT) if q]
    assert edge and all(abs(fsqrt(x * x + y * y) - 5) < 0.01 for x, y in edge)
    both = p.region(lambda x, y: (y >= x**2) & (y <= 4))
    at = shade(both)
    assert both._style["dash"] == "solid" and at(0, 3) > 0 and at(0, -1) < 0 and at(3, 3) < 0
    at = shade(p.region(lambda x, y: ~((x < 0) | (y < 0))))
    assert at(1, 1) > 0 and at(-1, 1) < 0 and at(1, -1) < 0

    def slow(x, y):
        if x > 1 and y > 1:
            return True
        return False
    at = shade(p.region(slow))
    assert at(3, 3) > 0 and not at(-3, 3) > 0
    raises(TypeError, p.region, lambda x, y: x + y)
    # Outside of region(), comparing still doesn't make a condition.
    assert p.function(lambda x: (x < 1) & (x > 0)).function.trees is None


def test_regions_in_space():
    def mesh(layer):
        about, data = told(layer, SPACE)
        v = array("f", data[about["vertices"][0]:sum(about["vertices"])])
        corners = array("I", data[about["corners"][0]:sum(about["corners"])])
        places = [tuple(v[6*k + d] / about["scale"][d] + about["center"][d] for d in range(3)) for k in range(len(v) // 6)]
        return places, corners

    def volume(layer):
        """By the divergence theorem, with sides turned outwards. Only for shapes around the origin."""
        places, corners = mesh(layer)
        total = 0
        for k in range(0, len(corners), 3):
            (a, b, c), (d, e, f), (g, h, i) = (places[j] for j in corners[k:k + 3])
            total += abs(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)) / 6
        return total
    p = Plot(3)
    assert isclose(volume(p.region(lambda x, y, z: x**2 + y**2 + z**2 <= 9)), 36 * PI, rel_tol=0.01)
    # Half of the box: the sides where the box cuts it off are closed.
    assert isclose(volume(p.region(lambda x, y, z: z < 0.001)), 500, rel_tol=0.01)
    # Without z, the shape is the same at every height.
    assert isclose(volume(p.region(lambda x, y: x**2 + y**2 < 4)), 40 * PI, rel_tol=0.02)


# ---- dynamical systems ----

def test_resting_points():
    def kinds(layer, view=FLAT):
        told(layer, view)
        return {tuple(round(v, 5) + 0.0 for v in q.place): q.what for q in layer.found}
    p = Plot()
    assert kinds(p.resting_points(lambda x, y: [x - x*y, x*y - y])) == {(0, 0): "saddle", (1, 1): "center"}
    assert kinds(p.resting_points(lambda x, y: [-x, -2*y])) == {(0, 0): "stable node"}
    assert kinds(p.resting_points(lambda x, y: [x - y, x + y])) == {(0, 0): "unstable spiral"}
    pendulum = kinds(p.resting_points(lambda x, y: [y, -sin(x) - y/5]))
    assert {k: v for k, v in pendulum.items() if abs(k[0]) < 4} == {
        (round(-PI, 5), 0): "saddle", (0, 0): "stable spiral", (round(PI, 5), 0): "saddle"}
    a = p.slider("a", 1)
    layer = p.resting_points(lambda x, y: [x**2 - a, -y])
    assert set(kinds(layer)) == {(-1, 0), (1, 0)}
    assert "2 resting points, 1 stable" == layer.text() and told(layer)[0]["hollow"] == [1]
    a.value = -1
    assert kinds(layer) == {} and layer.text().startswith("0 resting points")
    wide = dict(SPACE, ranges=[(-15.0, 15.0), (-15.0, 15.0), (0.0, 40.0)])
    three = kinds(Plot(3).resting_points(lorenz), wide)
    side = round(fsqrt(72), 5)
    assert set(three) == {(0, 0, 0), (side, side, 27), (-side, -side, 27)} and "stable" not in str(three).replace("unstable", "")


def test_flow_lines():
    p = Plot()
    flow = p.flow(lambda x, y: [y, -x], head=0)
    lines, line = [], []
    for q in drawn(flow, FLAT):
        if q is None:
            lines.append(line)
            line = []
        else:
            line.append(q)
    assert len(lines) > 5
    for line in lines:                       # each stays on its circle
        sizes = [fsqrt(x * x + y * y) for x, y in line]
        assert max(sizes) - min(sizes) < 0.01
    few = p.flow(lambda x, y: [y, -x], head=0, density=6)
    assert drawn(few, FLAT).count(None) < len(lines)
    assert drawn(Plot(3).flow(lambda x, y, z: [-y, x, z]), SPACE)


def test_slices():
    p = Plot()
    # A circle with radius 1 that goes around a bigger one: at y = 0 it goes up at x = 1.
    ring = p.section(lambda x, y, z: [-y, x, 0], (1, 0, 0.5), y=0, t=(1, 20))
    assert len(ring.numbers[0]) == 3 and all(near(q, (1, 0.5)) for q in zip(*ring.numbers))
    down = p.section(lambda x, y, z: [-y, x, 0], (1, 0, 0.5), y=0, t=(1, 20), up=False)
    assert all(near(q, (-1, 0.5)) for q in zip(*down.numbers))
    chaos = Plot(3).section(lorenz, (1, 1, 1), z=27, t=(20, 100))
    x, y, z = chaos.numbers
    assert len(x) > 50 and set(z) == {27}
    assert all(u * v > 8 * 27 / 3 for u, v in zip(x, y))        # z goes up there
    raises(ValueError, p.section, lorenz, (1, 1, 1))
    raises(ValueError, p.section, lorenz, (1, 1), z=27)


def test_bifurcations():
    p = Plot()
    at = shade(p.bifurcation(lambda r, x: r*x*(1 - x), r=(2.5, 4)),
               dict(FLAT, ranges=[(2.5, 4.0), (0.0, 1.0)], size=[600, 400]))

    def dark(r, x):
        return any(at(r, x + k / 400) > 0 for k in (-1, 0, 1))
    assert dark(2.8, 1 - 1 / 2.8) and not dark(2.8, 0.3) and not dark(2.8, 0.9)
    r = 3.3
    for sign in (1, -1):                     # it jumps between two places here
        assert dark(r, (r + 1 + sign * fsqrt((r - 3) * (r + 1))) / (2 * r))
    assert not dark(r, 1 - 1 / r)
    assert sum(dark(3.99, k / 50) for k in range(2, 49)) > 40
    raises(ValueError, p.bifurcation, sin, r=(0, 1))
    raises(ValueError, p.bifurcation, lambda r, x: r*x, r=(0, 1), skip=-1)


# ---- plots beside each other ----

def test_plots_beside_each_other():
    p = Plot()
    a = p.slider("a", 1, low=0, high=5)
    p.function(lambda x: a * x)
    q = p.beside(3, title="Two")
    layer = q.function(lambda x, y: a * x * y)
    assert q.sliders is p.sliders and q.beside().dimensions == 2
    p.show(wait=False, browser=False)
    try:
        whole = ask(p._server.address + "beside").decode()
        assert whole.count("<iframe") == 3 and q._server.address in whole
        assert json.loads(ask(q._server.address + "about", {}))["beside"] == 1
        before = q._version
        ask(p._server.address + "event", {"event": "slider", "name": "a", "sliders": {"a": 4}})
        assert a.value == 4 and q._version != before and layer.text() == "a*x*y"
    finally:
        p.close()
    assert q._server is None


def test_save_all_of_it():
    p = Plot(x_ticks="pi")
    A = p.point("A", (1.0, 2.0), size=14)
    p.region(lambda x, y: (x - A.x)**2 + (y - A.y)**2 < 1)
    p.tangent(sin, A)
    p.taylor(sin, A, 3)
    p.riemann(sin, x=(-3, -1), n=6)
    p.resting_points(lambda x, y: [y, -x])
    p.flow(lambda x, y: [y, -x])
    p.bifurcation(lambda r, x: r*x*(1 - x), r=(2.5, 4))
    q = p.beside(3)
    q.section(lorenz, (1, 1, 1), z=27, t=(0, 20))
    q.function(lambda x, y: A.x * x * y)
    q.cut(x=(-1, 2), z=1)
    A.value = 1.5, 2.5
    folder = tempfile.mkdtemp()
    one, two = os.path.join(folder, "one.py"), os.path.join(folder, "two.py")
    p.save(one)
    again = Plot.open(one)
    again.save(two)
    with open(one) as file, open(two) as other:
        text = file.read()
        assert text == other.read()
    assert "A = p.point('A', (1.5, 2.5), size=14)" in text and "p.tangent(sin, A)" in text
    assert "p2 = p.beside(" in text and "p2.cut(x=(-1, 2), z=1)" in text
    assert len(again.layers) == 8 and len(again._group.plots) == 2
    page = os.path.join(folder, "page.html")
    q.save(page, steps=0)
    with open(page, encoding="utf-8") as file:
        assert 'id="still"' in file.read()


# ---- axes ----

def test_cuts_and_numbers_of_the_axes():
    def last(p, ranges):
        p.show(wait=False, browser=False)
        try:
            data = ask(p._server.address + "points", {
                "ranges": ranges, "size": [500, 400], "sliders": {}, "layers": [0], "styles": {}, "rough": False})
        finally:
            p.close()
        size = struct.unpack("<I", data[:4])[0]
        parts = json.loads(data[4:4 + size])
        assert parts[-1]["layer"] == -1
        return parts[-1]
    p = Plot(3)
    p.function(lambda x, y: x * y)
    assert "cuts" not in last(p, [[-1, 1]] * 3)
    assert p.cut(x=(-1, 0.5), z=p.slider("h", 2)) is p
    assert last(p, [[-1, 1]] * 3)["cuts"] == [[-1, 0.5], None, [None, 2]]
    p.cut()
    assert "cuts" not in last(p, [[-1, 1]] * 3)
    raises(ValueError, Plot().cut, x=1)
    raises(ValueError, p.view, angle="w")
    assert p.view(angle="z")._angle[1] == 90
    p = Plot(true_numbers=True)
    p.function(lambda x: x)
    p.scale(x=log)
    x, y = last(p, [[-1, 5], [0, 1]])["ticks"]
    assert y is None and {1, 10, 100} <= {number for _, number in x}
    assert all(isclose(10**place, number, rel_tol=1e-9) for place, number in x)
    p.settings(x_ticks="pi", y_ticks=None)
    raises(ValueError, p.settings, x_ticks="e")


def test_close_waits_for_the_answer():
    """Work for a page changes Num.precision for a while, so nothing may still run after close()."""
    p, started, done = Plot(), threading.Event(), []

    @p.on("click")
    def slow(x, y):
        old, Num.precision = Num.precision, 60
        started.set()
        time.sleep(0.3)
        Num.precision = old
        done.append(x)
    p.show(wait=False, browser=False)

    def click(x):
        try:
            ask(p._server.address + "event", {"event": "click", "place": [x, 0], "sliders": {}})
        except OSError:                      # the plot is closed
            pass
    pages = [threading.Thread(target=click, args=(x,)) for x in (1, 2)]
    for page in pages:
        page.start()
    assert started.wait(10)
    p.close()
    assert Num.precision == 50 and len(done) == 1
    for page in pages:
        page.join(10)
    assert len(done) == 1                    # the second one came too late


def test_in_a_browser():
    flat, space = Plot(x_ticks="pi", true_numbers=True), Plot(3, z_ticks="pi", theme="dark")
    A = flat.point("A", (1, 2))
    flat.region(lambda x, y: (x - A.x)**2 + (y - A.y)**2 < 1)
    flat.tangent(sin, A)
    flat.taylor(sin, A, 5)
    flat.riemann(sin, x=(0, pi()), rule="trapezoid")
    flat.resting_points(lambda x, y: [y, -sin(x)])
    flat.flow(lambda x, y: [y, -sin(x)])
    flat.section(lorenz, (1, 1, 1), z=27, t=(0, 50))
    flat.bifurcation(lambda r, x: r*x*(1 - x), r=(2.5, 4))
    flat.scale(y=lambda y: y**3)
    space.point("P", (1, 1), on=lambda x, y: x * y)
    space.region(lambda x, y, z: x + y + z < 1)
    space.tangent(lambda x, y: sin(x) * cos(y), (1, 1))
    space.riemann(lambda x, y: x * y, x=(0, 1), y=(0, 1), n=5)
    space.resting_points(lorenz)
    space.flow(lorenz)
    space.section(lorenz, (1, 1, 1), z=27, t=(0, 50))
    space.cut(x=1)
    open_pages(flat, space)


if __name__ == "__main__":
    run(globals())
