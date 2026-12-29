"""Plots: the C++ that finds the points, the sliders, and the server behind the page.

Run: python tests/test_plotting.py [names of tests]   (needs the C++ core)
"""

import json
import os
import random
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from array import array

from checks import raises, run

from ashmath import (arc, arg, asin, asinh, acos, acosh, atan, atan2, atanh, ceil, circle, conjugate,
                     Coordinates, cos, cosh, cot, csc, Curve, derivative, digamma, exp, floor, gamma, gradient, I, imag, integral, Interval, lambertw,
                     line, ln, log, Num, pi,
                     piecewise, Plot, primepi, real, RealSet, root, sec, sign, sin, sinh, solve_ode, sqrt, Surface, tan, tanh, UnknownFunction,
                     Vector, VectorField, zeta)
from ashmath.plotting.coordinates import _SYSTEMS
from ashmath.plotting.drawing import _Function
from ashmath.plotting.layers import _Bytes

FLAT = {"ranges": [(-10.0, 10.0), (-6.0, 6.0)], "size": [1000, 600], "rough": False}
SPACE = {"ranges": [(-4.0, 4.0)] * 3, "rough": False}


def floats(data, kind="f"):
    numbers = array(kind)
    numbers.frombytes(data)
    return numbers


def drawn(layer, view):
    """The points of a layer in its own units, None where the line is broken."""
    out = _Bytes()
    about = layer.points(view, out)
    data = b"".join(out.pieces)
    n = layer.dimensions

    def numbers(name, kind="f"):
        start, length = about[name]
        return floats(data[start:start + length], kind)

    def place(p):
        return tuple(v / s + c for v, s, c in zip(p, about["scale"], about["center"]))
    if "points" in about:
        flat = numbers("points")
        points = [flat[i:i + n] for i in range(0, len(flat), n)]
        return [None if p[0] != p[0] else place(p) for p in points]
    flat, corners = numbers("vertices"), numbers("corners", "I")
    points = [(place(flat[i:i + 3]), tuple(flat[i + 3:i + 6])) for i in range(0, len(flat), 6)]
    return points, [tuple(corners[i:i + 3]) for i in range(0, len(corners), 3)]


# ---- functions in floats ----

NAMES = {f.__name__: f for f in (exp, ln, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh,
                                 acosh, atanh, sqrt, sec, csc, cot, arg, real, imag, conjugate)}


def random_function(rng, depth):
    """Python source of a random function body in x and y."""
    if depth == 0 or rng.random() < 0.1:
        return rng.choice(["x", "y", "pi()", "I", str(rng.randint(-3, 5)), f"{rng.uniform(-3, 3):.3f}"])
    x = random_function(rng, depth - 1)
    style = rng.random()
    if style < 0.4:
        return f"{rng.choice(sorted(NAMES))}({x})"
    if style < 0.45:
        return f"abs({x})"
    if style < 0.5:
        return f"root({x}, {rng.randint(2, 5)})"
    if style < 0.6:
        return f"({x})**{rng.randint(-3, 4)}"
    if style < 0.65:
        return f"({x})**({random_function(rng, depth - 1)})"
    return f"({x} {rng.choice('+-*/')} {random_function(rng, depth - 1)})"


def test_floats_agree_with_num():
    rng = random.Random(5)
    names = dict(NAMES, pi=pi, I=I, root=root)
    checked = 0
    old, Num.precision = Num.precision, 25
    try:
        for _ in range(2500):
            source = random_function(rng, 3)
            f = eval("lambda x, y: " + source, names)
            try:
                made = _Function(f, 2, 1, {})
            except Exception as problem:           # such as 1/0 for every x and y
                assert isinstance(problem, (ArithmeticError, ValueError)), (source, problem)
                continue
            if not made.fast:
                continue
            for _ in range(3):
                x, y = (rng.choice((float(rng.randint(-3, 3)), rng.uniform(-4, 4))) for _ in range(2))
                ours = floats(made.drawer.values(array("d", [x, y]).tobytes(), 2, []), "d")[0]
                try:
                    right = Num(f(Num(x), Num(y)))
                    size = abs(right)
                    Num.precision = 13
                    rough = abs(Num(f(Num(x), Num(y))) - right)
                except (ArithmeticError, ValueError):
                    continue
                finally:
                    Num.precision = 25
                if size > 1e6 or (size and size < 1e-4) or rough > 1e-8 * max(1, size):
                    continue                       # rounding wins there
                if right.is_real() and ours == ours:
                    assert abs(ours - right) < 1e-5 * max(1, size), f"{source} at {x}, {y}: {ours}, not {right}"
                    checked += 1
                elif abs(right.imag) > 1e-3 * size:
                    assert ours != ours, f"{source} at {x}, {y}: {ours}, not {right}"
    finally:
        Num.precision = old
    assert checked > 1500, checked


def test_real_answers_from_complex_steps():
    p = Plot()
    f = p.function(lambda x: sqrt(x) ** 2)          # x, although sqrt(x) isn't real below 0
    points = drawn(f, FLAT)
    assert None not in points and points[0][0] < -10
    assert all(abs(x - y) < 1e-3 for x, y in points)


# ---- curves ----

def test_curve_is_close_everywhere():
    p = Plot()
    points = drawn(p.function(lambda x: sin(x * x)), FLAT)
    assert None not in points
    inside = [q for q in points if -10 <= q[0] <= 10]
    for (x0, y0), (x1, y1) in zip(inside, inside[1:]):
        m = (x0 + x1) / 2
        assert abs((y0 + y1) / 2 - float(sin(m * m))) < 0.04        # 2 pixels


def test_jumps_poles_and_ends():
    p = Plot()
    points = drawn(p.function(floor), FLAT)
    breaks = [points[i - 1][0] for i, q in enumerate(points) if q is None and i]
    for n in range(-5, 6):
        assert any(abs(b - n) < 1e-3 for b in breaks), f"no jump at {n}"
    for q, r in zip(points, points[1:]):
        assert q is None or r is None or abs(q[1]) > 10 or abs(q[1] - r[1]) < 0.1

    points = drawn(p.function(tan), FLAT)
    for q, r in zip(points, points[1:]):
        if q and r and abs(q[1]) < 6 and abs(r[1]) < 6:
            assert r[1] >= q[1] - 1e-6, "tan never goes down"
    assert sum(q is None for q in points) >= 6

    points = drawn(p.function(lambda x: sqrt(1 - x**2)), FLAT)
    assert abs(points[0][0] + 1) < 1e-3 and abs(points[0][1]) < 0.02
    points = [q for q in points if q]
    assert abs(points[-1][0] - 1) < 1e-3 and abs(points[-1][1]) < 0.02

    points = drawn(p.function(gamma), FLAT)
    assert any(q and abs(q[0] - 3) < 0.1 for q in points)
    assert min(abs(q[1] - 0.8856) for q in points if q and 1 < q[0] < 2) < 1e-3


def test_interval_and_deep_zoom():
    p = Plot()
    points = drawn(p.function(cos, x=(0, 2)), FLAT)
    assert points[0] == (0, 1) and abs(points[-1][0] - 2) < 1e-6
    assert drawn(p.function(cos, x=(50, 60)), FLAT) == []
    view = dict(FLAT, ranges=[(1 - 1e-9, 1 + 1e-9), (1 - 1e-9, 1 + 1e-9)])
    out = _Bytes()
    about = p.function(lambda x: x * x).points(view, out)
    data = floats(out.pieces[0])
    assert about["scale"][0] > 1e11
    slopes = [(data[-1] - data[1]) / (data[-2] - data[0]) * 1000 / 600]
    assert abs(slopes[0] - 2) < 1e-3                 # it looks like its tangent line


def test_parametric():
    p = Plot()
    points = drawn(p.parametric(lambda t: [2 * cos(t), 2 * sin(t)]), FLAT)
    assert None not in points and all(abs(x * x + y * y - 4) < 1e-3 for x, y in points)
    q = Plot(3)
    for f in (Vector(cos, sin, lambda t: t / 4), lambda t: Vector(cos(t), sin(t), t / 4),
              Curve(lambda t: [cos(t), sin(t), t / 4])):
        points = drawn(q.parametric(f, t=(-3, 3)), SPACE)
        assert abs(points[0][2] + 0.75) < 1e-5 and abs(points[-1][2] - 0.75) < 1e-5


# ---- surfaces ----

def test_ball():
    p = Plot(3)
    ball = lambda u, v: [2 * cos(u) * sin(v), 2 * sin(u) * sin(v), 2 * cos(v)]
    for f in (ball, Surface(ball)):
        points, corners = drawn(p.parametric(f, u=(0, 2 * pi()), v=(0, pi())), SPACE)
        assert len(corners) == 2 * 240 * 240
        for (place, normal) in points[::7]:
            assert abs(sum(v * v for v in place) - 4) < 1e-4
            assert abs(sum(a * b for a, b in zip(place, normal))) > 2 * 0.999      # straight out


def test_rim_and_cut():
    p = Plot(3)
    points, corners = drawn(p.function(lambda x, y: sqrt(9 - x**2 - y**2)), SPACE)
    used = {k for c in corners for k in c}
    lowest = {}
    for k in used:
        x, y, z = points[k][0]
        assert abs(x * x + y * y + z * z - 9) < 1e-3
        if z < 0.05:
            lowest[k] = z
    assert len(lowest) > 300, "the rim should reach z = 0"

    points, corners = drawn(p.function(lambda x, y: 1 / x), SPACE)
    for c in corners:
        zs = [points[k][0][2] for k in c]
        assert not (min(zs) < -4 and max(zs) > 4), "a wall at the pole"
    # Python's own way gives the same surface.
    points, corners = drawn(p.function(lambda x, y: x * y if x > 0 else x, detail=0.5), SPACE)
    assert all(abs(z - (x * y if x > 0 else x)) < 1e-5 for (x, y, z), _ in points)


# ---- jumps and pieces ----

def dots(layer, view=FLAT):
    """{(x, y): is it filled?}"""
    about = layer.points(view, _Bytes())
    return {tuple(round(v / s + c, 5) + 0.0 for v, s, c in zip(dot, about["scale"], about["center"])): dot[2]
            for dot in about["dots"]}


def test_dots_at_jumps():
    p = Plot()
    assert p.function(floor).function.fast and p.function(lambda x: ceil(x) * sign(x)).function.fast
    found = dots(p.function(floor))
    for n in range(-9, 10):
        assert found[n, n] is True and found[n, n - 1] is False
    found = dots(p.function(primepi))
    for k, n in enumerate((2, 3, 5, 7), 1):
        assert found[n, k] is True and found[n, k - 1] is False
    found = dots(p.function(sign))
    assert found == {(0, 0): True, (0, 1): False, (0, -1): False}
    assert dots(p.function(lambda x: floor(100 * x)), dict(FLAT, ranges=[(1, 1.1), (100, 110)]))[1.07, 107] is True
    assert set(dots(p.function(lambda x: floor(x / pi())))) == {(0, 0), (0, -1)}      # which side can't be known
    assert dots(p.function(sin)) == dots(p.function(lambda x: 1 / x)) == dots(p.function(tan)) == {}
    assert "dots" not in p.function(floor, dots=False).points(FLAT, _Bytes())


def test_surfaces_break_at_jumps():
    q = Plot(3)
    layers = [q.function(lambda x, y: floor(x) + floor(y / 2))]
    layers.append(q.function(piecewise((1, ((-2, 1), (0, 3))), otherwise=lambda x, y: x / 9), detail=2))
    for f in layers:
        points, corners = drawn(f, SPACE)
        assert len(corners) > 1000
        for c in corners:
            zs = [points[k][0][2] for k in c]
            assert max(zs) - min(zs) < 0.1, "a wall at the jump"
    points, corners = drawn(q.function(lambda x, y: 3 * atan(9 * x)), SPACE)
    assert len(corners) == 2 * 240 * 240, "steep, but no jump"


def test_piecewise():
    f = piecewise((lambda x: x**2, (None, 0)), (sin, (0, pi())), (5, RealSet(4)), otherwise=1)
    assert (f(-3), f(0), f(1), f(4), f(10), f(pi())) == (9, 0, sin(1), 5, 1, 1)
    assert derivative(f)(-3) == -6 and f(Interval(1, 2)).upper < 1.0001
    raises(ValueError, f, Interval(-1, 1))
    assert abs(integral(-1, 0, piecewise((lambda x: x**2, (None, 1)))) - Num(1) / 3) < 1e-12
    raises(ValueError, piecewise((sin, "(0, 1]")), 0)
    assert piecewise((sin, "(0, 1]"))(1) == sin(1)
    g = piecewise((1, lambda x, y: x < y), (2, ((0, 5), (None, 1))), otherwise=lambda x, y: x)
    assert (g(1, 2), g(2, 0), g(7, 0), g(2, 1)) == (1, 2, 7, 2)
    raises(TypeError, f, 1, 2)
    for wrong in ((), (sin,), ((sin, 5),), ((sin, (1, 2, 3)),), ((sin, (0, 1)), (lambda x, y: x, (0, 1)))):
        raises(ValueError, piecewise, *wrong)

    p = Plot()
    a = p.slider("a", 4, 0, 9)
    found = dots(p.function(f))
    assert found == {(3.14159, 0): False, (3.14159, 1): True, (4, 5): True, (4, 1): False}
    layer = p.function(piecewise((lambda x: x, (0, a))))
    assert dots(layer) == {(0, 0): True, (4, 4): False}
    assert abs(drawn(layer, FLAT)[-1][0] - 4) < 1e-6
    a.value = 2
    assert dots(layer) == {(0, 0): True, (2, 2): False}
    assert dots(p.function(f, x=(-1, 3.5))) == {(3.14159, 0): False, (3.14159, 1): True}
    assert dots(p.function(piecewise((abs, (None, 0)), (lambda x: x, "(0, inf)")))) == {(0, 0): False}


# ---- equations, contours and heat maps ----

def test_equations():
    p = Plot()
    for circle in (p.implicit(lambda x, y: x**2 + y**2, 9), p.implicit(lambda x, y: x**2, lambda x, y: 9 - y**2)):
        points = drawn(circle, FLAT)
        assert points.count(None) == 1 and points[0] == points[-2], "one closed line"
        assert all(abs(x * x + y * y - 9) < 1e-3 for x, y in points[:-1]) and len(points) > 200
    assert circle.text() == "x^2 = 9 - y^2"
    line = drawn(p.implicit(lambda x, y: (x - y)**2), FLAT)          # it only touches 0
    line = [q for q in line if q]
    assert all(abs(x - y) < 1e-3 for x, y in line) and max(x for x, y in line) - min(x for x, y in line) > 11
    for q in drawn(p.implicit(lambda x, y: y - tan(x)), FLAT):       # no lines at the poles
        assert q is None or abs(q[1] - float(tan(q[0]))) < 0.05 * (1 + q[1]**2)
    assert drawn(p.implicit(lambda x, y: floor(x) - 0.5), FLAT) == []
    r = p.slider("r", 2, 0, 5)
    moved = p.implicit(lambda x, y: x**2 + y**2, r, x=(0, 5))
    assert moved.text() == "x^2 + y^2 = r"
    assert all(abs(x * x + y * y - 2) < 1e-3 and x > -1e-6 for x, y in filter(None, drawn(moved, FLAT)))
    slow = p.implicit(lambda x, y: lambertw(x) - y, x=(1, 4))
    assert not slow.function.fast
    assert all(abs(y - float(lambertw(x))) < 0.01 for x, y in filter(None, drawn(slow, dict(FLAT, rough=True))))

    s = Plot(3)
    ball = s.implicit(lambda x, y, z: x**2 + y**2 + z**2, 9)
    points, corners = drawn(ball, SPACE)
    for place, normal in points[::17]:
        assert abs(sum(v * v for v in place) - 9) < 0.01
        assert abs(sum(a * b for a, b in zip(place, normal)) - 3) < 0.01
    edges = {}
    for a, b, c in corners:
        for e in ((a, b), (b, c), (c, a)):
            edges[frozenset(e)] = edges.get(frozenset(e), 0) + 1
    assert set(edges.values()) == {2}, "the ball has no holes"
    ranges, equal = s._start()
    assert equal and all(-3.6 < a < -3 and 3 < b < 3.6 for a, b in ranges)
    points, _ = drawn(s.implicit(lambda x, y: x**2 + y**2, 4), SPACE)      # a cylinder
    assert max(p[2] for p, _ in points) > 3.9


def test_contours():
    p = Plot()
    f = lambda x, y: x**2 - y**2
    layer = p.contours(f, filled=True)
    out = _Bytes()
    about = layer.points(FLAT, out)
    data, levels = b"".join(out.pieces), about["levels"]
    steps = {round(b - a, 9) for a, b in zip(levels, levels[1:])}
    assert len(steps) == 1 and 4 <= len(levels) <= 20 and all(v % steps.copy().pop() == 0 for v in levels)
    assert len(about["curves"]) == len(levels) and about["pictures"]
    for level, (start, size) in zip(levels, about["curves"]):
        flat = floats(data[start:start + size])
        for x, y in zip(flat[0::20], flat[1::20]):
            if x == x:
                assert abs(f(x / 50, y / 50) - level) < 0.01
    assert layer.points(dict(FLAT, ranges=[(-9.9, 10.1), (-6, 6)]), _Bytes())["levels"] == levels
    assert p.contours(f, levels=[3, 1]).points(FLAT, _Bytes())["levels"] == [1, 3]
    assert p.contours(lambda x, y: 5).points(FLAT, _Bytes())["levels"] == []
    q = Plot(3)
    out = _Bytes()
    about = q.contours(f, levels=[1, 2]).points(SPACE, out)
    start, size = about["curves"][1]
    heights = floats(b"".join(out.pieces)[start:start + size])[2::3]
    assert all(abs(z * 4 - 2) < 1e-6 for z in heights)
    points, corners = drawn(q.contours(lambda x, y, z: x + y + z, levels=[0, 3]), SPACE)
    assert {round(sum(place), 3) + 0.0 for place, _ in points} == {0, 3}


def picture(layer, view, name="pictures"):
    out = _Bytes()
    about = layer.points(view, out)
    data = b"".join(out.pieces)
    found = about[name] if name == "pictures" else [about[name]]
    return [(p, floats(data[p["values"][0]:sum(p["values"])])) for p in found]


def test_heatmaps():
    p = Plot()
    f = lambda x, y: x + 10 * y
    [(about, values)] = picture(p.heatmap(f, x=(-1, 2)), FLAT)
    (x, y), (n, m) = about["box"], about["counts"]
    assert tuple(x) == (-1, 2) and len(values) == n * m
    for i, j in ((0, 0), (n - 1, 0), (n // 2, m - 1)):
        assert abs(values[j * n + i] - f(x[0] + (i + 0.5) * 3 / n, y[0] + (j + 0.5) * (y[1] - y[0]) / m)) < 1e-4
    rows = [[1, 2, 3], [4, None, 6]]
    for smooth in (False, True):
        layer = p.heatmap(rows, x=(0, 6), smooth=smooth)
        values = floats(layer.function.drawer.values(array("d", [1, 0.5, 5, 1.5, 3, 0.2, 7, 1]).tobytes(), 2, []), "d")
        assert values[0] == 1 and values[1] == 6 and values[3] != values[3]
    assert p.heatmap([[1, 2], [3, 5]]).function.drawer.values(
        array("d", [1, 1]).tobytes(), 2, []) == array("d", [2.75]).tobytes()
    only = Plot()
    only.heatmap(rows)
    assert only._start() == ([(0, 3), (0, 2)], False)

    q = Plot(3)
    a = q.slider("a", 1, 0, 3)
    g = lambda x, y, z: x + 10 * y + 100 * z
    cuts = picture(q.heatmap(g, at=(a, None, -2)), SPACE)
    assert [(c["axis"], c["at"]) for c, _ in cuts] == [(0, 1), (2, -2)]
    (about, values), n = cuts[1], cuts[1][0]["counts"][0]
    assert abs(values[1] - values[0] - 8 / n) < 1e-3 and abs(values[0] + 244 - 44 / n) < 1e-2
    [(about, values)] = picture(q.heatmap(g, show="cloud"), SPACE, "cloud")
    assert len(values) == about["counts"][0] ** 3 and values[0] < -400
    assert picture(q.heatmap(lambda x, y: x * y, at=3), SPACE)[0][0]["at"] == 3
    out = _Bytes()
    about = q.function(lambda x, y: 0 * x, color_by=lambda x, y: 7 * x).points(SPACE, out)
    start, size = about["values"]
    values = floats(b"".join(out.pieces)[start:start + size])
    assert min(values) == -28 and max(values) == 28


# ---- fields and differential equations ----

def arrows(layer, view):
    """[(place, direction, magnitude)]"""
    out = _Bytes()
    about, n = layer.points(view, out), layer.dimensions
    flat = floats(b"".join(out.pieces))
    size = 2 * n + 1
    return [([v / s + c for v, s, c in zip(flat[i:i + n], about["scale"], about["center"])],
             list(flat[i + n:i + 2 * n]), flat[i + 2 * n]) for i in range(0, len(flat), size)]


def test_density_of_arrows():
    """Each number gives exactly that many arrows across, also after the plot was moved."""
    p, q = Plot(), Plot(3)
    for x in ((-10, 10), (0, 6), (-1.7, 5.23)):
        view = {"ranges": [x, (-3, 4)], "size": [800, 500], "rough": False}
        for density in range(1, 61):
            layer = p.field(lambda x, y: [1, x + 0.123], density=density)
            seen = {round(at, 6) for (at, _), _, _ in arrows(layer, view) if x[0] < at < x[1]}
            assert len(seen) == density
            step = (x[1] - x[0]) / density
            moved = dict(view, ranges=[(x[0] + 0.5 * step, x[1] + 0.5 * step), (-3, 4)])
            later = {round(at, 6) for (at, _), _, _ in arrows(layer, moved) if x[0] < at < x[1]}
            assert all(min(abs(at - old) for old in seen) < 1e-4 for at in later) and len(later) >= density - 1, "they stay there"
    for density in range(1, 13):
        assert len(arrows(q.field(lambda x, y, z: [1, x, y], density=density), SPACE)) == density**3


def test_fields():
    p, q = Plot(), Plot(3)
    a = p.slider("a", 2, 0, 5)
    for f in (lambda x, y: [-a * y, x], VectorField(lambda x, y: -2 * y, lambda x, y: x)):
        found = arrows(p.field(f), FLAT)
        assert 300 < len(found) < 700
        for (x, y), (u, v), much in found:
            assert abs(much - (4 * y * y + x * x) ** 0.5) < 1e-4
            assert abs(u + 2 * y / much) < 1e-4 and abs(v - x / much) < 1e-4
    assert not any(abs(x) + abs(y) < 0.5 for (x, y), _, _ in found), "no arrow where the field is 0"
    assert len(arrows(p.field(gradient(lambda x, y: x * y), density=40), FLAT)) > 1200
    assert all(-1e-6 <= x <= 2 for (x, y), _, _ in arrows(p.field(f, x=(0, 2)), FLAT))
    for (x, y), (u, v), _ in arrows(p.slopes(lambda x, y: x - y), FLAT):
        assert abs(v / u - (x - y)) < 1e-3 * (1 + (x - y) ** 2)
    slow = p.field(lambda x, y: [1, 0] if x > 0 else [0, 1])
    assert all((u, v) == ((1, 0) if x > 1e-6 else (0, 1)) for (x, y), (u, v), _ in arrows(slow, FLAT))
    found = arrows(q.field(lambda x, y, z: [y, -x, 1]), SPACE)
    assert len(found) >= 9**3
    for (x, y, z), (u, v, w), much in found:
        assert abs(much - (x * x + y * y + 1) ** 0.5) < 1e-4 and abs(w - 1 / much) < 1e-4
    # On a log axis arrows still follow the curves.
    p.scale(x=log)
    view = dict(FLAT, ranges=[(0.0, 1.0), (0.0, 1.0)], size=[500, 500], axes=p._axes_now())
    for (x, y), (u, v), _ in arrows(p.field(lambda x, y: [1, 1]), view):
        assert abs(u / v - 0.4342945 / 10**x) < 1e-3


def test_solutions():
    p = Plot()
    k = p.slider("k", 1, 0, 9)
    points = drawn(p.solution(lambda t, y, dy: -k * y, (0, 1, 0)), FLAT)
    assert points[0][0] < -10 and points[-1][0] > 10 and None not in points
    assert all(abs(y - float(cos(x))) < 1e-5 for x, y in points)
    k.value = 4
    assert all(abs(y - float(cos(2 * x))) < 1e-5 for x, y in drawn(p.layers[0], FLAT))
    # y' = y**2 blows up at t = 1, and its solution stops there.
    layer = p.solution(lambda t, y: y**2, (0, 1))
    points = drawn(layer, FLAT)
    assert abs(points[-1][0] - 1) < 1e-4 and all(abs(y * (1 - t) - 1) < 1e-3 for t, y in points if t < 0.99)
    layer.add(0, -1)
    assert drawn(layer, FLAT).count(None) == 1
    # One written with an if runs in Python.
    slow = p.solution(lambda t, y: y if y < 1 else 1, (0, 0.5))
    assert not slow.function.fast
    points = drawn(slow, FLAT)
    turn = float(ln(2))
    assert all(abs(y - (0.5 * float(exp(x)) if x < turn else 1 + x - turn)) < 1e-4 for x, y in points[::20])

    x, y = p.solution(lambda t, x, y: [x - x * y, x * y - y], (0, 1, 2), t=(0, 20))
    assert (x.text(), y.text()) == ("x(t)", "y(t)")
    end = solve_ode(lambda t, x, y: Vector(x - x * y, x * y - y), 0, [1, 2])(20)
    for layer, right in zip((x, y), end):
        t, value = drawn(layer, FLAT)[-1]
        assert abs(t - 20) < 1e-5 and abs(value - right) < 1e-4
    (a, b), (c, d) = p._start()[0]
    assert b > 20 and c < 0.5
    line = Plot(3).solution(lambda t, x, y: [-y, x], (0, 1, 0), t=(0, 3))
    assert all(abs(a - float(cos(t))) + abs(b - float(sin(t))) < 1e-5 for t, a, b in drawn(line, SPACE))


def test_trajectories():
    q = Plot(3)
    s = q.slider("s", 10, 0, 30)
    path = q.trajectory(lambda x, y, z: [s * (y - x), x * (28 - z) - y, x * y - 8 * z / 3], (1, 1, 1), t=(0, 10))
    right = solve_ode(lambda t, x, y, z: Vector(10 * (y - x), x * (28 - z) - y, x * y - 8 * z / 3), 0, [1, 1, 1])(10)
    view = dict(SPACE, ranges=[(-30.0, 30.0), (-30.0, 30.0), (0.0, 60.0)])
    assert max(abs(a - b) for a, b in zip(drawn(path, view)[-1], right)) < 1e-4
    s.value = 11
    assert max(abs(a - b) for a, b in zip(drawn(path, view)[-1], right)) > 0.01
    path.style(dots=False)
    q.trajectory(path.f, [(1, 1, 1), (2, 1, 1)])
    ranges, equal = q._start()
    assert equal and ranges[2][1] > 40

    p = Plot()
    for f, start in ((lambda x, y: [-y, x], (3, 0)), (lambda t, x, y: [-y, x], (3, 0)),
                     (VectorField(lambda x, y: -y, lambda x, y: x), Vector(3, 0)),
                     (lambda t, x, y, dx, dy: [-x, -y], (3, 0, 0, 3))):
        layer = p.trajectory(f, start, t=(-2, 5))
        points = drawn(layer, FLAT)
        assert all(abs(x * x + y * y - 9) < 1e-3 for x, y in points)
        assert abs(points[0][1] + 3 * float(sin(2))) < 1e-4 and dots(layer) == {(3, 0): True}
    late = p.trajectory(lambda t, x, y: [1, t], (0, 0), t=(0, 4), t0=2)
    assert abs(drawn(late, FLAT)[-1][1] - 6) < 1e-5
    stiff = p.trajectory(lambda x, v: [v, 5000 * (1 - x * x) * v - x], (2, 0), t=(0, 9000))
    assert "note" in stiff.points(FLAT, _Bytes()) and "note" not in late.points(FLAT, _Bytes())

    r = Plot()
    field, slopes = r.field(lambda x, y: [y, -x]), r.slopes(lambda x, y: x - y)
    field.add(1, 0).add(2, 0)
    slopes.add(0, 1)
    assert [l.kind for l in r.layers] == ["field", "slopes", "trajectory", "solution"]
    assert len(r.layers[2].starts) == 2
    assert all(abs(y - (x - 1 + 2 * float(exp(-x)))) < 1e-3 for x, y in drawn(r.layers[3], FLAT) if x > -1)


# ---- axes ----

def test_scaled_axes():
    p = Plot()
    p.scale(x=log, y=(2, sqrt))
    axes = p._axes_now()
    view = {"ranges": [(-2.0, 3.0), (0.0, 20.0)], "size": [1000, 600], "rough": False, "axes": axes}
    close = lambda a, b: abs(a - b) < 1e-3 * (1 + abs(b))
    # At x = 100 the axis says 2, and y = 3*100 is at 2*sqrt(300).
    points = [q for q in drawn(p.function(lambda x: 3 * x), view) if q]
    assert all(close(y, 2 * (3 * 10**x) ** 0.5) for x, y in points if y < 100)
    points = [q for q in drawn(p.function(lambda x: 3 * x, x=(1, 100)), view) if q]
    assert abs(points[0][0]) < 1e-5 and abs(points[-1][0] - 2) < 1e-5
    points = drawn(p.points([1, 100, -5], [4, 9, 1]), view)
    assert close(points[0][1], 4) and close(points[1][0], 2) and close(points[1][1], 6) and points[2] is None
    points = [q for q in drawn(p.implicit(lambda x, y: x * y, 10), view) if q]
    assert points and all(close(10**x * (y / 2) ** 2, 10) for x, y in points)
    points = [q for q in drawn(p.parametric(lambda t: [t, t**2], t=(1, 5)), view) if q]
    assert all(close(2 * 10**x, y) for x, y in points)
    assert dots(p.function(floor), dict(view, ranges=[(0.0, 1.0), (0.0, 20.0)]))[round(float(log(4)), 5), 4.0] is True
    [(about, values)] = picture(p.heatmap(lambda x, y: x), view)
    n = about["counts"][0]
    (a, b), _ = about["box"]
    assert close(values[n // 2], 10 ** (a + (n // 2 + 0.5) * (b - a) / n))
    assert [axis.name("x") for axis in p._scales] == ["log(x)", "2*sqrt(x)"]

    k = p.slider("k", 3, 1, 9)
    p.scale(x=k, y=lambda y: exp(y) + 1)
    assert [axis.name("y") for axis in p._scales] == ["k*y", "exp(y) + 1"]
    k.value = 5
    assert p._axes_now().shown(0, 2) == 10 and abs(p._axes_now().number(0, 10) - 2) < 1e-14
    p.scale(x=1, y=1)
    assert p._scales == [None, None]
    q = Plot(3, x=(0, 2))
    q.scale(z=log)
    for x, y, z in (place for place, _ in drawn(q.function(lambda x, y: exp(x)), dict(SPACE, axes=q._axes_now()))[0]):
        assert abs(z - x * 0.4342945) < 1e-5
    for wrong in (0, -1, sin, tan, lambda x: 1 / x, lambda x: 5, (2, 3, 4)):
        raises((ValueError, TypeError), p.scale, wrong)
    raises(ValueError, p.scale, z=2)


# ---- sliders ----

def test_sliders():
    p = Plot()
    a = p.slider("a", 2, low=0, high=5)
    b = p.slider("b", 0.5)
    assert (a + 1, 1 + a, a - b, a * b, 6 / a, a ** 2, 2 ** a, -a, abs(a), a % 2) == (3, 3, 1.5, 1, 3, 4, 4, -2, 2, 0)
    assert a > b and a == 2 and a < 3 and not a < 1 and a.sqrt() == sqrt(2) and sin(a) == sin(2)
    assert Num(a) == 2 and float(a) == 2 and Vector(a, 1)[0] == 2 and round(a) == 2
    f = p.function(lambda x: sin(a * x) + b)
    slope = p.function(derivative(lambda x: sin(a * x) + b))
    special = p.function(lambda x: digamma(a * x))
    choice = p.function(lambda x: a * x if x > b else b)
    assert f.function.fast and slope.function.fast
    assert not special.function.fast and not choice.function.fast
    assert f.text() == "sin(a*x) + b" and special.text() == "digamma(a*x)"
    for value in (2, 3.5):
        a.value = value
        at = lambda layer, x: floats(layer.function.drawer.values(
            array("d", [x]).tobytes(), 1, layer.function.slider_values()), "d")[1]
        assert abs(at(f, 0.3) - float(sin(value * 0.3) + 0.5)) < 1e-12
        assert abs(at(slope, 0.3) - float(value * cos(value * 0.3))) < 1e-12
        assert abs(at(special, 0.3) - float(digamma(value * 0.3))) < 1e-9
        assert abs(at(choice, 0.7) - value * 0.7) < 1e-12 and at(choice, 0.2) == 0.5
    late = p.slider("c", 1)                          # doesn't upset the functions before it
    assert abs(at(f, 0.3) - float(sin(3.5 * 0.3) + 0.5)) < 1e-12
    dot = p.points([(late, a)])
    assert max(abs(v - w) for v, w in zip(drawn(dot, FLAT)[0], (1, 3.5))) < 1e-5
    turn = p.parametric(lambda t: [cos(t), sin(t)], t=(0, late))
    assert abs(drawn(turn, FLAT)[-1][0] - float(cos(1))) < 1e-5


def test_mistakes():
    p, q = Plot(), Plot(3)
    a = p.slider("a", 1)
    raises(ValueError, p.slider, "a")
    raises(ValueError, p.slider, "b", 5, 0, 1)
    raises(ValueError, p.slider, "not a name")
    raises(ValueError, Plot, 4)
    raises(ValueError, p.function, lambda x, y: x)
    raises(ValueError, q.function, lambda x: x)
    raises(ValueError, q.function, lambda x, y: a * x)            # a slider of another plot
    raises(ValueError, p.function, lambda x: [x, x])
    raises(ValueError, p.parametric, lambda t: [t, t, t])
    raises(ValueError, p.parametric, lambda t: [t, t], (1, 0))
    raises(ValueError, p.function, UnknownFunction("f"))
    raises(NameError, p.parametric, lambda t: [t, nonsense(t)])   # noqa: F821
    raises(TypeError, p.function, 3)
    raises(TypeError, p.function, sin, colour="red")
    raises(ValueError, p.function, sin, dash="wavy")
    raises(ValueError, p.points, [1, 2], [1])
    raises(ValueError, p.points, [])
    raises(TypeError, p.settings, gird=False)
    raises(ValueError, p.view, (3, 2))
    raises(ValueError, p.implicit, sin)
    raises(ValueError, p.implicit, lambda x, y: x, sin)
    raises(ValueError, p.contours, lambda x, y: x, levels=[])
    raises(ValueError, p.contours, lambda x, y: x, levels=0)
    raises(ValueError, p.heatmap, [[1, 2], [3]])
    raises(ValueError, p.heatmap, [])
    raises(ValueError, p.heatmap, lambda x, y: x, at=(0, 0, 0))
    raises(ValueError, p.heatmap, lambda x, y: x, limits=(2, 1))
    raises(TypeError, p.heatmap, lambda x, y: x, show="cloud")
    raises(ValueError, q.heatmap, lambda x, y: x, show="cloud")
    raises(ValueError, q.heatmap, lambda x, y, z: x, at=(None,) * 3)
    raises(ValueError, q.function, lambda x, y: x, color_by=sin)
    raises(ValueError, p.function, sin, color_by=sin)
    raises(ValueError, p.field, lambda x, y: x)
    raises(ValueError, p.field, lambda x, y, z: [x, y, z])
    raises(ValueError, q.slopes, lambda x, y: x)
    raises(ValueError, p.field, lambda x, y: [x, y], density=0)
    raises(ValueError, p.solution, lambda t, y: y, 1)
    raises(ValueError, p.solution, lambda t, y: y, (0, 1, 2))
    raises(ValueError, p.solution, lambda t, x, y, z: [x, y], (0, 1, 2, 3))
    raises(ValueError, p.solution, lambda t, y: y, [(0, 1), (0, 1, 2)])
    raises(ValueError, q.solution, lambda t, x, y: [x, y], (0, 1, 2))
    raises(ValueError, p.trajectory, lambda x, y, z: [x, y, z], (1, 1, 1))
    raises(ValueError, p.trajectory, lambda x, y: [x, y], (1, 1), t=(0, 5), t0=9)
    raises(ValueError, p.trajectory, lambda x, y: [x, a.name], (1, 1))
    assert not p.layers and not q.layers


def test_start_and_fit():
    p = Plot()
    p.function(sin)
    assert p._start() == ([(-10, 10), None], True)
    p.points([100, 200], [5, 9])
    (x, y), equal = p._start()
    assert 90 < x[0] < 100 and 200 < x[1] < 210 and y[0] < 0 and y[1] > 9 and not equal
    q = Plot(3)
    q.parametric(lambda u, v: [cos(u) * sin(v), sin(u) * sin(v), cos(v)], v=(0, pi()))
    ranges, equal = q._start()
    assert equal and all(-1.2 < a < -0.9 and 0.9 < b < 1.2 for a, b in ranges)
    r = Plot(3, x=(0, 1), y=(0, 1))
    r.function(lambda x, y: x + y)
    assert r._start()[0][:2] == [(0, 1), (0, 1)] and -0.2 < r._start()[0][2][0] < 0
    s = Plot()
    s.function(lambda x: 100 * x)
    low, high = s._fitted([(0.0, 1.0), (0.0, 1.0)])[0][1]
    assert low < 1 and high > 99


# ---- the server and the page ----

def ask(address, body=None, host=None):
    request = urllib.request.Request(address, None if body is None else json.dumps(body).encode())
    if host:
        request.add_header("Host", host)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=20) as answer:
        return answer.read()


def refused(*args, **options):
    try:
        ask(*args, **options)
    except urllib.error.HTTPError as problem:
        return problem.code
    raise AssertionError("that should have been refused")


def test_server():
    p = Plot(title="<b>")
    a = p.slider("a", 1, 0, 5)
    p.function(lambda x: a * x)
    p.points([1], [2])
    p.show(wait=False, browser=False)
    try:
        address = p._server.address
        assert p._server.server_address[0] == "127.0.0.1"
        for name, start in (("", b"<!DOCTYPE"), ("main.js", b"//"), ("style.css", b":root")):
            assert ask(address + name).startswith(start), name
        assert refused(address.replace(p._server.key, "guess")) == 404
        assert refused(address + "about", {}, host="evil.example") == 404
        assert refused(address + "../server.py") == 404
        assert refused(address + "points", {"ranges": [[1, 0], [0, 1]], "layers": []}) == 500
        about = json.loads(ask(address + "about", {}))
        assert about["settings"]["title"] == "<b>" and about["sliders"][0]["value"] == 1
        view = {"ranges": [[-1, 1], [-1, 1]], "size": [100, 100], "rough": False, "layers": [0, 1, 7],
                "sliders": {"a": 3, "other": 5}}
        data = ask(address + "points", view)
        length = struct.unpack("<I", data[:4])[0]
        parts = json.loads(data[4:4 + length])
        assert [part["layer"] for part in parts] == [0, 1, -1] and length % 4 == 0
        start, size = parts[0]["points"]
        points = floats(data[4 + length + start:][:size])
        assert abs((points[-1] - points[1]) / (points[-2] - points[0]) - 3) < 1e-4
        assert a.value == 3
        ask(address + "scale", {"axis": 0, "f": "log", "factor": 2})
        about = json.loads(ask(address + "about", {}))
        assert about["scales"][0] == {"factor": 2, "f": "log", "plain": "x", "name": "2*log(x)"} and about["settings"]["x_label"] == "2*log(x)"
        assert refused(address + "scale", {"axis": 0, "f": "exec", "factor": 2}) == 500
        ask(address + "scale", {"axis": 0, "f": None, "factor": 1})
        p.slopes(lambda x, y: x - y)
        ask(address + "scale", {"axis": 0, "f": "exp", "factor": 1})
        assert [l["places"] for l in json.loads(ask(address + "about", {}))["layers"]] == [False, False, True]
        assert abs(json.loads(ask(address + "add", {"layer": 2, "place": [1, 3]}))[0]) < 1e-12
        assert abs(p.layers[-1].starts[0][1] - 3) < 1e-12
        p.scale(x=1)
        p.remove(p.layers[-1])
        ranges = json.loads(ask(address + "fit", {"ranges": [[-1, 1], [-1, 1]]}))
        ranges = ranges["ranges"]
        assert ranges[0][0] < 1 < ranges[0][1]
    finally:
        p.close()
    raises(urllib.error.URLError, ask, address)


# ---- coordinates and complex functions ----

def colors(layer, view):
    """The numbers that the page colors: for each place, the values there."""
    out = _Bytes()
    about = layer.points(view, out)
    picture, width = about.get("paint") or about["pictures"][0], about["width"]
    start, length = picture["values"]
    values = floats(b"".join(out.pieces)[start:start + length])
    (a, b), (low, high) = picture["box"]
    columns, rows = picture["counts"]
    assert len(values) == columns * rows * width
    for k in range(0, len(values), width * max(1, columns * rows // 300)):
        j, i = divmod(k // width, columns)
        yield a + (b - a) * (i + 0.5) / columns, low + (high - low) * (j + 0.5) / rows, values[k:k + width]


def test_gamma_and_zeta():
    """The versions with floats, against the exact ones."""
    rng = random.Random(8)
    for f, ranges in ((gamma, ((-8, 8, 6), (-60, 60, 2), (-3, 3, 50))),
                      (zeta, ((-15, 15, 10), (0, 1, 100), (-3, 3, 1)))):
        flat = _Function(lambda x, y: [real(f(x + I * y)), imag(f(x + I * y))], 2, 2, {})
        line_ = _Function(f, 1, 1, {})
        assert flat.fast and line_.fast
        for a, b, high in ranges:
            places = [(rng.uniform(a, b), rng.uniform(-high, high)) for _ in range(12)]
            found = floats(flat.drawer.values(array("d", [v for p in places for v in p]).tobytes(), 2, []), "d")
            for k, (x, y) in enumerate(places):
                right = f(Num(x) + I * Num(y))
                assert abs(Num(found[2 * k]) + I * Num(found[2 * k + 1]) - right) < abs(right) * 1e-11, (f, x, y)
            found = floats(line_.drawer.values(array("d", [x for x, _ in places]).tobytes(), 1, []), "d")
            assert all(abs(v / float(f(Num(x))) - 1) < 1e-11 for v, (x, _) in zip(found, places))
    values = floats(_Function(gamma, 1, 1, {}).drawer.values(array("d", [-2, 0, 5, 200]).tobytes(), 1, []), "d")
    assert values[2] == 24 and all(values[k] != values[k] for k in (0, 1, 3))
    values = floats(_Function(zeta, 1, 1, {}).drawer.values(array("d", [1, 0, -4]).tobytes(), 1, []), "d")
    assert values[0] != values[0] and abs(values[1] + 0.5) < 1e-14 and values[2] == 0


def test_coordinate_systems():
    """Going there and back gives the same point, and the ranges have everything."""
    rng = random.Random(4)
    for name, (_, _, _, _, sized) in _SYSTEMS.items():
        c = Coordinates(name, a=2) if sized else Coordinates(name)
        for _ in range(8):
            p = [Num(rng.uniform(-3, 3)) for _ in range(c.dimensions)]
            q = c.find(*p)
            assert all(abs(a - b) < 1e-40 for a, b in zip(c(*q), p)), name
            for v, (low, high) in zip(q, c.ranges.values()):
                assert name == "log-polar" or float(v) >= float(low) - 1e-12, name
    assert Coordinates("spherical")(1, 0, 0) == Vector([0, 0, 1])
    assert Coordinates("spherical-math")(1, 0, pi() / 2)[0] == 1
    assert Coordinates("elliptic").find(0, 0)[0] == 0
    skew = Coordinates(lambda u, v: [u + v, v], u=(0, 1))
    assert skew.ranges["u"] == (0, 1) and skew(1, 2) == Vector([3, 2])
    raises(ValueError, skew.find, 1, 2)
    raises(ValueError, skew, 1)
    raises(ValueError, Coordinates, "round")
    raises(ValueError, Coordinates, "elliptic", a=0)
    raises(TypeError, Coordinates, skew, x=(0, 1))
    raises(TypeError, Coordinates, "polar", x=(0, 1))
    assert Coordinates(lambda z: z**2)(1, 2) == Vector([-3, 4])


def test_atan2_is_fast():
    """It needs no complex numbers in C++, but gives the same as with them."""
    f = _Function(lambda x, y: atan2(y, x), 2, 1, {})
    assert f.fast
    places = [(1, 2), (-1, 2), (-1, -2), (-1, 0), (0, 0), (0, -3), (-1, -0.0)]
    found = floats(f.drawer.values(array("d", [v for p in places for v in p]).tobytes(), 2, []), "d")
    for (x, y), v in zip(places, found):
        assert abs(v - float(atan2(y, x))) < 1e-15


def test_polar():
    p = Plot()
    a = p.slider("a", 1)
    heart = p.polar(lambda theta: a + cos(theta))
    assert repr(heart) == "<curve r = a + cos(theta)>"
    for value in (1, 2):
        a.value = value
        points = [q for q in drawn(heart, FLAT) if q]
        assert len(points) > 500 and max(x for x, _ in points) > value + 0.99
        for x, y in points[::20]:
            r = (x * x + y * y)**0.5
            assert abs(r * r - value * r - x) < 1e-4
    raises(ValueError, p.polar, sin, r=(0, 1))
    raises(ValueError, p.polar, lambda r, theta: r)
    raises(ValueError, p.spherical, lambda theta, phi: 1)
    # 1/sin(theta) is the line y = 1, however far it goes.
    line_ = p.polar(lambda theta: 1 / sin(theta))
    assert all(abs(q[1] - 1) < 1e-3 for q in drawn(line_, FLAT) if q and abs(q[0]) < 10)
    assert max(abs(v) for v in p.layers[1].some_points([None, None], p._axes_now())[0]) < 30
    p = Plot(3)
    ground = p.polar(lambda r, theta: r**2, r=(0, 2))
    assert repr(ground) == "<surface z = r^2>"
    assert all(abs(x * x + y * y - z) < 1e-4 and z < 4.001 for (x, y, z), _ in drawn(ground, SPACE)[0])


def test_other_coordinates():
    p = Plot(3)
    ball = p.spherical(lambda theta, phi: 2)
    assert all(abs(x * x + y * y + z * z - 4) < 1e-4 for (x, y, z), _ in drawn(ball, SPACE)[0])
    for swap, height in ((False, lambda theta, phi: 2 * cos(theta)), (True, lambda theta, phi: 2 * cos(phi))):
        egg = p.spherical(height, swap=swap)              # a ball around (0, 0, 1), or two
        assert all(abs(x * x + y * y + (abs(z) - 1)**2 - 1) < 1e-4 for (x, y, z), _ in drawn(egg, SPACE)[0])
    pipe = p.cylindrical(lambda theta, z: 2 + sin(z), z=(-3, 3))
    for (x, y, z), _ in drawn(pipe, SPACE)[0][::50]:
        assert abs((x * x + y * y)**0.5 - 2 - float(sin(z))) < 1e-4 and abs(z) < 3.001
    ring = p.in_coordinates("toroidal", lambda sigma, phi: 1, gives="tau")
    radius, thick = float(cosh(1) / sinh(1)), float(1 / sinh(1))
    for (x, y, z), _ in drawn(ring, SPACE)[0][::50]:
        assert abs(((x * x + y * y)**0.5 - radius)**2 + z * z - thick**2) < 1e-4
    coil = p.parametric(lambda t: [2, t, t / 5], t=(-10, 10), coordinates="cylindrical")
    points = [q for q in drawn(coil, SPACE) if q]
    assert all(abs(x - 2 * float(cos(5 * z))) < 1e-4 for x, _, z in points[::20])
    raises(ValueError, p.in_coordinates, "spherical", sin)
    raises(ValueError, p.in_coordinates, "spherical", lambda a, b: 1, gives="x")
    raises(ValueError, p.in_coordinates, "spherical", lambda a, b: 1, r=(0, 1))

    p = Plot()
    raises(ValueError, p.in_coordinates, "spherical", lambda a, b: 1)
    leaf = p.implicit(lambda r, theta: r**2, lambda r, theta: 9 * cos(2 * theta), coordinates="polar")
    assert repr(leaf) == "<equation r^2 = 9*cos(2*theta)>"
    points = [q for q in drawn(leaf, FLAT) if q]
    assert len(points) > 100 and all(
        abs((x * x + y * y)**2 - 9 * (x * x - y * y)) < 0.5 for x, y in points)
    # r = theta: one turn, without a false line where theta starts again.
    spiral = p.implicit(lambda r, theta: r - theta, coordinates="polar")
    assert not any(q and 0.5 < q[0] < 6 and abs(q[1]) < 0.01 for q in drawn(spiral, FLAT)[5:-5])
    heat = p.heatmap(lambda r, theta: r * sin(theta), coordinates="polar")
    out = _Bytes()
    picture = heat.points(FLAT, out)["pictures"][0]
    values, (columns, rows) = floats(b"".join(out.pieces)), picture["counts"]
    low, high = picture["box"][1]
    assert all(abs(values[j * columns + 7] - (low + (high - low) * (j + 0.5) / rows)) < 1e-4
               for j in range(rows))
    raises(ValueError, p.heatmap, [[1, 2]], coordinates="polar")
    raises(ValueError, p.heatmap, lambda u, v: u, coordinates=lambda u, v: [u + v, v])
    whirl = p.field(lambda r, theta: [0, 1 / r], coordinates="polar")
    same = p.field(lambda x, y: [-y / (x * x + y * y), x / (x * x + y * y)])
    for one, other in zip(arrows(whirl, FLAT), arrows(same, FLAT)):
        one, other = (list(place) + way + [size] for place, way, size in (one, other))
        assert all(abs(a - b) < 1e-3 for a, b in zip(one, other)), (one, other)
    dots_ = p.points([1, 2], [0, pi() / 2], coordinates="polar")
    assert [round(v, 9) for c in dots_.some_points([None, None], p._axes_now()) for v in c] == [1, 0, 0, 2]


def test_grid_lines():
    p = Plot()
    squares = p.grid_lines(lambda z: z**2, x=(0, 2), y=(0, 2), lines=4)
    out = _Bytes()
    about = squares.points(FLAT, out)
    data = b"".join(out.pieces)
    assert len(about["curves"]) == 10
    start, length = about["curves"][2]                     # y = 1: x = t**2 - 1, y = 2t
    points = floats(data[start:start + length])
    for x, y in list(zip(points[::2], points[1::2]))[::10]:
        x, y = (v / s + c for v, s, c in zip((x, y), about["scale"], about["center"]))
        assert x != x or abs(y * y / 4 - 1 - x) < 1e-3

    def odd(u, v):
        return [u, v if v > 0 else -v]
    assert len(p.grid_lines(odd, lines=3).points(FLAT, _Bytes())["curves"]) == 8
    assert len(Plot(3).grid_lines("spherical", lines=2).points(SPACE, _Bytes())["curves"]) == 27


def test_complex_curves():
    p = Plot()
    curve = p.parametric(lambda t: exp(I * t) + exp(3 * I * t) / 2)
    assert repr(curve) == "<curve exp(I*t) + exp(3*I*t)/2>"
    points = [q for q in drawn(curve, FLAT) if q]
    assert abs(points[0][0] - 1.5) < 1e-4 and max(y for _, y in points) < 1.51
    path = p.parametric(circle(1, 2))
    assert all(abs((x - 1)**2 + y * y - 4) < 1e-4 for x, y in drawn(path, FLAT))
    both = p.parametric(arc(0, 1, 0, pi()) + line(-1, 1))
    points = [q for q in drawn(both, FLAT) if q]
    assert all(abs(y) < 1e-4 or abs(x * x + y * y - 1) < 1e-4 for x, y in points)
    spring = Plot(3).parametric(lambda t: exp(I * t), t=(0, 4))
    assert all(abs(x - float(cos(t))) < 1e-4 for x, _, t in drawn(spring, SPACE)[::50])


def test_domain_coloring():
    def f(z):
        return (z**2 - 1) / (z**2 + 1)
    p = Plot()
    assert repr(p.domain_coloring(f)) == "<domain (z^2 - 1)/(z^2 + 1)>"
    assert p._start()[0] == [(-3.0, 3.0), (-3.0, 3.0)]
    for x, y, (re, im) in colors(p.layers[0], FLAT):
        right = complex(f(complex(x, y)))
        assert abs(complex(re, im) - right) < 1e-3 * max(1, abs(right))
    mine = p.domain_coloring(f, coloring=lambda w: [abs(w), real(w), 1])
    for x, y, rgb in colors(mine, FLAT):
        assert abs(rgb[0] - abs(f(complex(x, y)))) < 1e-3 * max(1, rgb[0]) and rgb[2] == 1
    mine.style(coloring="tiles")
    assert len(next(colors(mine, FLAT))[2]) == 2
    slow = p.domain_coloring(lambertw, x=(0, 1), y=(0, 1), detail=0.3)
    for x, y, (re, im) in list(colors(slow, dict(FLAT, rough=True)))[::9]:
        w = complex(re, im)
        assert abs(w * complex(exp(Num(w))) - complex(x, y)) < 1e-4
    raises(ValueError, p.domain_coloring, lambda x, y: x)
    raises(ValueError, p.domain_coloring, f, coloring="pretty")
    raises(TypeError, p.domain_coloring, f, surface="size")
    raises(ValueError, p.layers[0].style, coloring="custom")

    p, seen = Plot(3), dict(SPACE, ranges=[(-2.0, 2.0)] * 3)
    heights = {"size": abs, "log": lambda w: float(ln(1 + abs(w))), "real": lambda w: w.real,
               "imag": lambda w: w.imag, "flat": lambda w: 0}
    layer = p.domain_coloring(f)
    for kind, height in heights.items():
        layer.style(surface=kind)
        for (x, y, z), _ in drawn(layer, seen)[0][::999]:
            if abs(z) < 5:
                assert abs(z - height(f(complex(x, y)))) < 1e-2, kind
    layer.style(surface="sphere")
    assert all(abs(x * x + y * y + z * z - 1) < 1e-4 for (x, y, z), _ in drawn(layer, seen)[0])
    for around, up, (re, im) in colors(layer, seen):
        z = complex(Num(sin(up / 2) / cos(up / 2)) * exp(I * around))
        assert abs(complex(re, im) - f(z)) < 1e-2 * max(1, abs(f(z)))


def test_what_the_page_hears():
    """The polar grid and the names of the axes, that depend on what is shown."""
    p = Plot()
    p.polar(sin)
    p.show(wait=False, browser=False)

    def settings():
        return json.loads(ask(p._server.address + "about", {}))["settings"]
    try:
        assert settings()["polar_grid"] is True
        p.settings(polar_grid=False)
        assert settings()["polar_grid"] is False
        p.settings(polar_grid=None)
        p.function(sin)
        assert settings()["polar_grid"] is False
        p.layers.clear()
        p.domain_coloring(sin)
        assert (settings()["x_label"], settings()["y_label"]) == ("Re", "Im")
        p.settings(x_label="u")
        assert settings()["x_label"] == "u"
    finally:
        p.close()


def find_browser():
    names = ("chrome", "google-chrome", "chromium", "chromium-browser", "msedge")
    places = [shutil.which(name) for name in names]
    places += [os.path.join(os.environ.get(root, ""), "Google", "Chrome", "Application", "chrome.exe")
               for root in ("PROGRAMFILES", "PROGRAMFILES(X86)")]
    places.append("/opt/pw-browsers/chromium")
    return next((p for p in places if p and os.path.isfile(p)), None)


def open_pages(*plots):
    """Open these plots in Chrome, if there is one, and ask each page how it went.

    On a busy computer the first start of Chrome can be slow, and on Windows a part of it can crash then, so that it
    forgets the page. So if the server hasn't heard from it after 90 seconds, Chrome starts again, up to twice. Once it
    has asked for something, the page has a minute. If that isn't enough, the error tells how far it came."""
    browser = find_browser()
    if browser is None:
        print("   (no Chrome here, so the page isn't tested)")
        return
    for p in plots:
        for last in (False, False, True):
            if open_page(browser, p, last):
                break
            print("   (Chrome didn't get to the page, so it starts again)")


def open_page(browser, p, last):
    """Open one plot, and see that the page has all of it. False if Chrome never came, unless it is the last try."""
    p.show(wait=False, browser=False)
    folder, server, asked = tempfile.mkdtemp(), p._server, []      # asked: when the page wanted something
    usual, start = server.process_request, time.monotonic()
    server.process_request = lambda *given: (asked.append(time.monotonic() - start), usual(*given))
    words = open(os.path.join(folder, "words.txt"), "w+b")
    chrome = subprocess.Popen(
        [browser, "--headless=new", "--no-sandbox", "--no-first-run", "--no-proxy-server",
         "--enable-logging=stderr", "--enable-unsafe-swiftshader", "--remote-debugging-port=0", f"--user-data-dir={folder}",
         server.address], stdout=subprocess.DEVNULL, stderr=words)
    try:
        while (server.news is None or not server.open_pages) and time.monotonic() - start < (asked[0] + 60 if asked else 90):
            time.sleep(0.1)
        if not asked and not last:
            return False
        if server.news != {"layers": len(p.layers)} or server.open_pages != 1:
            words.seek(0)
            came = f"it asked {len(asked)} times, from {asked[0]:.1f} s to {asked[-1]:.1f} s" if asked else "it never asked for anything"
            raise AssertionError(f"the page said {server.news} after {time.monotonic() - start:.0f} s, {server.open_pages} are open, "
                                 f"{came}, Chrome's exit code is {chrome.poll()}, and it wrote:\n"
                                 + words.read()[-3000:].decode("utf-8", "replace"))
        return True
    finally:
        chrome.terminate()
        chrome.wait(30)
        words.close()
        p.close()
        shutil.rmtree(folder, ignore_errors=True)


def test_page_in_a_browser():
    """Both kinds of plot, with everything in them."""
    flat, space = Plot(), Plot(3)
    a = flat.slider("a", 2)
    flat.function(lambda x: sin(a * x))
    flat.points([1, 2], [3, 4])
    space.function(lambda x, y: x * y)
    space.parametric(lambda t: [cos(t), sin(t), t])
    flat.heatmap(lambda x, y: x * y)
    flat.contours(lambda x, y: x * y, filled=True)
    flat.function(floor)
    flat.scale(y=2)
    flat.field(lambda x, y: [y, -x])
    flat.slopes(lambda x, y: x).add(0, 1)
    space.field(lambda x, y, z: [y, -x, 1])
    space.trajectory(lambda x, y, z: [y, -x, 1], (1, 0, 0), t=(0, 5))
    space.heatmap(lambda x, y, z: x * y * z)
    space.heatmap(lambda x, y, z: x * y * z, show="cloud")
    space.contours(lambda x, y, z: x * y * z)
    space.function(lambda x, y: x, color_by=lambda x, y: y)
    space.domain_coloring(lambda z: z**2, surface="sphere")
    space.domain_coloring(gamma, mesh=4)
    space.grid_lines("spherical", lines=3)
    round_, plane = Plot(), Plot()
    round_.polar(lambda theta: 1 + cos(theta))
    for coloring in ("phase", "rings", "tiles", "lines", "checkerboard", "brightness", lambda w: [abs(w), 0, 1]):
        plane.domain_coloring(lambda z: (z**2 - 1)/(z**2 + 1), coloring=coloring)
    plane.grid_lines(lambda z: z**2)
    open_pages(flat, space, round_, plane)


if __name__ == "__main__":
    run(globals())
