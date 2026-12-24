"""Fractals: the Mandelbrot set, Julia sets, the Burning Ship, Newton's method, own formulas, and their paths.

Run: python tests/test_fractals.py [names of tests]   (needs the C++ core)
"""

import json
import os
import tempfile
from array import array
from math import hypot, isclose, log, pi as PI, sqrt as fsqrt

from checks import raises, run
from test_plotting import ask, open_pages

from ashmath import conjugate, cos, gamma, I, imag, lambertw, log as log10, Num, Plot, sin
from ashmath.plotting.axes import _DeepAxes
from ashmath.plotting.layers import _Bytes
from ashmath.plotting.server import _deep_points

VIEW = {"ranges": [(-2.0, 2.0), (-2.0, 2.0)], "size": [400, 400], "rough": False}


def told(layer, view=VIEW):
    """What the page gets about a fractal, and a function for the values nearest to a place."""
    out = _Bytes()
    about = layer.points(dict(view), out)
    data = b"".join(out.pieces)
    picture, = about["pictures"]
    (columns, rows), (start, length) = picture["counts"], picture["values"]
    values, width = array("f", data[start:start + length]), about["width"]
    (a, b), (low, high) = picture["box"]
    assert len(values) == columns * rows * width

    def at(x, y):
        """The place in the middle of that cell, and its values."""
        i, j = int((x - a) / (b - a) * columns), int((y - low) / (high - low) * rows)
        k = (j * columns + i) * width
        return complex(a + (b - a) * (i + 0.5) / columns, low + (high - low) * (j + 0.5) / rows), values[k:k + width]
    return about, at


PLACES = [(x / 7, y / 7) for x in range(-13, 14, 2) for y in range(-13, 14, 3)]


def test_known_places():
    _, at = told(Plot().mandelbrot())
    for x, y in [(0, 0), (-1, 0.01), (-0.12, 0.74), (0.2, 0.2), (-1.3, 0.01)]:
        assert at(x, y)[1][0] == -1, (x, y)
    for x, y in [(1, 0), (0.3, 0.7), (-1.9, 0.3), (1.9, 1.9)]:
        assert at(x, y)[1][0] >= 1, (x, y)
    # 0, 1, 2, 5: at c = 1 it's above 2 after 3 steps
    p = Plot()
    m, out = p.mandelbrot(), _Bytes()
    m._style["detail"] = 1
    about, near = told(m, dict(VIEW, ranges=[(1 - 1e-9, 1 + 1e-9), (-1e-9, 1e-9)]))
    assert near(1 + 1e-10, 1e-10)[1][0] in (2, 3)
    # The Julia set of 0 is the circle.
    _, at = told(Plot().julia(0))
    for x, y in PLACES:
        place, (steps, _) = at(x, y)
        assert (steps == -1) == (abs(place) < 1), place


def steps_in_python(layer, z, most):
    path = layer.path(z, most)
    c = layer.now()[1] if layer.fixed else z
    limit = max(2, 2 ** (1 / (layer.now()[0] - 1)))
    return next((k for k, w in enumerate(path) if abs(w) > limit and abs(w) >= abs(c) * (1 - 1e-15)), -1)


def test_cpp_and_python_agree():
    c = -0.4 + 0.6 * I
    for name, inputs in [("mandelbrot", {}), ("mandelbrot", {"power": 3}), ("mandelbrot", {"power": 2.5}),
                         ("mandelbrot", {"start": (0.1, 0.2)}), ("julia", {"c": c}), ("julia", {"c": c, "power": 5}),
                         ("julia", {"c": 3}), ("burning_ship", {}), ("burning_ship", {"upright": False}),
                         ("burning_ship", {"c": c, "power": 3})]:
        layer = getattr(Plot(), name)(max_steps=40, **inputs)
        _, at = told(layer)
        for x, y in PLACES:
            place, (steps, _) = at(x, y)
            assert steps == steps_in_python(layer, place, 40), (name, inputs, place, steps)


def test_ship_is_turned_around():
    up, down = (told(Plot().burning_ship(upright=u))[1] for u in (True, False))
    for x, y in PLACES:
        assert up(x, y)[1][0] == down(x, -y - 1e-9)[1][0]
    assert up(-1.0, 0.7)[1][0] == -1 or up(-0.5, 0.5)[1][0] == -1


def test_smooth_steps():
    """The fraction must not jump where the whole number does."""
    for layer in [Plot().mandelbrot(), Plot().mandelbrot(power=4), Plot().julia(0.3), Plot().burning_ship()]:
        view = dict(VIEW, ranges=[(1.2, 1.9), (0.8, 1.5)])
        _, at = told(layer, view)
        row = [at(1.2 + 0.7 * k / 400, 1.1)[1] for k in range(400)]
        assert len({v[0] for v in row}) > 1, layer
        assert max(abs(v[1] - w[1]) for v, w in zip(row, row[1:])) < 0.05, layer


def test_distance():
    # The Julia set of 0 is the circle, and this estimate is |z| ln|z|, right close to it.
    about, at = told(Plot().julia(0, coloring="distance"))
    for x, y in [(1.2, 0), (0.8, 0.9), (-1.5, 1)]:
        place, values = at(x, y)
        assert isclose(values[2], abs(place) * log(abs(place)), rel_tol=1e-5)
    assert at(0.1, 0.1)[1][2] == 0 and isclose(about["pixel"], 0.01)
    # Elsewhere it must follow the slope of the smooth steps: d = ln 2**(v - n) / (slope of it).
    for layer in [Plot().mandelbrot(coloring="distance", power=3), Plot().burning_ship(coloring="distance"),
                  Plot().burning_ship(coloring="distance", c=(-0.3, 0.4), upright=False),
                  Plot().julia((0.3, 0.5), coloring="distance", power=2.5)]:
        power, size = layer.now()[0], 1e-4
        x, y = 1.1, 1.3
        view = dict(VIEW, ranges=[(x - size, x + size), (y - size, y + size)])
        _, at = told(layer, view)
        step = size / 2
        across = at(x + step, y)[1][1] - at(x - step, y)[1][1]
        along = at(x, y + step)[1][1] - at(x, y - step)[1][1]
        steep = hypot(across, along) / (2 * step) * log(power)        # of ln(ln|z|)
        assert isclose(at(x, y)[1][2], 1 / steep, rel_tol=0.02), layer


def test_traps():
    for trap, far in [("point", abs), ("cross", lambda z: min(abs(z.real), abs(z.imag))), ("circle", lambda z: abs(abs(z) - 1))]:
        for layer in [Plot().julia((-0.4, 0.6), coloring="trap", trap=trap, max_steps=30),
                      Plot().mandelbrot(coloring="trap", trap=trap, max_steps=30)]:
            _, at = told(layer)
            for x, y in PLACES[::5]:
                place, (steps, _, nearest) = at(x, y)
                path = layer.path(place, 30 if steps < 0 else int(steps))
                assert isclose(nearest, min(map(far, path if layer.fixed else path[1:] or path)), rel_tol=1e-4, abs_tol=1e-6)


def test_own_colors():
    layer = Plot().mandelbrot(coloring=lambda n, z: [n / 100, abs(z) / 10, 0.5])
    about, at = told(layer)
    assert about["width"] == 4 and about["coloring"] == "custom"
    place, (steps, red, green, blue) = at(0.5, 0.6)
    assert isclose(red, steps / 100, rel_tol=1e-6) and blue == 0.5
    assert isclose(green, abs(layer.path(place, int(steps))[-1]) / 10, rel_tol=1e-5)
    raises(ValueError, Plot().mandelbrot, coloring=lambda n: [n, n, n])
    raises(ValueError, Plot().mandelbrot, coloring=lambda n, z: n)
    raises(ValueError, Plot().mandelbrot, coloring="custom")
    raises(ValueError, layer.style, coloring=lambda n, z: [0, 0, 0])


def test_steps_go_up_further_in():
    p = Plot()
    m = p.mandelbrot()
    first = told(m)[0]["most"]
    deep = dict(VIEW, ranges=[(-0.75, -0.75 + 1e-6), (0.1, 0.1 + 1e-6)])
    assert first < 300 < 1000 < told(m, deep)[0]["most"]
    m.style(max_steps=77)
    assert told(m)[0]["most"] == told(m, deep)[0]["most"] == 77


def test_things_that_move():
    p = Plot()
    a, n = p.slider("a", 0.25, low=-1, high=1), p.slider("n", 2, low=0, high=6)
    c = p.point("c", (-0.8, 0.156))
    by_point = p.beside().julia(c)
    pair, power, cycle = p.julia((a, 0.5)), p.mandelbrot(power=n), p.mandelbrot(shift=a, cycle=n)
    alone = p.julia(a)
    assert by_point.now() == (2, -0.8 + 0.156j) and pair.now() == (2, 0.25 + 0.5j) and alone.now()[1] == 0.25
    c.value, a.value, n.value = (0.1, 0.2), 0.5, 3
    assert by_point.now() == (2, 0.1 + 0.2j) and pair.now() == (2, 0.5 + 0.5j)
    assert by_point.text() == "Julia set, c = 0.1 + 0.2i" and power.text() == "Mandelbrot set, power 3"
    about = told(cycle)[0]
    assert about["shift"] == 0.5 and about["cycle"] == 3 and cycle.about()["style"]["shift"] == 0.5
    json.dumps([layer.about() for layer in p.layers])
    n.value = 1                                  # not a power that works
    raises(ValueError, power.points, dict(VIEW), _Bytes())


def test_orbits():
    p = Plot()
    m = p.mandelbrot()
    c = p.point("c", (-1, 0))
    assert m.orbit(c, steps=4) is m and m.orbit(1) is m
    assert m.path(-1, 4) == [0, -1, 0, -1, 0]
    about = told(m)[0]
    assert about["marks"][:3] == [[0, 0], [-100, 0], [0, 0]]
    c.value = (0, 0)
    assert told(m)[0]["marks"][:3] == [[0, 0]] * 3
    assert 5 < len(m.path(1, 50)) < 12             # it stops when it's far away
    j = p.julia(-1).orbit(0.5 * I)
    assert j.path(0.5j, 2) == [0.5j, -1.25, 0.5625]
    raises(ValueError, m.orbit, 0, steps=0)
    raises(ValueError, m.orbit, (1, 2, 3))


def test_newton():
    p = Plot()
    m = p.newton(lambda z: z**3 - 1)
    about, at = told(m)
    roots = [complex(*z) for z in about["ends"]]
    assert len(roots) == 3 and all(abs(z**3 - 1) < 1e-9 for z in roots) and abs(roots[0] - 1) < 1e-9
    for x, y in PLACES:
        z, (steps, smooth, which) = at(x, y)
        assert steps - 1 <= smooth <= steps + 1e-6
        for _ in range(int(steps)):
            before, z = z, z - (z**3 - 1) / (3 * z**2)
        assert abs(z - before) < 1e-6 and abs(z - roots[int(which)]) < 1e-6
    # The colors stay the same wherever one looks.
    assert told(p.newton(lambda z: z**3 - 1), dict(VIEW, ranges=[(-3, -2.9), (-1, -0.9)]))[0]["ends"][:3] == about["ends"]
    assert "Newton's method for z^3 - 1" in repr(m)
    assert m.path(2, 50)[-1] == 1 or abs(m.path(2, 50)[-1] - 1) < 1e-9
    _, at = told(Plot().newton(sin))
    assert at(1, 0.1)[1][0] > 0
    # Without a real root it goes on forever on the real axis, but only there.
    m = Plot().newton(lambda z: z**2 + 1)
    assert len(m.path(0.7, 100)) == 101 and abs(m.path(0.7 + 0.1j, 100)[-1] - 1j) < 1e-9


def test_newton_settings():
    p = Plot()
    r, a = p.slider("r", 1, low=0.1, high=1.9), p.slider("a", 1, low=-2, high=2)
    m = p.newton(lambda z: z**3 - a, relax=r)
    first = told(m)[0]["ends"]
    a.value = 1.1
    second = told(m)[0]["ends"]
    assert first != second and all(hypot(z[0] - w[0], z[1] - w[1]) < 0.05 for z, w in zip(first, second))
    assert "relax" not in m.text()
    r.value = 0.5
    z = m.path(2, 1)[1]
    assert isclose(z.real, 2 - 0.5 * (8 - 1.1) / 12) and m.text().endswith("relax 0.5")
    c = p.point("c", (1, 0.5))
    z = p.newton(lambda z: z**2 - 1, relax=c).path(2, 1)[1]
    assert abs(z - (2 - (1 + 0.5j) * 3 / 4)) < 1e-12
    z = p.newton(lambda z: z**2 - 1, relax=(1, 0.5)).path(2, 1)[1]
    assert abs(z - (2 - (1 + 0.5j) * 3 / 4)) < 1e-12
    z = p.newton(lambda z: z**2 - 1, derivative=lambda z: 4*z).path(2, 1)[1]
    assert abs(z - (2 - 3 / 8)) < 1e-12


def test_own_formula_agrees():
    """z**2 + c by itself must give the same places as the Mandelbrot set."""
    for own, usual in [(lambda p: p.fractal(lambda z, c: z**2 + c, stop=lambda z, c: (abs(z) > 2) & (abs(z) > 0.999999*abs(c))),
                        lambda p: p.mandelbrot()),
                       (lambda p: p.fractal(lambda z: z**2 - 0.8 + 0.156*I, stop=lambda z: abs(z) > 2),
                        lambda p: p.julia(-0.8 + 0.156*I)),
                       (lambda p: p.fractal(lambda z, c: z**3 + c, start=(0.1, 0.2)),
                        lambda p: p.mandelbrot(power=3, start=(0.1, 0.2)))]:
        view = dict(VIEW, size=[200, 200])
        a, b = own(Plot()), usual(Plot())
        a.style(max_steps=100)
        b.style(max_steps=100)
        a._coarser = b._coarser
        (_, one), (_, two) = told(a, view), told(b, view)
        same = [(one(x, y)[1][0], two(x, y)[1][0]) for x, y in PLACES]
        if a.stop:                      # the same rule for leaving
            assert all(v == w for v, w in same), same
        else:
            assert sum((v < 0) == (w < 0) for v, w in same) >= len(same) - 1


def test_own_formula_smooth():
    for layer, right in [(Plot().fractal(lambda z, c: conjugate(z)**2 + c), 1.9),
                         (Plot().fractal(lambda z: z**2 + z, stop=lambda z: abs(z) > 20), 1.9),
                         (Plot().newton(lambda z: z**3 - 1), 3.2)]:
        _, at = told(layer, dict(VIEW, ranges=[(1.2, right), (0.8, 1.5)]))
        row = [at(1.2 + (right - 1.2) * k / 260, 1.1)[1] for k in range(260)]
        # Where many steps are needed, the next place really is something else.
        pairs = [(v, w) for v, w in zip(row, row[1:]) if 0 <= v[0] <= 9 and 0 <= w[0] <= 9]
        assert any(v[0] != w[0] for v, w in pairs), layer
        assert max(abs(v[1] - w[1]) for v, w in pairs) < 0.3, layer


def test_own_formula_colorings():
    f = lambda z, c: z**2 + c
    about, at = told(Plot().fractal(f, coloring="distance"))
    _, best = told(Plot().mandelbrot(coloring="distance"))
    for x, y in [(1, 1), (-1, 1), (0.5, -1)]:
        assert 0.5 < at(x, y)[1][2] / best(x, y)[1][2] < 2
    layer = Plot().fractal(f, coloring="trap", trap="cross", max_steps=20)
    place, (steps, _, nearest) = told(layer)[1](0.31, 0.52)
    path = layer.path(place, 20 if steps < 0 else int(steps))
    assert isclose(nearest, min(min(abs(z.real), abs(z.imag)) for z in path[1:]), rel_tol=1e-5)
    layer = Plot().newton(lambda z: z**3 - 1, coloring=lambda n, z: [n / 50, abs(z) / 2, 0])
    assert isclose(told(layer)[1](1, 0.5)[1][2], 0.5, rel_tol=1e-5)


def test_own_formula_without_cpp():
    """An if, or a function that C++ doesn't have, runs in Python."""
    def step(z, c):
        return z**2 + c if abs(z) < 1000 else z
    view = dict(VIEW, size=[120, 120])
    for slow, fast in [(lambda p: p.fractal(step, max_steps=20), lambda p: p.fractal(lambda z, c: z**2 + c, max_steps=20)),
                       (lambda p: p.fractal(lambda z: 1.5*sin(z), stop=lambda z: True if abs(imag(z)) > 9 else False, max_steps=20),
                        lambda p: p.fractal(lambda z: 1.5*sin(z), stop=lambda z: abs(imag(z)) > 9, max_steps=20))]:
        a, b = slow(Plot()), fast(Plot())
        assert not a.fast and b.fast
        b._coarser = a._coarser
        (_, one), (_, two) = told(a, view), told(b, view)
        for x, y in PLACES:
            assert one(x, y)[1][0] == two(x, y)[1][0]
    assert Plot().fractal(step).text() == "step"
    layer = Plot().fractal(lambda z, c: lambertw(z) + c, settle=True, max_steps=30)
    assert not layer.fast and told(layer, view)[1](0.5, 0.5)[1][0] > 0


def test_settling():
    about, at = told(Plot().fractal(cos, settle=True))
    assert len(about["ends"]) >= 1 and isclose(about["ends"][0][0], 0.7390851332151607, rel_tol=1e-5)
    about, at = told(Plot().fractal(lambda z, c: z - (z**3 - 1)/(3*z**2) + c, start=1, settle=True))
    assert "ends" not in about and about["settles"] and at(1, 0.1)[1][0] > 0
    own = Plot().fractal(lambda z, c: c*z*(1 - z), start=lambda c: c/4)
    assert own.path(2, 1) == [0.5, 0.5]
    p = Plot()
    s = p.slider("s", 0.5, low=0, high=1)
    moving = p.fractal(lambda z, c: z**2 + c, start=s)
    s.value = 0.25
    assert moving.path(1, 1) == [0.25, 1.0625]


def far_in(layer, x, y, size, pixels=60, rough=False):
    """(what the page gets, its numbers) for a view that counts from x and y."""
    base, out = [Num(x), Num(y)], _Bytes()
    about = _deep_points(layer, {"ranges": [(-size, size)] * 2, "size": [pixels] * 2, "rough": rough, "axes": _DeepAxes(base),
                                 "deep": True}, base, out)
    if "pictures" not in about:
        return about, None
    start, length = about["pictures"][0]["values"]
    return about, array("f", b"".join(out.pieces)[start:start + length])


def test_deep_and_ordinary_agree():
    """Where floats are still enough, both ways must give the same."""
    cases = [("mandelbrot", {}, (-0.75, 0.1, 0.2)), ("mandelbrot", {"power": 3, "start": (0.1, 0.2)}, (0.3, 0.7, 0.05)),
             ("julia", {"c": -0.8 + 0.156*I}, (0.3, 0.2, 0.01)), ("julia", {"c": (0.6, 0.55), "power": 4}, (0.5, 0.5, 0.3)),
             ("mandelbrot", {}, (0, 0, 2))]
    for name, given, (x, y, size) in cases:
        for style in [{"coloring": "smooth"}, {"coloring": "distance"}] + [{"coloring": "trap", "trap": t} for t in ("point", "cross", "circle")]:
            # In a deep view a value fills more pixels.
            one, two = (getattr(Plot(), name)(max_steps=500, detail=d, **given, **style) for d in (1, 1.5))
            out = _Bytes()
            about = one.points({"ranges": [(x - size, x + size), (y - size, y + size)], "size": [60, 60], "rough": False}, out)
            v, (more, w) = array("f", b"".join(out.pieces)), far_in(two, x, y, size)
            width = about["width"]
            assert more["width"] == width and len(v) == len(w) > 3600, (name, style)
            same = [k for k in range(0, len(v), width) if v[k] == w[k]]
            assert len(same) > 0.99 * len(v) / width, (name, given, style, len(same))      # some are too close to the edge
            left = [k for k in same if v[k] >= 0]
            good = [k for k in left if abs(v[k + 1] - w[k + 1]) < 1e-3]
            if style["coloring"] == "distance":
                good = [k for k in good if isclose(v[k + 2] / about["pixel"], w[k + 2], rel_tol=1e-3)]
            elif width == 3:
                good = [k for k in good if abs(v[k + 2] - w[k + 2]) < 1e-4]
            assert len(good) > 0.98 * len(left), (name, given, style, len(good), len(left))


def test_deep_against_many_digits():
    """The steps of some places, each worked out by itself with many digits."""
    old = Num.precision
    try:
        for name, given, x, y, size in [("mandelbrot", {}, "-0.743643887037158704752191506114774", "0.131825904205311970493132056385139", 1e-20),
                                        ("mandelbrot", {"power": 3}, "0.39", "0.9250000000000000000001", 1e-15),
                                        ("mandelbrot", {}, "0", "1", 1e-100), ("julia", {"c": (0, 1)}, "0", "1", 1e-40)]:
            layer = getattr(Plot(), name)(max_steps=12000, **given)
            _, values = far_in(layer, x, y, size, 7.5)                 # 6 by 6 places in a view with room around it
            side = round((len(values) / 2) ** 0.5)
            Num.precision, wrong = 130, 0
            for k in range(0, side * side, 3):
                dx, dy = ((2 * (i + 0.5) / side - 1) * 1.2 * size for i in (k % side, k // side))
                place = Num(x) + Num(dx) + I * (Num(y) + Num(dy))
                z, c, n = (place, I, 0) if name == "julia" else (Num(0), place, 0)
                while abs(complex(z)) <= 2 and n < 12000:
                    z = z ** given.get("power", 2) + c
                    n += 1
                wrong += (n if abs(complex(z)) > 2 else -1) != values[2 * k]
            Num.precision = old
            assert wrong <= 1, (name, x, wrong)
    finally:
        Num.precision = old


def test_deep_views():
    layer = Plot().mandelbrot()
    _, values = far_in(layer, "-0.743643887037158704752191506114774", "0.131825904205311970493132056385139", 1e-30)
    assert max(values) > 20000                     # it finds out that it needs many steps
    path = layer.paths[2]
    far_in(layer, "-0.743643887037158704752191506114774", "0.131825904205311970493132056385139", 0.8e-30, rough=True)
    assert layer.paths[2] is path                  # the same path will do
    far_in(layer, "0", "1", 1e-30)
    assert layer.paths[2] is not path
    # The usual colors by a function get the last z too.
    about, values = far_in(Plot().mandelbrot(coloring=lambda n, z: [n / 100, abs(z) / 9, 0]), "0", "1", 1e-30)
    assert about["width"] == 4 and all(2 / 9 < v < 1 for v in values[2::4])
    # These can't be drawn that far in.
    p = Plot()
    for other in [p.burning_ship(), p.mandelbrot(power=2.5), p.newton(sin), p.fractal(lambda z, c: z**2 + c)]:
        assert far_in(other, "0", "1", 1e-30)[0] == {"far": True}


def test_deep_saving():
    p = Plot(x=("-0.00000000000000000001", "0.00000000000000000001"), y=("0.99999999999999999999", "1.00000000000000000001"))
    p.mandelbrot()
    with tempfile.TemporaryDirectory() as folder:
        p.save(os.path.join(folder, "d.py"))
        q = Plot.open(os.path.join(folder, "d.py"))
        assert q._base == p._base and all(isclose(v, w) for r, s in zip(p._ranges, q._ranges) for v, w in zip(r, s))


def test_formula_texts():
    p = Plot()
    assert repr(p.fractal(lambda z, c: z**2 + c)) == "<fractal z \u2192 z^2 + c>"
    assert p.fractal(lambda z: gamma(z), label="mine").text() == "mine"


def test_formula_mistakes():
    p = Plot()
    f = lambda z, c: z**2 + c
    for bad in [{"stop": 3}, {"stop": lambda a, b, c: a > b}, {"settle": True, "stop": lambda z: abs(z) > 3}, {"tolerance": 0},
                {"start": lambda a, b: a}, {"settle": True, "coloring": "distance"}, {"colors": "roots"}]:
        raises(ValueError, p.fractal, f, **bad)
    raises(TypeError, p.fractal, f, stop=lambda z: abs(z))
    raises(TypeError, p.fractal, 3)
    raises(ValueError, p.fractal, lambda a, b, c: a)
    raises(ValueError, p.fractal, lambda z: z**2, start=1)
    raises(ValueError, p.fractal, lambda z: [z, z])
    raises(ValueError, p.newton, lambda x, y: x)
    raises(ValueError, p.newton, sin, coloring="trap")
    raises(ValueError, Plot(3).newton, sin)
    assert not p.layers


def test_view():
    p = Plot()
    p.mandelbrot()
    p.point("c", (-0.8, 0.156))
    (x, y), equal = p._start()
    assert equal and x == (-2.2, 0.8) and y == (-1.25, 1.25)
    q = Plot(x=(-1.81, -1.69), y=(-0.01, 0.08))
    q.burning_ship()
    assert q._start() == ([(-1.81, -1.69), (-0.01, 0.08)], True)
    q = Plot()
    q.julia(2)
    (low, high), _ = q._start()[0]
    assert 2 < high < 2.4 and low == -high
    box = told(Plot().mandelbrot(x=(-1, 0)))[0]["pictures"][0]["box"]
    assert box[0] == [-1, 0] and box[1][0] < -2
    assert told(Plot().mandelbrot(), dict(VIEW, rough=True))[0]["pictures"][0]["counts"][0] < 200


def test_other_axes():
    p = Plot()
    p.scale(x=log10)
    m = p.julia(0)
    _, at = told(m, dict(VIEW, axes=p._axes_now()))
    assert at(-0.5, 0.1)[1][0] == -1 and at(0.3, 0.1)[1][0] >= 0          # 10**-0.5 and 10**0.3


def test_mistakes():
    p = Plot()
    for bad in [{"power": 1}, {"power": 65}, {"start": (1, 2, 3)}, {"start": "x"}, {"cycle": 0}, {"max_steps": 0},
                {"colors": "blue"}, {"coloring": "rings"}, {"trap": "line"}, {"inside": 3}, {"shift": float("nan")}]:
        raises(ValueError, p.mandelbrot, **bad)
    raises(TypeError, p.mandelbrot, width=3)
    raises(ValueError, p.julia, lambda z: z)
    raises(ValueError, Plot(3).mandelbrot)
    raises(ValueError, p.heatmap, lambda x, y: x, colors="fire")
    assert not p.layers


def test_saving():
    p = Plot()
    a = p.slider("a", 0.3, low=-1, high=1)
    m = p.mandelbrot(colors="ice", coloring=lambda n, z: [n / 50, abs(z) / 9, 0.5])
    c = p.point("c", (-0.8, 0.156))
    m.orbit(c).orbit(0.1 * I, 20)
    p.julia((a, 0.1), power=3, shift=a).style(cycle=20)
    p.beside().burning_ship(c=c)
    p.newton(lambda z: z**3 - a, relax=c)
    p.fractal(lambda z, c: conjugate(z)**2 + c, start=lambda c: c/2, stop=lambda z: abs(z) > 10)
    p.fractal(lambda z: (1 + a*I)*sin(z), stop=lambda z: abs(imag(z)) > 50)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "f.py")
        p.save(path)
        q = Plot.open(path)
        assert [repr(l) for l in q.layers] == [repr(l) for l in p.layers]
        for old, new in zip(p.layers, q.layers):
            if old.kind == "fractal":
                assert told(old)[0] == told(new)[0]
        q.sliders["a"].value = 0.7
        assert q.layers[2].now()[1] == 0.7 + 0.1j
        p = Plot()                               # with as many places of the slider as usual
        a = p.slider("a", 1)
        p.newton(lambda z: z**3 - a)
        p.save(os.path.join(folder, "f.html"))
        with open(os.path.join(folder, "f.html"), encoding="utf-8") as file:
            assert "modules.fractal" in file.read()


def test_page():
    p = Plot()
    m = p.mandelbrot()
    m.orbit(p.point("c", (-0.5, 0.5)))
    p.show(wait=False, browser=False)
    try:
        about = json.loads(ask(p._server.address + "about", {}))
        assert about["settings"]["x_label"] == "Re" and "fire" in about["layers"][0]["maps"]
        ask(p._server.address + "points", dict(VIEW, layers=[0], styles={"0": {"coloring": "bands", "cycle": 9, "max_steps": 60}}))
        assert m._style["coloring"] == "bands" and m._style["cycle"] == 9 and m._style["max_steps"] == 60
    finally:
        p.close()


def test_page_in_a_browser():
    p = Plot()
    p.mandelbrot().orbit(0.1)
    p.julia(0.3, coloring="trap")
    p.burning_ship(coloring="distance", inside=None)
    p.mandelbrot(coloring=lambda n, z: [n / 50, 0, 0])
    p.newton(lambda z: z**3 - 1)
    p.fractal(lambda z, c: z**2 + c, coloring="distance")
    q = Plot(x=("-0.00000000000000000001", "0.00000000000000000001"), y=("0.99999999999999999999", "1.00000000000000000001"))
    q.mandelbrot(coloring="distance")
    q.julia((0, 1))
    open_pages(p, q)


if __name__ == "__main__":
    run(globals())
