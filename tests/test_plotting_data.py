"""Plots of statistics and of partial differential equations.

Run: python tests/test_plotting_data.py [names of tests]   (needs the C++ core)
"""

import json
from array import array
from math import cos as fcos, cosh as fcosh, exp as fexp, isfinite, pi as PI, sin as fsin, sqrt as fsqrt

from checks import raises, run
from test_plotting import ask, drawn, FLAT, floats, open_pages, SPACE

import ashmath
from ashmath import (cos, cosh, curve_fit, erf, erfc, exp, I, linear_regression, log, loggamma, neumann, normal_cdf,
                     normal_pdf, Num, periodic, pi, Plot, polyfit, quantile, robin, sin, solve_pde, sqrt)
from ashmath.plotting.drawing import _Function
from ashmath.plotting.layers import _Bytes
from ashmath.plotting.pdes import _Solver

HEAT = (lambda t, x, u, D: D("x", "x"), (0, 1), {"all": 0}, lambda x: sin(pi() * x))


def sent(layer, view=FLAT, rough=False):
    """(what the page gets about a layer, a function that reads its numbers by their name)."""
    out = _Bytes()
    about = layer.points(dict(view, rough=rough), out)
    data = b"".join(out.pieces)

    def read(name, kind="f"):
        start, length = about[name]
        return floats(data[start:start + length], kind)
    return about, read


def boxes(layer, view=FLAT):
    """The bars of a layer in 2D, as (left, right, bottom, top)."""
    about, read = sent(layer, view)
    numbers, (sx, sy), (cx, cy) = read("fill"), about["scale"], about["center"]
    found = []
    for i in range(0, len(numbers), 12):
        x, y = numbers[i:i + 10:2], numbers[i + 1:i + 10:2]
        found.append((min(x) / sx + cx, max(x) / sx + cx, y[0] / sy + cy, y[1] / sy + cy))
    return found


def close(a, b, error=1e-4):
    return len(a) == len(b) and all(abs(p - q) <= error for p, q in zip(a, b))


# ---- distributions ----
def test_distributions_in_cpp():
    """The fast formulas give what the exact functions give, also where there is nothing."""
    cases = {"normal": [(), (1, 2)], "gamma": [(0.5,), (1, 2), (40, 0.5)], "beta": [(0.5, 0.5), (2, 3), (30, 40)],
             "t": [(1,), (4.5,), (100,)], "chi_square": [(1,), (2,), (7,)], "f": [(3, 20), (1, 1), (12, 3)],
             "exponential": [(), (3,)], "uniform": [(), (-1, 4)],
             "binomial": [(10, 0.3), (5, 0), (5, 1), (300, 0.6), (0, 0.5)], "poisson": [(3,), (0.2,), (80,)]}
    places = [-3.7, -1, -0.2, 0.1, 0.35, 0.5, 0.9, 1.01, 2, 3, 4.4, 7, 10, 25, 82, 190, 1000]
    old, Num.precision = Num.precision, 20
    try:
        for name, all_ in cases.items():
            density = getattr(ashmath, name + ("_pmf" if name in ("binomial", "poisson") else "_pdf"))
            cumulative = getattr(ashmath, name + "_cdf")
            for given in all_:
                for f in (lambda x: density(x, *given), lambda x: cumulative(x, *given),
                          lambda x: cumulative(x, *given, upper=True)):
                    f._names = ["x"]
                    fast = _Function(f, 1, 1, {})
                    assert fast.fast, name
                    found = floats(fast.drawer.values(array("d", places).tobytes(), 1, []), "d")
                    for x, value in zip(places, found):
                        assert abs(value - float(f(Num(x)))) <= 1e-11 * max(1, abs(value)), (name, given, x, value)
    finally:
        Num.precision = old
    # Outside a plot they work as always, and wrong parameters give nothing.
    assert abs(normal_cdf(1) + normal_cdf(1, upper=True) - 1) < 1e-45
    raises(ValueError, normal_pdf, 0, 0, -1)
    p = Plot()
    s = p.slider("s", 1, low=-1, high=2)
    layer = p.function(lambda x: normal_pdf(x, sd=s))
    assert layer.text() == "normal_pdf(x, 0, s)", layer.text()
    s.value = -1
    assert not [q for q in drawn(layer, FLAT) if q]


def test_special_functions_in_cpp():
    for f in (erf, erfc, loggamma):
        fast = _Function(lambda a, b: abs(f(a + I * b)), 2, 1, {})
        assert fast.fast
        for a in (0.02, 0.8, 1.5, 6) + (() if f is loggamma else (-4.2, -0.4)):
            for b in (-5, -0.9, 0.3, 2):
                value = floats(fast.drawer.values(array("d", [a, b]).tobytes(), 2, []), "d")[0]
                right = float(abs(f(Num(a) + I * Num(b))))
                assert abs(value - right) < 1e-12 * right, (f, a, b, value, right)


def test_distribution():
    p = Plot()
    m = p.slider("m", 100, 0, 200)
    curve, area = p.distribution("normal", m, 15, area=(85, 115))
    assert repr(curve) == "<distribution normal(m, 15)>" and area.text() == "P(85 < x < 115) = 0.6827"
    (x, y), equal = p._start()
    assert not equal and 20 < x[0] < 70 and 130 < x[1] < 180 and y[0] < 0 and 0.026 < y[1] < 0.035
    m.value = 115
    assert area.text() == "P(85 < x < 115) = 0.4772"
    view = dict(FLAT, ranges=p._start()[0])
    assert abs(max(q[1] for q in drawn(curve, view) if q) - 1 / 15 / fsqrt(2 * PI)) < 1e-5
    cumulative = p.distribution("gamma", 2, 1, show="cumulative")
    assert abs(max(q[1] for q in drawn(cumulative, FLAT) if q) - 1) < 1e-4
    # For counts there is a bar for each number, and the chances add up to 1.
    p = Plot()
    counts = p.distribution("binomial", 10, 0.3)
    bars = boxes(counts, dict(FLAT, ranges=[(-2, 12), (0, 1)]))
    assert len(bars) == 11 and close(bars[0], (-0.4, 0.4, 0, 0.7**10)) and abs(sum(b[3] for b in bars) - 1) < 1e-5
    n = p.slider("n", 4, 0, 20)
    coins = p.distribution("binomial", n, 0.5)
    n.value = 4.8                             # as while it plays: then it's 5
    assert abs(max(b[3] for b in boxes(coins, dict(FLAT, ranges=[(-2, 12), (0, 1)]))) - 10 / 32) < 1e-6
    assert coins.distributions[0].range()[1] < 8
    steps = p.distribution("poisson", 4, show="cumulative")
    assert len(steps.points(dict(FLAT, rough=False), _Bytes())["dots"]) > 10
    assert len(boxes(p.distribution("poisson", 5000), dict(FLAT, ranges=[(0, 1e4), (0, 1)]))) <= 5000


def test_two_variables():
    p = Plot(3)
    r = p.slider("r", 0.7, -0.9, 0.9)
    layer = p.distribution("normal", (0, 1), (1, 2), correlation=r)
    points, _ = drawn(layer, dict(SPACE, ranges=[(-3, 3), (-4, 6), (0, 0.2)]))
    top = max(z for (_, _, z), _ in points)
    assert abs(top - 1 / (2 * PI * 2 * fsqrt(1 - 0.49))) < 1e-4
    assert layer.text() == "normal(0, 1) and normal(1, 2), correlation r"
    both = p.distribution("exponential", 2, show="cumulative")
    points, _ = drawn(both, dict(SPACE, ranges=[(0, 4), (0, 4), (0, 1)]))
    x, y, z = max(q for q, _ in points)
    assert abs(z - (1 - fexp(-x / 2)) * (1 - fexp(-y / 2))) < 1e-4
    bars = p.distribution("binomial", 3, 0.5)
    about, read = sent(bars, dict(SPACE, ranges=[(-1, 4), (-1, 4), (0, 1)]))
    assert len(read("values")) == 16 * 24 and abs(max(read("values")) - (3 / 8)**2) < 1e-6


# ---- areas ----
def test_areas():
    p = Plot()
    b = p.slider("b", 2, 0, 5)
    area = p.area(lambda x: x**2, x=(0, b))
    assert area.text() == "integral of x^2, x from 0 to 2: 2.667"
    b.value = 3
    about, read = sent(area)
    assert about["label"] == "integral of x^2, x from 0 to 3: 9"
    numbers = [v / about["scale"][0] for v in read("fill")[::2] if v == v]
    assert abs(min(numbers)) < 1e-6 and abs(max(numbers) - 3) < 1e-4
    assert p.area(sin, x=(0, 2 * pi())).text().endswith(": 0")
    between = p.area(sin, x=(0, pi()), to=cos)
    assert between.text() == "integral of sin(x) - cos(x), x from 0 to 3.142: 2"
    assert "integral" not in p.area(lambda x: 1 / x, x=(-1, 1)).text()
    p.scale(y=log)
    about, read = sent(p.area(exp, x=(1, 2)), dict(FLAT, ranges=[(0, 3), (-1, 2)]))
    assert all(isfinite(v) for v in read("fill")[:100])
    solid = Plot(3).area(lambda x, y: 4 - x**2 - y**2, x=(-1, 1), y=(-1, 1))
    assert solid.text().endswith(": 13.33")
    points, corners = drawn(solid, SPACE)
    # The outside of the solid: the volume from its triangles is the same as the integral.
    volume = 0
    for corner in corners:
        a, b, c = (points[k][0] for k in corner)
        n = points[corner[0]][1]
        cross = [(b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
                 (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
                 (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])]
        if n[2]:                              # the top and the bottom
            volume += abs(cross[2]) / 2 * (a[2] + b[2] + c[2]) / 3
    assert abs(volume - 40 / 3) < 0.01, volume


# ---- data ----
def test_histograms():
    p = Plot()
    data = [1, 2, 2, 3, 3, 3, 4, 10]
    exact = p.histogram(data, bins=[1, 2, 3, 5, 10])
    assert close([b[3] for b in boxes(exact)], [1, 2, 4, 1])       # 10 counts, at the end
    assert close([b[3] for b in boxes(p.histogram(data, bins=[1, 2, 3, 5, 10], cumulative=True))], [1, 3, 7, 8])
    density = boxes(p.histogram(data, bins=4, density=True))
    assert abs(sum((b - a) * h for a, b, _, h in density) - 1) < 1e-5
    whole = p.histogram(data)                 # whole numbers get a bar each
    assert whole.edges[0][:3] == [0.5, 1.5, 2.5]
    ashmath.set_seed(1)
    many = [float(v) for v in ashmath.normal_sample(500)]
    edges = p.histogram(many).edges[0]
    assert 10 < len(edges) < 50 and edges[0] <= min(many) and edges[-1] >= max(many)
    assert sum(p.layers[-1].counts.values()) == 500
    assert p.histogram([3, 3, 3]).edges[0] == [2.5, 3.5]
    space = Plot(3)
    flat = space.histogram([0, 1, 1], [0, 0, 1], bins=2)
    assert flat.counts == {(0, 0): 1, (1, 0): 1, (1, 1): 1}
    assert len(sent(flat, SPACE)[1]("corners", "I")) == 3 * 36


def test_bars_and_boxes():
    p = Plot()
    h = p.slider("h", 5, 0, 10)
    bars = p.bars(["red", "green", "blue"], [3, h, -2])
    assert close(boxes(bars)[1], (1.6, 2.4, 0, 5))
    h.value = 1
    assert close(boxes(bars)[1], (1.6, 2.4, 0, 1)) and close(boxes(bars)[2], (2.6, 3.4, 0, -2))
    assert sent(bars)[0]["names"] == [[1, "red"], [2, "green"], [3, "blue"]]
    assert close(boxes(p.bars([10, 20], [1, 2], thick=1), dict(FLAT, ranges=[(0, 30), (0, 3)]))[0], (5, 15, 0, 1))
    data = [2, 3, 3, 4, 5, 9, 20]
    box = p.box([data, [1, 2]], names=["a", "b"])
    low, first, middle, last, high, far = box.groups[0]
    assert (low, high, far) == (2, 9, [20]) and close([first, middle, last], [float(quantile(data, q / 4)) for q in (1, 2, 3)])
    about, read = sent(box, dict(FLAT, ranges=[(0, 3), (0, 25)]))
    assert len(about["marks"]) == 1 and len(about["names"]) == 2
    space = Plot(3).bars([1, 2], [1, 1], [3, 4])
    points, corners = drawn(space, SPACE)
    assert len(points) == 48 and len(corners) == 24 and max(q[0][2] for q in points) <= 4.001


def test_error_bars():
    p = Plot()
    points = p.points([1, 2, 3], [2, 4, 5], error=[0.5, (0.2, 1), 0], x_error=0.1)
    about, read = sent(points)
    numbers = read("sticks")
    ends = [tuple(v / s for v, s in zip(numbers[i:i + 2], about["scale"])) for i in range(0, len(numbers), 2)]
    assert len(ends) == 12 and close(ends[0], (0.9, 2)) and close(ends[8], (2, 3.8)) and close(ends[9], (2, 5))
    assert p._start()[0][1][1] > 5
    assert len(sent(Plot(3).points([1], [2], [3], error=1), SPACE)[1]("sticks")) == 6
    raises(ValueError, lambda: p.points([1, 2], [3, 4], error=[1]))
    raises(ValueError, lambda: p.points([1, 2], [3, 4], error=-1))
    raises(ValueError, lambda: p.points([1, 2], [3, 4], error=1, y_error=1))
    raises(ValueError, lambda: p.points([1, 2], [3, 4], error=1, coordinates="polar"))


def test_fits():
    p, xs, ys = Plot(), [1, 2, 3, 4, 5], [2, 4, 6, 8, 11]
    line = p.fit(xs, ys, 1)
    assert line.found == polyfit(xs, ys, 1) and line.text() == "2.2*x - 0.4, R\u00b2 = 0.9918"
    assert abs(float(linear_regression(xs, ys).r_squared) - 0.9918) < 1e-4
    grown = p.fit(xs, ys, lambda x, a, b: a * exp(b * x), start=[1, 0.3])
    assert close(list(map(float, grown.found.parameters)),
                 list(map(float, curve_fit(lambda x, a, b: a * exp(b * x), xs, ys, [1, 0.3]).parameters)), 1e-9)
    assert abs(next(q[1] for q in drawn(line, FLAT) if q and q[0] > 3) - 6.2) < 0.05
    space = Plot(3)
    pairs = [(x, y) for x in range(4) for y in range(4)]
    zs = [1 + 2 * x - y + x * y / 2 for x, y in pairs]
    plane = space.fit([x for x, _ in pairs], [y for _, y in pairs], zs, 2)
    assert "R\u00b2 = 1" in plane.text()
    assert abs(floats(plane.function.drawer.values(array("d", [2, 3]).tobytes(), 2, []), "d")[2] - 5) < 1e-9
    own = space.fit([x for x, _ in pairs], [y for _, y in pairs], zs, lambda x, y, a, b: a + b * x)
    assert len(own.found.parameters) == 2
    raises(ValueError, p.fit, xs, ys)
    raises(ValueError, p.fit, xs, ys, 1, start=[1])
    raises(ValueError, p.fit, xs, ys, 7)
    raises(ValueError, p.fit, xs, ys, lambda x: x)


def test_mistakes_in_statistics():
    p, space = Plot(), Plot(3)
    raises(ValueError, p.distribution, "bell")
    raises(ValueError, p.distribution, "normal", 0, -1)
    raises(ValueError, p.distribution, "t")
    raises(ValueError, p.distribution, "poisson", 3, area=(1, 2))
    raises(ValueError, p.distribution, "normal", correlation=0.5)
    raises(ValueError, space.distribution, "gamma", 1, correlation=0.5)
    raises(ValueError, space.distribution, "normal", correlation=1)
    raises(ValueError, p.distribution, "normal", Plot().slider("m", 1))
    raises(ValueError, p.histogram, [])
    raises(ValueError, p.histogram, [1, 2], bins=0)
    raises(ValueError, p.histogram, [1, 2], bins=[2, 1])
    raises(ValueError, p.histogram, [1], [2])
    raises(ValueError, space.histogram, [1], [2], cumulative=True)
    raises(ValueError, p.bars, [1, 2], [3])
    raises(ValueError, p.bars, [1, 2], [3, 4], thick=2)
    raises(ValueError, p.bars, [1, 2], [3, 4], fill=2)
    raises(ValueError, space.box, [1, 2])
    raises(ValueError, p.box, [[1], []])
    raises(ValueError, p.box, [1, 2], names=["a", "b"])
    raises(ValueError, p.area, lambda x, y: x, x=(0, 1))
    raises(ValueError, space.area, lambda x, y: x, x=(0, 1))
    assert not p.layers and not space.layers


# ---- partial differential equations ----
def solved(F, domain, boundary, initial, end, sizes, exact):
    """The largest error at the end, against a formula in ordinary floats."""
    times = None if end is None else [end * k / 20 for k in range(21)]
    solver = _Solver(F, domain, boundary, initial, {})
    frames = solver.solve(times, sizes)
    assert frames.whole
    worst, columns = 0, frames.shape[0]
    for k, value in enumerate(frames.frame(frames.count - 1)):
        place = [a + (b - a) * i / n for (a, b), i, n in zip(solver.domain, (k % columns, k // columns), sizes)]
        worst = max(worst, abs(value - exact(*([end] if end else []), *place)))
    return worst


def test_pdes_with_known_solutions():
    """Heat, waves and more, against their formulas."""
    def d2(t, x, u, D):
        return D("x", "x")

    def laplace(t, x, y, u, D):
        return D("x", "x") + D("y", "y")

    def bump(x, y):
        return sin(pi() * x) * sin(pi() * y)
    cases = [
        (1e-4, d2, (0, 1), {"all": 0}, lambda x: sin(pi() * x), 0.2, (200,),
         lambda t, x: fexp(-PI**2 * t) * fsin(PI * x)),
        (1e-4, d2, (0, 1), {"all": neumann(0)}, lambda x: cos(pi() * x), 0.2, (200,),
         lambda t, x: fexp(-PI**2 * t) * fcos(PI * x)),
        (1e-4, d2, (0, 1), {"all": periodic()}, lambda x: sin(2 * pi() * x), 0.05, (200,),
         lambda t, x: fexp(-4 * PI**2 * t) * fsin(2 * PI * x)),
        (1e-4, d2, (0, 1), {"left": lambda t, x: exp(t), "right": lambda t, x: exp(t + x)}, exp, 1, (200,),
         lambda t, x: fexp(t + x)),                                                 # the sides move
        (3e-4, d2, (0, 1), {"left": robin(1, 1), "right": neumann(lambda t, x: exp(t + 1))}, exp, 1, (200,),
         lambda t, x: fexp(t + x)),
        (1e-4, d2, (0, 1), {"all": 0}, [lambda x: sin(pi() * x), 0], 2, (200,),
         lambda t, x: fcos(PI * t) * fsin(PI * x)),
        (0.01, lambda t, x, u, D: -D("x"), (0, 3), {"left": 0}, lambda x: exp(-20 * (x - 1)**2), 1, (300,),
         lambda t, x: fexp(-20 * (x - 1 - t)**2)),
        (0.04, lambda t, x, u, D: -6 * u * D("x") - D("x", "x", "x"), (0, 20), {"all": periodic()},
         lambda x: 2 / cosh(x - 5)**2, 1, (200,), lambda t, x: 2 / fcosh(x - 4 * t - 5)**2),       # a soliton
        (2e-3, laplace, [(0, 1), (0, 1)], {"all": 0}, bump, 0.1, (30, 30),
         lambda t, x, y: fexp(-2 * PI**2 * t) * fsin(PI * x) * fsin(PI * y)),
        (5e-3, laplace, [(0, 1), (0, 1)], {"all": 0}, [bump, 0], 1, (30, 30),
         lambda t, x, y: fcos(fsqrt(2) * PI * t) * fsin(PI * x) * fsin(PI * y)),
        (1e-4, lambda x, y, u, D: D("x", "x") + D("y", "y"), [(0, 1), (0, 1)],
         {"all": lambda x, y: exp(x) * sin(y)}, None, None, (30, 30), lambda x, y: fexp(x) * fsin(y)),
        (1e-4, lambda x, y, u, D: D("x", "x") + D("x", "y") + D("y", "y") - 3 * u, [(0, 1), (0, 1)],
         {"all": lambda x, y: exp(x + y)}, None, None, (40, 40), lambda x, y: fexp(x + y)),
        (1e-4, lambda x, u, D: D("x", "x") - 6 * u**2, (1, 2), {"left": 1, "right": Num(1) / 4}, None, None,
         (200,), lambda x: 1 / x**2),                                               # not linear
    ]
    for k, (error, *case) in enumerate(cases):
        found = solved(*case)
        assert found < error, (k, found)


def test_pde_like_solve_pde():
    """A problem without a formula: the same as solve_pde, which checks its digits."""
    args = (lambda t, x, u, D: D("x", "x"), (0, 1), {"left": 0, "right": robin(1, 1)}, lambda x: x * (3 - 2 * x))
    right = float(solve_pde(*args[:2], boundary=args[2], initial=args[3], precision=4)(Num("0.1"), Num("0.5")))
    frames = _Solver(*args, {}).solve([0, 0.1], (200,))
    assert abs(frames.frame(1)[100] - right) < 2e-4


def test_pde_plots():
    p = Plot()
    k = p.slider("k", 1, 0.1, 3)
    heat = p.pde(lambda t, x, u, D: k * D("x", "x"), *HEAT[1:], t=(0, 0.2))
    assert repr(heat) == "<heatmap u(x, t)>" and heat.time is None and list(p.sliders) == ["k"]
    assert p._start()[0] == [(0, 1), (0, 0.2)]
    view = dict(FLAT, ranges=[(0, 1), (0, 0.2)], size=[100, 100])

    def last():
        about, _ = sent(heat, view)
        assert about["span"] == (0, 1)
        out = _Bytes()
        picture = heat.points(view, out)["pictures"][0]
        numbers = floats(b"".join(out.pieces))
        columns, rows = picture["counts"]
        return max(numbers[-columns:])
    assert abs(last() - fexp(-PI**2 * 0.2)) < 0.02
    k.value = 2                               # it is solved again
    assert abs(last() - fexp(-2 * PI**2 * 0.2)) < 0.02
    curve = p.pde(*HEAT, t=(0, 0.1), show="curve")
    t = curve.time
    assert t is p.sliders["t"] and (t.low, t.high, t.value, t.loop) == (0, 0.1, 0, True)
    t.value = 0.05
    before = len(curve.moving.solver._kept)
    top = max(q[1] for q in drawn(curve, FLAT) if q)
    assert abs(top - fexp(-PI**2 * 0.05)) < 1e-3
    assert len(curve.moving.solver._kept) == before      # a new time doesn't need a new solution
    assert p.pde(*HEAT, t=(0, 0.2), show="curve").time is t and t.high == 0.2     # they share it


def test_pde_surfaces():
    space = Plot(3)
    layer = space.pde(*HEAT, t=(0, 0.1))
    ranges, _ = space._start()
    assert ranges[:2] == [(0, 1), (0, 0.1)] and ranges[2][1] > 1
    points, _ = drawn(layer, dict(SPACE, ranges=ranges))
    assert all(abs(z - fexp(-PI**2 * t) * fsin(PI * x)) < 1e-3 for (x, t, z), _ in points[::97])
    square = [(0, 1), (0, 1)]
    wave = space.pde(lambda time, x, y, u, D: D("x", "x") + D("y", "y"), square, {"all": 0},
                     [lambda x, y: sin(pi() * x) * sin(pi() * y), 0], t=(0, 1), detail=0.5)
    wave.time.value = 0.5
    assert wave.time.name == "time"
    points, _ = drawn(wave, dict(SPACE, ranges=square + [(-1, 1)]))
    low = min(z for (_, _, z), _ in points)
    assert abs(low - fcos(fsqrt(2) * PI / 2)) < 0.01
    # Without a time.
    steady = Plot().pde(lambda x, u, D: D("x", "x") + u, (0, 1), {"left": 0, "right": 1})
    assert repr(steady) == "<curve u(x)>" and steady.time is None
    assert abs(next(q[1] for q in drawn(steady, FLAT) if q and q[0] >= 0.5) - fsin(0.5) / fsin(1)) < 0.01
    # What solve_pde gave.
    assert repr(Plot().pde(solve_pde(HEAT[0], HEAT[1], boundary=HEAT[2], initial=HEAT[3]))) == "<heatmap u(x, t)>"


def test_pde_that_stops():
    p = Plot()
    layer = p.pde(lambda t, x, u, D: D("x", "x") + u**2, (0, 1), {"all": 0}, lambda x: 50 * sin(pi() * x))
    about, _ = sent(layer, dict(FLAT, ranges=[(0, 1), (0, 1)]))
    assert "gets infinite" in about["note"]
    raises(ArithmeticError, p.pde, lambda x, u, D: D("x", "x") + 10 * exp(u), (0, 1), {"all": 0})


def test_mistakes_in_pdes():
    p, space = Plot(), Plot(3)
    raises(ValueError, p.pde, HEAT[0])
    raises(ValueError, p.pde, HEAT[0], (0, 1), {"middle": 0}, sin)
    raises(ValueError, p.pde, lambda x, u, D: D("x", "x"), (0, 1), {"left": 0})
    raises(ValueError, p.pde, *HEAT, show="surface")
    raises(ValueError, p.pde, *HEAT, t=(1, 0))
    raises(ValueError, space.pde, *HEAT, show="curve")
    raises(ValueError, space.pde, lambda x, u, D: D("x", "x"), (0, 1), {"all": 0})
    raises(ValueError, p.pde, lambda t, x, u, D: D("x", "x") if u > 0 else 0, *HEAT[1:])
    raises(NameError, p.pde, lambda t, x, u, D: D("x", "x") + oops, *HEAT[1:])      # noqa: F821
    raises(ValueError, p.pde, lambda t, x, u, D: D("z"), *HEAT[1:])
    raises(ValueError, p.pde, lambda t, x, u, D: D("x", "x", "x", "x", "x"), *HEAT[1:])
    assert not p.layers and not p.sliders and not space.layers


# ---- the page ----
def test_axis_names():
    p = Plot()
    p.pde(*HEAT)
    p.show(wait=False, browser=False)

    def settings():
        return json.loads(ask(p._server.address + "about", {}))["settings"]
    try:
        assert (settings()["x_label"], settings()["y_label"]) == ("x", "t")
        p.function(sin)
        assert settings()["y_label"] == "y"
    finally:
        p.close()


def test_in_a_browser():
    flat, space = Plot(), Plot(3)
    flat.distribution("normal", area=(-1, 1))
    flat.distribution("poisson", 3)
    flat.histogram([1, 2, 2, 3])
    flat.bars(["a", "b"], [1, 2])
    flat.box([1, 2, 3, 30])
    flat.points([1, 2], [3, 4], error=1)
    flat.pde(*HEAT)
    flat.pde(*HEAT, show="curve")
    space.distribution("normal")
    space.distribution("poisson", 3)
    space.area(lambda x, y: x + 2, x=(0, 1), y=(0, 1))
    space.points([1, 2], [3, 4], [5, 6], error=1)
    space.pde(*HEAT)
    open_pages(flat, space)


if __name__ == "__main__":
    run(globals())
