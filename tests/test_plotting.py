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

from ashmath import (arg, asin, asinh, acos, acosh, atan, atanh, conjugate, cos, cosh, cot,
                     csc, Curve, derivative, exp, floor, gamma, I, imag, ln, Num, pi, Plot, real, root,
                     sec, sin, sinh, sqrt, Surface, tan, tanh, UnknownFunction, Vector)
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
    points = drawn(p.function(floor), FLAT)          # an if statement: Python works out the points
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
    special = p.function(lambda x: gamma(a * x))
    choice = p.function(lambda x: a * x if x > b else b)
    assert f.function.fast and slope.function.fast
    assert not special.function.fast and not choice.function.fast
    assert f.text() == "sin(a*x) + b" and special.text() == "gamma(a*x)"
    for value in (2, 3.5):
        a.value = value
        at = lambda layer, x: floats(layer.function.drawer.values(
            array("d", [x]).tobytes(), 1, layer.function.slider_values()), "d")[1]
        assert abs(at(f, 0.3) - float(sin(value * 0.3) + 0.5)) < 1e-12
        assert abs(at(slope, 0.3) - float(value * cos(value * 0.3))) < 1e-12
        assert abs(at(special, 0.3) - float(gamma(value * 0.3))) < 1e-9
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
    raises(ValueError, p.parametric, lambda t: t)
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
    low, high = s._fitted([(0.0, 1.0), (0.0, 1.0)])[1]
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
        assert [part["layer"] for part in parts] == [0, 1] and length % 4 == 0
        start, size = parts[0]["points"]
        points = floats(data[4 + length + start:][:size])
        assert abs((points[-1] - points[1]) / (points[-2] - points[0]) - 3) < 1e-4
        assert a.value == 3
        ranges = json.loads(ask(address + "fit", {"ranges": [[-1, 1], [-1, 1]]}))
        assert ranges[0][0] < 1 < ranges[0][1]
    finally:
        p.close()
    raises(urllib.error.URLError, ask, address)


def find_browser():
    names = ("chrome", "google-chrome", "chromium", "chromium-browser", "msedge")
    places = [shutil.which(name) for name in names]
    places += [os.path.join(os.environ.get(root, ""), "Google", "Chrome", "Application", "chrome.exe")
               for root in ("PROGRAMFILES", "PROGRAMFILES(X86)")]
    places.append("/opt/pw-browsers/chromium")
    return next((p for p in places if p and os.path.isfile(p)), None)


def test_page_in_a_browser():
    """Opens both kinds of plot in Chrome, if there is one, and asks the page how it went."""
    browser = find_browser()
    if browser is None:
        print("   (no Chrome here, so the page isn't tested)")
        return
    flat, space = Plot(), Plot(3)
    a = flat.slider("a", 2)
    flat.function(lambda x: sin(a * x))
    flat.points([1, 2], [3, 4])
    space.function(lambda x, y: x * y)
    space.parametric(lambda t: [cos(t), sin(t), t])
    for p in (flat, space):
        p.show(wait=False, browser=False)
        folder = tempfile.mkdtemp()
        chrome = subprocess.Popen(
            [browser, "--headless=new", "--no-sandbox", "--no-first-run", "--no-proxy-server",
             "--enable-unsafe-swiftshader", "--remote-debugging-port=0", f"--user-data-dir={folder}",
             p._server.address], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            end = time.monotonic() + 60
            while (p._server.news is None or not p._server.open_pages) and time.monotonic() < end:
                time.sleep(0.1)
            assert p._server.news == {"layers": 2}, p._server.news
            assert p._server.open_pages == 1
        finally:
            chrome.terminate()
            chrome.wait(30)
            p.close()
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    run(globals())
