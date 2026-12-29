"""Plots: key points, zooming far in, saving, and code that runs in the page.

Run: python tests/test_plotting_extras.py [names of tests]   (needs the C++ core)
"""

import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from array import array
from math import cos as fcos, pi as PI, sin as fsin

from checks import raises, run
from test_plotting import ask, drawn, find_browser, FLAT, open_pages, refused

from ashmath import (asinh, cos, exp, find_root, gamma, I, Interval, log, Num, pi, piecewise, Plot, primepi, sin, sqrt, tan,
                     Vector, VectorField)
from ashmath.plotting import key_points
from ashmath.plotting.axes import _DeepAxes
from ashmath.plotting.layers import _Bytes
from ashmath.plotting.server import _deep_points

PATIENT = 60                # what is proven shouldn't depend on how busy this computer is
key_points._PATIENCE = PATIENT
MINE = 7                    # for the code box
SPACE = {"ranges": [(-5.0, 5.0)] * 3, "size": [900, 600], "rough": False}


# ---- key points ----

def found(*functions, view=FLAT, dimensions=2, **options):
    layer = Plot(dimensions).key_points(*functions, **options)
    layer.points(dict(view), _Bytes())
    return layer, {what: sorted(p.place for p in layer.found if p.what == what) for what in {p.what for p in layer.found}}


def close(a, b, error=1e-9):
    return len(a) == len(b) and all(abs(v - w) < error for p, q in zip(a, b) for v, w in zip(p, q))


def test_roots_extremes_and_crossings():
    layer, points = found(sin, lambda x: x / 3)
    assert close(sorted(set(points["root"])), [(k * PI, 0) for k in range(-3, 4)])
    assert close(points["maximum"], [(PI * (2 * k + 0.5), 1) for k in (-1, 0, 1)])
    assert close(points["minimum"], [(PI * (2 * k - 0.5), -1) for k in (-1, 0, 1)])
    assert len(points["crossing"]) == 3
    assert all(abs(fsin(x) - x / 3) < 1e-12 and abs(y - x / 3) < 1e-12 for x, y in points["crossing"])
    assert all(p.proven for p in layer.found) and "all proven" in layer.text()
    layer, points = found(lambda x: x**3 - 3 * x, show="extremes")
    assert points == {"maximum": [(-1, 2)], "minimum": [(1, -2)]}
    layer, points = found(cos, x=(0, 4), show="roots")
    assert close(points["root"], [(PI / 2, 0)])
    # A function that only touches zero can't be proven to do it, but it's there.
    layer, points = found(lambda x: (x - 1)**2)
    assert close(points["root"], [(1, 0)], 1e-6) and not next(p for p in layer.found if p.what == "root").proven
    # Poles aren't roots.
    assert "root" not in found(lambda x: 1 / x)[1]
    assert len(found(tan, show="roots")[1]["root"]) == 7


def test_key_points_are_quick():
    key_points._PATIENCE = 1                 # as for everyone
    try:
        look_quickly()
    finally:
        key_points._PATIENCE = PATIENT


def look_quickly():
    for f in (gamma, primepi, lambda x: sin(x**2), lambda x: Num(0) * x, lambda x: x if x > 0 else -x):
        start = time.monotonic()
        found(f)
        assert time.monotonic() - start < 6, f


def test_key_points_of_surfaces():
    layer, points = found(lambda x, y: x**3 - 3 * x + y**2, view=SPACE, dimensions=3)
    assert close(points["minimum"], [(1, 0, -2)]) and close(points["saddle"], [(-1, 0, 2)])
    layer, points = found(lambda x, y: sin(x) * cos(y), view=SPACE, dimensions=3)
    assert all(abs(fcos(x) * fcos(y)) < 1e-9 and abs(fsin(x) * fsin(y)) < 1e-9 for p in points.values() for x, y, z in p)


def test_key_points_follow_sliders():
    p = Plot()
    a = p.slider("a", 1, low=-5, high=5)
    layer = p.key_points(lambda x: x - a, show="roots")
    for value in (1, 2.5):
        a.value = value
        layer.points(dict(FLAT), _Bytes())
        assert [q.place for q in layer.found] == [(value, 0)]


# ---- far in ----

def test_zoom_past_floats():
    before = Num.precision
    try:
        Num.precision = 80
        r = find_root(lambda x: cos(x) - x, 0.7)
        Num.precision = 50
        w = Num("1e-40")
        p = Plot(x=(r - w, r + w), y=(r - w, r + w))
        p.function(cos)
        p.function(lambda x: x)
        p.implicit(lambda x, y: x * y, lambda x, y: cos(x)**2)
        base = [Num(b) for b in p._base]
        view = dict(FLAT, ranges=p._ranges, axes=_DeepAxes(base), deep=True)
        ends = []
        for layer in p.layers[:2]:
            out = _Bytes()
            about = _deep_points(layer, view, base, out)
            points = array("f", b"".join(out.pieces)[about["points"][0]:][:about["points"][1]])
            (sx, sy), (cx, cy) = about["scale"], about["center"]
            ends.append((points[0] / sx + cx, points[1] / sy + cy, points[-2] / sx + cx, points[-1] / sy + cy))
        for (x, y, u, v), slope in zip(ends, (-fsin(float(r)), 1)):
            assert abs((v - y) / (u - x) - slope) < 1e-4 and u - x > 1.9e-40, (x, y, u, v)
        contours = Plot().contours(lambda x, y: x * y)
        assert _deep_points(contours, view, base, _Bytes()) == {"far": True}
        assert drawn(p.function(lambda x: 2 * x), FLAT)          # floats work again afterwards
        raises(ValueError, p.scale, x=2)
    finally:
        Num.precision = before


# ---- saving ----

def test_save_as_python():
    p = Plot(title="Waves", x=(-5, 5))
    a = p.slider("a", 1, low=0, high=5)
    p.function(lambda x: sin(a * x) / 3, color="red").style(width=5)
    p.function(primepi)
    p.function(piecewise((sin, (None, 0)), (lambda x: x**2, (0, None))))

    def step(x):
        if x > 1:
            return x
        return -x
    p.function(step)
    p.parametric(Vector(cos, sin))
    p.points([1, 2], [Num("0.1"), a])
    p.key_points(cos, lambda x: x / 3 + pi() / 7)
    p.slopes(lambda x, y: x - y).add(1, 2)
    p.scale(y=(2, asinh))
    p.distribution("normal", a, 2, area=(0, 1))
    p.heatmap([[1, 2], [3, 4]])
    p.text("hi", 1, a)
    p.remove(p.function(exp))
    space = Plot(3)
    space.field(VectorField(lambda x, y, z: y, lambda x, y, z: -x, lambda x, y, z: Num(1) / 5))
    space.view(angle=(3, 4))
    folder = tempfile.mkdtemp()
    try:
        for plot in (p, space):
            one, two = os.path.join(folder, "one.py"), os.path.join(folder, "two.py")
            plot.save(one)
            again = Plot.open(one)
            again.save(two)
            with open(one, encoding="utf-8") as first, open(two, encoding="utf-8") as second:
                text = first.read()
                assert text == second.read()
            assert [str(l) for l in again.layers] == [str(l) for l in plot.layers]
        assert "exp" not in text
        k = 3
        p.function(lambda x: x if x > k else 1)                  # k is not in the file
        raises(ValueError, p.save, one)
        raises(ValueError, p.save, os.path.join(folder, "plot.docx"))
    finally:
        shutil.rmtree(folder)


def test_save_as_a_page():
    """The file works without Python, and may not load anything."""
    folder = tempfile.mkdtemp()
    browser = find_browser()
    try:
        flat, space = Plot(title="</script><b>"), Plot(3)
        for p in (flat, space):
            a = p.slider("a", 1, low=0, high=2)
            p.function((lambda x: sin(a * x)) if p is flat else (lambda x, y: a * x * y))
            p.text("here", *[0] * p.dimensions)
            path = os.path.join(folder, "plot.html")
            p.save(path, steps=3)
            assert a.value == 1
            with open(path, encoding="utf-8") as file:
                text = file.read()
            still = json.loads(re.search(r'<script id="still" type="application/json">(.*?)</script>', text).group(1))
            assert len(still["frames"]["a"]) == 3 and len(still["frames"][""]) > 100
            assert "default-src 'none'" in text and "<title>&lt;/script>&lt;b></title>" in text or p is space
            if browser:
                done = subprocess.run(
                    [browser, "--headless=new", "--no-sandbox", "--no-first-run", "--enable-unsafe-swiftshader",
                     f"--user-data-dir={os.path.join(folder, 'chrome')}", "--virtual-time-budget=8000", "--dump-dom",
                     "file://" + path.replace(os.sep, "/")], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90)
                page = done.stdout.decode()
                assert page.count('class="layer"') == 2, page[:3000]
                assert re.search(r'<div id="notice"[^>]*hidden', page), page[:3000]
        raises(ValueError, flat.save, path, steps=-1)
        flat.save(path, steps=0)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ---- code and events in the page ----

def test_code_box():
    p = Plot()
    a = p.slider("a", 2, low=0, high=5)
    p.show(wait=False, browser=False)

    def code(text, **sliders):
        return json.loads(ask(p._server.address + "run", {"code": text, "sliders": sliders}))
    try:
        answer = code("k = MINE + 1\nprint('k is', k)\nk*2")
        assert answer["good"] and answer["text"] == "k is 8\n16", answer
        shape = answer["shape"]
        answer = code("p.function(lambda x: a*x + k)\n1/0")
        assert not answer["good"] and answer["text"] == "Line 2: ZeroDivisionError: division by zero"
        assert answer["shape"] > shape and len(p.layers) == 1
        assert all(abs(y - (2 * x + 8)) < 1e-3 for x, y in filter(None, drawn(p.layers[0], FLAT)))
        shape = answer["shape"]
        answer = code("a.value = 3", a=1)
        assert a.value == 3 and answer["sliders"] == {"a": 3} and answer["shape"] == shape
        assert "SyntaxError" in code("x = = 3")["text"]
        assert not code("p.show()")["good"]
        assert code("MINE = 8")["good"] and MINE == 7
        p.settings(code_box=False)
        assert refused(p._server.address + "run", {"code": "1", "sliders": {}}) == 500
    finally:
        p.close()


def test_events():
    p = Plot()
    a, b = p.slider("a", 2, low=0, high=5), p.slider("b", 1, low=0, high=5)
    seen = []

    @p.on("click")
    def mark(x, y):
        p.points([x], [y])

    @p.on("slider")
    def moved(name, value):
        seen.append((name, value))
        b.value = value / 2
    p.on("frame", lambda seconds: seen.append(seconds))
    p.scale(x=2)
    p.show(wait=False, browser=False)

    def event(**asked):
        return json.loads(ask(p._server.address + "event", asked))
    try:
        assert sorted(json.loads(ask(p._server.address + "about", {}))["events"]) == ["click", "frame", "slider"]
        event(event="click", place=[4, 3], sliders={})
        assert len(p.layers) == 1 and close(drawn(p.layers[0], FLAT), [(2, 3)], 1e-6)
        answer = event(event="slider", name="a", sliders={"a": 4})
        assert answer["sliders"] == {"a": 4, "b": 2}
        event(event="frame", seconds=1.5, sliders={})
        assert seen == [("a", 4), 1.5]
        p.on("frame", None)
        event(event="frame", seconds=2, sliders={})
        assert seen == [("a", 4), 1.5]
        raises(ValueError, p.on, "hover", print)
        text = ask(p._server.address + "program", {"sliders": {"a": 1}}).decode()
        assert text.startswith("from ashmath import *")
        assert b'id="still"' in ask(p._server.address + "html", {
            "ranges": [[-1, 1], [-1, 1]], "size": [300, 300], "sliders": {"a": 1, "b": 1}, "settings": p._settings,
            "styles": [l._style for l in p.layers], "equal": False, "angle": [0, 0], "pins": []})
    finally:
        p.close()


def test_playing_sliders():
    p = Plot()
    a, b = p.slider("a", 1, low=0, high=5, speed=2, end="stop"), p.slider("b", 1, 0, 5, loop=True)
    n = p.input_box("n", 3)
    m = p.input_box("m", 3, low=0, high=9)
    p.function(lambda x: a * x**n + b + m)
    assert (a.speed, a.end, a.box, a.loop) == (2, "stop", False, False) and (b.speed, b.end, b.loop) == (1, "loop", True)
    assert n.box and n.end == "grow" and m.box and m.end == "back" and (m.low, m.high) == (0, 9)
    n.value = 1e6
    n.box = False
    assert n.box, "it has no ends for a slider"
    n.value, a.value = 3, 50                      # as if it kept growing
    for wrong in (lambda: p.slider("c", end="up"), lambda: p.slider("c", speed=-1), lambda: p.input_box("a"),
                  lambda: setattr(a, "end", "up"), lambda: setattr(a, "speed", float("inf"))):
        raises(ValueError, wrong)
    assert "c" not in p.sliders
    p.show(wait=False, browser=False)
    try:
        about = json.loads(ask(p._server.address + "about", {}))
        assert about["settings"]["click_points"] is False
        assert [(s["speed"], s["end"], s["box"], s["endless"]) for s in about["sliders"]] == [
            (2, "stop", False, False), (1, "loop", False, False), (1, "grow", True, True), (1, "back", True, False)]
        state = json.loads(ask(p._server.address + "playing", {"name": "b", "speed": 0.5, "end": "grow", "box": True}))
        assert state["playing"]["b"] == [0.5, "grow", True] and (b.speed, b.end, b.box) == (0.5, "grow", True)
    finally:
        p.close()
    with tempfile.TemporaryDirectory() as folder:
        p.save(os.path.join(folder, "a.py"))
        again = Plot.open(os.path.join(folder, "a.py"))
        p.save(os.path.join(folder, "a.html"), steps=3)
    for name, slider in p.sliders.items():
        assert [getattr(again.sliders[name], k) for k in ("value", "low", "high", "speed", "end", "box")] == [
            getattr(slider, k) for k in ("value", "low", "high", "speed", "end", "box")]


def test_in_a_browser():
    flat, space = Plot(), Plot(3)
    flat.key_points(sin, lambda x: x / 3)
    flat.key_points(lambda x: abs(x - 1), color="red")
    flat.text("words", 1, 2)
    space.key_points(lambda x, y: sin(x) * cos(y))
    space.text("words", 0, 0, 0)
    deep = Plot(x=(Num(1) / 3 - Num("1e-30"), Num(1) / 3 + Num("1e-30")), y=(Num(1) / 9 - Num("1e-30"), Num(1) / 9 + Num("1e-30")))
    deep.function(lambda x: x**2)
    deep.implicit(lambda x, y: x * y, Num(1) / 27)
    open_pages(flat, space, deep)


if __name__ == "__main__":
    run(globals())
