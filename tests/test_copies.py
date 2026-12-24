"""Shapes made of smaller copies of themselves: p.copies.

Run: python tests/test_copies.py [names of tests]   (needs the C++ core)
"""

import json
import os
import tempfile
from array import array

from checks import raises, run
from test_plotting import ask, open_pages

from ashmath import cos, exp, I, log as log10, Num, pi, Plot, sin
from ashmath.plotting.layers import _Bytes

TRIANGLE = [lambda x, y: [x/2, y/2], lambda x, y: [x/2 + 0.5, y/2], lambda x, y: [x/2 + 0.25, y/2 + 0.5]]
CORNER = [lambda x, y: [x/2, y/2], lambda x, y: [x/2 + 0.5, y/2], lambda x, y: [x/2, y/2 + 0.5]]
FERN = [lambda x, y: [0, 0.16*y], lambda x, y: [0.85*x + 0.04*y, -0.04*x + 0.85*y + 1.6],
        lambda x, y: [0.2*x - 0.26*y, 0.23*x + 0.22*y + 1.6], lambda x, y: [-0.15*x + 0.28*y, 0.26*x + 0.24*y + 0.44]]


def cells(layer, x=(0, 1), y=(0, 1), size=(64, 64), **more):
    """{(column, row): (dots, which copy)} of what the page gets, without the empty ones, and the rest."""
    out = _Bytes()
    about = layer.points(dict({"ranges": [x, y], "size": list(size), "rough": False}, **more), out)
    data = b"".join(out.pieces)
    picture, = about["pictures"]
    (columns, rows), (start, length) = picture["counts"], picture["values"]
    values = array("f", data[start:start + length])
    assert len(values) == columns * rows
    return {(k % columns, k // columns): (round((v % 1)**2 * (about["most"] + 1)), int(v))
            for k, v in enumerate(values) if v >= 0}, about


def inside(k):
    """Is this place on a grid, of 64 by 64 for example, in the shape of CORNER? Then its column and row
    never have a 1 in the same place in base 2."""
    return k[0] & k[1] == 0


def test_the_right_places():
    found, about = cells(Plot().copies(CORNER, x=(0, 1), y=(0, 1)))
    assert about["pictures"][0]["counts"] == [64, 64]
    assert set(found) == {(i, j) for i in range(64) for j in range(64) if inside((i, j))}
    for (i, j), (_, copy) in found.items():             # which copy it is in
        assert copy == (1 if i >= 32 else 2 if j >= 32 else 0)
    # Each place has about as many dots, and the picture is the same each time.
    dots = [n for n, _ in found.values()]
    assert min(dots) > 0.7 * about["usual"] and max(dots) == about["most"] < 1.4 * about["usual"]
    assert cells(Plot().copies(CORNER, x=(0, 1), y=(0, 1)))[0] == found


def test_far_zoomed_in():
    """Close to the point (0, 0) this shape is the same at each size, and all dots must be there."""
    small = 2.0 ** -30
    found, about = cells(Plot().copies(CORNER, x=(0, small), y=(0, small), points=100000), (0, small), (0, small))
    assert set(found) == {(i, j) for i in range(64) for j in range(64) if inside((i, j))}
    assert 80000 < sum(n for n, _ in found.values()) <= 100000
    # Around another point of it, 1/3 = 0.010101... and 2/3 = 0.101010... in base 2
    a, b = 1 / 3, 2 / 3
    found, _ = cells(Plot().copies(CORNER), (a - 1e-9, a + 1e-9), (b - 1e-9, b + 1e-9))
    assert any(abs(i - 32) <= 1 and abs(j - 32) <= 1 for i, j in found)
    assert not cells(Plot().copies(CORNER), (0.7, 0.71), (0.7, 0.71))[0]          # nothing is there


def test_formulas_agree():
    """Functions in Python and those of complex numbers must give the same shape."""
    def slow(x, y):
        return [x/2, y/2] if x < 1e9 else [x, y]
    want = {(i, j) for i in range(64) for j in range(64) if inside((i, j))}
    layer = Plot().copies([slow] + CORNER[1:], x=(0, 1), y=(0, 1), points=100000)
    assert not layer.fast and set(cells(layer)[0]) == want
    layer = Plot().copies([lambda z: z/2, lambda z: z/2 + 0.5, lambda z: z/2 + I/2], x=(0, 1), y=(0, 1))
    assert layer.complex and set(cells(layer)[0]) == want


def test_curved():
    """x and y squared: each dot of the shape must be a dot of the straight one after the root."""
    bent = [lambda x, y: [x/4, y/4], lambda x, y: [(abs(x)**0.5/2 + 0.5)**2, y/4],
            lambda x, y: [x/4, (abs(y)**0.5/2 + 0.5)**2]]
    found, _ = cells(Plot().copies(bent, x=(0, 1), y=(0, 1)), size=(512, 512))
    assert len(found) > 2000
    for i, j in found:
        # The squares of 16 by 16 that this place touches
        some = [(int(min(15, 16 * (u / 512) ** 0.5)), int(min(15, 16 * (v / 512) ** 0.5)))
                for u in (i, i + 1) for v in (j, j + 1)]
        assert any(inside(k) for k in some), (i, j)


def test_weights():
    found, _ = cells(Plot().copies(CORNER, weights=[2, 1, 1], x=(0, 1), y=(0, 1), points=100000))
    parts = [sum(n for n, copy in found.values() if copy == k) for k in range(3)]
    assert abs(parts[0] / sum(parts) - 0.5) < 0.01 and abs(parts[1] / sum(parts) - 0.25) < 0.01
    # Without them a larger copy gets more dots: 1/2 + 1/4 + 1/4 of a line.
    line = [lambda x, y: [x/2, 0], lambda x, y: [x/4 + 0.5, 0], lambda x, y: [x/4 + 0.75, 0]]
    found, _ = cells(Plot().copies(line, x=(0, 1), points=100000), y=(-0.5, 0.5))
    dots = [sum(n for (i, _), (n, _) in found.items() if a <= i < b) for a, b in ((0, 32), (32, 48), (48, 64))]
    assert abs(dots[0] / sum(dots) - 0.5) < 0.03 and abs(dots[1] / sum(dots) - 0.25) < 0.03
    # A copy that is never used
    found, _ = cells(Plot().copies(CORNER, weights=[1, 1, 0]), y=(-0.1, 0.9))
    assert {copy for _, copy in found.values()} == {0, 1}


def test_the_fern():
    p = Plot()
    p.copies(FERN)
    (x, y), equal = p._start()
    assert equal and -3 < x[0] < -2.2 and 2.6 < x[1] < 3.3 and -0.6 < y[0] < 0 and 9.99 < y[1] < 10.6
    q = Plot(x=(0, 1), y=(1, 3))
    q.copies(FERN)
    assert q._start() == ([(0, 1), (1, 3)], True)


def test_things_that_move():
    p = Plot()
    a, A = p.slider("a", 0.5, low=0, high=1), p.point("A", (0, 1))
    layer = p.copies([lambda x, y: [x/2, y/2], lambda x, y: [x/2 + a, y/2], lambda x, y: [(x + A.x)/2, (y + A.y)/2]],
                     weights=[1, 1, a], x=(0, 1), y=(0, 1))
    assert {k for k in cells(layer)[0]} == {(i, j) for i in range(64) for j in range(64) if inside((i, j))}
    A.value = (0, 0)
    assert {j for _, j in cells(layer)[0]} == {0}


def test_other_axes():
    p = Plot()
    p.scale(x=log10)
    layer = p.copies([lambda x, y: [x/10 + 1, y/2], lambda x, y: [x/10 + 9, y/2 + 0.5]])        # x is from 1.1 to 10
    found, about = cells(layer, x=(0, 1), axes=p._axes_now())
    edges = [log10(Num(v)) for v in (1.1, 2, 9.1, 10)]
    first, last = about["pictures"][0]["box"][0]
    wide = about["pictures"][0]["counts"][0]
    for i, _ in found:
        x = first + (last - first) * (i + 0.5) / wide
        assert edges[0] - 0.02 < x < edges[1] + 0.02 or edges[2] - 0.02 < x < edges[3] + 0.02


def test_mistakes():
    p = Plot()
    for bad in [[], 3, [3], [lambda x, y, z: [x, y]], [lambda x, y: [x, y, x]], [lambda x, y: x]]:
        raises(ValueError, p.copies, bad)
    for bad in [{"weights": [1]}, {"weights": [1, -1, 1]}, {"weights": [0, 0, 0]}, {"colors": "fire"}, {"points": 0},
                {"points": 1e10}]:
        raises(ValueError, p.copies, TRIANGLE, **bad)
    raises(TypeError, p.copies, TRIANGLE, width=3)
    raises(TypeError, p.copies, [lambda z: [z, z]])
    raises(ValueError, Plot(3).copies, TRIANGLE)
    raises(ValueError, p.heatmap, lambda x, y: x, colors="copies")
    assert not p.layers
    for by in (1.1, 2, 100):                                                # it gets larger
        raises(ValueError, p.copies([lambda x, y: [by*x, by*y + 1]])._run)
    assert repr(p.copies(TRIANGLE)) == "<copies shape of 3 copies>"


def test_styles():
    layer = Plot().copies(TRIANGLE, color="red")
    assert layer.style(colors="copies")._style["color"] is None
    assert layer.style(color="blue")._style["colors"] is None
    small, large = (cells(layer, size=(200, 200), rough=r)[1]["pictures"][0]["counts"] for r in (True, False))
    assert small[0] * 2 == large[0]


def test_saving():
    p = Plot()
    a = p.slider("a", 0.5, low=0, high=1)
    p.copies([lambda x, y: [x/2, y/2], lambda x, y: [x/2 + a, y/2]], weights=[1, a], colors="copies", points=5000)
    p.copies([lambda z: (1 + I)*z/2, lambda z: 1 - (1 - I)*z/2]).style(color="green")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "c.py")
        p.save(path)
        q = Plot.open(path)
        assert [l._style for l in q.layers] == [l._style for l in p.layers]
        assert [cells(l) for l in q.layers] == [cells(l) for l in p.layers]
        p.save(os.path.join(folder, "c.html"))


def test_page():
    p = Plot()
    layer = p.copies([lambda z: z/2, lambda z: z/2 + 1])
    p.show(wait=False, browser=False)
    try:
        about = json.loads(ask(p._server.address + "about", {}))
        assert about["settings"]["x_label"] == "Re" and "copies" in about["layers"][0]["maps"]
        ask(p._server.address + "points", {"ranges": [(0, 2), (-1, 1)], "size": [100, 100], "rough": False, "layers": [0],
                                         "styles": {"0": {"points": 300}}})
        assert layer._style["points"] == 300
    finally:
        p.close()


def test_page_in_a_browser():
    p = Plot()
    p.copies(TRIANGLE)
    p.copies(FERN, colors="viridis")
    p.copies([lambda z: z/3, lambda z: exp(I*pi()/3)*z/3 + 1], colors="copies")
    p.copies([lambda x, y: [sin(x), y/2], lambda x, y: [cos(y)/2, x/2]], color="red")
    open_pages(p)


if __name__ == "__main__":
    run(globals())
