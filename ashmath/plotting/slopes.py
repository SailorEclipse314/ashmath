"""Calculus on a graph: tangents, Taylor polynomials and Riemann sums."""

from array import array

from ..calculus.derivatives import derivative
from ..calculus.taylor_series import taylor
from ..calculus.vector_calculus import gradient
from ..core.expressions import _evaluate
from ..core.num import Num
from .axes import ORDINARY
from .drawing import _Function, _names_of
from .layers import _CurveLayer, _ends, _listed_all, _SurfaceLayer
from .sliders import _real
from .statistics import _BarsLayer

__all__ = []

_RULES = ("left", "right", "middle", "trapezoid")
_NONE = float("nan")


class _Touching:
    """For a line or a plane that touches a graph at a place: a dot there, and a legend with the
    numbers as they are now."""

    def _touch(self, f, at, slopes, sliders):
        def all_(*x):
            return [f(*x)] + slopes(*x)
        all_._names = _names_of(f)
        self.at, self.place = at, _Function(all_, len(at), len(at) + 1, sliders)
        self.touched = _Function(f, len(at), 1, sliders)

    def _now(self):
        """The place, and then the height and the slopes there."""
        x = [_real(v, "at") for v in self.at]
        return x, list(_listed_all(self.place.drawer.values(array("d", x).tobytes(), len(x),
                                                            self.place.slider_values())))

    def _usual_text(self):
        x, (_, *slopes) = self._now()
        names = self.touched.names
        where = ", ".join(f"{n} = {v:.4g}" for n, v in zip(names, x))
        if any(s != s for s in slopes):
            return f"no tangent of {self.touched.text()} at {where}"
        return f"tangent of {self.touched.text()} at {where}, " + \
            (f"slope {slopes[0]:.4g}" if len(x) == 1 else f"slopes {slopes[0]:.4g} and {slopes[1]:.4g}")


class _TangentLine(_Touching, _CurveLayer):
    def points(self, view, out):
        frame = super().points(view, out)
        axes, (x, (y, _)) = view.get("axes", ORDINARY), self._now()
        spot = [axes.places(d, [v])[0] for d, v in enumerate(x + [y])]
        if self._style["dots"] and all(abs(v) < 1e300 for v in spot):
            frame["dots"] = [[(v - c) * s for v, c, s in zip(spot, frame["center"], frame["scale"])] + [True]]
        return dict(frame, label=self.text())


class _TangentPlane(_Touching, _SurfaceLayer):
    def points(self, view, out):
        return dict(super().points(view, out), label=self.text())


class _TaylorLayer(_CurveLayer):
    """The Taylor polynomial of f. Its center and degree may be sliders, so that it's worked out again
    when they change."""

    def __init__(self, f, at, degree, x, sliders, changed, style):
        self.around, self.degree, self.numbers, self._known = at, degree, sliders, None
        self.whole = _Function(f, 1, 1, sliders)
        super().__init__(self._polynomial(), 2, x, True, sliders, changed, style)
        self.f = f

    def _polynomial(self):
        now = _real(self.around, "at"), int(round(_real(self.degree, "degree"))), \
            tuple(s.value for s in self.numbers.values())
        if self._known is None or self._known[0] != now:
            old = Num.precision
            Num.precision = min(old, 30)
            try:
                terms = list(taylor(self.whole.f if self.whole.trees is None else self._traced(), Num(now[0]), now[1]))
            finally:
                Num.precision = old
            terms = [float(c) for c in terms]

            def polynomial(x):
                total = 0
                for c in reversed(terms):
                    total = total*(x - now[0]) + c
                return total
            self._known = now, polynomial
        return self._known[1]

    def _traced(self):
        tree = self.whole._with_numbers()[0]
        return lambda x: _evaluate(tree, [x], {})

    def _fresh(self):
        f = self._polynomial()
        if self.function.f is not f:
            self.function = _Function(f, 1, 2, self.function.sliders, 1)

    def _usual_text(self):
        at, degree = _real(self.around), int(round(_real(self.degree)))
        return f"Taylor polynomial of {self.whole.text()} at {at:.4g}, degree {degree}"

    def _deep_functions(self):
        return None

    def points(self, view, out):
        self._fresh()
        return dict(super().points(view, out), label=self.text())

    def some_points(self, ranges, axes):
        self._fresh()
        return super().some_points(ranges, axes)


class _RiemannLayer(_BarsLayer):
    """The bars of a Riemann sum."""

    uneven = False

    def __init__(self, f, ranges, n, rule, sliders, changed, style):
        super().__init__(len(ranges) + 1, changed, style)
        self.kind = "riemann"
        self.ranges, self.n, self.rule = ranges, n, rule
        self.function = _Function(f, len(ranges), 1, sliders)
        self.function.try_at(*[sum(_ends(r)) / 2 for r in ranges])
        self._count()

    def _count(self):
        n = int(round(_real(self.n, "n")))
        most = 2000 if self.dimensions == 2 else 60
        if not 1 <= n <= most:
            raise ValueError(f"n must be from 1 to {most}")
        return n

    def _values(self, inputs):
        f = self.function
        return _listed_all(f.drawer.values(array("d", inputs).tobytes(), self.dimensions - 1, f.slider_values()))

    def _edges(self, d):
        (a, b), n = _ends(self.ranges[d]), self._count()
        return [a + (b - a) * k / n for k in range(n + 1)]

    def bars(self, ranges=None):
        part = {"left": 0.0, "right": 1.0, "middle": 0.5}.get(self.rule, 0.5)
        cells = [[(p, q) for p, q in zip(e, e[1:])] for e in map(self._edges, range(self.dimensions - 1))]
        if self.dimensions == 2:
            places = [(c,) for c in cells[0]]
        else:
            places = [(c, e) for c in cells[0] for e in cells[1]]
        heights = self._values([a + (b - a) * part for place in places for a, b in place])
        return [place + (h,) for place, h in zip(places, heights)]

    def sum(self):
        """The Riemann sum as it is now."""
        if self.rule == "trapezoid":
            edges = self._edges(0)
            y = self._values(edges)
            return (edges[1] - edges[0]) * (sum(y) - (y[0] + y[-1]) / 2)
        total = 0.0
        for *place, height in self.bars():
            for a, b in place:
                height *= b - a
            total += height
        return total

    def _usual_text(self):
        n, total = self._count(), self.sum()
        many = f"{n}" if self.dimensions == 2 else f"{n}x{n}"
        what = "trapezoids" if self.rule == "trapezoid" else "bars" if self.dimensions == 2 else "boxes"
        return f"{many} {what} under {self.function.text()}: " + (f"{total:.6g}" if total == total else "no sum")

    def points(self, view, out):
        if self.rule != "trapezoid":
            return dict(super().points(view, out), label=self.text())
        axes, shown = view.get("axes", ORDINARY), view["ranges"]
        center = [sum(r) / 2 for r in shown]
        scale = [n / (r[1] - r[0]) for n, r in zip(view["size"], shown)]
        edges = self._edges(0)
        x, y = axes.places(0, edges), axes.places(1, self._values(edges))
        base, shape = axes.shown(1, 0.0), array("f")

        def place(d, v):
            return max(-1e6, min(1e6, (v - center[d]) * scale[d]))
        for a, b, p, q in zip(x, x[1:], y, y[1:]):
            if a == a and b == b and p == p and q == q:
                corners = [(a, base), (a, p), (b, q), (b, base), (a, base)]
                shape.extend(v for u, w in corners for v in (place(0, u), place(1, w)))
                shape.extend((_NONE, _NONE))
        spot = out.add(shape.tobytes())
        return {"center": center, "scale": scale, "fill": spot, "points": spot, "label": self.text()}


def _tangent_line(f, at, x, sliders, changed, style):
    slope, a = derivative(f), at[0]
    layer = _TangentLine(lambda x: f(a) + slope(a)*(x - a), 2, x, True, sliders, changed, style)
    layer._touch(f, at, lambda x: [slope(x)], sliders)
    layer.f = f
    return layer


def _tangent_plane(f, at, ranges, sliders, changed, style):
    (a, b), both = at, gradient(f)

    def slopes(x, y):
        return list(both(x, y))

    def plane(x, y):
        p, q = slopes(a, b)
        return f(a, b) + p*(x - a) + q*(y - b)
    layer = _TangentPlane(plane, ranges, True, None, sliders, changed, style)
    layer._touch(f, at, slopes, sliders)
    layer.f = f
    return layer
