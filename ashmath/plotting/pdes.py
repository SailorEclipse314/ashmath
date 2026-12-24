"""Partial differential equations: solving them in C++ with ordinary floats, and showing them.

This takes the same equations, sides and starting values as solve_pde. That one checks
every digit, so it needs seconds for a point. A picture needs only a few digits, but at
thousands of places and times, and again whenever a slider moves."""

from array import array

from ..core.expressions import Expr, _as_expr
from ..core.num import Num
from ..core.state import _drawing, _Live, _naming, _tracing
from ..differential_equations.pde import _Grid, _parse_key, _pde_setup, PDESolution
from .drawing import _Function, _Solution, Drawer
from .layers import _CURVE, _CurveLayer, _ends, _HEAT, _SurfaceLayer
from .levels import _HeatLayer
from .sliders import _real

__all__ = []

_ACCURACY = 1e-5
_MOST_WORK = 1e8            # places times stages, a few seconds


class _Solver:
    """A partial differential equation, ready to be solved for the sliders as they are."""

    def __init__(self, F, domain, boundary, initial, sliders):
        if isinstance(F, PDESolution):
            if domain is not None or boundary is not None or initial is not None:
                raise ValueError("a solution of solve_pde already has its domain and its conditions")
            if F.problem is None:
                raise ValueError("this solution doesn't have its equation. Give the plot the equation, "
                                 "as for solve_pde")
            F, domain, boundary, initial = F.problem
        elif domain is None:
            raise ValueError("this needs a domain, like (0, 1), or [(0, 1), (0, 2)] for x and y")
        domain, self.dims, self.timed, self.space, self.conditions, self.around, initial, self.order = \
            _pde_setup(F, domain, boundary, initial)
        self.domain = [(float(a), float(b)) for a, b in domain]
        self.F, self.sliders = F, sliders
        self.orders = self._derivatives()
        if any(sum(k) == 0 or max(k) > 4 for k in self.orders):
            raise ValueError("plots can use derivatives of order 1 to 4")
        first = self._first = (1 if self.timed else 0) + self.dims + 1

        def whole(*x):
            return F(*x[:first], lambda *key: x[first + self.orders.index(_parse_key(self.space, key))])
        whole._names = [f"x{k}" for k in range(first + len(self.orders))]
        self.function = _Function(whole, first + len(self.orders), 1, sliders)
        place = ["t"] * self.timed + list(self.space)
        self.start = [self._given(g, list(self.space)) for g in initial or []]
        self.sides = {name: c and self._given(c.g, place) for name, c in self.conditions.items()}
        if not self.timed and not self.around and not all(self.conditions.values()):
            raise ValueError("without a time, every side needs a condition")
        self._kept, self.time = {}, None         # time: the slider that only chooses the frame

    def _derivatives(self):
        """Which derivatives of u the equation has, as (how often in x, how often in y)."""
        found, first = [], (1 if self.timed else 0) + self.dims + 1

        def D(*key):
            orders = _parse_key(self.space, key)
            if orders not in found:
                found.append(orders)
            return Expr("x", first + found.index(orders))
        for switch in (_tracing, _naming, _drawing):
            switch[0] += 1
        try:
            tree = _as_expr(self.F(*[Expr("x", k) for k in range(first)], D))
        except Exception:
            tree = None
        finally:
            for switch in (_tracing, _naming, _drawing):
                switch[0] -= 1
        if tree is None:
            self.F(*[Num(1) / 3] * first, lambda *key: Num(1) / 3)     # a mistake shows up here
            raise ValueError("the equation can't be written as a formula, which plots need. Use "
                             "piecewise in place of an if statement")
        return found

    def _given(self, g, names):
        """A number, slider or function on the domain as a _Function."""
        if callable(g) and not isinstance(g, _Live):
            f = g
        else:
            def f(*x):
                return g._now() if isinstance(g, _Live) else Num(g)
            f._names = names
        return _Function(f, len(names), 1, self.sliders)

    @staticmethod
    def _data(f):
        return f.drawer, f.slider_values()

    def solve(self, times, sizes):
        """A _Frames with the values at these times (None if nothing depends on the time)."""
        now = self._now(times, sizes)
        if now not in self._kept:
            if len(self._kept) > 3:
                del self._kept[next(iter(self._kept))]
            self._kept[now] = self._solved(times, sizes)
        return self._kept[now]

    def _now(self, times, sizes):
        return (tuple(s.value for s in self.sliders.values() if s is not self.time), tuple(times or ()),
                tuple(sizes))

    def knows(self, times, sizes):
        """Has it been solved for this already?"""
        return self._now(times, sizes) in self._kept

    def _solved(self, times, sizes):
        low, high = zip(*self.domain)
        sides = []
        for d, names in enumerate(_Grid.SIDES):
            for name in names:
                c = self.conditions.get(name)
                sides.append("around" if d in self.around else None if c is None else
                             (_real(c.a), _real(c.b), self._data(self.sides[name])))
        values, count, tired = Drawer.solve_equation(
            low, high, sizes, self._data(self.function), [tuple(k) + (0,) * (2 - self.dims) for k in self.orders],
            sides, self.order, [self._data(f) for f in self.start], times or (), _ACCURACY,
            _MOST_WORK if self.function.fast else _MOST_WORK / 100)
        return _Frames(values, count, tired, times, sizes, self.domain)


class _Frames:
    """A solution: its values on a grid, at some times."""

    def __init__(self, values, count, tired, times, sizes, domain):
        self.values = array("d")
        self.values.frombytes(values)
        self.count, self.times, self.domain, self.tired = count, list(times or [0.0]), domain, tired
        self.shape = [n + 1 for n in sizes]
        self.size = 1
        for n in self.shape:
            self.size *= n
        fine = [v for v in self.values if v - v == 0]
        self.limits = (min(fine), max(fine)) if fine else (0.0, 1.0)
        self.whole = count == len(self.times)

    def problem(self):
        """What to tell the user if the solution doesn't reach the last time, or None."""
        if self.whole:
            return None
        if not self.count:
            return "couldn't solve this equation. Is there a solution, and only one?"
        where = f"the solution stops at t = {self.times[self.count - 1]:.4g}"
        return f"{where}, because going on would take too long" if self.tired else \
            f"{where}, because it gets infinite or the equation has no value there"

    def at(self, time):
        """The values at a time, blended between two frames. NaN after the last one."""
        times, k = self.times, 0
        while k + 1 < len(times) and times[k + 1] <= time:
            k += 1
        if k + 1 >= len(times) or time <= times[0]:
            return self.frame(k)
        part = (time - times[k]) / (times[k + 1] - times[k])
        if part < 1e-9:
            return self.frame(k)
        return array("d", [a + (b - a) * part for a, b in zip(self.frame(k), self.frame(k + 1))])

    def frame(self, k):
        if k >= self.count:
            return array("d", [float("nan")]) * self.size
        return self.values[k * self.size:(k + 1) * self.size]

    def table(self, values, shape, ranges, graph=False):
        """A Drawer for values on a grid that includes the ends of the ranges."""
        edges = []
        for n, (a, b) in zip(list(shape) + [1], list(ranges) + [(0.0, 1.0)]):
            half = (b - a) / (n - 1) / 2 if n > 1 else 0
            edges += [a - half, b + half]
        inputs = len(shape)
        return Drawer.table(shape[0], shape[1] if inputs > 1 else 1, edges[:4], True, values.tobytes(), inputs,
                            graph)


class _Moving(_Solution):
    """A solution as the function that a layer draws, used like a _Function.

    show is "history" for u against x and t, "line" for u against x at one time, and "plane" for
    u against x and y. graph also gives x and y (or t), for a curve or a surface."""

    fast, trees, quick, used = True, None, False, 0

    def __init__(self, solver, show, times, time, graph, detail):
        self.solver, self.show, self.times, self.time = solver, show, times, time
        self.graph, self.detail, self.rough = graph, detail, False
        self._known = None

    def slider_values(self):
        return []

    def _asked(self, rough):
        """(times, sizes) to solve for."""
        times = None
        if self.times is not None:
            a, b = _ends(self.times)
            n = 60 if rough else 240 if self.show == "history" else 120
            times = [a + (b - a) * k / n for k in range(n)] + [b]
        part = self.detail() * (0.5 if rough else 1)
        most = max((sum(k) for k in self.solver.orders), default=0)
        n = (200 if most <= 2 else 150) if self.solver.dims == 1 else 80 if self.solver.timed else 100
        sizes = [max(8, int(n * part))] * self.solver.dims
        if self.solver.dims == 2:                 # squares, as far as that can be
            sides = [b - a for a, b in self.solver.domain]
            sizes = [max(8, int(n * max(0.3, side / max(sides)))) for n, side in zip(sizes, sides)]
        return times, sizes

    def frames(self):
        fine = self._asked(False)
        rough = self.rough and not self.solver.knows(*fine)
        return self.solver.solve(*(self._asked(True) if rough else fine))

    @property
    def drawer(self):
        frames = self.frames()
        time = None if self.time is None or self.show == "history" else self.time.value
        if self._known is None or self._known[0] is not frames or self._known[1] != time:
            if self.show == "history":
                rows = frames.values[:]
                rows.extend([float("nan")] * (frames.size * len(frames.times) - len(rows)))
                made = frames.table(rows, frames.shape + [len(frames.times)],
                                    frames.domain + [(frames.times[0], frames.times[-1])], self.graph)
            else:
                made = frames.table(frames.at(time or 0), frames.shape, frames.domain, self.graph)
            self._known = frames, time, made
        return self._known[2]

    def text(self):
        return "u(" + ", ".join(self.names()) + ")"

    def names(self):
        """Of the variables on the axes."""
        return self.solver.space + (["t"] if self.show == "history" else [])


class _SolutionLayer:
    """What the layers for solutions have in common."""

    uneven = False

    def _take(self, moving):
        self.function, self.moving = moving, moving
        self._written = moving.text()
        self.axis_names = moving.names() + (["u"] if self.dimensions > len(moving.names()) else [])

    @property
    def time(self):
        """The slider for the time, or None."""
        return self.moving.time if self.moving.show != "history" else None

    def points(self, view, out):
        self.moving.rough = view["rough"]
        frames = self.moving.frames()
        note = frames.problem()
        if not frames.count:
            raise ArithmeticError(note)
        found = dict(super().points(view, out), span=frames.limits)
        return dict(found, note=note) if note else found

    def wanted(self):
        return [_ends(r) for r in self.places]

    def some_points(self, ranges, axes):
        found = super().some_points(ranges, axes)
        if self.graph:                        # what it reaches at any time
            low, high = self.moving.frames().limits
            found[-1] = [v for v in axes.places(self.dimensions - 1, [low, high]) if v == v]
        return found


class _SolutionHeat(_SolutionLayer, _HeatLayer):
    def __init__(self, moving, places, changed, style):
        self._defaults = {k: v for k, v in _HEAT.items() if k not in ("show", "smooth")}
        super(_HeatLayer, self).__init__(changed, style)
        self.dimensions, self.inputs, self.at = 2, 2, None
        self.ranges = self.places = places
        self.even = moving.show == "plane"
        self._take(moving)


class _SolutionSurface(_SolutionLayer, _SurfaceLayer):
    uneven = True

    def __init__(self, moving, places, changed, style):
        self.kind = "surface"
        super(_SurfaceLayer, self).__init__(changed, style)
        self.graph, self.dimensions, self.color_by = True, 3, None
        self.ranges = self.places = places
        self._take(moving)


class _SolutionCurve(_SolutionLayer, _CurveLayer):
    uneven = True

    def __init__(self, moving, places, changed, style):
        self.kind, self._defaults = "curve", dict(_CURVE, dots=True)
        super(_CurveLayer, self).__init__(changed, style)
        self.graph, self.dimensions, self.pieces, self.f = True, 2, None, None
        self.places, self.range = places, places[0]
        self._take(moving)
