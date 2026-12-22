"""Ordinary differential equations from initial values."""

from ..core.state import _tracing, _wanted
from ..core.num import Num
from ..core.dual import _Dual, _primal
from ..core.expressions import (
    Expr, _arity, _as_expr, _CantWrite, _diff, _evaluate, _Formula, _is_c, _simplify,
    _var_names)
from ..core.precision import _round_to
from ..core.vector import Vector
from ..calculus.derivatives import _slope_of
from .ode_engines import _GBSEngine, _horner, _Program, _StiffEngine, _TaylorEngine
from .ode_exact import _exact_solution

__all__ = ["solve_ode", "ODESolution"]


class _ODEProblem:
    """The equation as a first-order system, plus how to step it."""

    def __init__(self, f, t0, initial, m):
        self.f, self.t0 = f, Num(t0)
        self.initial = [Num(v) for v in initial]
        self.size, self.m = len(initial), m
        s = self.size
        tree = None
        _tracing[0] += 1
        try:
            out = f(Expr("x", 0), *[Expr("x", i + 1) for i in range(s)])
            outs = list(out) if isinstance(out, Vector) else [out]
            tree = [_as_expr(o) for o in outs]
            if any(o is None for o in tree):
                tree = None
        except Exception:
            tree = None
        finally:
            _tracing[0] -= 1
        self.trees = tree
        self.program = _Program(tree, s + 1) if tree is not None else None

    def G(self, t, y):
        s, m = self.size, self.m
        out = self.f(t, *y)
        outs = list(out) if isinstance(out, Vector) else [out]
        return y[m:] + [Num(o) if not isinstance(o, (Num, _Dual)) else o for o in outs]

    def jacobian(self, t, y):
        """dG/dY: exact, from the formula when there is one, else by
        automatic differentiation."""
        s, m = self.size, self.m
        J = [[Num(1) if j == i + m else Num(0) for j in range(s)] for i in range(s - m)]
        if self.trees is not None:
            if not hasattr(self, "_slopes"):
                self._slopes = [[_simplify(_diff(tr, {}, j + 1)) for j in range(s)]
                                for tr in self.trees]
            values = [t] + list(y)
            for row in self._slopes:
                J.append([Num(_evaluate(d, values, {})) if not _is_c(d, 0) else Num(0)
                          for d in row])
            return J
        columns = []
        for j in range(s):
            _Dual.count += 1
            tag = _Dual.count
            yd = list(y)
            yd[j] = _Dual(tag, y[j], Num(1))
            out = self.f(t, *yd)
            outs = list(out) if isinstance(out, Vector) else [out]
            columns.append([_slope_of(o, tag) for o in outs])
        for i in range(m):
            J.append([columns[j][i] for j in range(s)])
        return J

    def looks_stiff(self, t, y, h):
        """Is the step size held down by stiffness rather than by the solution?"""
        J = self.jacobian(t, y)
        norm = max(sum(abs(v) for v in row) for row in J)
        g = self.G(t, y)
        speed = max(abs(v) for v in g) / max([abs(v) for v in y] + [Num(10) ** -30])
        return norm * h < 30 and norm > 20 * max(speed, Num(1) / (abs(t - self.t0) + h))


class _Track:
    """A solution worked out at one accuracy, extended as needed."""

    def __init__(self, problem, wp, tol_digits, method):
        self.p, self.wp, self.tol_digits = problem, wp, tol_digits
        engines = {"taylor": _TaylorEngine, "extrapolation": _GBSEngine, "stiff": _StiffEngine}
        self.start_engine = engines[method](problem, wp, tol_digits)
        self.auto = method != "stiff"
        self.engines = {1: self.start_engine, -1: engines[method](problem, wp, tol_digits)}
        self.switched = {}
        self.sides = {1: [], -1: []}

    def state(self, t):
        old = Num.precision
        Num.precision = self.wp
        try:
            return self._state(Num(t))
        finally:
            Num.precision = old

    def _state(self, t):
        p = self.p
        if t == p.t0:
            return list(p.initial)
        direction = 1 if t > p.t0 else -1
        steps = self.sides[direction]
        for seg in steps:
            if seg.contains(t):
                return seg.engine.value(seg, t)
        here = steps[-1].t1 if steps else p.t0
        y = steps[-1].y1 if steps else list(p.initial)
        while True:
            if len(steps) > 200000:
                raise ArithmeticError("too many steps: the solution is too wild here")
            engine = self.engines[direction]
            seg = engine.step(here, y, direction, t)
            seg.engine = engine
            steps.append(seg)
            here, y = seg.t1, seg.y1
            if here == t:
                return list(y)
            # every so often: has the equation become stiff?
            if (self.auto and not isinstance(engine, _StiffEngine) and len(steps) >= 30
                    and len(steps) % 10 == 0
                    and p.looks_stiff(here, y, abs(seg.t1 - seg.t0))):
                self.engines[direction] = _StiffEngine(p, self.wp, self.tol_digits)
                self.switched[direction] = here


class ODESolution:
    """The solution of a differential equation, made by solve_ode().

        sol(t)          the unknown(s) at t: a number, or a Vector for systems
        sol.state(t)    everything: the unknowns and their derivatives

    It works with integral(), find_root() and derivative().
    """

    def __init__(self, problem, precision, method, order):
        self.problem, self.precision = problem, precision
        self.method, self.order = method, order
        self._levels = {}               # digits -> (two tracks, extra digits)

    def _tracks_for(self, digits, more=0):
        if digits not in self._levels or more:
            p = digits + more
            wp = p + 15
            self._levels[digits] = ((_Track(self.problem, wp, p + 4, self.method),
                                     _Track(self.problem, wp + 10, p + 12, self.method)),
                                    more)
        return self._levels[digits]

    def state(self, t):
        if isinstance(t, Expr):
            raise _CantWrite                       # no formula for the solution
        if isinstance(t, _Dual):
            return self._dual_state(t)
        t = Num(t)
        if not t.is_real():
            raise ValueError("t must be real")
        digits = max(self.precision, _wanted[0] or 0)
        old = Num.precision
        try:
            tracks, extra = self._tracks_for(digits)
            while True:
                a, b = tracks[0].state(t), tracks[1].state(t)
                Num.precision = digits + extra + 25
                size = max([abs(v) for v in b] + [Num(10) ** -(digits + 5)])
                gap = max(abs(x - y) for x, y in zip(a, b))
                if gap <= size * Num(10) ** -(digits + 1):
                    break
                if extra > 4 * digits + 60:
                    raise ArithmeticError("the solution's digits won't settle here "
                                          "(the equation may be chaotic or stiff)")
                tracks, extra = self._tracks_for(digits, extra + digits + 10)
        finally:
            Num.precision = old
        return [_round_to(v, size, digits) for v in b]

    def _dual_state(self, t):
        """For derivative(): the derivatives come from the equation itself,
        through the solution's Taylor series at t."""
        here = Num(_primal(t))
        y = self.state(here)
        depth, inner = 0, t
        while isinstance(inner, _Dual):
            depth, inner = depth + 1, inner.val
        p = self.problem
        old = Num.precision
        Num.precision = max(self.precision, _wanted[0] or 0) + 15
        try:
            if p.program is not None:
                engine = _TaylorEngine(p, Num.precision, 1)
                engine.order = depth + 1
                series = engine.series(here, y)
            elif depth == 1:
                series = [[a, b] for a, b in zip(y, p.G(here, y))]
            else:
                raise TypeError("higher derivatives of this solution need f to be "
                                "a formula (no if statements)")
        finally:
            Num.precision = old
        return [_horner(s, t - here) for s in series]

    def __call__(self, t):
        y = self.state(t)
        m = self.problem.m
        return y[0] if m == 1 else Vector(y[:m])

    def __repr__(self):
        p = self.problem
        what = "an equation" if p.m == 1 else f"a system of {p.m} equations"
        if getattr(self, "formula", None) is not None:
            return f"<solution of {what} of order {self.order}: y = {self.formula}>"
        switched = [tr.switched for tracks, _ in self._levels.values() for tr in tracks
                    if tr.switched]
        how = self.method
        if switched:
            where = ", ".join(f"t = {_round_to(v, abs(v) + 1, 6)}" for v in switched[-1].values())
            how += f", switching to the stiff method at {where}"
        return (f"<solution of {what} of order {self.order}, starting at t = {p.t0} "
                f"(method: {how})>")


def solve_ode(f, t0, initial, precision=15, method="auto"):
    """Solve a differential equation (or a system) from initial values.

    Write the equation with its highest derivative on the left:

        # y'' = -y,  y(0) = 1, y'(0) = 0      (the solution is cos(t))
        sol = solve_ode(lambda t, y, dy: -y, 0, [1, 0])
        sol(2)                                  # cos(2)

        # y' = y**2 - t, y(0) = 0.5            (nonlinear, first order)
        sol = solve_ode(lambda t, y: y**2 - t, 0, 0.5)

        # a system: x' = -y, y' = x             (f returns a Vector)
        sol = solve_ode(lambda t, x, y: Vector(-y, x), 0, [1, 0])
        sol(1)                                  # Vector(cos(1), sin(1))

        # a system of second order: the planets kind. f gets t, then the
        # unknowns, then their first derivatives, and returns the second.
        sol = solve_ode(lambda t, x, y, dx, dy: Vector(-x, -y), 0, [1, 0, 0, 1])

    f takes t, then the unknowns, then their derivatives in order (all first
    derivatives, then all second derivatives, ...), and returns the highest
    derivative(s). initial lists the values at t0 in that same order.

    The solution works for t on either side of t0, as far as it goes; it
    stops with an error where the solution blows up. Every digit returned
    is checked.
    """
    if not callable(f):
        raise TypeError("f must be a function, like solve_ode(lambda t, y: -y, 0, 1)")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    initial = list(initial) if isinstance(initial, (list, tuple, Vector)) else [initial]
    s = len(initial)
    if _arity(f) != s + 1:
        raise ValueError(f"f must take t plus {s} value{'s' if s > 1 else ''} "
                         f"(one per initial value), but it takes {_arity(f)}")
    old = Num.precision
    Num.precision = precision + 15
    try:
        sample = f(Num(t0), *[Num(v) for v in initial])
    finally:
        Num.precision = old
    m = len(sample) if isinstance(sample, Vector) else 1
    if s % m:
        raise ValueError(f"f returns {m} values but there are {s} initial values; "
                         f"there should be a whole number of initial values per unknown")
    problem = _ODEProblem(f, t0, initial, m)
    if method == "auto":
        method = "taylor" if problem.program is not None else "extrapolation"
    if method not in ("taylor", "extrapolation", "stiff"):
        raise ValueError("method must be 'auto', 'taylor', 'extrapolation' or 'stiff'")
    if method == "taylor" and problem.program is None:
        raise ValueError("the Taylor method needs f to be a formula (no if statements)")
    solution = ODESolution(problem, precision, method, s // m)
    solution.formula = None
    try:                                   # linear with constant coefficients?
        expr = _exact_solution(problem, precision)
    except Exception:
        expr = None
    if expr is not None:
        candidate = _Formula(expr, [_var_names(f)[0]])
        check = Num(t0) + Num("0.75")
        old = Num.precision
        Num.precision = precision + 10
        try:
            a, b = Num(candidate(check)), Num(solution(check))
            if abs(a - b) <= max(abs(b), Num(1)) * Num(10) ** -(precision - 3):
                solution.formula = candidate
        except Exception:
            pass
        finally:
            Num.precision = old
    return solution
