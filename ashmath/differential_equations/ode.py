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

    may_be_stiff = True          # False for motions without friction, where nothing dies out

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
        self.auto = method != "stiff" and problem.may_be_stiff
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
        for seg in self.sides[direction]:
            if seg.contains(t):
                return seg.engine.value(seg, t)
        while True:
            seg = self.extend(direction, t)
            if seg.t1 == t:
                return list(seg.y1)

    def extend(self, direction, t):
        """One more step towards t."""
        p, steps = self.p, self.sides[direction]
        here = steps[-1].t1 if steps else p.t0
        y = steps[-1].y1 if steps else list(p.initial)
        if len(steps) > 200000:
            raise ArithmeticError("too many steps: the solution is too wild here")
        engine = self.engines[direction]
        seg = engine.step(here, y, direction, t)
        seg.engine = engine
        steps.append(seg)
        here, y = seg.t1, seg.y1
        # every so often: has the equation become stiff?
        if (here != t and self.auto and not isinstance(engine, _StiffEngine)
                and len(steps) >= 30 and len(steps) % 10 == 0
                and p.looks_stiff(here, y, abs(seg.t1 - seg.t0))):
            self.engines[direction] = _StiffEngine(p, self.wp, self.tol_digits)
            self.switched[direction] = here
        return seg


# ---------------------------------------------------------------------------
# Stopping
#
# solve_ode(..., stop=g) ends the solution where g(t, y, ...) first crosses 0
# after t0. Each step of the solution is looked at in _LOOKS places. If g has
# another sign in one of them, or seems to turn back just before 0 and gets there
# when looked at closely, that part holds the crossing. It is then narrowed down
# with the solution's checked digits.
# ---------------------------------------------------------------------------

_LOOKS = 12                  # places in each step where g is looked at
_MOST = 5000                 # steps after which sol.end gives up


class _Stop:
    def __init__(self, g, solution):
        self.g, self.solution = g, solution
        self.end = None                        # where it stops, once known
        self.track, self.done = None, 0        # the steps looked at so far
        self.sign = None                       # of g, up to there

    def value(self, t, y):
        v = Num(self.g(t, *y))
        if not v.is_real():
            raise ValueError(f"stop must give real values, but it is {v} at t = {t}")
        return v

    def search(self, t):
        """Look for the end up to t. Is it known now?"""
        sol = self.solution
        if self.end is None and self.track is None:
            self.track = _Track(sol.problem, sol.precision + 15, sol.precision + 4, sol.method)
        old = Num.precision
        Num.precision = sol.precision + 15
        try:
            steps = self.track.sides[1] if self.track else []
            while self.end is None and (self.done < len(steps) or
                                        (steps[-1].t1 if steps else sol.problem.t0) < t):
                if self.done == len(steps):
                    self.track.extend(1, t)
                self.look(steps[self.done])
                self.done += 1
        finally:
            Num.precision = old
        return self.end is not None

    def look(self, seg):
        """Does g cross 0 in this step?"""
        def g(t):
            return self.value(t, seg.engine.value(seg, t) if t != seg.t1 else seg.y1)
        width = seg.t1 - seg.t0
        ts = [seg.t0 + width * k / _LOOKS for k in range(_LOOKS)] + [seg.t1]
        values = [self.value(seg.t0, seg.y0)] + [g(t) for t in ts[1:]]
        if self.sign is None:                  # it may start at 0, but for rounding
            noise = max(abs(v) for v in values) * Num(10) ** -self.solution.precision
            if abs(values[0]) <= noise:
                values[0] = Num(0)
            self.sign = next((1 if v > 0 else -1 for v in values if v), None)
            if self.sign is None:
                return
            if not values[0]:                  # what counts is what comes after
                near = g(ts[0] + width * Num("1e-6"))
                self.sign = 1 if near > 0 else -1 if near else self.sign
                values[0], ts[0] = near, ts[0] + width * Num("1e-6")
        values = [v * self.sign for v in values]       # so they start above 0
        for k in range(1, len(ts)):
            if values[k] <= 0:
                return self.narrow(ts[k - 1], ts[k])
            if k + 1 < len(ts) and values[k] < values[k - 1] and values[k] <= values[k + 1]:
                a, m, b, low = ts[k - 1], ts[k], ts[k + 1], values[k]
                for _ in range(40):            # is there a dip below 0?
                    u = m + (b - m if b - m > m - a else a - m) * Num("0.382")
                    v = g(u) * self.sign
                    if v <= 0:
                        return self.narrow(a, u)
                    if v < low:
                        a, b, m, low = (m, b, u, v) if u > m else (a, m, u, v)
                    elif u > m:
                        b = u
                    else:
                        a = u

    def narrow(self, a, b):
        """The crossing between a and b, by false position with checked digits."""
        sol = self.solution
        digits = sol.precision + 5
        wanted, _wanted[0] = _wanted[0], max(_wanted[0] or 0, digits)
        Num.precision = digits + 15
        try:
            def g(t):
                return self.value(t, sol._full_state(t)) * self.sign
            fa, fb = g(a), g(b)
            if fa <= 0 or fb > 0:              # so close that rounding decides
                self.end = _round_to(b if fb > 0 else a, abs(a), sol.precision)
                return
            small, side = max(abs(a), abs(b)) * Num(10) ** -(digits - 2), 0
            for k in range(400):
                if b - a <= small or not fb:
                    break
                t = (a + b) / 2 if k % 3 == 2 else (a * fb - b * fa) / (fb - fa)
                t = min(max(t, a + small / 4), b - small / 4)
                v = g(t)
                if v > 0:
                    a, fa = t, v
                    if side == 1:
                        fb = fb / 2            # the end that stays must not hold it back
                    side = 1
                else:
                    b, fb = t, v
                    if side == -1:
                        fa = fa / 2
                    side = -1
            self.end = _round_to(b, abs(b), sol.precision)
        finally:
            _wanted[0] = wanted
            Num.precision = sol.precision + 15


class ODESolution:
    """The solution of a differential equation. This is what solve_ode returns.

    See Also
    --------
    solve_ode : How to get one.

    Notes
    -----
    ``sol(t)`` is the unknown at t, or a Vector of them for a system. You can also give sol to
    integral, find_root and derivative.

    If the solution ends because of stop, ``sol(t)`` raises a ValueError after that.

    Examples
    --------
    >>> sol = solve_ode(lambda t, y: y, 0, 1)
    >>> sol(1)
    2.71828182845905
    >>> find_root(lambda t: sol(t) - 2, (0, 1), precision=12)
    0.69314718056
    """

    def __init__(self, problem, precision, method, order):
        self.problem, self.precision = problem, precision
        self.method, self.order = method, order
        self._levels = {}               # digits -> (two tracks, extra digits)
        self._stop = None

    def _tracks_for(self, digits, more=0):
        if digits not in self._levels or more:
            p = digits + more
            wp = p + 15
            self._levels[digits] = ((_Track(self.problem, wp, p + 4, self.method),
                                     _Track(self.problem, wp + 10, p + 12, self.method)),
                                    more)
        return self._levels[digits]

    @property
    def end(self):
        """Where the solution stops: the first place after t0 where stop crosses 0."""
        if self._stop is None:
            raise ValueError("this solution has no end: give solve_ode a stop= function")
        t0, ahead = self.problem.t0, Num(1)
        while not self._stop.search(t0 + ahead):
            if self._stop.done > _MOST or ahead > 10 ** 12:
                raise ArithmeticError("stop hadn't crossed 0 yet at t = "
                                      f"{_round_to(t0 + ahead, ahead, 6)}, so it may never do so")
            ahead *= 2
        return self._stop.end

    def state(self, t):
        """The unknowns at t and all their derivatives that f takes, as a list."""
        if self._stop is not None and not isinstance(t, Expr):
            at = Num(_primal(t))
            if at.is_real() and at > self.problem.t0 and self._stop.search(at) \
                    and at > self._stop.end:
                raise ValueError(f"the solution stops at t = {self._stop.end}")
        return self._full_state(t)

    def _full_state(self, t):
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
        y = self._full_state(here)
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
        until = "" if self._stop is None or self._stop.end is None \
            else f", up to t = {self._stop.end}"
        if getattr(self, "formula", None) is not None:
            return f"<solution of {what} of order {self.order}: y = {self.formula}{until}>"
        switched = [tr.switched for tracks, _ in self._levels.values() for tr in tracks
                    if tr.switched]
        how = self.method
        if switched:
            where = ", ".join(f"t = {_round_to(v, abs(v) + 1, 6)}" for v in switched[-1].values())
            how += f", switching to the stiff method at {where}"
        return (f"<solution of {what} of order {self.order}, starting at t = {p.t0}{until} "
                f"(method: {how})>")


def solve_ode(f, t0, initial, precision=15, method="auto", stop=None):
    """Solve a differential equation, or a system of them, from starting values.

    Parameters
    ----------
    f : function
        The equation, with the highest derivative on the left. f takes t, then the unknowns,
        then all their first derivatives, then the second ones and so on. It returns the highest
        derivative, or a Vector of them for a system.
    t0 : number
        Where the starting values are.
    initial : number or list of number
        The values at t0, in the same order as f takes them.
    precision : int, optional
        How many significant digits you want.
    method : {"auto", "taylor", "extrapolation", "stiff"}, optional
        How to solve it. "auto" picks one.
    stop : function, optional
        A function of the same variables as f. The solution ends where it first crosses 0 after
        t0.

    Returns
    -------
    ODESolution
        The solution, which you can call at any t on either side of t0.

    Raises
    ------
    ValueError
        If f, initial and stop don't fit together, or an option isn't one of the choices.
    TypeError
        If f or stop isn't a function.
    ArithmeticError
        When you call the solution past a point where it blows up.

    See Also
    --------
    solve_bvp : Conditions at both ends.
    solve_pde : Partial differential equations.
    solve_ide : Equations that also have an integral over the past.
    solve_dae : Some equations have no derivatives.

    Notes
    -----
    For y'' = -y, write ``lambda t, y, dy: -y`` with initial=[y(0), y'(0)]. For a system x' = -y, y'
    = x, write ``lambda t, x, y: Vector(-y, x)``.

    "taylor" uses Taylor series and is best for equations that are one formula. "extrapolation" also
    works with if statements. "stiff" is for equations where some parts die out much faster than
    others. Every digit you get is checked.

    If stop is 0 at t0 itself, that doesn't count. It must change sign: touching 0 and turning back
    isn't noticed.

    Examples
    --------
    y'' = -y with y(0) = 1 and y'(0) = 0, which is cos(t):

    >>> sol = solve_ode(lambda t, y, dy: -y, 0, [1, 0])
    >>> sol(2)
    -0.416146836547142
    >>> cos(2)
    -0.41614683654714238699756822950076218976600077107554

    The system x' = -y, y' = x:

    >>> circle = solve_ode(lambda t, x, y: Vector(-y, x), 0, [1, 0])
    >>> circle(1)
    Vector(0.54030230586814, 0.841470984807897)

    A ball thrown up at 20 m/s, until it is back on the ground:

    >>> ball = solve_ode(lambda t, y, dy: -9.81, 0, [0, 20], stop=lambda t, y, dy: y)
    >>> ball.end
    4.07747196738022
    >>> ball(1)
    15.095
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
    if stop is not None:
        if not callable(stop):
            raise TypeError("stop must be a function, like stop=lambda t, y: y")
        if _arity(stop) not in (0, s + 1):
            raise ValueError(f"stop must take the same {s + 1} variables as f, "
                             f"but it takes {_arity(stop)}")
    old = Num.precision
    Num.precision = precision + 15
    try:
        sample = f(Num(_primal(t0)), *[Num(_primal(v)) for v in initial])
    finally:
        Num.precision = old
    if isinstance(sample, Vector) and any(isinstance(v, Expr) for v in sample) or isinstance(sample, Expr):
        raise _CantWrite("solve_ode can't be part of a formula")
    if any(isinstance(v, _Dual) for v in [t0] + initial + (list(sample) if isinstance(sample, Vector) else [sample])):
        raise TypeError("inside derivative() or value_and_gradient(), solve_ode can't use the numbers that you take derivatives by. ode_gradient does that")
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
    if stop is not None:
        solution._stop = _Stop(stop, solution)
    return solution
