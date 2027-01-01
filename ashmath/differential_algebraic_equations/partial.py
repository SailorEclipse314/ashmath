"""Partial differential-algebraic equations on a grid: some unknowns change in time, and others follow from them at each time."""

from bisect import bisect_right

from ..calculus.float_code import _float_function, _NoCode
from ..core.expressions import _arity, _as_expr, _diff, _K, _put, _simplify, _var_names, Expr
from ..core.float_functions import isfinite
from ..core.num import Num
from ..core.vector import _is_function, Vector
from ..differential_equations.pde import _Condition, dirichlet
from ..numerical_pdes.numbers import _count, _Given, _out, _positive, _real
from ..probability_theory.formulas import _ids
from ..stochastic_calculus.ito_formulas import _traced
from .structure import _matched, _Structure

__all__ = ["PDAESolution", "solve_pdae"]

_FIRST, _LARGEST = 20, 1280


# ---------------------------------------------------------------------------
# The equations
#
# In a formula, variable 0 is t, 1 is x, and 2 + k + n*(p + 3*q) is unknown number k with p derivatives by x and q by t.
# ---------------------------------------------------------------------------

class _Fields:
    """The equations as formulas, and what is known at the sides."""

    def __init__(self, f, boundary, ends):
        if not _is_function(f):
            raise TypeError("the equations must be a function, like lambda t, x, u, v, D: [D(u, 't') - D(v, 'x', 'x'), v - u**2]")
        names = _var_names(f)
        self.n = n = _arity(f) - 3
        if n < 1:
            raise ValueError("the function must take t, x, the unknowns, and D for their derivatives")
        self.names, self.t, self.x = names[2:-1], names[0], names[1]
        trees = _traced(lambda *v: f(*v, self._derivative), 2 + n, "the equations")
        self.trees = [_simplify(t) for t in (trees if isinstance(trees, list) else [trees])]
        if len(self.trees) != n:
            raise ValueError(f"there are {n} unknowns ({', '.join(self.names)}), so there must be as many equations, not {len(self.trees)}")
        self.used = sorted({v for t in self.trees for v in _ids(t) if v > 1})
        self.parts = [((v - 2) % n, (v - 2) // n % 3, (v - 2) // n // 3) for v in self.used]     # (unknown, derivatives by x, by t)
        places = [Expr("x", 0), Expr("x", 1)] + [Expr("x", 2 + self.used.index(v)) if v in self.used else _K(0) for v in range(2, 2 + 6 * n)]
        self.trees = [_put(t, places, {}) for t in self.trees]
        inputs = 2 + len(self.used)
        self.cells = [(i, v - 2) for i, t in enumerate(self.trees) for v in sorted(_ids(t)) if v > 1]
        try:
            self.value = _float_function(self.trees, inputs)
            self.slopes = _float_function([_simplify(_diff(self.trees[i], {}, 2 + v)) for i, v in self.cells], inputs)
        except _NoCode:
            raise ValueError("the equations use a function that isn't known for floats") from None
        self.changing = {k for k, _, q in self.parts if q}
        self._sides(boundary, ends)

    def _derivative(self, u, *by):
        """What D does."""
        u, n = _as_expr(u), self.n
        if u is None or not by or any(b not in (self.t, self.x) for b in by):
            raise ValueError(f"D takes an unknown or a formula, then {self.t!r} or {self.x!r} for each derivative, like D(u, {self.x!r}, {self.x!r})")
        for b in by:
            out = _diff(u, {}, 0 if b == self.t else 1)
            for v in sorted(_ids(u)):
                if v > 1:
                    p, q = (v - 2) // n % 3, (v - 2) // n // 3
                    if b == self.x and p == 2 or b == self.t and q == 1:
                        raise ValueError(f"only two derivatives by {self.x} and one by {self.t} work. Make another unknown for higher ones, like v = D(u, {b!r})")
                    out = out + _diff(u, {}, v) * Expr("x", v + (n if b == self.x else 3 * n))
            u = _simplify(out)
        return u

    def _sides(self, boundary, ends):
        n, names = self.n, self.names
        boundary = {} if boundary is None else boundary
        if not isinstance(boundary, dict):
            raise TypeError('boundary must be a dict, like {"u": {"left": 0, "right": neumann(0)}}')
        if n == 1 and set(boundary) <= {"left", "right", "all"}:
            boundary = {names[0]: boundary}
        if set(boundary) - set(names):
            raise ValueError(f"there is no unknown {sorted(set(boundary) - set(names))[0]} here, only {', '.join(names)}")
        self.ends, wraps = [{}, {}], []                     # {unknown: condition} for left and right
        for k, name in enumerate(names):
            given = boundary.get(name, {})
            given = given if isinstance(given, dict) else {"all": given}
            if set(given) - {"left", "right", "all"}:
                raise ValueError("the sides are left, right and all")
            for side, where in enumerate(("left", "right")):
                g = given.get(where, given.get("all"))
                if g is None:
                    continue
                g = g if isinstance(g, _Condition) else dirichlet(g)
                if g.kind == "periodic":
                    wraps.append((k, side))
                else:
                    value, place = g.g, ends[side]
                    if _is_function(value) and _arity(value) == 2:
                        value = lambda t, value=value, place=place: value(t, place)
                    self.ends[side][k] = float(g.a), float(g.b), _Given(value, ("t",), f"what {name} is at a side")
        self.periodic = bool(wraps)
        if wraps and (len(wraps) != 2 * n):
            raise ValueError("if one unknown is periodic, all must be, at both sides")
        order = [[None] * n for _ in range(n)]
        for i, v in self.cells:
            k, p, _ = self.parts[v]
            order[i][k] = max(p, order[i][k] or 0)
        self.match = _matched(order)
        if self.match is None:
            raise ValueError("these equations don't determine all unknowns")
        for k, name in enumerate(names):
            most = max((row[k] for row in order if row[k] is not None), default=0)
            count = (k in self.ends[0]) + (k in self.ends[1])
            if not self.periodic and most == 2 and count < 2:
                raise ValueError(f"{name} has a second derivative by {self.x}, so it needs a condition at both sides")
            if count and not most:
                raise ValueError(f"{name} has no derivative by {self.x}, so nothing can be said about it at the sides")
            if most == 1 and count > 1:
                raise ValueError(f"{name} has only a first derivative by {self.x}, so it can have a condition at one side only")
        self.row_of = {k: i for i, k in enumerate(self.match)}


class _Line:
    """The equations on count + 1 points (count if it is periodic)."""

    def __init__(self, fields, a, b, count):
        self.F, self.a, self.b, self.h = fields, a, b, (b - a) / count
        self.m = count if fields.periodic else count + 1
        self.x = [a + self.h * i for i in range(self.m)]
        self.size = self.m * fields.n
        h, last = self.h, self.m - 1
        self.stencils = []                                  # for each point, {how many derivatives: [(point, factor)]}
        for i in range(self.m):
            if fields.periodic or 0 < i < last:
                l, r = (i - 1) % self.m, (i + 1) % self.m
                one, two = [(l, -0.5 / h), (r, 0.5 / h)], [(l, 1 / h**2), (i, -2 / h**2), (r, 1 / h**2)]
            else:
                s = 1 if i == 0 else -1
                one = [(i, -1.5 * s / h), (i + s, 2 * s / h), (i + 2 * s, -0.5 * s / h)]
                two = [(i, 2 / h**2), (i + s, -5 / h**2), (i + 2 * s, 4 / h**2), (i + 3 * s, -1 / h**2)]
            self.stencils.append(([(i, 1.0)], one, two))

    def _inputs(self, t, i, U, V):
        n, at = self.F.n, self.stencils[i]
        return [t, self.x[i]] + [sum([w * (V if q else U)[j * n + k] for j, w in at[p]]) for k, p, q in self.F.parts]

    def _side(self, i):
        return None if self.F.periodic or 0 < i < self.m - 1 else 0 if i == 0 else 1

    def residual(self, t, U, V):
        F, out = self.F, []
        for i in range(self.m):
            row = list(F.value(*self._inputs(t, i, U, V)))
            side = self._side(i)
            if side is not None:
                for k, (a, b, g) in F.ends[side].items():
                    slope = sum([w * U[j * F.n + k] for j, w in self.stencils[i][1]]) * (1 if side else -1) if b else 0.0
                    row[F.row_of[k]] = a * U[i * F.n + k] + b * slope - g(t)
            out += row
        return out

    def matrices(self, t, U, V):
        """The slopes by U and by V = U', as rows {column: number}."""
        F, n = self.F, self.F.n
        by_u, by_v = [{} for _ in range(self.size)], [{} for _ in range(self.size)]
        for i in range(self.m):
            slopes = F.slopes(*self._inputs(t, i, U, V))
            side = self._side(i)
            taken = {} if side is None else {F.row_of[k]: k for k in F.ends[side]}
            for (r, v), g in zip(F.cells, slopes):
                if g and r not in taken:
                    k, p, q = F.parts[v]
                    row = (by_v if q else by_u)[i * n + r]
                    for j, w in self.stencils[i][p]:
                        row[j * n + k] = row.get(j * n + k, 0.0) + g * w
            for r, k in taken.items():
                a, b, _ = F.ends[side][k]
                row = by_u[i * n + r]
                row[i * n + k] = a
                if b:
                    for j, w in self.stencils[i][1]:
                        row[j * n + k] = row.get(j * n + k, 0.0) + b * w * (1 if side else -1)
        return by_u, by_v

    def as_dae(self):
        """The structure of the equations on this grid."""
        F, n, size = self.F, self.F.n, self.size
        trees = []
        for i in range(self.m):
            def part(k, p, q, i=i):
                out = _K(0)
                for j, w in self.stencils[i][p]:
                    out = out + Expr("x", 1 + j * n + k + q * size) * Num(w)
                return out
            inputs = [Expr("x", 0), _K(Num(self.x[i]))] + [part(*p) for p in F.parts]
            row = [_put(t, inputs, {}) for t in F.trees]
            side = self._side(i)
            if side is not None:
                for k, (a, b, _) in F.ends[side].items():
                    row[F.row_of[k]] = Num(a) * part(k, 0, 0) + Num(b) * part(k, 1, 0) + Num("0.123")
            trees += row
        return _Structure(trees, ["t"] + [f"{F.names[j % n]}{j // n}" for j in range(size)])


class _RowLU:
    """A sparse matrix of floats, taken apart from the first column to the last."""

    def __init__(self, rows):
        n = len(rows)
        self.rows, columns = [dict(r) for r in rows], [set() for _ in range(n)]
        for i, r in enumerate(self.rows):
            size = max(map(abs, r.values()), default=0.0)
            if not size:
                raise ZeroDivisionError("singular system")
            for j in r:
                columns[j].add(i)
        self.steps, self.order = [], []
        rows = self.rows
        for k in range(n):
            waiting = columns[k]
            if not waiting:
                raise ZeroDivisionError("singular system")
            p = max(waiting, key=lambda i: abs(rows[i][k]) / max(map(abs, rows[i].values())) if rows[i][k] else 0.0)
            pivot = rows[p]
            d = pivot[k]
            if not d or not isfinite(d):
                raise ZeroDivisionError("singular system")
            for j in pivot:
                columns[j].discard(p)
            down = []
            for i in waiting:
                row = rows[i]
                f = row.pop(k) / d
                if f:
                    for j, v in pivot.items():
                        if j > k:
                            if j in row:
                                row[j] -= f * v
                            else:
                                row[j] = -f * v
                                columns[j].add(i)
                    down.append((i, f))
            self.steps.append((p, down))
            self.order.append((p, d, [(j, v) for j, v in pivot.items() if j > k]))

    def solve(self, b):
        b = list(b)
        for p, down in self.steps:
            v = b[p]
            if v:
                for i, f in down:
                    b[i] -= f * v
        x = [0.0] * len(b)
        for k in range(len(b) - 1, -1, -1):
            p, d, right = self.order[k]
            x[k] = (b[p] - sum([v * x[j] for j, v in right])) / d
        return x


# ---------------------------------------------------------------------------
# Steps in time: a diagonally implicit Runge-Kutta method of order 4 with 5 stages (Hairer and Wanner), which is good for stiff equations.
# Its last stage is the end of the step, so conditions without a derivative hold there.
# ---------------------------------------------------------------------------

_GAMMA = 0.25
_PLACES = (0.25, 0.75, 0.55, 0.5, 1.0)
_STAGES = ((), (0.5,), (17 / 50, -1 / 25), (371 / 1360, -137 / 2720, 15 / 544), (25 / 24, -49 / 48, 125 / 16, -85 / 12))
_ERRORS = (-3 / 16, -27 / 32, 25 / 32, 0.0, 0.25)


class _InTime:
    """The solution on one grid."""

    def __init__(self, line, t0, start, tolerance):
        self.line, self.tolerance = line, tolerance
        self.times, self.values, self.speeds = [t0], [], []
        self.h, self._near = None, {}
        U, V = self._begin(t0, start)
        self.values.append(U)
        self.speeds.append(V)
        self.sizes = self._sizes(U, [0.0] * line.F.n)

    def _sizes(self, U, before):
        n = self.line.F.n
        return [max(before[k], max(map(abs, U[k::n]))) for k in range(n)]

    def _scale(self, U):
        n, sizes = self.line.F.n, self._sizes(U, self.sizes)
        least = max(sizes) * 1e-6 or 1.0
        return [max(s, least) for s in sizes] * (len(U) // n)

    def _begin(self, t0, start):
        """The values that follow from those that change in time, and the speeds of these."""
        line, n = self.line, self.line.F.n
        U, V = [0.0] * line.size, [0.0] * line.size
        for k, g in enumerate(start):
            if g is not None:
                U[k::n] = [g(x) for x in line.x]
        for turn in range(60):
            left = line.residual(t0, U, V)
            by_u, by_v = line.matrices(t0, U, V)
            if not turn:
                moving = {j for row in by_v for j in row}
            rows = [{**{j: v for j, v in a.items() if j not in moving}, **b} for a, b in zip(by_u, by_v)]
            move = _RowLU(rows).solve([-v for v in left])
            for j, v in enumerate(move):
                if j in moving:
                    V[j] += v
                else:
                    U[j] += v
            if max((abs(v) / (1e-9 + abs((V if j in moving else U)[j])) if abs(v) > 1e-11 * (1 + max(map(abs, V if j in moving else U))) else 0.0) for j, v in enumerate(move)) < 1e-7:
                return U, V
        raise ArithmeticError("no values were found that fit the start. Give a rough start for the unknowns without a time derivative too")

    def _tried(self, t, U, V, h):
        """(U, V, error) after a step, or None."""
        line, g = self.line, h * _GAMMA
        by_u, by_v = line.matrices(t + h, U, V)
        rows = []
        for a, b in zip(by_u, by_v):
            row = dict(a)
            for j, v in b.items():
                row[j] = row.get(j, 0.0) + v / g
            rows.append(row)
        lu, scale, K = _RowLU(rows), self._scale(U), []
        for c, factors in zip(_PLACES, _STAGES):
            base = list(U)
            for f, k in zip(factors, K):
                base = [a + h * f * b for a, b in zip(base, k)]
            now = K[-1] if K else V
            W, before = [a + g * b for a, b in zip(base, now)], None
            for turn in range(12):
                now = [(a - b) / g for a, b in zip(W, base)]
                move = lu.solve([-v for v in line.residual(t + c * h, W, now)])
                W = [a + b for a, b in zip(W, move)]
                off = max([abs(a) / s for a, s in zip(move, scale)])
                if off <= self.tolerance / 100:
                    break
                if not off < 1e3 or before is not None and off > 0.8 * before:
                    return None
                before = off
            else:
                return None
            K.append([(a - b) / g for a, b in zip(W, base)])
        wrong = [h * sum([d * k[j] for d, k in zip(_ERRORS, K)]) for j in range(line.size)]
        wrong = lu.solve([sum([v * wrong[j] for j, v in row.items()]) / g for row in by_v])
        return W, K[-1], max([abs(a) / s for a, s in zip(wrong, scale)])

    def reach(self, end):
        """Go on until end."""
        t = self.times[-1]
        if self.h is None:
            self.h = (end - t) * 1e-4
        while end - t > 1e-12 * max(abs(end), abs(t)):
            h = min(self.h, end - t)
            if end - t - h < 0.1 * h:
                h = end - t
            try:
                found = self._tried(t, self.values[-1], self.speeds[-1], h)
            except (ArithmeticError, ValueError):
                found = None
            if found is None or found[2] > self.tolerance:
                self.h = h * (0.25 if found is None else max(0.2, 0.85 * (self.tolerance / found[2]) ** 0.25))
                if self.h < 1e-13 * max(abs(t), end - self.times[0]):
                    raise ArithmeticError(f"the solution can't be continued past t = {t:.6g}")
                continue
            U, V, error = found
            t = end if h == end - t else t + h
            self.times.append(t)
            self.values.append(U)
            self.speeds.append(V)
            self.sizes = self._sizes(U, self.sizes)
            if len(self.times) > 20000:
                raise ArithmeticError("this takes too many steps")
            self.h = h * min(4.0, 0.85 * (self.tolerance / error) ** 0.25 if error else 4.0)

    def at(self, t):
        """The values at the time t: a shorter step from the last time before it."""
        k = bisect_right(self.times, t) - 1
        if t == self.times[k]:
            return self.values[k]
        if t not in self._near:
            if len(self._near) > 500:
                self._near.clear()
            h, low = t - self.times[k], self.times[k]
            found = self._tried(low, self.values[k], self.speeds[k], h)
            if found is None:
                raise ArithmeticError(f"no values were found at t = {t:.6g}")
            self._near[t] = found[0]
        return self._near[t]


# ---------------------------------------------------------------------------
# What you get
# ---------------------------------------------------------------------------

class _Field:
    """One unknown of a solution."""

    _names = ("t", "x")

    def __init__(self, solution, k, name):
        self._solution, self._k, self.__name__ = solution, k, name

    def __repr__(self):
        return f"<{self.__name__}(t, x) of {self._solution!r}>"

    def __call__(self, t, x):
        return _out(self._solution._values(t, x)[self._k], 10)


class PDAESolution:
    """The solution of partial differential-algebraic equations, as solve_pdae gives it.

    See Also
    --------
    solve_pdae : How to get one.

    Notes
    -----
    ``s(t, x)`` has the values of all unknowns, as a Vector, or as a number if there is only one. ``s["v"]`` is the one with that name as a function of t and x, for example for
    a plot. ``s.error`` is how wrong the values are, about, compared with the largest value of each unknown. ``s.points`` are the points of the grid, and ``s.times`` the ends of the steps in time.

    Examples
    --------
    >>> s = solve_pdae(lambda t, x, u, v, D: [D(u, "t") - D(u, "x", "x") + v, v - u], (0, 1), [lambda x: sin(pi()*x), None], 0.1, {"u": 0}, points=40)
    >>> s
    <solution of 2 equations for u, v up to t = 0.1 on 41 points>
    >>> abs(s["v"](0.1, 0.5) - exp(-(pi()**2 + 1)/10)) < 0.001, s.error < 0.002
    (True, True)
    """

    def __init__(self, way, error):
        self._way, self.error = way, _out(error, 2)

    def __repr__(self):
        line = self._way.line
        return (f"<solution of {line.F.n} equation{'s' * (line.F.n > 1)} for {', '.join(line.F.names)} up to t = {_out(self._way.times[-1], 6)} "
                f"on {line.m} points>")

    @property
    def points(self):
        """The points of the grid."""
        return [_out(x) for x in self._way.line.x]

    @property
    def times(self):
        """The times between the steps."""
        return [_out(t) for t in self._way.times]

    def _values(self, t, x):
        t, x, way, line = _real(t, "t"), _real(x, "x"), self._way, self._way.line
        low, high = way.times[0], way.times[-1]
        close = 1e-12 * max(abs(low), abs(high))
        if not low - close <= t <= high + close:
            raise ValueError(f"t must be from {low:.6g} to {high:.6g}")
        if line.F.periodic:
            x = line.a + (x - line.a) % (line.b - line.a)
        elif not line.a - 1e-12 * abs(line.b - line.a) <= x <= line.b + 1e-12 * abs(line.b - line.a):
            raise ValueError(f"x must be from {line.a:.6g} to {line.b:.6g}")
        U, n = way.at(min(max(t, low), high)), line.F.n
        first = int((x - line.a) / line.h) - 1               # a cubic through the 4 points around it
        if not line.F.periodic:
            first = min(max(first, 0), line.m - 4)
        s, out = (x - line.a) / line.h - first, [0.0] * n
        for j, w in enumerate((-(s - 1) * (s - 2) * (s - 3) / 6, s * (s - 2) * (s - 3) / 2, -s * (s - 1) * (s - 3) / 2, s * (s - 1) * (s - 2) / 6)):
            place = (first + j) % line.m * n
            for k in range(n):
                out[k] += w * U[place + k]
        return out

    def __call__(self, t, x):
        out = [_out(v, 10) for v in self._values(t, x)]
        return out[0] if len(out) == 1 else Vector(out)

    def __getitem__(self, name):
        names = self._way.line.F.names
        if name not in names:
            raise KeyError(f"there is no {name} here, only {', '.join(names)}")
        return _Field(self, names.index(name), name)


def solve_pdae(f, domain, start, time, boundary=None, points=None, error=0.001, t0=0):
    """Solve partial differential-algebraic equations with one place variable: some unknowns change in time, and others follow from them at each time.

    Parameters
    ----------
    f : function
        It gives a list of everything that must be 0. It takes t, x, the unknowns, and D for derivatives: D(u, "t") and D(u, "x", "x"), or D(u*D(v, "x"), "x") for a
        formula. There can be one derivative by t and two by x.
    domain : tuple
        The ends (a, b) for x.
    start : list
        The value at the start for each unknown: a number or a function of x. For those without a time derivative give None, or something close if the equations have several solutions.
    time : number
        Until when.
    boundary : dict, optional
        What holds at the sides for each unknown: {"u": {"left": 0, "right": neumann(0)}, "v": 0}. Use dirichlet, neumann, robin and periodic, or a number or a function of t
        for the value.
        An unknown with two derivatives by x needs a condition at both sides, and one with a single derivative at one side.
    points : int, optional
        How many intervals the grid has. Without it, there are as many as the error needs.
    error : number, optional
        The largest error you want, compared with the largest value of each unknown.
    t0 : number, optional
        When it starts.

    Returns
    -------
    PDAESolution
        The solution, which you can call with t and x.

    Raises
    ------
    ValueError
        If something is missing, or the equations have an index above 1 on the grid. Then differentiate the condition that hides the others.
    TypeError
        If f isn't a function.
    ArithmeticError
        If the solution ends before that time, or if the error stays too large.

    See Also
    --------
    solve_pde : One equation, with many digits.
    solve_dae : Without a place.
    FiniteElements : Shapes in the plane.
    ConservationLaw : Shocks.

    Notes
    -----
    Derivatives by x become differences between neighbors, with an error that gets 4 times smaller with twice as many points. That leaves a large system of differential-algebraic equations
    in time, which an implicit method of order 4 solves with steps that adapt. The error is estimated from the same equations with half as many points. It is for smooth solutions.

    Examples
    --------
    A wire that gets hot from its own current. It conducts less where the temperature T is high. The voltage v has no time derivative: at each time it is such that the same
    current flows everywhere:

    >>> def wire(t, x, T, v, D):
    ...     conducts = 1/(1 + T)
    ...     return [D(T, "t") - D(T, "x", "x") - conducts*D(v, "x")**2, D(conducts*D(v, "x"), "x")]
    >>> s = solve_pdae(wire, (0, 1), [0, None], 1, {"T": 0, "v": {"left": 0, "right": 3}})
    >>> s
    <solution of 2 equations for T, v up to t = 1 on 41 points>
    >>> round(s["T"](1, 0.5), 2), round(s["v"](1, 0.5), 6)
    (0.8, 1.5)
    """
    if not isinstance(domain, (tuple, list)) or len(domain) != 2:
        raise ValueError("domain must be the two ends (a, b)")
    a, b, t0 = _real(domain[0], "the left end"), _real(domain[1], "the right end"), _real(t0, "t0")
    end, error = _real(time, "time"), _positive(error, "error")
    if not a < b or not t0 < end:
        raise ValueError("the ends must be in order, and time must be after t0")
    fields = _Fields(f, boundary, (a, b))
    start = list(start) if isinstance(start, (list, tuple, Vector)) else [start]
    if len(start) != fields.n:
        raise ValueError(f"start must have something for each of {', '.join(fields.names)}")
    for k, g in enumerate(start):
        if g is None and k in fields.changing:
            raise ValueError(f"{fields.names[k]} changes in time, so it needs a start")
    start = [None if g is None else _Given(g, ("x",), f"the start of {name}") for g, name in zip(start, fields.names)]
    _check_index(fields, a, b)
    counts = [_count(points, "points", 8)] if points is not None else []
    if counts:
        counts = [max(counts[0] // 2, 4), counts[0]]
    else:
        while (counts[-1] if counts else 0) < _LARGEST:
            counts.append(counts[-1] * 2 if counts else _FIRST)
    before, wrong = None, None
    for count in counts:
        try:
            way = _InTime(_Line(fields, a, b, count), t0, start, min(error, 0.01) / 20)
            way.reach(end)
        except ZeroDivisionError:
            raise ValueError("these equations don't determine all unknowns at the start") from None
        if before is not None:
            wrong = _difference(before, way) / 3
            if points is None and wrong <= error * 0.7:
                break
        before = way
    else:
        if points is None:
            raise ArithmeticError(f"the error is still about {wrong:.2g} with {counts[-1]} intervals. Is the solution smooth? Give a larger error, or points")
    return PDAESolution(way, wrong)


def _check_index(fields, a, b):
    """Can everything be found without differentiating?"""
    try:
        structure = _Line(fields, a, b, 5).as_dae()
    except ValueError:
        structure = None
    if structure is None or structure.changed and structure.index < 2:
        raise ValueError("these equations don't determine all unknowns. Does one follow from the others, or do the conditions at the sides say too little, such as only neumann?")
    if structure.index > 1:
        raise ValueError(f"these equations have the index {structure.index} on a grid, so they hide more conditions, and only index 1 works here. Differentiate the condition without a time derivative by t, "
                         "and use the other equations in it")


def _difference(coarse, fine):
    """The largest difference at the points that both have, compared with the size of each unknown."""
    n, ratio = fine.line.F.n, fine.line.m // coarse.line.m if fine.line.F.periodic else (fine.line.m - 1) // (coarse.line.m - 1)
    low, high, worst = fine.times[0], fine.times[-1], 0.0
    same = abs(coarse.line.h - ratio * fine.line.h) < 1e-9 * fine.line.h
    whole = PDAESolution(fine, 0.0)
    for part in (0.05, 0.3, 0.65, 1.0):
        t = low + (high - low) * part if part < 1 else high
        U, V = coarse.at(t), fine.at(t)
        for i, x in enumerate(coarse.line.x):
            values = V[i * ratio * n:(i * ratio + 1) * n] if same else whole._values(t, x)
            for k in range(n):
                worst = max(worst, abs(U[i * n + k] - values[k]) / (fine.sizes[k] or 1.0))
    return worst
