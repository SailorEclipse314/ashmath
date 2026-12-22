"""The step-by-step ODE solvers: Taylor, Gragg-Bulirsch-Stoer and stiff (Radau)."""

from ..core.integers import _binomial
from ..core.arithmetic import ZERO, _norm
from ..core.constants import _fix
from ..core.num import Num
from ..core.functions import cos, exp, imag, ln, sin, _SLOPES
from ..core.dual import _primal
from ..core.expressions import _as_expr
from ..core.precision import _round_to
from ..core.compiled import Formula
from ..core.vector import Vector
from ..core.matrix import inverse, Matrix, solve, _lu, _lu_solve, _mat_mul, _native
from ..calculus.roots import polyroots
from ..core import functions as _functions

__all__ = []


# ---------------------------------------------------------------------------
# Ordinary differential equations: initial value problems
#
# The equation is first rewritten as a system Y' = G(t, Y) of first-order
# equations. Two ways to step it forward:
#
#  * Taylor series (the main method): f is written out once as a formula,
#    and then the Taylor series of the solution is worked out term by term
#    at each step, with 1-2 terms per correct digit. Steps can be long and
#    the series gives the solution everywhere inside a step.
#  * Gragg-Bulirsch-Stoer extrapolation, for functions that can't be
#    written as a formula (they use if statements).
#
# Every value returned is checked by running a second, more accurate
# solution alongside and comparing.
# ---------------------------------------------------------------------------

class _Program:
    """A formula (or several) compiled into steps for Taylor arithmetic."""

    def __init__(self, outputs, nvars):
        self.ops = []                     # (kind, a, b, extra)
        self.index = {}                   # formula key -> slot
        self.nvars = nvars
        for k in range(nvars):
            self._slot(("var", k), ("var", k, None, None))
        self.outputs = [self._add(t) for t in outputs]
        self.fast = None if Formula is None else Formula(self.ops, self.outputs, nvars)

    def _slot(self, key, op):
        if key in self.index:
            return self.index[key]
        self.ops.append(op)
        self.index[key] = len(self.ops) - 1
        return len(self.ops) - 1

    def _const(self, v):
        return self._slot(("c", str(v)), ("c", Num(v), None, None))

    def _add(self, t):
        """Compile Expr t, returning its slot."""
        from .ode_exact import _constant_value
        key = t.key
        if key in self.index:
            return self.index[key]
        op, args = t.op, t.args
        if op == "x":
            return self.index[("var", args[0])]
        if op == "c":
            return self._const(args[0])
        if op == "pi":
            return self._const(Num.pi())
        if op == "e":
            return self._const(Num.e())
        if op == "neg":
            return self._slot(key, ("neg", self._add(args[0]), None, None))
        if op in ("+", "-", "*", "/"):
            a, b = self._add(args[0]), self._add(args[1])
            return self._slot(key, ({"+": "add", "-": "sub", "*": "mul", "/": "div"}[op],
                                    a, b, None))
        if op == "**":
            base, power = args
            if power.op == "c" and power.args[0].is_integer() and abs(power.args[0]) <= 64:
                n = int(power.args[0])
                result = self._integer_power(self._add(base), abs(n))
                if n < 0:
                    result = self._slot(("inv", key), ("div", self._const(1), result, None))
                self.index[key] = result
                return result
            if power.op == "c":
                return self._slot(key, ("pow", self._add(base), None, power.args[0]))
            # a ** b = exp(b * ln(a))
            return self._add(exp(power * ln(base)))
        if op == "root":
            return self._slot(key, ("pow", self._add(args[0]), None, Num(1) / args[1]))
        if op == "f":
            name, u = args
            if name == "Num":
                return self._const(_constant_value(u))
            if name in ("exp", "ln"):
                return self._slot(key, (name, self._add(u), None, None))
            if name in ("sin", "cos"):
                pair = self._slot(("sincos", u.key), ("sincos", self._add(u), None, None))
                return self._slot(key, ("pick", pair, None, 0 if name == "sin" else 1))
            if name == "sqrt":
                return self._slot(key, ("pow", self._add(u), None, Num("0.5")))
            rewrite = {
                "tan": lambda u: sin(u) / cos(u),
                "sec": lambda u: 1 / cos(u),
                "csc": lambda u: 1 / sin(u),
                "cot": lambda u: cos(u) / sin(u),
                "sinh": lambda u: (exp(u) - exp(-u)) / 2,
                "cosh": lambda u: (exp(u) + exp(-u)) / 2,
                "tanh": lambda u: (exp(u) - exp(-u)) / (exp(u) + exp(-u)),
                "arg": lambda u: imag(ln(u)),
            }
            if name in rewrite:
                return self._add(_as_expr(rewrite[name](u)))
            if name in ("asin", "acos", "atan", "asinh", "acosh", "atanh"):
                slope = _as_expr(_SLOPES[name](u, t))   # f'(u), in terms of u
                return self._slot(key, ("integ", self._add(u), self._add(slope), name))
            if name in ("real", "imag", "conjugate", "abs"):
                return self._slot(key, (name, self._add(u), None, None))
        raise ValueError(f"can't use {op} {args[:1]} in a differential equation")

    def _integer_power(self, a, n):
        if n == 0:
            return self._const(1)
        if n == 1:
            return a
        half = self._integer_power(a, n // 2)
        sq = self._slot(("mul", half, half), ("mul", half, half, None))
        if n % 2:
            return self._slot(("mul", sq, a), ("mul", sq, a, None))
        return sq

    def coefficients(self, start, order):
        """Taylor coefficients of every slot, given the variables' series.
        Formula::next_coefficient in cpp/formula.cpp has the same rules.
        start(k, c) fills in the variables' coefficient k (c is the table)."""
        n = len(self.ops)
        c = [[] for _ in range(n)]
        extra = [None] * n
        for k in range(order + 1):
            start(k, c)
            for i, (kind, a, b, x) in enumerate(self.ops):
                if kind == "var":
                    continue
                if kind == "c":
                    c[i].append(a if k == 0 else Num(0))
                elif kind == "add":
                    c[i].append(c[a][k] + c[b][k])
                elif kind == "sub":
                    c[i].append(c[a][k] - c[b][k])
                elif kind == "neg":
                    c[i].append(-c[a][k])
                elif kind == "mul":
                    ca, cb = c[a], c[b]
                    total = ca[0] * cb[k]
                    for j in range(1, k + 1):
                        total += ca[j] * cb[k - j]
                    c[i].append(total)
                elif kind == "div":
                    ca, cb, q = c[a], c[b], c[i]
                    total = ca[k]
                    for j in range(1, k + 1):
                        total -= cb[j] * q[k - j]
                    if not cb[0]:
                        raise ZeroDivisionError("division by zero in the equation")
                    q.append(total / cb[0])
                elif kind == "exp":
                    u, e = c[a], c[i]
                    if k == 0:
                        e.append(exp(u[0]))
                    else:
                        total = Num(0)
                        for j in range(1, k + 1):
                            total += j * u[j] * e[k - j]
                        e.append(total / k)
                elif kind == "ln":
                    u, l = c[a], c[i]
                    if k == 0:
                        l.append(ln(u[0]))
                    else:
                        total = Num(0)
                        for j in range(1, k):
                            total += j * l[j] * u[k - j]
                        l.append((u[k] - total / k) / u[0])
                elif kind == "sincos":
                    u = c[a]
                    if k == 0:
                        extra[i] = ([sin(u[0])], [cos(u[0])])
                    else:
                        s, co = extra[i]
                        ts, tc = Num(0), Num(0)
                        for j in range(1, k + 1):
                            ts += j * u[j] * co[k - j]
                            tc += j * u[j] * s[k - j]
                        s.append(ts / k)
                        co.append(-tc / k)
                    c[i].append(None)
                elif kind == "pick":
                    c[i].append(extra[a][x][k])
                elif kind == "pow":
                    u, p = c[a], c[i]
                    if k == 0:
                        if not u[0]:
                            raise ZeroDivisionError("a non-whole power of 0 isn't smooth")
                        p.append(u[0] ** x)
                    else:
                        total = Num(0)
                        for j in range(1, k + 1):
                            total += (x * j - (k - j)) * u[j] * p[k - j]
                        p.append(total / (k * u[0]))
                elif kind == "integ":
                    u, g, f = c[a], c[b], c[i]
                    if k == 0:
                        f.append(getattr(_functions, x)(u[0]))
                    else:
                        total = Num(0)
                        for j in range(1, k + 1):
                            total += j * u[j] * g[k - j]
                        f.append(total / k)
                elif kind == "real":
                    c[i].append(c[a][k].real)
                elif kind == "imag":
                    c[i].append(c[a][k].imag)
                elif kind == "conjugate":
                    c[i].append(c[a][k].conjugate())
                elif kind == "abs":
                    u0 = c[a][0]
                    if not u0.is_real() or not u0:
                        raise ZeroDivisionError("abs isn't smooth here")
                    c[i].append(c[a][k] if u0 > 0 else -c[a][k])
        return c


class _Segment:
    """One step of a solution, from t0 to t1."""

    def __init__(self, t0, t1, y0, y1, series=None):
        self.t0, self.t1, self.y0, self.y1, self.series = t0, t1, y0, y1, series

    def contains(self, t):
        lo, hi = (self.t0, self.t1) if self.t0 <= self.t1 else (self.t1, self.t0)
        return lo <= _primal(t) <= hi


class _TaylorEngine:
    def __init__(self, problem, wp, tol_digits):
        self.p = problem
        self.wp, self.order = wp, int(tol_digits * 1.2) + 4
        self.tol = Num(10) ** -tol_digits

    def series(self, t, y):
        """Taylor coefficients of the state around t."""
        s, m = self.p.size, self.p.m
        program = self.p.program
        if program.fast is not None:
            return program.fast.taylor(t, y, self.order)

        def start(k, c):
            if k == 0:
                c[0].append(t)
                for i in range(s):
                    c[i + 1].append(y[i])
            else:
                c[0].append(Num(1) if k == 1 else Num(0))
                for i in range(s):           # state i: its slope's coefficient k-1
                    if i < s - m:
                        source = c[i + m + 1][k - 1]
                    else:
                        source = c[program.outputs[i - (s - m)]][k - 1]
                    c[i + 1].append(source / k)
        c = program.coefficients(start, self.order)
        return [c[i + 1] for i in range(s)]

    def step(self, t, y, direction, limit):
        """One step from t toward limit; returns a _Segment."""
        series = self.series(t, y)
        n = self.order
        size = max([abs(v) for v in y] + [Num(1)])
        rho = None
        for k in (n - 1, n):
            top = max(abs(s[k]) for s in series) / size
            if top:
                r = top ** (-Num(1) / k)
                rho = r if rho is None else min(rho, r)
        h = abs(limit - t) if rho is None else rho / Num(7.4)       # e**2
        if h < (abs(t) + 1) * Num(10) ** -(self.wp // 2) and h < abs(limit - t):
            raise ArithmeticError(f"the solution can't be continued past t = "
                                  f"{_round_to(t, abs(t) + 1, 10)}: it seems to blow up there")
        h = min(h, abs(limit - t))
        t1 = limit if h == abs(limit - t) else t + direction * h
        y1 = [_horner(s, t1 - t) for s in series]
        return _Segment(t, t1, y, y1, series)

    def value(self, segment, t):
        return [_horner(s, t - segment.t0) for s in segment.series]


    # (a Taylor segment can always be read from its series)
def _horner(coefficients, h):
    total = coefficients[-1]
    for a in reversed(coefficients[:-1]):
        total = total * h + a
    return total


class _GBSEngine:
    """Gragg-Bulirsch-Stoer extrapolation, for equations with if statements."""

    def __init__(self, problem, wp, tol_digits):
        self.p = problem
        self.wp, self.tol = wp, Num(10) ** -tol_digits
        self.columns = max(6, tol_digits // 3 + 3)
        self.h = None

    def _midpoint(self, t, y, H, n):
        G = self.p.G
        h = H / n
        z0 = y
        z1 = [a + h * b for a, b in zip(y, G(t, y))]
        for i in range(1, n):
            z0, z1 = z1, [a + 2 * h * b for a, b in zip(z0, G(t + i * h, z1))]
        end = G(t + H, z1)
        return [(a + b + h * c) / 2 for a, b, c in zip(z0, z1, end)]

    def _try(self, t, y, H):
        table = []
        size = max([abs(v) for v in y] + [Num(1)])
        for j in range(self.columns):
            n = 2 * (j + 1)
            row = [self._midpoint(t, y, H, n)]
            for l in range(1, j + 1):
                ratio = (Num(n) / (n - 2 * l)) ** 2
                row.append([a + (a - b) / (ratio - 1) for a, b in zip(row[l - 1], table[j - 1][l - 1])])
            table.append(row)
            if j >= 2:
                error = max(abs(a - b) for a, b in zip(row[-1], row[-2])) / size
                if error <= self.tol:
                    return row[-1], error, j
        return None, None, None

    def step(self, t, y, direction, limit):
        H = self.h or min(abs(limit - t), Num("0.1"))
        jump = None
        while True:
            H = min(H, abs(limit - t))
            if H < (abs(t) + 1) * Num(10) ** -(self.wp // 3) and H < abs(limit - t):
                # Steps this small: either the solution blows up, or f jumps
                # here (an if statement). If the slope is moderate, cross the
                # jump with one tiny step, small enough to be exact.
                if jump is None:
                    size = max([abs(v) for v in y] + [Num(1)])
                    slope = max([abs(v) for v in self.p.G(t, y)] + [Num(1)])
                    jump = self.tol * size / slope / 100
                if jump < (abs(t) + 1) * Num(10) ** -(self.wp - 3):
                    raise ArithmeticError(f"the solution can't be continued past t = "
                                          f"{_round_to(t, abs(t) + 1, 10)}: it seems to blow up there")
                if H <= jump:
                    H = min(jump, abs(limit - t))
                    g = self.p.G(t, y)
                    y1 = [a + direction * H * b for a, b in zip(y, g)]
                    self.h = H * 4
                    t1 = limit if H == abs(limit - t) else t + direction * H
                    return _Segment(t, t1, y, y1)
            y1, error, used = self._try(t, y, direction * H)
            if y1 is not None:
                self.h = H * (2 if used < self.columns // 2 else 1)
                t1 = limit if H == abs(limit - t) else t + direction * H
                return _Segment(t, t1, y, y1)
            H = H / 3

    def value(self, segment, t):
        """Inside a step: step again from its start, straight to t."""
        y, here = segment.y0, segment.t0
        saved = self.h
        while here != t:
            seg = self.step(here, y, 1 if t > here else -1, t)
            here, y = seg.t1, seg.y1
        self.h = saved
        return y


_radau_cache = {}


def _radau_tables(s, wp):
    """Nodes c, matrix A^-1, and its eigen-decomposition for s-stage Radau IIA."""
    key = (s, wp)
    if key in _radau_cache:
        return _radau_cache[key]
    old = Num.precision
    Num.precision = wp
    try:
        def shifted_legendre(n):       # coefficients, highest power first
            coeffs = [Num((-1) ** (n + k) * _binomial(n, k) * _binomial(n + k, k))
                      for k in range(n + 1)]
            return coeffs[::-1]
        a, b = shifted_legendre(s), [Num(0)] + shifted_legendre(s - 1)
        c = polyroots([x - y for x, y in zip(a, b)], precision=wp - 5)
        c = sorted(x.real for x in c)
        # A[i][j] = integral from 0 to c_i of the j-th Lagrange polynomial
        A = []
        for i in range(s):
            row = []
            for j in range(s):
                poly = [Num(1)]                    # lowest power first
                for m in range(s):
                    if m != j:
                        scale = c[j] - c[m]
                        poly = [((poly[k - 1] if k else 0) - c[m] * (poly[k] if k < len(poly) else 0)) / scale
                                for k in range(len(poly) + 1)]
                row.append(sum(p * c[i] ** (k + 1) / (k + 1) for k, p in enumerate(poly)))
            A.append(row)
        Ainv = inverse(Matrix(A))
        # eigenvalues of A^-1: roots of the Pade denominator Q(z)
        fact = [1]
        for k in range(1, 2 * s + 1):
            fact.append(fact[-1] * k)
        Q = [Num(fact[2 * s - 1 - j] * fact[s]) / (fact[2 * s - 1] * fact[j] * fact[s - j]) * (-1) ** j
             for j in range(s + 1)]
        mu = polyroots(Q[::-1], precision=wp - 5)
        vectors = []
        for m_ in mu:
            B = [[Ainv[i, j] - (m_ if i == j else 0) for j in range(s)] for i in range(s)]
            # null vector: set the last part to 1, solve the first s-1 rows
            sub = Matrix([row[:s - 1] for row in B[:s - 1]])
            rhs = Vector([-row[s - 1] for row in B[:s - 1]])
            v = list(solve(sub, rhs)) + [Num(1)]
            vectors.append(v)
        T = Matrix([[vectors[k][i] for k in range(s)] for i in range(s)])
        Tinv = inverse(T)
    finally:
        Num.precision = old
    result = (c, Ainv, mu, T, Tinv)
    _radau_cache[key] = result
    return result


class _FastLU:
    """Gaussian elimination on whole numbers standing for v / 10**w.

    Much faster than working with Num objects, for the big systems inside
    the BVP, PDE and stiff solvers, where a fixed number of digits is
    enough. Handles complex entries as pairs of whole numbers. With the C++
    core, working with Nums is faster, so then it does that.
    """

    def __init__(self, A, digits):
        self.digits, self.factors = digits, None
        if _native:
            A = [[v if type(v) is Num else Num(v) for v in row] for row in A]
            self.factors = self._with_digits(_lu, A, Num(10) ** -digits)
            return
        self.w = w = digits
        self.S = S = 10 ** w
        n = len(A)
        self.n = n
        self.complex = any(isinstance(v, Num) and not v.is_real() for row in A for v in row)
        if self.complex:
            rows = [[(_fix(Num(v).real._re, w), _fix(Num(v).imag._re, w)) for v in row] for row in A]
        else:
            rows = [[_fix(Num(v)._re, w) if v else 0 for v in row] for row in A]
        order = list(range(n))
        for k in range(n):
            if self.complex:
                p = max(range(k, n), key=lambda i: abs(rows[i][k][0]) + abs(rows[i][k][1]))
                if rows[p][k] == (0, 0):
                    raise ZeroDivisionError("singular system")
            else:
                p = max(range(k, n), key=lambda i: abs(rows[i][k]))
                if not rows[p][k]:
                    raise ZeroDivisionError("singular system")
            if p != k:
                rows[k], rows[p] = rows[p], rows[k]
                order[k], order[p] = order[p], order[k]
            pivot_row = rows[k]
            pivot = pivot_row[k]
            if self.complex:
                pr, pi_ = pivot
                size = pr * pr + pi_ * pi_
            for i in range(k + 1, n):
                row = rows[i]
                v = row[k]
                if self.complex:
                    if v == (0, 0):
                        continue
                    vr, vi = v
                    fr = (vr * pr + vi * pi_) * S // size
                    fi = (vi * pr - vr * pi_) * S // size
                    row[k] = (fr, fi)
                    for j in range(k + 1, n):
                        ar, ai = pivot_row[j]
                        if ar or ai:
                            br, bi = row[j]
                            row[j] = (br - (fr * ar - fi * ai) // S, bi - (fr * ai + fi * ar) // S)
                else:
                    if not v:
                        continue
                    f = v * S // pivot
                    row[k] = f
                    for j in range(k + 1, n):
                        a = pivot_row[j]
                        if a:
                            row[j] -= f * a // S
        self.rows, self.order = rows, order

    def _with_digits(self, f, *args):
        old = Num.precision
        Num.precision = self.digits
        try:
            return f(*args)
        finally:
            Num.precision = old

    def solve(self, b):
        if self.factors:
            lu, order, _ = self.factors
            return self._with_digits(_lu_solve, lu, order, [Num(v) for v in b])
        n, S, w, rows = self.n, self.S, self.w, self.rows
        if self.complex:
            y = [(_fix(Num(b[i]).real._re, w), _fix(Num(b[i]).imag._re, w)) for i in self.order]
            for i in range(n):
                row = rows[i]
                yr, yi = y[i]
                for j in range(i):
                    fr, fi = row[j]
                    if fr or fi:
                        zr, zi = y[j]
                        yr -= (fr * zr - fi * zi) // S
                        yi -= (fr * zi + fi * zr) // S
                y[i] = (yr, yi)
            for i in range(n - 1, -1, -1):
                row = rows[i]
                yr, yi = y[i]
                for j in range(i + 1, n):
                    ar, ai = row[j]
                    if ar or ai:
                        zr, zi = y[j]
                        yr -= (ar * zr - ai * zi) // S
                        yi -= (ar * zi + ai * zr) // S
                pr, pi_ = row[i]
                size = pr * pr + pi_ * pi_
                y[i] = ((yr * pr + yi * pi_) * S // size, (yi * pr - yr * pi_) * S // size)
            return [Num._make((_norm(r, -w), _norm(i_, -w))) for r, i_ in y]
        y = [_fix(Num(b[i])._re, w) if b[i] else 0 for i in self.order]
        for i in range(n):
            row = rows[i]
            total = y[i]
            for j in range(i):
                f = row[j]
                if f:
                    total -= f * y[j] // S
            y[i] = total
        for i in range(n - 1, -1, -1):
            row = rows[i]
            total = y[i]
            for j in range(i + 1, n):
                a = row[j]
                if a:
                    total -= a * y[j] // S
            y[i] = total * S // row[i]
        return [Num._make((_norm(v, -w), ZERO)) for v in y]


class _StiffEngine:
    """Radau IIA (implicit, L-stable, order 2s - 1), for stiff equations.

    Each step solves for the stages with Newton's method, using the exact
    Jacobian of G. The stage equations are decoupled by diagonalizing the
    method's matrix, so each Newton step solves s systems of the size of
    the problem. A "mass matrix" M (with zero rows for equations that are
    conditions rather than derivatives) is allowed, for the PDE solver.
    """

    def __init__(self, problem, wp, tol_digits, mass=None):
        self.p = problem
        self.wp, self.tol = wp, Num(10) ** -tol_digits
        self.s = max(3, (tol_digits * 2) // 5 + 1)
        self.order = 2 * self.s - 1
        self.mass = mass
        self.diag = None
        if mass is not None and all(not mass[i][j] for i in range(len(mass))
                                    for j in range(len(mass)) if i != j):
            self.diag = [mass[i][i] for i in range(len(mass))]
        self.h = None

    def _radau(self, t, y, H, J):
        """One Radau step of size H; returns y1, or None if Newton fails."""
        c, Ainv, mu, T, Tinv = _radau_tables(self.s, self.wp)
        n, s = len(y), self.s
        M = self.mass
        blocks = []
        for m_ in mu:
            B = [[(m_ * (M[i][j] if M else (1 if i == j else 0))) - H * J[i][j]
                  for j in range(n)] for i in range(n)]
            blocks.append(_FastLU(B, Num.precision + 10))
        Z = [[Num(0)] * n for _ in range(s)]
        size = max([abs(v) for v in y] + [Num(1)])
        real = (all(v.is_real() for v in y) and all(v.is_real() for row in J for v in row)
                and all(v.is_real() for v in self.p.G(t, y)))
        previous = None
        for _ in range(25):
            G = [self.p.G(t + c[i] * H, [a + b for a, b in zip(y, Z[i])]) for i in range(s)]
            if self.diag is not None:
                MZ = [[d * z if d else Num(0) for d, z in zip(self.diag, row)] for row in Z]
            elif M:
                MZ = _mat_mul(Z, list(zip(*M)))
            else:
                MZ = Z
            F = [[a - H * g for a, g in zip(*rows)] for rows in zip(_mat_mul(Ainv.entries, MZ), G)]
            Fw = _mat_mul(Tinv.entries, F)
            dW = [blocks[i].solve([-v for v in Fw[i]]) for i in range(s)]
            dZ = _mat_mul(T.entries, dW)
            if real:                              # drop rounding noise in i
                dZ = [[v.real for v in row] for row in dZ]
            Z = [[a + b for a, b in zip(Z[i], dZ[i])] for i in range(s)]
            change = max(abs(v) for row in dZ for v in row) / size
            if change <= self.tol / 100:
                return [a + b for a, b in zip(y, Z[s - 1])]
            if previous is not None and change > previous * Num("0.9"):
                return None                       # Newton isn't converging
            previous = change
        return None

    def _try(self, t, y, H):
        J = self.p.jacobian(t, y)
        big = self._radau(t, y, H, J)
        if big is None:
            return None, None
        half = self._radau(t, y, H / 2, J)
        if half is None:
            return None, None
        two = self._radau(t + H / 2, half, H / 2, J)
        if two is None:
            return None, None
        size = max([abs(v) for v in two] + [Num(1)])
        error = max(abs(a - b) for a, b in zip(big, two)) / size
        return two, error

    def step(self, t, y, direction, limit):
        H = self.h or min(abs(limit - t), Num("0.01"))
        while True:
            H = min(H, abs(limit - t))
            if H < (abs(t) + 1) * Num(10) ** -(self.wp // 2) and H < abs(limit - t):
                raise ArithmeticError(f"the solution can't be continued past t = "
                                      f"{_round_to(t, abs(t) + 1, 10)}: it seems to blow up there")
            try:
                y1, error = self._try(t, y, direction * H)
            except ZeroDivisionError:
                y1, error = None, None
            if y1 is not None and error <= self.tol:
                grow = Num(4) if not error else min(Num(4), Num("0.8") * (self.tol / error) ** (Num(1) / (self.order + 1)))
                self.h = H * max(grow, Num(1))
                t1 = limit if H == abs(limit - t) else t + direction * H
                return _Segment(t, t1, y, y1)
            if y1 is not None and error:
                H = H * max(Num("0.1"), Num("0.8") * (self.tol / error) ** (Num(1) / (self.order + 1)))
            else:
                H = H / 4

    def value(self, segment, t):
        y, here = segment.y0, segment.t0
        saved = self.h
        while here != t:
            seg = self.step(here, y, 1 if t > here else -1, t)
            here, y = seg.t1, seg.y1
        self.h = saved
        return y
