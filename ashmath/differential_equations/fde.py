"""Fractional differential equations from initial values."""

from ..core.state import _wanted
from ..core.num import Num
from ..core.functions import cos
from ..core.dual import _Dual, _primal
from ..core.expressions import (
    Expr, _arity, _as_expr, _CantWrite, _diff, _evaluate, _Formula, _K, _of, _simplify, _terms, _trace,
    _var_names)
from ..core.compiled import _compiled
from ..core.integers import _binomial
from ..core.precision import _round_to
from ..core.vector import Vector
from ..core.matrix import _mat_mul, _mat_vec, _to_float, inverse, Matrix
from ..calculus.derivatives import _slope_of
from ..calculus.fractional import _above, _gamma
from ..special.gamma_family import _rgamma, gamma
from .ode_exact import _constant_value, _free_of_vars, _substitute

__all__ = ["solve_fde", "FDESolution"]


# ---------------------------------------------------------------------------
# How it works
#
# With u for the highest derivative (Caputo's, of order q), the equation is
#     u(t) = f(t, y(t), ...)   where   y = the polynomial of the initial values + J^q u
# and a lower derivative of order p is the same with J^(q-p). J is the integral of fractional.py.
# So u is what is solved for. It is found piece by piece, on pieces that get longer:
#
#  * On the first piece u isn't smooth: it is a sum of powers t**s, where s is a sum of whole
#    numbers, orders, and the powers of t in f. The first few dozen of those are taken, and
#    the piece is made short enough for them.
#  * After that u is smooth, but t0 is still near. So a piece is never longer than what comes
#    before it, and u is a polynomial there, given by its values in Chebyshev points.
#
# On each piece Newton's method finds the values of u that fit the equation in those points. Between
# the points the equation is checked, and if it is too far off, the piece is made shorter.
#
# J of the earlier pieces at a point t: far from a piece, (t - s)**(q-1) is a power series in s around the
# middle of the piece, so the moments of u are enough. Near it, the polynomial goes on past the end b of
# the piece, and what is wanted is J from the start a of it minus J from b, which are sums of powers
# of t - a and t - b. That loses digits, but it is known how many, so there are more to begin with.
#
# Every value returned is checked by a second solution with more digits, as solve_ode does.
# ---------------------------------------------------------------------------

def _power_table(xs, powers):
    """x**p for each x (rows) and each p (columns)."""
    if all(p.is_integer() for p in powers) and [int(p) for p in powers] == list(range(len(powers))):
        rows = []
        for x in xs:
            row = [Num(1)]
            for _ in powers[1:]:
                row.append(row[-1] * x)
            rows.append(row)
        return rows
    return [[x ** p if p else Num(1) for p in powers] for x in xs]


class _Basis:
    """Sums of c_j * x**powers[j] for x from 0 to 1, given by their values in as many points."""

    def __init__(self, powers, stretch):
        self.powers, n = powers, len(powers)
        self.nodes = [((1 - cos((2 * i + 1) * Num.pi() / (2 * n))) / 2) ** stretch for i in range(n)]
        self.ends = [Num("0.55"), Num(1)] if stretch == 1 else [Num("0.03"), Num("0.55"), Num(1)]
        self.from_values = [list(r) for r in inverse(Matrix(_power_table(self.nodes, powers))).entries]
        self.at_nodes, self.at_ends, self.on_values, self.fronts = {}, {}, {}, {}
        self.end_values = _power_table(self.ends, powers)

    def front(self, order):
        """J^order of x**p is this times x**(p + order)."""
        if order not in self.fronts:
            self.fronts[order] = [gamma(p + 1) * _rgamma(p + 1 + order) for p in self.powers]
        return self.fronts[order]

    def integrals(self, order):
        """J^order from 0, at the nodes and at the ends: matrices that act on coefficients, and the one
        that takes values in the nodes to values in the nodes."""
        if order not in self.at_nodes:
            front = self.front(order)
            for xs, table in ((self.nodes, self.at_nodes), (self.ends, self.at_ends)):
                rows = _power_table(xs, self.powers)
                table[order] = [[f * v * x ** order for f, v in zip(front, row)] for x, row in zip(xs, rows)]
            self.on_values[order] = _mat_mul(self.at_nodes[order], self.from_values)
        return self.at_nodes[order], self.at_ends[order], self.on_values[order]


class _Piece:
    """u on the piece from a to a + h. c[i][j] is the coefficient of x**powers[j] for unknown i, where
    x = (t - a)/h."""

    def __init__(self, a, h, basis, c):
        self.a, self.h, self.basis, self.c = a, h, basis, c
        self.moments = self.at_end = None
        self.y = None                          # the same for the unknowns, where they are smooth


def _folded(t):
    """Formula t with numbers in place of parts like gamma(1.5)/3, which take long to work out."""
    if t.op in ("c", "x"):
        return t
    if _free_of_vars(t):
        return _K(_constant_value(t))
    return Expr(t.op, *[_folded(a) if isinstance(a, Expr) else a for a in t.args])


class _Problem:
    """The equations, and what is known about them."""

    def __init__(self, f, t0, starts, orders, also):
        self.f, self.t0, self.starts, self.orders, self.also = f, t0, starts, orders, also
        self.m = m = len(orders)
        self.inputs = [(i, Num(0)) for i in range(m)] + [(i, p) for p in also for i in range(m)]
        n = self.count = 1 + len(self.inputs)

        def part(i):
            def one(*x):
                out = f(*x)
                return out[i] if isinstance(out, Vector) else out
            one._names = [f"x{k}" for k in range(n)]
            return one
        self.parts = [part(i) for i in range(m)]
        self.fast = {}                                 # the parts of f for one number of digits
        trees = [_trace(p)[0] for p in self.parts]
        self.trees = None if any(t is None for t in trees) else trees
        self.slopes = None
        if self.trees:
            try:
                self.slopes = [[_folded(_simplify(_diff(t, {}, j + 1))) for j in range(n - 1)] for t in trees]
            except (_CantWrite, ArithmeticError, ValueError):
                pass

    def value(self, t, x):
        """u from t and the unknowns with their lower derivatives."""
        if self.trees is None:
            out = self.f(t, *x)
            return [Num(v) for v in (out if isinstance(out, Vector) else [out])]
        if Num.precision not in self.fast:
            formulas = [_Formula(_folded(_trace(p)[0]), p._names) for p in self.parts]
            self.fast[Num.precision] = [_compiled(p, self.count) for p in formulas]
        return [Num(f(t, *x)) for f in self.fast[Num.precision]]

    def slope(self, t, x):
        """[[the slope of part i by input j]]."""
        if self.slopes is not None:
            memo = {}
            return [[Num(_evaluate(s, [t] + x, memo)) for s in row] for row in self.slopes]
        columns = []
        for j in range(len(x)):
            _Dual.count += 1
            moved = list(x)
            moved[j] = _Dual(_Dual.count, x[j], Num(1))
            out = self.f(t, *moved)
            columns.append([_slope_of(v, _Dual.count) for v in (out if isinstance(out, Vector) else [out])])
        return [[Num(c[i]) for c in columns] for i in range(self.m)]

    def known(self, i, p, t):
        """The derivative of order p of the polynomial of unknown i's initial values, where t is
        counted from t0."""
        total = Num(0)
        for k, y in enumerate(self.starts[i]):
            if k >= p and y:
                total += y * t ** (k - p) * _rgamma(k + 1 - p) if k > p else y
        return total

    def powers(self, count):
        """The first powers of t in u near t0."""
        steps = {Num(1)}
        steps.update(q - p for q in self.orders for p in [Num(0)] + self.also)
        for q in self.orders:
            for p in self.also:
                if _above(p) < _above(q) and _above(p) != p:
                    steps.add(_above(p) - p)
        first = [Num(0)]
        for p in _powers_of_t(self.trees or []):
            if p > 0:
                steps.add(p)
            elif p > -min(self.orders):
                first.append(p)
                steps.update(p + q - r for q in self.orders for r in [Num(0)] + self.also if p + q - r > 0)
        steps = [s for s in steps if s > 0]
        # Numbers that differ by rounding only are the same power.
        found, waiting, close = [], sorted(set(first)), Num(10) ** -(Num.precision // 2)
        while len(found) < count + 1:
            p = waiting.pop(0)
            if found and p - found[-1] < close:
                continue
            found.append(p)
            waiting = sorted(set(waiting) | {p + s for s in steps})
        return found


def _powers_of_t(trees):
    """The powers of t in these formulas that aren't whole numbers, or are below 0."""
    found, seen, waiting = set(), set(), []
    for t in trees:
        waiting.append(t)
        try:
            waiting.append(_simplify(t))
        except ArithmeticError:
            pass

    def add(base, p):
        if base.op == "x" and base.args[0] == 0 and p.is_real() and (p < 0 or not p.is_integer()):
            found.add(p)
    while waiting:
        t = waiting.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        if t.op == "f" and t.args[0] == "sqrt":
            add(t.args[1], Num("0.5"))
        elif t.op == "**" and _free_of_vars(t.args[1]):
            add(t.args[0], _constant_value(t.args[1]))
        elif t.op == "/":
            for c, factors in _terms(t, {}).values():
                for base, p in factors.values():
                    add(base, p)
        waiting.extend(a for a in t.args if isinstance(a, Expr))
    return sorted(found)


class _TooLong(Exception):
    """The equation can't be solved on a piece this long."""


class _Grid:
    """What every piece after the first one needs. It depends on nothing but the number of digits."""

    kept = {}

    def __init__(self, digits):
        self.digits = digits
        self.n = digits * 13 // 10 + 5                 # with t0 one length away, a digit takes 1.31 points
        self.near_terms = digits * 21 // 10 + 5        # terms around the middle of a piece: 3**-k
        self.terms = digits * 34 // 10 + 10            # terms around t0: 2**-k
        self.wp = digits + self.n * 23 // 20 + 15
        old = Num.precision
        Num.precision = self.wp
        try:
            self.prepare()
        finally:
            Num.precision = old

    @staticmethod
    def of(digits):
        if digits not in _Grid.kept:
            if len(_Grid.kept) > 7:
                _Grid.kept.clear()
            _Grid.kept[digits] = _Grid(digits)
        return _Grid.kept[digits]

    def prepare(self):
        n = self.n
        self.basis = _Basis([Num(j) for j in range(n)], 1)
        # weights[k][j]: the integral of x**j * (2 x - 1)**k from 0 to 1
        old = Num.precision
        Num.precision = old + self.terms // 2
        row, rows = [Num(1) / (j + 1) for j in range(n + self.terms)], []
        for k in range(self.terms):
            rows.append(row[:n])
            row = [2 * row[j + 1] - row[j] for j in range(len(row) - 1)]
        Num.precision = old
        self.weights = [[x + 0 for x in r] for r in rows]
        self.shift = [[Num(_binomial(j, k)) if j >= k else Num(0) for j in range(n)] for k in range(n)]
        self.choose = [[Num(_binomial(k, j)) for j in range(k + 1)] for k in range(self.terms)]
        self.series = {}

    def far_series(self, order):
        """What is in front of each moment: (1 - order) (2 - order) ... / k! / gamma(order)."""
        if order not in self.series:
            out, value = [], _rgamma(order)
            for k in range(self.terms):
                out.append(value)
                value = value * (k + 1 - order) / (k + 1)
            self.series[order] = out
        return self.series[order]


def _far_table(front, ds, h, order, terms):
    """The rows that turn moments of a piece into J^order of it at the distances ds from its middle, where
    the moments are those of s**k with s from -1 to 1 at a distance of h."""
    table = []
    for d in ds:
        q, power, row = h / d, d ** (order - 1) * h, []
        for f in front[:terms]:
            row.append(f * power)
            power *= q
        table.append(row)
    return table


class _Track:
    """The solution worked out at one accuracy, extended as needed. Times count from t0."""

    def __init__(self, problem, digits):
        self.p, self.digits, self.grid = problem, digits, _Grid.of(digits)
        self.n, self.wp, self.basis = self.grid.n, self.grid.wp, self.grid.basis
        self.first_count = max(14, digits)
        self.pieces, self.recent = [], []         # recent: those that aren't in start yet
        self.start = None                         # (its end, the moments around t0 of what is before that)

    # ---- the earlier pieces ----

    def add_regular(self, a, h, c, y=None):
        piece = _Piece(a, h, self.basis, c)
        piece.y = y
        columns = [list(r) for r in zip(*c)]
        piece.moments = _mat_mul(self.grid.weights, columns)     # [k][unknown]
        piece.at_end = _mat_mul(self.grid.shift, columns)        # [j][unknown]
        self.pieces.append(piece)
        self.recent.append(piece)

    def absorb(self, now):
        """Pieces before now/2 are so far away that they can go into the moments around t0."""
        while len(self.recent) > 1 and self.recent[0].a + self.recent[0].h <= now / 2:
            piece = self.recent.pop(0)
            (old, moments), end = self.start, piece.a + piece.h
            shrink, power = old / end, old / end          # the moments count in units of the end
            total = []
            for row in moments:
                total.append([v * power for v in row])
                power *= shrink
            p, q = (piece.a + piece.h / 2) / end, piece.h / (2 * end)      # s/end is p + q*y
            ps, qs = [Num(1)], [Num(1)]
            for _ in range(self.grid.terms - 1):
                ps.append(ps[-1] * p)
                qs.append(qs[-1] * q)
            zero = Num(0)
            table = [[c * ps[k - j] * qs[j] for j, c in enumerate(row)] + [zero] * (self.grid.terms - k - 1)
                     for k, row in enumerate(self.grid.choose)]
            added, size = _mat_mul(table, piece.moments), piece.h / end
            self.start = end, [[v + w * size for v, w in zip(r, s)] for r, s in zip(total, added)]

    def history(self, ts):
        """For each of the inputs of f, and for each t in ts: what the earlier pieces add to it."""
        p = self.p
        out = [[p.known(i, order, t) for t in ts] for i, order in p.inputs]
        if self.start is None:
            return out
        orders = {}
        for row, (i, order) in enumerate(p.inputs):
            orders.setdefault(p.orders[i] - order, []).append((row, i))
        for order, places in orders.items():
            front, (end, moments) = self.grid.far_series(order), self.start
            values = _mat_mul(_far_table(front, ts, end, order, len(front)), moments)
            for r, i in places:
                out[r] = [v + w[i] for v, w in zip(out[r], values)]
            for piece in self.recent:
                self.add_piece(piece, order, front, ts, places, out)
        return out

    def add_piece(self, piece, order, front, ts, places, out):
        h, end = piece.h, piece.a + piece.h
        far = [k for k, t in enumerate(ts) if t - end >= h]
        near = [k for k, t in enumerate(ts) if t - end < h]
        if far:
            middle, terms = piece.a + h / 2, self.grid.near_terms
            table = _far_table(front, [ts[k] - middle for k in far], h / 2, order, terms)
            values = _mat_mul(table, piece.moments[:terms])
            for r, i in places:
                for k, v in zip(far, values):
                    out[r][k] += 2 * v[i]
        if near:
            fronts, tables = self.basis.front(order), ([], [])
            for k in near:
                for table, x in zip(tables, ((ts[k] - piece.a) / h, (ts[k] - end) / h)):
                    power, row = x ** order if x else Num(0), []
                    for f in fronts:
                        row.append(f * power)
                        power *= x
                    table.append(row)
            whole = _mat_mul(tables[0], [list(r) for r in zip(*piece.c)])
            past, size = _mat_mul(tables[1], piece.at_end), h ** order
            for r, i in places:
                for k, v, w in zip(near, whole, past):
                    out[r][k] += size * (v[i] - w[i])

    # ---- one piece ----

    def solve(self, a, h, basis, guess):
        """(coefficients of u, values of y in the nodes, how far the equation is off, in terms of y)."""
        p, m, n = self.p, self.p.m, len(basis.nodes)
        ts = [a + h * x for x in basis.nodes + basis.ends]
        past = self.history(ts)
        gaps = [p.orders[i] - order for i, order in p.inputs]
        sizes = [h ** g for g in gaps]
        tables = [basis.integrals(g) for g in gaps]

        def inputs(u):
            """The inputs of f in each node."""
            rows = []
            for (i, _), past_row, size, table in zip(p.inputs, past, sizes, tables):
                rows.append([v + size * w for v, w in zip(past_row, _mat_vec(table[2], u[i]))])
            return [list(x) for x in zip(*rows)]
        u = [[g] * n for g in guess]
        goal = Num(10) ** -(self.digits + 5)
        step_matrix, before = None, None
        for turn in range(40):
            x = inputs(u)
            now = [p.value(p.t0 + t, row) for t, row in zip(ts, x)]
            gap = [[now[k][i] - u[i][k] for k in range(n)] for i in range(m)]
            if step_matrix is None:
                step_matrix = self.newton(x, ts, sizes, tables, n)
            flat = [v for row in gap for v in row]
            most = max(abs(v) for v in flat)
            if not most:
                break
            change = step_matrix @ Matrix([[v / most] for v in flat], fast=True)      # floats can't be tiny
            change = [row[0] * most for row in change.entries]
            u = [[v + change[i * n + k] for k, v in enumerate(u[i])] for i in range(m)]
            size, off = max(abs(v) for row in u for v in row), max(abs(c) for c in change)
            if off <= goal * size:
                break
            if before is not None:
                if off > before * 10 ** 3 or turn > 25 and off > before / 2:
                    raise _TooLong
                if off > before / 100:
                    step_matrix = None                 # the slopes have changed too much
            before = off
        else:
            raise _TooLong
        c = [_mat_vec(basis.from_values, row) for row in u]
        # between the nodes
        at = _mat_mul(basis.end_values, [list(r) for r in zip(*c)])
        columns = [list(r) for r in zip(*c)]
        added = [_mat_mul(table[1], columns) for table in tables]
        x = inputs(u)
        ys = [[row[i] for row in x] for i in range(m)]
        scale = max(abs(v) for row in ys for v in row)
        off = Num(0)
        for k in range(len(basis.ends)):
            row = [past[r][n + k] + sizes[r] * added[r][k][i] for r, (i, _) in enumerate(p.inputs)]
            right = p.value(p.t0 + ts[n + k], row)
            for i in range(m):
                off = max(off, abs(at[k][i] - right[i]) * h ** p.orders[i])
        if not scale:
            return c, ys, Num(0) if not off else Num(1)
        return c, ys, off / scale

    def newton(self, x, ts, sizes, tables, n):
        """The matrix that turns how far the equation is off into the change of u. 16 digits do for it."""
        p, m = self.p, self.p.m
        A = [[1.0 if r == s else 0.0 for s in range(m * n)] for r in range(m * n)]
        rows = [[[_to_float(w) for w in row] for row in table[2]] for table in tables]
        old = Num.precision
        Num.precision = 25
        try:
            for k in range(n):
                slopes = p.slope(p.t0 + ts[k], x[k])
                for i in range(m):
                    row = A[i * n + k]
                    for s, (j, _), size, table in zip(slopes[i], p.inputs, sizes, rows):
                        if s:
                            s = _to_float(s * size)
                            for l, w in enumerate(table[k]):
                                row[j * n + l] -= s * w
            return inverse(Matrix(A, fast=True))
        except (ArithmeticError, ValueError):
            raise _TooLong from None
        finally:
            Num.precision = old

    def attempt(self, a, h, basis, guess):
        """solve, or None if it doesn't work on a piece this long."""
        try:
            return self.solve(a, h, basis, guess)
        except (_TooLong, ArithmeticError, ValueError):
            return None

    # ---- from piece to piece ----

    def begin(self):
        """The first piece, with powers that aren't whole."""
        p = self.p
        powers = p.powers(self.first_count)
        last = powers.pop()
        basis = _Basis(powers, max(1, len(powers) / last))
        tolerance = Num(10) ** -self.digits
        guess = [Num(0)] * p.m
        h = Num(10) ** -(self.digits / last)
        for _ in range(60):
            found = self.attempt(Num(0), h, basis, guess)
            if found is not None and found[2] <= tolerance:
                break
            h = h / 10 if found is None else h * max((tolerance / found[2]) ** (1 / last) / 2, Num("0.001"))
            if h < Num(10) ** -(20 * self.digits):
                found = None
                break
        if found is None or found[2] > tolerance:
            raise ArithmeticError("couldn't get started: near t0 the solution isn't made of powers of t, "
                                  "or the equation can't be worked out there")
        self.first = _Piece(Num(0), h, basis, found[0])
        # For what follows: its first half as moments, its second half as an ordinary piece.
        half, moments = h / 2, []
        for k in range(self.grid.terms):                       # x**k * u, for x from 0 to 1/2
            weights = [Num(1) / (2 ** s * (s + k + 1)) for s in basis.powers]
            moments.append([sum((w * c for w, c in zip(weights, row)), Num(0)) for row in found[0]])
        self.start = half, moments
        table = _power_table([(1 + x) / 2 for x in self.basis.nodes], basis.powers)
        c = [_mat_vec(self.basis.from_values, _mat_vec(table, row)) for row in found[0]]
        self.add_regular(half, half, c)
        self.end, self.h = h, h

    def extend(self):
        """One more piece."""
        tolerance = Num(10) ** -self.digits
        self.absorb(self.end)
        h = min(self.h, self.end)
        last = self.pieces[-1]
        guess = [sum(row, Num(0)) for row in last.c]           # u at the end so far
        while True:
            found = self.attempt(self.end, h, self.basis, guess)
            if found is not None and found[2] <= tolerance:
                break
            h = h / 3 if found is None else h * min(
                max((tolerance / found[2]) ** (Num(1) / self.n) * Num("0.8"), Num("0.2")), Num("0.8"))
            if h < self.end * Num(10) ** -min(self.digits, 12):
                raise ArithmeticError("the solution can't go on past t = "
                                      f"{_round_to(self.p.t0 + self.end, abs(self.p.t0) + self.end, 10)}: it may blow "
                                      "up there, or f may jump or have a corner")
        c, ys, off = found
        self.add_regular(self.end, h, c, [_mat_vec(self.basis.from_values, row) for row in ys])
        self.end += h
        grow = Num(3) if not off else (tolerance / off) ** (Num(1) / self.n) * Num("0.9")
        self.h = h * min(max(grow, Num("0.5")), 3)
        if len(self.pieces) > 20000:
            raise ArithmeticError("too many steps: the solution is too wild here")

    def state(self, t):
        """The unknowns at t, counted from t0. t can carry slopes."""
        old = Num.precision
        Num.precision = self.wp
        try:
            here = Num(_primal(t))
            if not self.pieces:
                self.begin()
            while self.end < here:
                self.extend()
            p = self.p
            if here <= self.first.h:
                out, x = [], t / self.first.h
                for i, q in enumerate(p.orders):
                    total = p.known(i, Num(0), t) if not isinstance(t, _Dual) else sum(
                        (y * t ** k * _rgamma(k + 1) for k, y in enumerate(p.starts[i]) if k), p.starts[i][0])
                    for c, f, s in zip(self.first.c[i], self.first.basis.front(q), self.first.basis.powers):
                        if c:
                            total = total + self.first.h ** q * c * f * x ** (s + q)
                    out.append(total)
                return out
            low, high = 1, len(self.pieces) - 1                # the piece that holds t
            while low < high:
                middle = (low + high + 1) // 2
                if self.pieces[middle].a <= here:
                    low = middle
                else:
                    high = middle - 1
            piece, out = self.pieces[low], []
            x = (t - piece.a) / piece.h
            for row in piece.y:
                total = row[-1]
                for c in reversed(row[:-1]):
                    total = total * x + c
                out.append(total)
            return out
        finally:
            Num.precision = old


class FDESolution:
    """The solution of a fractional differential equation. This is what solve_fde returns.

    See Also
    --------
    solve_fde : How to get one.
    ODESolution : The same for whole orders.

    Notes
    -----
    ``sol(t)`` is the unknown at t, or a Vector of them for a system. t can't be before t0. You can also
    give sol to integral, find_root, derivative and a plot.

    ``sol.formula`` is the exact solution if the equation is simple enough, and None otherwise.

    Examples
    --------
    >>> sol = solve_fde(lambda t, y: -y, 0.5, 0, 1)
    >>> sol(1)
    Num('0.427583576155807')
    >>> find_root(lambda t: sol(t) - 0.5, (0.1, 2), precision=12)
    Num('0.591483694256')
    """

    def __init__(self, problem, precision):
        self.problem, self.precision = problem, precision
        self.formula = None
        self._levels = {}                                      # digits -> (two tracks, extra digits)

    def _tracks_for(self, digits, more=0):
        if digits not in self._levels or more:
            self._levels[digits] = (_Track(self.problem, digits + more + 4),
                                    _Track(self.problem, digits + more + 9)), more
        return self._levels[digits]

    def __call__(self, t):
        if isinstance(t, Expr):
            raise _CantWrite                                   # it's not a formula
        p = self.problem
        here = Num(_primal(t))
        if not here.is_real():
            raise ValueError("t must be real")
        if here < p.t0:
            raise ValueError(f"the solution starts at t = {p.t0}, so it has no value at {here}")
        digits = max(self.precision, _wanted[0] or 0)
        old = Num.precision
        try:
            if isinstance(t, _Dual):
                Num.precision = digits + 25
                tracks, _ = self._tracks_for(digits)
                out = tracks[1].state(t - p.t0)
            elif here == p.t0:
                out = [s[0] for s in p.starts]
            else:
                out = self._checked(here, digits)
        finally:
            Num.precision = old
        return out[0] if p.m == 1 else Vector(out)

    def _checked(self, t, digits):
        tracks, extra = self._tracks_for(digits)
        while True:
            Num.precision = digits + extra + 25
            a, b = (track.state(t - self.problem.t0) for track in tracks)
            size = max([abs(v) for v in b] + [Num(10) ** -(digits + 5)])
            if max(abs(x - y) for x, y in zip(a, b)) <= size * Num(10) ** -(digits + 1):
                return [_round_to(v, size, digits) for v in b]
            if extra > 2 * digits + 40:
                raise ArithmeticError("the solution's digits won't settle here (it may be chaotic)")
            tracks, extra = self._tracks_for(digits, extra + digits // 2 + 5)

    def __repr__(self):
        p = self.problem
        what = "a fractional equation" if p.m == 1 else f"a system of {p.m} fractional equations"
        orders = p.orders[:1] if all(q == p.orders[0] for q in p.orders) else p.orders
        text = f"<solution of {what} of order {', '.join(str(_round_to(q, abs(q), 6)) for q in orders)}"
        if self.formula is not None:
            return f"{text}: y = {self.formula}>"
        return f"{text}, starting at t = {p.t0}>"


def _exact(problem, name):
    """The solution as a formula, for D^q y = k*y + powers of t - t0. None if it isn't of that kind."""
    if problem.m != 1 or problem.also or problem.trees is None:
        return None
    q, x = problem.orders[0], Expr("x", 0)
    tree = problem.trees[0]
    k = _simplify(_diff(tree, {}, 1))
    if not _free_of_vars(k):
        return None
    rest = _simplify(_substitute(tree, {0: x + _as_expr(problem.t0), 1: _K(0)}))
    inside = k * x ** _K(q)

    def part(p):
        """What t**p on the right gives: gamma(p + 1) t**(p + q) E(q, p + q + 1)."""
        return x ** _K(p) * _of("mittag_leffler", inside, _K(q), _K(p + 1))
    total = _K(0)
    for i, y in enumerate(problem.starts[0]):
        total = total + _K(y) * part(Num(i)) / _gamma(Num(i + 1))
    flat = _constant_value(k) == 0
    for coef, factors in _terms(rest, {}).values():
        c, p = _K(coef[0]) / _K(coef[1]), Num(0)
        for base, power in factors.values():
            if base.op == "x" and power.is_real():
                p = power
            elif _free_of_vars(base):
                c = c * base ** power
            else:
                return None
        if p <= -1:
            return None
        if flat:
            total = total + c * _gamma(p + 1) / _gamma(p + q + 1) * x ** _K(p + q)
        else:
            total = total + c * _gamma(p + 1) * part(p + q)
    if flat:
        total = _substitute_flat(total)
    return _Formula(_simplify(_substitute(_simplify(total), {0: x - _as_expr(problem.t0)})), [name])


def _substitute_flat(t):
    """E(0, q, b) is 1/gamma(b)."""
    if t.op == "of":
        return _K(1) / _gamma(_constant_value(t.args[3]) if len(t.args) > 3 else Num(1))
    return _K(0) + Expr(t.op, *[_substitute_flat(a) if isinstance(a, Expr) else a for a in t.args])


def solve_fde(f, order, t0, initial, also=(), precision=15):
    """Solve a fractional differential equation, or a system of them, from starting values.

    Parameters
    ----------
    f : function
        The equation, with the highest derivative on the left. f takes t, then the unknowns, then all their
        derivatives of the orders in also. It returns the highest derivative, or a Vector of them for
        a system.
    order : number or list of number
        The order of the highest derivative, a real number above 0. For a system it can be a list
        with an order for each unknown.
    t0 : number
        Where the starting values are.
    initial : number or list of number
        The unknowns at t0, then for orders above 1 their first derivatives there, for orders above 2 the second
        ones, and so on.
    also : number or list of number, optional
        The orders of lower derivatives that f takes too.
    precision : int, optional
        How many significant digits you want.

    Returns
    -------
    FDESolution
        The solution, which you can call at any t from t0 on.

    Raises
    ------
    ValueError
        If f, order, initial and also don't fit together.
    TypeError
        If f isn't a function.
    ArithmeticError
        When you call the solution, if it blows up before that t or can't be worked out.

    See Also
    --------
    solve_ode : Equations with whole orders.
    mittag_leffler : What the solutions of linear equations are made of.
    fractional_derivative : The derivatives themselves.

    Notes
    -----
    The derivatives are Caputo's, from t0 on. That is why the starting values are ordinary ones.
    The solution at t depends on everything since t0, and not only on where it is, so it can't be
    continued from a later point as an ordinary one can.

    An equation with several fractional derivatives, such as y'' + D^1.5 y + y = 1, is order=2 with also=1.5
    and ``lambda t, y, d: 1 - d - y``.

    f must be smooth, but it may have powers of t like ``t**0.3`` if t0 is 0. An equation with an if
    can only be solved up to where the if changes.

    Every digit you get is checked. 15 digits take about a second and 50 take many. In find_root, set its
    precision too, because it asks for more digits otherwise. ``sol.formula`` is the exact solution if the equation is linear with constant
    coefficients and has only powers of t besides.

    Examples
    --------
    >>> sol = solve_fde(lambda t, y: -2*y, 0.5, 0, 1)
    >>> sol(1)
    Num('0.255395676310506')
    >>> sol.formula
    lambda t: mittag_leffler(-2*sqrt(t), 0.5)

    An equation without a formula:

    >>> solve_fde(lambda t, y: y*(1 - y), "0.8", 0, 0.1)(5)
    Num('0.842661969980829')

    A plate in a thick liquid, which is the equation of Bagley and Torvik:

    >>> plate = solve_fde(lambda t, y, d: 1 - d - y, 2, 0, [0, 0], also=1.5)
    >>> plate(3)
    Num('1.32311934909877')

    A system where the two orders differ:

    >>> solve_fde(lambda t, x, y: Vector(-y, x), [0.9, 0.8], 0, [1, 0])(2)
    Vector(-0.272519374218805, 0.641823105307918)
    """
    if not callable(f) or isinstance(f, Num):
        raise TypeError("f must be a function, like solve_fde(lambda t, y: -y, 0.5, 0, 1)")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")

    def numbers(x):
        x = [Num(v) for v in x] if isinstance(x, (list, tuple, Vector)) else [Num(x)]
        return x
    orders, initial, also, t0 = numbers(order), numbers(initial), numbers(also), Num(t0)
    if not t0.is_real():
        raise ValueError("t0 must be real")
    if not orders or any(not q.is_real() or q <= 0 for q in orders):
        raise ValueError("the order must be a real number above 0")
    if any(not p.is_real() or p <= 0 or p >= min(orders) for p in also):
        raise ValueError("the orders in also must be above 0 and below order")
    if isinstance(order, (list, tuple, Vector)):
        m = len(orders)
    else:                                     # as many unknowns as the initial values are for
        m, left = divmod(len(initial), _above(orders[0]))
        if left or not m:
            raise ValueError(f"an equation of order {orders[0]} needs {_above(orders[0])} initial value"
                             f"{'s' if _above(orders[0]) > 1 else ''} for each unknown, but there "
                             f"{'are' if len(initial) != 1 else 'is'} {len(initial)}")
        orders = orders * m
    starts, given = [[] for _ in orders], list(initial)
    for k in range(max(_above(q) for q in orders)):
        for i, q in enumerate(orders):
            if k < _above(q) and given:
                starts[i].append(given.pop(0))
    if given or any(len(s) < _above(q) for s, q in zip(starts, orders)):
        raise ValueError(f"these orders need {sum(_above(q) for q in orders)} initial values, not {len(initial)}")
    count = 1 + m * (1 + len(also))
    if _arity(f) != count:
        raise ValueError(f"f must take {count} values (t, {'the unknown' if m == 1 else f'{m} unknowns'}"
                         f"{' and the derivatives in also' if also else ''}), but it takes {_arity(f)}")
    problem = _Problem(f, t0, starts, orders, also)
    solution = FDESolution(problem, precision)
    old = Num.precision
    Num.precision = max(old, precision + 15)
    try:
        formula = _exact(problem, _var_names(f)[0])
        if formula is not None:
            t = t0 + Num("0.75")
            Num.precision = precision + 15
            a, b = Num(formula(t)), solution(t)
            if abs(a - b) <= max(abs(b), Num(10) ** -5) * Num(10) ** -(precision - 2):
                solution.formula = formula
    except (_CantWrite, ArithmeticError, ValueError, TypeError):
        pass
    finally:
        Num.precision = old
    return solution
