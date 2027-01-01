"""How differential-algebraic equations are solved: Radau's collocation for as many unknowns as are free, and all others from the equations and their derivatives."""

from bisect import bisect_left

from ..calculus.quadrature import gauss_rule
from ..core.num import Num
from .structure import _float

__all__ = []

_MOST_STEPS = 20000
_TABLES = {}


# ---------------------------------------------------------------------------
# Matrices of floats
# ---------------------------------------------------------------------------

class _FloatLU:
    """A small matrix of floats, taken apart."""

    def __init__(self, rows):
        n = len(rows)
        rows, order = [list(r) for r in rows], list(range(n))
        self.sizes = sizes = [max(map(abs, r), default=0.0) for r in rows]
        if not all(sizes):
            raise ZeroDivisionError("singular system")
        rows = [[v / s for v in r] for r, s in zip(rows, sizes)]
        for k in range(n):
            p = max(range(k, n), key=lambda i: abs(rows[i][k]))
            if not abs(rows[p][k]) > 1e-15:
                raise ZeroDivisionError("singular system")
            if p != k:
                rows[k], rows[p], order[k], order[p] = rows[p], rows[k], order[p], order[k]
            pivot = rows[k]
            for i in range(k + 1, n):
                row = rows[i]
                if row[k]:
                    f = row[k] / pivot[k]
                    rows[i] = row[:k] + [f] + [a - f * b for a, b in zip(row[k + 1:], pivot[k + 1:])]
        self.rows, self.order, self.n = rows, order, n

    def solve(self, b):
        rows, n = self.rows, self.n
        y = [b[i] / self.sizes[i] for i in self.order]
        for i in range(1, n):
            y[i] -= sum([u * v for u, v in zip(rows[i][:i], y)])
        for i in range(n - 1, -1, -1):
            y[i] = (y[i] - sum([u * v for u, v in zip(rows[i][i + 1:], y[i + 1:])])) / rows[i][i]
        return y


def _free_columns(rows, top, count, small=1e-9, keep=()):
    """The columns that are left when the others make a matrix that can be inverted, those in top first and those in keep last. Also how many rows are independent."""
    rows = [[v / s for v in r] for r in rows for s in [max(map(abs, r), default=0.0) or 1.0]]
    left, used = list(range(len(rows))), []
    for wanted in (sorted(top), [k for k in range(count) if k not in top and k not in keep], [k for k in keep if k not in top]):
        while left and wanted:
            size, i, k = max(((abs(rows[i][k]), -i, -k) for i in left for k in wanted))
            i, k = -i, -k
            if size <= small:
                break
            pivot = rows[i]
            left.remove(i)
            wanted.remove(k)
            used.append(k)
            for m in left:
                if rows[m][k]:
                    f = rows[m][k] / pivot[k]
                    rows[m] = [a - f * b for a, b in zip(rows[m], pivot)]
    return [k for k in range(count) if k not in used], len(used)


# ---------------------------------------------------------------------------
# Radau's points
# ---------------------------------------------------------------------------

class _Table:
    """Radau's s points in (0, 1], the last of which is 1, with the integrals of polynomials through values there."""

    def __init__(self, s):
        self.s = s
        self.c = [(1 + x) / 2 for x in self._places(s)]
        self.with_start = [Num(0)] + self.c
        self.weights, self.all_weights = self._weights(self.c), self._weights(self.with_start)
        x, w = gauss_rule("legendre", s // 2 + 1)
        self.A = []
        for c in self.c:
            row = [Num(0)] * s
            for p, q in zip(x, w):
                row = [a + q * c / 2 * v for a, v in zip(row, self.near(c * (1 + p) / 2, False))]
            self.A.append(row)
        self.floats = [[float(v) for v in row] for row in self.A]
        self.at_start = self.near(Num(0), False)
        self.middle = (self.c[s // 2 - 1] + self.c[s // 2]) / 2
        self.at_middle, self.slope_at_middle = self.near(self.middle), self.near(self.middle, False)

    @staticmethod
    def _places(s):
        """Where P_s(x) = P_(s-1)(x), for Legendre's polynomials."""
        def value(x, one):
            a, b = one, x
            for k in range(1, s):
                a, b = b, ((2 * k + 1) * x * b - k * a) / (k + 1)
            return b - a

        def slope(x):
            a, b, da, db = 1.0, x, 0.0, 1.0
            for k in range(1, s):
                a, b, da, db = b, ((2 * k + 1) * x * b - k * a) / (k + 1), db, ((2 * k + 1) * (b + x * db) - k * da) / (k + 1)
            return db - da
        out, pieces = [], 40 * s * s
        from ..core.float_functions import cos, pi
        before = -1.0
        for k in range(1, pieces):
            x = -cos(pi * k / pieces)
            if (value(before, 1.0) > 0) != (value(x, 1.0) > 0):
                low, high = before, x
                for _ in range(60):
                    middle = (low + high) / 2
                    if (value(middle, 1.0) > 0) == (value(low, 1.0) > 0):
                        low = middle
                    else:
                        high = middle
                y, d = Num(low), Num(slope(low))
                for _ in range(200):
                    move = value(y, Num(1)) / d
                    y = y - move
                    if abs(move) < Num(10) ** (3 - Num.precision):
                        break
                out.append(y)
            before = x
        out = out[:s - 1]
        assert len(out) == s - 1
        return out + [Num(1)]

    @staticmethod
    def _weights(x):
        out = []
        for a in x:
            p = Num(1)
            for b in x:
                if b is not a:
                    p = p * (a - b) * 4
            out.append(1 / p)
        return out

    def near(self, c, start=True):
        """The factors with which the values at the points, and at 0 if start is True, give the polynomial at c."""
        x, w = (self.with_start, self.all_weights) if start else (self.c, self.weights)
        if c in x:
            return [Num(int(c == p)) for p in x]
        parts = [v / (c - p) for v, p in zip(w, x)]
        total = sum(parts, Num(0))
        return [v / total for v in parts]


def _table(s):
    key = s, Num.precision
    if key not in _TABLES:
        _TABLES[key] = _Table(s)
    return _TABLES[key]


def _mixed(factors, rows):
    return [sum([f * v for f, v in zip(factors, column)], Num(0)) for column in zip(*rows)]


# ---------------------------------------------------------------------------
# Steps
#
# z has all unknown functions and their derivatives up to the order d[j]. Some of them, as many as there are free starting values,
# are the states of a step. The rest of z follows from the equations and their derivatives, so the states obey an ordinary
# differential equation. Radau's method is good for it even if it is stiff. All numbers have many digits, but the matrices in
# Newton's method are floats, which only costs a few more rounds.
# ---------------------------------------------------------------------------

class _Point:
    """What a small change of the states does at one place: the slopes of the others and of the states' derivatives."""

    def __init__(self, solver, t, z, states):
        S = solver.structure
        rows = solver.matrix(t, z)
        self.solver, self.states = solver, states
        self.rest = [k for k in range(len(z)) if k not in states]
        self.lu = _FloatLU([[row[k] for k in self.rest] for row in rows])
        columns = [self.lu.solve([-row[k] for row in rows]) for k in states]
        self.where = {k: i for i, k in enumerate(self.rest)}
        self.answer = [list(r) for r in zip(*columns)] if states else [[] for _ in self.rest]
        self.P = []
        for k in states:
            a = S.after[k]
            self.P.append(self.answer[self.where[a]] if a in self.where else [1.0 if s == a else 0.0 for s in states])

    def sizes(self, sizes):
        """How large the others are, for deciding if a change of them matters: if the states move them a lot, they can't be better than the states allow."""
        return [max(sizes[k], sum([abs(a) * sizes[s] for a, s in zip(row, self.states)])) for k, row in zip(self.rest, self.answer)]

    def settled(self, residual):
        """The change of the others that makes the equations right, and what it does to the states' derivatives."""
        rest = self.lu.solve([-v for v in residual])
        after = self.solver.structure.after
        return rest, [rest[self.where[after[k]]] if after[k] in self.where else 0.0 for k in self.states]


class _Piece:
    def __init__(self, low, h, table, states, points):
        self.low, self.h, self.table, self.states, self.points = low, h, table, states, points
        self.high = low + h


class _Stepper:
    """The solution to one side of t0. sign is 1 or -1."""

    def __init__(self, structure, t0, z, digits, sign):
        self.structure, self.t0, self.first, self.digits, self.sign = structure.set_up(), t0, z, digits, sign
        self.table = _table(max(5, digits + 1))
        self.t, self.z, self.pieces, self.ends = t0, z, [], []
        self.largest = [abs(v) for v in z]
        self.enough, self.tolerance = 10.0 ** -(digits + 8), 10.0 ** -(digits + 3)
        self.h = None

    def matrix(self, t, z):
        S = self.structure
        rows = [[0.0] * len(z) for _ in S.levels]
        for (r, k), v in zip(S.cells, S.slopes([_float(v) for v in S.values_at(t, z)])):
            rows[r][k] = v
        return rows

    def residual(self, t, z):
        return self.structure.values(self.structure.values_at(t, z))

    def sizes(self, rows=()):
        """How large each number in z is. Tiny ones are measured by the largest."""
        top = [max([a] + [abs(r[k]) for r in rows]) for k, a in enumerate(self.largest)]
        least = max(top) * Num("1e-10") or Num(1)
        return [_float(max(v, least)) for v in top]

    def settle(self, t, z, states, rounds=60):
        """z with the same states, where the equations hold."""
        z, point, before = list(z), None, None
        sizes = self.sizes([z])
        for turn in range(rounds):
            if point is None or before > 1e-6:
                point = _Point(self, t, z, states)
            rest, _ = point.settled([_float(v) for v in self.residual(t, z)])
            off = max((abs(v) / s for v, s in zip(rest, point.sizes(sizes))), default=0.0)
            for k, v in zip(point.rest, rest):
                z[k] = z[k] + Num(v)
            if off <= self.enough:
                return z, point
            if turn > 3 and before is not None and off > before * 0.9 and off > 1e-6 or not off < 1e12:
                break
            if turn > 8 and off > before * 0.5:
                break
            before = off
        raise ArithmeticError("the equations don't settle")

    def choose(self, t, z):
        S = self.structure
        states, independent = _free_columns(self.matrix(t, z), S.top, len(z))
        if independent < len(S.levels) or S.top & set(states):
            raise ZeroDivisionError
        return states

    def step(self):
        t, z, S = self.t, self.z, self.structure
        try:
            states = self.choose(t, z)
        except (ArithmeticError, OverflowError, ValueError):
            raise self.stuck() from None
        if self.h is None:
            speeds = [_float(abs(z[S.after[k]])) / s for k, s in zip(states, [self.sizes()[k] for k in states])]
            self.h = Num(min(0.1, 0.1 / max(speeds + [0.1])))
        h, tries = self.h, 0
        while True:
            try:
                points, error = self.tried(t, z, states, h * self.sign)
            except (ArithmeticError, ValueError):
                points, error = None, None
            if points is not None and error <= self.tolerance:
                break
            tries += 1
            smaller = 0.3 if error is None else max(0.2, min(0.8, 0.85 * (self.tolerance / error) ** (1 / (self.table.s + 1))))
            h = h * Num(smaller)
            if h < Num(10) ** -(self.digits + 2) * max(abs(t), Num("0.01")) or tries > 80:
                raise self.stuck()
        piece = _Piece(t, h * self.sign, self.table, states, [z] + points)
        self.pieces.append(piece)
        self.ends.append(piece.high * self.sign)
        self.t, self.z = piece.high, points[-1]
        self.largest = [max(a, *[abs(p[k]) for p in points]) for k, a in enumerate(self.largest)]
        grow = 3.0 if not error else min(3.0, 0.85 * (self.tolerance / error) ** (1 / (self.table.s + 1)))
        self.h = h * Num(max(grow, 0.5))

    def stuck(self):
        return ArithmeticError(f"the solution can't be continued past t = {float(self.t):.10g}. It may blow up there, or the equations may stop saying how it goes on")

    def tried(self, t, z, states, h):
        """z at each point of a step, and how large the error is."""
        T, S, count = self.table, self.structure, len(states)
        times, after = [t + h * c for c in T.c], [S.after[k] for k in states]
        now = self.guess(t, z, h, times)
        A, step = [[h * v for v in row] for row in T.A], float(h)
        start, places, solver, before = [z[k] for k in states], None, None, None
        for turn in range(40):
            sizes = self.sizes(now)
            left = [[_float(v) for v in self.residual(s, p)] for s, p in zip(times, now)]
            if places is None or before > 1e-6:
                places = [_Point(self, s, p, states) for s, p in zip(times, now)]
                solver = None
            settled = [p.settled(r) for p, r in zip(places, left)]
            speeds = [[p[a] for a in after] for p in now]
            moves = []
            for row, floats, p in zip(A, T.floats, now):
                whole = _mixed(row, speeds)
                more = [step * sum([a * q[k] for a, (_, q) in zip(floats, settled)]) for k in range(count)]
                moves += [_float(s + w - p[k]) + m for s, w, k, m in zip(start, whole, states, more)]
            if count:
                if solver is None:
                    solver = _FloatLU([[(1.0 if i == j and r == q else 0.0) - step * T.floats[i][j] * places[j].P[r][q] for j in range(T.s) for q in range(count)]
                                       for i in range(T.s) for r in range(count)])
                moves = solver.solve(moves)
            off, new = 0.0, []
            for i, (p, place, (rest, _)) in enumerate(zip(now, places, settled)):
                move, p = moves[i * count:(i + 1) * count], list(p)
                for k, v in zip(states, move):
                    off = max(off, abs(v) / sizes[k])
                    p[k] = p[k] + Num(v)
                for k, v, row, size in zip(place.rest, rest, place.answer, place.sizes(sizes)):
                    v += sum([a * b for a, b in zip(row, move)])
                    off = max(off, abs(v) / size)
                    p[k] = p[k] + Num(v)
                new.append(p)
            now = new
            if off <= self.enough:
                return now, self.error(t, z, states, h, now, places[0])
            if not off < 1e6 or turn > 2 and off > before * 0.9 and off > 1e-7 or turn > 9 and off > before * 0.5:
                break
            before = off
        return None, None

    def guess(self, t, z, h, times):
        """The last polynomial goes on for a while, or a straight line."""
        after = self.structure.after
        if self.pieces:
            last = self.pieces[-1]
            if abs(h) <= 3 * abs(last.h):
                out = [_mixed(last.table.near((s - last.low) / last.h), last.points) for s in times]
                if all(abs(v) <= 3 * s for p in out for v, s in zip(p, map(Num, self.sizes()))):
                    return out
        return [[v + (s - t) * z[a] if a is not None else v for v, a in zip(z, after)] for s in times]

    def error(self, t, z, states, h, now, place):
        """How far the states' derivatives are from what the equations say, between the points. What dies out at once doesn't count much."""
        T, after = self.table, [self.structure.after[k] for k in states]
        if not states:
            return 0.0
        speeds, sizes = [[p[a] for a in after] for p in now], self.sizes(now)
        gaps = [[_float(h * (a - z[k])) for a, k in zip(_mixed(T.at_start, speeds), after)]]
        middle, _ = self.settle(t + h * T.middle, _mixed(T.at_middle, [z] + now), states)
        gaps.append([_float(h * (a - middle[k])) for a, k in zip(_mixed(T.slope_at_middle, speeds), after)])
        try:
            damped = _FloatLU([[(1.0 if i == j else 0.0) - 0.3 * float(h) * v for j, v in enumerate(row)] for i, row in enumerate(place.P)])
            gaps = [damped.solve(g) for g in gaps]
        except ZeroDivisionError:
            pass
        return max(abs(v) / sizes[k] for g in gaps for v, k in zip(g, states))

    def at(self, t):
        """(all of z at t, how large each number is around there)."""
        while self.t != t and (t - self.t) * self.sign > 0:
            if len(self.pieces) > _MOST_STEPS:
                raise ArithmeticError("this takes too many steps")
            self.step()
        p = self.pieces[bisect_left(self.ends, t * self.sign)]
        rows = p.points
        sizes = [max(abs(r[k]) for r in rows) for k in range(len(self.z))]
        sizes = [max(v, max(sizes) * Num(10) ** -self.digits) for v in sizes]
        if t == p.low:
            return rows[0], sizes
        if t == p.high:
            return rows[-1], sizes
        return self.settle(t, _mixed(p.table.near((t - p.low) / p.h), rows), p.states)[0], sizes
