"""Solutions as numbers: polynomials on one step after the other, or on the whole interval at once."""

from ..calculus.quadrature import gauss_rule
from ..core.functions import sqrt
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from ..differential_equations.chebyshev import _barycentric

_WORK = 32                             # digits


class _Points:
    """n Gauss points on [-1, 1], and rules for integrals of the polynomial through values there."""

    def __init__(self, n, inside):
        self.x, w = gauss_rule("legendre", n)
        self.u = [(-1) ** j * sqrt((1 - self.x[j] ** 2) * w[j]) for j in range(n)]
        self.rule = gauss_rule("legendre", inside)
        self.shares = [self.between(Num(-1), s) for s in self.x]
        self.whole = self.between(Num(-1), Num(1))
        self.areas = [self.weights(share) for share in self.shares]
        self.area = self.weights(self.whole)

    def near(self, t):
        """The numbers with which the values at the points give the value at t."""
        parts = [u / (t - x) if t != x else None for u, x in zip(self.u, self.x)]
        if None in parts:
            return [Num(int(v is None)) for v in parts]
        total = sum(parts, Num(0))
        return [v / total for v in parts]

    def between(self, a, b):
        """A rule for integrals from a to b: (point, weight, numbers for the value there)."""
        half, middle = (b - a) / 2, (a + b) / 2
        return [(middle + half * c, half * w, self.near(middle + half * c)) for c, w in zip(*self.rule)] if half else []

    def weights(self, rule):
        return [sum((w * near[j] for _, w, near in rule), Num(0)) for j in range(len(self.x))]


def _mixed(near, rows):
    """The values at one point from those at all points. rows has one list for each point."""
    return [sum((p * row[k] for p, row in zip(near, rows)), Num(0)) for k in range(len(rows[0]))]


class _Piece:
    """The solution on [low, high]: the state and the highest derivatives at the points."""

    def __init__(self, points, low, high, states, tops):
        self.points, self.low, self.high, self.states, self.tops = points, low, high, states, tops

    def at(self, t, rows):
        x = [self.low + (self.high - self.low) * (1 + c) / 2 for c in self.points.x]
        return [_barycentric(x, self.points.u, [row[k] for row in rows], t) for k in range(len(rows[0]))]


class _Numbers:
    """What both ways share: pieces that can be looked up."""

    def _piece(self, t):
        return next(p for p in self.pieces if t <= p.high)

    def state(self, t):
        self._reach(t)
        if t == self.equation.t0 and self.equation.on is None:
            return list(self.equation.initial)
        p = self._piece(t)
        return p.at(t, p.states)

    def highest(self, t):
        """The highest derivatives, from the slopes of the polynomials one below."""
        self._reach(t)
        e, p = self.equation, self._piece(t)
        old = Num.precision
        Num.precision = _WORK + 10
        try:
            h = (p.high - p.low) * Num("1e-9")
            above, below = p.at(t + h, p.states), p.at(t - h, p.states)
            return [(a - b) / (2 * h) for a, b in zip(above, below)][e.count - e.unknowns:]
        finally:
            Num.precision = old

    def cuts(self, low, high):
        self._reach(high)
        return [low] + [p.high for p in self.pieces if low < p.high < high] + [high]


class _StepByStep(_Numbers):
    """The integral goes from t0 to t. More steps are made when they are needed."""

    _shared = None

    def __init__(self, equation):
        if _StepByStep._shared is None:
            old = Num.precision
            Num.precision = _WORK + 5
            try:
                points = _Points(16, 22)
                _StepByStep._shared = points, [(points.near(c), points.between(Num(-1), c), c) for c in map(Num, ("-0.74", "0.24", "0.982"))]
            finally:
                Num.precision = old
        self.points, self.checks = self._shared
        self.equation, self.pieces = equation, []
        self.end, self.last, self.size = equation.t0, equation.initial, Num(1)
        self.past = []                                    # (s, weight, state at s) for the integrals over the steps that are done

    def _reach(self, t):
        while self.end < t or not self.pieces:
            if len(self.pieces) > 400:
                raise ArithmeticError("this takes too many steps")
            old = Num.precision
            Num.precision = _WORK
            try:
                self._step()
            finally:
                Num.precision = old

    def _before(self, t):
        """The integrals over the steps that are done."""
        e = self.equation
        return [sum((w * e.inside(k, t, s, state) for s, w, state in self.past), Num(0)) for k in range(len(e.kernels))]

    def _step(self):
        low, h = self.end, self.size
        while True:
            found = self._tried(low, h)
            if found is not None:
                break
            h = h / 2
            if h <= Num("1e-6") * max(self.size, low - self.equation.t0):
                raise ArithmeticError(f"this gets stuck at t = {float(low):.6g}. The solution may blow up there, or the kernel isn't smooth for s below t")
        states, tops, self.last = found
        self.pieces.append(_Piece(self.points, low, low + h, states, tops))
        self.past += [(low + h * (1 + c) / 2, h * w / 2, _mixed(near, states)) for c, w, near in self.points.whole]
        self.end, self.size = low + h, 2 * h if h == self.size else h

    def _tried(self, low, h):
        """The states and highest derivatives at the points of one step, and the state at its end. None if the step is too long."""
        e, p, half = self.equation, self.points, h / 2
        try:
            times = [low + half * (1 + c) for c in p.x]
            before = [self._before(t) for t in times]
            rules = [[(low + half * (1 + c), half * w, near) for c, w, near in share] for share in p.shares]
            ready = []                                    # for kernels that y is multiplied with: numbers for the values at the points
            for k, (kernel, plain) in enumerate(e.kernels):
                ready.append([p.weights([(s, w * Num(kernel(t, s)), near) for s, w, near in rule]) for t, rule in zip(times, rules)] if plain else None)
            states, gap = [list(self.last)] * len(times), None
            for _ in range(80):
                there = [[(s, w, _mixed(near, states)) for s, w, near in rule] for rule in rules] if None in ready else None
                tops = []
                for i, t in enumerate(times):
                    z = [b + (sum((a * state[0] for a, state in zip(ready[k][i], states)), Num(0)) if ready[k] is not None else
                              sum((w * e.inside(k, t, s, state) for s, w, state in there[i]), Num(0))) for k, b in enumerate(before[i])]
                    tops.append(e.slope(t, states[i], z))
                slopes = [state[e.unknowns:] + top for state, top in zip(states, tops)]
                new = [[v + half * sum((a * row[k] for a, row in zip(area, slopes)), Num(0)) for k, v in enumerate(self.last)] for area in p.areas]
                size = max(max(abs(v) for row in new for v in row), Num(1))
                off = max(abs(a - b) for v, w in zip(new, states) for a, b in zip(v, w))
                states = new
                if off <= size * Num("1e-24"):
                    break
                if gap is not None and off > gap * Num("0.6") or size > Num("1e40"):
                    return None
                gap = off
            else:
                return None
            for near, share, c in self.checks:            # does the equation hold in between too?
                t, state = low + half * (1 + c), _mixed(near, states)
                z = self._before(t)
                for s, w, row in share:
                    there = _mixed(row, states)
                    for k in range(len(z)):
                        z[k] += half * w * e.inside(k, t, low + half * (1 + s), there)
                if any(abs(a - b) > Num("1e-17") * max(size, abs(b)) for a, b in zip(_mixed(near, tops), e.slope(t, state, z))):
                    return None
            end = [v + half * sum((a * row[k] for a, row in zip(p.area, slopes)), Num(0)) for k, v in enumerate(self.last)]
            return states, tops, end
        except (ZeroDivisionError, OverflowError):
            return None


class _OnInterval(_Numbers):
    """The integral goes over the whole interval, so everything is found at once, with Newton's method."""

    def __init__(self, equation, conditions):
        self.equation, self.conditions = equation, conditions
        low, high = equation.on
        old, before = Num.precision, None
        Num.precision = _WORK + 8
        try:
            guess = None
            for n in (10, 16, 24, 34):
                piece = self._solved(_Points(n, n + 8), low, high, guess)
                spots = [low + (high - low) * Num(p) for p in ("0", "0.11", "0.47", "0.83", "1")]
                looks = [v for t in spots for v in piece.at(t, piece.states)]
                size = max(max(map(abs, looks)), Num("1e-30"))
                if before is not None and all(abs(a - b) <= size * Num("1e-15") for a, b in zip(looks, before)):
                    break
                guess, before = piece, looks
            else:
                raise ArithmeticError("this doesn't settle down. Are f and the kernel smooth, except where s = t?")
        finally:
            Num.precision = old
        self.pieces = [piece]

    def _reach(self, t):
        pass

    def _solved(self, p, low, high, guess):
        e, half, n = self.equation, (high - low) / 2, len(p.x)
        times = [low + half * (1 + c) for c in p.x]
        rules = [[(low + half * (1 + c), half * w, near) for c, w, near in p.between(Num(-1), x) + p.between(x, Num(1))] for x in p.x]
        ready = [[p.weights([(s, w * Num(kernel(t, s)), near) for s, w, near in rule]) for t, rule in zip(times, rules)] if plain else None
                 for kernel, plain in e.kernels]
        u, m = e.unknowns, e.order

        def worked_out(x):
            """From the values at low and the highest derivatives at the points: the states there and at high."""
            start, tops = x[:e.count], [x[e.count + i * u:e.count + (i + 1) * u] for i in range(n)]
            states, end = [[None] * e.count for _ in range(n)], [None] * e.count
            slopes = tops
            for d in range(m - 1, -1, -1):
                for k in range(u):
                    column = [row[k] for row in slopes]
                    for i in range(n):
                        states[i][d * u + k] = start[d * u + k] + half * sum((a * v for a, v in zip(p.areas[i], column)), Num(0))
                    end[d * u + k] = start[d * u + k] + half * sum((a * v for a, v in zip(p.area, column)), Num(0))
                slopes = [row[d * u:(d + 1) * u] for row in states]
            return start, tops, states, end

        def off(x):
            start, tops, states, end = worked_out(x)
            if self.conditions is None:
                out = [a - b for a, b in zip(start, e.initial)]
            else:
                out = [Num(v) for v in self.conditions(list(start), list(end))]
                if len(out) != e.count:
                    raise ValueError(f"there must be {e.count} conditions, not {len(out)}")
            for i, t in enumerate(times):
                z = []
                for k in range(len(e.kernels)):
                    if ready[k] is not None:
                        z.append(sum((a * state[0] for a, state in zip(ready[k][i], states)), Num(0)))
                    else:
                        z.append(sum((w * e.inside(k, t, s, _mixed(near, states)) for s, w, near in rules[i]), Num(0)))
                out += [a - b for a, b in zip(tops[i], e.slope(t, states[i], z))]
            return out

        if guess is None:
            x = list(e.initial) + [Num(0)] * (n * u)
        else:
            x = guess.at(low, guess.states) + [v for t in times for v in guess.at(t, guess.tops)]
        step = Num("1e-19")
        for tries in range(30):
            here = off(x)
            columns = []
            for j in range(len(x)):
                h = step * max(abs(x[j]), 1)
                columns.append([(a - b) / h for a, b in zip(off(x[:j] + [x[j] + h] + x[j + 1:]), here)])
            rows = [[column[i] for column in columns] for i in range(len(here))]
            try:
                change = list(solve(Matrix(rows), Vector([-v for v in here])))
                far = max(map(abs, solve(Matrix(rows), Vector([Num(1)] * len(x))))) if not tries else Num(0)
            except ZeroDivisionError:
                far = None
            if far is None or far > Num("1e14"):
                raise ZeroDivisionError("this has no solution, or many, or it needs another first guess")
            size, moved = max(max(map(abs, x)), Num(1)), max(map(abs, change))
            x = [a + b for a, b in zip(x, change)]
            if moved <= size * Num("1e-17"):
                break
        else:
            raise ArithmeticError("Newton's method doesn't settle down. There may be no solution, or initial must be a better guess")
        start, tops, states, _ = worked_out(x)
        return _Piece(p, low, high, states, tops)
