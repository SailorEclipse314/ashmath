"""Equations that look both back and ahead: everything is found at once, with Newton's method."""

from ..core.matrix import _mat_mul, solve
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..delay_differential_equations.stepping import _biggest, _listed, _mixed, _Past, _Piece, _points

__all__ = []


class _Between:
    """y^(m)(t) = f(t, y) from t0 to t1, with y given before and after. It has what _Solution and _Past need of a solver."""

    def __init__(self, f, t0, t1, before, after, initial, order, digits):
        self.f, self.t0, self.t1, self.before, self.after, self.initial = f, t0, t1, before, after, initial
        self.order, self.count, self.unknowns, self.digits = order, before.count, before.unknowns, digits
        self.work = 2 * digits + 6
        self.close = Num(10) ** -(digits + 3)
        self.n = max(8, digits + 2)
        self.t, self.here, self.high, self.trial, self.loose = t0, None, t1, None, False
        self.past, self._near, self._given = _Past(self), {}, {}
        self.end = t1
        self._solve()

    # ----- looking things up -----

    def _piece(self, s):
        return next((p for p in self.pieces if s <= p.high), self.pieces[-1])

    def look(self, s):
        if s == self.t and self.here is not None:
            return list(self.here)
        if s <= self.t0:
            return list(self.initial) if s == self.t0 else self.before.state(s)
        if s > self.t1:
            return self.after.state(s)
        return _mixed(self._numbers(s, False), self._piece(s).states)

    def look_top(self, s):
        if s <= self.t0:
            return self.before.top(s)
        return self.after.top(s) if s > self.t1 else _mixed(self._numbers(s, True), self._piece(s).tops)

    def _numbers(self, s, tops):
        key = s, tops
        if key not in self._near:
            p = self._piece(s)
            self._near[key] = p.points.near(p.place(s), tops)
        return self._near[key]

    def summed(self, inside, a, b, far, key):
        if far:
            raise ValueError("an equation that looks both ways can't have an integral from -inf")
        cuts = [a] + sorted({c for c in [self.t0, self.t1] + self.before.corners + self.after.corners + [p.high for p in self.pieces] if a < c < b}) + [b]
        p, total = _points(self.n + 1), None
        for low, high in zip(cuts, cuts[1:]):
            half = (high - low) / 2
            for c, w in zip(p.x, p.w):
                v = [half * w * x for x in inside(low + half * (1 + c))]
                total = v if total is None else [x + y for x, y in zip(total, v)]
        return [Num(0)] * self.unknowns if total is None else total

    def value(self, t, here):
        self.t, self.here = t, here
        self.past._log.clear()
        out = _listed(self.f(t, self.past))
        if len(out) != self.unknowns:
            raise ValueError(f"f gives {len(out)} numbers, but there must be {self.unknowns}")
        return out

    def reach(self, t):
        if t > self.t1:
            raise ValueError(f"the solution ends at t = {self.t1}")

    # ----- solving -----

    def _made(self, cuts, tops):
        """The pieces that belong to these values of the highest derivatives."""
        p, u, last, out = _points(self.n), self.unknowns, list(self.initial), []
        for low, high, rows in zip(cuts, cuts[1:], tops):
            half = (high - low) / 2
            states, end = [[None] * self.count for _ in p.x], [None] * self.count
            slopes = rows
            for d in range(self.order - 1, -1, -1):
                part = [[half * v for v in row] for row in _mat_mul(p.areas, slopes)]
                whole = _mat_mul([p.w], slopes)[0]
                for k in range(u):
                    for state, row in zip(states, part):
                        state[d * u + k] = last[d * u + k] + row[k]
                    end[d * u + k] = last[d * u + k] + half * whole[k]
                slopes = [state[d * u:(d + 1) * u] for state in states]
            out.append(_Piece(p, low, high, [last] + states, rows, end))
            out[-1].size = _biggest(states) or Num(1)
            last = end
        return out

    def _corners(self, cuts, tops):
        """All places in between where the equation looks at a place where y isn't smooth."""
        known = [(self.t0, self.order), (self.t1, 0)] + [(c, 0) for c in self.before.corners + self.after.corners]
        self.pieces = self._made(cuts, tops)
        self._near.clear()
        spots = [self.t0 + (self.t1 - self.t0) * Num(k) / 40 for k in range(41)]

        def log_at(t):
            try:
                self.value(t, self.look_state(t))
                return list(self.past._log)
            except (ZeroDivisionError, OverflowError):
                return []
        logs = [log_at(t) for t in spots]
        found, waiting = dict(known), list(known)
        while waiting:
            place, level = waiting.pop(0)
            for s, t, u, v in zip(spots, spots[1:], logs, logs[1:]):
                if len(u) != len(v):
                    continue
                for j, ((a, shift), (b, _)) in enumerate(zip(u, v)):
                    if a == b or not min(a, b) <= place <= max(a, b) or level + shift > self.n:
                        continue
                    low, high, fl, fh = s, t, a - place, b - place
                    for _ in range(80):
                        m = low if not fl else high if not fh else (low * fh - high * fl) / (fh - fl)
                        w = log_at(m)
                        w = w[j][0] - place if len(w) > j else Num(0)
                        if abs(w) <= self.close / 100 or high - low <= self.close / 100:
                            break
                        if (w > 0) == (fh > 0):
                            high, fh, fl = m, w, fl * Num("0.6")
                        else:
                            low, fl, fh = m, w, fh * Num("0.6")
                    near = next((c for c in found if abs(c - m) <= self.close * max(abs(m), 1)), None)
                    if near is None or found[near] > level + shift:
                        near = m if near is None else near
                        found[near] = level + shift
                        waiting.append((near, level + shift))
                        if len(found) > 200:
                            raise ArithmeticError("there are too many places where the solution isn't smooth")
        self.breaks = sorted((c, k) for c, k in found.items() if self.t0 <= c <= self.t1)
        return [c for c, _ in self.breaks]

    def look_state(self, t):
        self.here = None
        return self.look(t)

    def _solve(self):
        p, u = _points(self.n), self.unknowns
        cuts, longest = [self.t0, self.t1], None
        tops = [[[Num(0)] * u for _ in p.x]]
        for round_ in range(12):
            new = self._corners(cuts, tops)
            if longest is not None:                       # shorter pieces, if it wasn't exact enough
                new = [a + (b - a) * k / parts for a, b in zip(new, new[1:]) for parts in [int((b - a) / longest * Num("0.9999")) + 1] for k in range(parts)] + [new[-1]]
            guess = [[self._top_at(a + (b - a) / 2 * (1 + c)) for c in p.x] for a, b in zip(new, new[1:])]
            moved = len(new) != len(cuts) or any(abs(a - b) > self.close * 10 * max(abs(a), 1) for a, b in zip(new, cuts))
            if not moved and round_:
                return
            cuts = new
            if (len(cuts) - 1) * len(p.x) * u > 600:
                raise ArithmeticError("this needs too many pieces. Ask for fewer digits, or for a shorter time")
            tops = self._newton(cuts, guess)
            rough = self._rough()
            if rough > 1:
                widest = max(b - a for a, b in zip(cuts, cuts[1:]))
                longest = widest * min(Num("0.7"), rough ** (-Num(1) / self.n))
        raise ArithmeticError("this doesn't settle down. Is everything in the equation smooth?")

    def _top_at(self, t):
        q = self._piece(t)
        return q.top(t)

    def _rough(self):
        worst = Num(0)
        size = max(q.size for q in self.pieces)
        for q in self.pieces:
            for c in ("-0.93", "0.17", "0.985"):
                t = q.low + (q.high - q.low) / 2 * (1 + Num(c))
                worst = max(worst, max(abs(a - b) for a, b in zip(q.top(t), self.value(t, q.state(t)))) / size)
        return worst * Num(10) ** (self.digits + 3)

    def _newton(self, cuts, tops):
        p, u = _points(self.n), self.unknowns
        times = [a + (b - a) / 2 * (1 + c) for a, b in zip(cuts, cuts[1:]) for c in p.x]

        def packed(rows):
            return [v for piece in rows for row in piece for v in row]

        def off(x):
            rows = [[x[(k * len(p.x) + i) * u:(k * len(p.x) + i + 1) * u] for i in range(len(p.x))] for k in range(len(cuts) - 1)]
            self.pieces = self._made(cuts, rows)
            out, places = [], [state for q in self.pieces for state in q.states[1:]]
            for t, state, row in zip(times, places, (row for piece in rows for row in piece)):
                out += [a - b for a, b in zip(row, self.value(t, state))]
            return out
        self._near.clear()
        x, matrix, before = packed(tops), None, None
        self.pieces = self._made(cuts, tops)
        for turn in range(60):
            here = off(x)
            size = max(max(map(abs, x)), max(q.size for q in self.pieces))
            if matrix is None:
                step = Num(10) ** -(self.digits + 2) * size
                columns = []
                for j in range(len(x)):
                    columns.append([(a - b) / step for a, b in zip(off(x[:j] + [x[j] + step] + x[j + 1:]), here)])
                matrix = Matrix([list(row) for row in zip(*columns)])
                try:
                    if max(map(abs, solve(matrix, Vector([Num((-1) ** (j * j // 3)) for j in range(len(x))])))) > Num(10) ** self.digits:
                        raise ZeroDivisionError
                except ZeroDivisionError:
                    raise ZeroDivisionError("this equation has no solution, or many") from None
            change = list(solve(matrix, Vector([-v for v in here])))
            much = max(map(abs, change))
            x = [a + b for a, b in zip(x, change)]
            if not much < Num(10) ** 50:
                break
            if much <= size * Num(10) ** -(self.digits + 5):
                off(x)
                n = len(p.x)
                return [[x[(k * n + i) * u:(k * n + i + 1) * u] for i in range(n)] for k in range(len(cuts) - 1)]
            if before is not None and much > before * Num("0.05"):
                matrix = None                             # the slopes have changed too much
            before = much
        raise ArithmeticError("Newton's method doesn't settle down. There may be no solution")
