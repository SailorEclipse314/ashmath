"""How equations that look at their own past are solved: polynomials on one step after the other, which know where the solution has corners."""

from bisect import bisect_left, bisect_right, insort

from ..calculus.quadrature import gauss_rule
from ..core.dual import _dual, _Dual, _times
from ..core.expressions import _arity, _CantWrite, Expr
from ..core.functions import sqrt
from ..core.matrix import _mat_mul
from ..core.num import Num
from ..core.precision import _round_to
from ..core.state import _wanted
from ..core.vector import _is_function, Vector
from ..differential_equations.ode_engines import _FastLU

__all__ = []

_POINTS = {}
_MOST_STEPS = 20000


def _listed(v):
    """What a function gave, as a list of Nums."""
    if isinstance(v, (Vector, list, tuple)):
        return [Num(c) for c in v]
    return [Num(v)]


def _biggest(rows):
    return max((abs(v) for row in rows for v in row), default=Num(0))


# ---------------------------------------------------------------------------
# Polynomials
#
# On each step the highest derivative is a polynomial through its values at n Gauss points of [-1, 1]. The state (y and the
# derivatives below the highest one) is the integral of that, so it is given by its values at the same points and at -1.
# ---------------------------------------------------------------------------

class _Points:
    """The Gauss points on [-1, 1], and what is needed to integrate and to look up polynomials that are given there."""

    def __init__(self, n):
        self.n = n
        self.x, self.w = gauss_rule("legendre", n)
        self.inside = [(-1) ** j * sqrt((1 - x * x) * w) for j, (x, w) in enumerate(zip(self.x, self.w))]
        more = [u / (x + 1) for u, x in zip(self.inside, self.x)]
        self.all_x, self.all = [Num(-1)] + self.x, [-sum(more, Num(0))] + more
        known = [self._legendre(x) for x in self.x]
        self.areas = [[w / 2 * (x + 1 + sum(((p[k + 1] - p[k - 1]) * q[k] for k in range(1, n)), Num(0))) for w, q in zip(self.w, known)]
                      for x, p in zip(self.x, known)]     # the integrals from -1 to each point

    def _legendre(self, x):
        out = [Num(1), x]
        for k in range(1, self.n):
            out.append(((2 * k + 1) * x * out[k] - k * out[k - 1]) / (k + 1))
        return out

    def near(self, c, tops=False):
        """The numbers with which the values at the points give the value at c."""
        x, u = (self.x, self.inside) if tops else (self.all_x, self.all)
        if c in x:
            return [Num(int(c == p)) for p in x]
        parts = [v / (c - p) for v, p in zip(u, x)]
        total = sum(parts, Num(0))
        return [v / total for v in parts]


def _points(n):
    key = n, Num.precision
    if key not in _POINTS:
        _POINTS[key] = _Points(n)
    return _POINTS[key]


def _mixed(near, rows):
    return [sum((p * row[k] for p, row in zip(near, rows)), Num(0)) for k in range(len(rows[0]))]


class _Piece:
    """The solution from low to high: the states at low and at the points, the highest derivatives at the points, and the state at high."""

    def __init__(self, points, low, high, states, tops, end):
        self.points, self.low, self.high, self.states, self.tops, self.end = points, low, high, states, tops, end

    def place(self, s):
        return (2 * s - self.low - self.high) / (self.high - self.low)

    def state(self, s):
        return list(self.end) if s == self.high else _mixed(self.points.near(self.place(s)), self.states)

    def top(self, s):
        return _mixed(self.points.near(self.place(s), True), self.tops)


# ---------------------------------------------------------------------------
# What was before
# ---------------------------------------------------------------------------

class _Before:
    """The solution up to t0, or after a place where it is given: a function that the user gives, or a constant."""

    def __init__(self, given, count, unknowns, corners=()):
        self.count, self.unknowns, self.corners = count, unknowns, sorted(Num(c) for c in corners)
        self.f = given if _is_function(given) else None
        self.fixed = None if self.f else _listed(given)
        self._known, self._slopes = {}, None

    def state(self, s):
        if self.f is None:
            return list(self.fixed)
        if s not in self._known:
            v = _listed(self.f(s))
            if len(v) != self.count:
                raise ValueError(f"the history gives {len(v)} numbers at {float(s):.6g}, but there must be {self.count}")
            if len(self._known) > 200000:
                self._known.clear()
            self._known[s] = v
        return list(self._known[s])

    def top(self, s):
        """The highest derivatives."""
        if self.f is None:
            return [Num(0)] * self.unknowns
        if self._slopes is None:
            from ..calculus.derivatives import derivative

            def part(k):
                def value(s):
                    v = self.f(s)
                    return v[k] if isinstance(v, (Vector, list, tuple)) else v
                return derivative(value)
            self._slopes = [part(k) for k in range(self.count - self.unknowns, self.count)]
        return [Num(d(s)) for d in self._slopes]


class _LooksAhead(ValueError):
    """The equation asks for a value that isn't known yet."""


class _Past:
    """y as f gets it: y(s), y.slope(s) and y.integral(a, b, g) for every s up to t."""

    def __init__(self, solver):
        self._solver, self._log, self._sums = solver, [], {}
        self._unknowns, self._order = solver.unknowns, solver.order

    def _given(self, values):
        return values[0] if self._unknowns == 1 else Vector(values)

    def _noted(self, s, shift):
        s = Num(s)
        if not s.is_real():
            raise ValueError("y can only be looked up at real places")
        self._log.append((s, shift))
        return s

    def state(self, s):
        """All values at s: y and its derivatives below the highest one, as a list."""
        return self._solver.look(self._noted(s, 1))

    def __call__(self, s):
        return self._given(self._solver.look(self._noted(s, self._order))[:self._unknowns])

    def slope(self, s, order=1):
        """The derivative of y at s, or a higher one."""
        if not isinstance(order, int) or not 0 <= order <= self._order:
            raise ValueError(f"y.slope has the derivatives up to the highest one of the equation, which is number {self._order}")
        s = self._noted(s, self._order - order)
        if order == self._order:
            if s == self._solver.t and s > self._solver.t0:
                raise ValueError("the highest derivative at t itself is what the equation is for, so f can't use it")
            return self._given(self._solver.look_top(s))
        return self._given(self._solver.look(s)[order * self._unknowns:(order + 1) * self._unknowns])

    def integral(self, a, b, g=None):
        """The integral of y from a to b, of g(s)*y(s), or of g(s, y(s)) if g takes two inputs. a can be -inf."""
        from ..calculus.series import _infinite
        far = _infinite(a) < 0
        if _infinite(a) > 0 or _infinite(b):
            raise ValueError("only the lower end of the integral can be infinite")
        b = self._noted(b, self._order + 1)
        a = a if far else self._noted(a, self._order + 1)
        sign = 1
        if not far and a > b:
            a, b, sign = b, a, -1
        two = g is not None and _arity(g) == 2

        def inside(s):
            y = self._solver.look(s)[:self._unknowns]
            if two:
                return _listed(g(s, self._given(y)))
            if g is None:
                return y
            c = Num(g(s))
            return [c * v for v in y]
        total = self._solver.summed(inside, a, b, far, (len(self._log), a, b))
        return self._given([sign * v for v in total]) if len(total) == self._unknowns else sign * Vector(total) if len(total) > 1 else sign * total[0]


class _Solver:
    """y^(m)(t) = f(t, y), where y is a _Past, from t0 on."""

    def __init__(self, f, t0, before, start, order, digits, fresh=False):
        self.f, self.t0, self.before, self.digits, self.order = f, t0, before, digits, order
        self.count, self.unknowns = before.count, before.unknowns
        self.work = 2 * digits + 6
        self.n = max(8, digits + 1)
        self.initial = start
        self.pieces, self.lows = [], []
        self.breaks = [(c, 0) for c in before.corners]    # (place, the lowest derivative that jumps there), in order
        self.breaks.append((t0, 0 if fresh else order))
        self.end, self.last, self.size, self.largest = t0, start, Num(1), max(map(abs, start))
        self.close = Num(10) ** -(digits + 3)
        self.past, self.stiff = _Past(self), False
        # What is looked at now: a step from self.end to self.high, and in it the place self.t
        self.t, self.here, self.high, self.trial, self.push, self.loose = t0, start, t0, None, None, False
        self._known, self._near = {}, {}

    # ----- looking things up -----

    def look(self, s):
        if s == self.t and self.here is not None:
            if self.push is None:
                return list(self.here)
            k, step = self.push
            return [v + step if i == k else v for i, v in enumerate(self.here)]
        if s <= self.t0:
            return list(self.initial) if s == self.t0 else self.before.state(s)
        if s <= self.end:
            if s not in self._known:
                if len(self._known) > 100000:
                    self._known.clear()
                self._known[s] = self._piece(s).state(s)
            return list(self._known[s])
        return _mixed(self._ahead(s, False), self.trial.states)

    def look_top(self, s):
        if s <= self.t0:
            return self.before.top(s)
        if s <= self.end:
            return self._piece(s).top(s)
        return _mixed(self._ahead(s, True), self.trial.tops)

    def _piece(self, s):
        return self.pieces[max(bisect_left(self.lows, s) - 1, 0)]

    def _ahead(self, s, tops):
        if self.trial is None or (s > self.high and not self.loose and s - self.high > self.close * max(abs(s), 1)):
            raise _LooksAhead(f"at t = {float(self.t):.6g} the equation needs y at {float(s):.6g}, which comes later")
        key = s, tops
        if key not in self._near:
            self._near[key] = self.trial.points.near(self.trial.place(s), tops)
        return self._near[key]

    def summed(self, inside, a, b, far, key):
        """The integral of inside from a to b."""
        if b > self.high and self.trial is not None and not self.loose or self.trial is None and b > self.end:
            if b - self.high > self.close * max(abs(b), 1):
                raise _LooksAhead(f"at t = {float(self.t):.6g} the equation needs y at {float(b):.6g}, which comes later")
        total, middle = None, min(b, self.end)
        if far or a < middle:
            # The part before this step is the same each time, if inside is. Two values of it tell.
            low = middle - 1 if far else a
            signs = [inside(low + (middle - low) * p) for p in (Num("0.31"), Num("0.87"))]
            sums, key = self.past._sums, (self.t, *key)
            if key in sums and sums[key][0] == signs:
                total = sums[key][1]
            else:
                total = self._summed_before(inside, a, middle, far)
                if len(sums) > 20000:
                    sums.clear()
                sums[key] = signs, total
        if b > self.end:
            more = self._rule(inside, max(a, self.end) if not far else self.end, b)
            total = more if total is None else [u + v for u, v in zip(total, more)]
        return [Num(0)] * self.unknowns if total is None else total

    def _summed_before(self, inside, a, b, far):
        parts = []
        if far:
            edge = min([b, self.t0] + self.before.corners)
            parts.append(_far_integral(inside, edge, self.digits + 4))
            a = edge
        if a < min(b, self.t0):
            end = min(b, self.t0)
            cuts = [a] + [c for c in self.before.corners if a < c < end] + [end]
            for low, high in zip(cuts, cuts[1:]):
                pieces = min(int(high - low) + 1, 200)
                parts += [self._rule(inside, low + (high - low) * k / pieces, low + (high - low) * (k + 1) / pieces) for k in range(pieces)]
            a = end
        if a < b:
            first = max(bisect_right(self.lows, a) - 1, 0)
            for p in self.pieces[first:]:
                if p.low >= b:
                    break
                parts.append(self._rule(inside, max(a, p.low), min(b, p.high)))
        return [sum(c, Num(0)) for c in zip(*parts)] if parts else None

    def _rule(self, inside, a, b):
        p = _points(self.n)
        half, out = (b - a) / 2, None
        for c, w in zip(p.x, p.w):
            v = inside(a + half * (1 + c))
            out = [w * x for x in v] if out is None else [u + w * x for u, x in zip(out, v)]
        return [half * v for v in out]

    # ----- steps -----

    def value(self, t, here):
        """What f gives at t, where the state is here."""
        self.t, self.here = t, here
        self.past._log.clear()
        out = _listed(self.f(t, self.past))
        if len(out) != self.unknowns:
            raise ValueError(f"f gives {len(out)} numbers, but there must be {self.unknowns}")
        return out

    def reach(self, t):
        old = Num.precision
        Num.precision = self.work
        try:
            while self.end < t:
                if len(self.pieces) > _MOST_STEPS:
                    raise ArithmeticError("this takes too many steps")
                self._step()
        finally:
            Num.precision = old

    def _step(self):
        low, h = self.end, self.size
        shortest = Num(10) ** -self.digits * max(self.size, abs(low), Num("1e-3"))
        self.trial = None
        self.high = low
        try:
            self.value(low, self.last)
            first = list(self.past._log)
        except (ZeroDivisionError, OverflowError):
            first = None
        corner, tries = None, 0
        while True:
            self._near.clear()
            piece = self._tried(low, h)
            if piece is not None and first is not None:
                found = self._corner(piece, first)
                if found is not None:
                    at, level = found
                    tries += 1
                    if abs(at - piece.high) > self.close * max(abs(at), 1) and tries < 40:
                        h = at - low
                        if h > shortest:
                            continue
                    corner = at, level
            rough = piece is not None and self._rough(piece)
            if piece is not None and rough <= 1:
                break
            corner, h = None, h / 2
            if h < shortest:
                self.trial = None
                raise ArithmeticError(f"the solution can't be continued past t = {float(low):.10g}. It may blow up there, or something in the equation isn't smooth")
        self.trial = None
        self.pieces.append(piece)
        self.lows.append(piece.low)
        self.end, self.last = piece.high, piece.end
        p = piece.points
        self._known.update((low + h / 2 * (1 + c), row) for c, row in zip(p.x, piece.states[1:]))
        piece.size = self._scale(piece.states)
        self.largest = max(self.largest, _biggest(piece.states))
        if corner is not None:
            if corner[1] <= self.n:
                insort(self.breaks, (piece.high, corner[1]))
            self.size = max(self.size, h)
        else:
            self.size = h * 2 if rough < Num(2) ** -(self.n + 1) else h * Num("1.4") if rough < Num(2) ** -(self.n // 2) else h

    def _scale(self, rows):
        return max(_biggest(rows), self.largest / 1000) or Num(1)

    def _tried(self, low, h):
        """The solution on a step, or None if it is too long."""
        p, u, last = _points(self.n), self.unknowns, self.last
        half, times = h / 2, [low + h / 2 * (1 + c) for c in _points(self.n).x]
        self.high = low + h
        areas = [[half * v for v in row] for row in p.areas]
        self.trial = None
        states = [list(last) for _ in times]
        tops = [[Num(0)] * u for _ in times]
        if self.pieces:                                   # the polynomial of the last step goes on for a while
            before = self.pieces[-1]
            if h <= 2 * (before.high - before.low):
                states = [_mixed(p.near(before.place(t)), before.states) for t in times]
                tops = [before.top(t) for t in times]
                if _biggest(states) > 1000 * self._scale([last]):
                    states, tops = [list(last) for _ in times], [[Num(0)] * u for _ in times]
        self.trial = _Piece(p, low, self.high, [last] + states, tops, None)
        solver, gap = None, None
        try:
            for turn in range(90):
                new_tops = [self.value(t, state) for t, state in zip(times, states)]
                slopes = [state[u:] + top for state, top in zip(states, new_tops)]
                new = [[a + b for a, b in zip(last, row)] for row in _mat_mul(areas, slopes)]
                if self.stiff:
                    if solver is None:
                        solver = self._newton(times, states, areas)
                    moved = solver.solve([a - b for v, w in zip(new, states) for a, b in zip(v, w)])
                    k = self.count
                    new = [[a + b for a, b in zip(row, moved[i * k:(i + 1) * k])] for i, row in enumerate(states)]
                size = self._scale(new)
                off = max(max(abs(a - b) for v, w in zip(new, states) for a, b in zip(v, w)),
                          max(abs(a - b) for v, w in zip(new_tops, tops) for a, b in zip(v, w)) * h)
                states, tops = new, new_tops
                self.trial.states, self.trial.tops = [last] + states, tops
                if off <= size * Num(10) ** -(self.digits + 6):
                    break
                if size > Num(10) ** 60 * (1 + self.largest):
                    raise OverflowError
                if gap is not None and turn > 2 and off > gap * Num("0.5"):
                    if self.stiff:
                        return None
                    if off > gap * 2 and turn > 6 or turn > 12:
                        self.failed = getattr(self, "failed", 0) + 1
                        if self.failed > 3 and self._is_stiff(low):
                            self.stiff = True
                        return None
                gap = off
            else:
                return None
            weights = [half * w for w in p.w]
            slopes = [state[u:] + top for state, top in zip(states, tops)]
            self.trial.end = [a + b for a, b in zip(last, _mat_mul([weights], slopes)[0])]
            return self.trial
        except (ZeroDivisionError, OverflowError):
            return None

    def _slopes(self, t, state):
        """How the derivatives of the state depend on the state at t itself."""
        plain, columns = self.value(t, state), []
        u, n = self.unknowns, self.count
        for k in range(n):
            step = Num(10) ** -(self.digits // 2 + 4) * max(abs(state[k]), self._scale([state]))
            self.push = k, step
            try:
                columns.append([(a - b) / step for a, b in zip(self.value(t, state), plain)])
            finally:
                self.push = None
        return [[Num(int(j == i + u)) for j in range(n)] for i in range(n - u)] + [[c[i] for c in columns] for i in range(u)]

    def _is_stiff(self, low):
        """Does something die out so fast that short steps are needed only because of that?"""
        rows = self._slopes(low, self.last)
        return max(sum(abs(v) for v in row) for row in rows) * self.size > 4

    def _newton(self, times, states, areas):
        """The matrix 1 - areas x J that makes the steps of Newton's method, taken apart."""
        middle, k, n = len(times) // 2, self.count, len(times)
        J = self._slopes(times[middle], states[middle])
        rows = [[(1 if (i, r) == (j, c) else 0) - areas[i][j] * J[r][c] for j in range(n) for c in range(k)] for i in range(n) for r in range(k)]
        return _FastLU(rows, self.work)

    def _rough(self, piece):
        """How well the equation holds between the points, as a part of the error that is allowed."""
        worst, h = Num(0), piece.high - piece.low
        size = self._scale(piece.states)
        try:
            for c in ("-0.93", "0.17", "0.985"):
                t = piece.low + h / 2 * (1 + Num(c))
                state = piece.state(t)
                worst = max(worst, max(abs(a - b) for a, b in zip(piece.top(t), self.value(t, state))))
        except (ZeroDivisionError, OverflowError):
            return Num(10)
        return worst * min(h, 1) / size * Num(10) ** (self.digits + 2)

    def _corner(self, piece, first):
        """(The first place in this step or at its end where the equation looks at a corner, what jumps there), or None."""
        def log_at(t):
            self.loose = True
            try:
                self.value(t, piece.state(t))
                return list(self.past._log)
            finally:
                self.loose = False
        try:
            last = log_at(piece.high)
        except (ZeroDivisionError, OverflowError):
            return None
        if len(last) != len(first):
            return None
        best = None
        for j, ((a, shift), (b, _)) in enumerate(zip(first, last)):
            if a == b:
                continue
            up = 1 if b > a else -1
            for place, level in self.breaks if up > 0 else reversed(self.breaks):
                eps = self.close * max(abs(place), 1)
                if level + shift > self.n or not (place - a) * up > eps or not (b - place) * up >= -eps:
                    continue
                t = self._crossing(piece, log_at, j, place, a, b)
                if t is not None:
                    if best is None or t < best[0] - self.close * max(abs(t), 1):
                        best = t, level + shift
                    elif abs(t - best[0]) <= self.close * max(abs(t), 1):
                        best = best[0], min(best[1], level + shift)
                break
        return best

    def _crossing(self, piece, log_at, j, place, a, b):
        """Where the j-th look goes over this place."""
        low, high, fl, fh = piece.low, piece.high, a - place, b - place
        tiny = self.close / 100 * max(abs(place), 1)
        if abs(fh) <= tiny:
            return high
        if (fl > 0) == (fh > 0):                          # it ends just before it, so go on a little
            t = high + (high - low) * fh / (fl - fh)
            return high if abs(t - high) <= self.close * max(abs(t), 1) else None
        side = 0
        for _ in range(100):
            t = (low * fh - high * fl) / (fh - fl)
            v = log_at(t)
            if j >= len(v):
                return None
            v = v[j][0] - place
            if abs(v) <= tiny or high - low <= tiny:
                return t
            if (v > 0) == (fh > 0):
                high, fh = t, v
                fl, side = (fl / 2 if side == 1 else fl), 1
            else:
                low, fl = t, v
                fh, side = (fh / 2 if side == -1 else fh), -1
        return t


def _far_integral(inside, b, digits):
    """The integral of a list of functions from -inf to b. With s = b - exp(x - exp(-x)) it is a sum that settles very quickly."""
    from ..core.functions import exp

    def total(step, shift):
        out, small = None, 0
        for sign in (1, -1):
            k, small = 0 if sign > 0 else 1, 0
            while small < 4:
                x = sign * (k * step) + shift
                e = exp(-x)
                far = exp(x - e)
                size = far * (1 + e) * step
                k += 1
                if k * step > 60:
                    break
                v = [size * c for c in inside(b - far)]
                out = v if out is None else [p + q for p, q in zip(out, v)]
                small = small + 1 if max(map(abs, v)) <= Num(10) ** -(digits + 2) * max(max(map(abs, out)), Num(10) ** -30) else 0
        return out
    step = Num(1) / 4
    now = total(step, Num(0))
    for _ in range(7):
        more = total(step, step / 2)
        new = [(a + b) / 2 for a, b in zip(now, more)]
        if max(abs(a - b) for a, b in zip(now, new)) <= Num(10) ** -(digits // 2 + 1) * max(max(map(abs, new)), Num(10) ** -30):
            return new                                    # each time the number of right digits doubles
        now, step = new, step / 2
    raise ArithmeticError("the integral over the whole past doesn't settle down. Does it get small fast enough?")


# ---------------------------------------------------------------------------
# What solutions share
# ---------------------------------------------------------------------------

class _Solution:
    """Looking up a solution that a _Solver makes."""

    _solver, _precision, _again, _more = None, 15, None, None

    def _finer(self, digits):
        """The same solution with more digits, for integral, find_root and so on, which ask for them."""
        if self._more is None or self._more._precision < digits:
            self._more = self._again(min(digits, 200))
            self._more._again = None
        return self._more

    def _span(self, t):
        t = Num(t)
        if not t.is_real():
            raise ValueError("t must be real")
        return t

    def _full(self, t):
        """The state at t with all the digits there are."""
        s = self._solver
        s.reach(t)
        old, Num.precision = Num.precision, s.work
        try:
            if t < s.t0:
                return s.before.state(t)
            return list(s.initial) if t == s.t0 else s._piece(t).state(t)
        finally:
            Num.precision = old

    def _number(self, t, k):
        """The k-th derivatives at t, as a list, with all digits."""
        s = self._solver
        if k < s.order:
            return self._full(t)[k * s.unknowns:(k + 1) * s.unknowns]
        s.reach(t)
        old, Num.precision = Num.precision, s.work + 10
        try:
            if k == s.order and t <= s.t0:
                if t < s.t0:
                    return s.before.top(t)
                s.trial = None
                return s.value(t, s.initial)
            if k == s.order:
                return s._piece(t).top(t)
            if k == s.order + 1 and t > s.t0:
                p = s._piece(t)
                h = (p.high - p.low) * Num(10) ** -(s.digits // 2)
                return [(a - b) / (2 * h) for a, b in zip(p.top(t + h), p.top(t - h))]
        finally:
            Num.precision = old
        raise ValueError("this solution doesn't have so many derivatives")

    def _any(self, t, k):
        """Values that derivative() can use."""
        if isinstance(t, Expr):
            raise _CantWrite                              # there is no formula
        more = _wanted[0]
        if more and more > self._precision and self._again is not None:
            return self._finer(more)._any(t, k)
        if isinstance(t, _Dual):
            return [_dual(t.tag, a, _times(b, t.eps)) for a, b in zip(self._any(t.val, k), self._any(t.val, k + 1))]
        t = self._span(t)
        return self._rounded(self._number(t, k), self._size(t))

    def _size(self, t):
        """Values are shown with as many digits as those of this size have. Smaller ones have an error that belongs to the larger ones before them."""
        s = self._solver
        return s._piece(t).size if t > s.t0 else Num(10) ** -300

    def _rounded(self, values, size):
        size = max([abs(v) for v in values] + [size])
        return [_round_to(v, size, self._precision) for v in values]

    def _one(self, values):
        return values[0] if self._solver.unknowns == 1 else Vector(values)

    def __call__(self, t):
        return self._one(self._any(t, 0))

    def state(self, t):
        """The list [y(t), y'(t), ...] without the highest derivative, in the order of the history."""
        s = self._solver
        t = self._span(t)
        return [v for k in range(s.order) for v in self._rounded(self._number(t, k), self._size(t))]

    def slope(self, t, order=1):
        """The derivative at t, or a higher one, up to one more than the equation has. At a corner it is the one from the left."""
        if not isinstance(order, int) or order < 0:
            raise ValueError("order must be a whole number, 0 or more")
        return self._one(self._any(t, order))

    def corners(self, t):
        """The places up to t where the solution isn't smooth, as a list of (place, which derivative jumps there). Later corners get weaker and weaker. Those
        that are too weak to matter for the digits are left out."""
        t = self._span(t)
        self._solver.reach(t)
        return [(_round_to(p, max(abs(p), Num(1)), self._precision), k) for p, k in self._solver.breaks if p <= t]

    def residual(self, t):
        """The highest derivative minus what f gives, at t. It is about 0 if the solution is right."""
        s, t = self._solver, self._span(t)
        if t <= s.t0:
            raise ValueError("the equation only holds after the start")
        s.reach(t)
        old, Num.precision = Num.precision, s.work
        try:
            s.trial, s.high = None, s.end
            left = s._piece(t).top(t)
            right = s.value(t, s._piece(t).state(t))
        finally:
            Num.precision = old
        return self._one([_round_to(a - b, max(abs(a), abs(b), Num(1)), self._precision) for a, b in zip(left, right)])


def _start_values(history, t0, start):
    """(the state at t0, does the history end somewhere else?)"""
    old = _listed(history(t0)) if _is_function(history) else _listed(history)
    if start is None:
        return old, False
    new = _listed(start)
    if len(new) != len(old):
        raise ValueError(f"start has {len(new)} numbers, but the history has {len(old)}")
    return new, new != old


def _checked_digits(precision):
    if not isinstance(precision, int) or isinstance(precision, bool) or not 1 <= precision <= 200:
        raise ValueError("precision must be a whole number from 1 to 200")
    return precision
