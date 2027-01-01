"""What linear equations with delays do in the long run: their rates, and the delays for which everything dies out."""

from ..calculus.roots import polyroots
from ..calculus.series import inf
from ..core import float_functions as floats
from ..core.expressions import _arity
from ..core.float_functions import pi as _pi
from ..core.functions import arg, cos, exp, sin
from ..core.matrix import det, Matrix
from ..core.num import I, Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector
from .stepping import _listed

__all__ = ["DelaySystem"]


def _square(A, n=None):
    """A number, a Matrix or a list of rows as a list of rows of Nums."""
    if isinstance(A, Matrix):
        rows = [[Num(v) for v in row] for row in A.entries]
    elif isinstance(A, (list, tuple)):
        rows = [[Num(v) for v in row] for row in A]
    else:
        rows = [[Num(A)]]
    if not rows or any(len(row) != len(rows) for row in rows) or n not in (None, len(rows)):
        raise ValueError("this needs square matrices of the same size")
    if any(not v.is_real() for row in rows for v in row):
        raise ValueError("the matrices must be real")
    return rows


def _float_det(rows):
    """The determinant of a small matrix of complex floats."""
    rows, out, n = [list(r) for r in rows], 1.0, len(rows)
    if n == 1:
        return rows[0][0]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(rows[i][k]))
        if not rows[p][k]:
            return 0j
        if p != k:
            rows[k], rows[p], out = rows[p], rows[k], -out
        out *= rows[k][k]
        for i in range(k + 1, n):
            c = rows[i][k] / rows[k][k]
            for j in range(k + 1, n):
                rows[i][j] -= c * rows[k][j]
    return out


class _OnTheEdge(Exception):
    """A rate lies on the line along which they are counted."""


class DelaySystem:
    """A linear equation with delays, x'(t) = A x(t) + B1 x(t - d1) + B2 x(t - d2) + ..., and what its solutions do in the long run.

    Parameters
    ----------
    A : number or Matrix
        What goes with x(t).
    delayed : dict
        {delay: number or Matrix} for what goes with x(t - delay).
    neutral : dict, optional
        The same for x'(t - delay), if the slope depends on earlier slopes too.

    Raises
    ------
    ValueError
        If the matrices don't fit together, or a delay isn't positive.

    See Also
    --------
    solve_dde : The solutions themselves.
    DynamicalSystem : Fixed points without delays.
    lambertw : Gives the rates if there is one unknown function and one delay.

    Notes
    -----
    exp(s*t) is a solution if s is a root of det(s - A - B1*exp(-s*d1) - ...). There are infinitely many of these rates, but only finitely many to the right of any
    line. All solutions die out if every rate has a negative real part. `DelaySystem.rates` counts them with the argument principle, by how often the determinant
    goes around 0 along the edge of a box. So none is missed, as far as floats can tell.

    For neutral equations, small changes of the delays can make a difference if the parts with x'(t - delay) are large. Here the delays are taken as exact.

    Examples
    --------
    x'(t) = -x(t - 1) goes to 0 with waves, and x'(t) = -2 x(t - 1) grows:

    >>> S = DelaySystem(0, {1: -1})
    >>> S.rates(2)
    [-0.31813150520476413531 + 1.3372357014306894089i, -0.31813150520476413531 - 1.3372357014306894089i]
    >>> S.is_stable(), DelaySystem(0, {1: -2}).is_stable()
    (True, False)
    >>> S.stable_delays()
    [(0, 1.5707963267948966192)]

    A steering wheel that reacts late, with the position and the speed as unknown functions:

    >>> wheel = DelaySystem([[0, 1], [-1, 0]], {"0.1": [[0, 0], [0, -1]]})
    >>> wheel.is_stable()
    True
    """

    def __init__(self, A, delayed, neutral=None):
        self.A = _square(A)
        self.n = n = len(self.A)

        def read(parts):
            if not isinstance(parts, dict):
                raise TypeError("give the parts with a delay as a dict, like {1: -2}")
            out = [(Num(d), _square(B, n)) for d, B in parts.items()]
            if any(not d.is_real() or d <= 0 for d, _ in out):
                raise ValueError("the delays must be positive")
            return out
        self.delayed, self.neutral = read(delayed), read(neutral or {})
        self._floats = [[float(v) for v in row] for row in self.A], *([(float(d), [[float(v) for v in row] for row in B]) for d, B in parts]
                                                                    for parts in (self.delayed, self.neutral))

    @classmethod
    def near(cls, f, delays, point):
        """The linear equation that small changes around a point follow where nothing moves. f and delays are as for solve_dde, and the delays are numbers."""
        from ..calculus.derivatives import partial
        x = _listed(point)
        delays = list(delays) if isinstance(delays, (list, tuple)) else [delays]
        n, count = len(x), _arity(f)
        if any(_is_function(d) for d in delays):
            raise ValueError("here the delays must be numbers")
        if count != 1 + n * (1 + len(delays)):
            raise ValueError(f"f must take t, {n} values at t, and as many for each delay")
        at = [Num(0)] + x * (1 + len(delays))
        here = _listed(f(*at))
        if n % len(here):
            raise ValueError("f gives a wrong number of derivatives")
        u = len(here)
        full = x[u:] + here
        if any(abs(v) > Num(10) ** -9 * (1 + max(map(abs, x))) for v in full):
            raise ValueError(f"this isn't a point where nothing moves: the derivatives there are {', '.join(f'{float(v):.3g}' for v in full)}")

        def part(first):
            """The derivatives by the n inputs from number first on."""
            rows = [[Num(0)] * n for _ in range(n)]
            for j in range(n):
                for i in range(u):
                    def one(*v, i=i):
                        out = f(*v)
                        return out[i] if isinstance(out, (Vector, list, tuple)) else out
                    rows[n - u + i][j] = Num(partial(_with_inputs(one, count), first + j)(*at))
            return rows
        A = part(1)
        for i in range(n - u):
            A[i][i + u] = Num(1)
        parts = {}
        for k, d in enumerate(map(Num, delays)):
            B = part(1 + n * (k + 1))
            if d in parts:
                B = [[a + b for a, b in zip(r, s)] for r, s in zip(parts[d], B)]
            if d:
                parts[d] = B
            else:
                A = [[a + b for a, b in zip(r, s)] for r, s in zip(A, B)]
        return cls(A, parts)

    # ----- the determinant -----

    def _fast(self, s):
        A, delayed, neutral = self._floats
        n = self.n
        rows = [[(s if i == j else 0) - A[i][j] for j in range(n)] for i in range(n)]
        for d, B in delayed:
            e = floats.complex_exp(-s * d)
            for i in range(n):
                for j in range(n):
                    rows[i][j] -= e * B[i][j]
        for d, C in neutral:
            e = s * floats.complex_exp(-s * d)
            for i in range(n):
                for j in range(n):
                    rows[i][j] -= e * C[i][j]
        return _float_det(rows)

    def characteristic(self, s):
        """det(s - A - B*exp(-s*delay) - ...), which is 0 at the rates."""
        s, n = Num(s), self.n
        rows = [[(s if i == j else Num(0)) - self.A[i][j] for j in range(n)] for i in range(n)]
        for parts, factor in ((self.delayed, Num(1)), (self.neutral, s)):
            for d, B in parts:
                e = factor * exp(-s * d)
                rows = [[a - e * b for a, b in zip(r, q)] for r, q in zip(rows, B)]
        return rows[0][0] if n == 1 else det(Matrix(rows))

    def _reach(self, x):
        """No rate with a real part of x or more is larger than this. None if there can be infinitely many."""
        def norm(rows):
            return max(sum(abs(v) for v in row) for row in rows)
        A, delayed, neutral = self._floats
        rest = 1 - sum(norm(C) * floats.complex_exp(-x * d).real for d, C in neutral)
        if rest <= 0.02:
            return None
        return (norm(A) + sum(norm(B) * floats.complex_exp(-x * d).real for d, B in delayed)) / rest

    def _turns(self, a, b):
        """How much the angle of the determinant changes along the line from a to b."""
        total, waiting = 0.0, []
        longest = max([d for d, _ in self._floats[1] + self._floats[2]] + [0.1])
        pieces = max(4, int(abs(b - a) * longest * 2) + 1)
        places = [a + (b - a) * k / pieces for k in range(pieces + 1)]
        values = [self._fast(s) for s in places]
        waiting = [(places[k], values[k], places[k + 1], values[k + 1], 0) for k in range(pieces)]
        while waiting:
            p, u, q, v, deep = waiting.pop()
            if not u or not v or deep > 40:
                raise _OnTheEdge
            m = (p + q) / 2
            w = self._fast(m)
            if not w:
                raise _OnTheEdge
            one, two = floats.phase(w / u), floats.phase(v / w)
            if abs(one) < 0.6 and abs(two) < 0.6 and 0.4 < abs(w) / abs(u) < 2.5 and 0.4 < abs(v) / abs(w) < 2.5:
                total += one + two
            else:
                waiting += [(p, u, m, w, deep + 1), (m, w, q, v, deep + 1)]
        return total

    def _count(self, left, right, low, high):
        """How many rates are in a box, with how often they count."""
        corners = [complex(left, low), complex(right, low), complex(right, high), complex(left, high)]
        turns = sum(self._turns(a, b) for a, b in zip(corners, corners[1:] + corners[:1])) / (2 * _pi)
        n = round(turns)
        if abs(turns - n) > 0.05 or n < 0:
            raise _OnTheEdge
        return n

    def _polished(self, z, times):
        """A rate with all digits, from a float close to it."""
        old = Num.precision
        try:
            Num.precision = old + 20 + 10 * (times - 1)
            z = Num(z.real, z.imag)
            step = Num(10) ** -(Num.precision // 3)
            for _ in range(12 + 40 * (times > 1)):
                f, up, down = self.characteristic(z), self.characteristic(z + step), self.characteristic(z - step)
                slope = (up - down) / (2 * step)
                if not f or not slope:
                    break
                move = times * f / slope
                z = z - move
                if abs(move) < Num(10) ** -(old + 5):
                    break
            shown = min(old, 20) if times == 1 else 10
        finally:
            Num.precision = old
        return _round_to(z, max(abs(z), Num(10) ** -5), shown)

    def _in_box(self, left, right, low, high, count):
        """The rates in a box that has this many, as (float, how often it counts)."""
        if not count:
            return []
        middle, size = complex((left + right) / 2, (low + high) / 2), max(right - left, high - low)
        if count == 1 or size < 1e-6:
            z = middle
            try:
                for _ in range(60):
                    h = 1e-6 * max(1.0, abs(z))
                    move = count * self._fast(z) / (self._fast(z + h) - self._fast(z - h)) * 2 * h
                    z -= move
                    if abs(move) < 1e-13 * max(1.0, abs(z)) or not abs(z - middle) < 100 * size:
                        break
            except ArithmeticError:                       # it went far away, so the box is still too large
                z = complex("inf")
            room = 1e-9 + (0 if count == 1 else 1e-4)
            if left - room <= z.real <= right + room and low - room <= z.imag <= high + room:
                return [(z, count)]
            if size < 1e-6:
                return [(middle, count)]
        wide = right - left >= high - low
        for part in (0.4871, 0.5377, 0.4413, 0.5912, 0.3701, 0.6533):
            try:
                if wide:
                    cut = left + (right - left) * part
                    first = self._count(left, cut, low, high)
                    boxes = [(left, cut, low, high, first), (cut, right, low, high, count - first)]
                else:
                    cut = low + (high - low) * part
                    first = self._count(left, right, low, cut)
                    boxes = [(left, right, low, cut, first), (left, right, cut, high, count - first)]
                if not 0 <= first <= count:
                    continue
                return [z for box in boxes for z in self._in_box(*box)]
            except _OnTheEdge:
                continue
        raise ArithmeticError("the rates can't be told apart here")

    def rates_above(self, x):
        """All rates with a real part above x, the largest first. One that counts twice is there twice. ValueError if there can be infinitely many."""
        x = float(Num(x))
        for shift in (0, 1.3e-7, 7.1e-7, 3.7e-6, 1.9e-5):
            far = self._reach(x - shift)
            if far is None:
                raise ValueError("a neutral equation can have infinitely many rates there")
            far = far * 1.01 + 0.0137
            if far <= x - shift:
                return []
            box = x - shift, far, -far, far * 1.0003
            try:
                found = self._in_box(*box, self._count(*box))
                break
            except _OnTheEdge:
                continue
        else:
            raise ArithmeticError("there is a rate on this line, or very close to it")
        out = []
        for z, times in found:
            if abs(z.imag) < 1e-10 * (1 + abs(z)):
                z = complex(z.real, 0.0)
            if z.imag < 0 and times == 1:
                continue                                  # it comes with the one above the axis
            v = self._polished(z, times)
            pair = [v] if v.is_real() or times > 1 else [v, v.conjugate()]
            out += pair * times
        kept = [v for v in out if v.real > Num(x)]
        return sorted(kept, key=lambda v: (-v.real, abs(v.imag), -v.imag))

    def rates(self, count=1):
        """The rates with the largest real parts, at least this many if there are so many, as numbers with 20 digits."""
        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be a whole number, 1 or more")
        x = float(max(sum(abs(v) for v in row) for row in self._floats[0])) + 0.1
        slowest = max([d for d, _ in self._floats[1] + self._floats[2]] + [0.1])
        step = 0.5 / slowest
        for _ in range(200):
            if self._reach(x) is None:
                break
            found = self.rates_above(x)
            if len(found) >= count:
                last = found[count - 1].real
                return [v for k, v in enumerate(found) if k < count or v.real == last and k == count and v == found[count - 1].conjugate()]
            x -= step
            step *= 1.2
            far = self._reach(x)
            if far is not None and far > 1e6:
                return self.rates_above(x + step)
        raise ValueError("so many rates weren't found. A neutral equation has infinitely many rates close to one line, and this gets only to the right of it")

    def is_stable(self):
        """Do all solutions go to 0? False too if some just stay, as for x' = 0."""
        if self._reach(0.0) is None:
            raise ValueError("the parts with x'(t - delay) are too large to tell")
        return not self.rates_above(0) and not self._at_axis()

    def _at_axis(self):
        try:
            far = self._reach(0.0) * 1.01 + 0.0137
            self._turns(complex(0, -far), complex(0, far * 1.0003))
            return False
        except _OnTheEdge:
            return True

    # ----- which delays -----

    def crossings(self):
        """For one delay that can be changed: the places on the imaginary axis where a rate can cross it, as a list of (w, the first delay with the rate i*w, True if
        the rate gets a positive real part with a longer delay). The same happens again after each 2*pi/w."""
        if len(self.delayed) != 1 or self.neutral:
            raise ValueError("this is for one delay, without a neutral part")
        n, A, B = self.n, self.A, self.delayed[0][1]
        if n > 4:
            raise ValueError("this works for at most 4 unknown functions")
        old = Num.precision
        try:
            Num.precision = work = 50 + 4 * n * n
            found = []
            for z in self._turning_numbers(A, B, n):
                M = Matrix([[Num(a) + z * b for a, b in zip(r, s)] for r, s in zip(A, B)])
                for v in _all_eigenvalues(M):
                    if abs(v.real) < Num(10) ** -12 * (1 + abs(v)) and v.imag > Num(10) ** -9:
                        w = v.imag
                        if any(abs(w - u[0]) < Num(10) ** -9 * w and abs(z - u[1]) < Num(10) ** -9 for u in found):
                            continue
                        found.append((w, z))
            out = []
            for w, z in sorted(found, key=lambda p: p[0]):
                turn = -arg(z)
                if abs(turn) < Num(10) ** -15:
                    turn = Num(0)
                elif turn < 0:
                    turn += 2 * Num.pi()
                first = turn / w
                away = self._moves_right(w, z, first)
                if away is None:
                    raise ArithmeticError("a rate only touches the axis here, so this can't tell what happens")
                Num.precision = work
                out.append((_round_to(w, w, 20), _round_to(first, first or Num(1), 20), away))
        finally:
            Num.precision = old
        return out

    def _turning_numbers(self, A, B, n):
        """The numbers z = exp(-i*w*delay) on the unit circle for which A + z*B can have the eigenvalue i*w. Then A + B/z has -i*w, so the sum of the two, each
        acting on its own half of a pair, is singular."""
        size, eye = n * n, [[Num(int(i == j)) for j in range(n)] for i in range(n)]

        def left(M):
            return [[M[i // n][j // n] * eye[i % n][j % n] for j in range(size)] for i in range(size)]

        def right(M):
            return [[eye[i // n][j // n] * M[i % n][j % n] for j in range(size)] for i in range(size)]
        top, middle, low = left(B), [[a + b for a, b in zip(r, s)] for r, s in zip(left(A), right(A))], right(B)
        count = 2 * size + 1
        places = [_unit(2 * Num.pi() * k / count) for k in range(count)]
        values = [det(Matrix([[z * z * a + z * b + c for a, b, c in zip(*rows)] for rows in zip(top, middle, low)])) for z in places]
        numbers = [sum((v * places[(-j * k) % count] for k, v in enumerate(values)), Num(0)).real / count for j in range(count)]
        large = max(map(abs, numbers))
        tiny = large * Num(10) ** -(Num.precision - 12)
        if not large:
            raise ArithmeticError("some rates don't depend on the delay in the usual way, so this can't tell")
        numbers = [Num(0) if abs(c) < tiny else c for c in numbers]
        while not numbers[-1]:
            numbers.pop()
        while not numbers[0]:
            numbers.pop(0)
        roots = polyroots(numbers[::-1]) if len(numbers) > 1 else []
        return [z / abs(z) for z in roots if abs(abs(z) - 1) < Num(10) ** -12]

    def _moves_right(self, w, z, delay):
        """Does the rate i*w get a positive real part if the delay gets longer? None if it can't be told."""
        A, B, n, s = self.A, self.delayed[0][1], self.n, I * w

        def h(s, d):
            e = exp(-s * d)
            return det(Matrix([[(s if i == j else 0) - A[i][j] - e * B[i][j] for j in range(n)] for i in range(n)]))
        e = Num(10) ** -12
        by_rate, by_delay = (h(s + e, delay) - h(s - e, delay)) / (2 * e), (h(s, delay + e) - h(s, delay - e)) / (2 * e)
        if abs(by_rate) < Num(10) ** -9:
            return None
        speed = (-by_delay / by_rate).real
        return None if abs(speed) < Num(10) ** -9 else speed > 0

    def stable_delays(self):
        """For one delay that can be changed: for which delays do all solutions go to 0? A list of (from, to), with inf at the end if it is so for every longer
        delay."""
        crossings = self.crossings()
        n, B = self.n, self.delayed[0][1]
        old = Num.precision
        together = Matrix([[a + b for a, b in zip(r, s)] for r, s in zip(self.A, B)])
        Num.precision = 50
        try:
            begin = _all_eigenvalues(together)
        finally:
            Num.precision = old
        if any(abs(v) < Num(10) ** -20 for v in begin):
            return []                                     # the rate 0 is there for every delay
        # Rates that are on the axis without a delay cross it at the delay 0, so the crossings tell where they go
        growing = sum(v.real > Num(10) ** -12 for v in begin)
        if not crossings:
            return [] if growing else [(Num(0), inf)]
        events = [[first, first, w, 1 if away else -1, 0] for w, first, away in crossings]     # the last number says how often it happened
        gain = sum((sign * w for _, _, w, sign, _ in events), Num(0))
        out, since = [], None if growing else Num(0)
        for _ in range(5000):
            event = min(events, key=lambda e: e[0])
            delay, first, w, sign, times = event
            before = growing
            if delay or sign > 0:
                growing += 2 * sign
            if not before and growing:
                if delay:
                    out.append((since, delay))
                since = None
            elif before and not growing:
                since = delay
            event[4] = times + 1
            event[0] = first + 2 * Num.pi() * event[4] / w
            # Later on, the number to the right of the axis is never far below gain*delay/pi
            if growing and gain * delay > 2 * Num.pi() * (len(events) + n):
                return [(_round_to(a, max(a, Num(1)), 20), _round_to(b, b, 20)) for a, b in out]
        raise ArithmeticError("this doesn't end: there seem to be always more delays for which it is stable")

    def __repr__(self):
        def shown(M):
            return str(M[0][0]) if self.n == 1 else "A" if M is self.A else "B"
        if self.n > 1:
            delays = ", ".join(str(d) for d, _ in self.delayed + self.neutral)
            return f"<{self.n} linear equations with the delay{'s' if len(self.delayed + self.neutral) > 1 else ''} {delays}>"
        parts = [f"{shown(self.A)}*x(t)"] * bool(self.A[0][0]) + [f"{shown(B)}*x(t - {d})" for d, B in self.delayed] + [f"{shown(C)}*x'(t - {d})" for d, C in self.neutral]
        return f"<x'(t) = {' + '.join(parts).replace('+ -', '- ') or '0'}>"


def _unit(angle):
    return cos(angle) + I * sin(angle)


def _all_eigenvalues(M):
    from ..linear_algebra.eigen import eigenvalues
    return [M.entries[0][0]] if M.shape == (1, 1) else [Num(v) for v in eigenvalues(M)]


def _with_inputs(f, count):
    """A function of *v as one that shows how many inputs it has."""
    names = ", ".join(f"v{k}" for k in range(count))
    return eval(f"lambda {names}: f({names})", {"f": f})
