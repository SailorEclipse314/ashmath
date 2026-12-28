"""Rules that are repeated: x becomes f(x) again and again."""

from math import exp, isfinite, log

from ..calculus.float_code import _all_digits, _from_floats, _TROUBLE, _Unsettled, _zeros_in_box
from ..core.functions import pi, sin
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.vector import Vector
from ..linear_algebra.eigen import eigenvalues
from .base import _float_place, _Rule
from .continuous import _length, _orthogonal
from .resting_points import _place_text, FixedPoint

__all__ = ["IteratedMap", "PeriodicOrbit"]


class PeriodicOrbit:
    """Points that a map visits one after the other, and then again, as IteratedMap.cycles gives them.

    Parameters
    ----------
    points : list of Num or Vector
        The points in their order, the smallest first.
    multipliers : list of Num
        What one round does to small distances: the eigenvalues of the derivatives of all steps together.

    See Also
    --------
    IteratedMap.cycles : Finds them.

    Notes
    -----
    It attracts what is near if all multipliers are below 1 in size. Then .stable is True. If one has size 1, it is None.

    Examples
    --------
    >>> cycle, = IteratedMap.logistic("3.2").cycles(2, (0, 1))
    >>> cycle
    <stable cycle of 2: 0.513045, 0.799455>
    >>> cycle.multipliers
    [Num('0.16')]
    """

    def __init__(self, points, multipliers):
        self.points, self.multipliers = points, multipliers

    @property
    def period(self):
        """After how many steps it repeats."""
        return len(self.points)

    @property
    def stable(self):
        """Does it attract what starts close to it? None if a multiplier has size 1."""
        sizes, small = [abs(m) for m in self.multipliers], Num(10) ** -20
        if any(s > 1 + small for s in sizes):
            return False
        return None if any(s > 1 - small for s in sizes) else True

    def __repr__(self):
        kind = {True: "stable ", False: "unstable ", None: ""}[self.stable]
        shown = ", ".join(map(_place_text, self.points[:6])) + ", ..." * (self.period > 6)
        return f"<{kind}cycle of {self.period}: {shown}>"


class IteratedMap(_Rule):
    """A rule that is repeated, such as ``x -> r*x*(1 - x)``, and what it does in the long run.

    Parameters
    ----------
    f : function
        It takes one or more numbers and returns the next ones, as a list if there are several. It must be made of formulas, without if
        statements. abs is allowed.
    inverse : function, optional
        The rule that goes back. Only .stable_paths needs it.

    Raises
    ------
    ValueError
        If f returns the wrong number of things, or can't be written as formulas.

    See Also
    --------
    DynamicalSystem : The same for differential equations.
    follow_fixed_points : What changes when a number in the rule changes.
    Subshift : Such maps as sequences of letters.

    Notes
    -----
    Some well-known ones are ready: ``IteratedMap.logistic(r)``, ``.henon()``, ``.standard(k)`` and ``.circle(omega, k)``.

    Examples
    --------
    >>> f = IteratedMap(lambda x: 4*x*(1 - x))
    >>> f.fixed_points((0, 1))
    [<unstable at 0>, <unstable at 0.75>]
    >>> f.orbit("0.3", 3)
    [Num('0.3'), Num('0.84'), Num('0.5376'), Num('0.99434496')]
    >>> [len(f.cycles(n, (0, 1))) for n in range(1, 7)]
    [2, 1, 2, 3, 6, 9]
    """

    _is_map, _what, _arrow = True, "map", " -> "

    def __init__(self, f, inverse=None):
        self._read(f)
        self.inverse = inverse

    # ----- well-known ones -----

    @classmethod
    def logistic(cls, r=4):
        """The map ``x -> r*x*(1 - x)``, a simple model for animals with too little food."""
        r = Num(r)
        return cls(lambda x: r * x * (1 - x))

    @classmethod
    def henon(cls, a="1.4", b="0.3"):
        """Hénon's map ``x -> 1 - a*x**2 + y``, ``y -> b*x``."""
        a, b = Num(a), Num(b)
        return cls(lambda x, y: [1 - a * x**2 + y, b * x], (lambda x, y: [y / b, x - 1 + a * (y / b) ** 2]) if b else None)

    @classmethod
    def standard(cls, k=1):
        """Chirikov's standard map, a pendulum that is pushed at equal times: ``p -> p + k*sin(x)``, ``x -> x + p`` with the new p. The order is
        x, p, and neither is brought back to 0 to 2 pi."""
        k = Num(k)
        return cls(lambda x, p: [x + p + k * sin(x), p + k * sin(x)], lambda x, p: [x - p, p - k * sin(x - p)])

    @classmethod
    def circle(cls, omega, k=1):
        """Arnold's map of a circle, ``x -> x + omega - k*sin(2*pi*x)/(2*pi)``, where 1 is a whole turn."""
        omega, k = Num(omega), Num(k)

        def f(x):
            turn = 2 * pi()
            return x + omega - k * sin(turn * x) / turn
        return cls(f)

    # ----- orbits -----

    def orbit(self, start, count):
        """The start and this many places after it, as a list. All digits are right, also in chaos, where each step loses some: it works
        with more digits until two runs agree."""
        count, p, x0 = _whole_number(count, "count"), Num.precision, self._place(start)
        if count < 0:
            raise ValueError("count can't be negative")

        def run(digits):
            Num.precision = digits
            x, out = [v + 0 for v in x0], []
            for _ in range(count):
                x = self._numbers(x)
                if max(map(abs, x)) > Num(10) ** 1000:
                    raise ArithmeticError("the numbers grow without end")
                out.append(x)
            return out
        try:
            extra = 15
            before = run(p + extra)
            while count:
                extra = 2 * extra + count // 3
                now = run(p + extra)
                if all(abs(a - b) <= Num(10) ** -(p + 1) * max(max(map(abs, y)), Num("1e-30")) for x, y in zip(before, now) for a, b in zip(x, y)):
                    break
                if extra > 40 * p + 20 * count + 1000:
                    raise ArithmeticError("the digits don't settle")
                before = now
        finally:
            Num.precision = p
        places = [x0] + (now if count else [])
        return [self._shown_place([_round_to(v, max(map(abs, x)), p) for v in x]) for x in places]

    def points(self, start, count=2000, skip=100):
        """Places that a long orbit visits, in ordinary floats, as a list for a plot. The first ones are left out."""
        x, out, f = _float_place(self, start), [], self._fast
        for k in range(skip + count):
            x = self._next(f, x)
            if k >= skip:
                out.append(self._shown_place([_from_floats(v, 12) for v in x]))
        return out

    @staticmethod
    def _next(f, x):
        try:
            x = f(*x)
        except _TROUBLE:
            raise ArithmeticError("the map has no value at a place on the way, or the numbers grow without end") from None
        if not all(abs(v) < 1e100 for v in x):
            raise ArithmeticError("the numbers grow without end")
        return x

    def cobweb(self, start, count=30):
        """The corners of the usual picture for a map of one number: up to the curve, over to the diagonal, and so on. As a list of
        Vector."""
        if self.n != 1:
            raise ValueError("a cobweb is for maps of one number")
        orbit = self.orbit(start, count)
        out = [Vector(orbit[0], 0)]
        for a, b in zip(orbit, orbit[1:]):
            out += [Vector(a, b), Vector(b, b)]
        return out

    # ----- cycles -----

    def cycles(self, period, *ranges):
        """All cycles with exactly this many points, at least one of them in a box, as a list of PeriodicOrbit. Give a pair like (0, 1) for
        each variable.

        It starts Newton's method from many places, more for longer periods, so it can miss some if there are very many."""
        period, n, box = _whole_number(period, "period"), self.n, self._box(ranges)
        if period < 1:
            raise ValueError("period must be 1 or more")

        def around(x):
            for _ in range(period):
                x = self._fast(*x)
            return x

        def values(x):
            return [a - b for a, b in zip(around(x), x)]

        def slopes(x):
            M = [[float(i == j) for j in range(n)] for i in range(n)]
            for _ in range(period):
                s = self._fast_slopes(*x)
                M = [[sum(s[i * n + k] * M[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
                x = self._fast(*x)
            return [[M[i][j] - (i == j) for j in range(n)] for i in range(n)]

        def off(x):
            y = x
            for _ in range(period):
                y = self._numbers(y)
            return [a - b for a, b in zip(y, x)]
        sizes = [b - a for a, b in box]

        def same(x, y, eps=1e-6):
            return all(abs(a - b) < eps * s for a, b, s in zip(x, y, sizes))
        found, known, p = [], [], Num.precision
        for x in _zeros_in_box(values, slopes, box, min(600 * period, 6000)):
            if any(same(x, y) for y in known):
                continue
            orbit = [tuple(x)]
            for _ in range(period - 1):
                orbit.append(self._fast(*orbit[-1]))
            if any(same(orbit[0], orbit[k]) for k in range(1, period) if period % k == 0):
                continue                               # it repeats earlier
            try:
                exact = _all_digits(off, x, p)
            except (_Unsettled, ArithmeticError, ValueError):
                continue
            if not same([float(v) for v in exact], x, 1e-4):
                continue
            known += orbit
            found.append(self._cycle(exact, period))
        return sorted(found, key=lambda c: list(c.points[0]) if n > 1 else [c.points[0]])

    def _cycle(self, x, period):
        n, p = self.n, Num.precision
        try:
            Num.precision = 2 * p + 10
            M, places = [[Num(int(i == j)) for j in range(n)] for i in range(n)], []
            for _ in range(period):
                places.append(x)
                J = self._bends.matrix(x)
                M = [[sum((J[i][k] * M[k][j] for k in range(n)), Num(0)) for j in range(n)] for i in range(n)]
                x = self._numbers(x)
            values = eigenvalues(Matrix(M))
        finally:
            Num.precision = p
        first = min(range(period), key=lambda k: places[k])
        places = places[first:] + places[:first]
        size = max(abs(v) for x in places for v in x) or Num(1)
        top = max([abs(v) for v in values] + [Num(1)])
        return PeriodicOrbit([self._shown_place([_round_to(v, size, p) for v in x]) for x in places],
                             [_round_to(v, top, p) for v in sorted(values, key=abs, reverse=True)])

    # ----- numbers for the long run -----

    def lyapunov_exponents(self, start, count=100000, skip=1000):
        """How fast small distances grow or shrink with each step, as a list with one rate for each variable, the largest first.

        Above 0 means chaos: the distance between two orbits that start close grows like exp(rate*n). They come from a run with ordinary
        floats. Usually three or four digits are right."""
        n, x = self.n, _float_place(self, start)
        for _ in range(skip):
            x = self._next(self._fast, x)
        vectors, sums, slopes = [[float(i == j) for j in range(n)] for i in range(n)], [0.0] * n, self._fast_slopes
        for _ in range(count):
            try:
                s = slopes(*x)
            except _TROUBLE:
                raise ArithmeticError(f"the map has no slope at {_place_text(self._shown_place([_from_floats(v, 6) for v in x]))}") from None
            if n == 1:
                sums[0] += log(abs(s[0])) if s[0] else -700.0
            else:
                vectors, sizes = _orthogonal([[sum(s[i * n + k] * v[k] for k in range(n)) for i in range(n)] for v in vectors])
                sums = [a + (log(b) if b > 0 else -700.0) for a, b in zip(sums, sizes)]
            x = self._next(self._fast, x)
        return [_from_floats(s / count, 6) for s in sorted(sums, reverse=True)]

    def rotation_number(self, start=0, count=20000):
        """How far x goes in one step on average, for a map of one number like ``IteratedMap.circle``. In turns, if 1 is a whole turn.

        For quasiperiodic motion about 10 digits or more are right, because the steps in the middle count more than those at the ends."""
        if self.n != 1:
            raise ValueError("a rotation number is for maps of one number")
        x, total, weight = _float_place(self, start), 0.0, 0.0
        for _ in range(200):
            x = self._next(self._fast, x)
        for k in range(1, count):
            y = self._next(self._fast, x)
            t = k / count
            w = exp(-1 / (t * (1 - t)))
            total, weight = total + w * (y[0] - x[0]), weight + w
            whole = float(int(y[0]))                   # whole turns away, so that no digits get lost
            try:
                moved = self._fast(y[0] - whole)[0]
                x = (y[0] - whole,) if abs(moved + whole - self._fast(*y)[0]) < 1e-9 * max(1.0, abs(y[0])) else y
            except _TROUBLE:
                x = y
        return _from_floats(total / weight, 12)

    # ----- special paths of a saddle -----

    def _special_paths(self, point, length, gap, forward):
        if self.n != 2:
            raise ValueError("this is for maps of two numbers")
        f = self
        if not forward:
            if self.inverse is None:
                raise ValueError("stable_paths needs the rule that goes back: IteratedMap(f, inverse=...)")
            f = IteratedMap(self.inverse)
        if not isinstance(point, FixedPoint):
            point = self.fixed_point(*point)
        ways = [(value, v) for value, v in point.eigenvectors if (abs(value) > 1) == forward and abs(value) != 1]
        if len(ways) != 1 or ways[0][0].imag:
            raise ValueError("this needs a saddle: one eigenvalue above 1 in size and one below")
        step, center = f._fast, [float(v) for v in point.x]
        way = [float(v.real) for v in ways[0][1]]
        rate = abs(float(ways[0][0].real)) ** (1 if forward else -1)
        turned = ways[0][0].real < 0                   # it jumps from one side to the other, so two steps are one
        rate = rate * rate if turned else rate
        size, out = max(map(abs, center + [1.0])), []

        def far(s, k):
            """The place after k steps, for a start that is rate**s times as far away as the first one."""
            c = 1e-6 * size * rate ** s * sign / _length(way)
            x = [center[0] + c * way[0], center[1] + c * way[1]]
            for _ in range(k * (2 if turned else 1)):
                x = step(*x)
            return x
        for sign in (1, -1):
            line, total, k = [tuple(center)], 0.0, 0
            try:
                while total < length and k < 400 and len(line) < 200000:
                    todo = [(j / 8, far(j / 8, k)) for j in range(8, -1, -1)]     # one piece: what the map does to it is the next
                    while len(todo) > 1:
                        (s, a), (t, b) = todo[-1], todo[-2]
                        d = _length([a[0] - b[0], a[1] - b[1]])
                        if not isfinite(d):
                            raise OverflowError
                        if d > gap and t - s > 1e-13:
                            todo.insert(-1, ((s + t) / 2, far((s + t) / 2, k)))
                            continue
                        todo.pop()
                        total += d
                        if d > gap / 20:
                            line.append(tuple(b))
                        if total >= length:
                            break
                    k += 1
            except _TROUBLE:
                pass
            out.append([Vector([_from_floats(v, 10) for v in x]) for x in line])
        return out

    def unstable_paths(self, point, length=10, gap=0.02):
        """The two curves on which orbits leave a saddle of a map with two numbers, each as a list of places not further apart than gap. point
        is a FixedPoint or numbers near it."""
        return self._special_paths(point, float(length), float(gap), True)

    def stable_paths(self, point, length=10, gap=0.02):
        """The two curves on which orbits come to a saddle. The map needs its inverse."""
        return self._special_paths(point, float(length), float(gap), False)

