"""Systems of differential equations in the long run."""

from ..calculus.float_code import _float_steps, _from_floats, _outputs, _TROUBLE
from ..core.expressions import _arity, _as_expr, _diff, _evaluate, _Formula, _is_c, _K, _simplify, Expr
from ..core.float_functions import isfinite, log
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.randomness import Random
from ..core.vector import Vector
from ..linear_algebra.eigen import eigenvalues
from .base import _float_place, _Rule
from .resting_points import _place_text, FixedPoint

__all__ = ["DynamicalSystem", "LimitCycle"]


def _length(v):
    return sum(c * c for c in v) ** 0.5


def _orthogonal(vectors):
    """(unit vectors at right angles, their lengths before), by Gram and Schmidt."""
    out, sizes = [], []
    for v in vectors:
        for u in out:
            c = sum(a * b for a, b in zip(u, v))
            v = [a - c * b for a, b in zip(v, u)]
        size = _length(v)
        out.append([a / size for a in v] if size else v)
        sizes.append(size)
    return out, sizes


class LimitCycle:
    """A closed path of a system, as DynamicalSystem.limit_cycle gives it. Call it with a time.

    Parameters
    ----------
    point : Vector
        A place on it.
    period : Num
        How long one round takes.
    multipliers : list of Num
        What one round does to small distances from it (Floquet multipliers), without the 1 that belongs to the direction of the path.
    solution : ODESolution
        One round, from the point.

    See Also
    --------
    DynamicalSystem.limit_cycle : Finds it.

    Notes
    -----
    It attracts what is near if all multipliers are below 1 in size. Then .stable is True.

    Examples
    --------
    >>> cycle = DynamicalSystem(lambda x, y: [x - y - x*(x**2 + y**2), x + y - y*(x**2 + y**2)]).limit_cycle(2, 0)
    >>> cycle
    <stable limit cycle with period 6.28319>
    >>> cycle.stable, cycle.period, cycle(1) == cycle(1 + cycle.period)
    (True, 6.28318530717959, True)
    """

    def __init__(self, point, period, multipliers, solution):
        self.point, self.period, self.multipliers, self._solution = point, period, multipliers, solution
        self._n, self._digits = len(point), solution.precision - 5

    @property
    def stable(self):
        """Does it attract what starts close to it? None if a multiplier has size 1."""
        sizes = [abs(m) for m in self.multipliers]
        if any(s > 1 + Num("1e-6") for s in sizes):
            return False
        return None if any(s > 1 - Num("1e-6") for s in sizes) else True

    def __call__(self, t):
        t = Num(t) / self.period
        turns = int(t) - (t < 0 and t != int(t))
        x = list(self._solution((t - turns) * self.period))[:self._n]
        return Vector([_round_to(v, max(map(abs, x)), self._digits) for v in x])

    def points(self, count=200):
        """This many places along it. The last is the first again."""
        return [self(self.period * k / (count - 1)) for k in range(count)]

    def __repr__(self):
        kind = {True: "stable ", False: "unstable ", None: ""}[self.stable]
        return f"<{kind}limit cycle with period {self.period:.6}>"


class DynamicalSystem(_Rule):
    """A system of differential equations ``x' = f(x)``, and what it does in the long run.

    Parameters
    ----------
    f : function
        It takes the unknowns, such as x, y and z, and returns a list with the speed of each. It must be made of formulas, without the time and
        without if statements.

    Raises
    ------
    ValueError
        If f returns the wrong number of things, or can't be written as formulas.

    See Also
    --------
    IteratedMap : The same for steps instead of time.
    follow_fixed_points : What changes when a number in the equations changes.
    solve_ode : Any equations from starting values.

    Notes
    -----
    Some well-known ones are ready: ``DynamicalSystem.lorenz()``, ``.rossler()``, ``.van_der_pol()``, ``.lotka_volterra()`` and
    ``.brusselator()``.

    For an equation with the time in it, add it as another unknown whose speed is 1. For ``x'' = ...``, the speed of x is another unknown.

    Fixed points and cycles come with all their digits. What takes long runs, like Lyapunov exponents, uses ordinary floats.

    Examples
    --------
    Rabbits and foxes:

    >>> system = DynamicalSystem(lambda rabbits, foxes: [rabbits*(2 - foxes), foxes*(rabbits - 1)])
    >>> system.fixed_points((-1, 3), (-1, 3))
    [<saddle at (0, 0)>, <center at (1, 2)>]
    >>> system.is_conserved(lambda x, y: x - ln(x) + y - 2*ln(y))
    True
    """

    _what, _arrow = "system", "' = "

    def __init__(self, f):
        self._read(f)
        self._run = None

    # ----- well-known ones -----

    @classmethod
    def lorenz(cls, sigma=10, rho=28, beta=None):
        """Lorenz's system for warm air: ``x' = sigma*(y - x)``, ``y' = x*(rho - z) - y``, ``z' = x*y - beta*z``. beta is 8/3 if you leave it out."""
        sigma, rho = Num(sigma), Num(rho)
        if beta is None:
            return cls(lambda x, y, z: [sigma * (y - x), x * (rho - z) - y, x * y - 8 * z / 3])
        beta = Num(beta)
        return cls(lambda x, y, z: [sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

    @classmethod
    def rossler(cls, a="0.2", b="0.2", c="5.7"):
        """Rössler's system: ``x' = -y - z``, ``y' = x + a*y``, ``z' = b + z*(x - c)``."""
        a, b, c = Num(a), Num(b), Num(c)
        return cls(lambda x, y, z: [-y - z, x + a * y, b + z * (x - c)])

    @classmethod
    def van_der_pol(cls, mu=1):
        """Van der Pol's oscillator ``x'' = mu*(1 - x**2)*x' - x``, with v for the speed x'."""
        mu = Num(mu)
        return cls(lambda x, v: [v, mu * (1 - x**2) * v - x])

    @classmethod
    def lotka_volterra(cls, a=1, b=1, c=1, d=1):
        """Prey x and predators y: ``x' = a*x - b*x*y``, ``y' = d*x*y - c*y``."""
        a, b, c, d = Num(a), Num(b), Num(c), Num(d)
        return cls(lambda x, y: [a * x - b * x * y, d * x * y - c * y])

    @classmethod
    def brusselator(cls, a=1, b=3):
        """A chemical reaction that goes back and forth: ``x' = a + x**2*y - (b + 1)*x``, ``y' = b*x - x**2*y``."""
        a, b = Num(a), Num(b)
        return cls(lambda x, y: [a + x**2 * y - (b + 1) * x, b * x - x**2 * y])

    # ----- formulas -----

    def _formula(self, tree):
        return _Formula(_simplify(tree), self.names)

    def _tree(self, g):
        if _arity(g) not in (0, self.n):
            raise ValueError(f"the function must take the same {self.n} variables as the system")
        trees = _outputs(g, self.n)
        if trees is None or len(trees) != 1:
            raise ValueError("the function must be one formula that gives a number")
        return trees[0]

    def rate(self, g):
        """How fast g(x, y, ...) changes along the paths, as a formula: the slopes of g times the speeds."""
        tree, total = self._tree(g), _K(0)
        for k, speed in enumerate(self.trees):
            total = total + _diff(tree, {}, k) * speed
        return self._formula(total)

    def is_conserved(self, g):
        """Does g(x, y, ...) stay the same along every path? If the formula of its rate doesn't become 0, it is tried at some places."""
        rate = self.rate(g)
        if _is_c(rate.tree):
            return not rate.tree.args[0]
        rng, tree, seen = Random(1), self._tree(g), 0
        slopes = [_diff(tree, {}, k) for k in range(self.n)]
        for _ in range(200):
            x = [Num(rng.randint(-3000, 3000) if seen % 2 else rng.randint(1, 3000)) / 1000 for _ in range(self.n)]
            try:
                parts = [Num(_evaluate(s, x, {})) * v for s, v in zip(slopes, self._numbers(x))]
            except (ArithmeticError, ValueError):
                continue
            seen += 1
            if abs(sum(parts, Num(0))) > Num(10) ** (12 - Num.precision) * max(max(map(abs, parts)), Num("1e-20")):
                return False
            if seen >= 12:
                return True
        raise ValueError("g has no values at the places that were tried")

    def divergence(self):
        """How fast the paths spread, as a formula: the rate at which a small volume grows. Where it is negative, volumes shrink."""
        total = _K(0)
        for k, row in enumerate(self._bends.first):
            total = total + row[k]
        return self._formula(total)

    def backward(self):
        """The same system with the time running back."""
        trees = self.trees

        def f(*x):
            return [-_evaluate(t, x, {}) for t in trees]
        f._names = tuple(self.names)
        return DynamicalSystem(f)

    def lyapunov_function(self, *near):
        """A formula that is 0 at the stable fixed point near these numbers, above 0 around it, and falls along all paths close to it.

        It is the quadratic one, x P x, whose rate begins with -(x**2 + y**2 + ...). For the exact region where it falls, look at
        ``system.rate(V)``."""
        point = self.fixed_point(*near)
        if max(v.real for v in point.eigenvalues) >= 0:
            raise ValueError(f"this needs a stable fixed point whose eigenvalues all have negative real parts, not a {point.kind}")
        J, n = point.matrix.entries, self.n
        pairs = [(i, j) for i in range(n) for j in range(i, n)]
        place = {}
        for k, (i, j) in enumerate(pairs):
            place[i, j] = place[j, i] = k
        old = Num.precision
        try:
            Num.precision = old + 10
            rows = []
            for i, j in pairs:                         # J^T P + P J = -1
                row = [Num(0)] * len(pairs)
                for k in range(n):
                    row[place[k, j]] += J[k][i]
                    row[place[i, k]] += J[k][j]
                rows.append(row)
            P = list(solve(Matrix(rows), Vector([-1 if i == j else 0 for i, j in pairs])))
        finally:
            Num.precision = old
        x = [point.x] if n == 1 else list(point.x)
        moved = [Expr("x", k) - v if v else Expr("x", k) for k, v in enumerate(x)]
        total, size = _K(0), max(map(abs, P))
        for (i, j), v in zip(pairs, P):
            v = _round_to(v * (1 if i == j else 2), size, old)
            if v:
                total = total + _as_expr(v) * (moved[i] ** 2 if i == j else moved[i] * moved[j])
        return self._formula(total)

    # ----- paths -----

    def path(self, *start, precision=15):
        """The path from a place at time 0, as an ODESolution. Call it with a time, also a negative one."""
        from ..differential_equations.ode import solve_ode
        x, trees = self._place(start), self.trees

        def f(t, *x):
            values = [_evaluate(tree, x, {}) for tree in trees]
            return Vector(values) if self.n > 1 else values[0]
        f._names = ("t", *self.names)
        return solve_ode(f, 0, x, precision)

    def _runner(self):
        if self._run is None:
            self._run = _float_steps(self.trees)
        return self._run

    def _step_size(self, places, run=None):
        """A step that keeps the error of each step near these places below about 1e-10 of their size."""
        run, h = run or self._runner(), 0.25
        size = max([abs(v) for x in places for v in x] + [1e-3])
        for x in places:
            while h > 1e-9:
                try:
                    a, b = run(x, h, 1), run(x, h / 2, 2)
                    if max(abs(u - v) for u, v in zip(a, b)) <= 1e-9 * size * max(h, 0.01):
                        break
                except _TROUBLE:
                    pass
                h /= 2
        return h

    def _settled(self, x, skip):
        """(where a path is after the time `skip`, a step size that fits there)"""
        run, t = self._runner(), 0.0
        h = self._step_size([x])
        while t < skip:
            many = max(1, min(200, int((skip - t) / h)))
            try:
                y = run(x, h, many)
            except _TROUBLE:
                y = [float("nan")]
            if not all(map(isfinite, y)) or max(map(abs, y)) > 1e12:
                raise ArithmeticError("the path goes away to infinity")
            x, t = y, t + many * h
            h = self._step_size([x]) if t < skip / 2 else min(h, self._step_size([x]))
        places = [x]
        for _ in range(12):
            places.append(run(places[-1], h, max(1, int(skip / 40 / h)) if skip else 1))
            if not all(map(isfinite, places[-1])):
                raise ArithmeticError("the path goes away to infinity")
        return places[0], self._step_size(places)

    def points(self, *start, time=50, count=2000, skip=0):
        """Places along a path at equal times, as a list of Vector, for a plot. skip leaves out the first part, so that you only see
        where it ends up."""
        run = self._runner()
        x, h = self._settled(_float_place(self, start), float(skip))
        gap = float(time) / (count - 1)
        many = max(1, int(gap / h) + 1)
        out = [x]
        for _ in range(count - 1):
            x = run(x, gap / many, many)
            out.append(x)
        return [self._shown_place([_from_floats(v, 10) for v in x]) for x in out]

    def lyapunov_exponents(self, *start, time=1000, skip=100):
        """How fast small distances grow or shrink along a path, as a list with one rate for each unknown, the largest first.

        Above 0 means chaos: the distance between two paths that start close grows like exp(rate*t). For a path that isn't a fixed point,
        one of them is 0. They come from a run over this time, after the first part `skip`. Two or three digits are right for chaotic
        systems, and a longer time helps slowly."""
        n = self.n
        bends, trees = self._bends.first, list(self.trees)
        for k in range(n):                             # the k-th direction moves with the matrix of slopes
            for i in range(n):
                total = _K(0)
                for j in range(n):
                    total = total + bends[i][j] * Expr("x", n + k * n + j)
                trees.append(total)
        run = _float_steps(trees)
        x, h = self._settled(_float_place(self, start), float(skip))
        vectors = [[float(i == j) for j in range(n)] for i in range(n)]
        size = max(sum(map(abs, row)) for row in self._jacobian_floats(x)) or 1.0
        many = max(1, int(min(0.5, 3 / size) / h))
        sums, rounds = [0.0] * n, max(1, round(float(time) / (many * h)))
        for _ in range(rounds):
            y = run(x + [c for v in vectors for c in v], h, many)
            x, vectors = y[:n], [y[n + k * n:2 * n + k * n] for k in range(n)]
            if not all(map(isfinite, x)):
                raise ArithmeticError("the path goes away to infinity")
            vectors, sizes = _orthogonal(vectors)
            sums = [s + (log(v) if v > 0 else -700.0) for s, v in zip(sums, sizes)]
        return [_from_floats(s / (rounds * many * h), 5) for s in sorted(sums, reverse=True)]

    def _jacobian_floats(self, x):
        s = self._fast_slopes(*x)
        return [s[i * self.n:(i + 1) * self.n] for i in range(self.n)]

    # ----- slices and cycles -----

    def _coordinate(self, coordinate):
        if isinstance(coordinate, str):
            if coordinate not in self.names:
                raise ValueError(f"there is no {coordinate!r}, only {', '.join(self.names)}")
            return self.names.index(coordinate)
        if not 0 <= _whole_number(coordinate, "coordinate") < self.n:
            raise ValueError(f"coordinate must be a name or a number from 0 to {self.n - 1}")
        return int(coordinate)

    def _crossings(self, x, h, height, limit):
        """Yields (time, place) each time that height(x) goes from below 0 to 0 or more, up to a number of steps."""
        run, t, now, count = self._runner(), 0.0, height(x), 0
        while count < limit:
            places = run(x, h, 50, True)
            for k, y in enumerate(places):
                then = height(y)
                if now < 0 <= then:
                    low, high, a, b = 0.0, h, now, then        # where between? regula falsi with halving
                    for _ in range(60):
                        s = low - a * (high - low) / (b - a) if b != a else (low + high) / 2
                        z = run(x, s, 1)
                        c = height(z)
                        if abs(c) <= 1e-14 * (abs(now) + abs(then)) or high - low < 1e-15 * h:
                            break
                        if c < 0:
                            low, a, b = s, c, b / 2
                        else:
                            high, b, a = s, c, a / 2
                    yield t + k * h + s, z
                if not then == then:
                    raise ArithmeticError("the path goes away to infinity")
                x, now = y, then
            t, count = t + 50 * h, count + 50
            if max(map(abs, x)) > 1e12:
                raise ArithmeticError("the path goes away to infinity")

    def poincare_section(self, *start, coordinate=0, at=0, up=True, count=500, skip=100):
        """Where a path goes through the plane where one coordinate has the value `at`, as a list of Vector.

        coordinate is a name or its number, from 0. up=True counts only when it grows there. The time `skip` at the start is left out. A cycle gives a
        few points, a torus a closed curve, and chaos something else."""
        c, level, sign = self._coordinate(coordinate), float(Num(at)), 1 if up else -1
        x, h = self._settled(_float_place(self, start), float(skip))
        out = []
        for _, y in self._crossings(x, h, lambda x: sign * (x[c] - level), 2 * 10**7):
            out.append(self._shown_place([_from_floats(level if k == c else v, 12) for k, v in enumerate(y)]))
            if len(out) >= count:
                return out
        raise ArithmeticError(f"it went through this plane only {len(out)} times")

    def limit_cycle(self, *start, backward=False, precision=15):
        """The closed path that attracts the path from this start, as a LimitCycle.

        backward=True lets the time run back, to find cycles that push things away. It raises an ArithmeticError if the path rests, goes
        to infinity or doesn't repeat."""
        n = self.n
        if n < 2:
            raise ValueError("a cycle needs at least two unknowns")
        system = self.backward() if backward else self
        x, h = system._settled(_float_place(self, start), 20.0)
        first = system._cycle_from(x, h)
        if first is None:
            raise ArithmeticError("the path doesn't settle on a cycle. It may be chaotic, or be one of many closed paths next to each other")
        x, period = first
        return self._polished(x, period, precision)

    def _cycle_from(self, x, h):
        """(place, period) in floats, or None."""
        for longer in (1, 4, 16, 64):                  # a plane across the path, and wait until it comes back to the same place
            speed, size = self._fast(*x), max(map(abs, x))
            if _length(speed) < 1e-7 * max(size, 1e-3):
                raise ArithmeticError(f"the path comes to rest at {_place_text(Vector([_from_floats(v, 4) if abs(v) > 1e-9 else Num(0) for v in x]))}")
            start = list(x)

            def height(y):
                return sum((a - b) * s for a, b, s in zip(y, start, speed))
            seen = []                                  # it can go through the plane several times in one round
            for t, y in self._crossings(x, h, height, 40000 * longer):
                size = max(size, max(map(abs, y)))
                for back in range(1, min(len(seen), 12) + 1):
                    if max(abs(a - b) for a, b in zip(y, seen[-back][1])) < 1e-7 * size and \
                            all(max(abs(a - b) for a, b in zip(seen[-1 - k][1], seen[-1 - k - back][1])) < 1e-6 * size
                                for k in range(min(back, len(seen) - back))):
                        return y, t - seen[-back][0]
                seen.append((t, y))
                if len(seen) > 3000:
                    break
            x, h = self._settled(x, 100.0 * longer)
        return None

    def _round(self, x, period, digits):
        """(where x is after this time, the matrix of what that does to small steps, the solution)"""
        from ..differential_equations.ode import solve_ode
        n, trees, bends = self.n, self.trees, self._bends.first

        def f(t, *y):
            x, M, memo = y[:n], y[n:], {}
            J = [[_evaluate(b, x, memo) for b in row] for row in bends]
            out = [_evaluate(tree, x, memo) for tree in trees]
            for i in range(n):
                for k in range(n):
                    out.append(sum((J[i][j] * M[j * n + k] for j in range(n)), 0))
            return Vector(out)
        f._names = ("t",) + tuple(f"y{k}" for k in range(n + n * n))
        solution = solve_ode(f, 0, list(x) + [int(i == j) for i in range(n) for j in range(n)], digits)
        solution.problem.may_be_stiff = False          # high orders are quicker here than the method for stiff equations
        y = list(solution(period))
        return y[:n], [y[n + i * n:2 * n + i * n] for i in range(n)], solution

    def _polished(self, x, period, precision):
        n, old = self.n, Num.precision
        try:
            Num.precision = precision + 15
            x, period = [Num(v) for v in x], Num(period)
            across = self._numbers(x)
            size = max(map(abs, x))
            for _ in range(12):
                y, M, solution = self._round(x, period, precision + 5)
                speed = self._numbers(y)
                rows = [[M[i][j] - int(i == j) for j in range(n)] + [speed[i]] for i in range(n)] + [across + [Num(0)]]
                try:
                    step = list(solve(Matrix(rows), Vector([b - a for a, b in zip(x, y)] + [Num(0)])))
                except ZeroDivisionError:
                    raise ArithmeticError("the closed paths there aren't isolated") from None
                length = max(max(map(abs, step[:n])) / size, abs(step[n]) / period)
                if length > Num("0.1"):
                    raise ArithmeticError("it doesn't settle on a cycle")
                x, period = [a - d for a, d in zip(x, step)], period - step[n]
                if length <= Num(10) ** -(precision + 1):
                    break
            values = eigenvalues(Matrix(M))
            values.remove(min(values, key=lambda v: abs(v - 1)))
            largest = max([abs(v) for v in values] + [Num(1)])
            values = [_round_to(v, largest, precision) for v in sorted(values, key=abs, reverse=True)]
            point = Vector([_round_to(v, size, precision) for v in x])
            return LimitCycle(point, _round_to(period, period, precision), values, solution)
        finally:
            Num.precision = old

    # ----- special paths of a saddle -----

    def _special_paths(self, point, length, count, forward):
        if not isinstance(point, FixedPoint):
            point = self.fixed_point(*(point if isinstance(point, (list, tuple, Vector)) else [point]))
        ways = [(value, v) for value, v in point.eigenvectors if (value.real > 0) == forward and value.real]
        kind = "unstable" if forward else "stable"
        if len(ways) != 1 or ways[0][0].imag:
            raise ValueError(f"the {kind} paths of this point fill more than a line, or there are none. This needs exactly one real eigenvalue "
                             f"{'above' if forward else 'below'} 0")
        center = [float(v) for v in ([point.x] if self.n == 1 else point.x)]
        way = [float(v.real) for v in ways[0][1]]
        system, size, out = self if forward else self.backward(), max([abs(v) for v in center] + [1.0]), []
        run, gap = system._runner(), float(length) / count
        for sign in (1, -1):
            x = [c + sign * 1e-5 * size * w / _length(way) for c, w in zip(center, way)]
            line, far = [center, x], 0.0
            while far < length and len(line) < 3 * count:
                try:
                    speed = _length(system._fast(*x))
                    if speed < 1e-9 * size:            # it arrives at another fixed point
                        break
                    t = min(gap / speed, 1.0)
                    many = max(1, int(t / system._step_size([x])) + 1)
                    y = run(x, t / many, many)
                    if not all(map(isfinite, y)):
                        break
                except _TROUBLE:
                    break
                far += _length([a - b for a, b in zip(x, y)])
                line.append(y)
                x = y
            out.append([Vector([_from_floats(v, 10) for v in y]) for y in line])
        return out

    def unstable_paths(self, point, length=10, count=400):
        """The two paths that leave a saddle, each as a list of about count places over this length. point is a FixedPoint or numbers near
        it."""
        return self._special_paths(point, length, count, True)

    def stable_paths(self, point, length=10, count=400):
        """The two paths that end in a saddle, each as a list of places, from the saddle back. In the plane they often divide what goes to
        different places."""
        return self._special_paths(point, length, count, False)
