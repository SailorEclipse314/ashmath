"""Finite elements with time: heat, waves, and the tones of a drum."""

from bisect import bisect_right

from ..core.float_functions import hypot
from ..numerical_algebra.sparse import SparseLU, SparseMatrix
from .numbers import _out, _real

__all__ = ["FiniteElementMotion"]


class FiniteElementMotion:
    """A function of the time and the place, as FiniteElements.heat and FiniteElements.waves find it.

    See Also
    --------
    FiniteElements.heat, FiniteElements.waves : How to get one.
    FiniteElementSolution : What it is at one time.

    Notes
    -----
    ``u(t, x, y)`` is the value at a time and a place, and ``u.at(t)`` the whole function at that time. ``u.times`` are the ends of the steps, and u is smooth between them.
    ``u.error`` is how wrong the steps in time are, about, compared with the largest value.

    Examples
    --------
    >>> u = FiniteElements(TriangleMesh.rectangle(columns=4), {"left": 1}).heat(0, 5)
    >>> round(u(5, 1, 0.5), 3)
    1
    >>> u.at(0.1).highest()[0] <= 1.01
    True
    """

    _names = ("t", "x", "y")                                     # its inputs, for plots

    def __init__(self, problem, times, values, speeds, error, kind):
        self._problem, self._times, self._values, self._speeds = problem, times, values, speeds
        self.error, self._kind, self.mesh = _out(error, 2), kind, problem.mesh
        self._now = None

    def __repr__(self):
        return f"<{self._kind} on {len(self.mesh.triangles)} triangles up to t = {_out(self._times[-1], 6)}, {len(self._times) - 1} steps>"

    @property
    def times(self):
        """The times between the steps, from 0 on."""
        return [_out(t) for t in self._times]

    def _all(self, t, speed=False):
        """The values of all nodes at the time t."""
        t, times = _real(t, "t"), self._times
        if not -1e-12 * times[-1] <= t <= times[-1] * (1 + 1e-12):
            raise ValueError(f"t must be from 0 to {times[-1]:.6g}")
        k = min(max(bisect_right(times, t) - 1, 0), len(times) - 2)
        h = times[k + 1] - times[k]
        s = min(max((t - times[k]) / h, 0.0), 1.0)
        U, V, P, Q = self._values[k], self._values[k + 1], self._speeds[k], self._speeds[k + 1]
        if speed:
            a, b, c, d = 6 * s * (s - 1) / h, 6 * s * (1 - s) / h, (1 - s) * (1 - 3 * s), s * (3 * s - 2)
        else:
            a, b, c, d = (1 + 2 * s) * (1 - s)**2, s * s * (3 - 2 * s), h * s * (1 - s)**2, h * s * s * (s - 1)
        return [a * u + b * v + c * p + d * q for u, v, p, q in zip(U, V, P, Q)]

    def at(self, t):
        """The function at the time t, as a FiniteElementSolution."""
        from .finite_elements import FiniteElementSolution
        if self._now is None or self._now[0] != t:
            self._now = t, FiniteElementSolution(self._problem, self._all(t))
        return self._now[1]

    def speed(self, t):
        """du/dt at the time t, as a FiniteElementSolution."""
        from .finite_elements import FiniteElementSolution
        return FiniteElementSolution(self._problem, self._all(t, True))

    def __call__(self, t, x, y):
        return self.at(t)(x, y)

    def energy(self, t):
        """The energy of waves: the integral of (capacity (du/dt)^2 + conduct |grad u|^2 + absorb u^2)/2. Without damping, sources and moving edges it stays the same.

        >>> u = FiniteElements(TriangleMesh.rectangle(columns=6)).waves(lambda x, y: x*(1 - x)*y*(1 - y), 2)
        >>> abs(u.energy(2)/u.energy(0) - 1) < 0.001
        True
        """
        if self._kind != "waves":
            raise ValueError("only waves have this energy")
        U, V, P = self._all(t), self._all(t, True), self._problem
        if not hasattr(self, "_rows"):
            self._rows = P._mass(P._capacity), P._assembled(U)[0]
        M, K = self._rows
        return _out(sum(x * sum(v * y[j] for j, v in row.items()) for rows, y in ((M, V), (K, U)) for x, row in zip(y, rows)) / 2, 13)


def _apply(rows, x):
    return [sum([v * x[j] for j, v in row.items()]) for row in rows]


def _added(A, k, B):
    """A + k B, as rows."""
    out = []
    for r, s in zip(A, B):
        row = dict(r)
        for j, v in s.items():
            row[j] = row.get(j, 0.0) + k * v
        out.append(row)
    return out


class _Pushes:
    """The right side at each time. A source that depends on t or u is taken at the nodes and is quadratic in between."""

    def __init__(self, P):
        self.P, self.simple = P, not (P._changes or P._has_u)
        U = [0.0] * len(P._places)
        if P._has_u:                                             # the matrix without what comes from the source
            has, P._has_u = P._has_u, False
            source, P._source = P._source, lambda *x: 0.0
            try:
                self.K, self.F = P._assembled(U)
            finally:
                P._has_u, P._source = has, source
        elif P._changes:
            source, P._source = P._source, lambda *x: 0.0
            try:
                self.K, self.F = P._assembled(U)
            finally:
                P._source = source
        else:
            self.K, self.F = P._assembled(U)
        self.plain = None if self.simple else P._mass()
        self.moving = P._moving_edge
        if self.moving:                                          # without what the edge does at t = 0
            self.edge = [0.0] * len(U)
            P._edge_terms(0.0, None, self.edge)
            self.F = [a - b for a, b in zip(self.F, self.edge)]

    def at(self, t):
        """What doesn't depend on u."""
        F = self.F
        if self.moving:
            F = list(F)
            self.P._edge_terms(t, None, F)
        if not self.simple and not self.P._has_u:
            F = [a + b for a, b in zip(F, _apply(self.plain, [self.P._source(t, x, y, 0.0) for x, y in self.P._places]))]
        return F

    def with_u(self, t, U):
        return _apply(self.plain, [self.P._source(t, x, y, u) for (x, y), u in zip(self.P._places, U)])


class _TooFast(Exception):
    """The step is too long for a source that depends on u."""


def _implicit(P, pushes, solve, rows, weights, right, t, guess, goal):
    """U with rows U = right + weights*(push at t) in the free nodes, and the given values in the others."""
    known = P._known(t) if P._moving_edge else P._still
    base = [r + weights * f for r, f in zip(right, pushes.at(t))]
    if known:
        for i in P._free:
            row = rows[i]
            base[i] -= sum([v * known[j] for j, v in row.items() if j in known])
    U = guess
    for turn in range(12):
        b = base if not P._has_u else [r + weights * f for r, f in zip(base, pushes.with_u(t, U))]
        new = [0.0] * len(U)
        for i, v in known.items():
            new[i] = v
        for i, v in zip(P._free, solve([b[i] for i in P._free])):
            new[i] = v
        if not P._has_u:
            return new
        step = max(abs(a - b) for a, b in zip(U, new))
        if not step < 1e100:
            raise _TooFast
        U = new
        if step <= goal:
            return U
    raise _TooFast


# ---------------------------------------------------------------------------
# Heat: Alexander's implicit method of order 3 with three equal stages. It damps
# everything that changes fast, as heat does. The error is the difference to a
# method of order 2 with the same stages. Steps get longer or shorter by factors of
# 2, so that each matrix is taken apart only once.
# ---------------------------------------------------------------------------

_G = 0.4358665215084590
_B1, _B2 = -(6 * _G * _G - 16 * _G + 1) / 4, (6 * _G * _G - 20 * _G + 5) / 4
_C2 = (1 + _G) / 2


def _heat(P, U, time, error, most):
    pushes = _Pushes(P)
    M = P._mass(P._capacity)
    P._still = P._known(0.0)
    solvers = {}

    def solver(h):
        if h not in solvers:
            rows = _added(M, _G * h, pushes.K)
            solvers[h] = P._solver(P._inner(rows), P._coefficients.symmetric), rows
        return solvers[h]

    def rate(t, U):
        """The first du/dt, from the equation itself."""
        F = pushes.at(t)
        if P._has_u:
            F = [a + b for a, b in zip(F, pushes.with_u(t, U))]
        rest, out = [f - k for f, k in zip(F, _apply(pushes.K, U))], [0.0] * len(U)
        if P._free:
            for i, v in zip(P._free, P._solver(P._inner(M), True)([rest[i] for i in P._free])):
                out[i] = v
        return out
    times, values, speeds = [0.0], [U], [rate(0.0, U)]
    h, t, worst, k = time / 64, 0.0, 0.0, 0                      # a step is time/2**something, and k counts them
    level = 6
    while k < 2 ** level:
        if len(times) > most:
            raise ArithmeticError(f"it needs more than {most} steps, and got to t = {t:.6g}. Maybe u goes to infinity")
        h, U = time / 2 ** level, values[-1]
        t, size = k * h, max(map(abs, U))
        try:
            solve, rows = solver(h)
            stages, V = [], U
            for c, before in ((_G, ()), (_C2, (_C2 - _G,)), (1.0, (_B1, _B2))):
                base = U
                for a, K in zip(before, stages):
                    base = [u + h * a * v for u, v in zip(base, K)]
                V = _implicit(P, pushes, solve, rows, _G * h, _apply(M, base), t + c * h, V, 1e-3 * error * (size or 1.0))
                stages.append([(v - b) / (_G * h) for v, b in zip(V, base)])
            size = max(size, max(map(abs, V))) or 1.0
            # order 2 with the first two stages: weights q1 + q2 = 1 and q1*G + q2*C2 = 1/2
            q2 = (0.5 - _G) / (_C2 - _G)
            q1 = 1 - q2
            gap = [h * ((_B1 - q1) * a + (_B2 - q2) * b + _G * c) for a, b, c in zip(*stages)]
            gap = _apply(M, gap)
            wrong = max(map(abs, solve([gap[i] for i in P._free])), default=0.0) / size
        except _TooFast:
            wrong = 100 * error
        if not wrong <= error / 4:
            level, k = level + 1, 2 * k
            if level > 60:
                raise ArithmeticError(f"the steps got too short at t = {t:.6g}. Maybe u goes to infinity")
            continue
        times.append(t + h)
        values.append(V)
        speeds.append(stages[-1])
        worst, k = max(worst, wrong), k + 1
        if wrong < error / 50 and k % 2 == 0 and level > 2:
            level, k = level - 1, k // 2
    return FiniteElementMotion(P, times, values, speeds, worst, "heat")


# ---------------------------------------------------------------------------
# Waves: Newmark's method with the average of both ends, which keeps the energy. It
# has order 2. Doing everything again with half the step shows the error, and both
# together give order 4 (Richardson).
# ---------------------------------------------------------------------------

def _waves(P, U, V, time, error, damping):
    pushes = _Pushes(P)
    M, K = P._mass(P._capacity), pushes.K
    P._still = P._known(0.0)
    if P._given:
        for i, v in P._still.items():
            U[i] = v
            if not P._moving_edge:
                V[i] = 0.0
    free, inner = P._free, P._solver(P._inner(M), True)

    def edge_speed(t):
        h = 1e-4 * time
        early, late = P._known(max(t - h, 0.0)), P._known(t + h)
        return {i: (late[i] - early[i]) / (t + h - max(t - h, 0.0)) for i in late}

    def run(n):
        h = time / n
        rows = _added([{j: (1 + damping * h / 2) * v for j, v in r.items()} for r in M], h * h / 4, K)
        solve = P._solver(P._inner(rows), True)
        u, v = U, V
        F = pushes.at(0.0) if not P._has_u else [a + b for a, b in zip(pushes.at(0.0), pushes.with_u(0.0, u))]
        rest = [f - k - damping * m for f, k, m in zip(F, _apply(K, u), _apply(M, v))]
        a = [0.0] * len(u)
        for i, w in zip(free, inner([rest[i] for i in free]) if free else ()):
            a[i] = w
        us, vs = [u], [v]
        size = max(map(abs, u)) + time * max(map(abs, v)) or 1.0
        for k in range(1, n + 1):
            # u1 = u + h v + h^2/4 (a + a1),  v1 = v + h/2 (a + a1); solved for u1
            ahead = [x + h * y + h * h / 4 * z for x, y, z in zip(u, v, a)]
            half = [y + h / 2 * z for y, z in zip(v, a)]
            lost = [(1 + damping * h / 2) * x - damping * h * h / 4 * y for x, y in zip(ahead, half)]
            new = _implicit(P, pushes, solve, rows, h * h / 4, _apply(M, lost), k * h, u, 1e-4 * error * size)
            a = [4 * (x - y) / (h * h) for x, y in zip(new, ahead)]
            u, v = new, [y + h / 2 * z for y, z in zip(half, a)]
            if P._moving_edge:
                for i, w in edge_speed(k * h).items():
                    v[i] = w
            size = max(size, max(map(abs, u)))
            us.append(u)
            vs.append(v)
        return us, vs, size
    speed = max(max(P._coefficients.matrix(x, y)[::3]) / P._capacity(x, y) for x, y in P.mesh.points) ** 0.5
    n = min(max(8, int(speed * time / float(P.mesh.longest_edge()))), 4096)
    first = None
    for _ in range(12):
        try:
            now = run(n)
        except _TooFast:
            first, n = None, 2 * n
            continue
        if first is not None:
            us, vs, size = now
            wrong = max(max(map(abs, (a - b for a, b in zip(x, y)))) for x, y in zip(us[::2], first[0])) / 3 / size
            if wrong <= error:
                better = [[[a + (a - b) / 3 for a, b in zip(x, y)] for x, y in zip(new[::2], old)] for new, old in zip((us, vs), first)]
                return FiniteElementMotion(P, [time * 2 * k / n for k in range(n // 2 + 1)], *better, wrong, "waves")
        first, n = now, 2 * n
        if n * len(U) > 3e7:
            break
    raise ArithmeticError("the steps in time don't get exact enough. Allow a larger error, or a start and a push without jumps")


# ---------------------------------------------------------------------------
# Tones: some functions are solved for again and again, which makes their lowest parts
# grow. Then the best combinations of them are found (Rayleigh and Ritz).
# ---------------------------------------------------------------------------

def _vibrations(P, count):
    M, K = P._inner(P._mass(P._capacity)), P._inner(P._assembled([0.0] * len(P._places))[0])
    n = K.shape[0]
    many = min(n, count + 6 + count // 3)
    low = P._coefficients.c.constant
    if low is None:
        low = min(P._coefficients.c(x, y) for x, y in P._places)
    ratio = low / (max(P._capacity(x, y) for x, y in P._places) if low >= 0 else min(P._capacity(x, y) for x, y in P._places))
    # a bit below the lowest one, so that the matrix has an inverse
    rough = sum(K._rows[i].get(i, 0.0) for i in range(n)) / sum(M._rows[i].get(i, 0.0) for i in range(n))
    shift = ratio - 1e-4 * (rough - ratio)
    solve = SparseLU(SparseMatrix._make(_added(K._rows, -shift, M._rows), K.shape, True))._solve
    x, some = 12345, []
    for _ in range(many):
        row = []
        for _ in range(n):
            x = (1103515245 * x + 12345) % 2**31
            row.append((x >> 8) % 20001 / 10000 - 1)
        some.append(row)
    dot = lambda a, b: sum([p * q for p, q in zip(a, b)])
    last = None
    for turn in range(200):
        new = []
        for v in some:                                           # solve, and make them orthogonal
            w = solve(_apply(M._rows, v))
            for _ in range(2):
                mw = _apply(M._rows, w)
                for u in new:
                    k = dot(u, mw)
                    w = [a - k * b for a, b in zip(w, u)]
            size = dot(w, _apply(M._rows, w)) ** 0.5
            new.append([a / size for a in w])
        KV = [_apply(K._rows, v) for v in new]
        H = [[dot(u, w) for w in KV] for u in new]
        found = _symmetric([[(H[i][j] + H[j][i]) / 2 for j in range(many)] for i in range(many)])
        some = [[sum(c) for c in zip(*[[s * a for a in v] for s, v in zip(vector, new)])] for _, vector in found]
        values = [k for k, _ in found[:count]]
        if last is not None and all(abs(a - b) <= 1e-12 * (abs(a) + abs(rough) * 1e-6) for a, b in zip(values, last)):
            break
        last = values
    else:
        raise ArithmeticError("the vibrations didn't settle down")
    out = []
    for k, v in zip(values, some):
        U = [0.0] * len(P._places)
        for i, a in zip(P._free, v):
            U[i] = a
        if sum(U) < -1e-9 * sum(map(abs, U)):                    # the first one is above 0
            U = [-a for a in U]
        out.append((k, U))
    return out


def _symmetric(A):
    """(eigenvalue, eigenvector) of a small symmetric matrix, the lowest first, by turning pairs of rows (Jacobi)."""
    n = len(A)
    V = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(60):
        size = sum(A[i][i] ** 2 for i in range(n))
        if sum(A[i][j] ** 2 for i in range(n) for j in range(i)) <= 1e-32 * size:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if not A[p][q]:
                    continue
                r = (A[q][q] - A[p][p]) / (2 * A[p][q])
                t = (1 if r >= 0 else -1) / (abs(r) + hypot(r, 1.0))
                c = 1 / hypot(t, 1.0)
                s = t * c
                for row in A:
                    row[p], row[q] = c * row[p] - s * row[q], s * row[p] + c * row[q]
                A[p], A[q] = [c * a - s * b for a, b in zip(A[p], A[q])], [s * a + c * b for a, b in zip(A[p], A[q])]
                V[p], V[q] = [c * a - s * b for a, b in zip(V[p], V[q])], [s * a + c * b for a, b in zip(V[p], V[q])]
    return sorted(((A[i][i], V[i]) for i in range(n)), key=lambda pair: pair[0])
