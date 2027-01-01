"""Finite volumes: how much is in each cell, and what flows between them."""

from bisect import bisect_right

from ..core.float_functions import hypot, inf
from ..core.vector import Vector
from .numbers import _flat, _Given, _out, _pair, _real
from .triangles import TriangleMesh

__all__ = ["FiniteVolumeSolution"]


# ---------------------------------------------------------------------------
# In each cell the state is a plane through the average, as steep as its neighbors
# allow without a new highest or lowest value (van Leer). At each side two states meet,
# and the law says what flows. Steps in time are Heun's, with a length such that no wave
# gets further than half a cell.
# ---------------------------------------------------------------------------

class FiniteVolumeSolution:
    """What ConservationLaw.solve finds: the state at each time and place.

    See Also
    --------
    ConservationLaw.solve : How to get one.

    Notes
    -----
    ``u(t, x)``, or ``u(t, x, y)`` in the plane, is a number, or a Vector for several unknown functions. Only some times are kept, as many as ``frames`` said, and between them it goes
    evenly from one to the other. ``u.steps`` is how many steps it took.

    Examples
    --------
    >>> law = ConservationLaw(lambda u: u)                      # everything moves to the right with speed 1
    >>> u = law.solve(lambda x: 1 if 0.2 < x < 0.4 else 0, (0, 1), 0.3, cells=200)
    >>> round(u(0.3, 0.6), 3), round(u(0.3, 0.3), 3)
    (1, 0)
    >>> round(u.total(0), 10), round(u.total(0.3), 10)          # nothing gets lost
    (0.2, 0.2)
    """

    def __init__(self, law, times, frames, steps, mesh=None):
        self._law, self._times, self._frames, self.steps, self.mesh = law, times, frames, steps, mesh
        self._names = ("t", "x") if mesh is None else ("t", "x", "y")     # its inputs, for plots

    def __repr__(self):
        many = self.cells(self._times[-1])
        what = f"{many} triangles" if self.mesh is not None else f"{many} cells"
        name = self._law._name
        return f"<solution of {'a conservation law' if name == 'a conservation law' else name} on {what} up to t = {_out(self._times[-1], 6)}>"

    @property
    def times(self):
        """The times that are kept."""
        return [_out(t) for t in self._times]

    def _between(self, t):
        """[(frame, weight)] for a time."""
        t, times = _real(t, "t"), self._times
        if not -1e-12 * times[-1] <= t <= times[-1] * (1 + 1e-12):
            raise ValueError(f"t must be from 0 to {times[-1]:.6g}")
        k = min(max(bisect_right(times, t) - 1, 0), len(times) - 2)
        s = min(max((t - times[k]) / (times[k + 1] - times[k]), 0.0), 1.0)
        return [(self._frames[i], v) for i, v in ((k, 1 - s), (k + 1, s)) if v > 1e-12]

    def cells(self, t):
        """How many cells there are at the time t."""
        return len(self._between(t)[0][0][1])

    def edges(self, t):
        """The ends of the cells at the time t, for a solution on a line."""
        if self.mesh is not None:
            raise ValueError("the cells are the triangles of .mesh")
        return [_out(x) for x in max(self._between(t), key=lambda f: f[1])[0][0]]

    def __call__(self, t, *place):
        flat = self.mesh is not None
        if len(place) != 1 + flat:
            raise ValueError(f"the inputs are t{', x and y' if flat else ' and x'}")
        place, out = [_real(c, "a coordinate") for c in place], [0.0] * self._law.unknowns
        if flat:
            found = self.mesh._find(*place)
            if found is None:
                raise ValueError(f"({place[0]:.6g}, {place[1]:.6g}) is outside of the shape")
            middle = [sum(c) / 3 for c in zip(*[self.mesh.points[i] for i in self.mesh.triangles[found[0]]])]
        for (edges, states, slopes), weight in self._between(t):
            if flat:
                k = found[0]
                w = [v + p * (place[0] - middle[0]) + q * (place[1] - middle[1]) for v, (p, q) in zip(states[k], slopes[k])]
            else:
                x = place[0]
                if not edges[0] <= x <= edges[-1]:
                    raise ValueError(f"x must be from {edges[0]:.6g} to {edges[-1]:.6g}")
                k = min(bisect_right(edges, x) - 1, len(states) - 1)
                w = [v + s * (x - (edges[k] + edges[k + 1]) / 2) for v, s in zip(states[k], slopes[k])]
            out = [a + weight * b for a, b in zip(out, w)]
        return _out(out[0]) if len(out) == 1 else Vector([_out(v) for v in out])

    def part(self, k):
        """One of the unknown functions alone, such as 0 for the density of a gas. It is a function of t and x, or t, x and y, for plots."""
        if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k < self._law.unknowns:
            raise ValueError(f"k must be from 0 to {self._law.unknowns - 1}")
        one = self._law.unknowns == 1
        if self.mesh is None:
            return lambda t, x: self(t, x) if one else self(t, x)[k]
        return lambda t, x, y: self(t, x, y) if one else self(t, x, y)[k]

    def total(self, t):
        """How much there is of everything that is conserved: the integral of u, or for water [volume, momentum], and for a gas [mass, momentum, energy]."""
        out, kept = [0.0] * self._law.unknowns, self._law._kind.kept
        for (edges, states, _), weight in self._between(t):
            sizes = [b - a for a, b in zip(edges, edges[1:])] if self.mesh is None else [self.mesh._twice(s) / 2 for s in self.mesh.triangles]
            for size, w in zip(sizes, states):
                out = [a + weight * size * b for a, b in zip(out, kept(w))]
        return _out(out[0], 13) if len(out) == 1 else Vector([_out(v, 13) for v in out])


def _edge_rule(law, g, what):
    """The state outside, as a function of the state inside, the normal and the time."""
    if isinstance(g, str):
        if g == "open":
            return lambda w, nx, ny, t: w
        if g == "wall":
            if law._kind.turned is None:
                raise ValueError('"wall" is for water and gases. For your own equations, give the state at the edge')
            turned = law._kind.turned
            return lambda w, nx, ny, t: turned(w, nx, ny)
        raise ValueError(f'{what} must be "open", "wall"{", " + chr(34) + "periodic" + chr(34) if law.dimensions == 1 else ""} or a state, not {g!r}')
    f = _Given(g, ("t",), f"the state at {what}", (law.unknowns,))
    if f.constant is not None:
        fixed = law._state(f.constant, f"the state at {what}")
        return lambda w, nx, ny, t: fixed

    def rule(w, nx, ny, t):
        out = f(t)
        return [out] if isinstance(out, float) else list(out)
    return rule


def _least(a, b, c):
    """The smallest of three numbers with the same sign, or 0."""
    if a > 0 and b > 0 and c > 0:
        return min(a, b, c)
    if a < 0 and b < 0 and c < 0:
        return max(a, b, c)
    return 0.0


def _march(law, Q, rate, time, frames, most, limit, save, change=None):
    """Steps of Heun's method. rate(Q, t) is (dQ/dt, 1/(longest step), ...), and save() makes a frame from what it returns."""
    t, times, kept, steps = 0.0, [0.0], [], 0
    now = rate(Q, 0.0)
    kept.append(save(now))
    for k in range(1, frames + 1):
        goal = time * k / frames
        while t < goal:
            if steps >= most:
                raise ArithmeticError(f"it needs more than {most} steps, and got to t = {t:.6g}")
            h = min(limit / now[1] if now[1] > 0 else inf, goal - t)
            if h <= 1e-14 * time and goal - t > 1e-12 * time:
                raise ArithmeticError(f"the steps got too short at t = {t:.6g}")
            first = [[a + h * b for a, b in zip(q, r)] for q, r in zip(Q, now[0])]
            second = rate(first, t + h)[0]
            Q = [[(a + b + h * c) / 2 for a, b, c in zip(q, p, r)] for q, p, r in zip(Q, first, second)]
            t = goal if goal - t - h <= 1e-13 * time else t + h
            steps += 1
            now = rate(Q, t)
            if change is not None and steps % 2 == 0:
                new = change(Q, now)
                if new is not None:
                    Q = new
                    now = rate(Q, t)
        times.append(goal)
        kept.append(save(now))
    return times, kept, steps


# -- on a line --

def _on_line(law, start, domain, time, count, boundary, adapt, frames, most):
    a, b = _pair(domain)
    if not a < b:
        raise ValueError("the domain must be a lower and an upper end")
    rules = boundary if isinstance(boundary, dict) else {"left": boundary, "right": boundary}
    if not set(rules) <= {"left", "right"}:
        raise ValueError('the ends are "left" and "right"')
    rules = [rules.get(name, "open") for name in ("left", "right")]
    around = [isinstance(g, str) and g == "periodic" for g in rules]
    if any(around) and not all(around):
        raise ValueError('if one end is "periodic", the other one is too')
    around = all(around)
    if not around:
        ends = [_edge_rule(law, g, f"the {name} end") for g, name in zip(rules, ("left", "right"))]
    kind, n, wide = law._kind, law.unknowns, (b - a) / count
    grid = [(0, k) for k in range(count)]                       # (level, number): the cell from a + number*wide/2**level on
    left = lambda cell: a + (b - a) * cell[1] / (count << cell[0])
    size = lambda cell: wide / (1 << cell[0])

    def average(cell):
        """About the average at the start, from 4 places."""
        x, d = left(cell), size(cell)
        some = [kind.kept(start(x + d * s)) for s in (0.125, 0.375, 0.625, 0.875)]
        return [sum(v) / 4 for v in zip(*some)]

    def around_it(W, t):
        if around:
            return [W[-1]] + W + [W[0]]
        return [ends[0](W[0], -1.0, 0.0, t)] + W + [ends[1](W[-1], 1.0, 0.0, t)]

    def rate(Q, t):
        W = around_it([kind.state(q) for q in Q], t)
        d = [size(c) for c in grid]
        d = [d[-1] if around else d[0]] + d + [d[0] if around else d[-1]]
        slopes = [None] * len(W)
        for i in range(1, len(W) - 1):
            h, before, after = d[i], (d[i - 1] + d[i]) / 2, (d[i] + d[i + 1]) / 2
            row = []
            for u, v, w in zip(W[i - 1], W[i], W[i + 1]):
                p, q = v - u, w - v
                row.append(_least(1.5 * p / h, 1.5 * q / h, (p * after / before + q * before / after) / (before + after)) if p * q > 0 else 0.0)
            slopes[i] = row
        flat = [0.0] * n
        slopes[0], slopes[-1] = (slopes[-2], slopes[1]) if around else (flat, flat)
        flows, fastest = [], []
        for i in range(len(W) - 1):
            v = [w + s * d[i] / 2 for w, s in zip(W[i], slopes[i])]
            w = [w - s * d[i + 1] / 2 for w, s in zip(W[i + 1], slopes[i + 1])]
            if not around and i == 0:                            # what is outside answers to what is right at the end
                v = ends[0](w, -1.0, 0.0, t)
            elif not around and i == len(W) - 2:
                w = ends[1](v, 1.0, 0.0, t)
            f, speed = kind.between(v, w, 1.0, 0.0)
            flows.append(f)
            fastest.append(speed)
        out, need = [], 0.0
        for i in range(1, len(W) - 1):
            h = d[i]
            row = [(p - q) / h for p, q in zip(flows[i - 1], flows[i])]
            if law._source is not None:
                more = law._source(left(grid[i - 1]) + h / 2, *W[i])
                row = [r + m for r, m in zip(row, _flat([more]))]
            out.append(row)
            need = max(need, fastest[i - 1] / h, fastest[i] / h)
        return out, need, W, slopes[1:-1]

    def save(now):
        return [left(c) for c in grid] + [b], now[2][1:-1], now[3]

    def change(Q, now, fresh=False):
        """Cut cells where the state isn't a straight line, and join those where it is. The new averages, or None."""
        nonlocal grid
        W = now[2]
        spread = [max(v) - min(v) for v in zip(*W[1:-1])]
        spread = [s if s > 1e-9 * (max(map(abs, v)) + 1e-300) else inf for s, v in zip(spread, zip(*W[1:-1]))]
        rough = []
        for i in range(1, len(W) - 1):
            rough.append(max(abs(u - 2 * v + w) / s for u, v, w, s in zip(W[i - 1], W[i], W[i + 1], spread)))
        m = len(grid)
        near = lambda i: [(j % m if around else j) for j in (i - 1, i + 1) if around or 0 <= j < m]
        cut = set()
        for i, r in enumerate(rough):
            if r > 0.01:
                cut.add(i)
                for j in near(i):
                    cut.add(j)
                    cut.update(near(j))
        close = set(cut)
        cut = {i for i in cut if grid[i][0] < adapt}
        waiting = list(cut)
        while waiting:                                           # neighbors differ by at most one level
            i = waiting.pop()
            for j in near(i):
                if j not in cut and grid[j][0] < grid[i][0]:
                    cut.add(j)
                    waiting.append(j)
        new_grid, new, i, changed = [], [], 0, False
        level = lambda i: grid[i][0] + (i in cut)
        while i < m:
            (l, k), q = grid[i], Q[i]
            if i in cut:
                changed = True
                before, after = [Q[j] for j in ((i - 1) % m if around else max(i - 1, 0), (i + 1) % m if around else min(i + 1, m - 1))]
                step = [_least(v - u, w - v, w - u) / 4 for u, v, w in zip(before, q, after)]
                pair = [[v - s for v, s in zip(q, step)], [v + s for v, s in zip(q, step)]]
                try:                                             # a gas has to stay possible
                    for p in pair:
                        kind.state(p)
                except ArithmeticError:
                    pair = [q, q]
                new_grid += [(l + 1, 2 * k), (l + 1, 2 * k + 1)]
                new += pair
            elif not fresh and l and k % 2 == 0 and i + 1 < m and grid[i + 1] == (l, k + 1) and i + 1 not in cut and i not in close and i + 1 not in close and \
                    max(rough[i], rough[i + 1]) < 0.002 and all(level(j) <= l for j in near(i) + near(i + 1)):
                changed = True
                new_grid.append((l - 1, k // 2))
                new.append([(u + v) / 2 for u, v in zip(q, Q[i + 1])])
                i += 1
            else:
                new_grid.append((l, k))
                new.append(q)
            i += 1
        if not changed:
            return None
        grid = new_grid
        return [average(c) for c in grid] if fresh else new
    Q = [average(c) for c in grid]
    for _ in range(adapt):
        new = change(Q, rate(Q, 0.0), True)
        if new is None:
            break
        Q = new
    return FiniteVolumeSolution(law, *_march(law, Q, rate, time, frames, most, 0.45, save, change if adapt else None))


# -- on triangles --

def _on_triangles(law, start, mesh, time, boundary, frames, most):
    if not isinstance(mesh, TriangleMesh):
        mesh = TriangleMesh.of(mesh)
    if not isinstance(boundary, dict):
        boundary = {"all": boundary}
    rules = {}
    for name, g in boundary.items():
        mesh._named(name)
        rules[name] = _edge_rule(law, g, f"the edge {name!r}")
    kind, n = law._kind, law.unknowns
    points, triangles, across = mesh.points, mesh.triangles, mesh._across
    areas = [mesh._twice(t) / 2 for t in triangles]
    middles = [tuple(sum(points[i][j] for i in t) / 3 for j in (0, 1)) for t in triangles]
    sides, touching = [], [[] for _ in triangles]               # (left, right or the rule outside, normal, length, the way from both middles)
    for (p, q), k in across.items():
        other = across.get((q, p))
        if other is not None and other < k:
            continue
        (x, y), (u, v) = points[p], points[q]
        long = hypot(u - x, v - y)
        nx, ny, mx, my = (v - y) / long, (x - u) / long, (x + u) / 2, (y + v) / 2
        rule = None
        if other is None:
            names = (*mesh._pieces[mesh._sides[p, q][0]].names, "all")
            rule = next((rules[name] for name in names if name in rules), None) or _edge_rule(law, "open", "")
        number = len(sides)
        here = mx - middles[k][0], my - middles[k][1]
        there = (mx - middles[other][0], my - middles[other][1]) if other is not None else None
        sides.append((k, other, rule, nx, ny, long, here, there))
        touching[k].append((number, other, here))
        if other is not None:
            touching[other].append((number, k, there))
    # the plane that fits best through the neighbors: weights for each
    fits = []
    for k, near in enumerate(touching):
        ways = []
        for number, other, way in near:
            if other is not None:
                ways.append((middles[other][0] - middles[k][0], middles[other][1] - middles[k][1]))
            else:                                               # as if there were the same triangle beyond the edge
                nx, ny = sides[number][3:5]
                far = 2 * (way[0] * nx + way[1] * ny)
                ways.append((far * nx, far * ny))
        a, b, c = sum(p * p for p, _ in ways), sum(p * q for p, q in ways), sum(q * q for _, q in ways)
        det = a * c - b * b
        fits.append([((c * p - b * q) / det, (a * q - b * p) / det) for p, q in ways])

    def average(k):
        """About the average at the start, from the middles of the 4 parts."""
        (a, b), (c, d), (e, f) = [points[i] for i in triangles[k]]
        x, y = middles[k]
        some = [kind.kept(start(p, q)) for p, q in ((x, y), ((x + a) / 2, (y + b) / 2), ((x + c) / 2, (y + d) / 2), ((x + e) / 2, (y + f) / 2))]
        return [sum(v) / 4 for v in zip(*some)]

    def rate(Q, t):
        W = [kind.state(q) for q in Q]
        beyond = {}
        slopes = []
        for k, near in enumerate(touching):
            w, others = W[k], []
            for number, other, _ in near:
                if other is None:
                    side = sides[number]
                    beyond[number] = v = side[2](w, side[3], side[4], t)
                    others.append(v)
                else:
                    others.append(W[other])
            row, fit = [], fits[k]
            for j in range(n):
                u = w[j]
                steps = [v[j] - u for v in others]
                low, high = min(steps), max(steps)
                if low >= 0 or high <= 0:
                    row.append((0.0, 0.0))
                    continue
                gx = gy = 0.0
                for s, (p, q) in zip(steps, fit):
                    gx += s * p
                    gy += s * q
                least = 1.0
                for _, _, (dx, dy) in near:                      # no more than the neighbors at the sides (Barth and Jespersen)
                    s = gx * dx + gy * dy
                    if s > high:
                        least = min(least, high / s)
                    elif s < low:
                        least = min(least, low / s)
                row.append((gx * least, gy * least))
            slopes.append(row)
        out, need = [[0.0] * n for _ in Q], [0.0] * len(Q)
        for number, (k, other, rule, nx, ny, long, (dx, dy), there) in enumerate(sides):
            v = [u + p * dx + q * dy for u, (p, q) in zip(W[k], slopes[k])]
            if other is None:
                w = rule(v, nx, ny, t)
            else:
                w = [u + p * there[0] + q * there[1] for u, (p, q) in zip(W[other], slopes[other])]
            f, speed = kind.between(v, w, nx, ny)
            row, a = out[k], long / areas[k]
            for j, x in enumerate(f):
                row[j] -= a * x
            need[k] += a * speed
            if other is not None:
                row, a = out[other], long / areas[other]
                for j, x in enumerate(f):
                    row[j] += a * x
                need[other] += a * speed
        if law._source is not None:
            for k, row in enumerate(out):
                more = law._source(*middles[k], *W[k])
                out[k] = [r + m for r, m in zip(row, _flat([more]))]
        return out, max(need), W, slopes

    def save(now):
        return None, now[2], now[3]
    Q = [average(k) for k in range(len(triangles))]
    return FiniteVolumeSolution(law, *_march(law, Q, rate, time, frames, most, 0.8, save), mesh)
