"""The steps of simulations, in Python. The same as the C++ in cpp/simulate*.cpp, which runs if it's built.

States, masses and so on come and go as bytes of floats. A state has all places, one after the
other, and then all velocities. Each function goes on for `duration`, with steps that are the part
`accuracy` of the fastest time in the system, but if budget > 0 it stops after that many seconds of
work. It gives (how far it got, the new state)."""

import time
from array import array

from ..core import float_functions as floats

try:
    from .. import _native
    _native.run_quantum
except (ImportError, AttributeError):          # not built, or built from older code
    _native = None

__all__ = []

INFINITE = float("inf")


def _numbers(data):
    numbers = array("d")
    numbers.frombytes(data)
    return numbers


class _Clock:
    """Counts the time that is left, and the seconds of work."""

    def __init__(self, duration, budget):
        self.duration, self.budget, self.done, self.last = duration, budget, 0.0, False
        self.start = time.perf_counter()

    def step(self, most):
        """The next step, when the system would allow this one. 0 at the end."""
        left = self.duration - self.done
        if left <= 1e-12 * self.duration:
            return 0
        if self.done > 0 and 0 < self.budget < time.perf_counter() - self.start:
            return 0
        most = max(most, 1e-12 * self.duration) if most == most else 1e-12 * self.duration
        self.last = most >= left
        return left if self.last else min(most, left / 2)      # no tiny step at the end

    def took(self, step):
        self.done = self.duration if self.last else self.done + step


# ---------------------------------------------------------------------------
# Gravity
# ---------------------------------------------------------------------------

def _attraction(x, dims, masses, G, soft):
    """(accelerations, square of the shortest time in which much changes)."""
    n = len(masses)
    a, slowest = [0.0] * len(x), 0.0
    for i in range(n):
        for j in range(i):
            way = [x[j * dims + d] - x[i * dims + d] for d in range(dims)]
            r = soft + sum(w * w for w in way)
            if not masses[i] + masses[j] > 0:
                continue
            f = G / (r * floats.sqrt(r))
            slowest = max(slowest, f * (masses[i] + masses[j]))
            for d in range(dims):
                a[i * dims + d] += masses[j] * f * way[d]
                a[j * dims + d] -= masses[i] * f * way[d]
    return a, 1 / slowest if slowest else INFINITE


def _run_gravity(state, dims, masses, fixed, G, softening, opening, duration, accuracy, budget):
    state, masses, fixed = _numbers(state), _numbers(masses), _numbers(fixed)
    n = len(masses) * dims
    x, v, soft = list(state[:n]), list(state[n:]), softening * softening
    # Yoshida's method of order 4: three leaps, the middle one backwards.
    c = 2 ** (1 / 3)
    leaps = 1 / (2 - c), -c / (2 - c), 1 / (2 - c)
    free = [fixed[i // dims] == 0 for i in range(n)]
    clock = _Clock(duration, budget)
    a, fastest = _attraction(x, dims, masses, G, soft)
    while True:
        h = clock.step(accuracy * floats.sqrt(fastest))
        if not h:
            break
        for w in leaps:
            v = [s + h * w / 2 * p if f else s for s, p, f in zip(v, a, free)]
            x = [p + h * w * s for p, s in zip(x, v)]
            a, fastest = _attraction(x, dims, masses, G, soft)
            v = [s + h * w / 2 * p if f else s for s, p, f in zip(v, a, free)]
        clock.took(h)
    return clock.done, array("d", x + v).tobytes()


def _gravity_energy(state, dims, masses, G, softening, opening):
    x, masses = _numbers(state), _numbers(masses)
    total = 0.0
    for i in range(len(masses)):
        for j in range(i):
            r = softening ** 2 + sum((x[j * dims + d] - x[i * dims + d]) ** 2 for d in range(dims))
            if masses[i] and masses[j]:
                total -= G * masses[i] * masses[j] / floats.sqrt(r)
    return total


# ---------------------------------------------------------------------------
# Springs
# ---------------------------------------------------------------------------

def _run_springs(state, dims, masses, fixed, ends, lengths, stiffness, damping, drag, gravity, floor, bounce,
                 friction, duration, accuracy, budget):
    state, masses, fixed, lengths, stiffness, gravity = map(
        _numbers, (state, masses, fixed, lengths, stiffness, gravity))
    ends = [int(k) for k in _numbers(ends)]
    n, axes = len(masses), range(dims)
    x, v = list(state[:n * dims]), list(state[n * dims:])
    springs = list(zip(ends[::2], ends[1::2], lengths, stiffness))
    hard = [0.0] * n
    for i, j, _, k in springs:
        hard[i] += k
        hard[j] += k
    quick = max([1e-300] + [2 * k / m for k, m, f in zip(hard, masses, fixed) if f == 0])
    slow = 1 / (floats.sqrt(quick) + damping * quick)

    def pull():
        force = list(gravity) * n
        for i, j, rest, k in springs:
            way = [x[j * dims + d] - x[i * dims + d] for d in axes]
            far = floats.sqrt(sum(w * w for w in way))
            if not far > 0:
                continue
            way = [w / far for w in way]
            along = sum(way[d] * (v[j * dims + d] - v[i * dims + d]) for d in axes)
            f = k * (far - rest + damping * along)
            for d in axes:
                force[i * dims + d] += f * way[d] / masses[i]
                force[j * dims + d] -= f * way[d] / masses[j]
        return force

    def kick(h):
        keep = floats.exp(-drag * h)
        for i in range(n * dims):
            if fixed[i // dims] == 0:
                v[i] = v[i] * keep + h * force[i]
    clock, force = _Clock(duration, budget), pull()
    falls = 1 / 100 if floor > -INFINITE else INFINITE        # so that it notices the floor
    while True:
        h = clock.step(min(accuracy * slow, falls))
        if not h:
            break
        kick(h / 2)
        for i in range(n * dims):
            x[i] += h * v[i]
        for i in range(n):
            up = i * dims + dims - 1
            if x[up] >= floor or fixed[i] != 0:
                continue
            x[up] = floor
            if v[up] >= 0:
                continue
            push, v[up] = -v[up] * (1 + bounce), -bounce * v[up]
            across = floats.sqrt(sum(v[i * dims + d] ** 2 for d in range(dims - 1)))
            keep = max(0.0, 1 - friction * push / across) if across > 0 else 0
            for d in range(dims - 1):
                v[i * dims + d] *= keep
        force = pull()
        kick(h / 2)
        clock.took(h)
    return clock.done, array("d", x + v).tobytes()


# ---------------------------------------------------------------------------
# Balls
# ---------------------------------------------------------------------------

def _near_pairs(x, dims, radii, room):
    """The pairs of balls that are closer than their radii and `room` allow."""
    n, found = len(radii), []
    cell = 2 * max(radii) + room
    cells = {}
    for i in range(n):
        cells.setdefault(tuple(int(x[i * dims + d] // cell) for d in range(dims)), []).append(i)
    steps = [(a, b, c)[:dims] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in ((-1, 0, 1) if dims == 3 else (0,))]
    for place, some in cells.items():
        for step in steps:
            for j in cells.get(tuple(a + b for a, b in zip(place, step)), ()):
                for i in some:
                    if i < j and sum((x[i * dims + d] - x[j * dims + d]) ** 2 for d in range(dims)) \
                            < (radii[i] + radii[j] + room) ** 2:
                        found.append((i, j))
    return sorted(found)


def _at_wall(x, v, wall, pull, bounce):
    """(place, speed, the speed that the wall took) of a ball that may have gone through a wall during the
    last step, all measured towards the wall."""
    deep = x - wall
    if deep <= 0 or v <= 0:
        return x, v, 0
    # When it was there, and how fast it was then.
    hit = floats.sqrt(max(0.0, v * v - 2 * pull * deep))
    since, back = 2 * deep / (v + hit), bounce * hit
    x = wall - max(0.0, back * since - pull * since * since / 2)
    after = -back + pull * since
    if bounce < 1 and pull > 0 and after >= 0:                # it lies still
        x, after = wall, 0
    return x, after, hit + back


def _stop_at_walls(x, v, dims, light, radii, box, near, slow, bounce):
    for k, speed in enumerate(v):
        i, d = divmod(k, dims)
        if light[i] and (speed < 0 and x[k] - radii[i] <= box[2 * d] + near
                         or speed > 0 and x[k] + radii[i] >= box[2 * d + 1] - near):
            v[k] = speed * (0 if abs(speed) < slow else -bounce)


def _settle(x, v, dims, light, radii, down, box, near, pairs):
    """From the bottom up, those that lie on others which can't fall may not move into them."""
    axes, height, held = range(dims), [], []
    for i, r in enumerate(radii):
        height.append(sum(-g * x[i * dims + d] for d, g in enumerate(down)))
        held.append(not light[i] or any(
            abs(g) > 0.5 and (box[2 * d + 1] - x[i * dims + d] if g > 0 else x[i * dims + d] - box[2 * d]) - r <= near
            for d, g in enumerate(down)))
    for _, i, j in sorted((height[i], i, j) for i, j in ((j, i) if height[j] < height[i] else (i, j) for i, j in pairs)):
        way = [x[j * dims + d] - x[i * dims + d] for d in axes]
        far = floats.sqrt(sum(w * w for w in way))
        if not held[i] or not 0 < far <= radii[i] + radii[j]:
            continue
        way = [w / far for w in way]
        along = sum(w * (v[j * dims + d] - v[i * dims + d]) for d, w in enumerate(way))
        if light[j]:
            deep = 0.2 * max(0.0, radii[i] + radii[j] - far - near)
            for d in axes:
                x[j * dims + d] += deep * way[d]
                v[j * dims + d] -= min(0.0, along) * way[d]
        if height[j] - height[i] > 0.1 * far:
            held[j] = True


def _run_balls(state, dims, masses, radii, fixed, gravity, box, moving, bounce, duration, accuracy, budget):
    state, masses, radii, fixed, gravity, box, moving = map(_numbers, (state, masses, radii, fixed, gravity, box, moving))
    n, axes = len(masses), range(dims)
    x, v = list(state[:n * dims]), list(state[n * dims:])
    light = [0 if f else 1 / m for m, f in zip(masses, fixed)]      # 1/mass, 0 for what nothing can move
    small, heavy = min(radii), floats.sqrt(sum(g * g for g in gravity))
    clock, hits, wall_push = _Clock(duration, budget), 0, 0.0
    piles = bounce < 1 and heavy > 0           # balls may lie on each other
    while True:
        fast = floats.sqrt(max(sum(v[i * dims + d] ** 2 for d in axes) for i in range(n)))
        h = clock.step(accuracy * small / (fast + floats.sqrt(heavy * small) + 1e-300))
        if not h:
            break
        for i in range(n * dims):
            g = gravity[i % dims] if light[i // dims] else 0
            x[i] += h * (v[i] + g * h / 2)
            v[i] += h * g
        box = [b + m * h for b, m in zip(box, moving)]
        for i in range(n):
            for d in axes:
                k, low, high = i * dims + d, moving[2 * d], moving[2 * d + 1]      # seen from the wall, which may move
                if not light[i]:
                    continue
                back, away, took = _at_wall(-x[k], low - v[k], -(box[2 * d] + radii[i]), -gravity[d], bounce)
                if took:
                    x[k], v[k] = -back, low - away
                place, ahead, other = _at_wall(x[k], v[k] - high, box[2 * d + 1] - radii[i], gravity[d], bounce)
                if other:
                    x[k], v[k] = place, ahead + high
                wall_push += (took + other) * masses[i]
        pairs = _near_pairs(x, dims, radii, 2 * small * accuracy)
        for _ in range(20):                    # one hit may cause the next, as in a row of balls that touch
            found = False
            for i, j in pairs:
                both = light[i] + light[j]
                if not both:
                    continue
                reach = radii[i] + radii[j]
                way = [x[j * dims + d] - x[i * dims + d] for d in axes]
                speed = [v[j * dims + d] - v[i * dims + d] for d in axes]
                far, along = sum(w * w for w in way), sum(w * s for w, s in zip(way, speed))
                if far > reach * reach * (1 + 1e-12) or along >= 0:
                    continue
                # They touched `since` ago, when |way - speed*since| = reach.
                quick = sum(s * s for s in speed)
                root = along * along - quick * (far - reach * reach)
                since = (along + floats.sqrt(root)) / quick if root > 0 else 0
                since = since if 0 < since <= 1.01 * h else 0
                way = [w - s * since for w, s in zip(way, speed)]
                size = floats.sqrt(sum(w * w for w in way))
                if not size > 0:
                    continue
                way = [w / size for w in way]
                hit = -sum(w * s for w, s in zip(way, speed))
                if not hit > 0:
                    continue
                back = 0 if bounce < 1 and hit < 4 * heavy * h else bounce       # those that lie still
                push = (1 + back) * hit / both
                for d in axes:
                    di, dj = -push * light[i] * way[d], push * light[j] * way[d]
                    v[i * dims + d] += di
                    v[j * dims + d] += dj
                    x[i * dims + d] += di * since
                    x[j * dims + d] += dj * since
                found = True
                hits += hit > (4 * heavy * h if piles else 1e-9 * fast)
            if piles:
                _stop_at_walls(x, v, dims, light, radii, box, 1e-3 * small, 4 * heavy * h, bounce)
            if not found:
                break
        if piles:
            _settle(x, v, dims, light, radii, [g / heavy for g in gravity], box, 1e-3 * small, pairs)
        if bounce < 1 or heavy > 0:            # balls that lie on each other may not sink in
            for i, j in pairs:
                both = light[i] + light[j]
                far = floats.sqrt(sum((x[j * dims + d] - x[i * dims + d]) ** 2 for d in axes))
                deep = radii[i] + radii[j] - far
                if not both or not deep > 1e-3 * small or not far > 0:
                    continue
                for d in axes:
                    w = (x[j * dims + d] - x[i * dims + d]) / far * 0.4 * (deep - 1e-3 * small) / both
                    x[i * dims + d] -= w * light[i]
                    x[j * dims + d] += w * light[j]
        for i in range(n):                     # a push may have moved one into a wall
            for d in axes:
                k = i * dims + d
                if light[i] and (v[k] == 0 or bounce < 1):
                    x[k] = max(box[2 * d] + radii[i], min(box[2 * d + 1] - radii[i], x[k]))
        clock.took(h)
    return clock.done, array("d", x + v).tobytes(), float(hits), wall_push


# ---------------------------------------------------------------------------
# Pendulums
# ---------------------------------------------------------------------------

def _swing(y, lengths, below, gravity, friction):
    """How fast the angles and speeds of one pendulum change. below[i] is the mass from link i on."""
    n = len(lengths)
    angle, spin = y[:n], y[n:]
    rows = []
    for i in range(n):
        row, right = [], -gravity * below[i] * floats.sin(angle[i])
        for j in range(n):
            mass, between = below[max(i, j)] * lengths[j], angle[i] - angle[j]
            row.append(mass * floats.cos(between))
            right -= mass * floats.sin(between) * spin[j] ** 2
        rows.append(row + [right])
    for k in range(n):                         # Gauss, with the largest number first
        best = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[best] = rows[best], rows[k]
        for i in range(k + 1, n):
            f = rows[i][k] / rows[k][k]
            rows[i] = [a - f * b for a, b in zip(rows[i], rows[k])]
    out = [0.0] * n
    for i in reversed(range(n)):
        out[i] = (rows[i][n] - sum(rows[i][j] * out[j] for j in range(i + 1, n))) / rows[i][i]
    return spin + [a - friction * s for a, s in zip(out, spin)]


def _run_pendulums(state, lengths, masses, gravity, friction, duration, accuracy, budget):
    state, lengths, masses = map(_numbers, (state, lengths, masses))
    n = len(lengths)
    below = [sum(masses[i:]) for i in range(n)]
    all_ = [list(state[k:k + 2 * n]) for k in range(0, len(state), 2 * n)]
    # A light link that holds heavy ones swings faster than on its own.
    heavy = max(b / m for b, m in zip(below, masses))
    swings = floats.sqrt(abs(gravity) * heavy / min(lengths))
    clock = _Clock(duration, budget)
    while True:
        fast = max(abs(s) for y in all_ for s in y[n:])
        h = clock.step(accuracy / (swings + fast + friction + 1e-300))
        if not h:
            break
        for k, y in enumerate(all_):
            k1 = _swing(y, lengths, below, gravity, friction)
            k2 = _swing([a + h / 2 * b for a, b in zip(y, k1)], lengths, below, gravity, friction)
            k3 = _swing([a + h / 2 * b for a, b in zip(y, k2)], lengths, below, gravity, friction)
            k4 = _swing([a + h * b for a, b in zip(y, k3)], lengths, below, gravity, friction)
            all_[k] = [a + h / 6 * (p + 2 * (q + r) + s) for a, p, q, r, s in zip(y, k1, k2, k3, k4)]
        clock.took(h)
    return clock.done, array("d", [a for y in all_ for a in y]).tobytes()


# ---------------------------------------------------------------------------
# Heat
# ---------------------------------------------------------------------------

def _run_heat(state, columns, across, up, capacity, source, loss, outside, duration, accuracy, budget):
    """Each cell has a conductance to the next one in its row, and to the one in the next row, in W/K. Its
    capacity is in J/K, or 0 if it keeps its temperature. loss is a conductance to the surroundings.
    Here accuracy is the longest step, as a time."""
    u, across, up, capacity, source, loss = map(_numbers, (state, across, up, capacity, source, loss))
    n = len(u)
    # What flows in for each degree that a neighbor is warmer. The cells on an edge have none on that side.
    left = [across[i - 1] if i % columns else 0.0 for i in range(n)]
    right = [across[i] if (i + 1) % columns else 0.0 for i in range(n)]
    down = [up[i - columns] if i >= columns else 0.0 for i in range(n)]
    above = [up[i] if i + columns < n else 0.0 for i in range(n)]
    back = [1 / c if c else 0.0 for c in capacity]
    quick = max((2 * (a + b + c + d + e / 2) * f for a, b, c, d, e, f in zip(left, right, down, above, loss, back)))

    def rate(u):
        around = [0.0] * columns + list(u) + [0.0] * columns
        return [(q + e * (outside - v) + a * (around[i - 1] - v) + b * (around[i + 1] - v) + c * (around[i - columns] - v)
                 + d * (around[i + columns] - v)) * f
                for i, v, q, e, a, b, c, d, f in zip(range(columns, columns + n), u, source, loss, left, right, down, above, back)]

    def b(j):
        return 1 / 3 if j < 2 else (j * j + j - 2) / (2 * j * (j + 1))
    # Long steps made of many small ones, by the method RKL2 of Meyer, Balsara and Aslam (2014): s small ones go
    # about s*s/4 times as far as one that is just stable.
    stable, clock = 2 / quick if quick else INFINITE, _Clock(duration, budget)
    while True:
        t = clock.step(min(accuracy, stable * (31 * 31 + 31 - 2) / 4))
        if not t:
            break
        s = 3
        while stable * (s * s + s - 2) / 4 < t * (1 - 1e-12):
            s += 2
        w = 4 / (s * s + s - 2)
        first = rate(u)
        before, last = u, [a + w / 3 * t * f for a, f in zip(u, first)]
        for j in range(2, s + 1):
            mu, nu = (2 * j - 1) / j * b(j) / b(j - 1), -(j - 1) / j * b(j) / b(j - 2)
            part = mu * w * t
            old, rest = -(1 - b(j - 1)) * part, 1 - mu - nu
            before, last = last, [mu * a + nu * p + rest * v + part * r + old * f
                                  for a, p, v, r, f in zip(last, before, u, rate(last), first)]
        u = last
        clock.took(t)
    return clock.done, array("d", u).tobytes()


# ---------------------------------------------------------------------------
# Flow in cells
# ---------------------------------------------------------------------------

# The nine ways in which particles go in a step, how many do at rest, the opposite ways, and the ways after a floor.
_CX, _CY = (0, 1, 0, -1, 0, 1, -1, -1, 1), (0, 0, 1, 0, -1, 1, 1, -1, -1)
_W = (4 / 9,) + (1 / 9,) * 4 + (1 / 36,) * 4
_BACK, _MIRROR = (0, 3, 4, 1, 2, 7, 8, 5, 6), (0, 1, 4, 3, 2, 8, 7, 6, 5)
_FASTEST = 0.35
WALLS, OPEN, AROUND = 0, 1, 2


def _rest(density, u, v):
    # The parts that stay, go right and go left (the last one in a list has the number -1), times those that stay, go up and down.
    across = 2 / 3 - u * u, (1 / 3 + u * u + u) / 2, (1 / 3 + u * u - u) / 2
    up = 2 / 3 - v * v, (1 / 3 + v * v + v) / 2, (1 / 3 + v * v - v) / 2
    return [density * across[cx] * up[cy] for cx, cy in zip(_CX, _CY)]


def _moments(f):
    density = sum(f)
    return density, (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / density, (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / density


def _carried(speed, a, b, c, d):
    """The flow of something across the side between b and c, for a speed towards c. a is before b, and d after c."""
    start, before, after = (b, b - a, c - b) if speed > 0 else (c, c - d, b - c)
    slope = 2 * before * after / (before + after) if before * after > 0 else 0          # van Leer's
    return speed * (start + slope * (1 - abs(speed)) / 2)


def _flow_start(u, v):
    """The state of a flow with these velocities: nine numbers for each cell."""
    return array("d", [f for a, b in zip(_numbers(u), _numbers(v)) for f in _rest(1.0, a, b)]).tobytes()


def _flow_field(state, columns, solid, what):
    """The density, both parts of the velocity, or the curl (0 to 3) in each cell. NaN in solid ones."""
    state, solid, nan = _numbers(state), _numbers(solid), float("nan")
    n = len(solid)
    found = [(nan, 0.0, 0.0) if solid[i] else _moments(state[9 * i:9 * i + 9]) for i in range(n)]
    if what < 3:
        return array("d", [nan if solid[i] else found[i][what] for i in range(n)]).tobytes()
    out = array("d", [nan]) * n
    for i in range(n):
        if not solid[i]:
            left, right = i - (i % columns > 0), i + ((i + 1) % columns > 0)
            down, above = i - columns * (i >= columns), i + columns * (i + columns < n)
            out[i] = (found[right][2] - found[left][2]) / max(1, right - left) \
                - (found[above][1] - found[down][1]) / max(1, (above - down) // columns)
    return out.tobytes()


def _run_flow(state, columns, solid, keeps, across, up, numbers, steps, budget):
    """The lattice Boltzmann method. Lengths are in cells and times in steps. The state has nine numbers for each cell, and
    then the smoke. across and up tell what is on the sides: WALLS, AROUND, or OPEN, where wind comes from the left and
    slides along the bottom and the top. Gives (steps, state, the force on what is solid both ways)."""
    viscosity, turbulence, wind, push_x, push_y, lift, usual, spread, fade = numbers
    f, solid, keeps = list(_numbers(state)), _numbers(solid), _numbers(keeps)
    nx, n = columns, len(solid)
    ny = n // nx
    f, smoke = [f[9 * i:9 * i + 9] for i in range(n)], f[9 * n:]
    tau, eddies = 3 * viscosity + 0.5, 18 * floats.sqrt(2) * turbulence ** 2
    free = [i for i in range(n) if not solid[i]]

    def beside(i, c, j):
        """The cell where the smoke at (c, j) is, or i itself where nothing gets through."""
        if not 0 <= c < nx:
            if across != AROUND:
                return i
            c %= nx
        if not 0 <= j < ny:
            if up != AROUND:
                return i
            j %= ny
        return i if solid[j * nx + c] else j * nx + c

    # For each cell and way: (the cell from where it comes, its way there, 1 if that is a solid thing).
    comes, around = {}, {}
    for i in free:
        j, c = divmod(i, nx)
        comes[i] = []
        for k in range(9):
            x, y, way, there = c - _CX[k], j - _CY[k], k, None
            if across == AROUND:
                x %= nx
            if up == AROUND:
                y %= ny
            elif up == OPEN and not 0 <= y < ny:
                y, way = j, _MIRROR[k]
            if 0 <= x < nx and 0 <= y < ny:
                there = y * nx + x
            if there is None or solid[there]:
                comes[i].append((i, _BACK[k], there is not None))
            else:
                comes[i].append((there, way, False))
        around[i] = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k = beside(i, c + dx, j + dy)
            if k != i:
                around[i].append((dx, dy, k, beside(i, c - dx, j - dy), beside(k, c + 2 * dx, j + 2 * dy)))

    # Sound would run to and fro for long, so the flow gets back to normal softly near both ends.
    soft = max(3.0, nx / 10)
    clock, done, force, u, v = _Clock(steps, budget), 0, [0.0, 0.0], [0.0] * n, [0.0] * n
    while done < steps and (not done or clock.step(1)):
        new = list(f)
        for i in free:
            g = []
            for k, (there, way, pushed) in enumerate(comes[i]):
                g.append(f[there][way])
                if pushed:
                    force[0] -= 2 * g[k] * _CX[k]
                    force[1] -= 2 * g[k] * _CY[k]
            density, a, b = _moments(g)
            more = [p - q for p, q in zip(g, _rest(density, a, b))]        # how far it is from rest
            xx = more[1] + more[3] + more[5] + more[6] + more[7] + more[8]
            yy = more[2] + more[4] + more[5] + more[6] + more[7] + more[8]
            xy = more[5] - more[6] + more[7] - more[8]
            slow = tau
            if eddies:
                slow = (tau + floats.sqrt(tau * tau + eddies * floats.sqrt(xx * xx + 2 * xy * xy + yy * yy) / density)) / 2
            keep, fx, fy = 1 - 1 / slow, push_x, push_y + lift * (smoke[i] - usual)
            fast = floats.hypot(a + fx, b + fy)
            if fast > _FASTEST:                       # these cells can't show more
                fx, fy = (a + fx) * _FASTEST / fast - a, (b + fy) * _FASTEST / fast - b
            # Only what is needed for the viscosity stays, with the parts of third and fourth order that belong to it
            # (Malaspinas 2015). That keeps fast flows from breaking up.
            xxy, xyy, both = 2 * a * xy + b * xx, 2 * b * xy + a * yy, a * a * yy + b * b * xx + 4 * a * b * xy
            now = _rest(density, a + fx, b + fy)
            for k, (cx, cy, w) in enumerate(zip(_CX, _CY, _W)):
                hx, hy = cx * cx - 1 / 3, cy * cy - 1 / 3
                now[k] += keep * w * (4.5 * (hx * xx + 2 * cx * cy * xy + hy * yy) + 13.5 * (hx * cy * xxy + hy * cx * xyy)
                                      + 20.25 * hx * hy * both)
            new[i] = now
            u[i], v[i] = a + fx / 2, b + fy / 2
            if across == OPEN:
                first, last = 1 - i % nx / soft, 1 - (nx - 1 - i % nx) / soft
                if first > 0:
                    new[i] = [p + 0.2 * first ** 2 * (q - p) for p, q in zip(new[i], _rest(1.0, wind, 0.0))]
                if last > 0:
                    new[i] = [p + 0.2 * last ** 2 * q for p, q in zip(new[i], _rest(1 - density, a, b))]
        if across == OPEN and nx > 2:
            for i in range(0, n, nx):
                if not solid[i]:
                    new[i] = _rest(1.0 if solid[i + 1] else sum(new[i + 1]), wind, 0.0)
                    u[i], v[i] = wind, 0.0
                last = i + nx - 1
                if not solid[last] and not solid[last - 1]:
                    density, a, b = _moments(new[last - 1])
                    new[last] = [p - q + r for p, q, r in zip(new[last - 1], _rest(density, a, b), _rest(1.0, a, b))]
                    u[last], v[last] = a, b
        f, later = new, [0.0] * n
        for i in free:
            here, change = smoke[i], 0.0
            if keeps[i] == keeps[i]:
                later[i] = keeps[i]
                continue
            for dx, dy, k, before, after in around[i]:
                speed = dx * (u[i] + u[k]) / 2 if dx else dy * (v[i] + v[k]) / 2
                change -= _carried(speed, smoke[before], here, smoke[k], smoke[after]) - speed * here
                change += spread * (smoke[k] - here)
            later[i] = (here + change) * (1 - fade)
        smoke = later
        done += 1
        clock.took(1)
    return float(done), array("d", [a for p in f for a in p] + smoke).tobytes(), force[0] / max(done, 1), force[1] / max(done, 1)


# ---------------------------------------------------------------------------
# Waves on water
# ---------------------------------------------------------------------------

def _least(a, b):
    return 0.0 if a * b <= 0 else a if abs(a) < abs(b) else b


def _through(g, hl, ul, vl, hr, ur, vr):
    """What goes through a side between two states of depth, speed through it and speed along it, by Harten, Lax and van
    Leer."""
    cl, cr = floats.sqrt(g * hl), floats.sqrt(g * hr)
    slow, fast = min(ul - cl, ur - cr), max(ul + cl, ur + cr)
    if hl <= 0:                                  # the front runs over dry ground
        slow = ur - 2 * cr
    if hr <= 0:
        fast = ul + 2 * cl
    slow, fast = min(slow, 0.0), max(fast, 0.0)
    if not fast > slow:
        return 0.0, 0.0, 0.0
    first = (fast * hl * ul - slow * hr * ur + slow * fast * (hr - hl)) / (fast - slow)
    second = (fast * (hl * ul * ul + g * hl * hl / 2) - slow * (hr * ur * ur + g * hr * hr / 2)
              + slow * fast * (hr * ur - hl * ul)) / (fast - slow)
    return first, second, first * (vl if first > 0 else vr)


def _run_water(state, columns, ground, dx, dy, gravity, friction, open_, duration, accuracy, budget):
    """Shallow water. The state has the depths, and then depth*velocity both ways. A lake at rest stays at rest, after
    Audusse and others (2004)."""
    q, ground, dry = list(_numbers(state)), _numbers(ground), 1e-9
    n = len(ground)
    rows, g = n // columns, gravity / 2

    def rates(q):
        change = [0.0] * (3 * n)
        speed = [[q[(1 + d) * n + i] / q[i] if q[i] > dry else 0.0 for i in range(n)] for d in (0, 1)]
        for d, (many, lines, step, jump, size) in enumerate(((columns, rows, 1, columns, dx), (rows, columns, columns, 1, dy))):
            if many < 2:
                continue
            u, v, along, over = speed[d], speed[1 - d], (1 + d) * n, (2 - d) * n
            for line in range(lines):
                cells = [line * jump + k * step for k in range(many)]
                sides = []                           # (depth, speeds, ground) at both ends of each cell
                for k, i in enumerate(cells):
                    level, slopes = q[i] + ground[i], (0.0,) * 4
                    if 0 < k < many - 1:
                        a, b = i - step, i + step
                        if q[a] > dry and q[b] > dry and q[i] > dry:      # slopes only where it's wet on both sides
                            slopes = (_least(level - q[a] - ground[a], q[b] + ground[b] - level), _least(q[i] - q[a], q[b] - q[i]),
                                      _least(u[i] - u[a], u[b] - u[i]), _least(v[i] - v[a], v[b] - v[i]))
                    ends = []
                    for to in (-0.5, 0.5):
                        h = max(0.0, q[i] + to * slopes[1])
                        ends.append((h, u[i] + to * slopes[2], v[i] + to * slopes[3], level + to * slopes[0] - h))
                    sides.append(ends)
                    (l, _, _, low), (r, _, _, high) = ends
                    change[along + i] += g * (l + r) * (low - high) / size     # the ground pushes too
                for k in range(many + 1):
                    lh, lu, lv, lz = sides[k - 1][1] if k else sides[0][0]
                    rh, ru, rv, rz = sides[k][0] if k < many else sides[-1][1]
                    if not open_:                    # a wall is like a mirror
                        lu, ru = lu if k else -lu, ru if k < many else -ru
                    high = max(lz, rz)
                    hl, hr = max(0.0, lh + lz - high), max(0.0, rh + rz - high)
                    a, b, c = _through(gravity, hl, lu, lv, hr, ru, rv)
                    if k:
                        i = cells[k - 1]
                        change[i] -= a / size
                        change[along + i] -= (b + g * (lh * lh - hl * hl)) / size
                        change[over + i] -= c / size
                    if k < many:
                        i = cells[k]
                        change[i] += a / size
                        change[along + i] += (b + g * (rh * rh - hr * hr)) / size
                        change[over + i] += c / size
        return change

    def tidy(q):
        for i in range(n):
            if not q[i] > dry:
                q[i], q[n + i], q[2 * n + i] = max(q[i], 0.0), 0.0, 0.0
        return q
    clock = _Clock(duration, budget)
    while True:
        quick = 1e-300
        for i in range(n):
            if q[i] > dry:
                c = floats.sqrt(gravity * q[i])
                quick = max(quick, (abs(q[n + i] / q[i]) + c) / dx + ((abs(q[2 * n + i] / q[i]) + c) / dy if rows > 1 else 0))
        h = clock.step(accuracy / quick)
        if not h:
            break
        half = tidy([a + h * b for a, b in zip(q, rates(q))])
        keep = [1.0] * n + [floats.exp(-friction * h)] * (2 * n)
        q = tidy([(a + b + h * c) / 2 * k for a, b, c, k in zip(q, half, rates(half), keep)])
        clock.took(h)
    return clock.done, array("d", q).tobytes()


# ---------------------------------------------------------------------------
# Drops
# ---------------------------------------------------------------------------

def _crowd(r2):
    """How crowded it is around a drop at this distance, squared. It has no factor: only how it compares with drops at
    rest, in a grid of squares or cubes, counts."""
    return (1 - r2) ** 3


def _run_splash(state, dims, spacing, stickiness, gravity, box, duration, accuracy, budget):
    """Drops of water that keep their distance, after Macklin and Mueller's "Position based fluids". stickiness is how much
    neighbors move alike. Here accuracy is the longest step, as a time."""
    state, gravity, box = map(_numbers, (state, gravity, box))
    half, axes, far_, parts = len(state) // 2, range(dims), 2.2, 64
    x0, v, n, reach = list(state[:half]), list(state[half:]), half // dims, far_ * spacing
    # A wall acts as if there were drops at rest behind it.
    full = stiff = 0.0
    wall, wall_push = [0.0] * (parts + 2), [0.0] * (parts + 2)
    for a in range(-3, 4):
        for b in range(-3, 4):
            for c in range(-3, 4) if dims == 3 else (0,):
                flat, r2 = b * b + c * c, (a * a + b * b + c * c) / far_ ** 2
                if r2 < 1:
                    full += _crowd(r2)
                    stiff += (1 - floats.sqrt(r2)) ** 4 if r2 else 0
                for k in range(parts + 1) if a >= 0 else ():
                    away = k / parts * far_ + a + 0.5
                    far = floats.sqrt(away * away + flat) / far_
                    if far < 1:
                        wall[k] += _crowd(far * far)
                        wall_push[k] += (1 - far) ** 2 * away / (far * far_)
    low, high = [a + spacing / 4 for a in box[::2]], [b - spacing / 4 for b in box[1::2]]

    def inside(x):
        return [max(low[k % dims], min(high[k % dims], a)) for k, a in enumerate(x)]

    def near(x):
        cells = {}
        for i in range(n):
            cells.setdefault(tuple(floats.floor(a / reach) for a in x[i * dims:i * dims + dims]), []).append(i)
        around = [(a, b, c)[:dims] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in ((-1, 0, 1) if dims == 3 else (0,))]
        found = [None] * n
        for home, mine in cells.items():
            others = sorted(j for step in around for j in cells.get(tuple(a + b for a, b in zip(home, step)), ()))
            for i in mine:
                p = x[i * dims:i * dims + dims]
                found[i] = [j for j in others if j != i and sum((x[j * dims + d] - p[d]) ** 2 for d in axes) < reach * reach]
        return found

    def ways(x, i, all_):
        """(which, the way to it, how far in reaches) of those that are near."""
        for j in all_[i]:
            way = [x[j * dims + d] - x[i * dims + d] for d in axes]
            far = sum(w * w for w in way)
            if 0 < far < reach * reach:
                yield j, way, floats.sqrt(far) / reach
    clock = _Clock(duration, budget)
    while True:
        h = clock.step(accuracy)
        if not h:
            break
        v = [a + h * gravity[k % dims] for k, a in enumerate(v)]
        x = inside([a + h * b for a, b in zip(x0, v)])
        all_ = near(x)
        for _ in range(4):
            push, walls = [], []
            for i in range(n):
                density, hard, total, side = 1.0, 0.0, [0.0] * dims, [0.0] * dims
                for _, way, r in ways(x, i, all_):
                    b = (1 - r) ** 2
                    density += _crowd(r * r)
                    hard += b * b
                    for d in axes:
                        total[d] += b * way[d] / (r * reach)
                for k in range(2 * dims):
                    place = x[i * dims + k // 2]
                    away = (box[k] - place if k % 2 else place - box[k]) / reach * parts
                    if away < parts:
                        away = max(away, 0.0)
                        m = int(away)
                        density += wall[m] + (away - m) * (wall[m + 1] - wall[m])
                        side[k // 2] += (1 if k % 2 else -1) * (wall_push[m] + (away - m) * (wall_push[m + 1] - wall_push[m]))
                hard += sum((a + b) ** 2 for a, b in zip(total, side))
                walls.append(side)
                push.append(max(0.0, density / full - 1) / (hard + 0.1 * stiff))      # only against being too close
            move = []
            for i in range(n):
                total = [push[i] * a for a in walls[i]]
                for j, way, r in ways(x, i, all_):
                    g = (push[i] + push[j]) * (1 - r) ** 2 / (r * reach)
                    for d in axes:
                        total[d] += g * way[d]
                move += [max(-0.3 * spacing, min(0.3 * spacing, a * full * reach / 6)) for a in total]
            x = inside([a - b for a, b in zip(x, move)])
        v, x0 = [(a - b) / h for a, b in zip(x, x0)], x
        if stickiness > 0:
            part, smooth = (1 - floats.exp(-stickiness * h)) / full, list(v)
            for i in range(n):
                for j, _, r in ways(x, i, all_):
                    for d in axes:
                        smooth[i * dims + d] += part * _crowd(r * r) * (v[j * dims + d] - v[i * dims + d])
            v = smooth
        clock.took(h)
    return clock.done, array("d", x0 + v).tobytes()


# ---------------------------------------------------------------------------
# Light
# ---------------------------------------------------------------------------

EDGE = 12                     # so many cells take up the light at open sides


def _run_light(state, columns, index, loss, sides, numbers, sources, strengths, delays, steps, budget):
    """Yee's method, where the electric field points out of the plane. Light goes 1 cell in the time 1. sides is 1 if light
    leaves on the left and right, plus 2 if it does at the bottom and top, or 4 if what leaves at the top comes back at the
    bottom. The state has 8 numbers for each cell: the electric field, both parts of the magnetic one, four helpers for the
    edges, and the average of the square of the electric field. Gives (steps, state)."""
    step, frequency, phase, time_, middle, width, memory = numbers
    all_, index, loss, sources, strengths, delays = map(_numbers, (state, index, loss, sources, strengths, delays))
    n, nx = len(index), columns
    ny = n // nx
    e, hx, hy, ex_, ey_, hx_, hy_, mean = (list(all_[k * n:k * n + n]) for k in range(8))
    lost = [v * step / 2 / m ** 2 if m else 0.0 for m, v in zip(index, loss)]
    keep = [(1 - v) / (1 + v) if m else 0.0 for m, v in zip(index, lost)]
    gain = [step / m ** 2 / (1 + v) if m else 0.0 for m, v in zip(index, lost)]

    def edges(many, open_, shift):
        """How much the helpers keep near open sides ("perfectly matched layers", as in Roden and Gedney 2000)."""
        if not open_:
            return [1.0] * many
        deep = [max(0.0, 1 - min(k + shift, many - 1 - k - shift) / EDGE) for k in range(many)]
        return [floats.exp(-3.2 * v ** 3 * step) for v in deep]
    # At whole cells for the electric field, and half a cell further for the magnetic one.
    ax, bx = edges(nx, sides & 1, 0), edges(nx, sides & 1, 0.5)
    ay, by = edges(ny, sides & 2, 0), edges(ny, sides & 2, 0.5)
    clock, done, nothing = _Clock(steps, budget), 0, [0.0] * nx
    while done < steps and (not done or clock.step(1)):
        above = e[nx:] + (e[:nx] if sides & 4 else nothing)
        for i in range(n):
            j, c = divmod(i, nx)
            dy, dx = above[i] - e[i], (e[i + 1] if c + 1 < nx else 0.0) - e[i]
            if by[j] < 1:
                hx_[i] = by[j] * hx_[i] + (by[j] - 1) * dy
            if bx[c] < 1:
                hy_[i] = bx[c] * hy_[i] + (bx[c] - 1) * dx
            hx[i] -= step * (dy + hx_[i])
            hy[i] += step * (dx + hy_[i])
        below = (hx[-nx:] if sides & 4 else nothing) + hx[:-nx]
        for i in range(n):
            j, c = divmod(i, nx)
            dx, dy = hy[i] - (hy[i - 1] if c else 0.0), hx[i] - below[i]
            if ax[c] < 1:
                ex_[i] = ax[c] * ex_[i] + (ax[c] - 1) * dx
            if ay[j] < 1:
                ey_[i] = ay[j] * ey_[i] + (ay[j] - 1) * dy
            e[i] = keep[i] * e[i] + gain[i] * (dx + ex_[i] - dy - ey_[i])
        now, angle = time_ + done * step, phase + frequency * (done + 1) * step
        begun = now * frequency / 12
        strong = floats.exp(-((now - middle) / width) ** 2) if width else begun * begun * (3 - 2 * begun) if begun < 1 else 1.0
        for i, a, b in zip(map(int, sources), strengths, delays):
            e[i] += 2 * gain[i] * a * strong * floats.sin(angle - b)
        mean = [memory * a + (1 - memory) * b * b for a, b in zip(mean, e)]
        done += 1
        clock.took(1)
    return float(done), array("d", e + hx + hy + ex_ + ey_ + hx_ + hy_ + mean).tobytes()


# ---------------------------------------------------------------------------
# Charges
# ---------------------------------------------------------------------------

def _run_charges(state, dims, charges, masses, fixed, strength, softening, drag, electric, magnetic, box, duration, accuracy, budget):
    """Charges that act on each other, in fields that are the same for all, or that have numbers for each. The magnetic one
    has three parts. box is empty without walls."""
    state, charges, masses, fixed, electric, magnetic, box = map(_numbers, (state, charges, masses, fixed, electric, magnetic, box))
    n, axes = len(charges), range(dims)
    x, v = [list(state[k * dims:k * dims + dims]) for k in range(n)], [list(state[k * dims:k * dims + dims]) for k in range(n, 2 * n)]
    electric = [list(electric[k * dims:k * dims + dims]) for k in range(n)] if len(electric) > dims else [list(electric)] * n
    magnetic = [list(magnetic[3 * k:3 * k + 3]) for k in range(n)] if len(magnetic) > 3 else [list(magnetic)] * n
    sizes = [floats.sqrt(sum(b * b for b in row)) for row in magnetic]
    turns = max((abs(q / m) * b for q, m, b, f in zip(charges, masses, sizes, fixed) if not f), default=0.0)

    def accelerate():
        """(accelerations, square of the shortest time in which much changes)."""
        a, most = [[q / m * f for f in row] for q, m, row in zip(charges, masses, electric)], 0.0
        for i in range(n):
            for j in range(i):
                way = [p - q for p, q in zip(x[i], x[j])]
                r2 = softening ** 2 + sum(w * w for w in way)
                f = strength * charges[i] * charges[j]
                if f:
                    f /= r2 * floats.sqrt(r2)
                    most = max(most, abs(f) * (1 / masses[i] + 1 / masses[j]))
                    for d in axes:
                        a[i][d] += f * way[d] / masses[i]
                        a[j][d] -= f * way[d] / masses[j]
        return a, 1 / most if most else INFINITE

    def turn(time):
        for i in range(n):
            if fixed[i] or not sizes[i]:
                continue
            angle, q = -charges[i] / masses[i] * sizes[i] * time, [b / sizes[i] for b in magnetic[i]]
            s, k, w = floats.sin(angle), 1 - floats.cos(angle), v[i] + [0.0] * (3 - dims)
            along = sum(a * b for a, b in zip(q, w))
            cross = q[1] * w[2] - q[2] * w[1], q[2] * w[0] - q[0] * w[2], q[0] * w[1] - q[1] * w[0]
            v[i] = [w[d] + s * cross[d] + k * (along * q[d] - w[d]) for d in axes]

    def push(time):
        for i in range(n):
            if not fixed[i]:
                v[i] = [p + time * q for p, q in zip(v[i], a[i])]
    a, slow = accelerate()
    clock = _Clock(duration, budget)
    while True:
        h = clock.step(accuracy / floats.sqrt(1 / slow + turns * turns + 1e-300))
        if not h:
            break
        push(h / 2)
        turn(h / 2)
        kept = floats.exp(-drag * h)
        for i in range(n):
            for d in axes:
                if not fixed[i]:
                    v[i][d] *= kept
                x[i][d] += h * v[i][d]
                if box:
                    low, high = box[2 * d], box[2 * d + 1]
                    if x[i][d] < low:
                        x[i][d], v[i][d] = min(high, 2 * low - x[i][d]), abs(v[i][d])
                    if x[i][d] > high:
                        x[i][d], v[i][d] = max(low, 2 * high - x[i][d]), -abs(v[i][d])
        a, slow = accelerate()
        turn(h / 2)
        push(h / 2)
        clock.took(h)
    return clock.done, array("d", [p for row in x + v for p in row]).tobytes()


def _charges_energy(state, dims, charges, strength, softening):
    """The energy of the forces between charges."""
    x, charges = _numbers(state), _numbers(charges)
    rows = [x[k * dims:k * dims + dims] for k in range(len(charges))]
    return sum(strength * charges[i] * charges[j] / floats.sqrt(softening ** 2 + floats.dist(rows[i], rows[j]) ** 2)
               for i in range(len(rows)) for j in range(i))


def _charges_potential(state, dims, charges, strength, softening, points):
    """The potential of the charges at each point."""
    x, charges, points = _numbers(state), _numbers(charges), _numbers(points)
    rows = [x[k * dims:k * dims + dims] for k in range(len(charges))]
    return array("d", [strength * sum(q / floats.sqrt(max(softening ** 2 + floats.dist(row, points[k:k + dims]) ** 2, 1e-300))
                                      for q, row in zip(charges, rows)) for k in range(0, len(points), dims)]).tobytes()


# ---------------------------------------------------------------------------
# Magnets
# ---------------------------------------------------------------------------

def _magnets(state, given):
    """(places, both parts of the moments, moments, masses, turning, radii, fixed, numbers, box)."""
    s, numbers = _numbers(state), given[5]
    moments, masses, turning, radii, fixed = map(_numbers, given[:5])
    n = len(moments)
    parts = [(m * floats.cos(s[3 * k + 2]), m * floats.sin(s[3 * k + 2])) for k, m in enumerate(moments)]
    return [(s[3 * k], s[3 * k + 1]) for k in range(n)], parts, moments, masses, turning, radii, fixed, numbers, _numbers(given[6])


def _hardness(strength, both, r):
    """How hard two magnets push that touch: like (distance/r)^-12, and as strongly as they attract each other at most when
    their middles are r = both radii apart."""
    return strength * abs(both) / r ** 3 / 2


def _magnets_field(state, given, points):
    """Both parts of the field at each point in the plane."""
    places, parts, _, _, _, radii, _, (strength, _, field_x, field_y), _ = _magnets(state, given)
    points, out = _numbers(points), array("d")
    for k in range(0, len(points), 2):
        bx, by = field_x, field_y
        for (x, y), (px, py), r in zip(places, parts, radii):
            dx, dy = points[k] - x, points[k + 1] - y
            r2 = max(dx * dx + dy * dy, r * r / 4)
            r5, along = strength / r2 ** 2.5, 3 * (px * dx + py * dy)
            bx += r5 * (along * dx - r2 * px)
            by += r5 * (along * dy - r2 * py)
        out.extend((bx, by))
    return out.tobytes()


def _magnets_energy(state, given):
    places, parts, moments, _, _, radii, _, (strength, _, field_x, field_y), _ = _magnets(state, given)
    total = -sum(px * field_x + py * field_y for px, py in parts)
    for i, ((x, y), (px, py)) in enumerate(zip(places, parts)):
        for j in range(i):
            dx, dy, (qx, qy) = x - places[j][0], y - places[j][1], parts[j]
            r2, wide = dx * dx + dy * dy, radii[i] + radii[j]
            total += strength * (px * qx + py * qy - 3 * (px * dx + py * dy) * (qx * dx + qy * dy) / r2) / r2 ** 1.5
            if r2 < (2.5 * wide) ** 2:
                total += _hardness(strength, moments[i] * moments[j], wide) * (wide * wide / r2) ** 6
    return total


def _run_magnets(state, given, duration, accuracy, budget):
    """The state has x, y and the angle of each magnet, and then how fast these change. given has the moments, masses,
    moments of inertia, radii, and which are fixed (1 stays in its place, 2 doesn't turn either), then (strength, drag, both
    parts of a field from outside), and the walls."""
    s = list(_numbers(state))
    _, _, moments, masses, turning, radii, fixed, (strength, drag, field_x, field_y), box = _magnets(state, given)
    n = len(moments)
    x, v = s[:3 * n], s[3 * n:]

    def pull():
        """(forces and torques, square of the shortest time in which much changes)."""
        parts = [(m * floats.cos(x[3 * k + 2]), m * floats.sin(x[3 * k + 2])) for k, m in enumerate(moments)]
        f, quickest = [], 0.0
        for i, (px, py) in enumerate(parts):
            fx, fy, torque = 0.0, 0.0, px * field_y - py * field_x
            most = abs(moments[i]) * floats.hypot(field_x, field_y) / turning[i]
            for j, (qx, qy) in enumerate(parts):
                if j == i:
                    continue
                dx, dy, wide = x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], radii[i] + radii[j]
                r2 = dx * dx + dy * dy
                r5, a, b = strength / r2 ** 2.5, px * dx + py * dy, qx * dx + qy * dy
                hard = 0.0
                if r2 < (2.5 * wide) ** 2:
                    hard = 12 * _hardness(strength, moments[i] * moments[j], wide) * (wide * wide / r2) ** 6 / r2
                w = 3 * r5 * (px * qx + py * qy - 5 * a * b / r2) + hard
                fx += 3 * r5 * (a * qx + b * px) + w * dx
                fy += 3 * r5 * (a * qy + b * py) + w * dy
                torque += px * r5 * (3 * b * dy - r2 * qy) - py * r5 * (3 * b * dx - r2 * qx)
                size = abs(moments[i] * moments[j]) * r5
                most = max(most, 12 * (size + hard) * (1 / masses[i] + 1 / masses[j]) + 2 * size * r2 * (1 / turning[i] + 1 / turning[j]))
            f += [fx, fy, torque]
            quickest = max(quickest, most)
        return f, 1 / quickest if quickest else INFINITE
    free = [not fixed[k // 3] or fixed[k // 3] == 1 and k % 3 == 2 for k in range(3 * n)]
    heavy = [(turning if k % 3 == 2 else masses)[k // 3] for k in range(3 * n)]
    f, slow = pull()
    clock = _Clock(duration, budget)
    while True:
        h = clock.step(accuracy * floats.sqrt(slow))
        if not h:
            break
        kept = floats.exp(-drag * h)
        for k in range(3 * n):
            if free[k]:
                v[k] = (v[k] + h / 2 * f[k] / heavy[k]) * kept
            if free[k] or k % 3 != 2:
                x[k] += h * v[k]
            if k % 3 != 2 and box and free[k]:
                low, high = box[2 * (k % 3)] + radii[k // 3], box[2 * (k % 3) + 1] - radii[k // 3]
                if x[k] < low:
                    x[k], v[k] = low, abs(v[k]) / 2
                if x[k] > high:
                    x[k], v[k] = high, -abs(v[k]) / 2
        f, slow = pull()
        v = [a + h / 2 * b / m if go else a for a, b, m, go in zip(v, f, heavy, free)]
        clock.took(h)
    return clock.done, array("d", x + v).tobytes()


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------

_HEAT = 0.025852                   # the voltage k*T/e at 300 K
_GAMMA = 1 - floats.sqrt(0.5)        # of the method: Alexander 1977, two stages, and it damps what is too fast for the steps
_PART = 11                         # numbers for each part: kind, three nodes, six values and its branch


def _wave(part, now, middle):
    """The voltage or current of a source. Jumps come from the middle of the step, so that they don't fall inside."""
    low, size, frequency, phase, shape = part[4:9]
    if not size:
        return low
    if shape == 0:
        return low + size * floats.sin(2 * floats.pi * (frequency * now + phase))
    turn = (frequency * (middle if shape == 1 else now) + phase) % 1
    if shape == 1:
        return low + (size if turn < 0.5 else -size)
    return low + size * (4 * turn if turn < 0.25 else 2 - 4 * turn if turn < 0.75 else 4 * turn - 4)


def _next_jump(parts, now):
    """When the next square wave jumps or triangle turns."""
    soon = INFINITE
    for part in parts:
        if part[0] in (3, 4) and part[5] and part[6] > 0 and part[8]:
            shift = 0.5 if part[8] == 2 else 0
            count = floats.floor(2 * (part[6] * now + part[7]) + shift + 1e-9) + 1
            soon = min(soon, ((count - shift) / 2 - part[7]) / part[6] - now)
    return soon


def _junction(v, before, heat, small):
    """A step of the voltage at a junction that isn't too long, as in SPICE."""
    critical = heat * floats.log(heat / (floats.sqrt(2) * small))
    if v > critical and abs(v - before) > 2 * heat:
        if before > 0:
            grown = 1 + (v - before) / heat
            return before + heat * floats.log(grown) if grown > 0 else critical
        return heat * floats.log(max(v / heat, 1e-300))
    return v


def _factors(a):
    """LU with pivots, in place. Returns the order of the rows."""
    n, order = len(a), list(range(len(a)))
    for k in range(n):
        best = max(range(k, n), key=lambda i: abs(a[i][k]))
        a[k], a[best], order[k], order[best] = a[best], a[k], order[best], order[k]
        if not a[k][k]:
            a[k][k] = 1e-300
        for i in range(k + 1, n):
            if a[i][k]:
                f = a[i][k] = a[i][k] / a[k][k]
                for j in range(k + 1, n):
                    a[i][j] -= f * a[k][j]
    return order


def _solved(a, order, b):
    n, x = len(a), [b[k] for k in order]
    for i in range(n):
        x[i] -= sum(a[i][j] * x[j] for j in range(i))
    for i in range(n - 1, -1, -1):
        x[i] = (x[i] - sum(a[i][j] * x[j] for j in range(i + 1, n))) / a[i][i]
    return x


class _Circuit:
    def __init__(self, parts, nodes, branches):
        self.parts, self.nodes, self.size = parts, nodes, nodes + branches
        self.bent = any(p[0] in (5, 6, 7, 8) for p in parts)       # not linear
        self.kept = None                  # the step of the factors, when they can be used again
        self.modes = [0] * len(parts)     # of amplifiers: at the highest voltage, the lowest, or between

    def stage(self, z, old, now, middle, gh):
        """The voltages and currents after a step gh, where memories were old. None if that isn't found."""
        size, parts = self.size, self.parts
        guess = [[self.across(p, z), 0.0] for p in parts]
        for k, p in enumerate(parts):
            if p[0] == 6:
                b, c, e = (self.at(z, p[i]) for i in (1, 2, 3))
                guess[k] = [p[4] * (b - e), p[4] * (b - c)]
        for turn in range(80):
            fresh = self.bent or self.kept != gh
            a, b = [[0.0] * size for _ in range(size)] if fresh else None, [0.0] * size
            settled = True

            def add(i, j, v):
                if fresh and i >= 0 and j >= 0:
                    a[i][j] += v

            def flow(i, j, v):                    # a current from node i to node j, inside of a part
                if i >= 0:
                    b[i] -= v
                if j >= 0:
                    b[j] += v

            def leads(i, j, g):
                add(i, i, g), add(j, j, g), add(i, j, -g), add(j, i, -g)

            for k, p in enumerate(parts):
                kind, i, j, m, row = int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[10])
                row = self.nodes + row if row >= 0 else -1
                if row >= 0 and kind != 8:        # its current is unknown
                    add(i, row, 1), add(j, row, -1)
                if kind == 0:
                    leads(i, j, 1 / p[4])
                elif kind == 1:
                    leads(i, j, p[4] / gh), flow(i, j, -p[4] / gh * old[k])
                elif kind == 2:
                    add(row, i, 1), add(row, j, -1), add(row, row, -p[4] / gh)
                    b[row] -= p[4] / gh * old[k]
                    if m >= 0:
                        add(row, self.nodes + int(parts[m][10]), -p[5] / gh)
                        b[row] -= p[5] / gh * old[m]
                elif kind == 3:
                    add(row, j, 1), add(row, i, -1), add(row, row, p[9])
                    b[row] += _wave(p, now, middle)
                elif kind == 4:
                    flow(i, j, _wave(p, now, middle))
                elif kind == 5:
                    small, heat, limit = p[4:7]
                    want = self.across(p, z)
                    v = _junction(want, guess[k][0], heat, small)
                    if limit:                     # it breaks through at -limit
                        v = -limit - _junction(-limit - v, -limit - guess[k][0], heat, small)
                    settled = settled and abs(v - want) < 1e-6
                    guess[k][0] = v
                    i_, g = self.diode(p, v)
                    leads(i, j, g), flow(i, j, i_ - g * v)
                elif kind == 6:
                    sign, small, forward, back = p[4:8]
                    base, c, e = (self.at(z, n) for n in (i, j, m))
                    want = sign * (base - e), sign * (base - c)
                    be, bc = (_junction(w, g, _HEAT, small) for w, g in zip(want, guess[k]))
                    settled = settled and abs(be - want[0]) < 1e-6 and abs(bc - want[1]) < 1e-6
                    guess[k] = [be, bc]
                    f, r = (small * floats.exp(v / _HEAT) for v in (be, bc))
                    gf, gr = f / _HEAT + 1e-12, r / _HEAT + 1e-12
                    f, r = f - small + 1e-12 * be, r - small + 1e-12 * bc
                    ib, ic = f / forward + r / back, f - r * (1 + 1 / back)
                    # How both change with the voltages from base to emitter and from base to collector.
                    for n, i_, x, y in ((i, ib, gf / forward, gr / back), (j, ic, gf, -gr * (1 + 1 / back))):
                        add(n, i, x + y), add(n, m, -x), add(n, j, -y), add(m, i, -x - y), add(m, m, x), add(m, j, y)
                        flow(n, m, sign * (i_ - x * be - y * bc))
                elif kind == 7:
                    sign, strong, start = p[4:7]
                    gate, d, s = (self.at(z, n) for n in (i, j, m))
                    if sign * (d - s) < 0:
                        j, m, d, s = m, j, s, d
                    i_, gm, gd = self.channel(sign * (gate - s), sign * (d - s), strong, start)
                    leads(j, m, gd), add(j, i, gm), add(j, m, -gm), add(m, i, -gm), add(m, m, gm)
                    flow(j, m, sign * (i_ - gm * sign * (gate - s) - gd * sign * (d - s)))
                elif kind == 8:
                    quick, slew, limit = p[4:7]
                    apart = self.at(z, i) - self.at(z, j)
                    f = floats.tanh(max(-20.0, min(20.0, quick * apart / slew)))
                    there = old[k] + gh * slew * f
                    mode = 1 if there > limit else -1 if there < -limit else 0
                    if mode * self.modes[k] < 0:           # not from one end to the other at once
                        mode, apart, there, f = 0, 0.0, old[k], 0.0
                    settled = settled and mode == self.modes[k]
                    self.modes[k] = mode
                    add(m, row, -1), add(row, m, 1)
                    if mode:
                        b[row] += mode * limit
                    else:
                        g = gh * quick * (1 - f * f)
                        add(row, i, -g), add(row, j, g)
                        b[row] += there - g * apart
                elif kind == 9:
                    if p[4]:
                        add(row, i, 1), add(row, j, -1), add(row, row, -1e-3)
                    else:
                        add(row, i, -1e-9), add(row, j, 1e-9), add(row, row, 1)
            if fresh:
                self.order, self.matrix, self.kept = _factors(a), a, None if self.bent else gh
            new = _solved(self.matrix, self.order, b)
            if any(v != v for v in new):
                return None
            size_ = max((abs(v) for v in new[:self.nodes]), default=0.0)
            near = all(abs(v - w) <= 1e-6 * size_ + 1e-9 for v, w in zip(new[:self.nodes], z))
            z = new
            if not self.bent or near and settled and turn:
                return z
        return None

    def at(self, z, node):
        return z[int(node)] if node >= 0 else 0.0

    def across(self, p, z):
        return self.at(z, p[1]) - self.at(z, p[2])

    @staticmethod
    def diode(p, v):
        """The current through a diode, and how it changes with the voltage."""
        small, heat, limit = p[4:7]
        e = small * floats.exp(v / heat)
        i, g = e - small + 1e-9 * v, e / heat + 1e-9
        if limit:
            e = small * floats.exp(-(v + limit) / heat)
            i, g = i - e, g + e / heat
        return i, g

    @staticmethod
    def channel(gate, along, strong, start):
        """The current through a field effect transistor, and how it changes with both voltages."""
        over = gate - start
        if over <= 0:
            return 1e-9 * along, 0.0, 1e-9
        if along < over:
            return strong * (over - along / 2) * along + 1e-9 * along, strong * along, strong * (over - along) + 1e-9
        return strong * over * over / 2 + 1e-9 * along, strong * over, 1e-9

    def memories(self, z, old):
        """What the parts keep: voltages of capacitors, currents of coils, and voltages after amplifiers."""
        new = []
        for p, v in zip(self.parts, old):
            kind = p[0]
            new.append(self.across(p, z) if kind == 1 else z[self.nodes + int(p[10])] if kind == 2 else self.at(z, p[3]) if kind == 8 else v)
        return new

    def currents(self, z, before, old, gh, now, middle):
        """Two for each part: from its first to its second node, or into the first and the second of a transistor."""
        out = []
        for k, p in enumerate(self.parts):
            kind, v, two = p[0], self.across(p, z), 0.0
            if kind == 0:
                one = v / p[4]
            elif kind == 1:
                one = p[4] * (v - old[k]) / gh
            elif kind == 4:
                one = _wave(p, now, middle)
            elif kind == 5:
                one = self.diode(p, v)[0]
            elif kind == 6:
                b, c, e = (self.at(z, p[n]) for n in (1, 2, 3))
                f, r = (p[5] * (floats.exp(p[4] * x / _HEAT) - 1) for x in (b - e, b - c))
                one, two = p[4] * (f / p[6] + r / p[7]), p[4] * (f - r * (1 + 1 / p[7]))
            elif kind == 7:
                g, d, s = (p[4] * self.at(z, p[n]) for n in (1, 2, 3))
                i = self.channel(g - min(d, s), abs(d - s), p[5], p[6])[0]
                one, two = 0.0, p[4] * (i if d >= s else -i)
            else:
                one = z[self.nodes + int(p[10])]
            out += [one, two]
        return out


def _run_circuit(state, parts, nodes, branches, start, duration, longest, accuracy, budget):
    """state: the voltages of all nodes, the currents of all branches, what each part keeps, two currents for each part, and
    the length of the last step."""
    numbers, rows = _numbers(state), _numbers(parts)
    rows = [rows[k:k + _PART].tolist() for k in range(0, len(rows), _PART)]
    circuit, size, many = _Circuit(rows, nodes, branches), nodes + branches, len(rows)
    z, old, currents = numbers[:size].tolist(), numbers[size:size + many].tolist(), numbers[size + many:-1].tolist()
    for k, p in enumerate(rows):
        if p[0] == 8:
            circuit.modes[k] = 1 if old[k] >= p[6] else -1 if old[k] <= -p[6] else 0
    clock, shortest, level = _Clock(duration, budget), 1e-9 * longest, 0
    if numbers[-1] > 0:
        level = max(0, min(30, round(floats.log2(longest / numbers[-1]))))
    again = (1 - _GAMMA) / _GAMMA
    while True:
        now = start + clock.done
        most = min(longest * 0.5 ** level, max(_next_jump(rows, now), 1e-12 * longest))
        h = clock.step(most)
        if not h:
            break
        halved = False
        while True:
            gh, middle, factor = _GAMMA * h, now + h / 2, 0.0
            one = circuit.stage(z, old, now + gh, middle, gh)
            two = None
            if one is not None:
                first = circuit.memories(one, old)
                half = [a + again * (b - a) for a, b in zip(old, first)]
                two = circuit.stage(one, half, now + h, middle, gh)
            if two is not None:
                last = circuit.memories(two, old)
                wrong = [abs(c - a - (b - a) / _GAMMA) for a, b, c in zip(old, first, last)]
                high = max(max(map(abs, two[:nodes]), default=0.0), max(map(abs, z[:nodes]), default=0.0))
                strong = max((max(abs(a), abs(b)) for a, b, p in zip(old, last, rows) if p[0] == 2), default=0.0)
                factor = 0.0
                for e, p in zip(wrong, rows):
                    if p[0] in (1, 2) and e:
                        factor = max(factor, e / (accuracy * (strong if p[0] == 2 else high)))
                if factor <= 1 or h <= shortest:
                    break
            elif h <= shortest:                   # there is no answer, so it stays as it was
                last, two = old, z
                break
            h, halved, clock.last = h / 2, True, False
        currents = circuit.currents(two, z, half if two is not z else old, gh, now + h, middle)
        z, old = two, last
        clock.took(h)
        if halved:
            level = max(level, floats.ceil(floats.log2(longest / h) - 1e-9))
        elif factor < 0.2 and level > 0:
            level -= 1
    return clock.done, array("d", z + old + currents + [longest * 0.5 ** level]).tobytes()

# ---------------------------------------------------------------------------
# Solids
# ---------------------------------------------------------------------------

def _close_pairs(x, dims, reach):
    """All pairs that are closer than reach, in order."""
    cells, found = {}, []
    for i in range(len(x) // dims):
        cells.setdefault(tuple(floats.floor(a / reach) for a in x[i * dims:i * dims + dims]), []).append(i)
    around = [(a, b, c)[:dims] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in ((-1, 0, 1) if dims == 3 else (0,))]
    for home, mine in cells.items():
        others = [j for step in around for j in cells.get(tuple(a + b for a, b in zip(home, step)), ())]
        for i in mine:
            for j in others:
                if i < j and sum((x[i * dims + d] - x[j * dims + d]) ** 2 for d in range(dims)) < reach * reach:
                    found.append((i, j))
    return sorted(found)


def _neighbors(dims, reach, room):
    """A function that gives the pairs, and looks for them again once something moved further than room/2."""
    then, pairs = [], []

    def of(x):
        if not then or max(sum((x[i + d] - then[i + d]) ** 2 for d in range(dims)) for i in range(0, len(x), dims)) > room * room / 4:
            then[:], pairs[:] = x, _close_pairs(x, dims, reach + room)
        return pairs
    return of


def _solid(given):
    masses, fixed, bonds, numbers = given
    bonds = _numbers(bonds).tolist()
    return _numbers(masses).tolist(), _numbers(fixed).tolist(), [bonds[k:k + 5] for k in range(0, len(bonds), 5)], numbers


def _run_solid(state, given, duration, accuracy, budget):
    """Points in a plane with bonds: two points, the length at rest now, that at the start, and the stiffness, 0 once it broke."""
    masses, fixed, bonds, (damping, yields, breaks, gravity, drag, floor, friction, spacing, hard, loose) = _solid(given)
    n, state = len(masses), _numbers(state).tolist()
    x, v, hold, stiffest = state[:2 * n], state[2 * n:], [0.0] * n, hard
    for i, j, _, _, k in bonds:
        hold[int(i)] += k
        hold[int(j)] += k
        stiffest = max(stiffest, k)
    loose = bool(loose) or any(not b[4] for b in bonds)       # can parts touch each other?
    quick = max((((hold[i] + (3 * stiffest if loose else 0)) / masses[i]) for i in range(n) if not fixed[i]), default=0)
    most = accuracy / floats.sqrt(quick) if quick else INFINITE
    if damping and quick:
        most = min(most, 0.4 / (damping * quick))
    touch = 0.9 * spacing
    near = _neighbors(2, touch, 0.3 * spacing)

    def pull():
        nonlocal loose
        f = [0.0] * (2 * n)

        def push(i, j, a, dx, dy):
            f[i] += a * dx
            f[i + 1] += a * dy
            f[j] -= a * dx
            f[j + 1] -= a * dy
        for b in bonds:
            if not b[4]:
                continue
            i, j = 2 * int(b[0]), 2 * int(b[1])
            dx, dy = x[j] - x[i], x[j + 1] - x[i + 1]
            r = floats.sqrt(dx * dx + dy * dy)
            if r > (1 + breaks) * b[3]:
                b[4], loose = 0.0, True
                continue
            bent = (r - b[2]) / b[3]
            if abs(bent) > yields:                # it stays like that
                b[2] += (bent - yields if bent > 0 else bent + yields) * b[3]
                b[2] = max(b[2], 0.3 * b[3])
            rate = (dx * (v[j] - v[i]) + dy * (v[j + 1] - v[i + 1])) / r
            push(i, j, b[4] * (r - b[2] + damping * rate) / r, dx, dy)
        for i, j in near(x) if loose else ():
            i, j = 2 * i, 2 * j
            dx, dy = x[j] - x[i], x[j + 1] - x[i + 1]
            r2 = dx * dx + dy * dy
            if 0 < r2 < touch * touch:
                r = floats.sqrt(r2)
                rate = (dx * (v[j] - v[i]) + dy * (v[j + 1] - v[i + 1])) / r
                push(i, j, min(0.0, stiffest * (r - touch) + 0.3 * floats.sqrt(stiffest * masses[i // 2]) * rate) / r, dx, dy)
        return f

    def kick(h):
        for i in range(n):
            if not fixed[i]:
                v[2 * i] += h * f[2 * i] / masses[i]
                v[2 * i + 1] += h * (f[2 * i + 1] / masses[i] - gravity)
    f, clock = pull(), _Clock(duration, budget)
    while True:
        h = clock.step(most)
        if not h:
            break
        kick(h / 2)
        kept = floats.exp(-drag * h)
        for i in range(n):
            a, b = 2 * i, 2 * i + 1
            if not fixed[i]:
                v[a] *= kept
                v[b] *= kept
            x[a] += h * v[a]
            x[b] += h * v[b]
            if not fixed[i] and x[b] < floor:
                x[b] = floor
                if v[b] < 0:
                    down, across = -v[b], abs(v[a])
                    v[b] = 0.0
                    v[a] *= max(0.0, 1 - friction * down / across) if across else 0
        f = pull()
        kick(h / 2)
        clock.took(h)
    return clock.done, array("d", x + v).tobytes(), array("d", [a for b in bonds for a in b]).tobytes()


def _solid_stress(state, given, density):
    """The strongest pull at each point, or push if that is below 0."""
    masses, _, bonds, _ = _solid(given)
    x, n = _numbers(state), len(masses)
    all_, out = [[0.0, 0.0, 0.0] for _ in range(n)], array("d")
    for i, j, rest, _, k in bonds:
        i, j = int(i), int(j)
        dx, dy = x[2 * j] - x[2 * i], x[2 * j + 1] - x[2 * i + 1]
        r = floats.sqrt(dx * dx + dy * dy)
        a = k * (r - rest) / r / 2
        for e in (all_[i], all_[j]):
            e[0] += a * dx * dx
            e[1] += a * dx * dy
            e[2] += a * dy * dy
    for (xx, xy, yy), m in zip(all_, masses):
        middle, half = (xx + yy) / 2, floats.hypot((xx - yy) / 2, xy)
        out.append((middle + half if middle >= 0 else middle - half) * density / m)
    return out.tobytes()


# ---------------------------------------------------------------------------
# Cloth
# ---------------------------------------------------------------------------

def _run_cloth(state, masses, fixed, links, faces, wind, numbers, balls, duration, accuracy, budget):
    """Points in space with links: two points, the length (below 0 once it tore), how soft it is, and 1 if it can tear. After Macklin,
    Mueller and Chentanez, "XPBD", with many short steps. A ball is its center, its radius and its velocity. Here accuracy is the longest step, as a time."""
    air, drag, gravity, floor, tears, friction = numbers
    state, masses, fixed, links, faces, balls = (_numbers(v).tolist() for v in (state, masses, fixed, links, faces, balls))
    n, links = len(masses), [links[k:k + 5] for k in range(0, len(links), 5)]
    faces = [[3 * int(p) for p in faces[k:k + 3]] for k in range(0, len(faces), 3)]
    x, v, light = state[:3 * n], state[3 * n:], [0.0 if f else 1 / m for m, f in zip(masses, fixed)]
    clock = _Clock(duration, budget)
    while True:
        h = clock.step(accuracy)
        if not h:
            break
        f = [0.0] * (3 * n)
        for p in faces if air > 0 else ():        # the air pushes on each triangle across it, by how fast it comes
            a, b = ([x[p[k] + d] - x[p[0] + d] for d in range(3)] for k in (1, 2))
            rel = [wind[d] - (v[p[0] + d] + v[p[1] + d] + v[p[2] + d]) / 3 for d in range(3)]
            across = a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
            twice = floats.sqrt(sum(c * c for c in across))     # of the area
            if twice:
                come = sum(r * c for r, c in zip(rel, across)) / twice
                push = air / 2 * come * abs(come) / 2 / 3
                for q in p:
                    for d in range(3):
                        f[q + d] += push * across[d]
        kept = floats.exp(-drag * h)
        for k in range(3 * n):
            if light[k // 3]:
                v[k] = (v[k] + h * (f[k] * light[k // 3] - (gravity if k % 3 == 2 else 0))) * kept
        to = [a + h * b for a, b in zip(x, v)]
        for link in links:
            i, j, rest, soft, can = link
            i, j = int(i), int(j)
            w = light[i] + light[j]
            if rest <= 0 or not w:
                continue
            way = [to[3 * j + d] - to[3 * i + d] for d in range(3)]
            r = floats.sqrt(sum(a * a for a in way))
            if not r:
                continue
            if can and r > (1 + tears) * rest:
                link[2] = -rest
                continue
            g = (r - rest) / (w + soft / (h * h)) / r
            for d in range(3):
                to[3 * i + d] += g * light[i] * way[d]
                to[3 * j + d] -= g * light[j] * way[d]
        for k in range(0, len(balls), 7):
            balls[k:k + 3] = [a + h * b for a, b in zip(balls[k:k + 3], balls[k + 4:k + 7])]
        for i in range(n):
            if not light[i]:
                continue
            p, start = to[3 * i:3 * i + 3], x[3 * i:3 * i + 3]

            def stop(out, deep, speed):
                """Out of what is in the way, and slower along it."""
                moved = [a + deep * b for a, b in zip(p, out)]
                go = [a - b - h * c for a, b, c in zip(moved, start, speed)]
                up = sum(a * b for a, b in zip(go, out))
                go = [a - up * b for a, b in zip(go, out)]
                along = floats.sqrt(sum(a * a for a in go))
                back = min(1.0, friction * deep / along) if along else 0
                return [a - back * b for a, b in zip(moved, go)]
            for k in range(0, len(balls), 7):
                way = [a - b for a, b in zip(p, balls[k:k + 3])]
                r = floats.sqrt(sum(a * a for a in way))
                if 0 < r < balls[k + 3]:
                    p = stop([a / r for a in way], balls[k + 3] - r, balls[k + 4:k + 7])
            if p[2] < floor:
                p = stop([0.0, 0.0, 1.0], floor - p[2], (0.0, 0.0, 0.0))
            to[3 * i:3 * i + 3] = p
        v = [(a - b) / h if light[k // 3] else c for k, (a, b, c) in enumerate(zip(to, x, v))]
        x = to
        clock.took(h)
    return clock.done, array("d", x + v).tobytes(), array("d", [a for link in links for a in link]).tobytes()


# ---------------------------------------------------------------------------
# Atoms
# ---------------------------------------------------------------------------

_FAR = 2.5                         # where the force ends
_END = 24 * (2 * _FAR ** -12 - _FAR ** -6) / _FAR
_LEAST = 4 * (_FAR ** -12 - _FAR ** -6)


def _between(r2):
    """(the force for each unit of distance, the energy) of two atoms: Lennard-Jones, changed a little so that both go to 0 at _FAR."""
    near = max(r2, 0.5)
    r, t = floats.sqrt(near), 1 / near ** 3
    return (24 * (2 * t * t - t) / r - _END) / r, 4 * (t * t - t) - _LEAST + (r - _FAR) * _END


def _run_atoms(state, dims, box, gravity, temperature, bath, held, duration, accuracy, budget):
    """All masses, sizes and energies are 1. Here accuracy is the longest step, as a time."""
    state, box = _numbers(state).tolist(), _numbers(box)
    half = len(state) // 2
    x, v, near = state[:half], state[half:], _neighbors(dims, _FAR, 0.4)
    free = [held < 0 or k // dims != held for k in range(half)]

    def pull():
        f = [-gravity if k % dims == dims - 1 else 0.0 for k in range(half)]
        for i, j in near(x):
            way = [x[i * dims + d] - x[j * dims + d] for d in range(dims)]
            r2 = sum(a * a for a in way)
            if r2 < _FAR * _FAR:
                push = _between(r2)[0]
                for d in range(dims):
                    f[i * dims + d] += push * way[d]
                    f[j * dims + d] -= push * way[d]
        return f
    f, clock = pull(), _Clock(duration, budget)
    while True:
        h = clock.step(accuracy)
        if not h:
            break
        for k in range(half):
            if free[k]:
                v[k] += h / 2 * f[k]
            x[k] += h * v[k]
            low, high = box[2 * (k % dims)] + 0.5, box[2 * (k % dims) + 1] - 0.5
            if x[k] < low:
                x[k], v[k] = min(2 * low - x[k], high), abs(v[k])
            if x[k] > high:
                x[k], v[k] = max(2 * high - x[k], low), -abs(v[k])
        f = pull()
        v = [a + h / 2 * b if go else a for a, b, go in zip(v, f, free)]
        twice = sum(a * a for a in v)
        if bath > 0 and twice > 0:                # it gets closer to the temperature around it, as in Berendsen's method
            by = floats.sqrt(max(0.25, min(4.0, 1 + h * bath * (temperature / (twice / half) - 1))))
            v = [a * by if go else a for a, go in zip(v, free)]
        clock.took(h)
    return clock.done, array("d", x + v).tobytes()


def _atoms_around(state, dims):
    """For each atom its energy, how many are next to it, and the sum of exp(6i*angle) for those."""
    x = _numbers(state)
    out = array("d", [0.0]) * (4 * (len(x) // 2 // dims))
    for i, j in _close_pairs(x[:len(x) // 2], dims, _FAR):
        way = [x[j * dims + d] - x[i * dims + d] for d in range(dims)]
        r2 = sum(a * a for a in way)
        half, turn = _between(r2)[1] / 2, 6 * floats.atan2(way[1], way[0])
        for k in (4 * i, 4 * j):
            out[k] += half
            if r2 < 1.5 ** 2:
                out[k + 1] += 1
                out[k + 2] += floats.cos(turn)
                out[k + 3] += floats.sin(turn)
    return out.tobytes()


# ---------------------------------------------------------------------------
# Equations that the user wrote
# ---------------------------------------------------------------------------

def _guarded(f):
    """f, but NaN where it has no value, as in C++."""
    def safe(*x):
        try:
            y = f(*x)
            return y if not isinstance(y, complex) else floats.nan
        except (ValueError, OverflowError, ZeroDivisionError):
            return floats.nan
    return safe


def _divided(a, b):
    return a / b if b else floats.nan if not a or a != a else floats.copysign(floats.inf, a) * floats.copysign(1, b)


def _exp(a):
    return floats.exp(a) if a < 709.7 else floats.inf if a == a else a


# What a step can do: the names in cpp/simulate_rules.cpp, in the same order, and how Python writes them.
RULE_STEPS = {
    "+": "{a} + {b}", "-": "{a} - {b}", "*": "{a} * {b}", "/": "divided({a}, {b})", "**": "power({a}, {b})", "neg": "-{a}",
    "sqrt": None, "exp": None, "ln": None, "log": None, "sin": None, "cos": None, "tan": None, "asin": None, "acos": None, "atan": None,
    "sinh": None, "cosh": None, "tanh": None, "asinh": None, "acosh": None, "atanh": None, "abs": "abs({a})",
    "sign": "(({a} > 0) - ({a} < 0))", "floor": None, "atan2": "atan2({a}, {b})", "min": "({b} if {b} < {a} else {a})",
    "max": "({b} if {b} > {a} else {a})", "<": "(1.0 if {a} < {b} else 0.0)", "choose": "({b} if {a} else {c})", "erf": None}
_RULE_CALLS = dict({name: _guarded(getattr(floats, {"ln": "log", "log": "log10"}.get(name, name))) for name in RULE_STEPS
                    if name.isalpha() and hasattr(floats, {"ln": "log"}.get(name, name))}, divided=_divided,
                   power=_guarded(floats.pow), exp=_exp, atan2=floats.atan2)
_written_rules = {}


def _rule_function(made, inputs):
    """The steps as a function in Python: f(time, state, values) gives the outputs."""
    steps, still, values, outputs, _ = made
    key = steps, outputs, inputs
    if key not in _written_rules:
        ways = [text or name + "({a})" for name, text in RULE_STEPS.items()]
        rows, ends = [int(v) for v in _numbers(steps)], [int(v) for v in _numbers(outputs)]
        lines = ["def f(v):"]
        lines += [f" v[{inputs + k}] = " + ways[rows[4 * k]].format(a=f"v[{rows[4 * k + 1]}]", b=f"v[{rows[4 * k + 2]}]", c=f"v[{rows[4 * k + 3]}]")
                  for k in range(len(rows) // 4)]
        lines.append(" return [" + ", ".join(f"v[{k}]" for k in ends) + "]")
        found = dict(_RULE_CALLS)
        exec("\n".join(lines), found)               # only numbers and the names above are in it
        if len(_written_rules) > 50:
            _written_rules.clear()
        _written_rules[key] = found["f"], len(rows) // 4
    f, count = _written_rules[key]
    rest = _numbers(values).tolist() + [0.0] * count
    return lambda time, state: f([time, *state] + rest)


def _rule_values(made, time, state):
    state = _numbers(state)
    return array("d", _rule_function(made, 1 + len(state) + len(made[2]) // 8)(time, state)).tobytes()


_RULE_AT = 0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1
_RULE_PART = ((), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9), (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
         (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656), (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
_RULE_WRONG = 71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40


def _run_rules(made, time_, state, flags, duration, accuracy, first, budget):
    """Dormand and Prince's method of order 5, until an event happens. A flag is 0 if what an event looks at isn't below 0, 1 if it is and has
    happened, and 2 if it was from the start. The time is below 0 if it can't go on."""
    y, flags = _numbers(state).tolist(), _numbers(flags).tolist()
    n, groups = len(y), [int(v) for v in _numbers(made[4])]
    f = _rule_function(made, 1 + n + len(made[2]) // 8)

    def result(done, fired=-1):
        return done, array("d", y).tobytes(), array("d", flags).tobytes(), fired

    def rates(at, y):
        found = f(at, y)
        return found[:n], found[n:]

    def step(at, h):
        slopes = [slope]
        for s in range(1, 7):
            new = [a + h * sum([p * k[i] for p, k in zip(_RULE_PART[s], slopes)]) for i, a in enumerate(y)]
            slope_, seen = rates(at + _RULE_AT[s] * h, new)
            slopes.append(slope_)
        worst, start = 0.0, 0
        for end in groups:
            wrong = [sum([w * k[i] for w, k in zip(_RULE_WRONG, slopes)]) for i in range(start, end)]
            if not all(map(floats.isfinite, wrong + new[start:end])):
                return floats.inf, new, slope_, seen
            size, error = max(map(abs, y[start:end] + new[start:end])), h * max(map(abs, wrong))
            if error > 0:
                worst = max(worst, error / (accuracy * size + 1e-300))
            start = end
        return worst, new, slope_, seen
    if not n:
        return result(duration)
    slope, was = rates(time_, y)
    done, h, start = 0.0, min(first, duration) if first > 0 else duration, time.perf_counter()
    while done < duration * (1 - 1e-13):
        if done > 0 and 0 < budget < time.perf_counter() - start:
            break
        h = min(h, duration - done)
        wrong, new, slope_, seen = step(time_ + done, h)
        if not wrong <= 1:
            h *= max(0.1, 0.9 * wrong ** -0.2) if floats.isfinite(wrong) else 0.1
            if h < 1e-15 * max(duration, abs(time_ + done)):
                return result(-1.0)
            continue
        again = [k for k, v in enumerate(seen) if v < 0 and flags[k] == 1 and v < was[k]]
        if again or any(v < 0 and not flag for v, flag in zip(seen, flags)):
            if any(v < 0 and not flag for v, flag in zip(seen, flags)):
                low, high = 0.0, h
                for _ in range(60):
                    if not high - low > 1e-15 * h:
                        break
                    middle = (low + high) / 2
                    if any(v < 0 and not flag for v, flag in zip(step(time_ + done, middle)[3], flags)):
                        high = middle
                    else:
                        low = middle
                h = high
                _, new, slope_, seen = step(time_ + done, h)
                again = [k for k, v in enumerate(seen) if v < 0 and not flags[k]] or again
            y, done = new, min(duration, done + h)
            flags = [flag if v < 0 else 0.0 for v, flag in zip(seen, flags)]
            flags[again[-1]] = 1.0
            return result(done, again[-1])
        flags = [flag if v < 0 else 0.0 for v, flag in zip(seen, flags)]
        done = duration if h >= duration - done else done + h
        y, slope, was = new, slope_, seen
        h *= min(5.0, 0.9 * max(wrong, 1e-10) ** -0.2)
    return result(done)


# ---------------------------------------------------------------------------
# Around black holes, in the coordinates of Kerr and Schild with G = c = 1. A hole is (mass, spin, charge)
# ---------------------------------------------------------------------------

HOLE_NUMBERS = 10             # of each body: place, momentum, its clock, its mass, its energy, and is it gone?


def _hole_radius(a, x, y, z):
    b = x * x + y * y + z * z - a * a
    return floats.sqrt((b + floats.sqrt(b * b + 4 * a * a * z * z)) / 2)


def _horizon(mass, a, q):
    return mass + floats.sqrt(max(0.0, mass * mass - a * a - q * q))


def _hole_slopes(hole, s, mass, energy):
    (m, a, q), (x, y, z, px, py, pz, _) = hole, s
    r = _hole_radius(a, x, y, z)
    r2 = r * r
    below, d = r2 * r2 + a * a * z * z, r2 + a * a
    top = (2 * m * r - q * q) * r2
    f = top / below
    lx, ly, lz = (r * x + a * y) / d, (r * y - a * x) / d, z / r
    along = energy + lx * px + ly * py + lz * pz
    rate = energy + f * along                                 # of the time
    f_r = (6 * m * r2 - 2 * q * q * r) / below - top * 4 * r2 * r / (below * below)
    f_z = -top * 2 * a * a * z / (below * below)
    l_r = (x * px + y * py) / d - 2 * r * (lx * px + ly * py) / d - z * pz / r2
    out = [(p - f * along * way) / rate for p, way in ((px, lx), (py, ly), (pz, lz))]
    for rs, fs, here in ((x * r2 * r / below, 0, (r * px - a * py) / d), (y * r2 * r / below, 0, (a * px + r * py) / d), (z * r * d / below, f_z, pz / r)):
        out.append((along * along * (f_r * rs + fs) / 2 + f * along * (here + l_r * rs)) / rate)
    out.append(mass / rate)
    return out


def _hole_step(hole, s, slope, mass, energy, length, accuracy):
    """(how wrong it is, where it leads, how fast it changes there)."""
    slopes = [slope]
    try:
        for stage in range(1, 7):
            following = [v + length * sum([p * k[i] for p, k in zip(_RULE_PART[stage], slopes)]) for i, v in enumerate(s)]
            slopes.append(_hole_slopes(hole, following, mass, energy))
    except (ValueError, ZeroDivisionError, OverflowError):
        return INFINITE, s, slope
    wrong = [abs(length * sum([w * k[i] for w, k in zip(_RULE_WRONG, slopes)])) for i in range(6)]
    if not all(map(floats.isfinite, wrong + following)):
        return INFINITE, s, slope
    size = [floats.sqrt(sum([v * v for v in following[k:k + 3]])) for k in (0, 3)]
    return max(max(wrong[:3]) / size[0], max(wrong[3:]) / size[1]) / accuracy, following, slopes[-1]


def _longer(wrong):
    return min(5.0, max(0.1, 0.9 * max(wrong, 1e-10) ** -0.2)) if wrong < INFINITE else 0.1


def _hole_momentum(hole, place, velocity, mass):
    x, v, (m, a, q) = _numbers(place), _numbers(velocity), hole
    r = _hole_radius(a, *x)
    across = max(floats.hypot(x[0], x[1]), 1e-9 * r)
    cosine = x[2] / r
    sine2 = max(1 - cosine * cosine, 1e-18)
    sine, sigma, extra, d = floats.sqrt(sine2), r * r + a * a * cosine * cosine, 2 * m * r - q * q, r * r + a * a
    delta = d - extra
    big = d * d - a * a * delta * sine2
    below = r ** 4 + a * a * x[2] * x[2]
    dr = [x[0] * r ** 3 / below, x[1] * r ** 3 / below, x[2] * r * d / below]
    flat = 1 / (across * across) if across > 1e-8 * r else 0
    phi = [-x[1] * flat, x[0] * flat, 0]
    theta = [-((k == 2) - cosine * dr[k]) / (r * sine) for k in range(3)]
    vp = (v[1] * x[0] - v[0] * x[1]) / across
    vr = sum(p * w for p, w in zip(v, dr)) / floats.sqrt(sum(w * w for w in dr))
    vt = sum(p * w for p, w in zip(v, theta)) / floats.sqrt(sum(w * w for w in theta))
    if not flat:
        vt = vp = 0.0
    gamma = mass / floats.sqrt(1 - sum(w * w for w in v)) if mass > 0 else 1.0
    turning = gamma * vp * floats.sqrt(big / sigma) * sine
    energy = gamma * floats.sqrt(sigma * delta / big) + a * extra / big * turning
    pr = gamma * vr * floats.sqrt(sigma / delta) + energy * extra / delta - turning * a * (1 / delta - 1 / d)
    pt = gamma * vt * floats.sqrt(sigma)
    out = [pr * dr[k] + pt * theta[k] + turning * phi[k] for k in range(3)]
    if not flat:
        out[:2] = gamma * v[0], gamma * v[1]
    return array("d", out + [energy]).tobytes()


def _run_hole(hole, state, duration, accuracy):
    state, end = _numbers(state), 0.3 * _horizon(*hole)
    for start in range(0, len(state), HOLE_NUMBERS):
        *s, mass, energy, gone = state[start:start + HOLE_NUMBERS]
        if gone:
            continue
        slope, done, length = _hole_slopes(hole, s, mass, energy), 0.0, duration
        for _ in range(1000000):
            if done >= duration * (1 - 1e-13):
                break
            length = min(length, duration - done)
            wrong, following, slope_ = _hole_step(hole, s, slope, mass, energy, length, accuracy)
            if wrong <= 1:
                done, s, slope = done + length, following, slope_
                if _hole_radius(hole[1], *s[:3]) < end:
                    gone = 1.0
                    break
            length *= _longer(wrong)
        state[start:start + HOLE_NUMBERS] = array("d", [*s, mass, energy, gone])
    return state.tobytes()


def _see_disk(view, first, last):
    spin, inclination, distance, pixel, columns, rows, inner, outer, accuracy = view
    hole = 1.0, -spin, 0.0                                    # light goes the same way back if the hole spins the other way
    edge, sine, cosine = 1.001 * _horizon(*hole), floats.sin(inclination), floats.cos(inclination)
    at, out = array("d", [distance * sine, 0, distance * cosine]), array("d")
    for row in range(first, last):
        for column in range(columns):
            right, up = (column + 0.5 - columns / 2) * pixel / distance, (row + 0.5 - rows / 2) * pixel / distance
            size = floats.sqrt(1 + right * right + up * up)
            v = array("d", [(-sine - up * cosine) / size, right / size, (-cosine + up * sine) / size])
            *p, energy = _numbers(_hole_momentum(hole, at.tobytes(), v.tobytes(), 0.0))
            out.extend(_seen_there(hole, [*at, *p, 0.0], energy, distance, edge, inner, outer, accuracy))
    return out.tobytes()


def _seen_there(hole, s, energy, distance, edge, inner, outer, accuracy):
    turning, passed, length = s[1] * s[3] - s[0] * s[4], 0.0, distance / 4
    slope, a = _hole_slopes(hole, s, 0.0, energy), -hole[1]
    for _ in range(2000):
        wrong, following, slope_ = _hole_step(hole, s, slope, 0.0, energy, length, accuracy)
        if not wrong <= 1:
            length *= _longer(wrong)
            continue
        if (s[2] > 0) != (following[2] > 0):                  # through the plane of the disk
            low, high, z_low, z_high = 0.0, length, s[2], following[2]
            for again in range(12):
                part = (low + high) / 2 if again % 4 == 3 else low + (high - low) * z_low / (z_low - z_high)
                hit = _hole_step(hole, s, slope, 0.0, energy, part, accuracy)[1]
                if abs(hit[2]) < 1e-7:
                    break
                if (hit[2] > 0) == (z_low > 0):
                    low, z_low = part, hit[2]
                else:
                    high, z_high = part, hit[2]
            r = _hole_radius(a, *hit[:3])
            if inner <= r <= outer:
                omega = 1 / (r * floats.sqrt(r) + a)
                rate = 1 / floats.sqrt(1 - 2 / r + 4 * a / r * omega - (r * r + a * a + 2 * a * a / r) * omega * omega)
                return r, floats.atan2(hit[1], hit[0]), 1 / (rate * (energy - omega * turning)), passed + part
        r = _hole_radius(a, *following[:3])
        passed += length
        if r < edge:
            break
        if r > 1.2 * distance:
            size = floats.sqrt(sum([v * v for v in slope_[:3]]))
            return -1.0, floats.atan2(slope_[1], slope_[0]), floats.acos(slope_[2] / size), 0.0
        s, slope = following, slope_
        length = min(length * _longer(wrong), distance)
    return 0.0, 0.0, 0.0, 0.0


def _disk_light(seen, spin, inner, time_, spots, sky):
    seen, spots, out = _numbers(seen), _numbers(spots), array("d")
    for k in range(0, len(seen), 4):
        r, phi, shift, late = seen[k:k + 4]
        if r <= 0:
            u, w = phi * 12 / floats.pi, shift * 12 / floats.pi
            line = r < 0 and (abs(u - round(u)) * floats.sin(shift) < 0.04 or abs(w - round(w)) < 0.04)
            out.append(sky if line and sky > 0 else 0.0)
            continue
        turned, part, more = phi - (time_ - late) / (r * floats.sqrt(r) + spin), min(1.0, inner / r), 1.0
        for i in range(0, len(spots), 4):
            r_, phi_, size, bright = spots[i:i + 4]
            far = (r - r_) / size
            if abs(far) <= 3:
                around = floats.remainder(turned - phi_, 2 * floats.pi) * r / size / 3
                if abs(around) < 3:
                    more += bright * floats.exp(-far * far - around * around)
        out.append(part ** 3 * (1 - floats.sqrt(part)) / 0.0567 * more * shift ** 4)
    return out.tobytes()


# ---------------------------------------------------------------------------
# Quantum waves
# ---------------------------------------------------------------------------

def _run_quantum(state, columns, potential, loss, speed, step, steps, budget):
    """Here the duration and the result are counted in steps."""
    state, potential, loss, start = _numbers(state), _numbers(potential), _numbers(loss), time.perf_counter()
    n, done, turn = len(potential), 0, speed * step / 2
    rows, wall = n // columns, [floats.isinf(v) for v in potential]
    psi = [0j if w else complex(state[k], state[n + k]) for k, w in enumerate(wall)]
    half = [0j if w else floats.exp(-s * step / 2) * complex(floats.cos(v * step / 2), -floats.sin(v * step / 2)) for v, s, w in zip(potential, loss, wall)]
    side, middle = complex(1 / 12, -turn), complex(5 / 6, 2 * turn)
    over, up = [], []
    for k in range(max(columns, rows)):
        over.append(1 / (middle - side * (up[-1] if up else 0)))
        up.append(side * over[-1])
    lines = [range(j * columns, (j + 1) * columns) for j in range(rows)] + ([range(i, n, columns) for i in range(columns)] if rows > 1 else [])
    parts = []                                                # what is between the walls
    for line in lines:
        some = []
        for k in line:
            if not wall[k]:
                some.append(k)
            if some and (wall[k] or k == line[-1]):
                parts.append(some)
                some = []
    side_, middle_ = side.conjugate(), middle.conjugate()
    while done < steps and not (done and 0 < budget < time.perf_counter() - start):
        psi = [a * b for a, b in zip(psi, half)]
        for part in parts:
            old, solved, kept = [0j] + [psi[k] for k in part] + [0j], 0j, []
            for i in range(len(part)):
                solved = (side_ * (old[i] + old[i + 2]) + middle_ * old[i + 1] - side * solved) * over[i]
                kept.append(solved)
            later = 0j
            for i in range(len(part) - 1, -1, -1):
                later = psi[part[i]] = kept[i] - up[i] * later
        psi = [a * b for a, b in zip(psi, half)]
        done += 1
    return float(done), array("d", [v.real for v in psi] + [v.imag for v in psi]).tobytes()


run_gravity = _native.run_gravity if _native else _run_gravity
gravity_energy = _native.gravity_energy if _native else _gravity_energy
run_springs = _native.run_springs if _native else _run_springs
run_balls = _native.run_balls if _native else _run_balls
run_pendulums = _native.run_pendulums if _native else _run_pendulums
run_heat = _native.run_heat if _native else _run_heat
run_flow = _native.run_flow if _native else _run_flow
flow_field = _native.flow_field if _native else _flow_field
flow_start = _native.flow_start if _native else _flow_start
run_water = _native.run_water if _native else _run_water
run_splash = _native.run_splash if _native else _run_splash
run_light = _native.run_light if _native else _run_light
run_charges = _native.run_charges if _native else _run_charges
charges_energy = _native.charges_energy if _native else _charges_energy
charges_potential = _native.charges_potential if _native else _charges_potential
run_magnets = _native.run_magnets if _native else _run_magnets
magnets_energy = _native.magnets_energy if _native else _magnets_energy
magnets_field = _native.magnets_field if _native else _magnets_field
run_circuit = _native.run_circuit if _native else _run_circuit
run_solid = _native.run_solid if _native else _run_solid
solid_stress = _native.solid_stress if _native else _solid_stress
run_cloth = _native.run_cloth if _native else _run_cloth
run_atoms = _native.run_atoms if _native else _run_atoms
atoms_around = _native.atoms_around if _native else _atoms_around
run_rules = _native.run_rules if _native else _run_rules
rule_values = _native.rule_values if _native else _rule_values
hole_momentum = _native.hole_momentum if _native else _hole_momentum
run_hole = _native.run_hole if _native else _run_hole
see_disk = _native.see_disk if _native else _see_disk
disk_light = _native.disk_light if _native else _disk_light
run_quantum = _native.run_quantum if _native else _run_quantum
