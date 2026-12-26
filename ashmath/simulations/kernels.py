"""The steps of simulations, in Python. The same as cpp/simulate.cpp and cpp/simulate_fluids.cpp, which run if they're built.

States, masses and so on come and go as bytes of floats. A state has all places, one after the
other, and then all velocities. Each function goes on for `duration`, with steps that are the part
`accuracy` of the fastest time in the system, but if budget > 0 it stops after that many seconds of
work. It gives (how far it got, the new state)."""

import math
import time
from array import array

try:
    from .. import _native
    _native.run_splash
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
            f = G / (r * math.sqrt(r))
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
        h = clock.step(accuracy * math.sqrt(fastest))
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
                total -= G * masses[i] * masses[j] / math.sqrt(r)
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
    slow = 1 / (math.sqrt(quick) + damping * quick)

    def pull():
        force = list(gravity) * n
        for i, j, rest, k in springs:
            way = [x[j * dims + d] - x[i * dims + d] for d in axes]
            far = math.sqrt(sum(w * w for w in way))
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
        keep = math.exp(-drag * h)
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
            across = math.sqrt(sum(v[i * dims + d] ** 2 for d in range(dims - 1)))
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
    hit = math.sqrt(max(0.0, v * v - 2 * pull * deep))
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
        far = math.sqrt(sum(w * w for w in way))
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
    small, heavy = min(radii), math.sqrt(sum(g * g for g in gravity))
    clock, hits, wall_push = _Clock(duration, budget), 0, 0.0
    piles = bounce < 1 and heavy > 0           # balls may lie on each other
    while True:
        fast = math.sqrt(max(sum(v[i * dims + d] ** 2 for d in axes) for i in range(n)))
        h = clock.step(accuracy * small / (fast + math.sqrt(heavy * small) + 1e-300))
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
                since = (along + math.sqrt(root)) / quick if root > 0 else 0
                since = since if 0 < since <= 1.01 * h else 0
                way = [w - s * since for w, s in zip(way, speed)]
                size = math.sqrt(sum(w * w for w in way))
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
                far = math.sqrt(sum((x[j * dims + d] - x[i * dims + d]) ** 2 for d in axes))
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
        row, right = [], -gravity * below[i] * math.sin(angle[i])
        for j in range(n):
            mass, between = below[max(i, j)] * lengths[j], angle[i] - angle[j]
            row.append(mass * math.cos(between))
            right -= mass * math.sin(between) * spin[j] ** 2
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
    swings = math.sqrt(abs(gravity) * heavy / min(lengths))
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
    tau, eddies = 3 * viscosity + 0.5, 18 * math.sqrt(2) * turbulence ** 2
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
                slow = (tau + math.sqrt(tau * tau + eddies * math.sqrt(xx * xx + 2 * xy * xy + yy * yy) / density)) / 2
            keep, fx, fy = 1 - 1 / slow, push_x, push_y + lift * (smoke[i] - usual)
            fast = math.hypot(a + fx, b + fy)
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
    cl, cr = math.sqrt(g * hl), math.sqrt(g * hr)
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
                c = math.sqrt(gravity * q[i])
                quick = max(quick, (abs(q[n + i] / q[i]) + c) / dx + ((abs(q[2 * n + i] / q[i]) + c) / dy if rows > 1 else 0))
        h = clock.step(accuracy / quick)
        if not h:
            break
        half = tidy([a + h * b for a, b in zip(q, rates(q))])
        keep = [1.0] * n + [math.exp(-friction * h)] * (2 * n)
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
                    stiff += (1 - math.sqrt(r2)) ** 4 if r2 else 0
                for k in range(parts + 1) if a >= 0 else ():
                    away = k / parts * far_ + a + 0.5
                    far = math.sqrt(away * away + flat) / far_
                    if far < 1:
                        wall[k] += _crowd(far * far)
                        wall_push[k] += (1 - far) ** 2 * away / (far * far_)
    low, high = [a + spacing / 4 for a in box[::2]], [b - spacing / 4 for b in box[1::2]]

    def inside(x):
        return [max(low[k % dims], min(high[k % dims], a)) for k, a in enumerate(x)]

    def near(x):
        cells = {}
        for i in range(n):
            cells.setdefault(tuple(math.floor(a / reach) for a in x[i * dims:i * dims + dims]), []).append(i)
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
                yield j, way, math.sqrt(far) / reach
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
            part, smooth = (1 - math.exp(-stickiness * h)) / full, list(v)
            for i in range(n):
                for j, _, r in ways(x, i, all_):
                    for d in axes:
                        smooth[i * dims + d] += part * _crowd(r * r) * (v[j * dims + d] - v[i * dims + d])
            v = smooth
        clock.took(h)
    return clock.done, array("d", x0 + v).tobytes()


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
