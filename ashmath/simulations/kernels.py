"""The steps of simulations, in Python. The same as cpp/simulate.cpp, which runs if it's built.

States, masses and so on come and go as bytes of floats. A state has all places, one after the
other, and then all velocities. Each function goes on for `duration`, with steps that are the part
`accuracy` of the fastest time in the system, but if budget > 0 it stops after that many seconds of
work. It gives (how far it got, the new state)."""

import math
import time
from array import array

try:
    from .. import _native
    _native.run_heat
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


run_gravity = _native.run_gravity if _native else _run_gravity
gravity_energy = _native.gravity_energy if _native else _gravity_energy
run_springs = _native.run_springs if _native else _run_springs
run_balls = _native.run_balls if _native else _run_balls
run_pendulums = _native.run_pendulums if _native else _run_pendulums
run_heat = _native.run_heat if _native else _run_heat
