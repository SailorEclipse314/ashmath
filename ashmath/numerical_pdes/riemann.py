"""Exact solutions where two states meet."""

from ..core.float_functions import sqrt
from ..core.vector import Vector
from .numbers import _out, _real

__all__ = ["RiemannSolution"]


class RiemannSolution:
    """What happens where two different states meet, as ConservationLaw.riemann gives it.

    See Also
    --------
    ConservationLaw.riemann : How to get one.

    Notes
    -----
    It only depends on s = x/t, so ``r(s)`` is the state there, and ``r(x/t)`` the solution at t and x. ``r.waves`` lists the waves from left to right as (kind, from, to): a "shock" is a jump, a "contact"
    the place where both gases touch, and in a "fan" everything changes smoothly from one speed to another.

    Examples
    --------
    >>> r = ConservationLaw(lambda u: u**2/2).riemann(2, 1)
    >>> r.waves
    [('shock', 1.5, 1.5)]
    >>> r(1.4), r(1.6)
    (2, 1)
    """

    def __init__(self, f, waves):
        self._f, self._waves = f, waves

    @property
    def waves(self):
        """The waves from left to right: (kind, lowest speed, highest speed)."""
        return [(kind, _out(a, 12), _out(b, 12)) for kind, a, b in self._waves]

    def __call__(self, s):
        w = self._f(_real(s, "x/t"))
        return _out(w[0]) if len(w) == 1 else Vector([_out(v) for v in w])

    def __repr__(self):
        text = [f"fan from {_out(a, 5)}*t to {_out(b, 5)}*t" if kind == "fan" else f"{kind} at {_out(a, 5)}*t" for kind, a, b in self._waves]
        return f"<{', '.join(text) or 'nothing happens'}>"


def _root(f, low, high):
    """Where f, which grows, is 0."""
    for _ in range(200):
        middle = (low + high) / 2
        if middle in (low, high):
            break
        if f(middle) < 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


# ---------------------------------------------------------------------------
# One unknown function: u(s) is where flux(u) - s*u is lowest between both values if
# left < right, and where it is highest otherwise (Osher). This holds for every flux.
# ---------------------------------------------------------------------------

def _scalar_riemann(kind, left, right):
    if left == right:
        return RiemannSolution(lambda s: [left], [])
    sign, low, high = (1, left, right) if left < right else (-1, right, left)
    f = lambda u: sign * kind.flux([u], 1.0, 0.0)[0]
    slope = lambda u: sign * kind.speeds([u], 1.0, 0.0)[0]
    n = 2000
    us = [low + (high - low) * k / n for k in range(n)] + [high]
    fs = [f(u) for u in us]
    hull = []                                                   # the largest convex function below: its straight parts are shocks
    for k in range(n + 1):
        while len(hull) > 1 and (fs[hull[-1]] - fs[hull[-2]]) * (k - hull[-1]) >= (fs[k] - fs[hull[-1]]) * (hull[-1] - hull[-2]) - 1e-13 * (max(fs) - min(fs)):
            hull.pop()
        hull.append(k)
    waves = []
    for a, b in zip(hull, hull[1:]):
        speed = sign * (fs[b] - fs[a]) / (us[b] - us[a])
        if b - a > 2:
            waves.append(["shock", speed, speed])
        elif waves and waves[-1][0] == "fan":
            waves[-1][2] = speed
        else:
            waves.append(["fan", speed, speed])
    # a fan goes from one slope of the flux to another, and not only between the points taken here
    if waves[0][0] == "fan":
        waves[0][1] = sign * slope(low)
    if waves[-1][0] == "fan":
        waves[-1][2] = sign * slope(high)
    for one, two in zip(waves, waves[1:]):
        if one[0] == "fan" and two[0] == "shock":
            one[2] = two[1]
        elif one[0] == "shock" and two[0] == "fan":
            two[1] = one[1]
    waves = [w for w in waves if w[0] == "shock" or abs(w[2] - w[1]) > 1e-9 * max(map(abs, w[1:]))] or waves

    def at(s):
        s *= sign
        k = min(hull, key=lambda k: fs[k] - s * us[k])
        for a, b in ((us[k - 1], us[k]) if k else (low, low), (us[k], us[k + 1]) if k < n else (high, high)):
            if slope(a) < s < slope(b):                          # in a fan
                return [_root(lambda u: slope(u) - s, a, b)]
        return [us[k]]
    if sign < 0:                                                 # from the left, u falls
        waves = [[kind, a, b] for kind, a, b in waves[::-1]]
    waves = [(kind, min(a, b), max(a, b)) for kind, a, b in waves]
    return RiemannSolution(at, sorted(waves, key=lambda w: w[1:]))


# ---------------------------------------------------------------------------
# Gases and water: between both waves the pressure (or depth) and the speed are the
# same on both sides. Across each wave, the speed changes by a known function of it.
# ---------------------------------------------------------------------------

def _gas_riemann(g, left, right):
    (d1, u1, p1), (d2, u2, p2) = left, right
    c1, c2 = sqrt(g * p1 / d1), sqrt(g * p2 / d2)
    if 2 * (c1 + c2) / (g - 1) <= u2 - u1:
        raise ValueError("the gases move apart so fast that there is nothing left between them")

    def change(p, d, q, c):
        if p > q:
            return (p - q) * sqrt(2 / d / ((g + 1) * p + (g - 1) * q))
        return 2 * c / (g - 1) * ((p / q) ** ((g - 1) / (2 * g)) - 1)
    total = lambda p: change(p, d1, p1, c1) + change(p, d2, p2, c2) + u2 - u1
    high = max(p1, p2)
    while total(high) < 0:
        high *= 2
    p = _root(total, 0.0, high)
    if abs(p - p1) < 1e-14 * p1 and abs(p - p2) < 1e-14 * p2:
        p = p1
    u = (u1 + u2 + change(p, d2, p2, c2) - change(p, d1, p1, c1)) / 2

    def side(d, v, q, c, sign):
        """The wave on one side as (kind, outer speed, inner speed), the state behind it, and the state in a fan. sign is -1 for the left."""
        if p > q:
            behind = d * ((g + 1) * p + (g - 1) * q) / ((g - 1) * p + (g + 1) * q)
            s = v + sign * c * sqrt((g + 1) / (2 * g) * p / q + (g - 1) / (2 * g))
            return ("shock", s, s), [behind, u, p], None
        behind = d * (p / q) ** (1 / g)
        inner = u + sign * c * (p / q) ** ((g - 1) / (2 * g))

        def fan(s):
            k = 2 / (g + 1) - sign * (g - 1) / ((g + 1) * c) * (v - s)
            return [d * k ** (2 / (g - 1)), 2 / (g + 1) * (-sign * c + (g - 1) / 2 * v + s), q * k ** (2 * g / (g - 1))]
        return ("fan", v + sign * c, inner), [behind, u, p], fan
    first, a, fan1 = side(d1, u1, p1, c1, -1)
    last, b, fan2 = side(d2, u2, p2, c2, 1)

    def at(s):
        if s < u:
            return left if s < first[1] else a if s >= first[2] else fan1(s)
        return right if s > last[1] else b if s <= last[2] else fan2(s)
    waves = [first] if p != p1 else []
    if abs(a[0] - b[0]) > 1e-13 * a[0]:
        waves.append(("contact", u, u))
    waves += [(last[0], last[2], last[1])] if p != p2 else []
    return RiemannSolution(at, waves)


def _water_riemann(g, left, right):
    (h1, u1), (h2, u2) = left, right
    c1, c2 = sqrt(g * h1), sqrt(g * h2)
    if not h1 and not h2:
        return RiemannSolution(lambda s: [0.0, 0.0], [])
    dry = h1 == 0 or h2 == 0 or u2 - u1 >= 2 * (c1 + c2)

    def change(h, d, c):
        return (h - d) * sqrt(g / 2 * (1 / h + 1 / d)) if h > d else 2 * (sqrt(g * h) - c)

    def fan(v, c, sign):                                         # sign -1: the wave on the left
        def at(s):
            here = (2 * c - sign * (v - s)) / 3
            return [here * here / g, s - sign * here]
        return at
    if dry:
        waves, a, b = [], u1 + 2 * c1, u2 - 2 * c2               # how far the water gets
        if h1:
            waves.append(("fan", u1 - c1, a))
        if h2:
            waves.append(("fan", b, u2 + c2))

        def on_dry(s):
            if h1 and s < a:
                return left if s < u1 - c1 else fan(u1, c1, -1)(s)
            if h2 and s > b:
                return right if s > u2 + c2 else fan(u2, c2, 1)(s)
            return [0.0, 0.0]
        return RiemannSolution(on_dry, waves)
    total = lambda h: change(h, h1, c1) + change(h, h2, c2) + u2 - u1
    high = max(h1, h2)
    while total(high) < 0:
        high *= 2
    h = _root(total, 0.0, high)
    u = (u1 + u2 + change(h, h2, c2) - change(h, h1, c1)) / 2
    c = sqrt(g * h)

    def side(d, v, e, sign):
        if h > d:
            s = v + sign * sqrt(g * h * (h + d) / (2 * d))
            return "shock", s, s
        return "fan", v + sign * e, u + sign * c
    first, last = side(h1, u1, c1, -1), side(h2, u2, c2, 1)

    def at(s):
        if s < u:
            return left if s < first[1] else [h, u] if s >= first[2] else fan(u1, c1, -1)(s)
        return right if s > last[1] else [h, u] if s <= last[2] else fan(u2, c2, 1)(s)
    waves = [first] if abs(h - h1) > 1e-14 * h else []
    waves += [(last[0], last[2], last[1])] if abs(h - h2) > 1e-14 * h else []
    return RiemannSolution(at, waves)
