"""Waves on a grid of points, with plain floats: Fourier transforms, and motion in time by Chebyshev polynomials."""

from array import array
from functools import lru_cache

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real

try:
    from .. import _native
except ImportError:            # not built
    _native = None

__all__ = []

PI = floats.pi


@lru_cache(maxsize=32)
def _turns(n):
    """exp(-2*pi*i*k/n) for k below n/2, and the order in which the numbers go in."""
    order = [0]
    while len(order) < n:
        order = [2 * k for k in order] + [2 * k + 1 for k in order]
    return [complex(floats.cos(2 * PI * k / n), -floats.sin(2 * PI * k / n)) for k in range(n // 2)], order


def transform(x):
    """The discrete Fourier transform of a list of complex floats, whose length is a power of 2."""
    n = len(x)
    turns, order = _turns(n)
    x = [x[k] for k in order]
    half = 1
    while half < n:
        step = n // (2 * half)
        for k in range(half):
            w = turns[k * step]
            a = x[k::2 * half]
            b = [w * c for c in x[k + half::2 * half]]
            x[k::2 * half] = [p + q for p, q in zip(a, b)]
            x[k + half::2 * half] = [p - q for p, q in zip(a, b)]
        half *= 2
    return x


def back(x):
    """The opposite of transform."""
    n = len(x)
    return [c.conjugate() / n for c in transform([c.conjugate() for c in x])]


def bessels(x, n):
    """J_0(x), ..., J_(n-1)(x), by going down from far above."""
    if not x:
        return [1.0] + [0.0] * (n - 1)
    top = 2 * ((max(n, int(abs(x))) + 40 + int(8 * (abs(x) + 1) ** (1 / 3))) // 2)
    out, high, low, total = [0.0] * (top + 1), 0.0, 1e-280, 0.0
    for k in range(top, 0, -1):
        high, low = low, 2 * k / x * low - high            # low is now J_(k-1)
        if abs(low) > 1e250:
            high, low, total = high * 1e-250, low * 1e-250, total * 1e-250
            out = [c * 1e-250 for c in out]
        out[k - 1] = low
        if k % 2:
            total += 2 * low if k > 1 else low
    return [c / total for c in out[:n]]


class Band:
    """The smooth function through numbers on a grid: a sum of waves. It's 0 outside of the grid."""

    def __init__(self, waves, start, length):
        """waves are the numbers that transform gives."""
        n, top = len(waves), max(abs(c) for c in waves)
        keep = [k for k in range(-n // 2 + 1, n // 2) if abs(waves[k % n]) > 1e-15 * top] or [0]
        self.first, self.start, self.length = min(keep), start, length
        self.numbers = [waves[k % n] / n for k in range(min(keep), max(keep) + 1)]

    def slope(self):
        other = Band.__new__(Band)
        other.first, other.start, other.length = self.first, self.start, self.length
        other.numbers = [c * 2j * PI * (k + self.first) / self.length for k, c in enumerate(self.numbers)]
        return other

    def __call__(self, x):
        x = float(x) - self.start
        if not 0 <= x <= self.length:
            return Num(0)
        angle = 2 * PI * x / self.length
        z, total = complex(floats.cos(angle), floats.sin(angle)), 0j
        for c in reversed(self.numbers):
            total = total * z + c
        angle *= self.first
        total *= complex(floats.cos(angle), floats.sin(angle))
        return Num(total.real, total.imag)


def plane_waves(points, hbar):
    """The integral of exp(-i*p*x/hbar) over points [(x, weight times value)], as a function of p, and its slope."""
    top, h = max(abs(v) for _, v in points), float(hbar)
    size = 1 / floats.sqrt(2 * PI * h)
    points = [(float(x) / h, size * _plain(v)) for x, v in points if abs(v) > top * Num("1e-17")]
    other = [(x, -1j * x * v) for x, v in points]

    def total(points, p):
        p, out = float(p), 0j
        for x, v in points:
            out += v * _turn(-p * x)
        return Num(out.real, out.imag)
    return (lambda p: total(points, p)), (lambda p: total(other, p))


def evolved(f, axis, slopes, time, V, mass, hbar, between):
    """(the new function, its slope, its mean place, its spread)"""
    points = [(float(x), float(w * abs(f(x)) ** 2)) for x, w in axis.rule(max(24, 120 // (len(axis.breaks) + 1)))]
    total = sum(p for _, p in points)
    middle = sum(x * p for x, p in points) / total
    spread = floats.sqrt(sum((x - middle) ** 2 * p for x, p in points) / total)
    t, m, h = float(time), float(mass), float(hbar)
    p, dp = h * float(slopes[0].imag), h * floats.sqrt(max(float(slopes[1] - slopes[0].imag ** 2), 0.0))
    wide = spread + dp * abs(t) / m
    low, high = min(middle - 9 * spread, middle + p * t / m - 9 * wide), max(middle + 9 * spread, middle + p * t / m + 9 * wide)
    fastest = abs(p) + 9 * dp
    U = None
    if V is not None:
        def U(x):
            return float(_real(V(Num(x)), "the potential"))
        # Where the energy is enough to go, with room for the end of the wave.
        here = [(U(x), q / total) for x, q in points if q > 1e-18 * total]
        mean = sum(u * q for u, q in here)
        bend = floats.sqrt(sum((u - mean) ** 2 * q for u, q in here))
        cap = (abs(p) + 8 * dp) ** 2 / (2 * m) + mean + 8 * bend
        if between is None:
            fly = abs(t) * (abs(p) + 9 * dp) / m + 9 * spread
            deepest = min(U(middle + fly * k / 100) for k in range(-100, 101))
            reach = 9 * spread + abs(t) * floats.sqrt(2 * max(cap - deepest, 0.0) / m)
            low = _wall(U, middle, -1, spread / 4, reach, cap, m, h, 9 * spread)
            high = _wall(U, middle, 1, spread / 4, reach, cap, m, h, 9 * spread)
    if between is not None:
        low, high = sorted(float(_real(c)) for c in between)
        if not low < high:
            raise ValueError("between must be two different places")
    if U is not None:
        deepest = min(U(low + (high - low) * k / 400) for k in range(401))
        fastest = max(fastest, 1.15 * floats.sqrt(2 * m * max(cap - deepest, 0.0)))
    for again in range(5):
        values, waves, places, sizes = _moved(f, low, high, fastest, t, U, m, h)
        if max(sizes[:3] + sizes[-3:]) <= 1e-10 * max(sizes):
            break
        if between is not None or again == 4:
            raise ArithmeticError("the wave reaches the end of the grid. Give places farther away with between=")
        low, high = low - 0.3 * (high - low), high + 0.3 * (high - low)            # a few parts are always faster than expected
    length = high - low
    total = sum(sizes)
    middle = sum(x * s for x, s in zip(places, sizes)) / total
    spread = floats.sqrt(sum((x - middle) ** 2 * s for x, s in zip(places, sizes)) / total)
    wave = Band(waves, low, length)
    return wave, wave.slope(), Num(middle), Num(spread)


def _moved(f, low, high, fastest, t, U, m, h):
    """(the values later, their transform, the places, the densities) on a grid from low to high."""
    size = 64
    while size * PI * h / (high - low) < 1.1 * fastest:
        size *= 2
    length = high - low
    places = [low + length * k / size for k in range(size)]
    values = [_plain(f(Num(x))) for x in places]
    waves = transform(values)
    momenta = [2 * PI * h / length * (k if k < size // 2 else k - size) for k in range(size)]
    if U is None:
        waves = [c * _turn(-q * q * t / (2 * m * h)) for c, q in zip(waves, momenta)]
        values = back(waves)
    else:
        values = _chebyshev(values, [q * q / (2 * m) for q in momenta], [U(x) for x in places], t / h)
        waves = transform(values)
    sizes = [abs(c) ** 2 for c in values]
    return values, waves, places, sizes


def _bytes(numbers):
    return array("d", numbers).tobytes()


def _plain(z):
    return complex(float(z.real), float(z.imag))


def _turn(angle):
    return complex(floats.cos(angle), floats.sin(angle))


def _wall(U, middle, side, step, reach, cap, m, h, least):
    """How far a wave gets on one side: until it has died away behind a wall, or as far as it flies."""
    gone, x = 0.0, 0.0
    while x < reach:
        x += step
        above = U(middle + side * x) - cap
        gone = gone + step * floats.sqrt(2 * m * above) / h if above > 0 else 0.0
        if gone > 16 and x > least:
            break
    return middle + side * x


def _chebyshev(values, kinetic, potential, t):
    """exp(-i*H*t) of these values, as a sum of Chebyshev polynomials of H."""
    low = min(potential)
    potential = [min(v, low + 2 * max(kinetic)) for v in potential]
    half = (max(kinetic) + max(potential) - low) / 2 * 1.01
    center = low + half

    def scaled(v):                                     # (H - center)/half
        w = back([c * k for c, k in zip(transform(v), kinetic)])
        return [(a + (u - center) * b) / half for a, u, b in zip(w, potential, v)]
    x = half * abs(t)
    count = int(x + 12 * (x + 1) ** (1 / 3)) + 25
    numbers = bessels(x, count)
    if _native:
        back_in_time = t < 0                            # the same for the conjugate wave
        re, im = _native.array_evolve(_bytes([v.real for v in values]), _bytes([-v.imag if back_in_time else v.imag for v in values]), [len(values)],
                                      [_bytes(kinetic)], _bytes(potential), numbers, center, half)
        shift = _turn(-center * abs(t))
        out = [shift * complex(a, b) for a, b in zip(array("d", re), array("d", im))]
        return [c.conjugate() for c in out] if back_in_time else out
    turn = -1j if t > 0 else 1j
    old, now = values, scaled(values)
    total = [numbers[0] * a + 2 * turn * numbers[1] * b for a, b in zip(old, now)]
    power = turn
    for c in numbers[2:]:
        old, now = now, [2 * a - b for a, b in zip(scaled(now), old)]
        power *= turn
        factor = 2 * power * c
        if abs(c) > 1e-18:
            total = [s + factor * a for s, a in zip(total, now)]
    shift = _turn(-center * t)
    return [shift * c for c in total]
