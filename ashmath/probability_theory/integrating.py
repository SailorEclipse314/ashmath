"""Integrals over pieces of the line, for densities with corners and long tails."""

from ..calculus.integrals import _gauss_nodes
from ..core.num import Num

__all__ = []

_POINTS = 12                      # of Gauss's rule in each piece


class _Piece:
    """The function on part of a stretch, in the variable u from 0 to 1 of that stretch."""

    __slots__ = ("stretch", "a", "b", "value", "size", "error")

    def __init__(self, stretch, a, b):
        self.stretch, self.a, self.b, self.error = stretch, a, b, None
        half, middle = (b - a) / 2, (a + b) / 2
        self.value = self.size = Num(0)
        for t, w in _gauss_nodes(_POINTS, Num.precision):
            for u in ((middle + half * t, middle - half * t) if t else (middle,)):
                v = stretch.at(u) * w * half
                self.value += v
                self.size += abs(v)

    def halves(self):
        middle = (self.a + self.b) / 2
        parts = [_Piece(self.stretch, self.a, middle), _Piece(self.stretch, middle, self.b)]
        off = abs(self.value - parts[0].value - parts[1].value)
        for part in parts:
            part.error = off / 2
        return parts


class _Stretch:
    """From a to b, where None is an infinite end. u from 0 to 1 is spread over it."""

    def __init__(self, f, a, b, scale):
        self.f, self.a, self.b, self.scale = f, a, b, scale

    def at(self, u):
        if self.a is not None and self.b is not None:
            return self.f(self.a + (self.b - self.a) * u) * (self.b - self.a)
        rest = 1 - u
        far = self.scale * u / rest
        x = self.a + far if self.a is not None else self.b - far
        return self.f(x) * self.scale / rest ** 2


def _ordered(points, low, high):
    """The different points strictly between the ends, in order."""
    out = []
    for p in sorted(points):
        if (low is None or p > low) and (high is None or p < high):
            if not out or p - out[-1] > abs(p) * Num(10) ** (6 - Num.precision):
                out.append(p)
    return out


def _integrated(f, low, high, points=(), digits=13, scale=None, most=6000):
    """The integral of f from low to high, where None is infinite. points are corners, jumps, and places where
    f may have a peak. It has about this many digits, or an ArithmeticError says that it doesn't settle."""
    if low is not None and high is not None and not low < high:
        return Num(0)
    points = _ordered(points, low, high)
    if low is None and high is None and not points:
        points = [Num(0)]
    ends = [low] + points + [high]
    known = [p for p in ends if p is not None]
    wide = scale or (known[-1] - known[0]) or Num(1)
    pieces = []
    for a, b in zip(ends, ends[1:]):
        pieces += _Piece(_Stretch(f, a, b, wide), Num(0), Num(1)).halves()
    calls = _POINTS * 3 * len(pieces) // 2
    while True:
        value, size, error = (sum((getattr(p, part) for p in pieces), Num(0)) for part in ("value", "size", "error"))
        goal = size * Num(10) ** -digits
        if error <= goal:
            return value
        if calls > most:
            if error <= size * Num("1e-9"):
                return value
            raise ArithmeticError("this integral doesn't settle: it may be infinite")
        # all pieces that are clearly too rough, at once
        limit = goal / (2 * len(pieces))
        rough = [p for p in pieces if p.error > limit]
        worst = max(p.error for p in rough)
        rough = [p for p in rough if p.error * 1000 >= worst]
        new = [half for p in rough for half in p.halves()]
        gone = set(map(id, rough))
        pieces = [p for p in pieces if id(p) not in gone] + new
        calls += _POINTS * 2 * len(rough)


def _where(f, a, b, digits=None):
    """x between a and b where f changes its sign, by regula falsi that also halves (the Illinois method)."""
    digits = Num.precision - 5 if digits is None else digits
    fa, fb = f(a), f(b)
    if not fa:
        return a
    if not fb:
        return b
    side = 0
    for step in range(400):
        x = (a + b) / 2 if step % 8 == 7 else b - fb * (b - a) / (fb - fa)
        if not a <= x <= b:
            x = (a + b) / 2
        fx = f(x)
        if not fx or abs(b - a) <= max(abs(a), abs(b)) * Num(10) ** -digits:
            return x
        if (fx > 0) == (fb > 0):
            if abs(x - b) <= abs(x) * Num(10) ** -digits:
                return x
            b, fb = x, fx
            fa = fa / 2 if side == 1 else fa
            side = 1
        else:
            if abs(x - a) <= abs(x) * Num(10) ** -digits:
                return x
            a, fa = x, fx
            fb = fb / 2 if side == -1 else fb
            side = -1
    return (a + b) / 2
