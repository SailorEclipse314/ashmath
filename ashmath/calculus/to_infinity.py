"""Integrals to infinity, along the real line or up and down the imaginary one."""

from ..core.num import I, Num
from ..core.precision import _log10_size, _round_to
from .integrals import _integrate_1d, _NoConvergence
from .series import _Infinity

__all__ = []


# ---------------------------------------------------------------------------
# The path is cut into rays, each from a point c in a direction d (1, -1, I or
# -I), and the integral along one is d times the integral of f(c + d*t) for t
# from 0 to infinity. transforms/half_line.py has the two methods for that: one
# for functions that die away, and one for functions that keep swinging.
#
# The second also gives a number for sin(t), where the swings cancel out on
# average but the integral has no limit. So that is checked separately: the area
# of one swing far out has to go to 0. For sin(t)/t the swings get lower, and for
# sin(t**2) they get narrower.
#
# A narrow peak far from the start could be missed, so the function is looked at
# in many places first, and the ray is cut at the highest ones.
# ---------------------------------------------------------------------------

_FAILS = (_NoConvergence, ArithmeticError, ValueError)


def _as_infinity(x):
    """x as an _Infinity if it's infinite, also for Python's float ones. Otherwise None."""
    if isinstance(x, _Infinity):
        return x
    if isinstance(x, float) and x in (float("inf"), float("-inf")):
        return _Infinity(1 if x > 0 else -1)
    return None


def _rays(a, b):
    """The path from a to b, where either can be infinite: [(c, d, sign)], rays
    from c in direction d."""
    ends = [_as_infinity(a), _as_infinity(b)]
    finite = [None if e else Num(x) for e, x in zip(ends, (a, b))]
    if ends[0] and ends[1]:
        if ends[0] == ends[1]:
            return []
        shifts = {e.shift for e in ends if e.shift is not None}
        across = {e.imaginary for e in ends}
        if len(shifts) > 1 or shifts and len(across) > 1:
            raise ValueError(f"there is no straight line from {a} to {b}. Go through a point "
                             f"in between: integral({a}, 0, f) + integral(0, {b}, f)")
        c = shifts.pop() if shifts else Num(0)
        return [(c, ends[0].direction, -1), (c, ends[1].direction, 1)]
    end, c = (ends[0], finite[1]) if ends[0] else (ends[1], finite[0])
    if end.shift is not None:
        own = I * c.imag if not end.imaginary else c.real
        if own != end.shift:
            raise ValueError(f"the line from {a} to {b} isn't straight up, down, left or right")
    return [(c, end.direction, -1 if ends[0] else 1)]


def _swings(g, start):
    """How high and how steep g is somewhere past start."""
    step = Num(10) ** -(Num.precision // 3)
    high = steep = Num(0)
    for k in range(40):
        t = start * (1 + Num(k * k % 41 + k) / 47)         # spread out, to meet every phase
        v = Num(g(t))
        high = max(high, abs(v))
        steep = max(steep, abs(Num(g(t + step)) - v) / step)
    return high, steep


def _frequencies(g):
    """w for swings like sin(w*t), a list of guesses to try in turn. It's empty if the
    swings don't get so small far out that the integral has a limit."""
    found = [(start, *_swings(g, Num(start))) for start in (10 ** 2, 10 ** 4, 10 ** 6)]
    near, middle, far = [high * high / steep if steep else high * start for start, high, steep in found]
    if far and (far > near * 3 / 4 or far > middle):
        return []
    out = [Num(4) ** k for k in (0, 1, -1, 2, -2, 3, -3)]
    (_, high, steep), (_, high2, steep2) = found[:2]
    if high and high2 and steep and steep2:
        w, w2 = steep / high, steep2 / high2
        if w / 2 < w2 < 2 * w:                             # they are all about as long
            out.insert(0, w / 2)
    return out


def _peaks(g, careful):
    """Places where g has a sharp peak, away from 0."""
    grid = [Num(2) ** k for k in range(-3, 24)]
    if careful:
        grid = sorted(grid + [Num(k) for k in range(3, 200) if k & (k - 1)])

    def height(t):
        try:
            return abs(Num(g(t)))
        except (ArithmeticError, ValueError):
            return Num(0)

    heights = [height(t) for t in grid]
    found = []
    for i in range(1, len(grid) - 1):
        t, h = grid[i], heights[i]
        left, right = heights[i - 1], heights[i + 1]
        if not h or h < left or h < right or t < 3 or not _stands_out(heights, i):
            continue
        step = (grid[i + 1] - grid[i - 1]) / 4
        for _ in range(60):                                # climb to the top
            if step < t / 10 ** 6:
                break
            for other in (t - step, t + step):
                higher = height(other)
                if other > 0 and higher > h:
                    t, h = other, higher
                    break
            else:
                step /= 2
        found.append((h, t))
    if not found:
        return []
    enough = max(found)[0] * Num(10) ** -Num.precision
    return sorted({t for h, t in sorted(found, reverse=True)[:4] if h > enough})


def _stands_out(heights, i):
    """Is the peak heights[i] over 100 times higher than the valley on each side?"""
    for step in (-1, 1):
        k = i
        while 0 <= k + step < len(heights) and heights[k + step] <= heights[k]:
            k += step
        if heights[i] <= 100 * heights[k]:
            return False
    return True


def _ray(g, digits, careful):
    """(integral of g from 0 to infinity, integral of |g|)."""
    from ..transforms.half_line import _cut_off, _die_away
    total, size, start = Num(0), Num(0), Num(0)
    for p in _peaks(g, careful):                           # up to the last peak
        v, s = _integrate_1d(g, start, p, digits)
        total, size, start = total + v, size + s, p
    h = g if not start else lambda t: g(start + t)
    try:
        v, s = _die_away(h, digits)
        return total + v, size + s
    except _FAILS:
        pass
    for w in _frequencies(h):
        try:
            v, s = _cut_off(h, digits, w, True)
            return total + v, size + s
        except _FAILS:
            pass
    raise _NoConvergence


def _integrate_to_infinity(f, a, b, digits, careful=True):
    """Like _integrate_1d, for a path on which at least one end is infinite."""
    total, size = Num(0), Num(0)
    old = Num.precision
    Num.precision = max(old, 2 * digits + 15)              # many functions lose digits near 0
    try:
        for c, d, sign in _rays(a, b):
            gap = c * d.conjugate()
            pieces = [(c, None)]
            if gap.is_real() and gap < 0:                  # 0 is often special, as in abs(x)
                pieces = [(c, -gap), (Num(0), None)]
            for start, length in pieces:
                def g(t, start=start):
                    return Num(f(start + d * t))
                _try(g)
                v, s = _ray(g, digits, careful) if length is None else \
                    _integrate_1d(g, Num(0), length, digits)
                total, size = total + sign * d * v, size + s
    finally:
        Num.precision = old
    return total, size


def _try(g):
    """If g fails everywhere, show why, and not that there is no convergence."""
    problem = None
    for t in ("1", "0.7", "2.3"):
        try:
            g(Num(t))
            return
        except (ArithmeticError, ValueError) as p:
            problem = p
    if isinstance(problem, ValueError):
        raise TypeError(str(problem)) from None


def _one_integral(f, a, b, precision):
    """The integral of f from a to b to `precision` digits. If parts of it cancel, so
    that digits are lost, it is done again with more."""
    value, size = _integrate_to_infinity(f, a, b, precision + 5)
    value = _round_to(value, size, precision)
    lost = _log10_size(size) - _log10_size(value) if value else 0
    if lost < 2:
        return value
    lost += 5
    try:
        more, _ = _integrate_to_infinity(f, a, b, precision + 5 + lost)
    except _FAILS:
        return value                                       # f itself may not have more digits
    return _round_to(more, size * Num(10) ** -(lost - 5), precision)
