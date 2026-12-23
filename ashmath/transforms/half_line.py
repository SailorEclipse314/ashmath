"""Integrals from 0 to infinity, for the transforms."""

from ..core.state import _tracing, _wanted
from ..core.num import Num
from ..core.functions import exp, ln, sqrt
from ..core.precision import _log10_size, _round_to
from ..core.compiled import _Compiled, _compiled
from ..calculus.integrals import _gauss_nodes, _Inner, _integrate_1d, _NoConvergence

__all__ = []


# ---------------------------------------------------------------------------
# Two methods cover the transforms:
#
# 1. The double exponential method, for functions that die away. It puts
#    t = e**(pi/2 sinh(u)) and adds up evenly spaced u. That reaches both
#    very small and very large t, so 1/sqrt(t) at 0 or 1/t**2 far out is fine.
#
# 2. A smooth cutoff, for functions that keep swinging back and forth, like
#    sin(t)/t. The function is multiplied by a curve that goes gently from 1
#    to 0 (erfc). The swings cancel on the way down, so what is lost is far
#    below the last digit, if the curve is wide compared to one swing.
#
# Both are done twice with different points, and the answers have to agree.
# While working there are more than twice the digits asked for, because many
# functions lose digits near t = 0, like (1 - cos(t))/t**2.
# ---------------------------------------------------------------------------

_FAILS = (_NoConvergence, ArithmeticError, ValueError)     # this method can't do it


def _digits_wanted(precision):
    """The number of digits to give: precision, or if it was left out 15, or
    more when an integral or another transform is asking."""
    if precision is None:
        return max(15, _wanted[0] or 0)
    if not isinstance(precision, int) or isinstance(precision, bool) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    return precision


class _working:
    """with _working(digits): extra digits inside, and back to normal after.
    Also real numbers from pi() and the like, even while derivative() traces."""

    def __init__(self, digits):
        self.digits = digits

    def __enter__(self):
        self.old = Num.precision, _wanted[0], _tracing[0]
        _tracing[0] = 0
        Num.precision = 2 * self.digits + 15
        _wanted[0] = max(_wanted[0] or 0, self.digits + 3)

    def __exit__(self, *problem):
        Num.precision, _wanted[0], _tracing[0] = self.old


_places = {}               # (precision, 256*u): (t, weight), as they are needed again and again


def _die_away(g, digits):
    """Method 1: (integral of g from 0 to infinity, integral of |g|)."""
    quarter_turn = Num.pi() / 2
    tiny = Num(10) ** -(digits + 3)

    def term(place):
        """What u = place/256 adds to the sums."""
        key = Num.precision, place
        if key not in _places:
            if len(_places) > 50000:
                _places.clear()
            a = exp(Num(place) / 256)
            t = exp(quarter_turn * (a - 1 / a) / 2)
            _places[key] = t, t * quarter_turn * (a + 1 / a) / 2
        t, weight = _places[key]
        return Num(g(t)) * weight

    def add(v):
        nonlocal total, size
        total += v
        size += abs(v)

    step = 32
    total, size = Num(0), Num(0)
    add(term(0))
    ends = []
    for side in (1, -1):                       # how far out does it matter?
        k = quiet = 0
        while quiet < 3 or k < 20:
            k += 1
            if k > 64:                         # t is past 10**1000
                raise _NoConvergence
            v = term(side * k * step)
            add(v)
            quiet = quiet + 1 if abs(v) <= tiny * size else 0
        ends.append(k)
    right, left = ends
    before = None
    for _ in range(6):
        now = total * step / 256, size * step / 256
        if before is not None and abs(now[0] - before[0]) <= tiny * 10 * now[1] \
                and abs(now[1] - before[1]) <= now[1] / 100:
            return now
        before = now
        step //= 2
        if not step:
            break
        right, left = 2 * right, 2 * left
        for k in range(1 - left, right, 2):
            add(term(k * step))
    raise _NoConvergence


def _step_down(digits):
    """x -> erfc(x)/2, which goes smoothly from 1 to 0, to `digits` digits
    after the point. Much faster than erfc: it is the trapezoidal rule for
    x/pi * integral of e**(-x**2 - v**2) / (x**2 + v**2) over all v."""
    L = digits * ln(Num(10))
    h = Num.pi() / sqrt(L)
    waves = [((k * h) ** 2, exp(-(k * h) ** 2)) for k in range(1, int(sqrt(L) / h) + 2)]
    scale, turn = h / Num.pi(), 2 * Num.pi() / h

    def step(x):
        if x < 0:
            return 1 - step(-x)
        if x < Num("1e-8"):
            return Num(1) / 2 - x / sqrt(Num.pi())
        square = x * x
        total = 1 / square / 2
        for v, w in waves:
            total += w / (v + square)
        return scale * x * exp(-square) * total + 1 / (1 - exp(turn * x))
    return step


_cutoff_cache = {}


def _cutoff_rule(digits, version, dense):
    """Points and weights for method 2, for swings of about sin(t). With
    dense, also for swings up to 30 times faster than that."""
    key = digits, version, dense, Num.precision
    if key in _cutoff_cache:
        return _cutoff_cache[key]
    full = 2 * Num.pi()
    # step((t - middle)/width) goes from 1 to 0, to all digits, from t = 0
    # to 2*middle, and the swings cancel to all digits too
    L = (digits + 2) * ln(Num(10))
    middle, width = 2 * L, 2 * sqrt(L)
    step = _step_down(digits + 5)
    rule = []
    # the first stretch: g may blow up at 0, so crowd the points there (tanh-sinh)
    start = full / 32 if dense else full
    h = Num(1) / (16 + digits * 3 // 2 + 5 * version)
    quarter_turn = Num.pi() / 2
    lowest, highest = Num(10) ** -(10 * digits), Num(10) ** -(digits + 5)
    for side in (1, -1):
        k = 0 if side == 1 else 1
        while True:
            a = exp(k * h)
            v = exp(quarter_turn * (a - 1 / a))
            gap = 1 / (v + 1)                  # distance from the end, over start
            if gap < (lowest if side == 1 else highest):
                break
            t = gap if side == 1 else 1 - gap
            rule.append((start * t, start * h * quarter_turn * (a + 1 / a) * v * gap * gap))
            k += 1
    # then stretches that double, up to 2 pi, and then one swing at a time
    # (Gauss-Legendre)
    pieces = [(full / 2**k, full / 2**k * 2) for k in range(5, 0, -1)] if dense else []
    pieces += [(full * k, full * (k + 1)) for k in range(1, int(2 * middle / full) + 2)]
    nodes = _gauss_nodes(digits + (75 + 30 * version if dense else 26 + 6 * version), Num.precision)
    for a, b in pieces:
        center, half = (a + b) / 2, (b - a) / 2
        for x, w in nodes:
            for t in ([center + x * half, center - x * half] if x else [center]):
                rule.append((t, w * half * step((t - middle) / width)))
    _cutoff_cache[key] = [(t + 0, w + 0) for t, w in rule]
    return _cutoff_cache[key]


def _cut_off(g, digits, omega, dense):
    """Method 2, for swings of about sin(omega*t). Gives the same as method 1."""
    found = []
    for version, slower in ((0, Num(1)), (1, Num("1.5"))):
        total, size = Num(0), Num(0)
        scale = slower / omega
        for t, w in _cutoff_rule(digits, version, dense):
            v = w * g(t * scale)
            total += v
            size += abs(v)
        found.append((total * scale, size * scale))
    (first, size), (second, _) = found
    if abs(first - second) > size * Num(10) ** -(digits - 2):
        raise _NoConvergence
    return second, size


def _to_infinity(g, digits, omega):
    """The integral of g from 0 to infinity, by the method that works.

    omega: g has a factor that swings like sin(omega*t), or None."""
    def method_1():
        return _die_away(g, digits)

    def method_2(w):
        return lambda: _cut_off(g, digits, w, dense=w != omega)

    guess = Num(omega or 1)
    others = [guess * Num(4) ** k for k in (0, 1, -1, 2, -2, 3, -3)]
    methods = [method_1] + [method_2(w) for w in others]
    if omega:
        # if g is still going after many swings, method 1 won't work
        far = 5 * digits / guess
        near = max(abs(Num(g(far * k / 100))) for k in (1, 3, 7))
        if any(abs(Num(g(far * k))) > near * Num(10) ** -digits
               for k in (Num(1), Num("1.3"), Num("1.7"))):
            methods[0], methods[1] = methods[1], methods[0]
    for method in methods:
        try:
            return method()
        except _FAILS:
            pass
    raise _NoConvergence


def _pieces(g, a, b, digits, omega):
    """The integral of g from a to b. A long stretch of swings is split up."""
    count = int((b - a) * (omega or 0) / 40) + 1
    g = _compiled(g, 1)
    if isinstance(g, _Compiled):
        g = _Inner(g, ())
    total, size = Num(0), Num(0)
    for k in range(count):
        v, s = _integrate_1d(g, a + (b - a) * k / count, a + (b - a) * (k + 1) / count, digits)
        total += v
        size += s
    return total, size


def _remembered(f):
    """f, but if it can't run in C++, asking for the same value twice is free."""
    if isinstance(_compiled(f, 1), _Compiled):
        return f
    known = {}

    def look_up(t):
        if not isinstance(t, Num):
            return f(t)
        key = t, Num.precision
        if key not in known:
            known[key] = f(t)
        return known[key]
    return look_up


def _checked_breaks(breaks):
    if not isinstance(breaks, (list, tuple)):
        breaks = [breaks]
    breaks = [Num(b) for b in breaks]
    if not all(b.is_real() for b in breaks):
        raise ValueError("breaks must be real numbers")
    return breaks


def _careful(work, precision):
    """The value from work(digits), which gives (value, size), rounded to
    `precision` digits. size is what was added up, without signs. If the
    value is much smaller than that, digits were lost, so do it again with
    more. A value too small to tell from 0 is 0."""
    with _working(precision + 5):
        try:
            value, size = work(precision + 5)
        except _FAILS:
            raise ArithmeticError(
                "couldn't get enough digits. The integral may be infinite. If the function "
                "jumps, has a corner, or has a narrow peak somewhere, list those places "
                "in breaks=[...].") from None
        value = _round_to(value, size, precision)
    lost = _log10_size(size) - _log10_size(value) if value else 0
    if lost < 2 or _wanted[0]:                 # what is adding these up won't notice
        return value
    lost = 10 * (lost // 10 + 1)               # the points of method 2 can be reused
    with _working(precision + 5 + lost):
        try:
            value, size = work(precision + 5 + lost)
        except _FAILS:
            return value                       # f itself may not have more digits
        return _round_to(value, size * Num(10) ** -lost, precision)


def _half_line(g, precision, omega=None, breaks=()):
    """The integral of g from 0 to infinity to `precision` digits.

    omega: g swings like sin(omega*t). breaks: where g jumps or has a corner."""
    breaks = sorted({b for b in breaks if b > 0})

    def work(digits):
        total, size, start = Num(0), Num(0), Num(0)
        for b in breaks:
            v, s = _pieces(g, start, b, digits, omega)
            total, size, start = total + v, size + s, b
        v, s = _to_infinity(_compiled((lambda t: g(start + t)) if start else g, 1), digits, omega)
        return total + v, size + s
    return _careful(work, precision)
