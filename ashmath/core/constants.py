"""pi, e and the code behind exp, ln, sin, atan and the other elementary functions."""

from .integers import _digits, _isqrt
from .arithmetic import (
    MAX_EXACT, ONE, ZERO, _abs, _add, _cmp, _cmul, _div, _mul, _neg, _round, _sqrt, _to_int,
    _top, _whole)

__all__ = []


# ---------------------------------------------------------------------------
# Constants and functions. These use "fixed point": the integer v stands for
# v / 10**n, with extra digits that get rounded off at the end.
# ---------------------------------------------------------------------------

def _fix(x, n):
    k = x[1] + n
    if k >= 0:
        return x[0] * 10 ** k
    return _to_int((x[0], k))


def _arc_inverse(k, s, sign):
    """atan(1/k) when sign is -1, atanh(1/k) when sign is +1, scaled by s."""
    power = total = s // k
    i, flip = 1, 1
    while power:
        power //= k * k
        i += 2
        flip *= sign
        total += flip * (power // i)
    return total


_cache = {}


def _constant(name, n):
    """pi or ln(10), scaled by 10**n. The longest version so far is kept."""
    have, value = _cache.get(name, (-1, 0))
    if have < n:
        s = 10 ** (n + 10)
        if name == "pi":
            value = 16 * _arc_inverse(5, s, -1) - 4 * _arc_inverse(239, s, -1)
        else:
            value = (46 * _arc_inverse(31, s, 1) + 34 * _arc_inverse(49, s, 1)
                     + 20 * _arc_inverse(161, s, 1))
        have, value = n, value // 10 ** 10
        _cache[name] = (have, value)
    return value // 10 ** (have - n)


def _check_size(x):
    if x[0] and _top(x) > MAX_EXACT:
        raise OverflowError("argument is too large for this function")


def _exp(x, p):
    if not x[0]:
        return ONE
    _check_size(x)
    # e**x = 10**k * e**r with 0 <= r < ln(10)
    n = p + 15 + max(0, _top(x) + 1)
    s = 10 ** n
    k, r = divmod(_fix(x, n), _constant("ln10", n))
    r >>= 8                              # shrink r, then square 8 times
    term = total = s
    i = 0
    while term:
        i += 1
        term = term * r // (s * i)
        total += term
    for _ in range(8):
        total = total * total // s
    return _round((total, k - n), p)


def _ln(x, p):
    """Natural log of a real x > 0."""
    # x = y * 10**k with y roughly between 0.3 and 3
    k = _top(x)
    y = (x[0], x[1] - k)
    if _cmp(y, (3, 0)) > 0:
        y, k = (y[0], y[1] - 1), k + 1
    n = p + 15
    if k == 0:
        d = _add(y, (-1, 0))
        if not d[0]:
            return ZERO
        if -_top(d) > p + 1:
            return _round(_add(d, _div(_mul(d, d), (-2, 0), p + 5), p + 5), p)
        n += max(0, -_top(d))            # y is near 1: keep the small digits
    s = 10 ** n
    v = _fix(y, n)
    for _ in range(4):                   # ln(y) = 16 * ln(y ** (1/16))
        v = _isqrt(v * s)
    t = abs(v - s) * s // (v + s)        # ln(v) = 2 * atanh((v-1)/(v+1))
    t2 = t * t // s
    term = total = t
    i = 1
    while term:
        term = term * t2 // s
        i += 2
        total += term // i
    total *= 32 if v >= s else -32
    digits = n + _digits(k)
    total = total * 10 ** (digits - n) + k * _constant("ln10", digits)
    return _round((total, -digits), p)


def _sin_cos(x, p):
    if not x[0]:
        return ZERO, ONE
    _check_size(x)
    if -_top(x) > p + 1:
        return _round(x, p), ONE
    n = p + 15 + max(0, _top(x))
    while True:                          # x = q * pi/2 + r, |r| <= pi/4
        half = _constant("pi", n + 1) // 20
        v = _fix(x, n)
        q = (v + half // 2) // half
        r = v - q * half
        if _digits(r) >= p + 8:
            break
        n += p + 10 - _digits(r)         # landed near a zero: use more digits
    s = 10 ** n
    a = abs(r)
    a2 = a * a // s
    results = []
    for term, i in ((a, 1), (s, 0)):     # sin series, then cos series
        total, sign = term, 1
        while term:
            term = term * a2 // (s * (i + 1) * (i + 2))
            i += 2
            sign = -sign
            total += sign * term
        results.append(total)
    sin, cos = results
    if r < 0:
        sin = -sin
    sin, cos = ((sin, cos), (cos, -sin), (-sin, -cos), (-cos, sin))[q % 4]
    return _round((sin, -n), p), _round((cos, -n), p)


def _atan_small(t, p):
    """atan of a real t with 0 <= t <= 1."""
    if not t[0]:
        return ZERO
    if -_top(t) > p + 1:
        return _round(t, p)
    n = p + 15 - _top(t)
    s = 10 ** n
    v = _fix(t, n)
    for _ in range(4):                   # atan(t) = 2 * atan(t/(1+sqrt(1+t^2)))
        v = v * s // (s + _isqrt(s * s + v * v))
    v2 = v * v // s
    term = total = v
    i, sign = 1, 1
    while term:
        term = term * v2 // s
        i += 2
        sign = -sign
        total += sign * (term // i)
    return _round((total * 16, -n), p)


def _atan2(y, x, p):
    """Angle of the point (x, y), from -pi to pi."""
    g = p + 10
    pi = (_constant("pi", g), -g)
    if not y[0]:
        return ZERO if x[0] >= 0 else _round(pi, p)
    half = _div(pi, (2, 0), g)
    ax, ay = _abs(x), _abs(y)
    if not x[0]:
        a = half
    elif _cmp(ay, ax) <= 0:
        a = _atan_small(_div(ay, ax, g), g)
    else:
        a = _add(half, _neg(_atan_small(_div(ax, ay, g), g)), g)
    if x[0] < 0:
        a = _add(pi, _neg(a), g)
    return _round(a if y[0] > 0 else _neg(a), p)


def _sinh_cosh(x, p):
    if not x[0]:
        return ZERO, ONE
    if -_top(x) > p + 1:
        return _round(x, p), ONE
    g = p + 10 + max(0, -_top(x))
    up = _exp(x, g)
    down = _div(ONE, up, g)
    return (_div(_add(up, _neg(down), g), (2, 0), p),
            _div(_add(up, down, g), (2, 0), p))


def _half_pi(p):
    return _div((_constant("pi", p + 10), -p - 10), (2, 0), p)


def _asin_real(x, p):
    """asin of a real x with -1 <= x <= 1."""
    s = _sqrt(_add(ONE, _neg(_mul(x, x)), p + 10), p + 10)
    return _atan2(x, s, p)


def _acos_real(x, p):
    """acos of a real x with -1 <= x <= 1."""
    s = _sqrt(_add(ONE, _neg(_mul(x, x)), p + 10), p + 10)
    return _atan2(s, x, p)


def _acosh_real(x, p):
    """acosh of a real x >= 1: ln(x + sqrt(x^2 - 1))."""
    d = _add(x, (-1, 0), p + 10)
    if not d[0]:
        return ZERO
    g = p + 10 + max(0, -_top(d))
    s = _sqrt(_add(_mul(x, x), (-1, 0), g), g)
    return _ln(_add(x, s, g), p)


def _asinh_real(x, p):
    """asinh of a real x: ln(x + sqrt(x^2 + 1)), worked out for |x|."""
    if not x[0]:
        return ZERO
    if -_top(x) > p + 1:
        return _round(x, p)
    ax = _abs(x)
    g = p + 10 + max(0, -_top(ax))
    s = _sqrt(_add(_mul(ax, ax), ONE, g), g)
    r = _ln(_add(ax, s, g), p)
    return r if x[0] > 0 else _neg(r)


def _atanh_real(x, p):
    """atanh of a real x with |x| < 1: ln((1 + x) / (1 - x)) / 2."""
    if not x[0]:
        return ZERO
    if -_top(x) > p + 1:
        return _round(x, p)
    gap = _add(ONE, _neg(_abs(x)), p + 10)
    g = p + 10 + max(0, -_top(x)) + max(0, -_top(gap))
    ratio = _div(_add(ONE, x, g), _add(ONE, _neg(x), g), g)
    return _div(_ln(ratio, p + 5), (2, 0), p)


def _cln(z, p):
    a, b = z
    if not a[0] and not b[0]:
        raise ValueError("log of zero is undefined")
    if not b[0]:
        return _ln(_abs(a), p), _atan2(b, a, p)
    size = _add(_mul(a, a), _mul(b, b), 2 * p + 10)
    return _div(_ln(size, p + 5), (2, 0), p), _atan2(b, a, p)


def _cexp(z, p):
    a, b = z
    g = p + 10
    size = _exp(a, g)
    if not b[0]:
        return _round(size, p), ZERO
    sin, cos = _sin_cos(b, g)
    return _mul(size, cos, p), _mul(size, sin, p)


def _cpow_int(z, n, p):
    """z ** n by repeated squaring, for an int n >= 0."""
    if _whole(*z) and max(_digits(x[0]) + x[1] for x in z) * n <= MAX_EXACT:
        g = p = None
    else:
        g = p + 10 + _digits(n)
    result = (ONE, ZERO)
    while n:
        if n & 1:
            result = _cmul(result, z, g)
        n >>= 1
        if n:
            z = _cmul(z, z, g)
    return _round(result[0], p), _round(result[1], p)


def _cpow(z, w, p):
    """z ** w = exp(w * ln(z)), for z != 0."""
    rough = _cmul(w, _cln(z, 10), 10)
    g = p + 15 + max([0] + [_top(x) + 1 for x in rough if x[0]])
    return _cexp(_cmul(w, _cln(z, g), g), p + 5)


def _tidy(z, p):
    """Round, and drop a part that is only rounding noise next to the other.

    This is what lets exp(i*pi) show as -1 rather than -1 + 0.000...01i.
    """
    a, b = _round(z[0], p), _round(z[1], p)
    if a[0] and b[0]:
        gap = _top(a) - _top(b)
        if gap > p - 3 and p > 3:
            b = ZERO
        elif -gap > p - 3 and p > 3:
            a = ZERO
    return a, b
