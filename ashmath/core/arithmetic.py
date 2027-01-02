"""Arithmetic on (m, e) pairs of ints, meaning m * 10**e, and on pairs of those."""

from .integers import _digits, _isqrt, _TENS

__all__ = []


MAX_EXACT = 100_000   # whole-number results longer than this get rounded
ZERO = (0, 0)
ONE = (1, 0)


# ---------------------------------------------------------------------------
# Real arithmetic on (m, e) pairs. p = digits to round to, None = exact.
# to = 0 rounds to nearest, ties to even; -1 rounds down and 1 rounds up.
# ---------------------------------------------------------------------------

def _norm(m, e):
    """Strip trailing zeros so every value has exactly one representation."""
    if m == 0:
        return ZERO
    if m % 10 == 0:
        k = 1
        while m % 10 ** (2 * k) == 0:
            k *= 2
        while k:
            if m % 10 ** k == 0:
                m //= 10 ** k
                e += k
            else:
                k //= 2
    return (m, e)


def _round(x, p, to=0):
    """Round to p significant digits."""
    m, e = x
    if p is None:
        return _norm(m, e)
    cut = _digits(m) - p
    if cut > 0:
        unit = _TENS[cut] if cut < 1300 else 10 ** cut
        q, r = divmod(abs(m), unit)
        if to:
            if r and (m > 0) == (to > 0):
                q += 1
        elif 2 * r > unit or (2 * r == unit and q % 2):
            q += 1
        m, e = (-q if m < 0 else q), e + cut
    return _norm(m, e)


def _top(x):
    """Power of ten of the leading digit: 250 -> 2, 0.03 -> -2."""
    return _digits(x[0]) - 1 + x[1]


def _neg(x):
    return (-x[0], x[1])


def _abs(x):
    return (abs(x[0]), x[1])


def _add(x, y, p=None, to=0):
    if not x[0]:
        return _round(y, p, to)
    if not y[0]:
        return _round(x, p, to)
    if p is not None:
        if _top(x) < _top(y):
            x, y = y, x
        # If y is far too small to matter, a tiny stand-in rounds the same way
        # and avoids building a gigantic integer.
        floor = min(x[1], _top(x) - p - 3) - 1
        if _top(y) < floor:
            y = (1 if y[0] > 0 else -1, floor)
    e = min(x[1], y[1])
    return _round((x[0] * 10 ** (x[1] - e) + y[0] * 10 ** (y[1] - e), e), p, to)


def _mul(x, y, p=None, to=0):
    return _round((x[0] * y[0], x[1] + y[1]), p, to)


def _div(x, y, p, to=0):
    if not y[0]:
        raise ZeroDivisionError("division by zero")
    if not x[0]:
        return ZERO
    if _whole(x, y) and _top(y) <= _top(x) <= MAX_EXACT:
        a, b = _to_int(x), _to_int(y)
        if a % b == 0:
            return _norm(a // b, 0)
    shift = max(0, p + 3 + _digits(y[0]) - _digits(x[0]))
    q, r = divmod(abs(x[0]) * 10 ** shift, abs(y[0]))
    q = q * 10 + (1 if r else 0)      # remember that something was left over
    if (x[0] < 0) != (y[0] < 0):
        q = -q
    return _round((q, x[1] - y[1] - shift - 1), p, to)


def _sqrt(x, p, to=0):
    """Square root of a real x >= 0."""
    m, e = x
    if m == 0:
        return ZERO
    shift = max(0, 2 * (p + 3) - _digits(m))
    if (e - shift) % 2:
        shift += 1
    m *= 10 ** shift
    r = _isqrt(m)
    return _round((r * 10 + (1 if r * r != m else 0), (e - shift) // 2 - 1), p, to)


def _cmp(x, y):
    """Negative, zero or positive, like x - y."""
    sx, sy = (x[0] > 0) - (x[0] < 0), (y[0] > 0) - (y[0] < 0)
    if sx != sy or sx == 0:
        return sx - sy
    if _top(x) != _top(y):
        return sx if _top(x) > _top(y) else -sx
    return _add(x, _neg(y))[0]


def _whole(*xs):
    for x in xs:
        if x[1] < 0:
            return False
    return True


def _to_int(x):
    """Integer part, dropping any fraction."""
    m, e = x
    if e >= 0:
        return m * 10 ** e
    if _top(x) < 0:
        return 0
    n = abs(m) // 10 ** -e
    return -n if m < 0 else n


# ---------------------------------------------------------------------------
# Complex arithmetic on two pairs: z = (re, im)
# ---------------------------------------------------------------------------

def _cmul(z, w, p):
    (a, b), (c, d) = z, w
    if not b[0] and not d[0]:
        return _mul(a, c, p), ZERO
    return (_add(_mul(a, c), _neg(_mul(b, d)), p),
            _add(_mul(a, d), _mul(b, c), p))


def _cdiv(z, w, p):
    (a, b), (c, d) = z, w
    if not d[0]:
        return _div(a, c, p), _div(b, c, p)
    g = p + 10
    size = _add(_mul(c, c), _mul(d, d), g)
    return (_div(_add(_mul(a, c), _mul(b, d), g), size, p),
            _div(_add(_mul(b, c), _neg(_mul(a, d)), g), size, p))


def _cabs(z, p):
    a, b = z
    if not b[0]:
        return _round(_abs(a), p)
    return _sqrt(_add(_mul(a, a), _mul(b, b), 2 * p + 10), p)


def _csqrt(z, p):
    a, b = z
    if not b[0]:
        return (_sqrt(a, p), ZERO) if a[0] >= 0 else (ZERO, _sqrt(_neg(a), p))
    g = p + 10
    t = _sqrt(_div(_add(_abs(a), _cabs(z, g), g), (2, 0), g), g)
    other = _div(_abs(b), _mul(t, (2, 0)), g)
    re, im = (t, other) if a[0] >= 0 else (other, t)
    return _round(re, p), _round(im if b[0] > 0 else _neg(im), p)
