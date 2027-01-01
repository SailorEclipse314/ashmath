"""ashmath's own sqrt, exp, sin, ... for ordinary 16-digit floats and complex floats.

What draws, simulates or tries out random points uses these where Num would only cost time. The C++ versions are in
cpp/float_math.hpp. The Python versions below are used if that isn't built, and are off by a few units in the last place at most.
Nothing here needs Python's math module. The errors are the usual ones: ValueError where there is no answer, OverflowError where
it is too large for a float.
"""

from struct import pack, unpack

from .integers import _binomial, _gcd, _isqrt

try:
    from .. import _native
    _native.float_fsum
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = []

inf = float("inf")
nan = float("nan")
pi = 3.141592653589793
e = 2.718281828459045


# ---------------------------------------------------------------------------
# Whole numbers, rounding, and what is quick enough in Python
# ---------------------------------------------------------------------------

def floor(x):
    """The largest whole number that isn't above x."""
    return int(x // 1)


def ceil(x):
    """The smallest whole number that isn't below x."""
    return -int(-x // 1)


def gcd(*numbers):
    """The greatest common divisor of ints."""
    out = 0
    for n in numbers:
        out = _gcd(out, n)
    return out


def lcm(*numbers):
    """The least common multiple of ints."""
    out = 1
    for n in numbers:
        if not n:
            return 0
        out = abs(out // _gcd(out, n) * n)
    return out


def comb(n, k):
    """How many ways there are to choose k of n things."""
    return _binomial(n, min(k, n - k)) if 0 <= k <= n else 0


def factorial(n):
    """1 * 2 * ... * n, by multiplying numbers of about the same size."""
    if n < 0:
        raise ValueError("a negative number has no factorial")

    def product(low, high):
        if high - low < 8:
            out = 1
            for k in range(low, high):
                out *= k
            return out
        middle = (low + high) // 2
        return product(low, middle) * product(middle, high)
    return product(1, n + 1)


def isqrt(n):
    """The whole part of the square root of an int."""
    if n < 0:
        raise ValueError("a negative number has no real square root")
    return _isqrt(n)


def prod(numbers):
    """The product of all numbers."""
    out = 1
    for n in numbers:
        out *= n
    return out


def copysign(x, y):
    """The size of x with the sign of y, also that of -0.0."""
    return -abs(float(x)) if y < 0 or (y == 0 and str(float(y))[0] == "-") else abs(float(x))


def isinf(x):
    """Is this infinity or -infinity?"""
    return x == inf or x == -inf


def isnan(x):
    """Is this "not a number"?"""
    return x != x


def radians(x):
    """Degrees as radians."""
    return x * 0.017453292519943295


def degrees(x):
    """Radians as degrees."""
    return x * 57.29577951308232


def remainder(x, y):
    """x minus the closest multiple of y."""
    size = abs(y)
    out = abs(x) % size                         # exact
    if 2 * out > size or (2 * out == size and abs(x) // size % 2):
        out -= size
    return copysign(out, x) if not out else out if x >= 0 else -out


# ---------------------------------------------------------------------------
# The Python versions. A pair (high, low) is a float and what didn't fit into it.
# ---------------------------------------------------------------------------

def _finite(x):
    x = float(x)
    return x - x == 0


def _two_sum(a, b):
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def _two_product(a, b):
    t = 134217729.0 * a
    ah = t - (t - a)
    al = a - ah
    t = 134217729.0 * b
    bh = t - (t - b)
    bl = b - bh
    p = a * b
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _sqrt(x):
    if x < 0:
        raise ValueError("a negative number has no real square root")
    return float(x) ** 0.5


def _exp(x):
    y = e ** float(x)                      # and then what e lost by being a float
    return y + y * (x * 5.3182e-17) if 0 < y < inf else y


def _pieces(x):
    """(m, k) with x = m * 2**k and 0.7 < m < 1.42, for x > 0."""
    k = 0
    if x < 1e-300:
        x, k = x * 2.0 ** 64, -64
    bits = unpack("<Q", pack("<d", x))[0]
    k += (bits >> 52) - 1023
    m = unpack("<d", pack("<Q", bits & 0xfffffffffffff | 0x3ff0000000000000))[0]
    return (m / 2, k + 1) if m > 1.4140625 else (m, k)


_LOGS = []        # ln(k/128) for k = 89, 90, ... as pairs


def _log_pair(x):
    if not _LOGS:
        from .constants import _ln
        for k in range(89, 183):
            m, power = _ln((k * 78125, -7), 40)
            high = float(f"{m}e{power}")
            above, below = high.as_integer_ratio()
            _LOGS.append((high, float(f"{(m * 10 ** (power + 60) * below - above * 10 ** 60) // below}e-60")))
    m, k = _pieces(x)
    n = int(m * 128 + 0.5)
    c = n / 128
    f = m - c
    r = f / c
    p, q = _two_product(r, c)
    rest = ((f - p) - q) / c
    table, more = _LOGS[n - 89]
    s, a = _two_sum(k * 0.6931471805598903, table)          # ln(2) in two parts, the first with 40 bits
    s, b = _two_sum(s, r)
    square, c = _two_product(r, r)
    s, d = _two_sum(s, -square / 2)
    tail = r * square * (1 / 3 - r * (1 / 4 - r * (1 / 5 - r * (1 / 6 - r * (1 / 7 - r / 8)))))
    return s, d + (b + (a + (rest * (1 - r) + tail - c / 2 + (k * 5.497923018708371e-14 + more))))


def _log(x):
    x = x if isinstance(x, int) and x > 10 ** 300 else float(x)
    if x == inf or x != x:
        return x
    if x <= 0:
        raise ValueError("only numbers above 0 have a real logarithm")
    if isinstance(x, int):
        shift = x.bit_length() - 60
        return _log(x >> shift) + shift * 0.6931471805599453
    high, low = _log_pair(x)
    return high + low


def _log2(x):
    if isinstance(x, int) and x > 10 ** 300:
        shift = x.bit_length() - 60
        return _log2(x >> shift) + shift
    x = float(x)
    if not x > 0 or x == inf:
        return _log(x)
    m, k = _pieces(x)
    return k + _log(m) * 1.4426950408889634 if m != 1 else float(k)


def _log10(x):
    y = _log(x) * 0.4342944819032518
    whole = round(y) if abs(y) < 400 else 0
    return float(whole) if 0 <= whole < 23 and x == 10 ** whole else y


def _log1p(x):
    x = float(x)
    if x <= -1:
        raise ValueError("only numbers above -1 are possible here")
    if abs(x) < 0.004:
        return x - x * x * (1 / 2 - x * (1 / 3 - x * (1 / 4 - x * (1 / 5 - x * (1 / 6 - x * (1 / 7 - x / 8))))))
    s, low = _two_sum(1.0, x)
    return _log(s) + low / s if x < inf else x


def _expm1(x):
    x = float(x)
    if abs(x) > 0.35:
        return _exp(x) - 1
    term, total, n = x, 0.0, 1
    while abs(term) > 1e-19 * abs(x):
        n += 1
        term *= x / n
        total += term
    return x + total


_SINES = []        # (sin, cos) of k/32
_TURN = [0]


def _turned(x):
    """(quarter turns modulo 4, what is left) for a finite x."""
    if abs(x) < 0.7853981633974483:
        return 0, x, 0.0
    if abs(x) < 1e6:
        q = float(round(x * 0.6366197723675814))
        s, a = _two_sum(x - q * 1.5707963267341256, -q * 6.077100506303966e-11)          # pi/2 in pieces of 33 bits
        s, b = _two_sum(s, -q * 2.0222662487111665e-21)
        return int(q) & 3, s, a + b - q * 8.4784276603689e-32
    if not _TURN[0]:
        from .constants import _constant
        _TURN[0] = (_constant("pi", 420) << 1300) // (2 * 10 ** 420)
    above, below = x.as_integer_ratio()
    q, rest = divmod((above << 1300) // below + _TURN[0] // 2, _TURN[0])
    rest -= _TURN[0] // 2
    high = rest / (1 << 1300)
    return q & 3, high, 0.0


def _sine(x, which):
    """The sine for which = 0 and the cosine for which = 1."""
    x = float(x)
    if not _finite(x):
        if x != x:
            return x
        raise ValueError("infinity has no angle")
    if not _SINES:
        from .constants import _sin_cos
        for k in range(28):
            _SINES.append(tuple(float(f"{m}e{power}") for m, power in _sin_cos((k * 3125, -5), 40)))
    q, r, low = _turned(x)
    q += which
    if r < 0:
        r, low = -r, -low
        if not q & 1:
            q += 2
    k = int(r * 32 + 0.5)
    d = r - k / 32
    square = d * d
    s = d * square * (-1 / 6 + square * (1 / 120 - square / 5040)) + low
    c = square * (-1 / 2 + square * (1 / 24 - square / 720))
    S, K = _SINES[k]
    y = K + (K * c - S * (d + s)) if q & 1 else S + (K * d + (K * s + S * c)) if k else d + s
    return -y if q & 2 else y


def _sin(x):
    return _sine(x, 0) if x else float(x)


def _cos(x):
    return _sine(x, 1)


def _tan(x):
    return _sin(x) / _cos(x) if x else float(x)


_ANGLES = []        # atan(k/16)


def _atan(x):
    x = float(x)
    if not _ANGLES:
        from .constants import _atan2 as angle
        for k in range(17):
            m, power = angle((k * 625, -4), (1, 0), 30) if k else (0, 0)
            _ANGLES.append(float(f"{m}e{power}"))
    if x < 0:
        return -_atan(-x)
    if x > 1:
        return pi / 2 - (_atan(1 / x) - 6.123233995736766e-17)
    if x != x or x < 1e-8:
        return x
    k = int(x * 16 + 0.5)
    z = (x - k / 16) / (1 + x * k / 16)
    square = z * z
    return _ANGLES[k] + (z - z * square * (1 / 3 - square * (1 / 5 - square * (1 / 7 - square * (1 / 9 - square / 11)))))


def _atan2(y, x):
    y, x = float(y), float(x)
    if x != x or y != y:
        return nan
    if not y:
        return copysign(pi if copysign(1, x) < 0 else 0.0, y)
    if isinf(x) and isinf(y):
        return copysign(pi / 4 if x > 0 else 3 * pi / 4, y)
    if abs(y) > abs(x):
        out = pi / 2 - (_atan(x / abs(y)) - 6.123233995736766e-17)
    else:
        out = _atan(abs(y) / abs(x))
        if x < 0:
            out = pi - (out - 1.2246467991473532e-16)
    return copysign(out, y)


def _asin(x):
    if not -1 <= x <= 1:
        raise ValueError("only numbers from -1 to 1 are the sine of something")
    return _atan2(x, ((1 - x) * (1 + x)) ** 0.5)


def _acos(x):
    if not -1 <= x <= 1:
        raise ValueError("only numbers from -1 to 1 are the cosine of something")
    return 2 * _atan2(float(1 - x) ** 0.5, float(1 + x) ** 0.5)


def _sinh(x):
    x = float(x)
    if abs(x) < 0.35:
        term, total, n = x, 0.0, 1
        while abs(term) > 1e-19 * abs(x):
            n += 2
            term *= x * x / (n * (n - 1))
            total += term
        return x + total
    if abs(x) > 700 and abs(x) < inf:
        half = _exp(abs(x) / 2)
        return copysign(_checked(half / 2 * half), x)
    return (_exp(x) - _exp(-x)) / 2


def _cosh(x):
    x = abs(float(x))
    if 700 < x < inf:
        half = _exp(x / 2)
        return _checked(half / 2 * half)
    return (_exp(x) + _exp(-x)) / 2


def _checked(y):
    if y == inf:
        raise OverflowError("the answer is too large for a float")
    return y


def _tanh(x):
    if abs(x) > 22:
        return copysign(1.0, x)
    if not x:
        return float(x)
    y = _expm1(-2 * abs(x))
    return copysign(-y / (2 + y), x)


def _asinh(x):
    a = abs(float(x))
    if not a or a == inf:
        return float(x)
    y = _log(a) + 0.6931471805599453 if a > 1e9 else _log1p(a + a * a / (1 + (1 + a * a) ** 0.5))
    return copysign(y, x)


def _acosh(x):
    if x < 1:
        raise ValueError("only numbers from 1 on are possible here")
    t = float(x) - 1
    return _log(x) + 0.6931471805599453 if t > 1e9 else _log1p(t + (2 * t + t * t) ** 0.5)


def _atanh(x):
    if not -1 < x < 1:
        raise ValueError("only numbers between -1 and 1 are possible here")
    a = abs(float(x))
    return copysign(_log1p(2 * a / (1 - a)) / 2, x) if a else float(x)


def _cbrt(x):
    x = float(x)
    if not x or not _finite(x):
        return x
    y = abs(x) ** (1 / 3)
    return copysign(y - (y - abs(x) / (y * y)) / 3, x)


def _erf(x):
    x = float(x)
    if abs(x) > 6:
        return copysign(1.0, x)
    if abs(x) > 2:
        return copysign(1 - _erfc(abs(x)), x)
    term = total = x
    n = 1
    while abs(term) > 1e-18 * abs(total):
        n += 2
        term *= 2 * x * x / n
        total += term
    return total * 1.1283791670955126 * _exp(-x * x)


def _erfc(x):
    x = float(x)
    if x < 0.6:
        return 1 - _erf(x)
    if x > 27.3:
        return 0.0
    below = 0.0                                  # a continued fraction, from far out
    for k in range(30 + int(260 / (x * x)), 0, -1):
        below = k / 2 / (x + below)
    square, low = _two_product(x, x)
    return _exp(-square) * (1 - low) * 0.5641895835477563 / (x + below)


# ln(gamma(2 + x)) in powers of x, from x**1
_LOG_GAMMA = [float.fromhex(v) for v in """
    0x1.b0ee6072093cep-2 0x1.4a34cc4a60fa6p-2 -0x1.13e001a557607p-4 0x1.51322ac7d8483p-6
    -0x1.e404fc218f5f2p-8 0x1.7add6eadb6c30p-9 -0x1.38ac5c2bf8e08p-10 0x1.0b36af86396e9p-11
    -0x1.d3fd4c76d2fc8p-13 0x1.a127b0f17d65ap-14 -0x1.78de5bd7c81efp-15 0x1.580dcee66eb02p-16
    -0x1.3cbc963ce2243p-17 0x1.2597a39f34aacp-18 -0x1.11b2eb7679541p-19 0x1.0064cdeb22f0fp-20
    -0x1.e2600d93cfd2fp-22 0x1.c76bbb3f07a4dp-23 -0x1.af5a6cbbf8a97p-24 0x1.99b93c2070b0fp-25
    -0x1.862c734df3eacp-26 0x1.7469daccfadcdp-27 -0x1.6434a8447aeadp-28 0x1.555a877ffd2c3p-29""".split()]


def _near_2(x):
    out = 0.0
    for c in reversed(_LOG_GAMMA):
        out = out * x + c
    return out * x


def _rest(x):
    y = 1 / (x * x)
    return (1 / 12 - y * (1 / 360 - y * (1 / 1260 - y * (1 / 1680 - y * (1 / 1188 - y * 691 / 360360))))) / x


def _sin_pi(x):
    if x < 0:
        return -_sin_pi(-x)                # 2 + x would round
    x %= 2.0
    return _sin(pi * x) if x <= 0.5 else _sin(pi * (1 - x)) if x <= 1.5 else _sin(pi * (x - 2))


def _gamma(x):
    x = float(x)
    if x <= 0 and x == x // 1:
        raise ValueError("gamma is infinite here")
    if x < -0.5:
        return -pi / (x * _sin_pi(x)) / _gamma(-x) if x > -170 else 0.0
    if x > 171.7:
        if x == inf:
            return x
        raise OverflowError("the answer is too large for a float")
    if x > 30:
        half = x ** ((x - 0.5) / 2)
        return half * _exp(-x) * half * 2.5066282746310002 * _exp(_rest(x))
    if x <= 0.5:
        return _exp(_near_2(x)) / (x * (1 + x))
    out = 1.0
    while x > 2.5:
        x -= 1
        out *= x
    return out * (_exp(_near_2(x - 1)) / x if x <= 1.5 else _exp(_near_2(x - 2)))


def _lgamma(x):
    x = float(x)
    if x != x or isinf(x):
        return abs(x)
    if x <= 0 and x == x // 1:
        raise ValueError("gamma is infinite here")
    if x < -0.5:
        return _log(pi / abs(x * _sin_pi(x))) - _lgamma(-x)
    if x <= 0.5:
        return _near_2(x) - _log(abs(x)) - _log1p(x)
    if x <= 1.5:
        return _near_2(x - 1) - _log(x)
    if x <= 2.5:
        return _near_2(x - 2)
    if x < 20:
        return _log(_gamma(x))
    return (x - 0.5) * _log(x) - x + 0.9189385332046728 + _rest(x)


def _pow(x, y):
    """x**y, but a ValueError where that would be complex."""
    try:
        out = float(x) ** float(y)
    except ZeroDivisionError:
        raise ValueError("0 has no negative power") from None
    if isinstance(out, complex):
        raise ValueError("this power isn't real")
    return out


def _hypot(*parts):
    """The length of an arrow with these parts."""
    parts = [abs(float(x)) for x in parts]
    most = max(parts, default=0.0)
    if inf in parts:
        return inf
    if not most or 1e-140 < most < 1e140:
        return sum(x * x for x in parts) ** 0.5
    return most * sum((x / most) ** 2 for x in parts) ** 0.5


def _dist(p, q):
    """How far two places are apart."""
    p, q = list(p), list(q)
    if len(p) != len(q):
        raise ValueError("both places need the same number of coordinates")
    return _hypot(*[a - b for a, b in zip(p, q)])


def _fsum(numbers):
    """The sum of all floats, rounded only once at the end (J. R. Shewchuk, 1997)."""
    parts, special = [], 0.0
    for x in numbers:
        x = float(x)
        if not _finite(x):
            special += x
            continue
        used = 0
        for y in parts:
            x, low = _two_sum(x, y)
            if low:
                parts[used] = low
                used += 1
        parts[used:] = [x]
    if special:
        if special != special:
            raise ValueError("infinity minus infinity has no value")
        return special
    high = low = 0.0
    while parts:
        high, low = _two_sum(high, parts.pop())
        if low:
            break
    if parts and low * parts[-1] > 0:            # exactly between two floats: the rest says which one is closer
        y = low * 2
        x = high + y
        if y == x - high:
            high = x
    return high


# ---------------------------------------------------------------------------
# Complex numbers
# ---------------------------------------------------------------------------

def _phase(z):
    z = complex(z)
    return _atan2(z.imag, z.real)


def _cexp(z):
    z = complex(z)
    size = _exp(z.real)
    return complex(size * _cos(z.imag), size * _sin(z.imag)) if z.imag else complex(size, z.imag)


def _clog(z):
    z = complex(z)
    if not z:
        raise ValueError("0 has no logarithm")
    x, y = sorted((abs(z.real), abs(z.imag)), reverse=True)
    if 0.7 < x < 1.5:
        return complex(_log1p((x - 1) * (x + 1) + y * y) / 2, _phase(z))
    return complex(_log(_hypot(x, y)), _phase(z))


def _csqrt(z):
    z = complex(z)
    if not z:
        return complex(0.0, z.imag)
    t = ((abs(z.real) + _hypot(z.real, z.imag)) / 2) ** 0.5
    return complex(t, z.imag / (2 * t)) if z.real >= 0 else complex(abs(z.imag) / (2 * t), copysign(t, z.imag))


def _csin(z):
    z = complex(z)
    return complex(_sin(z.real) * _cosh(z.imag), _cos(z.real) * _sinh(z.imag))


def _ccos(z):
    z = complex(z)
    return complex(_cos(z.real) * _cosh(z.imag), -_sin(z.real) * _sinh(z.imag))


def _turned_left(f):
    """f(i*z)/i, which makes sin of sinh and so on."""
    def g(z):
        z = complex(z)
        w = f(complex(-z.imag, z.real))
        return complex(w.imag, -w.real)
    return g


def _csinh(z):
    z = complex(z)
    return complex(_sinh(z.real) * _cos(z.imag), _cosh(z.real) * _sin(z.imag))


def _ccosh(z):
    z = complex(z)
    return complex(_cosh(z.real) * _cos(z.imag), _sinh(z.real) * _sin(z.imag))


def _ctanh(z):
    z = complex(z)
    if abs(z.real) > 22:
        return complex(copysign(1.0, z.real), 4 * _sin(z.imag) * _cos(z.imag) * _exp(-2 * abs(z.real)))
    return _csinh(z) / _ccosh(z)


def _casinh(z):
    z = complex(z)
    a, b = _csqrt(complex(1 + z.imag, -z.real)), _csqrt(complex(1 - z.imag, z.real))
    return complex(_asinh(a.real * b.imag - a.imag * b.real), _atan2(z.imag, a.real * b.real - a.imag * b.imag))


def _cacos(z):
    z = complex(z)
    a, b = _csqrt(complex(1 - z.real, -z.imag)), _csqrt(complex(1 + z.real, z.imag))
    return complex(2 * _atan2(a.real, b.real), _asinh(b.real * a.imag - b.imag * a.real))


def _cacosh(z):
    z = complex(z)
    a, b = _csqrt(complex(z.real - 1, z.imag)), _csqrt(complex(z.real + 1, z.imag))
    return complex(_asinh(a.real * b.real + a.imag * b.imag), 2 * _atan2(a.imag, b.real))


def _catanh(z):
    z = complex(z)
    x, y = z.real, z.imag
    if z in (1, -1):
        raise ValueError("atanh is infinite here")
    a = abs(x)
    return complex(copysign(_log1p(4 * a / ((1 - a) ** 2 + y * y)) / 4, x), _atan2(2 * y, (1 - x) * (1 + x) - y * y) / 2)


if _native:
    def _large_too(f, more):
        """The logarithm of ints that are too large for a float, too."""
        def g(x):
            try:
                return f(x)
            except OverflowError:
                shift = x.bit_length() - 60
                return f(x >> shift) + shift * more
        return g

    sqrt, exp, expm1, log1p, isfinite = (_native.float_sqrt, _native.float_exp, _native.float_expm1, _native.float_log1p,
                                         _native.float_isfinite)
    log, log2, log10 = _native.float_log, _native.float_log2, _native.float_log10
    big_log2 = _large_too(log2, 1)
    sin, cos, tan, asin, acos, atan, atan2 = (_native.float_sin, _native.float_cos, _native.float_tan, _native.float_asin,
                                              _native.float_acos, _native.float_atan, _native.float_atan2)
    sinh, cosh, tanh, asinh, acosh, atanh = (_native.float_sinh, _native.float_cosh, _native.float_tanh, _native.float_asinh,
                                             _native.float_acosh, _native.float_atanh)
    cbrt, erf, erfc, gamma, lgamma = (_native.float_cbrt, _native.float_erf, _native.float_erfc, _native.float_gamma,
                                      _native.float_lgamma)
    pow, hypot, dist, fsum = _native.float_pow, _native.float_hypot, _native.float_dist, _native.float_fsum
    complex_exp, complex_log, complex_sqrt, phase = (_native.complex_exp, _native.complex_log, _native.complex_sqrt,
                                                     _native.complex_phase)
    complex_sin, complex_cos, complex_tan = _native.complex_sin, _native.complex_cos, _native.complex_tan
    complex_asin, complex_acos, complex_atan = _native.complex_asin, _native.complex_acos, _native.complex_atan
    complex_sinh, complex_cosh, complex_tanh = _native.complex_sinh, _native.complex_cosh, _native.complex_tanh
    complex_asinh, complex_acosh, complex_atanh = _native.complex_asinh, _native.complex_acosh, _native.complex_atanh
else:
    sqrt, exp, expm1, log1p, isfinite, log, log2, log10, big_log2 = _sqrt, _exp, _expm1, _log1p, _finite, _log, _log2, _log10, _log2
    sin, cos, tan, asin, acos, atan, atan2 = _sin, _cos, _tan, _asin, _acos, _atan, _atan2
    sinh, cosh, tanh, asinh, acosh, atanh = _sinh, _cosh, _tanh, _asinh, _acosh, _atanh
    cbrt, erf, erfc, gamma, lgamma, pow, hypot, dist, fsum = _cbrt, _erf, _erfc, _gamma, _lgamma, _pow, _hypot, _dist, _fsum
    complex_exp, complex_log, complex_sqrt, phase, complex_sin, complex_cos = _cexp, _clog, _csqrt, _phase, _csin, _ccos
    complex_sinh, complex_cosh, complex_tanh, complex_tan = _csinh, _ccosh, _ctanh, _turned_left(_ctanh)
    complex_asinh, complex_acosh, complex_atanh, complex_acos = _casinh, _cacosh, _catanh, _cacos
    complex_asin, complex_atan = _turned_left(_casinh), _turned_left(_catanh)
