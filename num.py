"""
num.py - an arbitrary precision number that can also be complex.

Written from scratch on top of Python's built-in int. No imports.

    >>> from num import Num, I
    >>> Num(1) / 3
    Num('0.33333333333333333333333333333333333333333333333333')
    >>> print(Num("3+4i") * Num("3-4i"))     # imaginary part is zero, so it's hidden
    25
    >>> from num import *
    >>> sqrt(Num(-4))                        # same as Num(-4).sqrt()
    Num('2i')
    >>> derivative(lambda x: x**2 * sin(x))
    lambda x: x**2*cos(x) + 2*x*sin(x)
    >>> derivative(lambda x: x**2 * sin(x))(2)   # its value at 2
    Num('1.9726023611141572335938065456439306117450168014894')
    >>> partial(lambda x, y: x**2 * y, "x")      # partial derivative
    lambda x, y: 2*x*y
    >>> integral(0, pi(), sin)                   # definite integral
    Num('2')
    >>> contour_integral(lambda z: 1/z, circle(0, 1))
    Num('6.28318530717959i')
    >>> find_root(lambda x: x**2 - 2, 1)          # where f(x) = 0
    Num('1.4142135623730950488016887242096980785696718753769')
    >>> cross(Vector(1, 2, 3), Vector(4, 5, 6))
    Vector(-3, 6, -3)
    >>> derivative(Vector(cos, sin, lambda t: t))  # vector functions
    lambda t: Vector(-sin(t), cos(t), 1)
    >>> F = VectorField(lambda x, y: -y, lambda x, y: x)
    >>> line_integral(F, Vector(cos, sin), 0, 2*pi())   # work around a circle
    Num('6.28318530717959')
    >>> solve_ode(lambda t, y, dy: -y, 0, [1, 0])   # y'' = -y, y(0)=1, y'(0)=0
    <solution of an equation of order 2: y = lambda t: cos(t)>
    >>> solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1), boundary={"all": 0},
    ...           initial=lambda x: sin(pi()*x))          # heat equation
    <solution of the heat equation ...: u = lambda t, x: exp(-pi()**2*t)*sin(pi()*x)>
    >>> eigenvectors(Matrix([[2, 1], [1, 2]]))         # linear algebra
    [(Num('1'), 1, [Vector(-1, 1)]), (Num('3'), 1, [Vector(1, 1)])]
    >>> factorint(360), isprime(2**61 - 1), primepi(10**9)   # primes
    ({2: 3, 3: 2, 5: 1}, True, 50847534)
    >>> gamma(Num("0.5"))                                   # special functions
    Num('1.7724538509055160272981674833411451827975494561224')
    >>> hyper([1, 1], [2], Num("0.5"))                    # 2F1 = 2 ln 2
    Num('1.3862943611198906188344642429163531361510002687205')
    >>> Num.precision = 100                  # significant digits, default 50

How it works
    A real number is a pair (m, e) of ints meaning m * 10**e.
    A Num holds two of those pairs: the real part and the imaginary part.

Good to know
    * Results are rounded to Num.precision significant digits, except that
      +, -, * and ** on whole numbers stay exact, as they do for int
      (up to MAX_EXACT digits).
    * Floats are read the way they print, so Num(0.1) is exactly 0.1.
      For more digits than a float holds, pass a string: Num("0.1234...").
"""

MAX_EXACT = 100_000   # whole-number results longer than this get rounded
ZERO = (0, 0)
ONE = (1, 0)


# ---------------------------------------------------------------------------
# Integer helpers
# ---------------------------------------------------------------------------

def _digits(n):
    """How many decimal digits abs(n) has (0 has none)."""
    n = abs(n)
    if n == 0:
        return 0
    d = n.bit_length() * 30103 // 100000
    while 10 ** d <= n:
        d += 1
    while 10 ** (d - 1) > n:
        d -= 1
    return d


def _isqrt(n):
    """Floor of the square root of n (Newton's method)."""
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


# Python refuses to convert very long ints to/from text in one go,
# so these two work in pieces.

def _int_to_str(n):
    if n < 0:
        return "-" + _int_to_str(-n)
    d = _digits(n)
    if d <= 600:
        return str(n)
    high, low = divmod(n, 10 ** (d // 2))
    return _int_to_str(high) + _int_to_str(low).zfill(d // 2)


def _str_to_int(s):
    if len(s) <= 600:
        return int(s)
    k = len(s) // 2
    return _str_to_int(s[:-k]) * 10 ** k + _str_to_int(s[-k:])


# ---------------------------------------------------------------------------
# Real arithmetic on (m, e) pairs. p = digits to round to, None = exact.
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


def _round(x, p):
    """Round to p significant digits, ties to even."""
    m, e = x
    if p is None:
        return _norm(m, e)
    cut = _digits(m) - p
    if cut > 0:
        unit = 10 ** cut
        q, r = divmod(abs(m), unit)
        if 2 * r > unit or (2 * r == unit and q % 2):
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


def _add(x, y, p=None):
    if not x[0]:
        return _round(y, p)
    if not y[0]:
        return _round(x, p)
    if p is not None:
        if _top(x) < _top(y):
            x, y = y, x
        # If y is far too small to matter, a tiny stand-in rounds the same way
        # and avoids building a gigantic integer.
        floor = min(x[1], _top(x) - p - 3) - 1
        if _top(y) < floor:
            y = (1 if y[0] > 0 else -1, floor)
    e = min(x[1], y[1])
    return _round((x[0] * 10 ** (x[1] - e) + y[0] * 10 ** (y[1] - e), e), p)


def _mul(x, y, p=None):
    return _round((x[0] * y[0], x[1] + y[1]), p)


def _div(x, y, p):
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
    return _round((q, x[1] - y[1] - shift - 1), p)


def _sqrt(x, p):
    """Square root of a real x >= 0."""
    m, e = x
    if m == 0:
        return ZERO
    shift = max(0, 2 * (p + 3) - _digits(m))
    if (e - shift) % 2:
        shift += 1
    m *= 10 ** shift
    r = _isqrt(m)
    return _round((r * 10 + (1 if r * r != m else 0), (e - shift) // 2 - 1), p)


def _cmp(x, y):
    """Negative, zero or positive, like x - y."""
    sx, sy = (x[0] > 0) - (x[0] < 0), (y[0] > 0) - (y[0] < 0)
    if sx != sy or sx == 0:
        return sx - sy
    if _top(x) != _top(y):
        return sx if _top(x) > _top(y) else -sx
    return _add(x, _neg(y))[0]


def _whole(*xs):
    return all(x[1] >= 0 for x in xs)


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


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _parse_real(s):
    body = s[1:] if s[:1] in ("+", "-") else s
    mantissa, has_e, exponent = body.partition("e")
    whole, _, fraction = mantissa.partition(".")
    exp_digits = exponent[1:] if exponent[:1] in ("+", "-") else exponent

    def is_digits(text):
        return all(c in "0123456789" for c in text)

    if (not whole + fraction or not is_digits(whole + fraction)
            or not is_digits(exp_digits) or (has_e and not exp_digits)):
        raise ValueError
    m = _str_to_int(whole + fraction)
    return _norm(-m if s[0] == "-" else m, int(exponent or 0) - len(fraction))


def _parse(text):
    """Read '1.5', '-2e10', '3+4i', '3 - 4j', 'i', '(1+2j)' ..."""
    s = " ".join(text.lower().split())
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    for sign in "+-":
        s = s.replace(" " + sign, sign).replace(sign + " ", sign)
    try:
        if s[-1:] not in ("i", "j"):
            return _parse_real(s), ZERO
        s = s[:-1]
        # the imaginary part starts at the last sign that isn't an exponent's
        k = len(s) - 1
        while k > 0 and not (s[k] in "+-" and s[k - 1] != "e"):
            k -= 1
        k = max(k, 0)
        re, im = s[:k], s[k:]
        if im in ("", "+", "-"):
            im += "1"
        return (_parse_real(re) if re else ZERO), _parse_real(im)
    except ValueError:
        raise ValueError(f"not a number: {text!r}") from None


def _show(x):
    m, e = x
    if m == 0:
        return "0"
    sign = "-" if m < 0 else ""
    s = _int_to_str(abs(m))
    top = len(s) - 1 + e
    if top < -7 or e > max(len(s), 20):               # scientific
        return f"{sign}{s[0]}{'.' + s[1:] if s[1:] else ''}e{top:+d}"
    if e >= 0:
        return sign + s + "0" * e
    s = s.zfill(1 - e)
    return f"{sign}{s[:e]}.{s[e:]}"


def _to_places(x, places):
    """Round to a number of digits after the decimal point."""
    if not x[0]:
        return ZERO
    keep = _top(x) + 1 + places
    if keep < 0:
        return ZERO
    if keep == 0:     # e.g. 0.6 to 0 places: is it past the halfway point?
        past = _cmp(_abs(x), (5, -places - 1)) > 0
        return _norm((1 if x[0] > 0 else -1) if past else 0, -places)
    return _round(x, keep)


def _show_places(x, places):
    m, e = _to_places(x, places)
    s = _int_to_str(abs(m) * 10 ** (e + places)).zfill(places + 1)
    if places:
        s = s[:-places] + "." + s[-places:]
    return ("-" if m < 0 else "") + s


def _join(re, im):
    """Combine the two parts' text as 'a + bi'. re is None to leave it out."""
    sign, im = ("-", im[1:]) if im.startswith("-") else ("+", im)
    im = ("" if im == "1" else im) + "i"
    if re is None:
        return im if sign == "+" else "-" + im
    return f"{re} {sign} {im}"


# ---------------------------------------------------------------------------
# The class
# ---------------------------------------------------------------------------

class Num:
    """An arbitrary precision real or complex number. Values never change."""

    __slots__ = ("_re", "_im")

    precision = 50     # significant digits; set with Num.precision = 100

    def __new__(cls, value=0, imag=0):
        if isinstance(value, (_Dual, Expr)) or isinstance(imag, (_Dual, Expr)):
            if isinstance(imag, int) and imag == 0:
                return value                  # inside derivative()
            return (value if isinstance(value, Expr) else _lift(value)) + I * imag
        return object.__new__(cls)

    def __init__(self, value=0, imag=0):
        re, im = self._read(value)
        if not (isinstance(imag, int) and imag == 0):
            extra = self._read(imag)
            if im[0] or extra[1][0]:
                raise ValueError("with two arguments, both must be real")
            im = extra[0]
        self._re, self._im = re, im

    @staticmethod
    def _read(value):
        if isinstance(value, Num):
            return value._re, value._im
        if isinstance(value, int):
            return _norm(int(value), 0), ZERO
        if isinstance(value, float):
            return _parse(repr(float(value)))
        if isinstance(value, complex):
            return _parse(repr(value.real))[0], _parse(repr(value.imag))[0]
        if isinstance(value, str):
            return _parse(value)
        raise TypeError(f"can't make a Num from {type(value).__name__}")

    @staticmethod
    def _make(parts):
        new = object.__new__(Num)
        new._re, new._im = parts
        return new

    @staticmethod
    def _other(value):
        """Turn the other side of an operator into a Num, or None if it can't."""
        if isinstance(value, Num):
            return value
        if isinstance(value, (int, float, complex)):
            try:
                return Num(value)
            except ValueError:      # inf or nan
                return None
        return None

    @staticmethod
    def _p():
        p = Num.precision
        if not isinstance(p, int) or p < 1:
            raise ValueError("Num.precision must be a whole number, 1 or more")
        return p

    @property
    def _z(self):
        return self._re, self._im

    # ---- parts ----

    @property
    def real(self):
        return Num._make((self._re, ZERO))

    @property
    def imag(self):
        return Num._make((self._im, ZERO))

    def is_real(self):
        return self._im[0] == 0

    def is_integer(self):
        return self.is_real() and _whole(self._re)

    def conjugate(self):
        return Num._make((self._re, _neg(self._im)))

    def arg(self):
        """Angle in radians, from -pi to pi."""
        return Num._make((_atan2(self._im, self._re, self._p()), ZERO))

    # ---- display ----

    def __str__(self):
        if self.is_real():
            return _show(self._re)
        return _join(_show(self._re) if self._re[0] else None, _show(self._im))

    def __repr__(self):
        return f"Num('{self}')"

    def __format__(self, spec):
        """f'{x:.10f}' gives 10 decimal places, f'{x:.10}' 10 significant digits."""
        kind = spec[-1:] if spec[-1:] in ("f", "g") else ""
        count = spec[1:len(spec) - len(kind)]
        if not (spec.startswith(".") and count and all(c in "0123456789" for c in count)):
            return format(str(self), spec)
        n = int(count)
        if kind == "f":
            def show(x):
                return _show_places(x, n)
        else:
            def show(x):
                return _show(_round(x, max(n, 1)))
        if self.is_real():
            return show(self._re)
        return _join(show(self._re) if self._re[0] else None, show(self._im))

    # ---- arithmetic ----

    def __pos__(self):
        return self

    def __neg__(self):
        return Num._make((_neg(self._re), _neg(self._im)))

    def __abs__(self):
        if self.is_real():
            return Num._make((_abs(self._re), ZERO))
        return Num._make((_cabs(self._z, self._p()), ZERO))

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        parts = []
        for x, y in zip(self._z, other._z):
            exact = _whole(x, y) and max(_top(x), _top(y)) <= MAX_EXACT
            parts.append(_add(x, y, None if exact else self._p()))
        return Num._make(tuple(parts))

    __radd__ = __add__

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        z, w = self._z, other._z
        exact = (_whole(*z, *w)
                 and max(map(_top, z)) + max(map(_top, w)) <= MAX_EXACT)
        return Num._make(_cmul(z, w, None if exact else self._p()))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return Num._make(_cdiv(self._z, other._z, self._p()))

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __divmod__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        if not (self.is_real() and other.is_real()):
            raise TypeError("// and % only work on real numbers")
        x, y = self._re, other._re
        if not y[0]:
            raise ZeroDivisionError("division by zero")
        e = min(x[1], y[1])
        if max(x[1], y[1]) - e > MAX_EXACT:
            raise OverflowError("numbers are too far apart in size for // and %")
        q, r = divmod(x[0] * 10 ** (x[1] - e), y[0] * 10 ** (y[1] - e))
        return Num(q), Num._make((_norm(r, e), ZERO))

    def __rdivmod__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else divmod(other, self)

    def __floordiv__(self, other):
        result = self.__divmod__(other)
        return result if result is NotImplemented else result[0]

    def __rfloordiv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other // self

    def __mod__(self, other):
        result = self.__divmod__(other)
        return result if result is NotImplemented else result[1]

    def __rmod__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other % self

    def __pow__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        p = self._p()
        if other.is_integer() and _top(other._re) < 1000:
            n = _to_int(other._re)
            if n >= 0:
                return Num._make(_cpow_int(self._z, n, p))
            if not self:
                raise ZeroDivisionError("zero can't be raised to a negative power")
            bottom = _cpow_int(self._z, -n, p + 10)
            return Num._make(_cdiv((ONE, ZERO), bottom, p))
        if not self:
            if other._re[0] > 0:
                return Num(0)
            raise ZeroDivisionError("zero can't be raised to that power")
        if other._z == ((5, -1), ZERO):
            return self.sqrt()
        return Num._make(_tidy(_cpow(self._z, other._z, p), p))

    def __rpow__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other ** self

    # ---- functions ----

    def sqrt(self):
        return Num._make(_csqrt(self._z, self._p()))

    def root(self, n):
        """The principal n-th root, e.g. Num(8).root(3) is 2."""
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a whole number, 1 or more")
        if not self:
            return self
        p = self._p()
        g = p + 15 + _digits(_top(self._re)) + _digits(_top(self._im))
        power = _cdiv(_cln(self._z, g), ((n, 0), ZERO), g)
        return Num._make(_tidy(_cexp(power, p + 5), p))

    def exp(self):
        p = self._p()
        return Num._make(_tidy(_cexp(self._z, p + 5), p))

    def ln(self):
        return Num._make(_cln(self._z, self._p()))

    def log(self, base=10):
        base = self._other(base)
        if base is None:
            raise TypeError("base must be a number")
        p = self._p()
        bottom = _cln(base._z, p + 10)
        top = _cln(self._z, p + 10)
        return Num._make(tuple(_round(x, p) for x in _cdiv(top, bottom, p + 5)))

    def _sin_and_cos(self):
        p = self._p()
        g = p + 10
        sin, cos = _sin_cos(self._re, g)
        if self.is_real():
            return (_round(sin, p), ZERO), (_round(cos, p), ZERO)
        sinh, cosh = _sinh_cosh(self._im, g)
        return (_tidy((_mul(sin, cosh), _mul(cos, sinh)), p),
                _tidy((_mul(cos, cosh), _neg(_mul(sin, sinh))), p))

    def sin(self):
        return Num._make(self._sin_and_cos()[0])

    def cos(self):
        return Num._make(self._sin_and_cos()[1])

    def tan(self):
        p = self._p()
        g = p + 10
        sin, cos = _sin_cos(self._re, g)
        if self.is_real():
            return Num._make((_div(sin, cos, p), ZERO))
        sinh, cosh = _sinh_cosh(self._im, g)
        top = (_mul(sin, cosh), _mul(cos, sinh))
        bottom = (_mul(cos, cosh), _neg(_mul(sin, sinh)))
        return Num._make(_tidy(_cdiv(top, bottom, g), p))

    @staticmethod
    def pi():
        """Pi to the current precision."""
        p = Num._p()
        return Num._make((_round((_constant("pi", p + 10), -p - 10), p), ZERO))

    @staticmethod
    def e():
        """Euler's number to the current precision."""
        return Num(1).exp()

    def sec(self):
        return 1 / self.cos()

    def csc(self):
        return 1 / self.sin()

    def cot(self):
        return self.cos() / self.sin()

    def _times_i(self):
        """self * i, done exactly (no rounding)."""
        return Num._make((_neg(self._im), self._re))

    def _over_i(self):
        """self / i, done exactly."""
        return Num._make((self._im, _neg(self._re)))

    def sinh(self):
        if self.is_real():
            return Num._make((_sinh_cosh(self._re, self._p())[0], ZERO))
        return self._times_i().sin()._over_i()

    def cosh(self):
        if self.is_real():
            return Num._make((_sinh_cosh(self._re, self._p())[1], ZERO))
        return self._times_i().cos()

    def tanh(self):
        p = self._p()
        x = self._re
        if not self.is_real():
            return self._times_i().tan()._over_i()
        if -_top(x) > p + 1 if x[0] else True:
            return Num._make((_round(x, p), ZERO))
        sinh, cosh = _sinh_cosh(x, p + 10)
        return Num._make((_div(sinh, cosh, p), ZERO))

    # Inverse functions. For a real input outside the usual range (asin(2),
    # acosh(-3), ...) the answer is complex, and matches Python's cmath.

    def _guarded(self, formula):
        """Run a complex formula with extra digits, then round back.

        The extra digits make up for what is lost to cancellation near
        the points where these functions misbehave (0, +-1, +-i, huge z).
        """
        p = self._p()
        z = self._z
        square = _cmul(z, z, p + 10)
        extra = 20
        size = _cabs(z, 10)
        if size[0]:
            extra += 2 * abs(_top(size))
        for sign in (1, -1):
            near = (_add(ONE, _mul((sign, 0), square[0]), p + 10),
                    _mul((sign, 0), square[1]))
            near = _cabs(near, 10)
            if near[0]:
                extra += max(0, -_top(near))
        old, saved = Num.precision, _tracing[0]
        Num.precision, _tracing[0] = p + extra, 0
        try:
            result = formula(self)
        finally:
            Num.precision, _tracing[0] = old, saved
        return Num._make(_tidy(result._z, p))

    def asin(self):
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: -I * ln(I * z + sqrt(1 - z) * sqrt(1 + z)))
        if _cmp(_abs(x), ONE) <= 0:
            return Num._make((_asin_real(x, p), ZERO))
        half_pi = _half_pi(p)
        return Num._make((half_pi if x[0] > 0 else _neg(half_pi),
                          _acosh_real(_abs(x), p)))

    def acos(self):
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: -I * ln(z + I * sqrt(1 - z) * sqrt(1 + z)))
        if _cmp(_abs(x), ONE) <= 0:
            return Num._make((_acos_real(x, p), ZERO))
        pi = _round((_constant("pi", p + 10), -p - 10), p)
        return Num._make((ZERO if x[0] > 0 else pi, _neg(_acosh_real(_abs(x), p))))

    def atan(self):
        if self.is_real():
            return Num._make((_atan2(self._re, ONE, self._p()), ZERO))
        if self == I or self == -I:
            raise ValueError("atan(i) and atan(-i) are infinite")
        return self._guarded(lambda z: I / 2 * (ln(1 - I * z) - ln(1 + I * z)))

    def asinh(self):
        if self.is_real():
            return Num._make((_asinh_real(self._re, self._p()), ZERO))
        return self._times_i().asin()._over_i()

    def acosh(self):
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: ln(z + sqrt(z - 1) * sqrt(z + 1)))
        if _cmp(x, ONE) >= 0:
            return Num._make((_acosh_real(x, p), ZERO))
        if _cmp(x, (-1, 0)) >= 0:
            return Num._make((ZERO, _acos_real(x, p)))
        pi = _round((_constant("pi", p + 10), -p - 10), p)
        return Num._make((_acosh_real(_abs(x), p), pi))

    def atanh(self):
        p, x = self._p(), self._re
        if not self.is_real():
            return self._guarded(lambda z: (ln(1 + z) - ln(1 - z)) / 2)
        c = _cmp(_abs(x), ONE)
        if c == 0:
            raise ValueError("atanh(1) and atanh(-1) are infinite")
        if c < 0:
            return Num._make((_atanh_real(x, p), ZERO))
        ax = _abs(x)
        g = p + 10 + max(0, -_top(_add(ax, (-1, 0), p + 10)))
        ratio = _div(_add(ax, ONE, g), _add(ax, (-1, 0), g), g)
        re = _div(_ln(ratio, p + 5), (2, 0), p)
        return Num._make((re if x[0] > 0 else _neg(re), _half_pi(p)))

    # ---- comparing ----

    def __eq__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._z == other._z

    def __hash__(self):
        if self.is_integer() and _top(self._re) <= MAX_EXACT:
            return hash(_to_int(self._re))
        return hash(float(self) if self.is_real() else complex(self))

    def _compare(self, other):
        other = self._other(other)
        if other is None:
            return None
        if not (self.is_real() and other.is_real()):
            raise TypeError("complex numbers have no order; compare abs() instead")
        return _cmp(self._re, other._re)

    def __lt__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c < 0

    def __le__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c <= 0

    def __gt__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c > 0

    def __ge__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c >= 0

    def __bool__(self):
        return bool(self._re[0] or self._im[0])

    # ---- converting ----

    def _need_real(self, kind):
        if not self.is_real():
            raise TypeError(f"can't convert a complex number to {kind}")

    def __int__(self):
        self._need_real("int")
        return _to_int(self._re)

    def __float__(self):
        self._need_real("float")
        return self._float(self._re)

    def __complex__(self):
        return complex(self._float(self._re), self._float(self._im))

    @staticmethod
    def _float(x):
        # enough digits for a correctly rounded float in all but contrived cases
        m, e = _round(x, 400)
        return float(f"{m}e{e}")

    def __round__(self, places=None):
        self._need_real("a rounded value")
        x = _to_places(self._re, places or 0)
        return _to_int(x) if places is None else Num._make((x, ZERO))




# ---------------------------------------------------------------------------
# Plain functions, so you can write sqrt(x) instead of x.sqrt().
# They also take ordinary Python numbers and strings: sqrt(2), sqrt("3+4i").
# Each one also knows its own derivative, which is what derivative() uses.
# ---------------------------------------------------------------------------

_SLOPES = {}       # each function's derivative rule, by name


def _function(name, slope):
    """Make a function like sin from the Num method of that name.

    slope(x, y) is its derivative at x, where y is the function's value at x.
    """
    _SLOPES[name] = slope

    def f(z):
        if isinstance(z, Expr) or (_tracing[0] and not isinstance(z, _Dual)):
            return _call(name, _as_expr(z))     # writing out a formula
        if isinstance(z, _Dual):
            value = f(z.val)
            return _dual(z.tag, value, _times(slope(z.val, value), z.eps))
        return getattr(Num(z), name)()
    f.__name__ = f.__qualname__ = name
    return f


# The derivative rules, written with x for the input and y for the output.
sqrt = _function("sqrt", lambda x, y: 1 / (2 * y))
exp = _function("exp", lambda x, y: y)
ln = _function("ln", lambda x, y: 1 / x)
sin = _function("sin", lambda x, y: cos(x))
cos = _function("cos", lambda x, y: -sin(x))
tan = _function("tan", lambda x, y: 1 / cos(x) ** 2)
sec = _function("sec", lambda x, y: y * tan(x))
csc = _function("csc", lambda x, y: -y * cot(x))
cot = _function("cot", lambda x, y: -1 / sin(x) ** 2)
asin = _function("asin", lambda x, y: 1 / sqrt(1 - x * x))
acos = _function("acos", lambda x, y: -1 / sqrt(1 - x * x))
atan = _function("atan", lambda x, y: 1 / (1 + x * x))
sinh = _function("sinh", lambda x, y: cosh(x))
cosh = _function("cosh", lambda x, y: sinh(x))
tanh = _function("tanh", lambda x, y: 1 / cosh(x) ** 2)
asinh = _function("asinh", lambda x, y: 1 / sqrt(x * x + 1))
acosh = _function("acosh", lambda x, y: 1 / (sqrt(x - 1) * sqrt(x + 1)))
atanh = _function("atanh", lambda x, y: 1 / (1 - x * x))


def root(z, n):
    """The principal n-th root: root(8, 3) is 2."""
    if _tracing[0] and not isinstance(z, _Dual):
        z = _as_expr(z)
    if isinstance(z, Expr):
        return Expr("root", z, n)
    if isinstance(z, _Dual):
        value = root(z.val, n)
        return _dual(z.tag, value, _times(value / (n * z.val), z.eps))
    return Num(z).root(n)


def log(z, base=10):
    """Log in any base. Base 10 if you leave it out; use ln for natural log."""
    if isinstance(z, Expr) or isinstance(base, Expr) or (
            _tracing[0] and not isinstance(z, _Dual) and not isinstance(base, _Dual)):
        return ln(_as_expr(z)) / _call("ln", _as_expr(base))
    if isinstance(z, _Dual) or isinstance(base, _Dual):
        return ln(z) / ln(base)
    return Num(z).log(base)


def real(z):
    if isinstance(z, Expr):
        return _call("real", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, real(z.val), real(z.eps))
    return Num(z).real


def imag(z):
    if isinstance(z, Expr):
        return _call("imag", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, imag(z.val), imag(z.eps))
    return Num(z).imag


def conjugate(z):
    if isinstance(z, Expr):
        return _call("conjugate", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, conjugate(z.val), conjugate(z.eps))
    return Num(z).conjugate()


def arg(z):
    if isinstance(z, Expr):
        return _call("arg", z)
    if isinstance(z, _Dual):
        v = z.val
        return _dual(z.tag, arg(v),
                     _times(imag(conjugate(v) * z.eps), 1 / (abs(v) ** 2)))
    return Num(z).arg()


def is_real(z):
    return Num(_primal(z)).is_real()


def is_integer(z):
    return Num(_primal(z)).is_integer()


def pi():
    return Expr("pi") if _tracing[0] else Num.pi()


def e():
    return Expr("e") if _tracing[0] else Num.e()


# ---------------------------------------------------------------------------
# Derivatives
#
# derivative(f) works by "automatic differentiation": it calls f with a
# special number x + 1*eps, where eps is an infinitely small amount with
# eps * eps = 0. Every operation carries the slope along using the rules
# of calculus (product rule, chain rule, ...), so what comes out of f is
# f(x) + f'(x)*eps. That gives the exact derivative, not an estimate,
# for any function built from the operations and functions in this file,
# including loops and if statements.
# ---------------------------------------------------------------------------

def _primal(x):
    """The plain number underneath, with all slopes removed."""
    while isinstance(x, _Dual):
        x = x.val
    return x


def _is_zero(x):
    return isinstance(x, (int, Num)) and not x


def _times(x, y):
    if _is_zero(x) or _is_zero(y):
        return 0
    return x * y


def _plus(x, y):
    if _is_zero(x):
        return y
    if _is_zero(y):
        return x
    return x + y


def _dual(tag, val, eps):
    return val if _is_zero(eps) else _Dual(tag, val, eps)


def _lift(x):
    if isinstance(x, (_Dual, Num)):
        return x
    if isinstance(x, (int, float, complex)):
        return Num(x)
    return None


def _split(x, tag):
    """(value, slope) of x for the derivative with this tag."""
    if isinstance(x, _Dual) and x.tag == tag:
        return x.val, x.eps
    return x, 0


def _tag(x, y):
    return max(x.tag if isinstance(x, _Dual) else -1,
               y.tag if isinstance(y, _Dual) else -1)


def _binary(rule):
    """Turn rule(a, da, b, db, tag) into a pair of operator methods."""
    def forward(self, other):
        other = _lift(other)
        if other is None:
            return NotImplemented
        t = _tag(self, other)
        return rule(*_split(self, t), *_split(other, t), t)

    def backward(self, other):
        other = _lift(other)
        if other is None:
            return NotImplemented
        t = _tag(self, other)
        return rule(*_split(other, t), *_split(self, t), t)
    return forward, backward


def _add_rule(a, da, b, db, t):
    return _dual(t, a + b, _plus(da, db))


def _mul_rule(a, da, b, db, t):
    return _dual(t, a * b, _plus(_times(a, db), _times(da, b)))


def _div_rule(a, da, b, db, t):
    q = a / b
    top = _plus(da, -_times(q, db))
    return _dual(t, q, 0 if _is_zero(top) else top / b)


def _pow_rule(a, da, b, db, t):
    if _is_zero(db):                       # x ** constant
        if _is_zero(b):
            return Num(1)
        return _dual(t, a ** b, _times(b * a ** (b - 1), da))
    value = a ** b
    if _is_zero(da):                       # constant ** x
        if _is_zero(a):
            return value
        return _dual(t, value, _times(value * ln(a), db))
    return _dual(t, value, value * (db * ln(a) + b * da / a))


class _Dual:
    """value + slope*eps, used inside derivative(). You never make these."""

    __slots__ = ("tag", "val", "eps")
    count = 0           # each derivative call gets its own tag

    def __init__(self, tag, val, eps):
        self.tag, self.val, self.eps = tag, val, eps

    def __repr__(self):
        return f"<{_primal(self)} inside derivative()>"

    __str__ = __repr__

    __add__, __radd__ = _binary(_add_rule)
    __mul__, __rmul__ = _binary(_mul_rule)
    __truediv__, __rtruediv__ = _binary(_div_rule)
    __pow__, __rpow__ = _binary(_pow_rule)

    def __neg__(self):
        return _Dual(self.tag, -self.val, -self.eps)

    def __pos__(self):
        return self

    def __sub__(self, other):
        other = _lift(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        other = _lift(other)
        return NotImplemented if other is None else -self + other

    def __abs__(self):
        v = self.val
        size = abs(v)
        if not _primal(size):
            raise ValueError("abs has no derivative at 0")
        return _dual(self.tag, size,
                     _times(real(conjugate(v) * self.eps), 1 / size))

    @property
    def real(self):
        return real(self)

    @property
    def imag(self):
        return imag(self)

    # Steps like rounding and // are flat, so their slope is 0.
    def __floordiv__(self, other):
        return Num(_primal(self)) // _primal(other)

    def __rfloordiv__(self, other):
        return Num(_primal(other)) // _primal(self)

    def __mod__(self, other):
        return self - other * (self // other)

    def __rmod__(self, other):
        return other - self * (other // self)

    def __round__(self, places=None):
        return round(Num(_primal(self)), places)

    # Comparisons look at the plain value, so if statements work.
    def __eq__(self, other):
        return Num(_primal(self)) == _primal(other)

    def __ne__(self, other):
        return not self == other

    def __lt__(self, other):
        return Num(_primal(self)) < _primal(other)

    def __le__(self, other):
        return Num(_primal(self)) <= _primal(other)

    def __gt__(self, other):
        return Num(_primal(self)) > _primal(other)

    def __ge__(self, other):
        return Num(_primal(self)) >= _primal(other)

    __hash__ = None

    def __bool__(self):
        return bool(_primal(self))

    def _no_convert(self, *args):
        raise TypeError("inside derivative(), use the functions from num "
                        "(sqrt, sin, ...) rather than math's, and don't "
                        "convert to int or float")

    __float__ = __int__ = __complex__ = __index__ = _no_convert


# x.sqrt(), x.sin(), ... also work on the special numbers derivative() uses
for _name in ("sqrt", "root", "exp", "ln", "log", "sin", "cos", "tan", "sec",
              "csc", "cot", "asin", "acos", "atan", "sinh", "cosh", "tanh",
              "asinh", "acosh", "atanh", "arg", "conjugate", "is_real",
              "is_integer"):
    _method = (lambda f: lambda self, *a: f(self, *a))(globals()[_name])
    setattr(_Dual, _name, _method)


def derivative(f, n=1):
    """Return the derivative of f as a new function you can call and print.

        f = lambda x: x**2 * sin(x)
        df = derivative(f)
        print(df)                 # lambda x: x**2*cos(x) + 2*x*sin(x)
        df(3)                     # its value at 3
        derivative(f, 2)          # second derivative

    f can be any Python function of one number that uses +, -, *, /, **,
    abs and the functions in this file. Complex numbers work too.

    If f uses an if statement or a comparison on x, the derivative still
    works and is still exact, but it can't be printed as one formula.
    """
    if not callable(f):
        raise TypeError("derivative() needs a function, like derivative(sin)")
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a whole number, 0 or more")
    if n == 0:
        return f
    vector = _vector_function_of(f)
    if vector is not None:                 # a vector function: part by part
        return vector.derivative(n)
    tree, var = _trace(f)
    if tree is None:                       # can't be written as a formula
        g = f
        for _ in range(n):
            g = _derivative_once(g)
        return _Unprintable(g, getattr(f, "__name__", "f"),
                            f"derivative {n}", _trace.why)
    if len(var) != 1:
        raise TypeError(f"f has {len(var)} variables; use partial() to say "
                        f"which one to take the derivative for")
    for _ in range(n):
        tree = _simplify(_diff(tree, {}))
    return _Formula(tree, var)


def formula(f):
    """Turn a Python function into a printable formula: formula(lambda x: x*x)."""
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: "
                         f"{_trace.why}")
    return _Formula(_simplify(tree), var)


def _derivative_once(f):
    """The derivative's values, by automatic differentiation (no formula)."""
    def df(x):
        _Dual.count += 1
        tag = _Dual.count
        if not isinstance(x, _Dual):
            x = Num(x)
        y = f(_Dual(tag, x, Num(1)))
        if isinstance(y, Vector):          # a vector function
            return Vector([_slope_of(c, tag) for c in y])
        return _slope_of(y, tag)
    name = getattr(f, "__name__", "f")
    df.__name__ = df.__qualname__ = name + "'"
    return df


def partial(f, *wrt):
    """Partial derivative of a function of several variables.

        f = lambda x, y: x**2 * y + sin(x * y)
        partial(f, "x")           # lambda x, y: 2*x*y + y*cos(x*y)
        partial(f, "y")           # lambda x, y: x**2 + x*cos(x*y)
        partial(f, "x", "y")      # mixed: first by x, then by y
        partial(f, "x", "x")      # second partial by x
        partial(f, "x")(1, 2)     # its value at x=1, y=2

    Name each variable as written in f, or give its position (0 for the
    first). The result can be called with all of f's variables, and prints
    as a formula. As with derivative(), a function with an if statement on
    its variables still works but can't be printed.
    """
    if not callable(f):
        raise TypeError("partial() needs a function, like partial(f, 'x')")
    if not wrt:
        raise TypeError("say which variable, like partial(f, 'x')")
    code = getattr(f, "__code__", None)
    if isinstance(f, _Formula):
        names = list(f.vars)
    elif isinstance(f, _Unprintable):
        names = f._names
    elif getattr(f, "_names", None) is not None:
        names = list(f._names)
    elif code is not None:
        names = list(code.co_varnames[:code.co_argcount])
    else:
        names = ["x"]
    shown = _var_names(f) if not isinstance(f, (_Formula, _Unprintable)) else names
    order = []
    for w in wrt:
        if isinstance(w, int) and not isinstance(w, bool) and 0 <= w < len(names):
            order.append(w)
        elif isinstance(w, str) and w in names:
            order.append(names.index(w))
        elif isinstance(w, str) and w in shown:
            order.append(shown.index(w))
        else:
            raise ValueError(f"{w!r} isn't one of the variables {names}")
    label = "partial derivative by " + ", ".join(shown[k] for k in order)
    tree, var = _trace(f)
    if tree is None:                       # can't be written as a formula
        g = f
        for k in order:
            g = _partial_once(g, k)
        result = _Unprintable(g, getattr(f, "__name__", "f"), label, _trace.why)
        result._names = names
        return result
    for k in order:
        tree = _simplify(_diff(tree, {}, k))
    return _Formula(tree, var)


def _partial_once(f, k):
    """Values of the partial derivative by variable k (no formula)."""
    def df(*x):
        _Dual.count += 1
        tag = _Dual.count
        x = [v if isinstance(v, _Dual) else Num(v) for v in x]
        x[k] = _Dual(tag, x[k], Num(1))
        y = f(*x)
        if isinstance(y, _Dual) and y.tag == tag:
            slope = y.eps
        elif isinstance(y, (_Dual, Num, int, float, complex)):
            slope = 0
        else:
            raise TypeError("the function must return a number")
        return slope if isinstance(slope, (_Dual, Num)) else Num(slope)
    return df


def _slope_of(y, tag):
    """The derivative part of f's answer y, for the derivative with this tag."""
    if isinstance(y, _Dual) and y.tag == tag:
        slope = y.eps
    elif isinstance(y, (_Dual, Num, int, float, complex)):
        slope = 0                          # f doesn't change with x
    else:
        raise TypeError("the function must return a number")
    return slope if isinstance(slope, (_Dual, Num)) else Num(slope)


class _Unprintable:
    """A derivative that works but has no single formula."""

    def __init__(self, function, name, n, why):
        self._function, self._name, self._n, self._why = function, name, n, why
        self._names = ["x"]

    def __call__(self, *x):
        return self._function(*x)

    def __repr__(self):
        return (f"<{self._n} of {self._name}: no single formula, "
                f"because {self._why}>")


# ---------------------------------------------------------------------------
# Formulas
#
# To find a formula, f is called once with a stand-in for x (an Expr).
# Instead of computing, every operation records itself, so what comes back
# is f written out as a tree: x**2 * sin(x) becomes * ( ** (x, 2), sin(x) ).
# The derivative is then worked out on that tree with the usual rules,
# tidying up as it goes (0 + a is a, 1 * a is a, x * x is x**2, ...).
# ---------------------------------------------------------------------------

class _CantWrite(Exception):
    """f did something (like an if statement) that a formula can't record."""


_tracing = [0]      # above 0 while f is being turned into a formula


class Expr:
    """A piece of a formula. derivative() and formula() make these."""

    __slots__ = ("op", "args", "key")

    def __init__(self, op, *args):
        self.op, self.args = op, args
        self.key = (op,) + tuple(
            a.key if isinstance(a, Expr) else
            ("num", str(a)) if isinstance(a, Num) else a for a in args)

    def __repr__(self):
        return _text(self, _NAMES_IN_ORDER)[0]

    def _stop(self, *args):
        raise _CantWrite

    __bool__ = __float__ = __int__ = __complex__ = __index__ = _stop
    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = _stop
    __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = __round__ = _stop
    is_real = is_integer = _stop
    __hash__ = None

    def __add__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_add(self, other)

    def __radd__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_add(other, self)

    def __sub__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_sub(self, other)

    def __rsub__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_sub(other, self)

    def __mul__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_mul(self, other)

    def __rmul__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_mul(other, self)

    def __truediv__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_div(self, other)

    def __rtruediv__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_div(other, self)

    def __pow__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_pow(self, other)

    def __rpow__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_pow(other, self)

    def __neg__(self):
        return _s_neg(self)

    def __pos__(self):
        return self

    def __abs__(self):
        return _call("abs", self)

    @property
    def real(self):
        return real(self)

    @property
    def imag(self):
        return imag(self)


def _as_expr(v):
    """A number or Expr as an Expr (None if it isn't one)."""
    if isinstance(v, Expr):
        return v
    if isinstance(v, (int, float, complex)):
        v = Num(v)
    if not isinstance(v, Num):
        return None
    if v.is_real() and not v.is_integer():
        if v == Num.pi():
            return Expr("pi")
        if v == Num.e():
            return Expr("e")
    return Expr("c", v)


def _K(v):
    return Expr("c", Num(v))


def _is_c(a, v=None):
    """Is a a plain number (and equal to v, if v is given)?"""
    return a.op == "c" and (v is None or a.args[0] == v)


def _cv(a):
    return a.args[0]


def _is_negative(a):
    return a.op == "c" and _cv(a).is_real() and _cv(a) < 0


def _power_parts(a):
    """a as (base, exponent): x**3 is (x, 3), x is (x, 1)."""
    if a.op == "**" and _is_c(a.args[1]):
        return a.args[0], _cv(a.args[1])
    return a, Num(1)


# Building blocks that tidy up as they go.

def _s_neg(a):
    if _is_c(a):
        return _K(-_cv(a))
    if a.op == "neg":
        return a.args[0]
    if a.op == "-":
        return Expr("-", a.args[1], a.args[0])
    return Expr("neg", a)


def _s_add(a, b):
    if _is_c(a, 0):
        return b
    if _is_c(b, 0):
        return a
    if _is_c(a) and _is_c(b):
        return _K(_cv(a) + _cv(b))
    if b.op == "neg":
        return _s_sub(a, b.args[0])
    if _is_negative(b):
        return _s_sub(a, _K(-_cv(b)))
    if a.op == "neg":
        return _s_sub(b, a.args[0])
    if a.key == b.key:
        return _s_mul(_K(2), a)
    return Expr("+", a, b)


def _s_sub(a, b):
    if _is_c(b, 0):
        return a
    if _is_c(a, 0):
        return _s_neg(b)
    if _is_c(a) and _is_c(b):
        return _K(_cv(a) - _cv(b))
    if a.key == b.key:
        return _K(0)
    if b.op == "neg":
        return _s_add(a, b.args[0])
    if _is_negative(b):
        return _s_add(a, _K(-_cv(b)))
    return Expr("-", a, b)


def _s_mul(a, b):
    if _is_c(a, 0) or _is_c(b, 0):
        return _K(0)
    if _is_c(a, 1):
        return b
    if _is_c(b, 1):
        return a
    if _is_c(a) and _is_c(b):
        return _K(_cv(a) * _cv(b))
    if _is_c(b):                                   # numbers go first
        return _s_mul(b, a)
    if a.op == "neg":
        return _s_neg(_s_mul(a.args[0], b))
    if b.op == "neg":
        return _s_neg(_s_mul(a, b.args[0]))
    if _is_negative(a):
        return _s_neg(_s_mul(_K(-_cv(a)), b))
    if b.op == "*" and _is_c(b.args[0]):           # 2*(3*x) is 6*x
        return _s_mul(_s_mul(a, b.args[0]), b.args[1])
    if a.op == "*" and _is_c(a.args[0]) and not _is_c(a.args[1]):
        return _s_mul(a.args[0], _s_mul(a.args[1], b))
    if b.op == "/":                                # a*(b/c) is a*b/c
        return _s_div(_s_mul(a, b.args[0]), b.args[1])
    if a.op == "/" and not _is_c(a):
        return _s_div(_s_mul(a.args[0], b), a.args[1])
    (x, m), (y, n) = _power_parts(a), _power_parts(b)
    if x.key == y.key and not _is_c(x):            # x**m * x**n is x**(m+n)
        return _s_pow(x, _K(m + n))
    return Expr("*", a, b)


def _s_div(a, b):
    if _is_c(b, 0):
        raise ZeroDivisionError("division by zero")
    if _is_c(a, 0):
        return _K(0)
    if _is_c(b, 1):
        return a
    if _is_c(b, -1):
        return _s_neg(a)
    if a.key == b.key:
        return _K(1)
    if _is_c(a) and _is_c(b):
        q = _cv(a) / _cv(b)
        short = all(not part[0] or _digits(part[0]) < Num.precision - 5 for part in q._z)
        if short and q * _cv(b) == _cv(a):         # only if exact: keep 1/3
            return _K(q)
    if a.op == "neg":
        return _s_neg(_s_div(a.args[0], b))
    if b.op == "neg":
        return _s_neg(_s_div(a, b.args[0]))
    if _is_negative(b):
        return _s_neg(_s_div(a, _K(-_cv(b))))
    if a.op == "/":                                # (a/b)/c is a/(b*c)
        return _s_div(a.args[0], _s_mul(a.args[1], b))
    if b.op == "/":                                # a/(b/c) is a*c/b
        return _s_div(_s_mul(a, b.args[1]), b.args[0])
    (x, m), (y, n) = _power_parts(a), _power_parts(b)
    if x.key == y.key and not _is_c(x):            # x**m / x**n is x**(m-n)
        return _s_pow(x, _K(m - n))
    return Expr("/", a, b)


def _s_pow(a, b):
    if _is_c(b, 0) or _is_c(a, 1):
        return _K(1)
    if _is_c(b, 1):
        return a
    if _is_c(b, -1):
        return _s_div(_K(1), a)
    if _is_c(a) and _is_c(b) and _cv(b).is_integer() and 0 <= _cv(b) <= 64:
        return _K(_cv(a) ** _cv(b))
    if (a.op == "**" and _is_c(a.args[1]) and _is_c(b)
            and _cv(b).is_integer()):             # (x**m)**n is x**(m*n)
        return _s_pow(a.args[0], _K(_cv(a.args[1]) * _cv(b)))
    return Expr("**", a, b)


def _call(name, a):
    """name(a) as a formula, e.g. sin(x)."""
    if _is_c(a):                    # sin(0) is 0, but sin(2) stays sin(2)
        saved, _tracing[0] = _tracing[0], 0
        try:
            v = abs(_cv(a)) if name == "abs" else globals()[name](_cv(a))
            if v.is_integer() and _digits(v._re[0]) <= 30:
                return Expr("c", v)
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
        finally:
            _tracing[0] = saved
    if name == "ln" and a.op == "e":
        return _K(1)
    if name == "exp" and a.op == "f" and a.args[0] == "ln":
        return a.args[1]                           # exp(ln(x)) is x
    if name == "real" and a.op == "f" and a.args[0] == "conjugate":
        return _call("real", a.args[1])
    return Expr("f", name, a)


# ---- the derivative of a formula ----

def _diff(t, memo, k=0):
    """The derivative of formula t, with respect to variable number k."""
    if id(t) in memo:
        return memo[id(t)][1]
    op, args = t.op, t.args
    if op == "x":
        d = _K(1 if args[0] == k else 0)
    elif op in ("c", "pi", "e"):
        d = _K(0)
    elif op == "neg":
        d = _s_neg(_diff(args[0], memo, k))
    elif op == "f" and args[0] in ("real", "imag", "conjugate", "abs", "arg"):
        name, a = args
        da = _diff(a, memo, k)
        if name in ("real", "imag", "conjugate"):
            d = _call(name, da)
        elif name == "abs":            # slope along the real axis
            if _is_c(da) and _cv(da).is_real():
                d = _s_mul(da, _s_div(_call("real", a), t))
            else:
                d = _s_div(_call("real", _s_mul(_call("conjugate", a), da)), t)
        else:
            d = _s_div(_call("imag", _s_mul(_call("conjugate", a), da)),
                       _s_pow(_call("abs", a), _K(2)))
    elif op == "f" and args[0] == "Num":
        d = _K(0)
    elif op == "f":
        name, a = args
        d = _s_mul(_as_expr(_SLOPES[name](a, t)), _diff(a, memo, k))
    elif op == "root":
        a, n = args
        d = _s_mul(_s_div(t, _s_mul(_K(n), a)), _diff(a, memo, k))
    else:
        a, b = args
        da, db = _diff(a, memo, k), _diff(b, memo, k)
        if op == "+":
            d = _s_add(da, db)
        elif op == "-":
            d = _s_sub(da, db)
        elif op == "*":                            # product rule
            d = _s_add(_s_mul(da, b), _s_mul(a, db))
        elif op == "/":                            # quotient rule
            if _is_c(db, 0):
                d = _s_div(da, b)
            else:
                d = _s_div(_s_sub(_s_mul(da, b), _s_mul(a, db)),
                           _s_pow(b, _K(2)))
        elif _is_c(db, 0):                         # x**n
            d = _s_mul(_s_mul(b, _s_pow(a, _s_sub(b, _K(1)))), da)
        elif _is_c(da, 0):                         # n**x
            d = _s_mul(_s_mul(t, _call("ln", a)), db)
        else:                                      # f**g
            d = _s_mul(t, _s_add(_s_mul(db, _call("ln", a)),
                                 _s_div(_s_mul(b, da), a)))
    memo[id(t)] = (t, d)          # keep t alive so its id isn't reused
    return d


# ---- tidying a formula ----
#
# A formula is rewritten as a sum of terms, each term being
#     (fraction) * base1**power1 * base2**power2 * ...
# which makes it easy to combine like terms (x*y + 2*x*y is 3*x*y) and
# powers (x * x**2 is x**3). Then it's written back out, pulling out any
# factor every term shares: 2*exp(-t)*cos(t) - 2*exp(-t)*sin(t) becomes
# 2*exp(-t)*(cos(t) - sin(t)).

def _gcd(a, b):
    while b:
        a, b = b, a % b
    return abs(a)


def _fraction(n, d=1):
    """A coefficient n/d, kept exact and in lowest terms."""
    n, d = Num(n), Num(d)
    if not d:
        raise ZeroDivisionError("division by zero")
    if d < 0:
        n, d = -n, -d
    if n.is_real():
        shift = max(0, -n._re[1], -d._re[1])     # make both whole numbers
        if shift <= 50:
            n, d = n * 10 ** shift, d * 10 ** shift
            if n.is_integer() and d.is_integer():
                g = _gcd(int(n), int(d))
                if g > 1:
                    n, d = Num(int(n) // g), Num(int(d) // g)
    return n, d


def _f_mul(a, b):
    return _fraction(a[0] * b[0], a[1] * b[1])


def _f_add(a, b):
    return _fraction(a[0] * b[1] + b[0] * a[1], a[1] * b[1])


def _term_key(factors):
    return tuple(sorted((k, str(p)) for k, (b, p) in factors.items()))


def _single(coef, factors):
    """A sum holding just one term."""
    if not coef[0]:
        return {}
    return {_term_key(factors): (coef, factors)}


def _atom(base, power=1):
    return _single((Num(1), Num(1)), {repr(base.key): (base, Num(power))})


def _sum_add(s, t):
    out = dict(s)
    for k, (c, f) in t.items():
        if k in out:
            c = _f_add(out[k][0], c)
            if not c[0]:
                del out[k]
                continue
        out[k] = (c, f)
    return out


def _sum_scale(s, coef):
    return {k: (_f_mul(c, coef), f) for k, (c, f) in s.items()}


def _sum_mul(s, t, expand=False):
    if not expand and len(s) > 1 and len(t) > 1:  # keep (a+b)*(c+d) as is
        s, t = _atomize(s), _atomize(t)
    for big, small in ((s, t), (t, s)):          # (a+b) * (a+b)**2 is (a+b)**3
        if not expand and len(big) > 1 and len(small) == 1:
            key = repr(_build(big).key)
            if key in next(iter(small.values()))[1]:
                s, t = small, _atomize(big)
    out = {}
    for c1, f1 in s.values():
        for c2, f2 in t.values():
            f = dict(f1)
            for k, (b, p) in f2.items():
                p = f[k][1] + p if k in f else p
                if p:
                    f[k] = (b, p)
                else:
                    del f[k]
            out = _sum_add(out, _single(_f_mul(c1, c2), f))
    return out


def _constant_of(s):
    """The value of s if it's a plain number, else None."""
    if not s:
        return Num(0)
    if len(s) == 1:
        (c, f), = s.values()
        if not f:
            return c[0] / c[1]
    return None


def _terms(t, memo):
    """Formula t as a sum of terms (see above)."""
    if id(t) in memo:
        return memo[id(t)][1]
    op, args = t.op, t.args
    if op in ("x", "pi", "e"):
        s = _atom(t)
    elif op == "c":
        s = _single(_fraction(args[0]), {})
    elif op == "f" and args[0] == "sqrt":       # sqrt(y) is y**0.5
        inner = _terms(args[1], memo)
        n = _constant_of(inner)
        if n is not None:
            r = _call("sqrt", _K(n))
            s = _single(_fraction(r.args[0]), {}) if r.op == "c" else _atom(r)
        else:
            s = _power(inner, Num("0.5"))
    elif op == "f":
        inner = _simplify(args[1])
        r = _call(args[0], inner)
        s = _single(_fraction(r.args[0]), {}) if r.op == "c" else _atom(r)
    elif op == "root":
        s = _atom(Expr("root", _simplify(args[0]), args[1]))
    elif op == "neg":
        s = _sum_scale(_terms(args[0], memo), (Num(-1), Num(1)))
    else:
        a, b = _terms(args[0], memo), _terms(args[1], memo)
        if op == "+":
            s = _sum_add(a, b)
        elif op == "-":
            s = _sum_add(a, _sum_scale(b, (Num(-1), Num(1))))
        elif op == "*":
            s = _sum_mul(a, b)
        elif op == "/":
            s = _sum_mul(a, _power(b, Num(-1)))
        else:
            n = _constant_of(b)
            s = _power(a, n) if n is not None and n.is_real() else \
                _atom(Expr("**", _build(a), _build(b)))
    memo[id(t)] = (t, s)
    return s


def _power(s, n):
    """s ** n for a real number n."""
    if len(s) > 1:
        s = _pythagoras(dict(s))
    if not n:
        return _single((Num(1), Num(1)), {})
    if n == 1:
        return s
    if not s:
        if n < 0:
            raise ZeroDivisionError("division by zero")
        return {}
    if len(s) == 1 and n.is_integer():           # (2*x**3)**2 is 4*x**6
        (c, f), = s.values()
        if c[0].is_real() or n > 0:
            k = int(n)
            coef = _fraction(c[0] ** abs(k), c[1] ** abs(k))
            if k < 0:
                coef = _fraction(coef[1], coef[0])
            return _single(coef, {key: (b, p * n) for key, (b, p) in f.items()})
    if len(s) == 1:
        (c, f), = s.values()
        if c == (Num(1), Num(1)) and len(f) == 1:  # x**a ** b
            (key, (b, p)), = f.items()
            if p == 1:
                return _single(c, {key: (b, n)})
    whole = _atomize(s)
    (c, f), = whole.values()
    if n.is_integer() and (c[0].is_real() or n > 0):
        return _power(whole, n)
    return _atom(_build_plain(s), n)


def _simplify(t):
    return _build(_terms(t, {}))


def _sorted_terms(s):
    def x_power(term):
        for b, p in term[1].values():
            if b.op == "x" and p.is_real():
                return p
        return Num(0)
    return sorted(s.values(), key=lambda term: -x_power(term))  # x**2 before x


def _pythagoras(s):
    """Use sin(u)**2 + cos(u)**2 = 1: a*sin(u)**2*R + a*cos(u)**2*R is a*R."""
    changed = True
    while changed:
        changed = False
        for key, (c, f) in list(s.items()):
            for k, (b, p) in f.items():
                if not (b.op == "f" and b.args[0] == "sin" and p == 2):
                    continue
                partner = Expr("f", "cos", b.args[1])
                pk = repr(partner.key)
                rest = {kk: v for kk, v in f.items() if kk != k}
                other = dict(rest)
                other[pk] = (partner, Num(2))
                ok = _term_key(other)
                if ok in s and s[ok][0] == c:
                    del s[key], s[ok]
                    s = _sum_add(s, _single(c, rest))
                    changed = True
                    break
            if changed:
                break
    return s


def _build(s):
    """Write a sum of terms back out as a formula."""
    s = _pythagoras(dict(s))
    if len(s) == 1:
        return _build_term(*next(iter(s.values())))
    pulled = _factor_out(s)
    return _build_term(*pulled) if pulled else _build_plain(s)


def _build_plain(s):
    """Write a sum out term by term, without pulling anything out."""
    s = _pythagoras(dict(s))
    if not s:
        return _K(0)
    return _build_sum([_build_term(c, f) for c, f in _sorted_terms(s)])


def _atomize(s):
    """s as a single term: 2*x + 2 becomes 2 * (x + 1)."""
    if len(s) <= 1:
        return s
    s = _pythagoras(dict(s))
    if len(s) <= 1:
        return s
    pulled = _factor_out(s, numbers_alone=True)
    return _single(*pulled) if pulled else _atom(_build_plain(s))


def _merge(factors, key, base, power):
    p = factors[key][1] + power if key in factors else power
    if p:
        factors[key] = (base, p)
    else:
        factors.pop(key, None)


def _factor_out(s, numbers_alone=False):
    """(coefficient, factors) for s with what every term shares pulled out,
    the rest left as one factor in brackets. None if nothing is shared."""
    terms = _sorted_terms(s)
    if len(terms) < 2:
        return None
    common = {}
    for k, (b, p) in terms[0][1].items():
        powers = [f[k][1] for c, f in terms if k in f]
        if len(powers) == len(terms) and all(q.is_real() for q in powers):
            if all(q > 0 for q in powers) and b.op != "x":
                common[k] = (b, min(powers))
            elif all(q < 0 for q in powers):     # common denominator
                common[k] = (b, min(powers))
    coefs = [c for c, f in terms]
    g, d = Num(1), Num(1)
    if all(n.is_integer() and n.is_real() and dd.is_integer() for n, dd in coefs):
        g = Num(0)
        for n, dd in coefs:
            g = Num(_gcd(int(g), int(n)))
        if all(dd == coefs[0][1] for n, dd in coefs):
            d = coefs[0][1]
    if not common and not numbers_alone:   # a number only along with something else
        g = Num(1)
    if all(n.is_real() and n < 0 for n, dd in coefs):
        g = -g                           # -a - b is -(a + b)
    if not common and d == 1 and g == 1:
        return None
    inner = {}
    for c, f in terms:
        f = dict(f)
        spread = []
        for k, (b, p) in common.items():
            q = f[k][1] - p
            if b.op in "+-" and q.is_integer() and 0 < q <= 3:
                spread.append((b, int(q)))       # multiply this one out
                del f[k]
            elif q:
                f[k] = (b, q)
            else:
                del f[k]
        for k, (b, p) in list(f.items()):  # multiply out brackets left inside
            if b.op in "+-" and p.is_integer() and 0 < p <= 3:
                spread.append((b, int(p)))
                del f[k]
        term = _single(_f_mul(c, (d, g)), f)
        for b, q in spread:
            for _ in range(q):
                term = _sum_mul(term, _terms(b, {}), expand=True)
        inner = _sum_add(inner, term)
    factors = dict(common)
    for k, (b, p) in common.items():   # cancel: (x**2 - 1)/(x - 1)**3 is 1/(x - 1)**2
        while p < 0:
            smaller = _poly_divide(inner, _terms(b, {}))
            if smaller is None:
                break
            inner, p = smaller, p + 1
        if p:
            factors[k] = (b, p)
        else:
            del factors[k]
    coef = _fraction(g, d)
    leading = _sorted_terms(inner)[0][0][0] if inner else Num(1)
    if coef[0].is_real() and coef[0] < 0 and leading.is_real() and leading < 0:
        coef = (-coef[0], coef[1])     # -2*(3*x - x**3) is 2*(x**3 - 3*x)
        inner = _sum_scale(inner, (Num(-1), Num(1)))
    if len(inner) > 1:                 # what's left may share something too
        inner = _atomize(inner)
    for c, f in inner.values():
        coef = _f_mul(coef, c)
        for k, (b, p) in f.items():
            _merge(factors, k, b, p)
    return coef, factors


def _poly(s):
    """A sum as (variable, {power: coefficient}), or None if it isn't a
    polynomial in one variable."""
    out, var = {}, None
    for c, f in s.values():
        if not c[0].is_real() or len(f) > 1:
            return None
        power = 0
        if f:
            (b, p), = f.values()
            if b.op != "x" or not p.is_integer() or p < 0:
                return None
            if var is not None and b.args[0] != var:
                return None
            var, power = b.args[0], int(p)
        out[power] = c
    return var, out


def _poly_divide(top, bottom):
    """top / bottom if it divides exactly (both polynomials in x), else None."""
    a, b = _poly(top), _poly(bottom)
    if not a or not b or a[0] is None or (b[0] is not None and a[0] != b[0]):
        return None
    var, a, b = a[0], a[1], b[1]
    if not a or not b or max(b) == 0 or max(a) < max(b):
        return None
    lead = max(b)
    quotient = {}
    while a and max(a) >= lead:
        k = max(a) - lead
        q = _f_mul(a[max(a)], (b[lead][1], b[lead][0]))
        quotient[k] = q
        for j, c in b.items():
            v = _f_add(a.get(j + k, (Num(0), Num(1))), _f_mul((-q[0], q[1]), c))
            if v[0]:
                a[j + k] = v
            else:
                a.pop(j + k, None)
    if a:
        return None
    out = {}
    x = Expr("x", var)
    for k, c in quotient.items():
        out = _sum_add(out, _single(c, {repr(x.key): (x, Num(k))} if k else {}))
    return out


def _build_sum(parts):
    # start with a term that isn't negative, if there is one
    for i, p in enumerate(parts):
        if p.op != "neg":
            parts.insert(0, parts.pop(i))
            break
    out = parts[0]
    for p in parts[1:]:
        out = Expr("-", out, p.args[0]) if p.op == "neg" else Expr("+", out, p)
    return out


def _product(items):
    out = None
    for x in items:
        out = x if out is None else Expr("*", out, x)
    return out


def _build_term(coef, factors):
    n, d = coef
    # x first, then other factors, then sums in brackets
    def place(bp):
        op = bp[0].op
        if op == "x":
            return 1, bp[0].args[0]      # x before y before z
        return (0 if op in ("pi", "e") else 3 if op in "+-" else 2), 0
    order = sorted(factors.values(), key=place)
    top, bottom = [], []
    def show(b, p):                     # b**p, with y**0.5 written sqrt(y)
        whole, half = p, False
        if p.is_real() and not p.is_integer() and (p * 2).is_integer():
            whole, half = p - Num("0.5"), True
        parts = [] if not whole else [b if whole == 1 else Expr("**", b, Expr("c", whole))]
        return parts + ([Expr("f", "sqrt", b)] if half else [])

    for b, p in order:
        if p.is_real() and p < 0:
            bottom.extend(show(b, -p))
        else:
            top.extend(show(b, p))
    # 21/2 shows as 10.5, but 1/2 * x shows as x/2
    if d != 1 and (abs(n) != 1 or d == 10 ** (_digits(int(d)) - 1)):
        dd = int(d) if d.is_integer() else 0
        while dd and dd % 2 == 0:
            dd //= 2
        while dd and dd % 5 == 0:
            dd //= 5
        if dd == 1:                       # it's a terminating decimal
            n, d = n / d, Num(1)
    negative = n.real < 0 or (not n.real and n.imag < 0)
    if negative:
        n = -n
    if not top and not bottom and d != 1:
        # a bare fraction: written Num(2)/49 so Python reads it back exactly
        top.insert(0, Expr("f", "Num", Expr("c", n)))
    elif n != 1 or not top:
        top.insert(0, Expr("c", n))
    if d != 1:
        bottom.insert(0, Expr("c", d))
    out = _product(top)
    if bottom:
        out = Expr("/", out, _product(bottom))
    return Expr("neg", out) if negative else out


# ---- turning formulas back into numbers, and into text ----

def _evaluate(t, x, memo):
    """The value of formula t, where x is the list of variable values."""
    if id(t) in memo:
        return memo[id(t)][1]
    op, args = t.op, t.args
    if op == "x":
        v = x[args[0]]
    elif op == "c":
        v = args[0]
    elif op == "pi":
        v = Num.pi()
    elif op == "e":
        v = Num.e()
    elif op == "neg":
        v = -_evaluate(args[0], x, memo)
    elif op == "f":
        a = _evaluate(args[1], x, memo)
        v = abs(a) if args[0] == "abs" else globals()[args[0]](a)
    elif op == "root":
        v = root(_evaluate(args[0], x, memo), args[1])
    else:
        a, b = _evaluate(args[0], x, memo), _evaluate(args[1], x, memo)
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            v = a / b
        else:
            v = a ** b
    memo[id(t)] = (t, v)
    return v


def _number_text(v):
    """(text, precedence) for a number, written so Python can read it back."""
    if not v.is_real():
        if v.real:
            return f"Num('{v}')", 5
        im = v.imag
        if im == 1:
            return "I", 5
        if im == -1:
            return "-I", 3
        return _number_text(im)[0] + "*I", 2
    if v.is_integer() and _digits(v._re[0]) + v._re[1] <= 40:
        text = _int_to_str(int(v))
    elif _digits(v._re[0]) <= 15:      # Python reads it back exactly
        text = str(v)
    else:
        text = f"Num('{v}')"
    return text, 3 if text.startswith("-") else 5


def _text(t, var):
    """(text, precedence): 1 for + -, 2 for * /, 3 for unary -, 4 for **.
    var is the list of variable names."""
    op, args = t.op, t.args
    if op == "x":
        return var[args[0]], 5
    if op == "c":
        return _number_text(args[0])
    if op in ("pi", "e"):
        return op + "()", 5
    if op == "f":
        return f"{args[0]}({_text(args[1], var)[0]})", 5
    if op == "root":
        return f"root({_text(args[0], var)[0]}, {args[1]})", 5

    def wrap(part, need):
        s, level = _text(part, var)
        return s if level >= need else f"({s})"

    if op == "neg":
        return "-" + wrap(args[0], 2), 3
    a, b = args
    if op == "+":
        return f"{wrap(a, 1)} + {wrap(b, 1)}", 1
    if op == "-":
        return f"{wrap(a, 1)} - {wrap(b, 2)}", 1
    if op == "*":
        return f"{wrap(a, 2)}*{wrap(b, 2)}", 2
    if op == "/":
        return f"{wrap(a, 2)}/{wrap(b, 3)}", 2
    return f"{wrap(a, 5)}**{wrap(b, 3)}", 4


_NAMES = {"pi", "e", "I", "Num", "derivative", "formula", "root", "log", "abs",
          "partial", "integral", "find_root", "contour_integral", "circle",
          "arc", "line", "curve", "Vector", "dot", "cross", "gradient",
          "divergence", "curl", "line_integral", "laplacian",
          "directional_derivative", "Matrix", "det", "solve", "inverse",
          "jacobian", "polyroots", "solve_ode", "solve_bvp", "solve_pde"}


_NAMES_IN_ORDER = ["x", "y", "z", "w", "u", "v", "s", "t"] + \
    [f"x{i}" for i in range(1, 100)]


def _var_names(f):
    """The names of f's variables, for printing: ['x', 'y'] for lambda x, y: ..."""
    code = getattr(f, "__code__", None)
    if getattr(f, "_names", None) is not None:
        return list(f._names)            # parts of vector fields
    if isinstance(f, _Formula):
        return list(f.vars)
    if code is None or globals().get(getattr(f, "__name__", None)) is f:
        return ["x"]                     # sin, cos, ... from this file
    names = list(code.co_varnames[:code.co_argcount])
    if not names:
        raise TypeError("the function needs at least one variable")
    spare = (n for n in _NAMES_IN_ORDER if n not in names)
    return [next(spare) if n in _NAMES or n in _SLOPES else n for n in names]


def _trace(f):
    """f written out as a formula tree, or None if that can't be done."""
    if isinstance(f, _Formula):
        return f.tree, f.vars
    var = _var_names(f)
    _tracing[0] += 1
    try:
        tree = _as_expr(f(*[Expr("x", k) for k in range(len(var))]))
        if tree is None:
            raise TypeError("the function must return a number")
        return tree, var
    except _CantWrite:
        _trace.why = "it uses an if statement or a comparison on its variables"
    except Exception as problem:
        _trace.why = f"writing it out gave {type(problem).__name__}: {problem}"
    finally:
        _tracing[0] -= 1
    return None, var


class _Formula:
    """A function that is also a formula: call it, or print it."""

    def __init__(self, tree, var=("x",)):
        self.tree, self.vars = tree, list(var)

    def __call__(self, *x):
        if len(x) != len(self.vars):
            raise TypeError(f"this function takes {len(self.vars)} "
                            f"number{'s' if len(self.vars) > 1 else ''}, "
                            f"not {len(x)}")
        x = [v if isinstance(v, (_Dual, Expr)) else Num(v) for v in x]
        v = _evaluate(self.tree, x, {})
        return v if isinstance(v, (Num, _Dual, Expr)) else Num(v)

    @property
    def text(self):
        """Just the formula, without 'lambda x:'."""
        return _text(self.tree, self.vars)[0]

    def __repr__(self):
        return f"lambda {', '.join(self.vars)}: {self.text}"

    __str__ = __repr__


# ---------------------------------------------------------------------------
# Definite integrals
#
# integral(lower, upper, f, n, precision) works the integral out numerically
# to the number of digits you ask for. It uses Gauss-Legendre quadrature:
# f is sampled at specially chosen points and the samples are added up with
# weights. Using more points gives more digits, so the number of points is
# raised until two answers in a row agree to the precision asked for.
# For functions that are hard on Gauss-Legendre (like sqrt(x) near 0), it
# switches to tanh-sinh quadrature, which crowds its points near the ends.
# ---------------------------------------------------------------------------

_gauss_cache = {}


def _gauss_nodes(m, digits):
    """Points and weights for m-point Gauss-Legendre on -1..1.

    Returns pairs (t, w) with t >= 0; each t > 0 also stands for -t.
    Worked out in whole-number arithmetic: v stands for v / 10**w.
    """
    key = (m, digits)
    if key in _gauss_cache:
        return _gauss_cache[key]
    w = digits + 10 + _digits(m)
    one = 10 ** w

    def legendre(x):
        """P_m(x) and its slope P_m'(x)."""
        before, now = one, x
        for k in range(1, m):
            before, now = now, ((2 * k + 1) * x * now // one - k * before) // (k + 1)
        slope = m * (x * now // one - before) * one // (x * x // one - one)
        return now, slope

    pairs = []
    for i in range(1, m // 2 + 1):
        # start near the i-th root, then polish with Newton's method
        angle = _div(_mul((_constant("pi", 30), -30), (4 * i - 1, 0)),
                     (4 * m + 2, 0), 25)
        x = _fix(_sin_cos(angle, 25)[1], w)
        for _ in range(200):
            p, slope = legendre(x)
            step = p * one // slope
            x -= step
            if abs(step) <= 2:
                break
        p, slope = legendre(x)
        weight = 2 * one ** 4 // ((one - x * x // one) * slope * slope // one) // one
        pairs.append((x, weight))
    if m % 2:                           # odd m also has a point at 0
        p, slope = legendre(0)
        pairs.append((0, 2 * one ** 3 // (slope * slope)))
    result = [(Num._make((_norm(x, -w), ZERO)), Num._make((_norm(v, -w), ZERO)))
              for x, v in pairs]
    _gauss_cache[key] = result
    return result


def _gauss(g, a, b, m, digits):
    """Gauss-Legendre with m points: (estimate, estimate of the integral of |g|)."""
    half, mid = (b - a) / 2, (a + b) / 2
    total, size = Num(0), Num(0)
    for t, w in _gauss_nodes(m, digits):
        values = [g(mid)] if not t else [g(mid + half * t), g(mid - half * t)]
        for v in values:
            v = Num(v)
            total += w * v
            size += w * abs(v)
    return half * total, abs(half) * size


def _tanh_sinh(g, a, b, digits, tolerance):
    """Tanh-sinh quadrature, for functions that are steep near the ends."""
    half, mid = (b - a) / 2, (a + b) / 2
    quarter_turn = Num.pi() / 2
    tiny = Num(10) ** -(digits + 5)
    h, total, size, previous = Num(1), Num(0), Num(0), None
    for level in range(14):
        k = 0 if level == 0 else 1
        while True:
            t = k * h
            if not t:
                v = Num(g(mid))
                total += quarter_turn * v
                size += quarter_turn * abs(v)
            else:
                u = exp(t)
                v2 = exp(quarter_turn * (u - 1 / u)) # e**(pi*sinh(t))
                gap = 2 / (v2 + 1)               # distance from the end, over 1
                weight = quarter_turn * (u + 1 / u) / 2 * 4 * v2 / (v2 + 1) ** 2
                if weight < tiny or gap < tiny:
                    break
                for x in (b - half * gap, a + half * gap):
                    v = Num(g(x))
                    total += weight * v
                    size += weight * abs(v)
            k += 1 if level == 0 else 2
        estimate = half * total * h
        if previous is not None and abs(estimate - previous) <= tolerance(abs(half) * size * h):
            return estimate, abs(half) * size * h
        previous = estimate
        h /= 2
    return None


def _integrate_1d(g, a, b, digits):
    """Integral of g from a to b to about `digits` digits.

    Returns (value, size) where size is about the integral of |g|, which
    says how small an answer of "0" really is.
    """
    if a == b:
        return Num(0), Num(0)

    def tolerance(size):
        return size * Num(10) ** -digits

    previous = previous_gap = previous_size = None
    m = max(4, digits // 4)
    while m <= 4 * digits + 60:
        estimate, size = _gauss(g, a, b, m, digits + 5)
        if previous is not None:
            gap = abs(estimate - previous)
            # the integral of |g| has to settle too: if it keeps growing, g
            # blows up somewhere and the answer can't be trusted
            settled = abs(size - previous_size) <= size / 100
            if settled and gap <= tolerance(size) and (
                    previous_gap is None or gap < previous_gap or not gap):
                return estimate, size
            previous_gap = gap
        previous, previous_size = estimate, size
        m = m * 3 // 2
    result = _tanh_sinh(g, a, b, digits + 5, tolerance)
    if result is None:
        raise _NoConvergence
    return result


class _NoConvergence(Exception):
    pass


def integral(lower, upper, f, n=1, precision=15):
    """A definite integral, worked out to `precision` correct digits.

    Single integral, the integral of f(x) from lower to upper:

        integral(0, pi(), sin)                         # 2
        integral(0, 1, lambda x: exp(-x**2), precision=40)

    Multiple integrals: n says how many. f takes n variables, outermost
    first. lower and upper are either one number used for every variable,
    or a list with one limit per variable, outermost first. An inner
    limit can be a function of the variables outside it:

        integral(0, 1, lambda x, y: x * y, n=2)         # box: 1/4
        # the integral for x from 0 to 1, y from 0 to x, of x*y:
        integral([0, 0], [1, lambda x: x], lambda x, y: x * y, n=2)   # 1/8

    The answer is rounded to `precision` significant digits. Digits that are
    tiny next to the size of f are dropped, so an integral that comes out to
    0 shows as 0 rather than as rounding noise. Each extra digit and each
    extra integral makes it take longer.
    """
    if not callable(f):
        raise TypeError("f must be a function, like integral(0, 1, sin)")
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a whole number, 1 or more")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")

    def limits(given, name):
        if isinstance(given, (list, tuple)):
            if len(given) != n:
                raise ValueError(f"{name} has {len(given)} limits, "
                                 f"but there are {n} integrals")
            return list(given)
        return [given] * n

    if n == 1:
        try:
            middle = (Num(lower) + Num(upper)) / 2
        except (TypeError, ValueError):
            middle = None
        vector = _vector_function_of(f, middle)
        if vector is not None:             # a vector function: part by part
            return vector.integral(lower, upper, precision)
    lows, highs = limits(lower, "lower"), limits(upper, "upper")
    for name, first in (("lower", lows[0]), ("upper", highs[0])):
        if callable(first) and not isinstance(first, Num):
            raise ValueError(f"the outermost {name} limit must be a number")

    def limit(given, outside):
        value = given(*outside) if callable(given) else given
        return Num(value)

    def inside(level, outside):
        """The integrals from `level` inward, with the outer variables fixed."""
        if level == n:
            return f(*outside)
        digits = precision + 3 * (level + 1)      # inner ones need more digits
        a, b = limit(lows[level], outside), limit(highs[level], outside)
        value, size = _integrate_1d(lambda x: inside(level + 1, outside + [x]),
                                    a, b, digits)
        return value if level else (value, size)

    wanted_before = _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, precision + 3 * n + 5)   # digits asked of solutions inside
    old = Num.precision
    Num.precision = precision + 3 * n + 10            # extra digits while working
    try:
        value, size = inside(0, [])
    except (_NoConvergence, ZeroDivisionError):
        raise ArithmeticError(
            f"couldn't get the integral to {precision} digits: the function may "
            f"jump, have a sharp corner, or blow up between the limits. If it "
            f"jumps or has a corner, split the integral at that point.") from None
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return _round_to(value, size, precision)


def _round_to(value, size, digits):
    """value to `digits` significant digits, dropping anything below
    size * 10**-digits (that part is just rounding noise)."""
    if not size:
        return Num(0)
    floor = _top(size._re) - digits                 # smallest digit that counts
    parts = []
    for x in value._z:
        if not x[0] or _top(x) < floor:
            parts.append(ZERO)
        else:
            parts.append(_round(x, min(digits, _top(x) - floor + 1)))
    return Num._make(tuple(parts))


# ---------------------------------------------------------------------------
# Root finding
#
# find_root(f, start) finds x with f(x) = 0. It uses Newton's method with
# the exact derivative (from derivative() above), in the form
#     x  ->  x - f*f' / (f'**2 - f*f'')
# which is just as fast on repeated roots like (x - 1)**2, where ordinary
# Newton slows to a crawl. To make sure every digit is right, the root is
# found again with more working digits, until two answers agree.
# ---------------------------------------------------------------------------

class _NoRoot(Exception):
    pass


def _polish(f, d1, d2, x, wp, scale=None):
    """Run the iteration from x with wp working digits until it settles."""
    Num.precision = wp
    small = Num(10) ** -(wp - 5)
    x = Num(x)
    fx = Num(f(x))
    noise = max(abs(fx), scale or 0) * Num(10) ** -(wp // 2)   # f this small is just rounding
    previous_step = None
    for _ in range(200):
        if not fx:
            return x
        a, b = Num(d1(x)), Num(d2(x))
        if not a:
            if abs(fx) <= noise:
                return x
            raise _NoRoot("the slope is 0 there, so it can't tell which way to go")
        bottom = a * a - fx * b
        step = fx * a / bottom if bottom else fx / a
        # take smaller steps if a full one makes things worse
        for _ in range(40):
            new = x - step
            try:
                f_new = Num(f(new))
            except (ZeroDivisionError, ValueError, OverflowError):
                step /= 2                # f can't be worked out there
                continue
            if abs(f_new) <= abs(fx) or abs(step) <= small * abs(x):
                break
            step /= 2
        else:
            if abs(fx) <= noise:
                return x                 # already at the rounding-noise level
            raise _NoRoot("it didn't settle on a root from this starting point")
        x, fx = new, f_new
        size = abs(step)
        if size <= small * abs(x):
            return x
        if previous_step is not None and size >= previous_step and \
                size <= Num(10) ** -(wp // 3) * abs(x):
            return x                     # stuck at the rounding-noise level
        previous_step = size
    raise _NoRoot("it didn't settle on a root from this starting point")


def _bracket(f, a, b, wp):
    """Narrow a sign change in a..b down until Newton's method can finish."""
    Num.precision = wp
    fa, fb = Num(f(a)), Num(f(b))
    if not (fa.is_real() and fb.is_real()):
        raise ValueError("with an interval, f must give real values at its ends")
    if not fa:
        return a, True
    if not fb:
        return b, True
    if (fa > 0) == (fb > 0):
        raise ValueError(f"f has the same sign at both ends ({fa} and {fb}), "
                         f"so the interval isn't sure to contain a root")
    slope = _derivative_once(f)
    x = (a + b) / 2
    width = abs(b - a)
    biggest = max(abs(fa), abs(fb))
    for _ in range(300):
        fx = Num(f(x))
        if not fx:
            return x, True
        if (fx > 0) == (fa > 0):
            a, fa = x, fx
        else:
            b, fb = x, fx
        if abs(b - a) <= width * Num(10) ** -12:
            mid = (a + b) / 2
            if abs(Num(f(mid))) > biggest:
                raise ValueError("f changes sign inside the interval by blowing "
                                 "up (like tan at pi/2), not by crossing 0")
            return mid, False
        s = Num(slope(x))
        guess = x - fx / s if s else None
        lo, hi = (a, b) if a < b else (b, a)
        # use Newton's step if it lands inside the interval, else halve it
        x = guess if guess is not None and guess.is_real() and lo < guess < hi \
            else (a + b) / 2
    return (a + b) / 2, False


def find_root(f, start, precision=None, _scale=None):
    """Find x where f(x) = 0, to `precision` correct digits.

        find_root(lambda x: x**2 - 2, 1)            # sqrt(2)
        find_root(cos, 1)                           # pi/2
        find_root(lambda x: x**2 + 1, 1 + I)        # i (complex guess)
        find_root(lambda x: x**3 - x - 1, (1, 2))   # a root between 1 and 2

    start is either a starting guess, or an interval (a, b) where f changes
    sign. With an interval, a root inside it is guaranteed. With a guess, it
    finds the root that the guess leads to, usually the nearest one. To find
    a complex root, give a complex guess.

    precision is the number of significant digits (Num.precision if left
    out). Every digit returned has been checked by finding the root again
    with more working digits.
    """
    if not callable(f):
        raise TypeError("f must be a function, like find_root(cos, 1)")
    p = Num.precision if precision is None else precision
    if not isinstance(p, int) or p < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    d1 = _derivative_once(f)
    d2 = _derivative_once(d1)
    wanted_before = _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, p + 5)   # digits asked of solutions inside
    old = Num.precision
    wp = p + 15
    try:
        Num.precision = wp
        try:
            start_size = abs(Num(f(Num(start if not isinstance(start, (list, tuple))
                                       else start[0]))))
        except (ZeroDivisionError, ValueError, OverflowError):
            start_size = Num(1)
        if isinstance(start, (list, tuple)):
            if len(start) != 2:
                raise ValueError("an interval needs two ends, like (1, 2)")
            a, b = Num(start[0]), Num(start[1])
            if not (a.is_real() and b.is_real()):
                raise ValueError("the ends of an interval must be real")
            x, exact = _bracket(f, a, b, wp)
            if exact:
                return _round_to(x, abs(x), p)
            lo, hi = (a, b) if a < b else (b, a)
        else:
            x, lo = Num(start), None
        try:
            x = _polish(f, d1, d2, x, wp, _scale)
            while True:
                wp = 2 * wp
                if wp > 40 * p + 400:
                    raise _NoRoot("its digits won't settle: the root may be "
                                  "very sensitive to rounding")
                better = _polish(f, d1, d2, x, wp, _scale)
                gap = abs(better - x)
                size = abs(better)
                x = better
                if gap <= size * Num(10) ** -(p + 2) or (not size and not gap):
                    break
        except (_NoRoot, ZeroDivisionError) as problem:
            if isinstance(problem, ZeroDivisionError):
                problem = "f couldn't be worked out along the way"
            raise ArithmeticError(f"couldn't find a root: {problem}. Try a "
                                  f"different starting point (a complex one "
                                  f"if the roots aren't real).") from None
        if lo is not None and not (lo <= x.real <= hi):
            raise ArithmeticError("the root it found is outside the interval")
        # last check: f really is (nearly) 0 there
        if abs(Num(f(x))) > max(start_size, Num(1), _scale or 0) * Num(10) ** -p:
            raise ArithmeticError("couldn't find a root: it settled where f "
                                  "isn't 0. Try a different starting point "
                                  "(a complex one if the roots aren't real).")
        if x and abs(x) <= Num(10) ** -(wp // 2):
            try:
                if not f(Num(0)):
                    x = Num(0)           # the root is 0 itself
            except (ValueError, ZeroDivisionError):
                pass
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return _round_to(x, abs(x), p)


# ---------------------------------------------------------------------------
# Contour integrals
#
# A path is a list of pieces, each a curve z(t) for t from t0 to t1. The
# contour integral of f along it is the sum over the pieces of the ordinary
# integral of f(z(t)) * z'(t) dt, where z'(t) is worked out exactly with
# derivative(). Pieces join with +, and -path goes the other way.
# ---------------------------------------------------------------------------

class Path:
    """A path in the complex plane, for contour_integral().

    Make one with circle, arc, line or curve, or give a list of points.
    """

    def __init__(self, pieces, label):
        self.pieces, self.label = pieces, label

    def __add__(self, other):
        other = _as_path(other)
        return Path(self.pieces + other.pieces, f"{self.label} + {other.label}")

    def __radd__(self, other):
        return _as_path(other) + self

    def __neg__(self):
        return Path([(z, t1, t0) for z, t0, t1 in reversed(self.pieces)],
                    f"-({self.label})")

    def __sub__(self, other):
        return self + -_as_path(other)

    def __repr__(self):
        return f"<path: {self.label}>"


def curve(z, t0, t1):
    """The curve z(t) for t from t0 to t1, e.g. an ellipse:
    curve(lambda t: 2*cos(t) + I*sin(t), 0, 2*pi())."""
    if not callable(z):
        raise TypeError("curve needs a function of t, like curve(lambda t: ..., 0, 1)")
    return Path([(z, Num(t0), Num(t1))], "curve")


def line(a, b):
    """The straight line from a to b."""
    a, b = Num(a), Num(b)
    return Path([(lambda t: a + (b - a) * t, Num(0), Num(1))], f"line {a} to {b}")


def circle(center, radius):
    """The circle around center, once counterclockwise (use -circle(...)
    for clockwise)."""
    c, r = Num(center), Num(radius)
    if not (r.is_real() and r > 0):
        raise ValueError("radius must be a positive real number")
    return Path([(lambda t: c + r * exp(I * t), Num(0), 2 * Num.pi())],
                f"circle around {c}, radius {r}")


def arc(center, radius, start, end):
    """Part of a circle, from angle start to angle end (in radians).
    Counterclockwise if end > start."""
    c, r = Num(center), Num(radius)
    if not (r.is_real() and r > 0):
        raise ValueError("radius must be a positive real number")
    return Path([(lambda t: c + r * exp(I * t), Num(start), Num(end))],
                f"arc around {c}, radius {r}")


def _as_path(p):
    if isinstance(p, Path):
        return p
    if isinstance(p, (list, tuple)):
        points = [Num(z) for z in p]
        if len(points) < 2:
            raise ValueError("a path of points needs at least two points")
        out = line(points[0], points[1])
        for a, b in zip(points[1:], points[2:]):
            out = out + line(a, b)
        out.label = "points " + ", ".join(str(z) for z in points)
        return out
    raise TypeError("the path must be a circle, arc, line, curve, or a list of points")


def contour_integral(f, path, precision=15):
    """The integral of f(z) dz along a path in the complex plane.

        contour_integral(lambda z: 1/z, circle(0, 1))          # 2*pi*i
        contour_integral(lambda z: 1/(z**2 + 1), circle(I, 1)) # pi (residue at i)
        contour_integral(exp, line(0, I))                      # e**i - 1
        square = [1+I, -1+I, -1-I, 1-I, 1+I]                   # closed: repeat the start
        contour_integral(lambda z: 1/z, square)                # 2*pi*i

    The answer has `precision` correct digits. If f blows up on the path
    (a pole on the circle, say), or jumps across a branch cut of ln or
    sqrt, you get an error rather than a wrong number.
    """
    if not callable(f):
        raise TypeError("f must be a function, like contour_integral(exp, circle(0, 1))")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    path = _as_path(path)
    wanted_before = _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, precision + 5)   # digits asked of solutions inside
    old = Num.precision
    Num.precision = precision + 15
    try:
        total, size = Num(0), Num(0)
        for z, t0, t1 in path.pieces:
            slope = _derivative_once(z)       # exact dz/dt
            value, s = _integrate_1d(lambda t: f(z(t)) * slope(t), t0, t1,
                                     precision + 5)
            total, size = total + value, size + s
    except (_NoConvergence, ZeroDivisionError):
        raise ArithmeticError(
            f"couldn't get the contour integral to {precision} digits: f may "
            f"blow up on the path (a pole on it), or jump across a branch cut "
            f"(ln, sqrt, non-whole powers jump across the negative real axis). "
            f"Move the path off the pole, or split it where it jumps.") from None
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return _round_to(total, size, precision)


# ---------------------------------------------------------------------------
# Vectors
#
# Vector(1, 2, 3) is a vector of Nums. Put functions in instead, like
# Vector(cos, sin, lambda t: t), and you get a VectorFunction: a vector
# whose parts are functions of one variable. derivative() and integral()
# work on those part by part.
# ---------------------------------------------------------------------------

def _is_function(c):
    return callable(c) and not isinstance(c, (Num, Vector))


class Vector:
    """A vector of numbers: Vector(1, 2, 3) or Vector([1, 2, 3]).

        v, w = Vector(1, 2, 3), Vector(4, 5, 6)
        v + w, v - w, 2 * v, v / 2, -v
        dot(v, w)       or v.dot(w)       # 32
        cross(v, w)     or v.cross(w)     # Vector(-3, 6, -3), 3 or 7 parts
        abs(v)                            # length, sqrt(14)
        v.unit()                          # same direction, length 1
        v[0], len(v), list(v)

    With functions as parts, Vector(cos, sin, lambda t: t), you get a
    VectorFunction instead.
    """

    __slots__ = ("parts",)

    def __new__(cls, *parts):
        if len(parts) == 1 and isinstance(parts[0], (list, tuple)):
            parts = tuple(parts[0])
        if any(_is_function(c) and _arity(c) >= 2 for c in parts):
            return VectorField(*parts)       # functions of several variables
        if any(_is_function(c) for c in parts):
            return VectorFunction(*parts)
        self = object.__new__(cls)
        if not parts:
            raise ValueError("a vector needs at least one part")
        self.parts = tuple(c if isinstance(c, (Num, _Dual, Expr)) else Num(c)
                           for c in parts)
        return self

    # ---- looking inside ----

    def __len__(self):
        return len(self.parts)

    def __iter__(self):
        return iter(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def __repr__(self):
        return "Vector(" + ", ".join(str(c) for c in self.parts) + ")"

    __str__ = __repr__

    def __eq__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None

    # ---- arithmetic ----

    def _match(self, other, what):
        if isinstance(other, VectorFunction):
            return None
        if not isinstance(other, Vector):
            raise TypeError(f"can only {what} a Vector and a Vector")
        if len(other) != len(self):
            raise ValueError(f"can't {what} vectors of different sizes "
                             f"({len(self)} and {len(other)})")
        return other

    def __add__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        other = self._match(other, "add")
        if other is None:
            return NotImplemented
        return Vector([a + b for a, b in zip(self, other)])

    def __sub__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        other = self._match(other, "subtract")
        if other is None:
            return NotImplemented
        return Vector([a - b for a, b in zip(self, other)])

    def __neg__(self):
        return Vector([-a for a in self])

    def __pos__(self):
        return self

    def __mul__(self, k):
        if isinstance(k, (Vector, VectorFunction)):
            raise TypeError("use dot(v, w) or cross(v, w) to multiply two vectors")
        if _is_function(k):
            return NotImplemented
        return Vector([a * k for a in self])

    def __rmul__(self, k):
        if _is_function(k):
            return NotImplemented
        return Vector([k * a for a in self])

    def __truediv__(self, k):
        if isinstance(k, (Vector, VectorFunction)):
            raise TypeError("can't divide by a vector")
        if _is_function(k):
            return NotImplemented
        return Vector([a / k for a in self])

    def dot(self, other):
        """The dot product: v[0]*w[0] + v[1]*w[1] + ...

        With complex parts nothing is conjugated (use conjugate on one of
        them first if you want the complex inner product)."""
        return dot(self, other)

    def cross(self, other):
        """The cross product, for 3 or 7 parts."""
        return cross(self, other)

    def __abs__(self):
        """The length (complex parts count by their size)."""
        if all(isinstance(c, Num) for c in self):
            return sqrt(sum((c * c.conjugate()).real for c in self))
        return sqrt(sum(c * c for c in self))        # inside derivative()

    def unit(self):
        """The vector of length 1 pointing the same way."""
        size = abs(self)
        if not size:
            raise ZeroDivisionError("the zero vector has no direction")
        return self / size


# The 7-dimensional cross product uses these 7 triples (each one works like
# x, y, z do in 3 dimensions: e1 x e2 = e4, e2 x e4 = e1, e4 x e1 = e2, ...).
_SEVEN = ((0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 0), (5, 6, 1), (6, 0, 2))


def dot(v, w):
    """The dot product of two vectors (or vector functions, or vector fields)."""
    if isinstance(v, VectorField) or isinstance(w, VectorField):
        return (v if isinstance(v, VectorField) else w).dot(w if isinstance(v, VectorField) else v)
    if isinstance(v, VectorFunction) or isinstance(w, VectorFunction):
        return VectorFunction._lift(v).dot(w)
    if not (isinstance(v, Vector) and isinstance(w, Vector)):
        raise TypeError("dot needs two vectors")
    if len(v) != len(w):
        raise ValueError(f"can't dot vectors of different sizes ({len(v)} and {len(w)})")
    total = v[0] * w[0]
    for a, b in zip(v.parts[1:], w.parts[1:]):
        total = total + a * b
    return total


def cross(v, w):
    """The cross product of two vectors with 3 or 7 parts."""
    if isinstance(v, VectorField):
        return v.cross(w)
    if isinstance(w, VectorField):
        return -w.cross(v)
    if isinstance(v, VectorFunction) or isinstance(w, VectorFunction):
        return VectorFunction._lift(v).cross(w)
    if not (isinstance(v, Vector) and isinstance(w, Vector)):
        raise TypeError("cross needs two vectors")
    if len(v) != len(w):
        raise ValueError(f"can't cross vectors of different sizes ({len(v)} and {len(w)})")
    if len(v) == 3:
        triples = ((0, 1, 2),)
    elif len(v) == 7:
        triples = _SEVEN
    else:
        raise ValueError(f"the cross product only exists for 3 or 7 parts, "
                         f"not {len(v)}")
    out = [0] * len(v)
    for a, b, c in triples:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            out[k] = out[k] + v[i] * w[j] - v[j] * w[i]
    return Vector(out)


def _part(g):
    """A part of a vector function, as a function of exactly one variable t
    (g may carry extra keyword defaults, which this hides)."""
    def part(t):
        return g(t)
    part._part = True
    return part


def _constant_part(c):
    def part(t):
        return c
    part._part = True
    return part


class VectorFunction:
    """A vector whose parts are functions of one variable.

        r = Vector(cos, sin, lambda t: t)    # a helix
        r(0)                                 # Vector(1, 0, 0)
        derivative(r)                        # lambda t: Vector(-sin(t), cos(t), 1)
        integral(0, pi(), r)                 # Vector(0, 2, 4.93480220054468)
        dot(r, derivative(r))                # a function of t
        cross(r, derivative(r))              # another vector function

    Parts can also be plain numbers (they stay constant). A Python
    function that returns a Vector works anywhere a VectorFunction does.
    """

    def __init__(self, *parts):
        if len(parts) == 1 and isinstance(parts[0], (list, tuple)):
            parts = tuple(parts[0])
        if not parts:
            raise ValueError("a vector function needs at least one part")
        self.parts = tuple(c if _is_function(c) else _constant_part(Num(c))
                           for c in parts)

    @staticmethod
    def _lift(x):
        """A VectorFunction for x: Vectors become constant ones."""
        if isinstance(x, VectorFunction):
            return x
        if isinstance(x, Vector):
            return VectorFunction(*x.parts)
        raise TypeError("expected a vector or a vector function")

    def __call__(self, t):
        return Vector([c(t) for c in self.parts])

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def __iter__(self):
        return iter(self.parts)

    def __repr__(self):
        names = [_var_names(c)[0] for c in self.parts
                 if getattr(c, "_part", False) is False and not isinstance(c, _Formula)
                 and globals().get(getattr(c, "__name__", None)) is not c]
        names += [c.vars[0] for c in self.parts if isinstance(c, _Formula)]
        others = [n for n in names if n != "x"]   # "x" may just be from sin, cos...
        name = others[0] if others else names[0] if names else "t"
        texts = []
        for c in self.parts:
            tree, var = _trace(c)
            if tree is None:
                label = getattr(c, "__name__", "function")
                texts.append(label if label.startswith("<") else f"<{label}>")
            else:
                texts.append(_text(_simplify(tree), [name])[0])
        return f"lambda {name}: Vector({', '.join(texts)})"

    __str__ = __repr__

    # ---- arithmetic: everything becomes a new function of t ----

    def _combine(self, other, how):
        other = VectorFunction._lift(other)
        if len(other) != len(self):
            raise ValueError(f"vector functions have different sizes "
                             f"({len(self)} and {len(other)})")
        return VectorFunction(*[_part(lambda t, f=f, g=g: how(f(t), g(t)))
                                for f, g in zip(self, other)])

    def __add__(self, other):
        return self._combine(other, lambda a, b: a + b)

    __radd__ = __add__

    def __sub__(self, other):
        return self._combine(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return VectorFunction._lift(other)._combine(self, lambda a, b: a - b)

    def __neg__(self):
        return VectorFunction(*[_part(lambda t, f=f: -f(t)) for f in self])

    def __mul__(self, k):
        if isinstance(k, (Vector, VectorFunction)):
            raise TypeError("use dot() or cross() to multiply two vectors")
        if _is_function(k):              # times a function of t
            return VectorFunction(*[_part(lambda t, f=f: k(t) * f(t)) for f in self])
        return VectorFunction(*[_part(lambda t, f=f: k * f(t)) for f in self])

    __rmul__ = __mul__

    def __truediv__(self, k):
        if _is_function(k):
            return VectorFunction(*[_part(lambda t, f=f: f(t) / k(t)) for f in self])
        return VectorFunction(*[_part(lambda t, f=f: f(t) / k) for f in self])

    def dot(self, other):
        """dot(r, s)(t) = r(t) . s(t), as a function of t."""
        other = VectorFunction._lift(other)
        result = lambda t: dot(self(t), other(t))
        return _as_formula(result)

    def cross(self, other):
        other = VectorFunction._lift(other)
        if len(other) != len(self) or len(self) not in (3, 7):
            raise ValueError("the cross product needs 3 or 7 parts on both sides")
        both = lambda t: cross(self(t), other(t))
        return VectorFunction(*[_part(lambda t, i=i: both(t)[i]) for i in range(len(self))])

    def __abs__(self):
        """The length, as a function of t (assumes the parts are real)."""
        return _as_formula(lambda t: abs(self(t)))

    def derivative(self, n=1):
        return VectorFunction(*[derivative(f, n) for f in self])

    def integral(self, lower, upper, precision=15):
        return Vector([integral(lower, upper, f, precision=precision) for f in self])


def _as_formula(f):
    """f as a printable formula when possible, else f itself."""
    tree, var = _trace(f)
    return _Formula(_simplify(tree), ["t"]) if tree is not None else f


def _vector_function_of(f, probe=None):
    """f as a VectorFunction if it's one or returns a Vector, else None.
    probe is a number to try f at, if writing f out as a formula fails."""
    if isinstance(f, VectorFunction):
        return f
    if isinstance(f, (Vector, Num, _Formula)) or not callable(f):
        return None
    code = getattr(f, "__code__", None)
    if code is None or code.co_argcount != 1:
        return None
    _tracing[0] += 1
    try:
        sample = f(Expr("x", 0))
    except Exception:
        sample = None
    finally:
        _tracing[0] -= 1
    if sample is None and probe is not None:
        try:
            sample = f(Num(probe))
        except Exception:
            sample = None
    if not isinstance(sample, Vector):
        return None
    return VectorFunction(*[_part(lambda t, i=i: f(t)[i]) for i in range(len(sample))])


# ---------------------------------------------------------------------------
# Vector fields and line integrals
#
# A VectorField is a vector whose parts are functions of n variables, one
# part per variable: VectorField(lambda x, y: -y, lambda x, y: x) in 2D.
# line_integral() integrates a scalar field (f ds) or a vector field
# (F . dr) along a path given as a vector function or a list of points.
# ---------------------------------------------------------------------------

def _arity(f):
    """How many variables f takes (1 for sin, cos, ... from this file)."""
    names = getattr(f, "_names", None)
    if names is not None:
        return len(names)
    if isinstance(f, _Formula):
        return len(f.vars)
    if isinstance(f, _Unprintable):
        return len(f._names)
    code = getattr(f, "__code__", None)
    if code is None or globals().get(getattr(f, "__name__", None)) is f:
        return 1
    return code.co_argcount


def _n_part(g, names):
    """g(*x) as a function of exactly these variables, for printing."""
    def part(*x):
        if len(x) != len(names):
            raise TypeError(f"this takes {len(names)} numbers, not {len(x)}")
        return g(*x)
    part._names = list(names)
    part._part = True
    return part


class VectorField:
    """A vector field: n parts, each a function of n variables.

        F = VectorField(lambda x, y: -y, lambda x, y: x)    # 2D swirl
        F(1, 2)  or  F(Vector(1, 2))      # Vector(-2, 1)
        F + G, F - G, 2 * F, F * f        # f a function of x, y
        dot(F, G), cross(F, G)            # cross for 3 or 7 parts
        divergence(F), curl(F)            # curl in 3D

    Vector(...) with functions of two or more variables also makes one.
    Parts can be plain numbers (constant).
    """

    def __init__(self, *parts):
        if len(parts) == 1 and isinstance(parts[0], (list, tuple)):
            parts = tuple(parts[0])
        n = len(parts)
        if n < 1:
            raise ValueError("a vector field needs at least one part")
        names = None
        for c in parts:
            if _is_function(c):
                if _arity(c) != n:
                    raise ValueError(f"each part of a {n}D field must be a "
                                     f"function of {n} variables")
                if names is None and not getattr(c, "_part", False):
                    try:
                        names = _var_names(c)
                    except TypeError:
                        pass
        self.names = names if names and len(names) == n else _NAMES_IN_ORDER[:n]
        self.parts = tuple(c if _is_function(c) else
                           _n_part(lambda *x, c=Num(c): c, self.names)
                           for c in parts)

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def __iter__(self):
        return iter(self.parts)

    def __call__(self, *x):
        if len(x) == 1 and isinstance(x[0], Vector):
            x = tuple(x[0])
        if len(x) != len(self):
            raise TypeError(f"this field takes {len(self)} numbers, not {len(x)}")
        return Vector([c(*x) for c in self.parts])

    def __repr__(self):
        texts = []
        for c in self.parts:
            tree, var = _trace(c)
            if tree is None:
                label = getattr(c, "__name__", "function")
                texts.append(label if label.startswith("<") else f"<{label}>")
            else:
                texts.append(_text(_simplify(tree), self.names)[0])
        return f"lambda {', '.join(self.names)}: Vector({', '.join(texts)})"

    __str__ = __repr__

    @staticmethod
    def _lift(x, n):
        if isinstance(x, VectorField):
            return x
        if isinstance(x, Vector):
            return VectorField(*x.parts)
        raise TypeError("expected a vector field or a vector")

    def _combine(self, other, how):
        other = VectorField._lift(other, len(self))
        if len(other) != len(self):
            raise ValueError(f"fields have different sizes ({len(self)} and {len(other)})")
        return VectorField(*[_n_part(lambda *x, f=f, g=g: how(f(*x), g(*x)), self.names)
                             for f, g in zip(self, other)])

    def __add__(self, other):
        return self._combine(other, lambda a, b: a + b)

    __radd__ = __add__

    def __sub__(self, other):
        return self._combine(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return VectorField._lift(other, len(self))._combine(self, lambda a, b: a - b)

    def __neg__(self):
        return VectorField(*[_n_part(lambda *x, f=f: -f(*x), self.names) for f in self])

    def __mul__(self, k):
        if isinstance(k, (Vector, VectorFunction, VectorField)):
            raise TypeError("use dot() or cross() to multiply two vectors")
        if _is_function(k):
            return VectorField(*[_n_part(lambda *x, f=f: k(*x) * f(*x), self.names)
                                 for f in self])
        return VectorField(*[_n_part(lambda *x, f=f: k * f(*x), self.names) for f in self])

    __rmul__ = __mul__

    def __truediv__(self, k):
        if _is_function(k):
            return VectorField(*[_n_part(lambda *x, f=f: f(*x) / k(*x), self.names)
                                 for f in self])
        return VectorField(*[_n_part(lambda *x, f=f: f(*x) / k, self.names) for f in self])

    def dot(self, other):
        other = VectorField._lift(other, len(self))
        return _formula_n(_n_part(lambda *x: dot(self(*x), other(*x)), self.names))

    def cross(self, other):
        other = VectorField._lift(other, len(self))
        both = lambda *x: cross(self(*x), other(*x))
        return VectorField(*[_n_part(lambda *x, i=i: both(*x)[i], self.names)
                             for i in range(len(self))])


def _formula_n(f):
    """f (with ._names) as a printable formula when possible, else f."""
    tree, var = _trace(f)
    return _Formula(_simplify(tree), var) if tree is not None else f


def _vector_field_of(f):
    """f as a VectorField if it is one or returns a Vector, else None."""
    if isinstance(f, VectorField):
        return f
    if not _is_function(f) or isinstance(f, (VectorFunction, _Formula)):
        return None
    n = _arity(f)
    if n < 1:
        return None
    _tracing[0] += 1
    try:
        sample = f(*[Expr("x", k) for k in range(n)])
    except Exception:
        sample = None
    finally:
        _tracing[0] -= 1
    if not isinstance(sample, Vector) or len(sample) != n:
        return None
    names = _var_names(f)
    return VectorField(*[_n_part(lambda *x, i=i: f(*x)[i], names) for i in range(n)])


def gradient(f):
    """The gradient of a function of n variables, as a VectorField:
    gradient(lambda x, y: x**2 * y) is lambda x, y: Vector(2*x*y, x**2)."""
    if not _is_function(f):
        raise TypeError("gradient needs a function, like gradient(lambda x, y: x*y)")
    n = _arity(f)
    names = _var_names(f) if not getattr(f, "_part", False) else f._names
    parts = [partial(f, k) for k in range(n)]
    return VectorField(*[p if isinstance(p, _Formula) else _n_part(p, names)
                         for p in parts])


def divergence(F):
    """The divergence of a vector field: dF1/dx + dF2/dy + ..."""
    F = _vector_field_of(F) or F
    if not isinstance(F, VectorField):
        raise TypeError("divergence needs a vector field")
    parts = [partial(_n_part(F[k], F.names), k) for k in range(len(F))]
    return _formula_n(_n_part(lambda *x: sum(p(*x) for p in parts), F.names))


def curl(F):
    """The curl of a 3D vector field."""
    F = _vector_field_of(F) or F
    if not isinstance(F, VectorField) or len(F) != 3:
        raise TypeError("curl needs a 3D vector field")
    d = [[partial(_n_part(F[i], F.names), j) for j in range(3)] for i in range(3)]
    pieces = [lambda *x: d[2][1](*x) - d[1][2](*x),
              lambda *x: d[0][2](*x) - d[2][0](*x),
              lambda *x: d[1][0](*x) - d[0][1](*x)]
    return VectorField(*[_formula_n(_n_part(p, F.names)) for p in pieces])


def _result(g, names, label, f):
    """g (a function of `names`) as a formula if possible."""
    g = _n_part(g, names)
    out = _formula_n(g)
    if isinstance(out, _Formula):
        return out
    result = _Unprintable(g, getattr(f, "__name__", "f"), label, _trace.why)
    result._names = list(names)
    return result


def laplacian(f):
    """The Laplace operator: d2f/dx2 + d2f/dy2 + ... for a function of any
    number of variables. For a vector field, it's taken part by part.

        laplacian(lambda x, y: x**2 + y**2)      # lambda x, y: 4
        laplacian(lambda x, y, z: 1/sqrt(x**2 + y**2 + z**2))   # 0
    """
    F = _vector_field_of(f)
    if F is not None:
        return VectorField(*[laplacian(_n_part(c, F.names)) for c in F])
    if not _is_function(f):
        raise TypeError("laplacian needs a function or a vector field")
    names = _var_names(f)
    parts = [partial(f, k, k) for k in range(len(names))]
    return _result(lambda *x: sum(p(*x) for p in parts), names, "laplacian", f)


def directional_derivative(f, direction, normalize=True):
    """The rate of change of f in a direction: the gradient of f dotted with
    the direction, scaled to length 1 (pass normalize=False to skip that).

        f = lambda x, y: x**2 * y
        directional_derivative(f, Vector(3, 4))         # lambda x, y: 0.4*(2*x**2 + 3*x*y)
        directional_derivative(f, Vector(3, 4))(1, 2)   # its value at (1, 2)

    For a vector field it's taken part by part.
    """
    u = direction if isinstance(direction, Vector) else Vector(direction)
    F = _vector_field_of(f)
    if F is not None:
        if len(u) != len(F):
            raise ValueError(f"the direction has {len(u)} parts but the field "
                             f"is in {len(F)}D")
        return VectorField(*[directional_derivative(_n_part(c, F.names), u, normalize)
                             for c in F])
    if not _is_function(f):
        raise TypeError("directional_derivative needs a function or a vector field")
    names = _var_names(f)
    if len(u) != len(names):
        raise ValueError(f"the direction has {len(u)} parts but f has "
                         f"{len(names)} variables")
    size2 = sum((c * c.conjugate()).real for c in u)
    if not size2:
        raise ValueError("the zero vector has no direction")
    parts = [partial(f, k) for k in range(len(names))]

    def rate(*x):
        total = sum(p(*x) * c for p, c in zip(parts, u))
        return total / sqrt(size2) if normalize else total
    return _result(rate, names, "directional derivative", f)


def line_integral(field, path, start=None, end=None, precision=15):
    """A line integral along a path.

    For a scalar field f (a function of n variables) this is the integral
    of f ds, ds being arc length. For a vector field F it is the integral
    of F . dr, the work done along the path.

    The path is either a vector function with its start and end values,
    or a list of points joined by straight lines:

        f = lambda x, y: x * y
        circle_path = Vector(cos, sin)
        line_integral(f, circle_path, 0, pi()/2)               # 1/2

        F = VectorField(lambda x, y: -y, lambda x, y: x)
        line_integral(F, circle_path, 0, 2*pi())               # 2*pi
        line_integral(F, [(0, 0), (1, 0), (1, 1)])             # 1

    The answer has `precision` correct digits.
    """
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    # the path as pieces (r, t0, t1)
    if isinstance(path, (list, tuple)) and path and isinstance(path[0], (list, tuple, Vector)):
        if start is not None or end is not None:
            raise ValueError("a path of points doesn't take start and end values")
        points = [Vector(p) if not isinstance(p, Vector) else p for p in path]
        if len(points) < 2:
            raise ValueError("a path of points needs at least two points")
        pieces = []
        for a, b in zip(points, points[1:]):
            if len(a) != len(b):
                raise ValueError("all the points need the same number of parts")
            pieces.append((VectorFunction(*[_part(lambda t, p=p, q=q: p + (q - p) * t)
                                            for p, q in zip(a, b)]), Num(0), Num(1)))
    else:
        r = _vector_function_of(path)
        if r is None:
            raise TypeError("the path must be a vector function, like Vector(cos, sin), "
                            "or a list of points")
        if start is None or end is None:
            raise ValueError("give the start and end values of t for the path")
        pieces = [(r, Num(start), Num(end))]
    n = len(pieces[0][0])
    F = _vector_field_of(field)
    if F is None and not _is_function(field):
        raise TypeError("the field must be a function of the path's variables "
                        "or a vector field")
    if F is not None and len(F) != n:
        raise ValueError(f"the field has {len(F)} parts but the path is in {n}D")
    if F is None and _arity(field) != n:
        raise ValueError(f"the field must take {n} variables, to match the path")
    wanted_before = _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, precision + 5)   # digits asked of solutions inside
    old = Num.precision
    Num.precision = precision + 15
    try:
        total, size = Num(0), Num(0)
        for r, t0, t1 in pieces:
            slopes = [_derivative_once(c) for c in r]

            def g(t, r=r, slopes=slopes):
                point = r(t)
                velocity = Vector([s(t) for s in slopes])
                if F is not None:
                    return dot(F(*point), velocity)             # F . dr
                return field(*point) * abs(velocity)            # f ds
            value, s = _integrate_1d(g, t0, t1, precision + 5)
            total, size = total + value, size + s
    except (_NoConvergence, ZeroDivisionError):
        raise ArithmeticError(
            f"couldn't get the line integral to {precision} digits: the field "
            f"may blow up on the path, or the path or field may have a sharp "
            f"corner or jump. Split the path at that point.") from None
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return _round_to(total, size, precision)


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------

class Matrix:
    """A matrix of numbers: Matrix([[1, 2], [3, 4]]).

        A, B = Matrix([[1, 2], [3, 4]]), Matrix([[0, 1], [1, 0]])
        A + B, A - B, 2 * A, A / 2
        A * B  or  A @ B          # matrix product
        A * Vector(1, 1)          # matrix times vector: a Vector
        A ** 3, A ** -1           # powers (negative means inverse)
        A.T                       # transpose
        det(A), inverse(A), solve(A, Vector(5, 6))
        A[0, 1], A[0] (a row, as a Vector), A.shape
        Matrix.identity(3)
    """

    __slots__ = ("entries",)

    def __init__(self, rows):
        if isinstance(rows, Matrix):
            rows = rows.entries
        rows = [list(r) for r in rows]
        if not rows or not rows[0]:
            raise ValueError("a matrix needs at least one row and one column")
        if any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("all rows of a matrix must be the same length")
        self.entries = tuple(tuple(c if isinstance(c, (Num, _Dual, Expr)) else Num(c)
                                   for c in r) for r in rows)

    @staticmethod
    def identity(n):
        return Matrix([[1 if i == j else 0 for j in range(n)] for i in range(n)])

    @staticmethod
    def zeros(rows, cols=None):
        return Matrix([[0] * (rows if cols is None else cols) for _ in range(rows)])

    @staticmethod
    def from_columns(*columns):
        """The matrix with these vectors as its columns."""
        columns = [c if isinstance(c, Vector) else Vector(c) for c in
                   (columns[0] if len(columns) == 1 and isinstance(columns[0], (list, tuple))
                    and columns[0] and isinstance(columns[0][0], (Vector, list, tuple)) else columns)]
        return Matrix([[c[i] for c in columns] for i in range(len(columns[0]))])

    @staticmethod
    def diagonal(values, rows=None, cols=None):
        """A matrix with these values on its diagonal (rows x cols, square by default)."""
        values = list(values)
        rows = len(values) if rows is None else rows
        cols = rows if cols is None else cols
        return Matrix([[values[i] if i == j and i < len(values) else 0 for j in range(cols)]
                       for i in range(rows)])

    @property
    def H(self):
        """The conjugate transpose (the transpose, for real matrices)."""
        return Matrix([[c.conjugate() for c in r] for r in zip(*self.entries)])

    def _close(self, other):
        size = max([abs(c) for r in self.entries for c in r] + [Num(1)])
        return all(abs(a - b) <= size * Num(10) ** -(Num.precision - 5)
                   for r, s_ in zip(self.entries, other.entries) for a, b in zip(r, s_))

    def is_square(self):
        return self.shape[0] == self.shape[1]

    def is_symmetric(self):
        return self.is_square() and self._close(self.T)

    def is_hermitian(self):
        return self.is_square() and self._close(self.H)

    def is_orthogonal(self):
        """Real, with orthonormal columns: A.T A = I."""
        return self.is_square() and all(c.is_real() for r in self.entries for c in r) \
            and (self.T @ self)._close(Matrix.identity(self.shape[0]))

    def is_unitary(self):
        return self.is_square() and (self.H @ self)._close(Matrix.identity(self.shape[0]))

    def is_diagonal(self):
        return all(not c for i, r in enumerate(self.entries) for j, c in enumerate(r) if i != j)

    def is_upper_triangular(self):
        return all(not c for i, r in enumerate(self.entries) for j, c in enumerate(r) if i > j)

    def is_lower_triangular(self):
        return all(not c for i, r in enumerate(self.entries) for j, c in enumerate(r) if i < j)

    def is_positive_definite(self):
        """Hermitian with all eigenvalues positive."""
        if not self.is_hermitian():
            return False
        try:
            cholesky(self)
            return True
        except ValueError:
            return False

    def is_invertible(self):
        return self.is_square() and rank(self) == self.shape[0]

    def rank(self):
        return rank(self)

    def rref(self):
        return rref(self)[0]

    # ---- looking inside ----

    @property
    def shape(self):
        return len(self.entries), len(self.entries[0])

    def __getitem__(self, index):
        if isinstance(index, tuple):
            i, j = index
            return self.entries[i][j]
        return Vector(self.entries[index])

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return (Vector(r) for r in self.entries)

    def column(self, j):
        return Vector([r[j] for r in self.entries])

    @property
    def T(self):
        return Matrix(list(zip(*self.entries)))

    def transpose(self):
        return self.T

    def __repr__(self):
        texts = [[str(c) for c in r] for r in self.entries]
        width = [max(len(texts[i][j]) for i in range(len(texts)))
                 for j in range(len(texts[0]))]
        lines = ["[" + ", ".join(t.rjust(w) for t, w in zip(r, width)) + "]" for r in texts]
        return "Matrix([" + (",\n        ".join(lines)) + "])"

    __str__ = __repr__

    def __eq__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.shape == other.shape and all(
            a == b for r, s in zip(self.entries, other.entries) for a, b in zip(r, s))

    __hash__ = None

    # ---- arithmetic ----

    def _same_shape(self, other, what):
        if not isinstance(other, Matrix):
            raise TypeError(f"can only {what} a matrix and a matrix")
        if other.shape != self.shape:
            raise ValueError(f"can't {what} matrices of shapes {self.shape} and {other.shape}")

    def __add__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        self._same_shape(other, "add")
        return Matrix([[a + b for a, b in zip(r, s)] for r, s in zip(self.entries, other.entries)])

    def __sub__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        self._same_shape(other, "subtract")
        return Matrix([[a - b for a, b in zip(r, s)] for r, s in zip(self.entries, other.entries)])

    def __neg__(self):
        return Matrix([[-a for a in r] for r in self.entries])

    def __pos__(self):
        return self

    def __matmul__(self, other):
        if isinstance(other, Matrix):
            n, m = self.shape
            m2, k = other.shape
            if m != m2:
                raise ValueError(f"can't multiply a {n}x{m} matrix by a {m2}x{k} matrix")
            cols = list(zip(*other.entries))
            return Matrix([[_sum_products(r, c) for c in cols] for r in self.entries])
        if isinstance(other, Vector):
            if len(other) != self.shape[1]:
                raise ValueError(f"can't multiply a {self.shape[0]}x{self.shape[1]} "
                                 f"matrix by a vector with {len(other)} parts")
            return Vector([_sum_products(r, other.parts) for r in self.entries])
        return NotImplemented

    def __rmatmul__(self, other):
        if isinstance(other, Vector):            # row vector times matrix
            return (Matrix([other.parts]) @ self)[0]
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, (Matrix, Vector)):
            return self @ other
        if _is_function(other):
            return NotImplemented
        return Matrix([[a * other for a in r] for r in self.entries])

    def __rmul__(self, other):
        if isinstance(other, Vector):
            return self.__rmatmul__(other)
        return Matrix([[other * a for a in r] for r in self.entries])

    def __truediv__(self, other):
        if isinstance(other, Matrix):
            raise TypeError("to divide by a matrix, multiply by inverse(A), or use solve(A, b)")
        return Matrix([[a / other for a in r] for r in self.entries])

    def __pow__(self, n):
        if not isinstance(n, int):
            raise TypeError("matrix powers must be whole numbers")
        rows, cols = self.shape
        if rows != cols:
            raise ValueError("only square matrices have powers")
        base = inverse(self) if n < 0 else self
        result = Matrix.identity(rows)
        n = abs(n)
        while n:
            if n & 1:
                result = result @ base
            n >>= 1
            if n:
                base = base @ base
        return result

    def trace(self):
        return sum(self.entries[i][i] for i in range(min(self.shape)))


def _sum_products(a, b):
    total = a[0] * b[0]
    for x, y in zip(a[1:], b[1:]):
        total = total + x * y
    return total


def _lu(A):
    """LU factorization with partial pivoting of a square list-of-lists.
    Returns (lu, order, sign) or raises ZeroDivisionError if singular."""
    n = len(A)
    lu = [list(r) for r in A]
    order = list(range(n))
    sign = 1
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(lu[i][k]))
        if not lu[p][k]:
            raise ZeroDivisionError("the matrix is singular (it has no inverse)")
        if p != k:
            lu[k], lu[p] = lu[p], lu[k]
            order[k], order[p] = order[p], order[k]
            sign = -sign
        pivot = lu[k][k]
        for i in range(k + 1, n):
            if lu[i][k]:
                factor = lu[i][k] / pivot
                lu[i][k] = factor
                row_i, row_k = lu[i], lu[k]
                for j in range(k + 1, n):
                    if row_k[j]:
                        row_i[j] = row_i[j] - factor * row_k[j]
    return lu, order, sign


def _lu_solve(lu, order, b):
    """Solve with a factorization from _lu; b is a list."""
    n = len(lu)
    y = [b[i] for i in order]
    for i in range(n):
        row = lu[i]
        for j in range(i):
            if row[j]:
                y[i] = y[i] - row[j] * y[j]
    for i in range(n - 1, -1, -1):
        row = lu[i]
        for j in range(i + 1, n):
            if row[j]:
                y[i] = y[i] - row[j] * y[j]
        y[i] = y[i] / row[i]
    return y


def _square(A, what):
    if not isinstance(A, Matrix):
        raise TypeError(f"{what} needs a Matrix")
    n, m = A.shape
    if n != m:
        raise ValueError(f"{what} needs a square matrix, not {n}x{m}")
    return n


def _extra_digits(f):
    """Run f() with 10 more working digits, then round back."""
    old = Num.precision
    Num.precision = old + 10
    try:
        result = f()
    finally:
        Num.precision = old
    return result


def _rounded(x):
    if isinstance(x, Num):
        return x + 0                     # rounds to the current precision
    if isinstance(x, Vector):
        return Vector([_rounded(c) for c in x])
    if isinstance(x, Matrix):
        return Matrix([[_rounded(c) for c in r] for r in x.entries])
    return x


def det(A):
    """The determinant of a square matrix."""
    A = _matrix_of(A)
    _square(A, "det")

    def work():
        try:
            lu, order, sign = _lu([list(r) for r in A.entries])
        except ZeroDivisionError:
            return Num(0)
        total = Num(sign)
        for i in range(len(lu)):
            total = total * lu[i][i]
        return total
    return _rounded(_extra_digits(work))


def solve(A, b):
    """Solve A x = b for x. b is a Vector (or a Matrix, column by column)."""
    A = _matrix_of(A)
    n = _square(A, "solve")
    if isinstance(b, (list, tuple)):
        b = Vector(b)
    if isinstance(b, Vector):
        if len(b) != n:
            raise ValueError(f"b has {len(b)} parts but A is {n}x{n}")
        return _rounded(_extra_digits(
            lambda: Vector(_lu_solve(*_lu([list(r) for r in A.entries])[:2], list(b)))))
    if isinstance(b, Matrix):
        if b.shape[0] != n:
            raise ValueError(f"b has {b.shape[0]} rows but A is {n}x{n}")

        def work():
            lu, order, _ = _lu([list(r) for r in A.entries])
            cols = [_lu_solve(lu, order, [r[j] for r in b.entries]) for j in range(b.shape[1])]
            return Matrix(list(zip(*cols)))
        return _rounded(_extra_digits(work))
    raise TypeError("b must be a Vector or a Matrix")


def inverse(A):
    """The inverse of a square matrix."""
    A = _matrix_of(A)
    n = _square(A, "inverse")
    return solve(A, Matrix.identity(n))


class _MatrixFormula:
    """A matrix of formulas (like a Jacobian): call it to get a Matrix."""

    def __init__(self, rows, names):
        self.rows, self.names = rows, names

    def __call__(self, *x):
        if len(x) == 1 and isinstance(x[0], Vector):
            x = tuple(x[0])
        return Matrix([[f(*x) for f in r] for r in self.rows])

    def __repr__(self):
        def text(f):
            return f.text if isinstance(f, _Formula) else "<no formula>"
        return (f"lambda {', '.join(self.names)}: Matrix([" +
                ", ".join("[" + ", ".join(text(f) for f in r) + "]" for r in self.rows) + "])")

    __str__ = __repr__


def jacobian(F):
    """The Jacobian matrix of a vector field (or a function returning a Vector):
    row i holds the partial derivatives of part i.

        J = jacobian(Vector(lambda x, y: x*y, lambda x, y: x + y**2))
        J            # lambda x, y: Matrix([[y, x], [1, 2*y]])
        J(1, 2)      # the matrix at x=1, y=2
    """
    field = _vector_field_of(F)
    if field is None and _is_function(F) and _arity(F) >= 1:
        # a function of n variables returning a Vector of a different size
        names = _var_names(F)
        n = len(names)
        _tracing[0] += 1
        try:
            sample = F(*[Expr("x", k) for k in range(n)])
        except Exception:
            sample = None
        finally:
            _tracing[0] -= 1
        if isinstance(sample, Vector):
            parts = [_n_part(lambda *x, i=i: F(*x)[i], names) for i in range(len(sample))]
            return _MatrixFormula([[partial(p, j) for j in range(n)] for p in parts], names)
    if field is None:
        raise TypeError("jacobian needs a vector field or a function that returns a Vector")
    parts = [_n_part(c, field.names) for c in field]
    return _MatrixFormula([[partial(p, j) for j in range(len(field))] for p in parts],
                          field.names)


# ---------------------------------------------------------------------------
# All the roots of a polynomial
# ---------------------------------------------------------------------------

def polyroots(coefficients, precision=None):
    """All roots of a polynomial, repeated roots listed as often as they occur.

        polyroots([1, 0, -2])        # x**2 - 2: [-1.41421..., 1.41421...]
        polyroots([1, -3, 3, -1])    # (x - 1)**3: [1, 1, 1]
        polyroots([1, 0, 1])         # x**2 + 1: [-i, i]

    Coefficients go from the highest power down. Real roots come first,
    smallest to largest, then complex ones. Every digit is checked.
    """
    p = Num.precision if precision is None else precision
    if not isinstance(p, int) or p < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    c = [Num(a) for a in coefficients]
    while c and not c[0]:
        c.pop(0)
    if not c:
        raise ValueError("the zero polynomial has every number as a root")
    zeros = 0
    while len(c) > 1 and not c[-1]:     # roots at 0
        c.pop()
        zeros += 1
    n = len(c) - 1
    roots = [Num(0)] * zeros
    if n == 0:
        return roots

    def poly(x):
        total = c[0]
        for a in c[1:]:
            total = total * x + a
        return total

    old = Num.precision
    Num.precision = p + 15
    try:
        if n == 1:
            approximate = [-c[1] / c[0]]
        else:
            approximate = _aberth(c, p + 15)
    finally:
        Num.precision = old
    for z in approximate:
        if not z:
            roots.append(Num(0))
            continue
        scale = Num(0)                   # size of the polynomial's terms near z
        for a in c:
            scale = scale * abs(z) + abs(a)
        roots.append(find_root(poly, z, precision=p, _scale=scale))
    real = sorted((r for r in roots if r.is_real()), key=lambda r: r)
    other = sorted((r for r in roots if not r.is_real()),
                   key=lambda r: (r.real, r.imag))
    return real + other


def _aberth(c, wp):
    """Approximate all roots with the Aberth-Ehrlich method."""
    n = len(c) - 1
    lead = c[0]
    radius = 1 + max(abs(a / lead) for a in c[1:])          # all roots lie inside
    size = Num(0)
    for k in range(1, n + 1):                               # a better starting size
        size = max(size, abs(c[k] / lead) ** (Num(1) / k))
    radius = min(radius, 2 * size) if size else radius
    z = [radius * exp(I * (2 * Num.pi() * k / n + Num("0.4"))) for k in range(n)]
    d = [a * (n - i) for i, a in enumerate(c[:-1])]           # derivative
    tiny = Num(10) ** -(wp // 2)
    for _ in range(2000):
        biggest = Num(0)
        for i in range(n):
            pz, dz = c[0], d[0]
            for a in c[1:]:
                pz = pz * z[i] + a
            for a in d[1:]:
                dz = dz * z[i] + a
            if not pz:
                continue
            w = pz / dz if dz else Num(1)
            s = Num(0)
            for j in range(n):
                if j != i:
                    gap = z[i] - z[j]
                    if gap:
                        s = s + 1 / gap
            step = w / (1 - w * s) if (1 - w * s) else w
            z[i] = z[i] - step
            biggest = max(biggest, abs(step) / max(abs(z[i]), Num(1)))
        if biggest < tiny:
            break
    return z


# ---------------------------------------------------------------------------
# Ordinary differential equations: initial value problems
#
# The equation is first rewritten as a system Y' = G(t, Y) of first-order
# equations. Two ways to step it forward:
#
#  * Taylor series (the main method): f is written out once as a formula,
#    and then the Taylor series of the solution is worked out term by term
#    at each step, with 1-2 terms per correct digit. Steps can be long and
#    the series gives the solution everywhere inside a step.
#  * Gragg-Bulirsch-Stoer extrapolation, for functions that can't be
#    written as a formula (they use if statements).
#
# Every value returned is checked by running a second, more accurate
# solution alongside and comparing.
# ---------------------------------------------------------------------------

_wanted = [None]     # digits that find_root, integral, ... need from what they call


class _Program:
    """A formula (or several) compiled into steps for Taylor arithmetic."""

    def __init__(self, outputs, nvars):
        self.ops = []                     # (kind, a, b, extra)
        self.index = {}                   # formula key -> slot
        self.nvars = nvars
        for k in range(nvars):
            self._slot(("var", k), ("var", k, None, None))
        self.outputs = [self._add(t) for t in outputs]

    def _slot(self, key, op):
        if key in self.index:
            return self.index[key]
        self.ops.append(op)
        self.index[key] = len(self.ops) - 1
        return len(self.ops) - 1

    def _const(self, v):
        return self._slot(("c", str(v)), ("c", Num(v), None, None))

    def _add(self, t):
        """Compile Expr t, returning its slot."""
        key = t.key
        if key in self.index:
            return self.index[key]
        op, args = t.op, t.args
        if op == "x":
            return self.index[("var", args[0])]
        if op == "c":
            return self._const(args[0])
        if op == "pi":
            return self._const(Num.pi())
        if op == "e":
            return self._const(Num.e())
        if op == "neg":
            return self._slot(key, ("neg", self._add(args[0]), None, None))
        if op in ("+", "-", "*", "/"):
            a, b = self._add(args[0]), self._add(args[1])
            return self._slot(key, ({"+": "add", "-": "sub", "*": "mul", "/": "div"}[op],
                                    a, b, None))
        if op == "**":
            base, power = args
            if power.op == "c" and power.args[0].is_integer() and abs(power.args[0]) <= 64:
                n = int(power.args[0])
                result = self._integer_power(self._add(base), abs(n))
                if n < 0:
                    result = self._slot(("inv", key), ("div", self._const(1), result, None))
                self.index[key] = result
                return result
            if power.op == "c":
                return self._slot(key, ("pow", self._add(base), None, power.args[0]))
            # a ** b = exp(b * ln(a))
            return self._add(exp(power * ln(base)))
        if op == "root":
            return self._slot(key, ("pow", self._add(args[0]), None, Num(1) / args[1]))
        if op == "f":
            name, u = args
            if name == "Num":
                return self._const(_constant_value(u))
            if name in ("exp", "ln"):
                return self._slot(key, (name, self._add(u), None, None))
            if name in ("sin", "cos"):
                pair = self._slot(("sincos", u.key), ("sincos", self._add(u), None, None))
                return self._slot(key, ("pick", pair, None, 0 if name == "sin" else 1))
            if name == "sqrt":
                return self._slot(key, ("pow", self._add(u), None, Num("0.5")))
            rewrite = {
                "tan": lambda u: sin(u) / cos(u),
                "sec": lambda u: 1 / cos(u),
                "csc": lambda u: 1 / sin(u),
                "cot": lambda u: cos(u) / sin(u),
                "sinh": lambda u: (exp(u) - exp(-u)) / 2,
                "cosh": lambda u: (exp(u) + exp(-u)) / 2,
                "tanh": lambda u: (exp(u) - exp(-u)) / (exp(u) + exp(-u)),
                "arg": lambda u: imag(ln(u)),
            }
            if name in rewrite:
                return self._add(_as_expr(rewrite[name](u)))
            if name in ("asin", "acos", "atan", "asinh", "acosh", "atanh"):
                slope = _as_expr(_SLOPES[name](u, t))   # f'(u), in terms of u
                return self._slot(key, ("integ", self._add(u), self._add(slope), name))
            if name in ("real", "imag", "conjugate", "abs"):
                return self._slot(key, (name, self._add(u), None, None))
        raise ValueError(f"can't use {op} {args[:1]} in a differential equation")

    def _integer_power(self, a, n):
        if n == 0:
            return self._const(1)
        if n == 1:
            return a
        half = self._integer_power(a, n // 2)
        sq = self._slot(("mul", half, half), ("mul", half, half, None))
        if n % 2:
            return self._slot(("mul", sq, a), ("mul", sq, a, None))
        return sq

    def coefficients(self, start, order):
        """Taylor coefficients of every slot, given the variables' series.
        start(k, c) fills in the variables' coefficient k (c is the table)."""
        n = len(self.ops)
        c = [[] for _ in range(n)]
        extra = [None] * n
        for k in range(order + 1):
            start(k, c)
            for i, (kind, a, b, x) in enumerate(self.ops):
                if kind == "var":
                    continue
                if kind == "c":
                    c[i].append(a if k == 0 else Num(0))
                elif kind == "add":
                    c[i].append(c[a][k] + c[b][k])
                elif kind == "sub":
                    c[i].append(c[a][k] - c[b][k])
                elif kind == "neg":
                    c[i].append(-c[a][k])
                elif kind == "mul":
                    ca, cb = c[a], c[b]
                    total = ca[0] * cb[k]
                    for j in range(1, k + 1):
                        total += ca[j] * cb[k - j]
                    c[i].append(total)
                elif kind == "div":
                    ca, cb, q = c[a], c[b], c[i]
                    total = ca[k]
                    for j in range(1, k + 1):
                        total -= cb[j] * q[k - j]
                    if not cb[0]:
                        raise ZeroDivisionError("division by zero in the equation")
                    q.append(total / cb[0])
                elif kind == "exp":
                    u, e = c[a], c[i]
                    if k == 0:
                        e.append(exp(u[0]))
                    else:
                        total = Num(0)
                        for j in range(1, k + 1):
                            total += j * u[j] * e[k - j]
                        e.append(total / k)
                elif kind == "ln":
                    u, l = c[a], c[i]
                    if k == 0:
                        l.append(ln(u[0]))
                    else:
                        total = Num(0)
                        for j in range(1, k):
                            total += j * l[j] * u[k - j]
                        l.append((u[k] - total / k) / u[0])
                elif kind == "sincos":
                    u = c[a]
                    if k == 0:
                        extra[i] = ([sin(u[0])], [cos(u[0])])
                    else:
                        s, co = extra[i]
                        ts, tc = Num(0), Num(0)
                        for j in range(1, k + 1):
                            ts += j * u[j] * co[k - j]
                            tc += j * u[j] * s[k - j]
                        s.append(ts / k)
                        co.append(-tc / k)
                    c[i].append(None)
                elif kind == "pick":
                    c[i].append(extra[a][x][k])
                elif kind == "pow":
                    u, p = c[a], c[i]
                    if k == 0:
                        if not u[0]:
                            raise ZeroDivisionError("a non-whole power of 0 isn't smooth")
                        p.append(u[0] ** x)
                    else:
                        total = Num(0)
                        for j in range(1, k + 1):
                            total += (x * j - (k - j)) * u[j] * p[k - j]
                        p.append(total / (k * u[0]))
                elif kind == "integ":
                    u, g, f = c[a], c[b], c[i]
                    if k == 0:
                        f.append(globals()[x](u[0]))
                    else:
                        total = Num(0)
                        for j in range(1, k + 1):
                            total += j * u[j] * g[k - j]
                        f.append(total / k)
                elif kind == "real":
                    c[i].append(c[a][k].real)
                elif kind == "imag":
                    c[i].append(c[a][k].imag)
                elif kind == "conjugate":
                    c[i].append(c[a][k].conjugate())
                elif kind == "abs":
                    u0 = c[a][0]
                    if not u0.is_real() or not u0:
                        raise ZeroDivisionError("abs isn't smooth here")
                    c[i].append(c[a][k] if u0 > 0 else -c[a][k])
        return c


class _Segment:
    """One step of a solution, from t0 to t1."""

    def __init__(self, t0, t1, y0, y1, series=None):
        self.t0, self.t1, self.y0, self.y1, self.series = t0, t1, y0, y1, series

    def contains(self, t):
        lo, hi = (self.t0, self.t1) if self.t0 <= self.t1 else (self.t1, self.t0)
        return lo <= _primal(t) <= hi


class _TaylorEngine:
    def __init__(self, problem, wp, tol_digits):
        self.p = problem
        self.wp, self.order = wp, int(tol_digits * 1.2) + 4
        self.tol = Num(10) ** -tol_digits

    def series(self, t, y):
        """Taylor coefficients of the state around t."""
        s, m = self.p.size, self.p.m
        program = self.p.program

        def start(k, c):
            if k == 0:
                c[0].append(t)
                for i in range(s):
                    c[i + 1].append(y[i])
            else:
                c[0].append(Num(1) if k == 1 else Num(0))
                for i in range(s):           # state i: its slope's coefficient k-1
                    if i < s - m:
                        source = c[i + m + 1][k - 1]
                    else:
                        source = c[program.outputs[i - (s - m)]][k - 1]
                    c[i + 1].append(source / k)
        c = program.coefficients(start, self.order)
        return [c[i + 1] for i in range(s)]

    def step(self, t, y, direction, limit):
        """One step from t toward limit; returns a _Segment."""
        series = self.series(t, y)
        n = self.order
        size = max([abs(v) for v in y] + [Num(1)])
        rho = None
        for k in (n - 1, n):
            top = max(abs(s[k]) for s in series) / size
            if top:
                r = top ** (-Num(1) / k)
                rho = r if rho is None else min(rho, r)
        h = abs(limit - t) if rho is None else rho / Num(7.4)       # e**2
        if h < (abs(t) + 1) * Num(10) ** -(self.wp // 2) and h < abs(limit - t):
            raise ArithmeticError(f"the solution can't be continued past t = "
                                  f"{_round_to(t, abs(t) + 1, 10)}: it seems to blow up there")
        h = min(h, abs(limit - t))
        t1 = limit if h == abs(limit - t) else t + direction * h
        y1 = [_horner(s, t1 - t) for s in series]
        return _Segment(t, t1, y, y1, series)

    def value(self, segment, t):
        return [_horner(s, t - segment.t0) for s in segment.series]

    # (a Taylor segment can always be read from its series)


def _horner(coefficients, h):
    total = coefficients[-1]
    for a in reversed(coefficients[:-1]):
        total = total * h + a
    return total


class _GBSEngine:
    """Gragg-Bulirsch-Stoer extrapolation, for equations with if statements."""

    def __init__(self, problem, wp, tol_digits):
        self.p = problem
        self.wp, self.tol = wp, Num(10) ** -tol_digits
        self.columns = max(6, tol_digits // 3 + 3)
        self.h = None

    def _midpoint(self, t, y, H, n):
        G = self.p.G
        h = H / n
        z0 = y
        z1 = [a + h * b for a, b in zip(y, G(t, y))]
        for i in range(1, n):
            z0, z1 = z1, [a + 2 * h * b for a, b in zip(z0, G(t + i * h, z1))]
        end = G(t + H, z1)
        return [(a + b + h * c) / 2 for a, b, c in zip(z0, z1, end)]

    def _try(self, t, y, H):
        table = []
        size = max([abs(v) for v in y] + [Num(1)])
        for j in range(self.columns):
            n = 2 * (j + 1)
            row = [self._midpoint(t, y, H, n)]
            for l in range(1, j + 1):
                ratio = (Num(n) / (n - 2 * l)) ** 2
                row.append([a + (a - b) / (ratio - 1) for a, b in zip(row[l - 1], table[j - 1][l - 1])])
            table.append(row)
            if j >= 2:
                error = max(abs(a - b) for a, b in zip(row[-1], row[-2])) / size
                if error <= self.tol:
                    return row[-1], error, j
        return None, None, None

    def step(self, t, y, direction, limit):
        H = self.h or min(abs(limit - t), Num("0.1"))
        jump = None
        while True:
            H = min(H, abs(limit - t))
            if H < (abs(t) + 1) * Num(10) ** -(self.wp // 3) and H < abs(limit - t):
                # Steps this small: either the solution blows up, or f jumps
                # here (an if statement). If the slope is moderate, cross the
                # jump with one tiny step, small enough to be exact.
                if jump is None:
                    size = max([abs(v) for v in y] + [Num(1)])
                    slope = max([abs(v) for v in self.p.G(t, y)] + [Num(1)])
                    jump = self.tol * size / slope / 100
                if jump < (abs(t) + 1) * Num(10) ** -(self.wp - 3):
                    raise ArithmeticError(f"the solution can't be continued past t = "
                                          f"{_round_to(t, abs(t) + 1, 10)}: it seems to blow up there")
                if H <= jump:
                    H = min(jump, abs(limit - t))
                    g = self.p.G(t, y)
                    y1 = [a + direction * H * b for a, b in zip(y, g)]
                    self.h = H * 4
                    t1 = limit if H == abs(limit - t) else t + direction * H
                    return _Segment(t, t1, y, y1)
            y1, error, used = self._try(t, y, direction * H)
            if y1 is not None:
                self.h = H * (2 if used < self.columns // 2 else 1)
                t1 = limit if H == abs(limit - t) else t + direction * H
                return _Segment(t, t1, y, y1)
            H = H / 3

    def value(self, segment, t):
        """Inside a step: step again from its start, straight to t."""
        y, here = segment.y0, segment.t0
        saved = self.h
        while here != t:
            seg = self.step(here, y, 1 if t > here else -1, t)
            here, y = seg.t1, seg.y1
        self.h = saved
        return y


_radau_cache = {}


def _radau_tables(s, wp):
    """Nodes c, matrix A^-1, and its eigen-decomposition for s-stage Radau IIA."""
    key = (s, wp)
    if key in _radau_cache:
        return _radau_cache[key]
    old = Num.precision
    Num.precision = wp
    try:
        def shifted_legendre(n):       # coefficients, highest power first
            coeffs = [Num((-1) ** (n + k) * _binomial(n, k) * _binomial(n + k, k))
                      for k in range(n + 1)]
            return coeffs[::-1]
        a, b = shifted_legendre(s), [Num(0)] + shifted_legendre(s - 1)
        c = polyroots([x - y for x, y in zip(a, b)], precision=wp - 5)
        c = sorted(x.real for x in c)
        # A[i][j] = integral from 0 to c_i of the j-th Lagrange polynomial
        A = []
        for i in range(s):
            row = []
            for j in range(s):
                poly = [Num(1)]                    # lowest power first
                for m in range(s):
                    if m != j:
                        scale = c[j] - c[m]
                        poly = [((poly[k - 1] if k else 0) - c[m] * (poly[k] if k < len(poly) else 0)) / scale
                                for k in range(len(poly) + 1)]
                row.append(sum(p * c[i] ** (k + 1) / (k + 1) for k, p in enumerate(poly)))
            A.append(row)
        Ainv = inverse(Matrix(A))
        # eigenvalues of A^-1: roots of the Pade denominator Q(z)
        fact = [1]
        for k in range(1, 2 * s + 1):
            fact.append(fact[-1] * k)
        Q = [Num(fact[2 * s - 1 - j] * fact[s]) / (fact[2 * s - 1] * fact[j] * fact[s - j]) * (-1) ** j
             for j in range(s + 1)]
        mu = polyroots(Q[::-1], precision=wp - 5)
        vectors = []
        for m_ in mu:
            B = [[Ainv[i, j] - (m_ if i == j else 0) for j in range(s)] for i in range(s)]
            # null vector: set the last part to 1, solve the first s-1 rows
            sub = Matrix([row[:s - 1] for row in B[:s - 1]])
            rhs = Vector([-row[s - 1] for row in B[:s - 1]])
            v = list(solve(sub, rhs)) + [Num(1)]
            vectors.append(v)
        T = Matrix([[vectors[k][i] for k in range(s)] for i in range(s)])
        Tinv = inverse(T)
    finally:
        Num.precision = old
    result = (c, Ainv, mu, T, Tinv)
    _radau_cache[key] = result
    return result


class _FastLU:
    """Gaussian elimination on whole numbers standing for v / 10**w.

    Much faster than working with Num objects, for the big systems inside
    the BVP, PDE and stiff solvers, where a fixed number of digits is
    enough. Handles complex entries as pairs of whole numbers.
    """

    def __init__(self, A, digits):
        self.w = w = digits
        self.S = S = 10 ** w
        n = len(A)
        self.n = n
        self.complex = any(isinstance(v, Num) and not v.is_real() for row in A for v in row)
        if self.complex:
            rows = [[(_fix(Num(v).real._re, w), _fix(Num(v).imag._re, w)) for v in row] for row in A]
        else:
            rows = [[_fix(Num(v)._re, w) if v else 0 for v in row] for row in A]
        order = list(range(n))
        for k in range(n):
            if self.complex:
                p = max(range(k, n), key=lambda i: abs(rows[i][k][0]) + abs(rows[i][k][1]))
                if rows[p][k] == (0, 0):
                    raise ZeroDivisionError("singular system")
            else:
                p = max(range(k, n), key=lambda i: abs(rows[i][k]))
                if not rows[p][k]:
                    raise ZeroDivisionError("singular system")
            if p != k:
                rows[k], rows[p] = rows[p], rows[k]
                order[k], order[p] = order[p], order[k]
            pivot_row = rows[k]
            pivot = pivot_row[k]
            if self.complex:
                pr, pi_ = pivot
                size = pr * pr + pi_ * pi_
            for i in range(k + 1, n):
                row = rows[i]
                v = row[k]
                if self.complex:
                    if v == (0, 0):
                        continue
                    vr, vi = v
                    fr = (vr * pr + vi * pi_) * S // size
                    fi = (vi * pr - vr * pi_) * S // size
                    row[k] = (fr, fi)
                    for j in range(k + 1, n):
                        ar, ai = pivot_row[j]
                        if ar or ai:
                            br, bi = row[j]
                            row[j] = (br - (fr * ar - fi * ai) // S, bi - (fr * ai + fi * ar) // S)
                else:
                    if not v:
                        continue
                    f = v * S // pivot
                    row[k] = f
                    for j in range(k + 1, n):
                        a = pivot_row[j]
                        if a:
                            row[j] -= f * a // S
        self.rows, self.order = rows, order

    def solve(self, b):
        n, S, w, rows = self.n, self.S, self.w, self.rows
        if self.complex:
            y = [(_fix(Num(b[i]).real._re, w), _fix(Num(b[i]).imag._re, w)) for i in self.order]
            for i in range(n):
                row = rows[i]
                yr, yi = y[i]
                for j in range(i):
                    fr, fi = row[j]
                    if fr or fi:
                        zr, zi = y[j]
                        yr -= (fr * zr - fi * zi) // S
                        yi -= (fr * zi + fi * zr) // S
                y[i] = (yr, yi)
            for i in range(n - 1, -1, -1):
                row = rows[i]
                yr, yi = y[i]
                for j in range(i + 1, n):
                    ar, ai = row[j]
                    if ar or ai:
                        zr, zi = y[j]
                        yr -= (ar * zr - ai * zi) // S
                        yi -= (ar * zi + ai * zr) // S
                pr, pi_ = row[i]
                size = pr * pr + pi_ * pi_
                y[i] = ((yr * pr + yi * pi_) * S // size, (yi * pr - yr * pi_) * S // size)
            return [Num._make((_norm(r, -w), _norm(i_, -w))) for r, i_ in y]
        y = [_fix(Num(b[i])._re, w) if b[i] else 0 for i in self.order]
        for i in range(n):
            row = rows[i]
            total = y[i]
            for j in range(i):
                f = row[j]
                if f:
                    total -= f * y[j] // S
            y[i] = total
        for i in range(n - 1, -1, -1):
            row = rows[i]
            total = y[i]
            for j in range(i + 1, n):
                a = row[j]
                if a:
                    total -= a * y[j] // S
            y[i] = total * S // row[i]
        return [Num._make((_norm(v, -w), ZERO)) for v in y]


class _StiffEngine:
    """Radau IIA (implicit, L-stable, order 2s - 1), for stiff equations.

    Each step solves for the stages with Newton's method, using the exact
    Jacobian of G. The stage equations are decoupled by diagonalizing the
    method's matrix, so each Newton step solves s systems of the size of
    the problem. A "mass matrix" M (with zero rows for equations that are
    conditions rather than derivatives) is allowed, for the PDE solver.
    """

    def __init__(self, problem, wp, tol_digits, mass=None):
        self.p = problem
        self.wp, self.tol = wp, Num(10) ** -tol_digits
        self.s = max(3, (tol_digits * 2) // 5 + 1)
        self.order = 2 * self.s - 1
        self.mass = mass
        self.diag = None
        if mass is not None and all(not mass[i][j] for i in range(len(mass))
                                    for j in range(len(mass)) if i != j):
            self.diag = [mass[i][i] for i in range(len(mass))]
        self.h = None

    def _radau(self, t, y, H, J):
        """One Radau step of size H; returns y1, or None if Newton fails."""
        c, Ainv, mu, T, Tinv = _radau_tables(self.s, self.wp)
        n, s = len(y), self.s
        M = self.mass
        blocks = []
        for m_ in mu:
            B = [[(m_ * (M[i][j] if M else (1 if i == j else 0))) - H * J[i][j]
                  for j in range(n)] for i in range(n)]
            blocks.append(_FastLU(B, Num.precision + 10))
        Z = [[Num(0)] * n for _ in range(s)]
        size = max([abs(v) for v in y] + [Num(1)])
        real = (all(v.is_real() for v in y) and all(v.is_real() for row in J for v in row)
                and all(v.is_real() for v in self.p.G(t, y)))
        previous = None
        for _ in range(25):
            G = [self.p.G(t + c[i] * H, [a + b for a, b in zip(y, Z[i])]) for i in range(s)]
            F = []
            for i in range(s):
                row = []
                for k in range(n):
                    total = Num(0)
                    for j in range(s):
                        if self.diag is not None:
                            mz = self.diag[k] * Z[j][k] if self.diag[k] else Num(0)
                        elif M:
                            mz = sum((M[k][l] * Z[j][l] for l in range(n) if M[k][l]), Num(0))
                        else:
                            mz = Z[j][k]
                        if Ainv[i, j]:
                            total += Ainv[i, j] * mz
                    row.append(total - H * G[i][k])
                F.append(row)
            Fw = [[sum((Tinv[i, j] * F[j][k] for j in range(s)), Num(0)) for k in range(n)]
                  for i in range(s)]
            dW = [blocks[i].solve([-v for v in Fw[i]]) for i in range(s)]
            dZ = [[sum((T[i, j] * dW[j][k] for j in range(s)), Num(0)) for k in range(n)]
                  for i in range(s)]
            if real:                              # drop rounding noise in i
                dZ = [[v.real for v in row] for row in dZ]
            Z = [[a + b for a, b in zip(Z[i], dZ[i])] for i in range(s)]
            change = max(abs(v) for row in dZ for v in row) / size
            if change <= self.tol / 100:
                return [a + b for a, b in zip(y, Z[s - 1])]
            if previous is not None and change > previous * Num("0.9"):
                return None                       # Newton isn't converging
            previous = change
        return None

    def _try(self, t, y, H):
        J = self.p.jacobian(t, y)
        big = self._radau(t, y, H, J)
        if big is None:
            return None, None
        half = self._radau(t, y, H / 2, J)
        if half is None:
            return None, None
        two = self._radau(t + H / 2, half, H / 2, J)
        if two is None:
            return None, None
        size = max([abs(v) for v in two] + [Num(1)])
        error = max(abs(a - b) for a, b in zip(big, two)) / size
        return two, error

    def step(self, t, y, direction, limit):
        H = self.h or min(abs(limit - t), Num("0.01"))
        while True:
            H = min(H, abs(limit - t))
            if H < (abs(t) + 1) * Num(10) ** -(self.wp // 2) and H < abs(limit - t):
                raise ArithmeticError(f"the solution can't be continued past t = "
                                      f"{_round_to(t, abs(t) + 1, 10)}: it seems to blow up there")
            try:
                y1, error = self._try(t, y, direction * H)
            except ZeroDivisionError:
                y1, error = None, None
            if y1 is not None and error <= self.tol:
                grow = Num(4) if not error else min(Num(4), Num("0.8") * (self.tol / error) ** (Num(1) / (self.order + 1)))
                self.h = H * max(grow, Num(1))
                t1 = limit if H == abs(limit - t) else t + direction * H
                return _Segment(t, t1, y, y1)
            if y1 is not None and error:
                H = H * max(Num("0.1"), Num("0.8") * (self.tol / error) ** (Num(1) / (self.order + 1)))
            else:
                H = H / 4

    def value(self, segment, t):
        y, here = segment.y0, segment.t0
        saved = self.h
        while here != t:
            seg = self.step(here, y, 1 if t > here else -1, t)
            here, y = seg.t1, seg.y1
        self.h = saved
        return y


class _ODEProblem:
    """The equation as a first-order system, plus how to step it."""

    def __init__(self, f, t0, initial, m):
        self.f, self.t0 = f, Num(t0)
        self.initial = [Num(v) for v in initial]
        self.size, self.m = len(initial), m
        s = self.size
        tree = None
        _tracing[0] += 1
        try:
            out = f(Expr("x", 0), *[Expr("x", i + 1) for i in range(s)])
            outs = list(out) if isinstance(out, Vector) else [out]
            tree = [_as_expr(o) for o in outs]
            if any(o is None for o in tree):
                tree = None
        except Exception:
            tree = None
        finally:
            _tracing[0] -= 1
        self.trees = tree
        self.program = _Program(tree, s + 1) if tree is not None else None

    def G(self, t, y):
        s, m = self.size, self.m
        out = self.f(t, *y)
        outs = list(out) if isinstance(out, Vector) else [out]
        return y[m:] + [Num(o) if not isinstance(o, (Num, _Dual)) else o for o in outs]

    def jacobian(self, t, y):
        """dG/dY: exact, from the formula when there is one, else by
        automatic differentiation."""
        s, m = self.size, self.m
        J = [[Num(1) if j == i + m else Num(0) for j in range(s)] for i in range(s - m)]
        if self.trees is not None:
            if not hasattr(self, "_slopes"):
                self._slopes = [[_simplify(_diff(tr, {}, j + 1)) for j in range(s)]
                                for tr in self.trees]
            values = [t] + list(y)
            for row in self._slopes:
                J.append([Num(_evaluate(d, values, {})) if not _is_c(d, 0) else Num(0)
                          for d in row])
            return J
        columns = []
        for j in range(s):
            _Dual.count += 1
            tag = _Dual.count
            yd = list(y)
            yd[j] = _Dual(tag, y[j], Num(1))
            out = self.f(t, *yd)
            outs = list(out) if isinstance(out, Vector) else [out]
            columns.append([_slope_of(o, tag) for o in outs])
        for i in range(m):
            J.append([columns[j][i] for j in range(s)])
        return J

    def looks_stiff(self, t, y, h):
        """Is the step size held down by stiffness rather than by the solution?"""
        J = self.jacobian(t, y)
        norm = max(sum(abs(v) for v in row) for row in J)
        g = self.G(t, y)
        speed = max(abs(v) for v in g) / max([abs(v) for v in y] + [Num(10) ** -30])
        return norm * h < 30 and norm > 20 * max(speed, Num(1) / (abs(t - self.t0) + h))


class _Track:
    """A solution worked out at one accuracy, extended as needed."""

    def __init__(self, problem, wp, tol_digits, method):
        self.p, self.wp, self.tol_digits = problem, wp, tol_digits
        engines = {"taylor": _TaylorEngine, "extrapolation": _GBSEngine, "stiff": _StiffEngine}
        self.start_engine = engines[method](problem, wp, tol_digits)
        self.auto = method != "stiff"
        self.engines = {1: self.start_engine, -1: engines[method](problem, wp, tol_digits)}
        self.switched = {}
        self.sides = {1: [], -1: []}

    def state(self, t):
        old = Num.precision
        Num.precision = self.wp
        try:
            return self._state(Num(t))
        finally:
            Num.precision = old

    def _state(self, t):
        p = self.p
        if t == p.t0:
            return list(p.initial)
        direction = 1 if t > p.t0 else -1
        steps = self.sides[direction]
        for seg in steps:
            if seg.contains(t):
                return seg.engine.value(seg, t)
        here = steps[-1].t1 if steps else p.t0
        y = steps[-1].y1 if steps else list(p.initial)
        while True:
            if len(steps) > 200000:
                raise ArithmeticError("too many steps: the solution is too wild here")
            engine = self.engines[direction]
            seg = engine.step(here, y, direction, t)
            seg.engine = engine
            steps.append(seg)
            here, y = seg.t1, seg.y1
            if here == t:
                return list(y)
            # every so often: has the equation become stiff?
            if (self.auto and not isinstance(engine, _StiffEngine) and len(steps) >= 30
                    and len(steps) % 10 == 0
                    and p.looks_stiff(here, y, abs(seg.t1 - seg.t0))):
                self.engines[direction] = _StiffEngine(p, self.wp, self.tol_digits)
                self.switched[direction] = here


class ODESolution:
    """The solution of a differential equation, made by solve_ode().

        sol(t)          the unknown(s) at t: a number, or a Vector for systems
        sol.state(t)    everything: the unknowns and their derivatives

    It works with integral(), find_root() and derivative().
    """

    def __init__(self, problem, precision, method, order):
        self.problem, self.precision = problem, precision
        self.method, self.order = method, order
        self._levels = {}               # digits -> (two tracks, extra digits)

    def _tracks_for(self, digits, more=0):
        if digits not in self._levels or more:
            p = digits + more
            wp = p + 15
            self._levels[digits] = ((_Track(self.problem, wp, p + 4, self.method),
                                     _Track(self.problem, wp + 10, p + 12, self.method)),
                                    more)
        return self._levels[digits]

    def state(self, t):
        if isinstance(t, Expr):
            raise _CantWrite                       # no formula for the solution
        if isinstance(t, _Dual):
            return self._dual_state(t)
        t = Num(t)
        if not t.is_real():
            raise ValueError("t must be real")
        digits = max(self.precision, _wanted[0] or 0)
        old = Num.precision
        try:
            tracks, extra = self._tracks_for(digits)
            while True:
                a, b = tracks[0].state(t), tracks[1].state(t)
                Num.precision = digits + extra + 25
                size = max([abs(v) for v in b] + [Num(10) ** -(digits + 5)])
                gap = max(abs(x - y) for x, y in zip(a, b))
                if gap <= size * Num(10) ** -(digits + 1):
                    break
                if extra > 4 * digits + 60:
                    raise ArithmeticError("the solution's digits won't settle here "
                                          "(the equation may be chaotic or stiff)")
                tracks, extra = self._tracks_for(digits, extra + digits + 10)
        finally:
            Num.precision = old
        return [_round_to(v, size, digits) for v in b]

    def _dual_state(self, t):
        """For derivative(): the derivatives come from the equation itself,
        through the solution's Taylor series at t."""
        here = Num(_primal(t))
        y = self.state(here)
        depth, inner = 0, t
        while isinstance(inner, _Dual):
            depth, inner = depth + 1, inner.val
        p = self.problem
        old = Num.precision
        Num.precision = max(self.precision, _wanted[0] or 0) + 15
        try:
            if p.program is not None:
                engine = _TaylorEngine(p, Num.precision, 1)
                engine.order = depth + 1
                series = engine.series(here, y)
            elif depth == 1:
                series = [[a, b] for a, b in zip(y, p.G(here, y))]
            else:
                raise TypeError("higher derivatives of this solution need f to be "
                                "a formula (no if statements)")
        finally:
            Num.precision = old
        return [_horner(s, t - here) for s in series]

    def __call__(self, t):
        y = self.state(t)
        m = self.problem.m
        return y[0] if m == 1 else Vector(y[:m])

    def __repr__(self):
        p = self.problem
        what = "an equation" if p.m == 1 else f"a system of {p.m} equations"
        if getattr(self, "formula", None) is not None:
            return f"<solution of {what} of order {self.order}: y = {self.formula}>"
        switched = [tr.switched for tracks, _ in self._levels.values() for tr in tracks
                    if tr.switched]
        how = self.method
        if switched:
            where = ", ".join(f"t = {_round_to(v, abs(v) + 1, 6)}" for v in switched[-1].values())
            how += f", switching to the stiff method at {where}"
        return (f"<solution of {what} of order {self.order}, starting at t = {p.t0} "
                f"(method: {how})>")


# ---------------------------------------------------------------------------
# Exact solutions of linear equations with constant coefficients
#
#     y^(q) = a[q-1] y^(q-1) + ... + a[0] y + g(t)
#
# The homogeneous part comes from the roots r of the characteristic
# polynomial: t^k * e^(r t) for each root (k below its multiplicity). For
# g made of polynomials, exponentials, sines and cosines, a particular
# solution comes from undetermined coefficients. Everything is done with
# complex exponentials, then turned into cos and sin when the answer is real.
# ---------------------------------------------------------------------------

def _free_of_vars(t):
    if t.op == "x":
        return False
    return all(_free_of_vars(a) for a in t.args if isinstance(a, Expr))


def _constant_value(t):
    """The value of a formula with no variables in it."""
    return Num(_evaluate(t, [], {}))


def _exp_polynomial(t, var=0):
    """A formula in t as {lambda: {k: c}}, meaning the sum of c t^k e^(lambda t);
    None if it isn't of that kind."""
    if _free_of_vars(t):
        v = _constant_value(t)
        return {Num(0): {0: v}} if v else {}
    total = {}
    for c, factors in _terms(t, {}).values():
        piece = {Num(0): {0: c[0] / c[1]}}
        for b, p in factors.values():
            if not (p.is_real() and p.is_integer()):
                return None
            k = int(p)
            if b.op == "x" and b.args[0] == var and k >= 0:
                factor = {Num(0): {1: Num(1)}}
            elif b.op == "f" and b.args[0] in ("exp", "sin", "cos"):
                line = _linear_in(b.args[1], var)
                if line is None:
                    return None
                a, shift = line
                if b.args[0] == "exp":
                    factor = {a: {0: exp(shift)}}
                else:
                    e1, e2 = exp(I * shift), exp(-I * shift)
                    if b.args[0] == "cos":
                        factor = {I * a: {0: e1 / 2}, -I * a: {0: e2 / 2}}
                    else:
                        factor = {I * a: {0: e1 / (2 * I)}, -I * a: {0: -e2 / (2 * I)}}
                factor = factor if k > 0 else None
                if factor is None:
                    return None
            elif _free_of_vars(b):
                piece = _ep_mul(piece, {Num(0): {0: _constant_value(b) ** p}})
                continue
            else:
                return None
            power = factor
            for _ in range(k - 1):
                power = _ep_mul(power, factor)
            piece = _ep_mul(piece, power)
        total = _ep_add(total, piece)
    return total


def _linear_in(t, var):
    """(a, b) if formula t is a*t + b with a, b constants, else None."""
    if _free_of_vars(t):
        return Num(0), _constant_value(t)
    a, b = Num(0), Num(0)
    for c, factors in _terms(t, {}).values():
        value = c[0] / c[1]
        if not factors:
            b += value
            continue
        if len(factors) != 1:
            return None
        (base, p), = factors.values()
        if base.op == "x" and base.args[0] == var and p == 1:
            a += value
        elif _free_of_vars(base):
            b += value * _constant_value(base) ** p
        else:
            return None
    return a, b


def _ep_add(x, y):
    out = {lam: dict(ks) for lam, ks in x.items()}
    for lam, ks in y.items():
        target = None
        for other in out:
            if other == lam:
                target = other
        if target is None:
            out[lam] = dict(ks)
            continue
        for k, c in ks.items():
            out[target][k] = out[target].get(k, Num(0)) + c
    return out


def _ep_mul(x, y):
    out = {}
    for l1, k1 in x.items():
        for l2, k2 in y.items():
            term = {}
            for a, c in k1.items():
                for b, d in k2.items():
                    term[a + b] = term.get(a + b, Num(0)) + c * d
            out = _ep_add(out, {l1 + l2: term})
    return out


def _exact_solution(problem, precision):
    """A printable formula for the solution, or None."""
    if problem.m != 1 or problem.trees is None:
        return None
    q = problem.size
    tree = problem.trees[0]
    coefficients = []
    for j in range(q):                     # a_j = dF/d(y^(j)) must be constant
        slope = _simplify(_diff(tree, {}, j + 1))
        if not _free_of_vars(slope):
            return None
        coefficients.append(_constant_value(slope))
    # the forcing g(t): F with every y^(j) set to 0
    zero = {j + 1: _K(0) for j in range(q)}
    g = _simplify(_substitute(tree, zero))
    forcing = _exp_polynomial(g)
    if forcing is None:
        return None
    wp = precision + 15
    # characteristic polynomial P(r) = r^q - a[q-1] r^(q-1) - ... - a[0]
    P = [Num(1)] + [-coefficients[j] for j in range(q - 1, -1, -1)]
    roots = polyroots(P, precision=wp)
    groups = []                            # [root, multiplicity]
    for r in roots:
        for g_ in groups:
            if abs(g_[0] - r) <= Num(10) ** -(wp - 5) * max(abs(r), Num(1)):
                g_[1] += 1
                break
        else:
            groups.append([r, 1])

    def multiplicity(lam):
        for r, mu in groups:
            if abs(r - lam) <= Num(10) ** -(wp - 5) * max(abs(r), Num(1)):
                return mu
        return 0

    def P_derivative(i, x):                # P^(i)(x) / i!
        total = Num(0)
        n = len(P) - 1
        for idx, c in enumerate(P):
            power = n - idx
            if power >= i:
                total += c * _binomial(power, i) * x ** (power - i)
        return total

    old = Num.precision
    Num.precision = wp
    try:
        t0 = problem.t0
        terms = []                         # (coefficient, k, lambda, shifted?)
        # particular solution: t^mu * sum_j A_j t^j e^(lam t)
        for lam, ks in forcing.items():
            K = max(ks)
            mu = multiplicity(lam)
            rows, rhs = [], []
            for m_ in range(K + 1):        # match the coefficient of t^m e^(lam t)
                row = []
                for j in range(K + 1):
                    n = j + mu
                    i = n - m_
                    row.append(P_derivative(i, lam) * _falling(n, i) if 0 <= i <= n else Num(0))
                rows.append(row)
                rhs.append(ks.get(m_, Num(0)))
            A = solve(Matrix(rows), Vector(rhs))
            for j in range(K + 1):
                if A[j]:
                    terms.append((A[j], j + mu, lam, False))
        # homogeneous part: C * s^k e^(r s), s = t - t0, fitted to the initial values
        basis = [(k, r) for r, mu in groups for k in range(mu)]
        rows = []
        for j in range(q):
            rows.append([_falling(j, k) * r ** (j - k) if j >= k else Num(0) for k, r in basis])
        rhs = []
        for j in range(q):
            value = Num(0)                 # the particular part's j-th derivative at t0
            for A_, n, lam, _ in terms:
                for i in range(min(j, n) + 1):
                    value += (A_ * _binomial(j, i) * _falling(n, i) * t0 ** (n - i)
                              * lam ** (j - i) * exp(lam * t0))
            rhs.append(problem.initial[j] - value)
        C = solve(Matrix(rows), Vector(rhs))
        for (k, r), c in zip(basis, C):
            if c:
                terms.append((c, k, r, True))
        expr = _terms_to_formula(terms, t0, precision)
    finally:
        Num.precision = old
    return expr


def _binomial(n, k):
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out


def _falling(n, k):
    out = 1
    for i in range(k):
        out *= n - i
    return out


def _substitute(t, mapping):
    """Formula t with variable k replaced by mapping[k]."""
    if t.op == "x":
        return mapping.get(t.args[0], t)
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    args = [_substitute(a, mapping) if isinstance(a, Expr) else a for a in t.args]
    if t.op == "f":
        return _call(args[0], args[1])
    if t.op == "root":
        return Expr("root", args[0], args[1])
    if t.op == "neg":
        return _s_neg(args[0])
    return {"+": _s_add, "-": _s_sub, "*": _s_mul, "/": _s_div, "**": _s_pow}[t.op](*args)


def _fraction_near(x, digits):
    """p/q close to x (to `digits` digits) with a small q, or None."""
    if not x:
        return 0, 1
    tolerance = abs(x) * Num(10) ** -(digits - 2)
    h0, h1, k0, k1 = 0, 1, 1, 0
    rest = x
    for _ in range(40):
        a = int(rest) if rest >= 0 else -int(-rest) - (1 if rest != int(rest) else 0)
        h0, h1 = h1, a * h1 + h0
        k0, k1 = k1, a * k1 + k0
        if k1 > 10 ** 6:
            return None
        if abs(x - Num(h1) / k1) <= tolerance:
            return h1, k1
        gap = rest - a
        if not gap:
            return None
        rest = 1 / gap
    return None


def _nice(x, digits, show=None):
    """A real number as a formula: 1/3 or sqrt(2) when that's what it is
    (to `digits` digits); otherwise the number, rounded to `show` digits."""
    x = Num(x)
    if not x:
        return _K(0)
    f = _fraction_near(x, digits)
    if f is not None:
        return _s_div(_K(f[0]), _K(f[1]))
    f = _fraction_near(x * x, digits)              # a square root of a fraction?
    if f is not None and f[0] > 0:
        root_part = Expr("f", "sqrt", _s_div(_K(f[0]), _K(f[1])))
        return root_part if x > 0 else _s_neg(root_part)
    return _as_expr(_round_to(x, abs(x), show or digits))


def _terms_to_formula(terms, t0, precision):
    """Sum of c * v^k * e^(lambda v) (v = t, or t - t0 if shifted) as a
    formula, written with cos and sin when it's real."""
    t = Expr("x", 0)
    s = t if not t0 else _s_sub(t, _as_expr(t0))
    biggest = max([abs(c) for c, k, lam, sh in terms] + [Num(0)])
    floor = biggest * Num(10) ** -(precision + 5)
    groups = {}
    for c, k, lam, shifted in terms:
        var = s if shifted else t
        lam_key = (str(_round_to(lam, abs(lam) + 1, precision + 5)), shifted or not t0, k)
        if lam_key in groups:
            groups[lam_key][0] += c
        else:
            groups[lam_key] = [c, k, lam, var]
    # is it real? every complex lambda needs its conjugate with the conjugate coefficient
    real = True
    for key, (c, k, lam, var) in groups.items():
        if lam.is_real():
            if abs(c.imag) > floor + abs(c) * Num(10) ** -(precision + 5):
                real = False
        else:
            partner = (str(_round_to(lam.conjugate(), abs(lam) + 1, precision + 5)), key[1], k)
            if partner not in groups or abs(groups[partner][0] - c.conjugate()) > \
                    floor + abs(c) * Num(10) ** -(precision + 3):
                real = False

    def number(x):
        if x.is_real():
            return _nice(x, precision + 8, precision)
        return _s_add(_nice(x.real, precision + 8, precision),
                      _s_mul(_nice(x.imag, precision + 8, precision), _as_expr(I)))

    total = _K(0)
    for key, (c, k, lam, var) in groups.items():
        if abs(c) <= floor:
            continue
        power = var ** k if k else _K(1)
        if real and not lam.is_real():
            if lam.imag < 0:
                continue                   # its partner covers it
            a, b = lam.real, lam.imag
            grow = exp(number(a) * var) if a else _K(1)
            wave = number(2 * c.real) * cos(number(b) * var) - number(2 * c.imag) * sin(number(b) * var)
            total = total + power * grow * wave
        else:
            value = c.real if real else c
            grow = exp(number(lam if not real else lam.real) * var) if lam else _K(1)
            total = total + number(value) * power * grow
    return _simplify(_as_expr(total))


def solve_ode(f, t0, initial, precision=15, method="auto"):
    """Solve a differential equation (or a system) from initial values.

    Write the equation with its highest derivative on the left:

        # y'' = -y,  y(0) = 1, y'(0) = 0      (the solution is cos(t))
        sol = solve_ode(lambda t, y, dy: -y, 0, [1, 0])
        sol(2)                                  # cos(2)

        # y' = y**2 - t, y(0) = 0.5            (nonlinear, first order)
        sol = solve_ode(lambda t, y: y**2 - t, 0, 0.5)

        # a system: x' = -y, y' = x             (f returns a Vector)
        sol = solve_ode(lambda t, x, y: Vector(-y, x), 0, [1, 0])
        sol(1)                                  # Vector(cos(1), sin(1))

        # a system of second order: the planets kind. f gets t, then the
        # unknowns, then their first derivatives, and returns the second.
        sol = solve_ode(lambda t, x, y, dx, dy: Vector(-x, -y), 0, [1, 0, 0, 1])

    f takes t, then the unknowns, then their derivatives in order (all first
    derivatives, then all second derivatives, ...), and returns the highest
    derivative(s). initial lists the values at t0 in that same order.

    The solution works for t on either side of t0, as far as it goes; it
    stops with an error where the solution blows up. Every digit returned
    is checked.
    """
    if not callable(f):
        raise TypeError("f must be a function, like solve_ode(lambda t, y: -y, 0, 1)")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    initial = list(initial) if isinstance(initial, (list, tuple, Vector)) else [initial]
    s = len(initial)
    if _arity(f) != s + 1:
        raise ValueError(f"f must take t plus {s} value{'s' if s > 1 else ''} "
                         f"(one per initial value), but it takes {_arity(f)}")
    old = Num.precision
    Num.precision = precision + 15
    try:
        sample = f(Num(t0), *[Num(v) for v in initial])
    finally:
        Num.precision = old
    m = len(sample) if isinstance(sample, Vector) else 1
    if s % m:
        raise ValueError(f"f returns {m} values but there are {s} initial values; "
                         f"there should be a whole number of initial values per unknown")
    problem = _ODEProblem(f, t0, initial, m)
    if method == "auto":
        method = "taylor" if problem.program is not None else "extrapolation"
    if method not in ("taylor", "extrapolation", "stiff"):
        raise ValueError("method must be 'auto', 'taylor', 'extrapolation' or 'stiff'")
    if method == "taylor" and problem.program is None:
        raise ValueError("the Taylor method needs f to be a formula (no if statements)")
    solution = ODESolution(problem, precision, method, s // m)
    solution.formula = None
    try:                                   # linear with constant coefficients?
        expr = _exact_solution(problem, precision)
    except Exception:
        expr = None
    if expr is not None:
        candidate = _Formula(expr, [_var_names(f)[0]])
        check = Num(t0) + Num("0.75")
        old = Num.precision
        Num.precision = precision + 10
        try:
            a, b = Num(candidate(check)), Num(solution(check))
            if abs(a - b) <= max(abs(b), Num(1)) * Num(10) ** -(precision - 3):
                solution.formula = candidate
        except Exception:
            pass
        finally:
            Num.precision = old
    return solution


# ---------------------------------------------------------------------------
# Chebyshev tools (used for boundary value problems and PDEs)
#
# On a Chebyshev grid, a smooth function is pinned down very accurately by
# its values at the grid points: derivatives come from a differentiation
# matrix D, and values in between from barycentric interpolation. Errors
# shrink exponentially as the grid gets finer.
# ---------------------------------------------------------------------------

_cheb_cache = {}


def _chebyshev(n, a, b):
    """Chebyshev points from a to b (n + 1 of them, increasing), the
    barycentric weights, and the differentiation matrix, at the current
    precision."""
    key = (n, str(a), str(b), Num.precision)
    if key in _cheb_cache:
        return _cheb_cache[key]
    a, b = Num(a), Num(b)
    pi = Num.pi()
    s = [-cos(pi * j / n) for j in range(n + 1)]            # -1 .. 1
    x = [(a + b) / 2 + (b - a) / 2 * v for v in s]
    w = [Num((-1) ** j) * (Num(1) / 2 if j in (0, n) else 1) for j in range(n + 1)]
    c = [2 if j in (0, n) else 1 for j in range(n + 1)]
    scale = 2 / (b - a)
    D = [[Num(0)] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        total = Num(0)
        for j in range(n + 1):
            if i != j:
                v = Num(c[i]) / c[j] * (-1) ** (i + j) / (s[i] - s[j])
                D[i][j] = v * scale
                total += v
        D[i][i] = -total * scale                             # rows sum to 0
    result = (x, w, D)
    _cheb_cache[key] = result
    return result


def _mat_mul(A, B):
    n, m, k = len(A), len(B), len(B[0])
    return [[sum((A[i][l] * B[l][j] for l in range(m) if A[i][l]), Num(0)) for j in range(k)]
            for i in range(n)]


def _mat_vec(A, v):
    return [sum((a * b for a, b in zip(row, v) if a), Num(0)) for row in A]


def _barycentric(x, w, values, t):
    """The interpolating polynomial through (x_j, values_j), at t."""
    top, bottom = 0, 0
    for xj, wj, fj in zip(x, w, values):
        gap = t - xj
        if not _primal(gap):
            return fj
        q = wj / gap
        top = top + q * fj
        bottom = bottom + q
    return top / bottom


# ---------------------------------------------------------------------------
# Boundary value problems for ODEs
# ---------------------------------------------------------------------------

class BVPSolution:
    """The solution of a boundary value problem, made by solve_bvp().

        sol(t)          the unknown(s) at t
        sol.state(t)    the unknowns and their derivatives at t

    It works with integral(), find_root() and derivative().
    """

    def __init__(self, x, w, values, D, m, q, precision, a, b):
        self.x, self.w, self.D = x, w, D
        self.m, self.q, self.precision = m, q, precision
        self.a, self.b = a, b
        # values of every derivative at the grid points, for state()
        self.layers = [values]
        for _ in range(q - 1):
            self.layers.append([_mat_vec(D, comp) for comp in self.layers[-1]])

    def state(self, t):
        if isinstance(t, Expr):
            raise _CantWrite
        wanted = _wanted[0] or 0
        if wanted > self.precision and getattr(self, "_again", None):
            # another tool (integral, find_root) needs more digits: re-solve
            if wanted not in self._finer:
                self._finer[wanted] = self._again(wanted)
            return self._finer[wanted].state(t)
        if not (self.a <= _primal(t) <= self.b or self.b <= _primal(t) <= self.a):
            raise ValueError(f"t = {_primal(t)} is outside the interval "
                             f"from {self.a} to {self.b}")
        old = Num.precision
        Num.precision = self.precision + 10
        try:
            out = [_barycentric(self.x, self.w, comp, t) for layer in self.layers for comp in layer]
        finally:
            Num.precision = old
        size = max([abs(_primal(v)) for v in out] + [Num(10) ** -(self.precision + 5)])
        return [_round_to(v, size, self.precision) if isinstance(v, Num) else v for v in out]

    def __call__(self, t):
        y = self.state(t)
        return y[0] if self.m == 1 else Vector(y[:self.m])

    def __repr__(self):
        what = "an equation" if self.m == 1 else f"a system of {self.m} equations"
        return (f"<solution of a boundary value problem: {what} of order {self.q} "
                f"from t = {self.a} to {self.b} ({len(self.x)} grid points)>")


def _boundary_function(conditions, left, right, s):
    """The boundary conditions as one function bc(ya, yb) -> residuals."""
    if conditions is not None:
        if left is not None or right is not None:
            raise ValueError("give either conditions, or left and right, not both")
        return conditions
    left = list(left) if isinstance(left, (list, tuple)) else ([left] if left is not None else [])
    right = list(right) if isinstance(right, (list, tuple)) else ([right] if right is not None else [])
    left += [None] * (s - len(left))
    right += [None] * (s - len(right))
    given = sum(v is not None for v in left) + sum(v is not None for v in right)
    if given != s:
        raise ValueError(f"there must be {s} boundary values in all (one per "
                         f"initial value an ODE of this size would need), not {given}")

    def bc(ya, yb):
        out = [ya[i] - Num(v) for i, v in enumerate(left) if v is not None]
        out += [yb[i] - Num(v) for i, v in enumerate(right) if v is not None]
        return out
    bc.left, bc.right = left, right
    return bc


def _bc_slopes(bc, ya, yb):
    """Residuals of bc and their derivatives with respect to ya and yb."""
    base = [Num(v) for v in bc(ya, yb)]
    slopes = []
    for side in (0, 1):
        cols = []
        for i in range(len(ya)):
            _Dual.count += 1
            tag = _Dual.count
            a, b = list(ya), list(yb)
            target = a if side == 0 else b
            target[i] = _Dual(tag, target[i], Num(1))
            cols.append([_slope_of(v, tag) for v in bc(a, b)])
        slopes.append(cols)
    return base, slopes


def solve_bvp(f, a, b, left=None, right=None, conditions=None, precision=15,
              guess=None, method="collocation"):
    """Solve a differential equation with conditions at both ends.

    f is written as for solve_ode: it takes t, then the unknowns, then their
    derivatives, and returns the highest derivative(s).

        # y'' = -y, y(0) = 0, y(pi/2) = 1      (the solution is sin(t))
        sol = solve_bvp(lambda t, y, dy: -y, 0, pi()/2, left=[0, None], right=[1, None])

        # nonlinear: y'' = 1.5 y**2, y(0) = 4, y(1) = 1   (y = 4/(1+t)**2)
        sol = solve_bvp(lambda t, y, dy: Num("1.5")*y**2, 0, 1, left=[4, None],
                        right=[1, None], guess=lambda t: 4 - 3*t)

        # any conditions: y'(0) + y(0) = 1 and y(1) = 0
        sol = solve_bvp(lambda t, y, dy: -y, 0, 1,
                        conditions=lambda ya, yb: [ya[1] + ya[0] - 1, yb[0]])

    left and right list the values at each end in the order [y, y', ...]
    (None where nothing is given). conditions is a function of the two end
    states that returns a list which must be all zeros. guess is a starting
    guess for the solution, for nonlinear equations with several solutions
    or that need help to converge.

    method is "collocation" (Chebyshev points, the default) or "shooting".
    Every digit returned is checked.
    """
    if not callable(f):
        raise TypeError("f must be a function, like solve_bvp(lambda t, y, dy: -y, ...)")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    s = _arity(f) - 1
    if s < 1:
        raise ValueError("f must take t and at least one unknown")
    a, b = Num(a), Num(b)
    if a == b or not (a.is_real() and b.is_real()):
        raise ValueError("the ends must be two different real numbers")
    old = Num.precision
    Num.precision = precision + 15
    try:
        sample = None
        for trial in (Num(1), Num("0.5")):
            try:
                sample = f((a + b) / 2, *[trial] * s)
                break
            except (ZeroDivisionError, ValueError):
                continue
    finally:
        Num.precision = old
    if sample is None:
        raise ValueError("couldn't evaluate f")
    m = len(sample) if isinstance(sample, Vector) else 1
    if s % m:
        raise ValueError(f"f returns {m} values but takes {s}; there should be a whole "
                         f"number of values per unknown")
    q = s // m
    bc = _boundary_function(conditions, left, right, s)
    problem = _ODEProblem(f, a, [Num(0)] * s, m)
    if method == "shooting":
        return _shooting(problem, f, a, b, bc, s, m, q, precision, guess)
    if method != "collocation":
        raise ValueError("method must be 'collocation' or 'shooting'")
    solution = _collocation(problem, a, b, bc, s, m, q, precision, guess)

    def again(digits):
        saved = _wanted[0]
        _wanted[0] = None
        try:
            return _collocation(problem, a, b, bc, s, m, q, digits, guess)
        finally:
            _wanted[0] = saved
    solution._again, solution._finer = again, {}
    return solution


def _guess_values(guess, bc, x, a, b, m):
    """Starting values at the grid points."""
    if guess is not None:
        rows = []
        for t in x:
            g = guess(t)
            rows.append(list(g) if isinstance(g, Vector) else [Num(g)])
        return [[rows[i][r] for i in range(len(x))] for r in range(m)]
    left = getattr(bc, "left", None)
    out = []
    for r in range(m):
        ya = Num(left[r]) if left and left[r] is not None else Num(0)
        yb = Num(bc.right[r]) if left and bc.right[r] is not None else ya
        out.append([ya + (yb - ya) * (t - a) / (b - a) for t in x])
    return out


def _collocation(problem, a, b, bc, s, m, q, precision, guess):
    old = Num.precision
    wp = precision + 15 + 4 * q
    previous, values = None, None
    checks = [a + (b - a) * Num(k) / 7 for k in (1, 2, 3, 4, 5, 6)]
    try:
        for n in (12, 16, 24, 32, 48, 64, 96, 128):
            Num.precision = wp + 2 * q * _digits(n)
            x, w, D = _chebyshev(n, a, b)
            if values is None:
                values = _guess_values(guess, bc, x, a, b, m)
            else:                                   # start from the last answer
                values = [[_barycentric(px, pw, comp, t) for t in x] for comp in values_prev]
            values = _newton_collocation(problem, x, D, bc, values, s, m, q, precision + 8)
            px, pw, values_prev = x, w, values
            solution = BVPSolution(x, w, values, D, m, q, precision + 5, a, b)
            here = [solution.state(t) for t in checks]
            if previous is not None:
                size = max(abs(v) for st in here for v in st) or Num(1)
                gap = max(abs(u - v) for st, sp in zip(here, previous) for u, v in zip(st, sp))
                if gap <= size * Num(10) ** -(precision + 1):
                    return BVPSolution(x, w, values, D, m, q, precision, a, b)
            previous = here
    finally:
        Num.precision = old
    raise ArithmeticError(f"couldn't get the solution to {precision} digits: it may not "
                          f"be smooth, or the grid would need to be too fine")


def _newton_collocation(problem, x, D, bc, values, s, m, q, digits):
    """Newton's method for the grid values."""
    n1 = len(x)
    powers = [None, D]
    for k in range(2, q + 1):
        powers.append(_mat_mul(powers[-1], D))
    total = m * n1
    drop = [r * n1 + i for r in range(m)
            for i in list(range((q + 1) // 2)) + list(range(n1 - q // 2, n1))]
    last_change = None
    for _ in range(60):
        layers = [values] + [[_mat_vec(powers[k], comp) for comp in values] for k in range(1, q + 1)]
        residual, rows = [], []
        for i in range(n1):
            state = [layers[k][r][i] for k in range(q) for r in range(m)]
            F = problem.G(x[i], state)[s - m:]
            J = problem.jacobian(x[i], state)[s - m:]
            for r in range(m):
                residual.append(layers[q][r][i] - F[r])
                row = [Num(0)] * total
                for j in range(n1):
                    v = powers[q][i][j]
                    if v:
                        row[r * n1 + j] += v
                for k in range(q):
                    for r2 in range(m):
                        slope = J[r][k * m + r2]
                        if not slope:
                            continue
                        if k == 0:
                            row[r2 * n1 + i] -= slope
                        else:
                            for j in range(n1):
                                v = powers[k][i][j]
                                if v:
                                    row[r2 * n1 + j] -= slope * v
                rows.append(row)
        # boundary conditions replace the dropped rows
        ya = [layers[k][r][0] for k in range(q) for r in range(m)]
        yb = [layers[k][r][n1 - 1] for k in range(q) for r in range(m)]
        base, slopes = _bc_slopes(bc, ya, yb)
        if len(base) != s:
            raise ValueError(f"the conditions give {len(base)} equations, but {s} are needed")
        for idx, row_number in enumerate(drop):
            residual[row_number] = base[idx]
            row = [Num(0)] * total
            for side, end in ((0, 0), (1, n1 - 1)):
                for entry in range(s):
                    slope = slopes[side][entry][idx]
                    if not slope:
                        continue
                    k, r2 = divmod(entry, m)
                    if k == 0:
                        row[r2 * n1 + end] += slope
                    else:
                        for j in range(n1):
                            v = powers[k][end][j]
                            if v:
                                row[r2 * n1 + j] += slope * v
            rows[row_number] = row
        step = _FastLU(rows, Num.precision + 10).solve([-v for v in residual])
        flat = [v for comp in values for v in comp]
        flat = [u + d for u, d in zip(flat, step)]
        values = [flat[r * n1:(r + 1) * n1] for r in range(m)]
        size = max(abs(v) for v in flat) or Num(1)
        change = max(abs(d) for d in step) / size
        if change <= Num(10) ** -digits:
            return values
        if last_change is not None and change > 10 * last_change and _ > 20:
            break
        last_change = change
    raise ArithmeticError("Newton's method didn't converge: try giving a guess "
                          "for the solution")


def _shooting(problem, f, a, b, bc, s, m, q, precision, guess):
    """Guess the starting values, solve forward, adjust until bc holds."""
    left = getattr(bc, "left", None)
    known = {i: Num(v) for i, v in enumerate(left) if v is not None} if left else {}
    unknown = [i for i in range(s) if i not in known]
    if guess is not None:
        g0 = guess(a)
        g0 = list(g0) if isinstance(g0, Vector) else [Num(g0)]
        start = {i: (g0[i] if i < len(g0) else Num(0)) for i in unknown}
    else:
        start = {i: Num(0) for i in unknown}
    old = Num.precision
    digits = precision + 10
    Num.precision = digits + 10

    def residual(values):
        initial = [known.get(i, values.get(i)) for i in range(s)]
        sol = solve_ode(f, a, initial, precision=digits)
        yb = sol.state(b)
        if left:                         # the left values are built in already
            return [yb[i] - Num(v) for i, v in enumerate(bc.right) if v is not None], sol
        return bc(initial, yb), sol

    try:
        x = dict(start)
        for _ in range(50):
            r, sol = residual(x)
            r = [Num(v) for v in r]
            size = max([abs(v) for v in r] + [Num(0)])
            if size <= Num(10) ** -(precision + 5):
                break
            h = Num(10) ** -(digits // 2)
            cols = []
            for i in unknown:
                x2 = dict(x)
                x2[i] = x[i] + h * max(abs(x[i]), Num(1))
                r2, _ = residual(x2)
                cols.append([(Num(u) - v) / (x2[i] - x[i]) for u, v in zip(r2, r)])
            A = [[cols[j][k] for j in range(len(unknown))] for k in range(len(r))]
            if len(r) != len(unknown):
                raise ValueError(f"the conditions give {len(r)} equations for "
                                 f"{len(unknown)} unknown starting values")
            lu, order, _ = _lu(A)
            step = _lu_solve(lu, order, [-v for v in r])
            for i, d in zip(unknown, step):
                x[i] = x[i] + d
        else:
            raise ArithmeticError("shooting didn't converge: try a guess, or "
                                  "method='collocation'")
        initial = [known.get(i, x.get(i)) for i in range(s)]
    finally:
        Num.precision = old
    return solve_ode(f, a, initial, precision=precision)


# ---------------------------------------------------------------------------
# Partial differential equations
#
# u is represented by its values on a grid: Chebyshev points in each space
# variable, or equally spaced (Fourier) points where the problem is
# periodic. Derivatives of u come from differentiation matrices, so the
# PDE becomes equations for the grid values:
#   * steady problems: one system of equations, solved by Newton's method;
#   * time-dependent problems: a system of ODEs in time (the method of
#     lines), with the boundary conditions as algebraic equations, solved
#     with the Radau method.
# The grid is refined until the answer stops changing, so every digit
# returned is checked.
# ---------------------------------------------------------------------------

class _Condition:
    """A boundary condition: a*u + b*(du/dn) = g on one side."""

    def __init__(self, kind, a, b, g):
        self.kind, self.a, self.b, self.g = kind, a, b, g

    def __repr__(self):
        return f"<{self.kind} boundary condition>"


def dirichlet(g=0):
    """Boundary condition: u = g on that side. g is a number or a function
    of the same variables as u (with t first, for time-dependent problems)."""
    return _Condition("dirichlet", Num(1), Num(0), g)


def neumann(g=0):
    """Boundary condition: du/dn = g (the derivative across the side,
    pointing out of the region)."""
    return _Condition("neumann", Num(0), Num(1), g)


def robin(a, b, g=0):
    """Boundary condition: a*u + b*du/dn = g."""
    return _Condition("robin", Num(a), Num(b), g)


def periodic():
    """Boundary condition: u wraps around (put it on both opposite sides)."""
    return _Condition("periodic", None, None, None)


def _fourier(n, a, b):
    """n equally spaced points on [a, b) and the periodic differentiation matrix."""
    key = ("fourier", n, str(a), str(b), Num.precision)
    if key in _cheb_cache:
        return _cheb_cache[key]
    a, b = Num(a), Num(b)
    L = b - a
    x = [a + L * j / n for j in range(n)]
    pi = Num.pi()
    D = [[Num(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                k = i - j
                D[i][j] = pi / L * (-1) ** k * cos(pi * k / n) / sin(pi * k / n)
    result = (x, None, D)
    _cheb_cache[key] = result
    return result


def _periodic_interpolate(x, values, t, L):
    pi = Num.pi()
    top = bottom = 0
    for j, (xj, fj) in enumerate(zip(x, values)):
        gap = t - xj
        if not _primal(sin(pi * gap / L)):
            return fj
        q = (-1) ** j * cos(pi * gap / L) / sin(pi * gap / L)
        top = top + q * fj
        bottom = bottom + q
    return top / bottom


class _Grid:
    """A tensor grid over the domain, with derivative operators."""

    SIDES = (("left", "right"), ("bottom", "top"))

    def __init__(self, domain, sizes, periodic_dims):
        self.domain, self.sizes = domain, sizes
        self.dims = len(domain)
        self.axes = []                           # (points, weights, D, periodic)
        for d, ((a, b), n) in enumerate(zip(domain, sizes)):
            if d in periodic_dims:
                x, w, D = _fourier(n, a, b)
                self.axes.append((x, w, D, True))
            else:
                x, w, D = _chebyshev(n, a, b)
                self.axes.append((x, w, D, False))
        self.shape = [len(ax[0]) for ax in self.axes]
        self.points = []
        if self.dims == 1:
            self.points = [(x,) for x in self.axes[0][0]]
        else:
            self.points = [(x, y) for x in self.axes[0][0] for y in self.axes[1][0]]
        self.count = len(self.points)
        self._powers = {}

    def index(self, i, j=0):
        return i * (self.shape[1] if self.dims == 2 else 1) + j

    def power(self, d, k):
        """The k-th derivative matrix along axis d."""
        if (d, k) not in self._powers:
            D = self.axes[d][2]
            P = D if k == 1 else _mat_mul(self.power(d, k - 1), D)
            self._powers[(d, k)] = P
        return self._powers[(d, k)]

    def derivative(self, orders, U):
        """Apply d^a/dx^a d^b/dy^b to grid values U (a list)."""
        out = list(U)
        for d, k in enumerate(orders):
            if not k:
                continue
            P = self.power(d, k)
            if self.dims == 1:
                out = _mat_vec(P, out)
            elif d == 0:
                nx, ny = self.shape
                new = [Num(0)] * len(out)
                for j in range(ny):
                    col = [out[self.index(i, j)] for i in range(nx)]
                    res = _mat_vec(P, col)
                    for i in range(nx):
                        new[self.index(i, j)] = res[i]
                out = new
            else:
                nx, ny = self.shape
                new = [Num(0)] * len(out)
                for i in range(nx):
                    row = [out[self.index(i, j)] for j in range(ny)]
                    res = _mat_vec(P, row)
                    for j in range(ny):
                        new[self.index(i, j)] = res[j]
                out = new
        return out

    def operator_row(self, orders, point):
        """The row of the derivative operator at a grid point, as {column: value}."""
        if self.dims == 1:
            (i,) = point
            k = orders[0]
            if not k:
                return {i: Num(1)}
            P = self.power(0, k)
            return {j: v for j, v in enumerate(P[i]) if v}
        i, j = point
        ka, kb = orders
        rows_x = {i: Num(1)} if not ka else {a: v for a, v in enumerate(self.power(0, ka)[i]) if v}
        rows_y = {j: Num(1)} if not kb else {b: v for b, v in enumerate(self.power(1, kb)[j]) if v}
        return {self.index(a, b): va * vb for a, va in rows_x.items() for b, vb in rows_y.items()}

    def interpolate(self, U, where):
        """The value at a point (not necessarily on the grid)."""
        def along(d, values, t):
            x, w, D, per = self.axes[d]
            if per:
                a, b = self.domain[d]
                return _periodic_interpolate(x, values, t, Num(b) - Num(a))
            return _barycentric(x, w, values, t)
        if self.dims == 1:
            return along(0, U, where[0])
        nx, ny = self.shape
        lines = [along(1, [U[self.index(i, j)] for j in range(ny)], where[1]) for i in range(nx)]
        return along(0, lines, where[0])

    def boundary_points(self):
        """{grid index: (side name, axis, end)} for points on a non-periodic side.
        Corners go to the first axis."""
        out = {}
        for d in reversed(range(self.dims)):
            if self.axes[d][3]:
                continue
            n = self.shape[d]
            for end, name in ((0, self.SIDES[d][0]), (n - 1, self.SIDES[d][1])):
                for idx, pt in enumerate(self._grid_indices()):
                    if pt[d] == end:
                        out[idx] = (name, d, end)
        return out

    def _grid_indices(self):
        if self.dims == 1:
            return [(i,) for i in range(self.shape[0])]
        return [(i, j) for i in range(self.shape[0]) for j in range(self.shape[1])]


def _parse_key(names, key):
    """D("x", "x", "y") -> derivative orders per variable."""
    orders = [0] * len(names)
    for k in key:
        if k not in names:
            raise ValueError(f"D({', '.join(map(repr, key))}): {k!r} isn't one of {names}")
        orders[names.index(k)] += 1
    return tuple(orders)


class _PDEProblem:
    """The PDE on one grid: residuals, Jacobians, boundary rows."""

    def __init__(self, F, names, grid, conditions, time, order):
        self.F, self.names, self.grid = F, names, grid
        self.conditions, self.time, self.order = conditions, time, order
        self.keys = set()
        self.boundary = grid.boundary_points()
        self.boundary = {idx: info for idx, info in self.boundary.items()
                         if conditions.get(info[0]) is not None}

    def _g(self, condition, t, point):
        g = condition.g
        if callable(g):
            return Num(g(t, *point) if self.time else g(*point))
        return Num(g)

    def evaluate(self, t, U, slopes=False):
        """Residual of F at every grid point (u_t or u_tt for time problems,
        the equation itself for steady ones), and optionally its slopes
        with respect to u and each derivative D(...) used."""
        cache = {}

        def derivative_values(orders):
            if orders not in cache:
                cache[orders] = self.grid.derivative(orders, U)
            return cache[orders]

        values, partials = [], []
        for idx, point in enumerate(self.grid.points):
            def D(*key, idx=idx):
                orders = _parse_key(self.names, key)
                self.keys.add(orders)
                return derivative_values(orders)[idx]
            args = ([t] if self.time else []) + list(point)
            out = self.F(*args, U[idx], D)
            values.append(Num(out) if not isinstance(out, Num) else out)
            if slopes:
                row = {}
                for orders in [(0,) * self.grid.dims] + sorted(self.keys):
                    _Dual.count += 1
                    tag = _Dual.count

                    def Dd(*key, idx=idx, orders=orders, tag=tag):
                        o = _parse_key(self.names, key)
                        v = derivative_values(o)[idx]
                        return _Dual(tag, v, Num(1)) if o == orders else v
                    u = _Dual(tag, U[idx], Num(1)) if orders == (0,) * self.grid.dims else U[idx]
                    res = self.F(*args, u, Dd)
                    slope = _slope_of(res, tag)
                    if slope:
                        row[orders] = slope
                partials.append(row)
        return values, partials

    def boundary_residual(self, t, U):
        """The boundary conditions' residuals, at the boundary points."""
        out = {}
        normal_cache = {}
        for idx, (side, d, end) in self.boundary.items():
            c = self.conditions[side]
            point = self.grid.points[idx]
            value = c.a * U[idx] if c.a else Num(0)
            if c.b:
                orders = tuple(1 if k == d else 0 for k in range(self.grid.dims))
                if orders not in normal_cache:
                    normal_cache[orders] = self.grid.derivative(orders, U)
                sign = -1 if end == 0 else 1
                value += c.b * sign * normal_cache[orders][idx]
            out[idx] = value - self._g(c, t, point)
        return out

    def boundary_rows(self):
        """{boundary index: {column: value}} for the boundary conditions."""
        rows = {}
        for idx, (side, d, end) in self.boundary.items():
            c = self.conditions[side]
            row = {}
            if c.a:
                row[idx] = c.a
            if c.b:
                orders = tuple(1 if k == d else 0 for k in range(self.grid.dims))
                pt = self.grid._grid_indices()[idx]
                sign = -1 if end == 0 else 1
                for col, v in self.grid.operator_row(orders, pt).items():
                    row[col] = row.get(col, Num(0)) + c.b * sign * v
            rows[idx] = row
        return rows

    def jacobian_rows(self, partials):
        """d(residual)/dU for the interior equations."""
        rows = []
        pts = self.grid._grid_indices()
        for idx, part in enumerate(partials):
            row = {}
            for orders, slope in part.items():
                for col, v in self.grid.operator_row(orders, pts[idx]).items():
                    row[col] = row.get(col, Num(0)) + slope * v
            rows.append(row)
        return rows


def _dense(rows, n):
    out = []
    for r in rows:
        line = [Num(0)] * n
        for col, v in r.items():
            line[col] = v
        out.append(line)
    return out


class PDESolution:
    """The solution of a PDE, made by solve_pde().

        u(x, y)        for a steady problem
        u(t, x, y)     for a time-dependent one (t >= the start time)

    It works with integral(), find_root(), partial() and derivative().
    """

    def __init__(self, solver, names, time, precision, description):
        self._solver, self.names, self.time = solver, names, time
        self.precision, self.description = precision, description
        self.notes = []

    def __call__(self, *args):
        if any(isinstance(a, Expr) for a in args):
            raise _CantWrite
        expected = len(self.names) + (1 if self.time else 0)
        if len(args) != expected:
            raise TypeError(f"this solution takes {expected} numbers, not {len(args)}")
        return self._solver(args)

    def __repr__(self):
        note = (" Note: " + " ".join(self.notes)) if self.notes else ""
        formula = getattr(self, "formula", None)
        if formula is not None:
            return f"<solution of {self.description}: u = {formula}>{note}"
        return f"<solution of {self.description}>{note}"


def _pde_setup(F, domain, boundary, initial):
    """Sort out the variables, domain, conditions and time order."""
    if not callable(F):
        raise TypeError("the equation must be a function, like lambda x, y, u, D: ...")
    if isinstance(domain, (list, tuple)) and domain and not isinstance(domain[0], (list, tuple)):
        domain = [tuple(domain)]
    domain = [(Num(a), Num(b)) for a, b in domain]
    dims = len(domain)
    if dims not in (1, 2):
        raise ValueError("solve_pde handles 1 or 2 space variables (an interval or a "
                         "rectangle); 3 would need far too many grid points in pure Python")
    for a, b in domain:
        if not (a.is_real() and b.is_real() and a < b):
            raise ValueError("each part of the domain must be (low, high) with low < high")
    time = initial is not None
    names = _var_names(F)
    expected = dims + 2 + (1 if time else 0)
    if len(names) != expected:
        need = (["t"] if time else []) + ["x", "y"][:dims] + ["u", "D"]
        raise ValueError(f"the equation must take {expected} arguments: "
                         f"{', '.join(need)}" + ("" if time else
                         " (give initial values for a time-dependent problem)"))
    space = names[1:dims + 1] if time else names[:dims]
    # boundary conditions per side
    sides = [s for pair in _Grid.SIDES[:dims] for s in pair]
    conditions = {s: None for s in sides}
    for key, c in (boundary or {}).items():
        targets = sides if key == "all" else [key]
        for s_ in targets:
            if s_ not in conditions:
                raise ValueError(f"unknown side {key!r}; use {', '.join(sides)} or 'all'")
            if not isinstance(c, _Condition):
                c = dirichlet(c)
            conditions[s_] = c
    periodic_dims = set()
    for d in range(dims):
        lo, hi = _Grid.SIDES[d]
        kinds = [conditions[lo] and conditions[lo].kind, conditions[hi] and conditions[hi].kind]
        if "periodic" in kinds:
            if kinds != ["periodic", "periodic"]:
                raise ValueError(f"periodic must be on both {lo} and {hi}")
            periodic_dims.add(d)
            conditions[lo] = conditions[hi] = None
    order = 0
    if time:
        initial = list(initial) if isinstance(initial, (list, tuple)) else [initial]
        order = len(initial)
        if order not in (1, 2):
            raise ValueError("initial must be u at the start (for u_t = ...), or "
                             "[u, u_t] (for u_tt = ...)")
    return domain, dims, time, space, conditions, periodic_dims, initial, order


def _classify(problem, sample_U, t):
    """Check the type of a second-order equation against the problem given."""
    values, partials = problem.evaluate(t, sample_U, slopes=True)
    dims = problem.grid.dims
    mid = len(partials) // 2
    part = partials[mid]
    if dims == 1:
        A = part.get((2,), Num(0))
        B, C = Num(0), Num(0)
    else:
        A, B, C = part.get((2, 0), Num(0)), part.get((1, 1), Num(0)), part.get((0, 2), Num(0))
    return A, B, C


# ---------------------------------------------------------------------------
# Separation of variables: Fourier series solutions of the classic problems
#
#   heat     u_t  = k u_xx     on an interval
#   wave     u_tt = k u_xx     on an interval
#   Laplace  u_xx + u_yy = 0   on a rectangle
#
# with zero Dirichlet ends (sine series), zero Neumann ends (cosine series)
# or periodic ends (full Fourier series), and for Laplace any Dirichlet
# values on the four sides. The coefficients are integrals, worked out with
# integral(); the series is summed until its terms stop mattering.
# ---------------------------------------------------------------------------

def _pde_formula(F, dims, time):
    """F written out with D(...) as extra variables: (tree, {orders: var index})."""
    keys = {}
    first = (1 if time else 0) + dims + 1

    def D(*key):
        names = ["x", "y"][:dims]
        orders = [0] * dims
        for k in key:
            orders[_pde_formula.names.index(k)] += 1
        orders = tuple(orders)
        if orders not in keys:
            keys[orders] = first + len(keys)
        return Expr("x", keys[orders])
    args = [Expr("x", i) for i in range(first)]
    _tracing[0] += 1
    try:
        tree = _as_expr(F(*args, D))
    except Exception:
        return None, None
    finally:
        _tracing[0] -= 1
    return (_simplify(tree) if tree is not None else None), keys


def _single_term(tree, var):
    """k if tree is k * (variable var), else None."""
    terms = _terms(tree, {})
    if len(terms) != 1:
        return None
    (c, f), = terms.values()
    if len(f) != 1:
        return None
    (b, p), = f.values()
    if b.op == "x" and b.args[0] == var and p == 1:
        return c[0] / c[1]
    return None


def _zero_condition(c, kind):
    return c is not None and c.kind == kind and not callable(c.g) and not Num(c.g)


class _Series:
    """Fourier modes on [a, b] and the coefficients of a function in them."""

    def __init__(self, kind, a, b, precision):
        self.kind, self.a, self.b, self.L = kind, a, b, b - a
        self.precision = precision
        self.cache = {}

    def modes(self):
        """(n, 'sin' or 'cos') in order."""
        n = 0 if self.kind != "sin" else 1
        while True:
            if self.kind == "sin":
                yield n, "sin"
            elif self.kind == "cos":
                yield n, "cos"
            else:
                yield n, "cos"
                if n:
                    yield n, "sin"
            n += 1

    def frequency(self, n):
        return (2 if self.kind == "periodic" else 1) * Num.pi() * n / self.L

    def basis(self, mode, x):
        n, kind = mode
        w = self.frequency(n) * (x - self.a)
        return sin(w) if kind == "sin" else cos(w)

    def coefficient(self, f, mode, tag):
        key = (tag, mode)
        if key not in self.cache:
            n, kind = mode
            if not callable(f):
                value = Num(f)
                f_ = lambda x: value
            else:
                f_ = f
            scale = (1 if n == 0 else 2) / self.L
            self.cache[key] = scale * integral(self.a, self.b,
                                               lambda x: f_(x) * self.basis(mode, x),
                                               precision=self.precision + 5)
        return self.cache[key]


def _series_pde(F, domain, dims, time, conditions, periodic_dims, initial, order, precision):
    """A SeriesSolution if the problem is one of the classic ones, else None."""
    _pde_formula.names = ["x", "y"][:dims]
    tree, keys = _pde_formula(F, dims, time)
    if tree is None:
        return None
    if time and dims == 1:
        if (2,) not in keys:
            return None
        k = _single_term(tree, keys[(2,)])
        if k is None or not k.is_real() or k <= 0:
            return None
        if 0 in periodic_dims:
            kind = "periodic"
        elif _zero_condition(conditions["left"], "dirichlet") and _zero_condition(conditions["right"], "dirichlet"):
            kind = "sin"
        elif _zero_condition(conditions["left"], "neumann") and _zero_condition(conditions["right"], "neumann"):
            kind = "cos"
        else:
            return None
        (a, b), = domain
        return _EvolutionSeries(_Series(kind, a, b, precision), k, initial, order, precision)
    if not time and dims == 2 and not periodic_dims:
        kx, ky = keys.get((2, 0)), keys.get((0, 2))
        if kx is None or ky is None or len(keys) != 2:
            return None
        terms = _terms(tree, {})
        if len(terms) != 2:
            return None
        coefs = {}
        for c, f in terms.values():
            if len(f) != 1:
                return None
            (b_, p), = f.values()
            if b_.op != "x" or p != 1:
                return None
            coefs[b_.args[0]] = c[0] / c[1]
        if set(coefs) != {kx, ky} or coefs[kx] != coefs[ky]:
            return None
        if any(conditions[s] is None or conditions[s].kind != "dirichlet"
               for s in ("left", "right", "bottom", "top")):
            return None
        return _LaplaceSeries(domain, conditions, precision)
    return None


class _EvolutionSeries:
    """Heat (order 1) or wave (order 2) equation as a Fourier series."""

    def __init__(self, series, k, initial, order, precision):
        self.s, self.k, self.initial, self.order = series, k, initial, order
        self.precision = precision

    def time_part(self, mode, t):
        """(factor for the u coefficient, factor for the u_t coefficient)."""
        lam = self.s.frequency(mode[0]) ** 2
        if self.order == 1:
            return exp(-self.k * lam * t), Num(0)
        w = sqrt(self.k * lam)
        if not w:
            return Num(1), t
        return cos(w * t), sin(w * t) / w

    def value(self, t, x):
        if not t and self.order >= 1:
            f = self.initial[0]
            return Num(f(x) if callable(f) else f)
        total, quiet, scale = Num(0), 0, Num(0)
        tiny = Num(10) ** -(self.precision + 3)
        for count, mode in enumerate(self.s.modes()):
            a_, b_ = self.time_part(mode, t)
            term = self.s.coefficient(self.initial[0], mode, 0) * a_
            if self.order == 2 and b_:
                term += self.s.coefficient(self.initial[1], mode, 1) * b_
            term *= self.s.basis(mode, x)
            total += term
            scale = max(scale, abs(term), abs(total))
            # stop once the terms are tiny and the time factors say they'll stay tiny
            if abs(term) <= tiny * max(scale, Num(1)):
                quiet += 1
            else:
                quiet = 0
            if quiet >= 8 and (self.order == 1 and abs(a_) <= tiny or quiet >= 12):
                return total
            if count > 400:
                raise ArithmeticError("the Fourier series converges too slowly here "
                                      "(the initial values may not be smooth, or may not "
                                      "match the boundary conditions)")

    def formula(self, names):
        """The series written out, when it ends after a few terms."""
        t, x = Expr("x", 0), Expr("x", 1)
        terms, zeros = [], 0
        for count, mode in enumerate(self.s.modes()):
            c0 = self.s.coefficient(self.initial[0], mode, 0)
            c1 = self.s.coefficient(self.initial[1], mode, 1) if self.order == 2 else Num(0)
            if abs(c0) + abs(c1) <= Num(10) ** -(self.precision + 2):
                zeros += 1
                if zeros >= 12:
                    break
                continue
            zeros = 0
            terms.append((mode, c0, c1))
            if count > 40:
                return None
        n_term = []
        L, a = self.s.L, self.s.a
        exact = Num.precision - 5            # domain and k are exact inputs
        p, show = self.precision + 3, self.precision

        def nice(v):
            return _nice(v, p, show)
        for (n, kind), c0, c1 in terms:
            w_val = self.s.frequency(n)
            ratio = _fraction_near(w_val / Num.pi(), exact)
            if ratio is not None:            # a rational multiple of pi
                w = _s_mul(_s_div(_K(ratio[0]), _K(ratio[1])), Expr("pi"))
            else:
                w = _nice(w_val, exact)
            space = _call(kind, _s_mul(w, _s_sub(x, _nice(a, exact)))) if n else _K(1)
            lam = _s_pow(w, _K(2))
            if self.order == 1:
                timef = _call("exp", _s_neg(_s_mul(_s_mul(_nice(self.k, exact), lam), t))) if n else _K(1)
                piece = _s_mul(nice(c0), timef)
            else:
                omega = _s_mul(_call("sqrt", _nice(self.k, exact)), w)
                if n:
                    piece = _s_add(_s_mul(nice(c0), _call("cos", _s_mul(omega, t))),
                                   _s_div(_s_mul(nice(c1), _call("sin", _s_mul(omega, t))), omega))
                else:
                    piece = _s_add(nice(c0), _s_mul(nice(c1), t))
            n_term.append(_s_mul(piece, space))
        total = _K(0)
        for p in n_term:
            total = _s_add(total, p)
        return _Formula(_simplify(total), names)


class _LaplaceSeries:
    """Laplace's equation on a rectangle, one sine series per side."""

    def __init__(self, domain, conditions, precision):
        (self.a, self.b), (self.c, self.d) = domain
        self.conditions, self.precision = conditions, precision
        self.x_series = _Series("sin", self.a, self.b, precision)
        self.y_series = _Series("sin", self.c, self.d, precision)

    def _g(self, side):
        g = self.conditions[side].g
        if callable(g):
            if side in ("bottom", "top"):
                y = self.c if side == "bottom" else self.d
                return lambda x: g(x, y)
            x = self.a if side == "left" else self.b
            return lambda y: g(x, y)
        return Num(g)

    @staticmethod
    def _ratio(alpha, beta):
        """sinh(alpha)/sinh(beta) for 0 <= alpha <= beta, without overflow."""
        if not alpha:
            return Num(0)
        return exp(alpha - beta) * (1 - exp(-2 * alpha)) / (1 - exp(-2 * beta))

    def value(self, x, y):
        a, b, c, d = self.a, self.b, self.c, self.d
        for side, test in (("left", x == a), ("right", x == b), ("bottom", y == c), ("top", y == d)):
            if test:
                g = self._g(side)
                return Num(g(y if side in ("left", "right") else x) if callable(g) else g)
        Lx, Ly = b - a, d - c
        total = Num(0)
        tiny = Num(10) ** -(self.precision + 3)
        for side in ("bottom", "top", "left", "right"):
            g = self._g(side)
            if not callable(g) and not g:
                continue
            series = self.x_series if side in ("bottom", "top") else self.y_series
            quiet, scale = 0, Num(0)
            for n in range(1, 2000):
                mode = (n, "sin")
                coef = series.coefficient(g, mode, side)
                w = Num.pi() * n
                if side == "bottom":
                    prof = self._ratio(w * (d - y) / Lx, w * Ly / Lx)
                    term = coef * prof * series.basis(mode, x)
                elif side == "top":
                    prof = self._ratio(w * (y - c) / Lx, w * Ly / Lx)
                    term = coef * prof * series.basis(mode, x)
                elif side == "left":
                    prof = self._ratio(w * (b - x) / Ly, w * Lx / Ly)
                    term = coef * prof * series.basis(mode, y)
                else:
                    prof = self._ratio(w * (x - a) / Ly, w * Lx / Ly)
                    term = coef * prof * series.basis(mode, y)
                total += term
                scale = max(scale, abs(term))
                if prof <= tiny * Num("1e-3") and abs(term) <= tiny * max(scale, Num(1)):
                    quiet += 1
                    if quiet >= 3:
                        break
                if n > 300:
                    raise ArithmeticError("this point is too close to the edge for the "
                                          "series to converge quickly")
        return total


def _series_solution(series, names, time, precision, label):
    def value(args):
        saved = Num.precision
        Num.precision = precision + 15
        try:
            if any(isinstance(v, _Dual) for v in args):
                raise TypeError("use the numeric solver for derivatives of this solution")
            nums = [Num(v) for v in args]
            if time:
                if nums[0] < 0:
                    raise ValueError("t must be at least the start time")
                v = series.value(*nums)
            else:
                v = series.value(*nums)
        finally:
            Num.precision = saved
        return _round_to(v, abs(v) + Num(10) ** -(precision + 3), precision)
    solution = PDESolution(value, names, time, precision, label)
    return solution


def solve_pde(F, domain, boundary=None, initial=None, precision=10, t0=0):
    """Solve a partial differential equation on an interval or a rectangle.

    The equation is a function that gets the variables, u, and D, where
    D("x") is du/dx, D("x", "x") is d2u/dx2, D("x", "y") is d2u/dxdy, ...

    Steady problems (no initial values): the function returns an expression
    that must be 0, and boundary conditions fix u on every side.

        # Laplace's equation on the unit square, u = x*y on the edges
        u = solve_pde(lambda x, y, u, D: D("x", "x") + D("y", "y"),
                      [(0, 1), (0, 1)], boundary={"all": lambda x, y: x*y})
        u(0.3, 0.6)

    Time-dependent problems: give initial values, and the function returns
    u_t (or u_tt, when initial is [u, u_t]):

        # heat equation u_t = u_xx, u(0, x) = sin(pi x), u = 0 at both ends
        u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1),
                      boundary={"all": 0}, initial=lambda x: sin(pi()*x))
        u(0.1, 0.5)            # exp(-pi**2/10)

        # wave equation u_tt = u_xx
        u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1), boundary={"all": 0},
                      initial=[lambda x: sin(pi()*x), 0])

    domain is (a, b) for one space variable or [(a, b), (c, d)] for two.
    boundary maps sides ("left", "right" for x; "bottom", "top" for y; or
    "all") to a condition: a number or function (u equals it), or
    dirichlet(g), neumann(g), robin(a, b, g), periodic(). Functions get the
    same variables as u (t first for time-dependent problems). Leave a side
    out where no condition belongs (like the outflow side of u_t = -u_x).

    precision is the number of digits wanted (10 by default; PDEs are slow
    in pure Python, especially with two space variables).
    """
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    domain, dims, time, space, conditions, periodic_dims, initial, order = \
        _pde_setup(F, domain, boundary, initial)
    t0 = Num(t0)
    # the classic problems have exact Fourier series solutions
    old = Num.precision
    Num.precision = precision + 15
    try:
        series = None if t0 else _series_pde(F, domain, dims, time, conditions,
                                              periodic_dims, initial, order, precision)
    except Exception:
        series = None
    finally:
        Num.precision = old
    if series is not None:
        names = ["t"] + space if time else space
        if time:
            label = ("the heat equation" if order == 1 else "the wave equation") + \
                    f" in t, {space[0]}, by Fourier series"
        else:
            label = f"Laplace's equation on a rectangle in {', '.join(space)}, by Fourier series"
        solution = _series_solution(series, space, time, precision, label)
        solution.formula = None
        if time:
            Num.precision = precision + 15
            try:
                solution.formula = series.formula(names)
            except Exception:
                solution.formula = None
            finally:
                Num.precision = old
        return solution
    if time:
        return _time_pde(F, domain, dims, space, conditions, periodic_dims,
                         initial, order, precision, t0)
    return _steady_pde(F, domain, dims, space, conditions, periodic_dims, precision)


def _check_points(domain):
    pts = []
    fractions = [Num("0.23"), Num("0.51"), Num("0.78")]
    if len(domain) == 1:
        (a, b), = domain
        return [(a + (b - a) * f,) for f in fractions]
    (a, b), (c, d) = domain
    return [(a + (b - a) * f, c + (d - c) * g) for f in fractions for g in fractions[::2]]


def _grid_sizes(dims, precision):
    """The sequence of grid sizes to try."""
    if dims == 1:
        return [8, 12, 16, 24, 32, 48, 64, 96]
    return [6, 8, 10, 12, 16, 20, 24]


def _steady_pde(F, domain, dims, space, conditions, periodic_dims, precision):
    old = Num.precision
    wp = precision + 15
    previous = None
    checks = _check_points(domain)
    warned = []
    try:
        U_prev, grid_prev = None, None
        for n in _grid_sizes(dims, precision):
            Num.precision = wp + 4 * _digits(n)
            sizes = [n + (n % 2 if d in periodic_dims else 0) for d in range(dims)]
            grid = _Grid(domain, sizes, periodic_dims)
            problem = _PDEProblem(F, space, grid, conditions, False, 0)
            if U_prev is None:
                U = [Num(0)] * grid.count
            else:
                U = [grid_prev.interpolate(U_prev, pt) for pt in grid.points]
            U = _newton_pde(problem, U, precision + 8)
            if not warned:
                A, B, C = _classify(problem, U, None)
                if dims == 2 and (B * B - 4 * A * C).real >= 0 and (A or B or C):
                    raise ValueError("this equation isn't elliptic (B**2 - 4AC >= 0), so "
                                     "boundary values on every side don't determine a "
                                     "solution: it should be a time-dependent problem")
                warned.append(True)
            here = [grid.interpolate(U, pt) for pt in checks]
            if previous is not None:
                size = max(abs(v) for v in here) or Num(1)
                if max(abs(a - b) for a, b in zip(here, previous)) <= size * Num(10) ** -(precision + 1):
                    break
            previous, U_prev, grid_prev = here, U, grid
        else:
            raise ArithmeticError(f"couldn't get the solution to {precision} digits: it may "
                                  f"not be smooth (a corner where the boundary values don't "
                                  f"match, say), or need a finer grid than is practical")
    finally:
        Num.precision = old
    final_grid, final_U = grid, U

    def value(args):
        saved = Num.precision
        Num.precision = precision + 15
        try:
            for (a, b), v in zip(domain, args):
                if not (a <= _primal(Num(v)) <= b):
                    raise ValueError(f"{_primal(v)} is outside the domain")
            v = final_grid.interpolate(final_U, [x if isinstance(x, _Dual) else Num(x) for x in args])
        finally:
            Num.precision = saved
        return _round_to(v, abs(v) + Num(10) ** -(precision + 3), precision) if isinstance(v, Num) else v
    names = ", ".join(space)
    return PDESolution(value, space, False, precision,
                       f"a steady PDE in {names} on a {final_grid.shape} grid")


def _newton_pde(problem, U, digits):
    n = problem.grid.count
    last = None
    for it in range(40):
        values, partials = problem.evaluate(None, U, slopes=True)
        rows = problem.jacobian_rows(partials)
        residual = list(values)
        brows = problem.boundary_rows()
        bres = problem.boundary_residual(None, U)
        for idx in problem.boundary:
            rows[idx] = brows[idx]
            residual[idx] = bres[idx]
        step = _FastLU(_dense(rows, n), Num.precision + 10).solve([-v for v in residual])
        U = [u + d for u, d in zip(U, step)]
        size = max(abs(v) for v in U) or Num(1)
        change = max(abs(d) for d in step) / size
        if change <= Num(10) ** -digits:
            return U
        if last is not None and change > last and it > 10:
            break
        last = change
    raise ArithmeticError("Newton's method didn't converge for this PDE")


class _MethodOfLines:
    """The PDE on a grid as a system of ODEs (with algebraic boundary rows),
    in the form the Radau engine wants: G(t, Y), jacobian(t, Y), mass."""

    def __init__(self, problem, order):
        self.problem, self.order = problem, order
        n = problem.grid.count
        self.n = n
        size = n * order
        self.mass = [[Num(0)] * size for _ in range(size)]
        for i in range(size):
            if not (i < n and i in problem.boundary):
                self.mass[i][i] = Num(1)

    def G(self, t, Y):
        n, p = self.n, self.problem
        U = Y[:n]
        values, _ = p.evaluate(t, U)
        bres = p.boundary_residual(t, U)
        if self.order == 1:
            out = list(values)
            for idx in p.boundary:
                out[idx] = -bres[idx]
            return out
        V = Y[n:]
        top = list(V)
        for idx in p.boundary:
            top[idx] = -bres[idx]
        bottom = [Num(0) if idx in p.boundary else values[idx] for idx in range(n)]
        return top + bottom

    def jacobian(self, t, Y):
        n, p = self.n, self.problem
        U = Y[:n]
        _, partials = p.evaluate(t, U, slopes=True)
        rows = p.jacobian_rows(partials)
        brows = p.boundary_rows()
        size = n * self.order
        J = [[Num(0)] * size for _ in range(size)]
        if self.order == 1:
            for i in range(n):
                source = brows[i] if i in p.boundary else rows[i]
                sign = -1 if i in p.boundary else 1
                for col, v in source.items():
                    J[i][col] = sign * v
            return J
        for i in range(n):
            if i in p.boundary:
                for col, v in brows[i].items():
                    J[i][col] = -v
            else:
                J[i][n + i] = Num(1)
                for col, v in rows[i].items():
                    J[n + i][col] = v
        return J


def _time_pde(F, domain, dims, space, conditions, periodic_dims, initial, order,
              precision, t0):
    """Method of lines, on a sequence of grids until they agree."""
    levels = {}                    # grid size -> (grid, track)
    sizes = _grid_sizes(dims, precision)
    notes = []

    def level(k):
        if k in levels:
            return levels[k]
        n = sizes[k]
        Num.precision = precision + 15 + 4 * _digits(n)
        gs = [n + (n % 2 if d in periodic_dims else 0) for d in range(dims)]
        grid = _Grid(domain, gs, periodic_dims)
        problem = _PDEProblem(F, space, grid, conditions, True, order)
        U0 = [Num(initial[0](*pt) if callable(initial[0]) else initial[0]) for pt in grid.points]
        if k == 0:
            A, B, C = _classify(problem, U0, t0)
            definite = (A.real > 0) if dims == 1 else (A.real > 0 and (4 * A * C - B * B).real > 0)
            if (A or B or C) and not definite:
                kind = "u_t" if order == 1 else "u_tt"
                raise ValueError(f"this problem is ill-posed: with {kind} = ... the "
                                 f"second-derivative terms must have positive coefficients "
                                 f"(like the heat or wave equation), or small errors blow up")
        # make the starting values satisfy the boundary conditions
        bres = problem.boundary_residual(t0, U0)
        worst = max([abs(v) for v in bres.values()] + [Num(0)])
        if worst > Num(10) ** -(precision) * (max(abs(v) for v in U0) or 1):
            if k == 0:
                notes.append("the initial values don't match the boundary conditions, "
                             "so the solution isn't smooth at the start; accuracy near "
                             "t = 0 may be limited.")
            brows = problem.boundary_rows()
            bidx = sorted(problem.boundary)
            A_ = [[brows[i].get(j, Num(0)) for j in bidx] for i in bidx]
            rhs = [-bres[i] for i in bidx]
            lu, ord_, _ = _lu(A_)
            fix = _lu_solve(lu, ord_, rhs)
            for i, d in zip(bidx, fix):
                U0[i] += d
        Y0 = list(U0)
        if order == 2:
            Y0 += [Num(initial[1](*pt) if callable(initial[1]) else initial[1]) for pt in grid.points]
        mol = _MethodOfLines(problem, order)
        engine_problem = mol
        engine_problem.t0 = t0
        track = _PDETrack(mol, Y0, t0, precision + 15 + 4 * _digits(n), precision + 3)
        levels[k] = (grid, track)
        return levels[k]

    def value(args):
        t, where = Num(_primal(args[0])), args[1:]
        if isinstance(args[0], _Dual):
            raise TypeError("derivatives in t of a PDE solution aren't supported; "
                            "use partial() in the space variables")
        if t < t0:
            raise ValueError(f"t must be at least the start time {t0}")
        for (a, b), v in zip(domain, where):
            if not (a <= _primal(Num(v)) <= b):
                raise ValueError(f"{_primal(v)} is outside the domain")
        saved = Num.precision
        try:
            previous = None
            for k in range(len(sizes)):
                grid, track = level(k)
                Num.precision = track.wp
                Y = track.state(t)
                U = Y[:grid.count]
                v = grid.interpolate(U, [x if isinstance(x, _Dual) else Num(x) for x in where])
                if previous is not None:
                    pv, pc = _primal(v), _primal(previous)
                    size = max(abs(pv), Num(10) ** -(precision + 3))
                    if abs(pv - pc) <= size * Num(10) ** -(precision + 1):
                        break
                previous = v
            else:
                raise ArithmeticError(f"couldn't get the solution to {precision} digits: "
                                      f"it may not be smooth, or need a finer grid "
                                      f"than is practical")
        finally:
            Num.precision = saved
        if isinstance(v, Num):
            return _round_to(v, abs(v) + Num(10) ** -(precision + 3), precision)
        return v

    kind = "u_t" if order == 1 else "u_tt"
    solution = PDESolution(value, space, True, precision,
                           f"a time-dependent PDE ({kind} = ...) in t, {', '.join(space)}")
    solution.notes = notes
    old = Num.precision
    try:
        level(0)                       # set up now, so problems show up early
    finally:
        Num.precision = old
    solution.notes = notes
    return solution


class _PDETrack:
    """Time stepping of the method-of-lines system on one grid."""

    def __init__(self, mol, Y0, t0, wp, digits):
        self.mol, self.t0, self.wp = mol, t0, wp
        self.engine = _StiffEngine(mol, wp, digits, mass=mol.mass)
        self.steps = [(t0, Y0)]

    def state(self, t):
        here, Y = self.steps[-1]
        for i, (ts, Ys) in enumerate(self.steps):
            if ts == t:
                return Ys
            if ts > t:
                here, Y = self.steps[i - 1]
                saved = self.engine.h
                while here != t:
                    seg = self.engine.step(here, Y, 1, t)
                    here, Y = seg.t1, seg.y1
                self.engine.h = saved
                return Y
        while here != t:
            seg = self.engine.step(here, Y, 1, t)
            here, Y = seg.t1, seg.y1
            self.steps.append((here, Y))
        return Y


# ---------------------------------------------------------------------------
# Linear algebra
#
# Rank, spans and bases need to decide when a number "is zero". With exact
# inputs (whole numbers, short decimals) the arithmetic is exact and there's
# no doubt; with inputs like 1/3 that were rounded, anything below
# 10**-(precision - 10) times the size of the matrix counts as zero. Work is
# done with extra digits and rounded back at the end.
# ---------------------------------------------------------------------------

def _guarded(extra=20):
    """Decorator: run with extra working digits, round results back."""
    def wrap(fn):
        def inner(*args, **kwargs):
            old = Num.precision
            Num.precision = old + extra
            try:
                result = fn(*args, **kwargs)
            finally:
                Num.precision = old
            return _round_all(result)
        inner.__name__, inner.__doc__ = fn.__name__, fn.__doc__
        return inner
    return wrap


def _round_all(x):
    """Round numbers inside results to the current precision; tiny parts
    next to the whole become 0."""
    if isinstance(x, Num):
        return x + 0
    if isinstance(x, Vector):
        size = max([abs(c) for c in x] + [Num(0)])
        return Vector([_clean(c, size) for c in x])
    if isinstance(x, Matrix):
        size = max([abs(c) for r in x.entries for c in r] + [Num(0)])
        return Matrix([[_clean(c, size) for c in r] for r in x.entries])
    if isinstance(x, tuple):
        return tuple(_round_all(v) for v in x)
    if isinstance(x, list):
        return [_round_all(v) for v in x]
    if isinstance(x, Subspace):
        return Subspace(_round_all(x.basis), x.n, _ready=True)
    return x


def _clean(c, size):
    if not isinstance(c, Num):
        return c
    if size and abs(c) <= size * Num(10) ** -(Num.precision - 3):
        return Num(0)
    return _round_to(c, size or abs(c), Num.precision)


def _tolerance(scale):
    return (scale or Num(1)) * Num(10) ** -(Num.precision - 30)


def _as_matrix(A):
    if isinstance(A, Matrix):
        return A
    if isinstance(A, (list, tuple)) and A and isinstance(A[0], Vector):
        return Matrix.from_columns(*A)
    return Matrix(A)


def _vectors(vectors):
    """A list of Vectors from vectors, a list of them, or a Matrix's columns."""
    if len(vectors) == 1 and isinstance(vectors[0], Matrix):
        A = vectors[0]
        return [A.column(j) for j in range(A.shape[1])]
    if len(vectors) == 1 and isinstance(vectors[0], (list, tuple)) and vectors[0] \
            and isinstance(vectors[0][0], (Vector, list, tuple)):
        vectors = vectors[0]
    out = [v if isinstance(v, Vector) else Vector(v) for v in vectors]
    if out and any(len(v) != len(out[0]) for v in out):
        raise ValueError("all the vectors need the same number of parts")
    return out


def _rref_raw(rows, tol=None):
    """Row reduce a list of lists in place; returns pivot columns."""
    m = len(rows)
    n = len(rows[0]) if rows else 0
    scale = max([abs(v) for r in rows for v in r] + [Num(0)])
    tol = _tolerance(scale) if tol is None else tol
    pivots = []
    r = 0
    for c in range(n):
        if r == m:
            break
        p = max(range(r, m), key=lambda i: abs(rows[i][c]))
        if abs(rows[p][c]) <= tol:
            for i in range(r, m):
                rows[i][c] = Num(0)
            continue
        rows[r], rows[p] = rows[p], rows[r]
        pivot = rows[r][c]
        rows[r] = [v / pivot for v in rows[r]]
        for i in range(m):
            if i != r and rows[i][c]:
                f = rows[i][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        pivots.append(c)
        r += 1
    for i in range(m):
        rows[i] = [Num(0) if abs(v) <= tol else v for v in rows[i]]
    return pivots


@_guarded()
def rref(A):
    """Reduced row echelon form: (R, pivot columns).

        R, pivots = rref(Matrix([[1, 2, 3], [2, 4, 7]]))
    """
    A = _as_matrix(A)
    rows = [list(r) for r in A.entries]
    pivots = _rref_raw(rows)
    return Matrix(rows), pivots


def rank(A):
    """The rank: the number of independent rows (or columns)."""
    return len(rref(A)[1])


def nullity(A):
    """The dimension of the null space: columns minus rank."""
    return _as_matrix(A).shape[1] - rank(A)


def _null_basis(A, tol=None):
    rows = [list(r) for r in A.entries]
    pivots = _rref_raw(rows, tol)
    n = A.shape[1]
    free = [j for j in range(n) if j not in pivots]
    out = []
    for f in free:
        v = [Num(0)] * n
        v[f] = Num(1)
        for i, p in enumerate(pivots):
            v[p] = -rows[i][f]
        out.append(Vector(v))
    return out


@_guarded()
def null_space(A):
    """The null space (kernel) of A: all x with A x = 0, as a Subspace."""
    A = _as_matrix(A)
    return Subspace(_null_basis(A), A.shape[1], _ready=True)


@_guarded()
def column_space(A):
    """The column space (image) of A, as a Subspace."""
    A = _as_matrix(A)
    rows = [list(r) for r in A.entries]
    pivots = _rref_raw(rows)
    return Subspace([A.column(j) for j in pivots], A.shape[0], _ready=True)


@_guarded()
def row_space(A):
    """The row space of A, as a Subspace."""
    A = _as_matrix(A)
    rows = [list(r) for r in A.entries]
    pivots = _rref_raw(rows)
    return Subspace([Vector(rows[i]) for i in range(len(pivots))], A.shape[1], _ready=True)


@_guarded()
def left_null_space(A):
    """All y with y A = 0 (the null space of the transpose), as a Subspace."""
    A = _as_matrix(A)
    return Subspace(_null_basis(A.T), A.shape[0], _ready=True)


# ---------------------------------------------------------------------------
# Spans and subspaces
# ---------------------------------------------------------------------------

class Subspace:
    """A subspace: the span of some vectors.

        S = span(Vector(1, 0, 1), Vector(0, 1, 1), Vector(1, 1, 2))
        S.dim                    # 2
        S.basis                  # an independent list of vectors
        Vector(2, 3, 5) in S     # True
        S.coordinates(v)         # v in terms of S.basis
        S.project(v)             # the closest vector in S
        S.complement()           # the orthogonal complement
        S + T, S & T             # sum and intersection
        S == T                   # the same subspace?
    """

    def __init__(self, vectors, n=None, _ready=False):
        vectors = _vectors(vectors) if not _ready else list(vectors)
        if n is None:
            if not vectors:
                raise ValueError("an empty span needs its dimension n")
            n = len(vectors[0])
        self.n = n
        if _ready:
            self.basis = vectors
        else:
            old = Num.precision
            Num.precision = old + 20
            try:
                self.basis = _independent_subset(vectors)
            finally:
                Num.precision = old

    @property
    def dim(self):
        return len(self.basis)

    def __len__(self):
        return self.dim

    def __iter__(self):
        return iter(self.basis)

    def __repr__(self):
        if not self.basis:
            return f"<the zero subspace of {self.n}-space>"
        return (f"<{self.dim}-dimensional subspace of {self.n}-space, spanned by "
                f"{', '.join(map(str, self.basis))}>")

    def matrix(self):
        """The basis vectors as the columns of a matrix."""
        return Matrix.from_columns(*self.basis) if self.basis else Matrix.zeros(self.n, 1)

    def __contains__(self, v):
        v = v if isinstance(v, Vector) else Vector(v)
        return linear_combination(v, self.basis) is not None if self.basis else not any(v)

    def coordinates(self, v):
        """The coefficients that make v out of the basis (an error if v isn't in it)."""
        c = linear_combination(v, self.basis)
        if c is None:
            raise ValueError(f"{v} isn't in this subspace")
        return c

    def orthonormal_basis(self):
        return gram_schmidt(self.basis)

    def project(self, v):
        """The orthogonal projection of v onto the subspace."""
        return project(v, self)

    def complement(self):
        """The orthogonal complement: everything perpendicular to the subspace."""
        return orthogonal_complement(self)

    def __add__(self, other):
        return Subspace(self.basis + other.basis, self.n) if (self.basis or other.basis) \
            else Subspace([], self.n, _ready=True)

    def __and__(self, other):
        """The intersection."""
        if not self.basis or not other.basis:
            return Subspace([], self.n, _ready=True)
        M = Matrix.from_columns(*(self.basis + [-v for v in other.basis]))
        coefficient_sets = null_space(M).basis
        vectors = []
        for c in coefficient_sets:
            v = self.basis[0] * c[0]
            for b, k in zip(self.basis[1:], c.parts[1:len(self.basis)]):
                v = v + b * k
            vectors.append(v)
        return Subspace(vectors, self.n) if vectors else Subspace([], self.n, _ready=True)

    def __eq__(self, other):
        if not isinstance(other, Subspace):
            return NotImplemented
        return self.n == other.n and self.dim == other.dim and all(v in other for v in self.basis)

    __hash__ = None


def span(*vectors):
    """The span of some vectors (or of a matrix's columns), as a Subspace."""
    return Subspace(_vectors(vectors))


def _independent_subset(vectors):
    if not vectors:
        return []
    M = Matrix.from_columns(*vectors)
    rows = [list(r) for r in M.entries]
    pivots = _rref_raw(rows)
    return [vectors[j] for j in pivots]


def basis(*vectors):
    """An independent subset of the vectors with the same span."""
    return span(*vectors).basis


def dimension(*vectors):
    """The dimension of the span of the vectors."""
    return span(*vectors).dim


def is_independent(*vectors):
    """Are the vectors linearly independent?"""
    vs = _vectors(vectors)
    return len(_independent_subset(vs)) == len(vs)


@_guarded()
def linear_combination(v, vectors):
    """Coefficients c with c[0]*vectors[0] + c[1]*vectors[1] + ... = v,
    or None if there aren't any. (If there are many, one is returned.)

        linear_combination(Vector(3, 5), [Vector(1, 1), Vector(1, 2)])   # [1, 2]
    """
    v = v if isinstance(v, Vector) else Vector(v)
    vectors = _vectors([vectors]) if vectors and not isinstance(vectors, Vector) else []
    if not vectors:
        return None if any(v) else []
    k = len(vectors)
    rows = [[w[i] for w in vectors] + [v[i]] for i in range(len(v))]
    pivots = _rref_raw(rows)
    if k in pivots:
        return None                        # inconsistent: v isn't in the span
    c = [Num(0)] * k
    for i, p in enumerate(pivots):
        c[p] = rows[i][k]
    return c


def coordinates(v, basis_vectors):
    """The coordinates of v in a basis."""
    c = linear_combination(v, basis_vectors)
    if c is None:
        raise ValueError(f"{v} isn't in the span of that basis")
    return Vector(c)


def change_of_basis(from_basis, to_basis):
    """The matrix that turns coordinates in from_basis into coordinates in to_basis."""
    B1 = Matrix.from_columns(*_vectors([from_basis]))
    B2 = Matrix.from_columns(*_vectors([to_basis]))
    return solve(B2, B1)


# ---------------------------------------------------------------------------
# Linear maps
# ---------------------------------------------------------------------------

class LinearMap:
    """A linear transformation, from a matrix or a function on Vectors.

        T = LinearMap(Matrix([[1, 2], [3, 4]]))
        R = LinearMap(lambda v: Vector(-v[1], v[0]), 2)   # rotate by 90 degrees
        T(Vector(1, 1)), T.matrix
        T.kernel(), T.image(), T.rank, T.nullity
        T.is_injective(), T.is_surjective(), T.is_bijective()
        T @ R  (or T * R)     # do R, then T
        T.inverse(), T + R, 2 * T
        T.in_basis([b1, b2])  # its matrix in another basis
        eigenvalues(T), eigenvectors(T), det(T) work too
    """

    def __init__(self, f, n=None):
        if isinstance(f, Matrix):
            self.matrix = f
        elif isinstance(f, LinearMap):
            self.matrix = f.matrix
        elif callable(f):
            if n is None:
                raise ValueError("for a function, give the input dimension: LinearMap(f, n)")
            columns = []
            for j in range(n):
                e = Vector([1 if i == j else 0 for i in range(n)])
                out = f(e)
                columns.append(out if isinstance(out, Vector) else Vector([out]))
            self.matrix = Matrix.from_columns(*columns)
            # check that f really is linear, on a couple of vectors
            u = Vector([Num(j + 2) / 3 for j in range(n)])
            w = Vector([Num(5 - j) / 7 for j in range(n)])
            out = f(2 * u - w)
            expect = 2 * (self.matrix @ u) - self.matrix @ w
            out = out if isinstance(out, Vector) else Vector([out])
            if any(abs(a - b) > Num(10) ** -(Num.precision - 5) * (1 + abs(b))
                   for a, b in zip(out, expect)):
                raise ValueError("that function isn't linear")
        else:
            self.matrix = _as_matrix(f)

    @property
    def shape(self):
        """(output dimension, input dimension)."""
        return self.matrix.shape

    def __call__(self, v):
        return self.matrix @ (v if isinstance(v, Vector) else Vector(v))

    def __repr__(self):
        m, n = self.shape
        return f"<linear map from {n}-space to {m}-space, matrix {self.matrix}>"

    def kernel(self):
        return null_space(self.matrix)

    def image(self):
        return column_space(self.matrix)

    @property
    def rank(self):
        return rank(self.matrix)

    @property
    def nullity(self):
        return nullity(self.matrix)

    def is_injective(self):
        return self.nullity == 0

    def is_surjective(self):
        return self.rank == self.shape[0]

    def is_bijective(self):
        return self.is_injective() and self.is_surjective()

    def inverse(self):
        return LinearMap(inverse(self.matrix))

    def __matmul__(self, other):
        other = other if isinstance(other, LinearMap) else LinearMap(other)
        return LinearMap(self.matrix @ other.matrix)

    def __mul__(self, other):
        if isinstance(other, (LinearMap, Matrix)):
            return self @ other
        if isinstance(other, Vector):
            return self(other)
        return LinearMap(self.matrix * other)

    def __rmul__(self, k):
        return LinearMap(k * self.matrix)

    def __add__(self, other):
        return LinearMap(self.matrix + LinearMap(other).matrix)

    def __sub__(self, other):
        return LinearMap(self.matrix - LinearMap(other).matrix)

    def __neg__(self):
        return LinearMap(-self.matrix)

    def __pow__(self, k):
        return LinearMap(self.matrix ** k)

    def in_basis(self, basis_vectors, output_basis=None):
        """The matrix of the map with respect to other bases."""
        B = Matrix.from_columns(*_vectors([basis_vectors]))
        C = B if output_basis is None else Matrix.from_columns(*_vectors([output_basis]))
        return solve(C, self.matrix @ B)


def _matrix_of(A):
    if isinstance(A, LinearMap):
        return A.matrix
    return _as_matrix(A)


# ---------------------------------------------------------------------------
# Eigenvalues and eigenvectors
# ---------------------------------------------------------------------------

def _char_coefficients(A):
    """Characteristic polynomial det(x I - A), highest power first
    (Faddeev-LeVerrier)."""
    n = A.shape[0]
    a = [list(r) for r in A.entries]
    c = [Num(0)] * (n + 1)
    c[n] = Num(1)
    M = [[Num(0)] * n for _ in range(n)]
    for k in range(1, n + 1):
        AM = _mat_mul(a, M) if k > 1 else [[Num(0)] * n for _ in range(n)]
        M = [[AM[i][j] + (c[n - k + 1] if i == j else 0) for j in range(n)] for i in range(n)]
        AM = _mat_mul(a, M)
        c[n - k] = -sum((AM[i][i] for i in range(n)), Num(0)) / k
    return c[::-1]


def characteristic_polynomial(A):
    """det(x I - A), as a printable formula in x (call it to evaluate)."""
    A = _matrix_of(A)
    _square(A, "characteristic_polynomial")
    old = Num.precision
    Num.precision = old + 20 + 2 * A.shape[0]
    try:
        c = _char_coefficients(A)
    finally:
        Num.precision = old
    x = Expr("x", 0)
    n = len(c) - 1
    total = _K(0)
    for k, coef in enumerate(c):
        coef = _round_to(coef, max(abs(v) for v in c), Num.precision)
        if coef:
            total = _s_add(total, _s_mul(_nice(coef, Num.precision - 5, Num.precision),
                                         _s_pow(x, _K(n - k))))
    return _Formula(_simplify(total), ["x"])


def _eigen_raw(A):
    """[(eigenvalue, multiplicity)] at the current (extra) precision."""
    n = A.shape[0]
    c = _char_coefficients(A)
    roots = polyroots(c, precision=Num.precision - 5)
    groups = []
    for r in roots:
        for g in groups:
            if abs(g[0] - r) <= Num(10) ** -(Num.precision - 15) * max(abs(r), Num(1)):
                g[1] += 1
                break
        else:
            groups.append([r, 1])
    return groups


def eigenvalues(A):
    """The eigenvalues, listed as often as their (algebraic) multiplicity."""
    A = _matrix_of(A)
    _square(A, "eigenvalues")
    old = Num.precision
    Num.precision = 2 * old + 20 + 2 * A.shape[0]
    try:
        groups = _eigen_raw(A)
    finally:
        Num.precision = old
    out = []
    for r, m in groups:
        out += [_round_to(r, abs(r) + 1, Num.precision) if abs(r) < Num(10) ** -(old - 3) else r + 0] * m
    return out


def eigenvectors(A):
    """For each eigenvalue: (eigenvalue, algebraic multiplicity, basis of its
    eigenspace). The eigenspace may be smaller than the multiplicity (then
    the matrix isn't diagonalizable).

        for value, mult, vectors in eigenvectors(Matrix([[2, 1], [1, 2]])):
            print(value, vectors)
    """
    A = _matrix_of(A)
    n = _square(A, "eigenvectors")
    old = Num.precision
    Num.precision = 2 * old + 20 + 2 * n
    try:
        out = []
        for r, m in _eigen_raw(A):
            B = A - r * Matrix.identity(n)
            scale = max(abs(v) for row in B.entries for v in row) or Num(1)
            vs = _null_basis(B, scale * Num(10) ** -(old + 5))
            out.append((r, m, vs))
    finally:
        Num.precision = old
    result = []
    for r, m, vs in out:
        value = _round_to(r, abs(r) + 1, old) if abs(r) < Num(10) ** -(old - 3) else r + 0
        result.append((value, m, [_round_all(v) for v in vs]))
    return result


def is_diagonalizable(A):
    return all(len(vs) == m for _, m, vs in eigenvectors(A))


def diagonalize(A):
    """(P, D) with A = P D P**-1 and D diagonal (an error if A isn't
    diagonalizable; see jordan_form)."""
    A = _matrix_of(A)
    pairs = eigenvectors(A)
    if not all(len(vs) == m for _, m, vs in pairs):
        raise ValueError("this matrix isn't diagonalizable (an eigenvalue has too few "
                         "eigenvectors); use jordan_form instead")
    columns, values = [], []
    for r, m, vs in pairs:
        columns += vs
        values += [r] * len(vs)
    return Matrix.from_columns(*columns), Matrix.diagonal(values)


def jordan_form(A):
    """(P, J) with A = P J P**-1 and J in Jordan form (eigenvalues on the
    diagonal, 1s just above it inside each block)."""
    A = _matrix_of(A)
    n = _square(A, "jordan_form")
    old = Num.precision
    Num.precision = 2 * old + 30 + 3 * n
    try:
        tol_digits = old + 5
        columns, blocks = [], []
        for r, m in _eigen_raw(A):
            N = A - r * Matrix.identity(n)
            scale = max(abs(v) for row in N.entries for v in row) or Num(1)
            tol = scale * Num(10) ** -tol_digits
            powers = [Matrix.identity(n)]
            spaces = [[]]
            while len(spaces[-1]) < m:
                powers.append(powers[-1] @ N)
                spaces.append(_null_basis(powers[-1], tol * len(powers)))
                if len(powers) > n + 1:
                    raise ArithmeticError("couldn't find the Jordan form (the eigenvalues "
                                          "may be too close together)")
            chosen = []                      # chains, longest first
            covered = []
            for k in range(len(spaces) - 1, 0, -1):
                for v in spaces[k]:
                    test = covered + spaces[k - 1]
                    if test and linear_combination(v, test) is not None:
                        continue
                    chain = [v]
                    for _ in range(k - 1):
                        chain.append(N @ chain[-1])
                    chain.reverse()          # eigenvector first
                    chosen.append(chain)
                    covered += chain
                    if len(covered) >= m:
                        break
                if len(covered) >= m:
                    break
            for chain in chosen:
                columns += chain
                blocks.append((r, len(chain)))
        P = Matrix.from_columns(*columns)
        J = [[Num(0)] * n for _ in range(n)]
        i = 0
        for r, size in blocks:
            for k in range(size):
                J[i + k][i + k] = r
                if k:
                    J[i + k - 1][i + k] = Num(1)
            i += size
    finally:
        Num.precision = old
    return _round_all(P), _round_all(Matrix(J))


# ---------------------------------------------------------------------------
# Inner products and orthogonality
# ---------------------------------------------------------------------------

def inner(u, v, G=None):
    """The inner product <u, v> = sum of conjugate(u_i) * v_i (for real
    vectors, the dot product). With a matrix G: conjugate(u) . (G v)."""
    u = u if isinstance(u, Vector) else Vector(u)
    v = v if isinstance(v, Vector) else Vector(v)
    if G is not None:
        v = _as_matrix(G) @ v
    if len(u) != len(v):
        raise ValueError("the vectors need the same number of parts")
    total = Num(0)
    for a, b in zip(u, v):
        total = total + a.conjugate() * b
    return total


def norm(x, kind=2):
    """The size of a vector (kind 1, 2 or 'inf') or a matrix (kind 'fro',
    1, 'inf' or 2, the largest singular value)."""
    if isinstance(x, Matrix):
        if kind == "fro":
            return sqrt(sum((abs(c) ** 2 for r in x.entries for c in r), Num(0)))
        if kind == 1:
            return max(sum((abs(r[j]) for r in x.entries), Num(0)) for j in range(x.shape[1]))
        if kind in ("inf", float("inf")):
            return max(sum((abs(c) for c in r), Num(0)) for r in x.entries)
        if kind == 2:
            return max(svd(x)[1])
        raise ValueError("matrix norms: 'fro', 1, 2 or 'inf'")
    v = x if isinstance(x, Vector) else Vector(x)
    if kind == 1:
        return sum((abs(c) for c in v), Num(0))
    if kind in ("inf", float("inf")):
        return max(abs(c) for c in v)
    if kind == 2:
        return abs(v)
    if isinstance(kind, int) and kind > 0:
        return sum((abs(c) ** kind for c in v), Num(0)) ** (Num(1) / kind)
    raise ValueError("vector norms: 1, 2, 'inf' or another positive whole number")


@_guarded()
def angle(u, v):
    """The angle between two real vectors, in radians."""
    nu, nv = abs(Vector(u) if not isinstance(u, Vector) else u), abs(Vector(v) if not isinstance(v, Vector) else v)
    if not nu or not nv:
        raise ValueError("the zero vector has no direction")
    c = inner(u, v).real / (nu * nv)
    return acos(max(min(c, Num(1)), Num(-1)))


@_guarded()
def project(v, onto):
    """The orthogonal projection of v onto a vector or a subspace (or the
    span of a list of vectors)."""
    v = v if isinstance(v, Vector) else Vector(v)
    if isinstance(onto, Vector):
        size = inner(onto, onto)
        if not size:
            raise ValueError("can't project onto the zero vector")
        return onto * (inner(onto, v) / size)
    S = onto if isinstance(onto, Subspace) else span(*_vectors([onto]))
    total = Vector([0] * len(v))
    for q in gram_schmidt(S.basis):
        total = total + q * inner(q, v)
    return total


@_guarded()
def gram_schmidt(*vectors, normalize=True):
    """An orthonormal (or just orthogonal, with normalize=False) basis for
    the span of the vectors. Dependent vectors are dropped."""
    vs = _vectors(vectors)
    out = []
    scale = max([abs(v) for v in vs] + [Num(0)])
    for v in vs:
        w = v
        for _ in range(2):                    # twice, for accuracy
            for q in out:
                w = w - q * (inner(q, w) / (inner(q, q) if not normalize else 1))
        if abs(w) <= _tolerance(scale):
            continue
        out.append(w / abs(w) if normalize else w)
    return out


def orthogonal_complement(*vectors):
    """Everything perpendicular to the vectors (or a Subspace), as a Subspace."""
    if len(vectors) == 1 and isinstance(vectors[0], Subspace):
        S = vectors[0]
        vs, n = S.basis, S.n
    else:
        vs = _vectors(vectors)
        n = len(vs[0])
    if not vs:
        return Subspace([Vector([1 if i == j else 0 for i in range(n)]) for j in range(n)], n)
    M = Matrix([[c.conjugate() for c in v] for v in vs])
    return null_space(M)


def is_orthogonal_set(*vectors):
    """Are the vectors pairwise perpendicular?"""
    vs = _vectors(vectors)
    scale = max([abs(v) for v in vs] + [Num(1)]) ** 2
    return all(abs(inner(vs[i], vs[j])) <= _tolerance(scale)
               for i in range(len(vs)) for j in range(i + 1, len(vs)))


def is_orthonormal_set(*vectors):
    vs = _vectors(vectors)
    return is_orthogonal_set(vs) and all(abs(abs(v) - 1) <= _tolerance(Num(1)) for v in vs)


# ---------------------------------------------------------------------------
# Decompositions
# ---------------------------------------------------------------------------

@_guarded()
def lu(A):
    """(P, L, U) with P A = L U: P a permutation, L lower triangular with
    1s on the diagonal, U upper triangular."""
    A = _matrix_of(A)
    n = _square(A, "lu")
    a = [list(r) for r in A.entries]
    order = list(range(n))
    scale = max([abs(v) for r in a for v in r] + [Num(0)])
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(a[i][k]))
        if abs(a[p][k]) <= _tolerance(scale):
            continue
        a[k], a[p] = a[p], a[k]
        order[k], order[p] = order[p], order[k]
        for i in range(k + 1, n):
            f = a[i][k] / a[k][k]
            a[i][k] = f
            for j in range(k + 1, n):
                a[i][j] = a[i][j] - f * a[k][j]
    L = [[a[i][j] if j < i else (Num(1) if i == j else Num(0)) for j in range(n)] for i in range(n)]
    U = [[a[i][j] if j >= i else Num(0) for j in range(n)] for i in range(n)]
    P = [[Num(1) if order[i] == j else Num(0) for j in range(n)] for i in range(n)]
    return Matrix(P), Matrix(L), Matrix(U)


@_guarded()
def qr(A):
    """(Q, R) with A = Q R: Q unitary (orthogonal, for real A), R upper
    triangular. Uses Householder reflections."""
    A = _matrix_of(A)
    m, n = A.shape
    R = [list(r) for r in A.entries]
    Q = [[Num(1) if i == j else Num(0) for j in range(m)] for i in range(m)]
    for k in range(min(m - 1, n)):
        x = [R[i][k] for i in range(k, m)]
        size = sqrt(sum((abs(c) ** 2 for c in x), Num(0)))
        if not size:
            continue
        phase = x[0] / abs(x[0]) if x[0] else Num(1)
        v = list(x)
        v[0] = v[0] + phase * size
        vnorm2 = sum((abs(c) ** 2 for c in v), Num(0))
        if not vnorm2:
            continue
        # R = (I - 2 v v^H / |v|^2) R ;  Q = Q (I - 2 v v^H / |v|^2)
        for j in range(n):
            s = sum((v[i].conjugate() * R[k + i][j] for i in range(len(v))), Num(0))
            f = 2 * s / vnorm2
            for i in range(len(v)):
                R[k + i][j] = R[k + i][j] - f * v[i]
        for i in range(m):
            s = sum((Q[i][k + l] * v[l] for l in range(len(v))), Num(0))
            f = 2 * s / vnorm2
            for l in range(len(v)):
                Q[i][k + l] = Q[i][k + l] - f * v[l].conjugate()
    for i in range(m):
        for j in range(min(i, n)):
            R[i][j] = Num(0)
    return Matrix(Q), Matrix(R)


@_guarded()
def cholesky(A):
    """L with A = L L^H, for a Hermitian (symmetric, if real) positive
    definite A; L is lower triangular with a positive diagonal."""
    A = _matrix_of(A)
    n = _square(A, "cholesky")
    if not A.is_hermitian():
        raise ValueError("cholesky needs a symmetric (Hermitian) matrix")
    L = [[Num(0)] * n for _ in range(n)]
    for j in range(n):
        s = A[j, j] - sum((abs(L[j][k]) ** 2 for k in range(j)), Num(0))
        if not (s.real > 0) or abs(s.imag) > _tolerance(abs(s)):
            raise ValueError("the matrix isn't positive definite")
        L[j][j] = sqrt(s.real)
        for i in range(j + 1, n):
            t = A[i, j] - sum((L[i][k] * L[j][k].conjugate() for k in range(j)), Num(0))
            L[i][j] = t / L[j][j]
    return Matrix(L)


def svd(A):
    """(U, s, V) with A = U S V^H, where S is the m x n matrix with the
    singular values s (largest first) on its diagonal, and U, V unitary.
    Use Matrix.diagonal(s, m, n) to build S."""
    A = _matrix_of(A)
    m, n = A.shape
    old = Num.precision
    Num.precision = 2 * old + 30 + 2 * max(m, n)
    try:
        AhA = A.H @ A
        pairs = eigenvectors(AhA)
        pairs.sort(key=lambda p: -p[0].real)
        values, V = [], []
        for lam, mult, vs in pairs:
            for q in gram_schmidt(vs):
                V.append(q)
                values.append(sqrt(max(lam.real, Num(0))))
        V = gram_schmidt(V + [Vector([1 if i == j else 0 for i in range(n)]) for j in range(n)])[:n]
        U = []
        for sigma, v in zip(values, V):
            if sigma > Num(10) ** -(old + 5) * (values[0] if values else 1):
                U.append((A @ v) / sigma)
        U = gram_schmidt(U + [Vector([1 if i == j else 0 for i in range(m)]) for j in range(m)])[:m]
        s = values[:min(m, n)]
    finally:
        Num.precision = old
    return (_round_all(Matrix.from_columns(*U)), [_clean(v, s[0] if s else 0) for v in s],
            _round_all(Matrix.from_columns(*V)))


def pinv(A):
    """The Moore-Penrose pseudo-inverse."""
    A = _matrix_of(A)
    m, n = A.shape
    old = Num.precision
    Num.precision = old + 10
    try:
        U, s, V = svd(A)
        big = s[0] if s else Num(0)
        S = [[Num(0)] * m for _ in range(n)]
        for i, sigma in enumerate(s):
            if sigma > _tolerance(big) * Num(10) ** 20:
                S[i][i] = 1 / sigma
        result = V @ Matrix(S) @ U.H
    finally:
        Num.precision = old
    return _round_all(result)


def least_squares(A, b):
    """The x that makes |A x - b| smallest (the shortest such x if there
    are several)."""
    return pinv(A) @ (b if isinstance(b, Vector) else Vector(b))


def cond(A):
    """The condition number (in the 2-norm): how much A can magnify errors."""
    s = svd(A)[1]
    if not s[-1]:
        raise ZeroDivisionError("the matrix is singular, so its condition number is infinite")
    return s[0] / s[-1]


@_guarded()
def expm(A):
    """The matrix exponential e**A (scaling and squaring with Taylor series)."""
    A = _matrix_of(A)
    n = _square(A, "expm")
    size = norm(A, "inf")
    s = 0
    while size > Num("0.5"):
        size /= 2
        s += 1
    B = A / (2 ** s)
    term = Matrix.identity(n)
    total = Matrix.identity(n)
    k = 1
    tiny = Num(10) ** -(Num.precision + 2)
    while True:
        term = term @ B / k
        total = total + term
        if norm(term, "inf") <= tiny:
            break
        k += 1
    for _ in range(s):
        total = total @ total
    return total


def adjugate(A):
    """The adjugate (classical adjoint): the transpose of the cofactor matrix."""
    A = _matrix_of(A)
    n = _square(A, "adjugate")
    if n == 1:
        return Matrix([[1]])
    return Matrix([[cofactor(A, j, i) for j in range(n)] for i in range(n)])


def minor(A, i, j):
    """The determinant of A with row i and column j removed."""
    A = _matrix_of(A)
    rows = [[v for c, v in enumerate(r) if c != j] for k, r in enumerate(A.entries) if k != i]
    return det(Matrix(rows))


def cofactor(A, i, j):
    return (-1) ** (i + j) * minor(A, i, j)


def kron(A, B):
    """The Kronecker product."""
    A, B = _matrix_of(A), _matrix_of(B)
    (m, n), (p, q) = A.shape, B.shape
    return Matrix([[A[i // p, j // q] * B[i % p, j % q] for j in range(n * q)]
                   for i in range(m * p)])


# ---------------------------------------------------------------------------
# Prime numbers
# ---------------------------------------------------------------------------

def _whole_number(n, what):
    """n as a Python int, or a clear error."""
    if isinstance(n, bool):
        raise TypeError(f"{what} needs a whole number")
    if isinstance(n, int):
        return n
    if isinstance(n, Num) and n.is_integer():
        return int(n)
    if isinstance(n, float) and n == int(n):
        return int(n)
    raise ValueError(f"{what} needs a whole number, not {n}")


def sieve(limit):
    """All the primes up to and including limit, by the sieve of Eratosthenes.

        sieve(30)     # [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    """
    limit = int(Num(limit).real) if not isinstance(limit, int) else limit
    if limit < 2:
        return []
    is_prime = bytearray([1]) * (limit + 1)
    is_prime[0] = is_prime[1] = 0
    p = 2
    while p * p <= limit:
        if is_prime[p]:
            # cross out p*p, p*p + p, ... (everything smaller was done already)
            is_prime[p * p::p] = bytearray(len(range(p * p, limit + 1, p)))
        p += 1
    return [i for i in range(limit + 1) if is_prime[i]]


_SMALL_PRIMES = sieve(1000)


def _strong_probable_prime(n, a):
    """Miller-Rabin test of n to base a."""
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def _jacobi(a, n):
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def _strong_lucas(n):
    """The strong Lucas probable prime test (Selfridge's parameters)."""
    if _isqrt(n) ** 2 == n:
        return False
    D = 5
    while True:
        j = _jacobi(D, n)
        if j == -1:
            break
        if j == 0 and abs(D) != n:
            return False
        D = -D - 2 if D > 0 else -D + 2
    P, Q = 1, (1 - D) // 4
    d, s = n + 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # U_d, V_d by binary expansion of d
    def half(x):                       # x / 2 mod n
        x %= n
        return x // 2 if x % 2 == 0 else (x + n) // 2
    U, V, Qk = 0, 2, 1
    for bit in bin(d)[2:]:
        U, V = U * V % n, (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if bit == "1":
            U, V = half(P * U + V), half(D * U + P * V)
            Qk = Qk * Q % n
    if U == 0 or V == 0:
        return True
    for _ in range(s - 1):
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if V == 0:
            return True
    return False


def isprime(n):
    """Is n a prime number?

    Exact for n below 3.3 * 10**24 (Miller-Rabin with the first 13 prime
    bases); above that it uses the Baillie-PSW test, like sympy, which
    has no known counterexample.
    """
    if isinstance(n, Num):
        if not (n.is_real() and n.is_integer()):
            return False
        n = int(n)
    elif isinstance(n, float):
        if n != int(n):
            return False
        n = int(n)
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("isprime needs a number")
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    if n < 1000 * 1000:
        return True
    if n < 3317044064679887385961981:
        return all(_strong_probable_prime(n, a) for a in _SMALL_PRIMES[:13])
    return _strong_probable_prime(n, 2) and _strong_lucas(n)


def _pollard_brent(n):
    """A nontrivial factor of the composite n (Pollard's rho, Brent's version)."""
    if n % 2 == 0:
        return 2
    for c in range(1, 200):
        y, m, g, r, q = 2, 128, 1, 1, 1
        x = ys = 2
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = _gcd(q, n)
                k += m
            r *= 2
        if g == n:                         # went too far: step back one at a time
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = _gcd(abs(x - ys), n)
        if g != n:
            return g
    raise ArithmeticError(f"couldn't factor {n}")


def factorint(n):
    """The prime factorization of n as a dictionary {prime: power}, like sympy.

        factorint(360)    # {2: 3, 3: 2, 5: 1}
        factorint(-12)    # {-1: 1, 2: 2, 3: 1}
        factorint(1)      # {}
    """
    n = _whole_number(n, "factorint")
    if n == 0:
        return {0: 1}
    out = {}
    if n < 0:
        out[-1] = 1
        n = -n
    for p in _SMALL_PRIMES:
        if p * p > n:
            break
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
    pending = [n] if n > 1 else []
    while pending:
        m = pending.pop()
        if isprime(m):
            out[m] = out.get(m, 0) + 1
            continue
        root = _isqrt(m)
        if root * root == m:               # a perfect square: split it evenly
            pending += [root, root]
            continue
        d = _pollard_brent(m)
        pending += [d, m // d]
    return dict(sorted(out.items()))


def primepi(x):
    """The prime-counting function: how many primes are <= x.

        primepi(100)       # 25
        primepi(10**9)     # 50847534
    """
    x = Num(x) if not isinstance(x, int) else x
    if isinstance(x, Num):
        if not x.is_real():
            raise ValueError("primepi needs a real number")
        x = _to_int(x._re) if x >= 0 else -1
    n = x
    if n < 2:
        return 0
    if n <= 100000:
        return len(sieve(n))
    # Lucy_Hedgehog's method: S(v) = number of primes <= v, for every v of
    # the form n // k, worked out by removing multiples of each prime in turn.
    r = _isqrt(n)
    small = [i - 1 for i in range(r + 1)]             # S(v) for v <= r
    large = [0] + [n // k - 1 for k in range(1, r + 1)]   # S(n // k)
    for p in range(2, r + 1):
        if small[p] == small[p - 1]:
            continue                                   # p isn't prime
        count = small[p - 1]
        p2 = p * p
        limit = min(r, n // p2)
        for k in range(1, limit + 1):
            kp = k * p
            v = large[kp] if kp <= r else small[n // kp]
            large[k] -= v - count
        for v in range(r, p2 - 1, -1):
            small[v] -= small[v // p] - count
    return large[1]


def nextprime(n):
    """The smallest prime bigger than n."""
    n = n if isinstance(n, int) else _to_int(Num(n).real._re) - (1 if Num(n).real < 0 else 0)
    if n < 2:
        return 2
    m = n + 1
    while not isprime(m):
        m += 1
    return m


def prevprime(n):
    """The largest prime smaller than n."""
    n = _whole_number(n, "prevprime")
    if n <= 2:
        raise ValueError("there's no prime smaller than 2")
    m = n - 1
    while not isprime(m):
        m -= 1
    return m


# ---------------------------------------------------------------------------
# Number theory functions
# ---------------------------------------------------------------------------

def _positive(n, what):
    n = _whole_number(n, what)
    if n < 1:
        raise ValueError(f"{what} needs a positive whole number, not {n}")
    return n


def gcd(*numbers):
    """The greatest common divisor: gcd(12, 18) is 6. Takes any number of
    whole numbers (or a list); gcd(0, 0) is 0."""
    if len(numbers) == 1 and isinstance(numbers[0], (list, tuple)):
        numbers = numbers[0]
    g = 0
    for n in numbers:
        g = _gcd(g, _whole_number(n, "gcd"))
    return g


def lcm(*numbers):
    """The least common multiple: lcm(4, 6) is 12. lcm with 0 is 0."""
    if len(numbers) == 1 and isinstance(numbers[0], (list, tuple)):
        numbers = numbers[0]
    result = 1
    for n in numbers:
        n = abs(_whole_number(n, "lcm"))
        if n == 0:
            return 0
        result = result // _gcd(result, n) * n
    return result


def divisors(n):
    """All the positive divisors of n, smallest first."""
    n = abs(_whole_number(n, "divisors"))
    if n == 0:
        raise ValueError("every number divides 0")
    out = [1]
    for p, e in factorint(n).items():
        out = [d * p ** k for d in out for k in range(e + 1)]
    return sorted(out)


def divisor_sigma(n, k=1):
    """sigma_k(n): the sum of the k-th powers of the divisors of n.
    k = 0 counts the divisors, k = 1 adds them up.

        divisor_sigma(12)       # 1 + 2 + 3 + 4 + 6 + 12 = 28
        divisor_sigma(12, 0)    # 6 divisors
        divisor_sigma(12, 2)    # 210
    """
    n = _positive(n, "divisor_sigma")
    if isinstance(k, int) and not isinstance(k, bool) and k >= 0:
        total = 1
        for p, e in factorint(n).items():
            if k == 0:
                total *= e + 1
            else:
                total *= (p ** (k * (e + 1)) - 1) // (p ** k - 1)
        return total
    k = Num(k)
    return sum((Num(d) ** k for d in divisors(n)), Num(0))


def totient(n):
    """Euler's totient phi(n): how many of 1..n share no factor with n."""
    n = _positive(n, "totient")
    result = n
    for p in factorint(n):
        result = result // p * (p - 1)
    return result


def carmichael(n):
    """The Carmichael function lambda(n): the smallest m > 0 with
    a**m = 1 (mod n) for every a sharing no factor with n."""
    n = _positive(n, "carmichael")
    parts = []
    for p, e in factorint(n).items():
        if p == 2 and e >= 3:
            parts.append(2 ** (e - 2))
        else:
            parts.append(p ** (e - 1) * (p - 1))
    return lcm(parts) if parts else 1


def mobius(n):
    """The Mobius function mu(n): 0 if a square divides n, otherwise
    (-1)**(number of prime factors)."""
    n = _positive(n, "mobius")
    f = factorint(n)
    if any(e > 1 for e in f.values()):
        return 0
    return -1 if len(f) % 2 else 1


def primeomega(n):
    """Big omega, Omega(n): the number of prime factors, counted with
    multiplicity (Omega(12) = 3, from 2 * 2 * 3)."""
    return sum(factorint(_positive(n, "primeomega")).values())


def primenu(n):
    """Little omega, omega(n): the number of distinct prime factors
    (omega(12) = 2, from 2 and 3)."""
    return len(factorint(_positive(n, "primenu")))


def liouville(n):
    """The Liouville function lambda(n) = (-1)**Omega(n)."""
    return -1 if primeomega(n) % 2 else 1


def radical(n):
    """rad(n): the product of the distinct primes dividing n (rad(12) = 6)."""
    result = 1
    for p in factorint(_positive(n, "radical")):
        result *= p
    return result


def mangoldt(n):
    """The von Mangoldt function: ln(p) if n is a power of a prime p, else 0."""
    f = factorint(_positive(n, "mangoldt"))
    if len(f) == 1:
        return ln(Num(next(iter(f))))
    return Num(0)


def _product(numbers):
    """The product of a list of whole numbers, multiplied in a balanced tree
    (much faster than one by one when there are many)."""
    numbers = list(numbers)
    if not numbers:
        return 1
    while len(numbers) > 1:
        numbers = [numbers[i] * numbers[i + 1] if i + 1 < len(numbers) else numbers[i]
                   for i in range(0, len(numbers), 2)]
    return numbers[0]


def chebyshev_theta(x):
    """The first Chebyshev function: theta(x), the sum of ln(p) over the
    primes p <= x (worked out as the log of their product)."""
    x = Num(x)
    if not x.is_real():
        raise ValueError("needs a real number")
    if x < 2:
        return Num(0)
    old = Num.precision
    Num.precision = old + 10
    try:
        result = ln(Num(_product(sieve(_to_int(x._re)))))
    finally:
        Num.precision = old
    return result + 0


def chebyshev_psi(x):
    """The second Chebyshev function: psi(x), the sum of the von Mangoldt
    function up to x, which is ln(lcm(1, 2, ..., x))."""
    x = Num(x)
    if not x.is_real():
        raise ValueError("needs a real number")
    if x < 2:
        return Num(0)
    n = _to_int(x._re)
    powers = []
    for p in sieve(n):
        q = p
        while q * p <= n:
            q *= p
        powers.append(q)
    old = Num.precision
    Num.precision = old + 10
    try:
        result = ln(Num(_product(powers)))
    finally:
        Num.precision = old
    return result + 0


_partitions = [1]


def partition(n):
    """The partition function p(n): the number of ways to write n as a sum
    of positive whole numbers, ignoring order (p(4) = 5: 4, 3+1, 2+2,
    2+1+1, 1+1+1+1). Uses Euler's pentagonal number recurrence; fast up to
    n of about 10**5."""
    n = _whole_number(n, "partition")
    if n < 0:
        return 0
    p = _partitions
    while len(p) <= n:
        m = len(p)
        total, k = 0, 1
        while True:
            g1 = k * (3 * k - 1) // 2          # generalized pentagonal numbers
            if g1 > m:
                break
            sign = 1 if k % 2 else -1
            total += sign * p[m - g1]
            g2 = k * (3 * k + 1) // 2
            if g2 <= m:
                total += sign * p[m - g2]
            k += 1
        p.append(total)
    return p[n]


# ---------------------------------------------------------------------------
# Gamma and related functions
#
# The workhorse is Stirling's series for log Gamma(w), which is very
# accurate once |w| is large: the argument is shifted up with Gamma(z+1) =
# z Gamma(z) until it is, and the series uses exact Bernoulli numbers.
# ---------------------------------------------------------------------------

_bernoulli_cache = [(1, 1)]          # B_0, B_1, B_2, ... as (numerator, denominator)


def _bernoulli_fraction(n):
    """B_n exactly, as (numerator, denominator), with B_1 = -1/2."""
    cache = _bernoulli_cache
    while len(cache) <= n:
        m = len(cache)
        if m == 1:
            cache.append((-1, 2))
            continue
        if m % 2:
            cache.append((0, 1))
            continue
        # sum_{k=0}^{m} C(m+1, k) B_k = 0
        num, den = 0, 1
        for k in range(m):
            a, b = cache[k]
            if not a:
                continue
            c = _binomial(m + 1, k)
            num, den = num * b + c * a * den, den * b
            g = _gcd(num, den)
            num, den = num // g, den // g
        num, den = -num, den * (m + 1)
        g = _gcd(num, den)
        cache.append((num // g, den // g))
    return cache[n]


def bernoulli(n):
    """The Bernoulli number B_n (with B_1 = -1/2)."""
    n = _whole_number(n, "bernoulli")
    if n < 0:
        raise ValueError("bernoulli needs n >= 0")
    a, b = _bernoulli_fraction(n)
    return Num(a) / b


def _special(fn):
    """Work with extra digits, round the answer back."""
    def inner(*args, **kwargs):
        old = Num.precision
        Num.precision = old + 20
        try:
            result = fn(*args, **kwargs)
        finally:
            Num.precision = old
        return result + 0 if isinstance(result, Num) else result
    inner.__name__, inner.__doc__ = fn.__name__, fn.__doc__
    return inner


def _sinpi(z):
    """sin(pi z), accurate even right next to a whole number."""
    n = _to_int((z.real + Num("0.5"))._re) if z.real >= 0 else -_to_int((Num("0.5") - z.real)._re)
    value = sin(Num.pi() * (z - n))
    return -value if n % 2 else value


def _cotpi(z):
    """cot(pi z), accurate right next to a whole number."""
    n = _to_int((z.real + Num("0.5"))._re) if z.real >= 0 else -_to_int((Num("0.5") - z.real)._re)
    w = Num.pi() * (z - n)
    return cos(w) / sin(w)


def _is_pole(z):
    """Is z 0, -1, -2, ...?"""
    return z.is_real() and z.is_integer() and z <= 0


def _shift_for(z, extra=0):
    """How far to shift z up so that Stirling-type series are accurate."""
    r = Num(Num.precision) * Num("0.4") + 10 + extra
    return max(0, _to_int((r - z.real)._re) + 1)


def _stirling(w):
    """log Gamma(w) for Re w large, by Stirling's series."""
    total = (w - Num("0.5")) * ln(w) - w + ln(2 * Num.pi()) / 2
    tiny = Num(10) ** -(Num.precision + 2) * (abs(total) + 1)
    w2 = w * w
    power = w
    k = 1
    while True:
        a, b = _bernoulli_fraction(2 * k)
        term = Num(a) / (b * 2 * k * (2 * k - 1)) / power
        total += term
        if abs(term) <= tiny:
            return total
        power *= w2
        k += 1
        if k > 4 * Num.precision + 50:
            return total


def _loggamma_right(z):
    """log Gamma(z) for Re z > 0, with the branch that is continuous there."""
    N = _shift_for(z, 2 * _digits(_to_int(abs(z)._re) + 1))
    total = _stirling(z + N)
    for k in range(N):
        total -= ln(z + k)
    return total


@_special
def loggamma(z):
    """log Gamma(z) (for Re z > 0, the branch continuous there; for
    positive real z, the ordinary real logarithm)."""
    z = Num(z)
    if _is_pole(z):
        raise ValueError(f"Gamma has a pole at {z}")
    if z.real <= 0:
        raise ValueError("loggamma here is for Re z > 0; use ln(gamma(z)) otherwise")
    Num.precision += _digits(_to_int(abs(z)._re) + 1)
    return _loggamma_right(z)


@_special
def gamma(z):
    """The gamma function Gamma(z) (real or complex z): Gamma(n) = (n-1)!.

        gamma(5)        # 24
        gamma(0.5)      # sqrt(pi)
        gamma(1 + I)
    """
    z = Num(z)
    if _is_pole(z):
        raise ValueError(f"Gamma has a pole at {z}")
    if z.is_real() and z.is_integer() and z <= 3000:
        result = 1
        for k in range(2, int(z)):
            result *= k
        return Num(result)
    if z.real < Num("0.5"):                    # reflection
        return Num.pi() / (_sinpi(z) * gamma(1 - z))
    big = abs(z) * ln(abs(z) + 2)
    Num.precision += _digits(_to_int(big._re) + 1)
    return exp(_loggamma_right(z))


@_special
def beta(a, b):
    """The beta function B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b)."""
    a, b = Num(a), Num(b)
    if _is_pole(a + b) and not (_is_pole(a) or _is_pole(b)):
        return Num(0)
    return gamma(a) * gamma(b) / gamma(a + b)


@_special
def polygamma(m, z):
    """The polygamma function psi^(m)(z), the (m+1)-th derivative of
    log Gamma. m = 0 is the digamma function.

        polygamma(0, 1)      # -0.5772156649... (minus Euler's constant)
        polygamma(1, 1)      # pi**2 / 6
    """
    m = _whole_number(m, "polygamma")
    if m < 0:
        raise ValueError("polygamma needs m >= 0")
    z = Num(z)
    if _is_pole(z):
        raise ValueError(f"polygamma has a pole at {z}")
    if m == 0 and z.real < Num("0.5"):         # reflection for digamma
        return polygamma(0, 1 - z) - Num.pi() * _cotpi(z)
    N = _shift_for(z, m)
    w = z + N
    fact = [1]
    for k in range(1, 2 * m + 4 * Num.precision + 200):
        fact.append(fact[-1] * k)
    sign = -1 if m % 2 == 0 else 1             # (-1)**(m+1)
    if m == 0:
        total = ln(w) - 1 / (2 * w)
    else:
        total = sign * (Num(fact[m - 1]) / w ** m + Num(fact[m]) / (2 * w ** (m + 1)))
    tiny = Num(10) ** -(Num.precision + 2) * (abs(total) + Num(10) ** -Num.precision)
    w2 = w * w
    power = w ** (m + 2)
    k = 1
    while k < 4 * Num.precision + 100:
        a, b = _bernoulli_fraction(2 * k)
        if m == 0:
            term = -Num(a) / (b * 2 * k) / w ** (2 * k)
        else:
            term = sign * Num(a) * fact[2 * k + m - 1] / (b * fact[2 * k]) / power
        total += term
        if abs(term) <= tiny:
            break
        power *= w2
        k += 1
    # back down: psi^(m)(z) = psi^(m)(z + 1) - (-1)**m m! / z**(m+1)
    step = Num(fact[m]) * (1 if m % 2 == 0 else -1)
    for j in range(N):
        total -= step / (z + j) ** (m + 1)
    return total


def digamma(z):
    """The digamma function psi(z) = Gamma'(z) / Gamma(z)."""
    return polygamma(0, z)


def euler_gamma():
    """Euler's constant gamma = 0.5772156649..."""
    return -polygamma(0, 1)


# ---- incomplete gamma ----

def _lower_series(s, x):
    """gamma(s, x) by its power series."""
    total, term, k = Num(0), 1 / s, 0
    tiny = Num(10) ** -(Num.precision + 2)
    while True:
        total += term
        k += 1
        term = term * x / (s + k)
        if abs(term) <= tiny * abs(total):
            break
        if k > 100000:
            raise ArithmeticError("the incomplete gamma series isn't converging")
    return exp(s * ln(x) - x) * total


def _upper_fraction(s, x):
    """Gamma(s, x) by its continued fraction (modified Lentz)."""
    tiny = Num(10) ** -(2 * Num.precision)
    eps = Num(10) ** -(Num.precision + 2)
    b = x + 1 - s
    f = b if b else tiny
    C, D = f, Num(0)
    i = 1
    while True:
        a = -i * (i - s)
        b = b + 2
        D = b + a * D
        D = 1 / (D if D else tiny)
        C = b + a / (C if C else tiny)
        delta = C * D
        f *= delta
        if abs(delta - 1) <= eps:
            break
        i += 1
        if i > 100000:
            raise ArithmeticError("the incomplete gamma fraction isn't converging")
    return exp(s * ln(x) - x) / f


def _use_fraction(s, x):
    return x.is_real() and x > 0 and x > s.real + 1 or (not x.is_real() and abs(x) > abs(s) + 5)


@_special
def lower_gamma(s, x, regularized=False):
    """The lower incomplete gamma function: the integral of t**(s-1) e**(-t)
    from 0 to x. regularized=True divides by Gamma(s) (giving P(s, x))."""
    s, x = Num(s), Num(x)
    if _is_pole(s):
        raise ValueError("the lower incomplete gamma function is infinite when s is 0, -1, -2, ...")
    if not x:
        return Num(0)
    if _use_fraction(s, x):
        result = gamma(s) - _upper_fraction(s, x)
    else:
        result = _lower_series(s, x)
    return result / gamma(s) if regularized else result


@_special
def upper_gamma(s, x, regularized=False):
    """The upper incomplete gamma function: the integral of t**(s-1) e**(-t)
    from x to infinity. regularized=True divides by Gamma(s) (giving Q(s, x))."""
    s, x = Num(s), Num(x)
    if not x:
        if s.real <= 0:
            raise ValueError("the upper incomplete gamma function is infinite at x = 0 when Re s <= 0")
        return Num(1) if regularized else gamma(s)
    if _is_pole(s):
        # recurrence down from Gamma(0, x) = E1(x)
        if regularized:
            return Num(0)
        if _use_fraction(Num(0), x):
            value = _upper_fraction(Num(0), x)
        else:
            value, term, k = -euler_gamma() - ln(x), Num(1), 1
            tiny = Num(10) ** -(Num.precision + 2)
            while True:
                term = term * -x / k
                piece = term / k
                value -= piece
                if abs(piece) <= tiny * (abs(value) + 1):
                    break
                k += 1
        for k in range(0, _to_int(s._re), -1):       # s = 0 -> -1 -> ...
            q = Num(k - 1)
            value = (value - exp(q * ln(x) - x)) / q
        return value
    if _use_fraction(s, x):
        result = _upper_fraction(s, x)
    else:
        result = gamma(s) - _lower_series(s, x)
    return result / gamma(s) if regularized else result


# ---- incomplete beta ----

def _beta_fraction(a, b, x):
    tiny = Num(10) ** -(2 * Num.precision)
    eps = Num(10) ** -(Num.precision + 2)
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = Num(1), 1 - qab * x / qap
    d = 1 / (d if d else tiny)
    h = d
    m = 1
    while True:
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if d else tiny)
        c = 1 + aa / (c if c else tiny)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if d else tiny)
        c = 1 + aa / (c if c else tiny)
        delta = d * c
        h *= delta
        if abs(delta - 1) <= eps:
            return h
        m += 1
        if m > 100000:
            raise ArithmeticError("the incomplete beta fraction isn't converging")


@_special
def incomplete_beta(x, a, b, regularized=False):
    """The incomplete beta function: the integral of t**(a-1) (1-t)**(b-1)
    from 0 to x, for 0 <= x <= 1 and real a, b > 0. regularized=True
    divides by B(a, b) (giving I_x(a, b))."""
    x, a, b = Num(x), Num(a), Num(b)
    if not (x.is_real() and a.is_real() and b.is_real()):
        raise ValueError("incomplete_beta needs real x, a, b")
    if not (0 <= x <= 1):
        raise ValueError("x must be between 0 and 1")
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    B = beta(a, b)
    if x == 0:
        return Num(0)
    if x == 1:
        return Num(1) if regularized else B
    front = exp(a * ln(x) + b * ln(1 - x)) / B
    if x < (a + 1) / (a + b + 2):
        I_ = front * _beta_fraction(a, b, x) / a
    else:
        I_ = 1 - front * _beta_fraction(b, a, 1 - x) / b
    return I_ if regularized else I_ * B


# ---- Barnes G and the K function ----

_glaisher_cache = {}


def _log_glaisher():
    """ln A, the Glaisher-Kinkelin constant, from the expansion of
    ln(1**1 2**2 ... n**n) for a large n."""
    key = Num.precision
    if key in _glaisher_cache:
        return _glaisher_cache[key]
    n = _to_int((Num(Num.precision) * Num("0.4") + 10)._re) + 1
    N = Num(n)
    log_h = sum((k * ln(Num(k)) for k in range(2, n + 1)), Num(0))
    value = log_h - ((N * N / 2 + N / 2 + Num(1) / 12) * ln(N) - N * N / 4)
    tiny = Num(10) ** -(Num.precision + 2)
    power = N * N
    k = 2
    while True:
        a, b = _bernoulli_fraction(2 * k)
        term = Num(a) / (b * (2 * k) * (2 * k - 1) * (2 * k - 2)) / power
        value += term
        if abs(term) <= tiny:
            break
        power *= N * N
        k += 1
    _glaisher_cache[key] = value
    return value


def _log_barnes_asymptotic(w):
    """ln G(w + 1) for Re w large."""
    lw = ln(w)
    total = ((w * w / 2 - Num(1) / 12) * lw - 3 * w * w / 4 + w / 2 * ln(2 * Num.pi())
             + Num(1) / 12 - _log_glaisher())
    tiny = Num(10) ** -(Num.precision + 2) * (abs(total) + 1)
    w2 = w * w
    power = w2
    k = 1
    while True:
        a, b = _bernoulli_fraction(2 * k + 2)
        term = Num(a) / (b * 4 * k * (k + 1)) / power
        total += term
        if abs(term) <= tiny:
            return total
        power *= w2
        k += 1


@_special
def barnes_g(z):
    """The Barnes G function: G(1) = 1 and G(z + 1) = Gamma(z) G(z), so
    G(n) = 0! 1! 2! ... (n-2)! for whole n. It is 0 at 0, -1, -2, ..."""
    z = Num(z)
    if _is_pole(z):
        return Num(0)
    if z.is_real() and z.is_integer() and z <= 500:
        result, fact = 1, 1
        for k in range(1, int(z) - 1):
            fact *= k
            result *= fact
        return Num(result)
    Num.precision += 2 * _digits(_to_int(abs(z)._re) + 1)
    N = _shift_for(z)
    # G(z) = G(z + N) / (Gamma(z)**N * prod_{j=0}^{N-2} (z + j)**(N-1-j))
    big = exp(_log_barnes_asymptotic(z + N - 1))
    bottom = gamma(z) ** N
    for j in range(N - 1):
        bottom *= (z + j) ** (N - 1 - j)
    return big / bottom


@_special
def k_function(z):
    """The K function (hyperfactorial): K(n + 1) = 1**1 2**2 ... n**n, and
    K(z + 1) = z**z K(z) in general."""
    z = Num(z)
    if z.is_real() and z.is_integer() and 1 <= z <= 500:
        result = 1
        for k in range(1, int(z)):
            result *= k ** k
        return Num(result)
    Num.precision += 2 * _digits(_to_int(abs(z)._re) + 1)
    if z.real < 1:                             # K(z) = K(z + 1) / z**z
        if not z:
            return Num(1)
        return k_function(z + 1) / exp(z * ln(z))
    return exp((z - 1) * _loggamma_right(z)) / barnes_g(z)


# ---------------------------------------------------------------------------
# Hypergeometric, Meijer G and Fox H functions
# ---------------------------------------------------------------------------

def _rgamma(z):
    """1 / Gamma(z), which is 0 at the poles of Gamma."""
    return Num(0) if _is_pole(z) else 1 / gamma(z)


def _hyper_series(a, b, z, limit=10 ** 6):
    """The power series of pFq; returns (sum, size of the biggest term)."""
    total, term, biggest = Num(0), Num(1), Num(1)
    tiny = Num(10) ** -(Num.precision + 2)
    k = 0
    while True:
        total += term
        if not term:
            return total, biggest
        ratio = z / (k + 1)
        for x in a:
            ratio *= x + k
        for x in b:
            ratio /= x + k
        term *= ratio
        k += 1
        size = abs(term)
        if size > biggest:
            biggest = size
        if size <= tiny * abs(total) and abs(ratio) < Num("0.9"):
            return total, biggest
        if k > limit:
            raise ArithmeticError("the hypergeometric series converges too slowly here")


def _series_with_guard(a, b, z):
    """The series, with extra digits when its terms cancel each other."""
    old = Num.precision
    added = 0
    try:
        for _ in range(6):
            total, biggest = _hyper_series(a, b, z)
            if not total:
                return total
            lost = _digits(_to_int((biggest / abs(total))._re) + 1)
            if lost <= added + 3:
                return total
            added = lost + 10
            Num.precision = old + added
            a = [x + 0 for x in a]
            b = [x + 0 for x in b]
        return total
    finally:
        Num.precision = old


def _integer_gap(x, y):
    d = x - y
    return d.is_real() and abs(d - round(d)) <= Num(10) ** -(Num.precision - 10)


def _with_perturbation(params, degenerate, compute):
    """compute(params) directly, or (when the formula breaks down because
    parameters differ by whole numbers) with params nudged by a tiny
    amount, at double precision, checked with two different nudges."""
    if not degenerate(params):
        return compute(params)
    old = Num.precision
    target = old
    # the more parameters bunch up, the more digits cancel
    group = params[0]
    cluster = max(sum(1 for y in group if _integer_gap(x, y)) for x in group) if group else 2
    try:
        Num.precision = cluster * (old + 20) + 20
        results = []
        for scale in (1, 2):
            eps = Num(10) ** -(old + 20) * scale
            nudged = [[x + eps * (i + 1) * Num("1.37") ** j for i, x in enumerate(group)]
                      for j, group in enumerate(params)]
            results.append(compute(nudged))
        a_, b_ = results
        if abs(a_ - b_) > (abs(b_) + Num(10) ** -(target + 10)) * Num(10) ** -(target + 2):
            raise ArithmeticError("couldn't settle the value in this degenerate case")
        return b_
    finally:
        Num.precision = old


def _hyper_at_one(a, b):
    """pFq at z = 1 (with p = q + 1)."""
    s = sum(b, Num(0)) - sum(a, Num(0))
    if s.real <= 0:
        raise ValueError("the series diverges at z = 1 (need Re(sum b - sum a) > 0)")
    if len(a) == 2:                            # Gauss
        A, B = a
        C = b[0]
        return gamma(C) * gamma(C - A - B) / (gamma(C - A) * gamma(C - B))
    # Richardson extrapolation of partial sums S_N, whose error is
    # N**-s (e0 + e1/N + e2/N**2 + ...)
    total, term, k = Num(0), Num(1), 0
    N = 16
    rows = []
    while True:
        while k < N:
            total += term
            ratio = Num(1) / (k + 1)
            for x in a:
                ratio *= x + k
            for x in b:
                ratio /= x + k
            term *= ratio
            k += 1
        row = [total]
        for j, previous in enumerate(rows[-1] if rows else []):
            factor = Num(2) ** (s + j)
            row.append((factor * row[j] - previous) / (factor - 1))
        rows.append(row)
        if len(rows) >= 3:
            gap = abs(rows[-1][-1] - rows[-2][-1])
            if gap <= abs(rows[-1][-1]) * Num(10) ** -(Num.precision - 15):
                return rows[-1][-1]
        if N > 2 ** 18:
            raise ArithmeticError("the series at z = 1 converges too slowly")
        N *= 2


def _hyper_by_ode(a, b, z):
    """pFq (p = q + 1) by solving its differential equation along the line
    from 0.5 * z / |z| to z."""
    p = len(a)
    z0 = z / abs(z) / 2
    if z.is_real():
        z0 = z0.real
    step = z - z0
    # theta-polynomials P(theta) = theta * prod(theta + b - 1), Q = prod(theta + a)
    def poly_from_roots(roots):
        c = [Num(1)]
        for r in roots:
            c = [((c[i - 1] if i else 0) + (r * c[i] if i < len(c) else 0)) for i in range(len(c) + 1)]
        return c                                # lowest power first
    P = poly_from_roots([Num(0)] + [x - 1 for x in b])
    Q = poly_from_roots(list(a))
    # Stirling numbers of the second kind: theta**k = sum S2(k, j) z**j D**j
    S2 = [[1]]
    for k_ in range(1, p + 1):
        row = [0] * (k_ + 1)
        for j in range(1, k_ + 1):
            row[j] = (S2[k_ - 1][j - 1] if j - 1 < len(S2[k_ - 1]) else 0) + \
                     j * (S2[k_ - 1][j] if j < len(S2[k_ - 1]) else 0)
        S2.append(row)

    def coefficients(w):
        C = []
        for j in range(p + 1):
            total = 0
            for k_ in range(j, p + 1):
                if S2[k_][j]:
                    total = total + (P[k_] - w * Q[k_]) * S2[k_][j]
            C.append(total * w ** j)
        return C

    def f(t, *Y):
        w = z0 + t * step
        C = coefficients(w)
        top = 0
        for j in range(p):
            top = top + C[j] * Y[j]
        last = -top / C[p]
        return Vector([step * Y[j + 1] for j in range(p - 1)] + [step * last])
    f._names = ["t"] + [f"y{j}" for j in range(p)]     # how many values f takes

    # starting values: F^(j)(z0) = prod (a)_j / prod (b)_j * F(a + j; b + j; z0)
    start = []
    factor = Num(1)
    for j in range(p):
        start.append(factor * _series_with_guard([x + j for x in a], [x + j for x in b], z0))
        for x in a:
            factor *= x + j
        for x in b:
            factor /= x + j
    digits = Num.precision - 5
    old = Num.precision
    try:
        sol = solve_ode(f, 0, start, precision=digits)
        value = sol(1)
    finally:
        Num.precision = old
    return value[0] if isinstance(value, Vector) else value


def _hyper_inverse(a, b, z):
    """pFq (p = q + 1) for |z| > 1, as a sum of series in 1/z."""
    def compute(params):
        a_, b_ = params
        total = Num(0)
        for h, ah in enumerate(a_):
            others = [x for j, x in enumerate(a_) if j != h]
            front = Num(1)
            for x in others:
                front *= gamma(x - ah) / gamma(x)
            for x in b_:
                front *= gamma(x) * _rgamma(x - ah)
            if not front:
                continue
            inner = hyper([ah] + [1 + ah - x for x in b_], [1 + ah - x for x in others], 1 / z)
            total += front * exp(-ah * ln(-z)) * inner
        return total

    def degenerate(params):
        a_ = params[0]
        return any(_integer_gap(a_[i], a_[j]) for i in range(len(a_)) for j in range(i))
    return _with_perturbation([list(a), list(b)], degenerate, compute)


def _special_guard(fn):
    def inner(*args, **kwargs):
        old = Num.precision
        Num.precision = old + 15
        try:
            result = fn(*args, **kwargs)
        finally:
            Num.precision = old
        return result + 0 if isinstance(result, Num) else result
    inner.__name__, inner.__doc__ = fn.__name__, fn.__doc__
    return inner


@_special_guard
def hyper(a, b, z):
    """The generalized hypergeometric function pFq(a; b; z), the sum of
    (a1)_k ... (ap)_k / ((b1)_k ... (bq)_k) * z**k / k!.

        hyper([1, 1], [2], Num("0.5"))     # 2F1(1, 1; 2; 1/2) = 2 ln 2
        hyper([], [Num(1)/2], -1)          # 0F1, a Bessel-type function
        hyper([1, 2, 3], [4, 5], 2)        # 3F2 past |z| = 1 (analytic continuation)

    a and b are lists (real or complex); z is real or complex. For p = q + 1
    the function is continued past |z| = 1 (principal branch, cut along
    z >= 1); for p > q + 1 only terminating series are allowed.
    """
    a = [Num(x) for x in a]
    b = [Num(x) for x in b]
    z = Num(z)
    for x in b:
        if _is_pole(x) and not any(_is_pole(y) and y > x for y in a):
            raise ValueError(f"a lower parameter {x} is 0 or a negative whole number")
    p, q = len(a), len(b)
    terminating = any(_is_pole(x) for x in a)
    if not z:
        return Num(1)
    if terminating or p <= q:
        return _series_with_guard(a, b, z)
    if p > q + 1:
        raise ValueError(f"{p}F{q} diverges for every z != 0 unless it terminates "
                         f"(an upper parameter 0, -1, -2, ...)")
    if p == 1:
        return exp(-a[0] * ln(1 - z))           # 1F0(a;;z) = (1 - z)**-a
    size = abs(z)
    if size < Num("0.9"):
        return _series_with_guard(a, b, z)
    if z == 1:
        return _hyper_at_one(a, b)
    if size > Num("1.05") or (z.is_real() and z > 1):
        return _hyper_inverse(a, b, z)
    return _hyper_by_ode(a, b, z)


def hyp0f1(b, z):
    return hyper([], [b], z)


def hyp1f1(a, b, z):
    return hyper([a], [b], z)


def hyp2f1(a, b, c, z):
    return hyper([a, b], [c], z)


@_special_guard
def meijerg(a, b, z):
    """The Meijer G function G^{m,n}_{p,q}(z | a; b), written like mpmath:

        meijerg([[a1, ..., an], [a(n+1), ..., ap]],
                [[b1, ..., bm], [b(m+1), ..., bq]], z)

        meijerg([[], []], [[0], []], z)          # exp(-z)
        meijerg([[1, 1], []], [[1], [0]], z)     # ln(1 + z)

    Worked out with Slater's theorem as a sum of hypergeometric functions
    (principal branch).
    """
    (an, ap), (bm, bq) = a, b
    an, ap = [Num(x) for x in an], [Num(x) for x in ap]
    bm, bq = [Num(x) for x in bm], [Num(x) for x in bq]
    n, m = len(an), len(bm)
    A, B = an + ap, bm + bq
    p, q = len(A), len(B)
    z = Num(z)
    for x in an:
        for y in bm:
            d = x - y
            if d.is_real() and d.is_integer() and d >= 1:
                raise ValueError("an a (from the first n) minus a b (from the first m) is a "
                                 "positive whole number, so the function isn't defined")
    if not z:
        raise ValueError("G at z = 0 isn't handled (it may be 0 or infinite)")
    use_right = p < q or (p == q and m >= 1)
    if p > q and not n:
        raise ValueError("this G function needs n >= 1 when p > q")

    if use_right:
        def compute(params):
            bm_, bq_, an_, ap_ = params
            A_, B_ = an_ + ap_, bm_ + bq_
            total = Num(0)
            for h, bh in enumerate(bm_):
                front = Num(1)
                for j, x in enumerate(bm_):
                    if j != h:
                        front *= gamma(x - bh)
                for x in an_:
                    front *= gamma(1 + bh - x)
                for x in bq_:
                    front *= _rgamma(1 + bh - x)
                for x in ap_:
                    front *= _rgamma(x - bh)
                if not front:
                    continue
                inner = hyper([1 + bh - x for x in A_],
                              [1 + bh - x for j, x in enumerate(B_) if j != h],
                              (-1) ** (p - m - n) * z)
                total += front * exp(bh * ln(z)) * inner
            return total

        def degenerate(params):
            bm_ = params[0]
            return any(_integer_gap(bm_[i], bm_[j]) for i in range(len(bm_)) for j in range(i))
        return _with_perturbation([bm, bq, an, ap], degenerate, compute)

    def compute_left(params):
        an_, ap_, bm_, bq_ = params
        A_, B_ = an_ + ap_, bm_ + bq_
        total = Num(0)
        for h, ah in enumerate(an_):
            front = Num(1)
            for j, x in enumerate(an_):
                if j != h:
                    front *= gamma(ah - x)
            for x in bm_:
                front *= gamma(1 - ah + x)
            for x in ap_:
                front *= _rgamma(1 - ah + x)
            for x in bq_:
                front *= _rgamma(ah - x)
            if not front:
                continue
            inner = hyper([1 - ah + x for x in B_],
                          [1 - ah + x for j, x in enumerate(A_) if j != h],
                          (-1) ** (q - m - n) / z)
            total += front * exp((ah - 1) * ln(z)) * inner
        return total

    def degenerate_left(params):
        an_ = params[0]
        return any(_integer_gap(an_[i], an_[j]) for i in range(len(an_)) for j in range(i))
    return _with_perturbation([an, ap, bm, bq], degenerate_left, compute_left)


@_special_guard
def foxh(a, b, z):
    """The Fox H function, written like meijerg but with (parameter, scale)
    pairs:

        foxh([[(a1, A1), ...], [...]], [[(b1, B1), ...], [...]], z)

    the Mellin-Barnes integral of
        prod Gamma(bj - Bj s) prod Gamma(1 - aj + Aj s)
        / (prod Gamma(1 - bj + Bj s) prod Gamma(aj - Aj s)) * z**s.
    With every scale 1 it is the Meijer G function.

        foxh([[], []], [[(0, 1)], []], z)                   # exp(-z)
        foxh([[(0, 1)], []], [[(0, 1)], [(0, a)]], z)       # Mittag-Leffler E_a(-z)

    Worked out as a series of residues (principal branch).
    """
    (an, ap), (bm, bq) = a, b
    conv = lambda group: [(Num(x), Num(X)) for x, X in group]
    an, ap, bm, bq = conv(an), conv(ap), conv(bm), conv(bq)
    for _, X in an + ap + bm + bq:
        if not (X.is_real() and X > 0):
            raise ValueError("the scales A and B must be positive real numbers")
    z = Num(z)
    if not z:
        raise ValueError("H at z = 0 isn't handled (it may be 0 or infinite)")
    mu = sum((X for _, X in bm + bq), Num(0)) - sum((X for _, X in an + ap), Num(0))
    beta_ = Num(1)
    for x, X in an + ap:
        beta_ *= X ** -X
    for x, X in bm + bq:
        beta_ *= X ** X
    if mu > 0 or (mu == 0 and abs(z) < beta_):
        side = "right"
        if not bm:
            return Num(0)
    elif an:
        side = "left"
    else:
        raise ValueError("this H function's series doesn't converge here")
    lnz = ln(z)

    def integrand_rest(s, an_, ap_, bm_, bq_, skip_b=None, skip_a=None):
        value = Num(1)
        for j, (x, X) in enumerate(bm_):
            if j != skip_b:
                value *= gamma(x - X * s)
        for j, (x, X) in enumerate(an_):
            if j != skip_a:
                value *= gamma(1 - x + X * s)
        for x, X in bq_:
            value *= _rgamma(1 - x + X * s)
        for x, X in ap_:
            value *= _rgamma(x - X * s)
        return value

    def compute(params):
        an_, ap_, bm_, bq_ = [[(x, X) for x, X in group] for group in params]
        total, biggest = Num(0), Num(0)
        tiny = Num(10) ** -(Num.precision + 2)
        groups = bm_ if side == "right" else an_
        for h, (x, X) in enumerate(groups):
            quiet, k, fact = 0, 0, Num(1)
            while True:
                if side == "right":
                    s = (x + k) / X
                    rest = integrand_rest(s, an_, ap_, bm_, bq_, skip_b=h)
                else:
                    s = (x - 1 - k) / X
                    rest = integrand_rest(s, an_, ap_, bm_, bq_, skip_a=h)
                term = (-1) ** k / (fact * X) * rest * exp(s * lnz)
                total += term
                size = abs(term)
                biggest = max(biggest, size)
                if size <= tiny * max(abs(total), Num(10) ** -(Num.precision + 5)) and k > 3:
                    quiet += 1
                    if quiet >= 4:
                        break
                else:
                    quiet = 0
                k += 1
                fact *= k
                if k > 20000:
                    raise ArithmeticError("the residue series converges too slowly here")
        return total, biggest

    def degenerate(params):
        an_, ap_, bm_, bq_ = params
        groups = bm_ if side == "right" else an_
        # poles of different gamma factors landing on the same point
        for i, (x, X) in enumerate(groups):
            for j, (y, Y) in enumerate(groups):
                if j <= i:
                    continue
                for k in range(0, 60):
                    s = (x + k) / X if side == "right" else (x - 1 - k) / X
                    w = (y - Y * s) if side == "right" else (1 - y + Y * s)
                    if w.is_real() and w.is_integer() and w <= 0:
                        return True
        return False

    def run(params):
        old = Num.precision
        try:
            for _ in range(5):
                value, biggest = compute(params)
                lost = _digits(_to_int((biggest / max(abs(value), Num(10) ** -Num.precision))._re) + 1)
                if lost <= 3:
                    return value
                Num.precision += lost + 10
            return value
        finally:
            Num.precision = old

    def nudged(params):
        return run(params)

    params = [an, ap, bm, bq]
    if not degenerate(params):
        return run(params)
    old = Num.precision
    try:
        Num.precision = 2 * old + 40
        results = []
        for scale in (1, 2):
            eps = Num(10) ** -(old + 20) * scale
            moved = [[(x + eps * (i + 1) * Num("1.37") ** j, X) for i, (x, X) in enumerate(group)]
                     for j, group in enumerate(params)]
            results.append(run(moved))
        if abs(results[0] - results[1]) > (abs(results[1]) + Num(10) ** -(old + 10)) * Num(10) ** -(old + 2):
            raise ArithmeticError("couldn't settle the value in this degenerate case")
        return results[1]
    finally:
        Num.precision = old


# ---------------------------------------------------------------------------
# Lambert W, the arithmetic-geometric mean, Bessel functions
# ---------------------------------------------------------------------------

@_special_guard
def lambertw(z, k=0):
    """The Lambert W function: the w with w * e**w = z, on branch k.

        lambertw(1)               # the omega constant 0.5671432904...
        lambertw(Num("-0.2"), -1) # the other real solution, -2.542641357...
        lambertw(1 + I, 3)

    Branch 0 is real for z >= -1/e; branch -1 is real for -1/e <= z < 0.
    """
    z = Num(z)
    k = _whole_number(k, "lambertw")
    if not z:
        if k == 0:
            return Num(0)
        raise ValueError("W_k(0) is infinite for k != 0")
    e_ = Num.e()
    branch_gap = e_ * z + 1                    # 0 at the branch point z = -1/e
    if not branch_gap and k in (0, -1):
        return Num(-1)
    # a starting guess
    real_minus_one = k == -1 and z.is_real() and -1 / e_ < z < 0
    # near the branch point -1/e: W_0 meets W_-1 (from above the real
    # axis) and W_1 (from below)
    near = abs(branch_gap) < Num("0.3")
    if near and (k == 0 or real_minus_one or (k == -1 and z.imag > 0) or (k == 1 and z.imag < 0)):
        p = sqrt(2 * branch_gap)                 # series around the branch point
        if k != 0:
            p = -p
        w = -1 + p - p * p / 3 + 11 * p ** 3 / 72
    elif k == 0 and abs(z) < 1:
        w = z - z * z + Num(3) / 2 * z ** 3
    elif k == 0 and abs(z) < 10:
        w = ln(1 + z) if abs(1 + z) > Num("0.1") else Num("-0.3") + Num("1.3") * I * (1 if z.imag >= 0 else -1)
    elif real_minus_one:
        L1 = ln(-z)
        L2 = ln(-L1)
        w = L1 - L2 + L2 / L1
    else:
        L1 = ln(z) + 2 * Num.pi() * I * k
        L2 = ln(L1)
        w = L1 - L2 + L2 / L1
    tiny = Num(10) ** -(Num.precision - 3)
    for _ in range(200):
        ew = exp(w)
        f = w * ew - z
        if not f:
            break
        wp1 = w + 1
        if not wp1:
            break
        step = f / (ew * wp1 - (w + 2) * f / (2 * wp1))
        w = w - step
        if abs(step) <= tiny * (abs(w) + tiny):
            break
    else:
        raise ArithmeticError("Lambert W iteration didn't converge")
    if z.is_real() and ((k == 0 and z >= -1 / e_) or (k == -1 and -1 / e_ <= z < 0)):
        w = w.real
    return w


@_special_guard
def agm(a, b=1):
    """The arithmetic-geometric mean of a and b: repeat a, b = (a + b)/2,
    sqrt(a*b) until they agree. agm(1, sqrt(2)) = 1.19814023473559...

    For complex inputs, the square root is the one closer to the arithmetic
    mean at each step (the "right choice"), which gives the usual AGM.
    """
    a, b = Num(a), Num(b)
    if not a or not b:
        return Num(0)
    if a == -b:
        return Num(0)
    tiny = Num(10) ** -(Num.precision - 2)
    for _ in range(500):
        if abs(a - b) <= tiny * abs(a):
            return (a + b) / 2
        a, g = (a + b) / 2, sqrt(a * b)
        if abs(a - g) > abs(a + g):
            g = -g
        b = g
    raise ArithmeticError("the AGM iteration didn't converge")


# ---- Bessel functions ----

def _asymptotic_ok(z):
    return abs(z) > Num(Num.precision) * Num("1.2") + 10


def _hankel_PQ(nu, z):
    """The P and Q series of the large-z expansion (or None if they don't
    reach the precision)."""
    mu = 4 * nu * nu
    P, Q = Num(1), Num(0)
    term = Num(1)
    tiny = Num(10) ** -(Num.precision + 2)
    smallest = None
    for k in range(1, 4 * Num.precision + 200):
        term = term * (mu - (2 * k - 1) ** 2) / (k * 8 * z)
        if k % 2:
            Q += term * (-1) ** ((k - 1) // 2)
        else:
            P += term * (-1) ** (k // 2)
        size = abs(term)
        if size <= tiny:
            return P, Q
        if smallest is not None and size > smallest:
            return None                     # the series started to grow
        smallest = size if smallest is None else min(smallest, size)
    return None


def _bessel_jy_asymptotic(nu, z):
    PQ = _hankel_PQ(nu, z)
    if PQ is None:
        return None
    P, Q = PQ
    omega = z - nu * Num.pi() / 2 - Num.pi() / 4
    front = sqrt(2 / (Num.pi() * z))
    c, s = cos(omega), sin(omega)
    return front * (P * c - Q * s), front * (P * s + Q * c)


def _besselj_series(nu, z):
    if _is_pole(nu + 1):                     # negative whole order
        n = -nu
        value = _besselj_series(n, z)
        return value if int(n) % 2 == 0 else -value
    return exp(nu * ln(z / 2)) * _rgamma(nu + 1) * _series_with_guard([], [nu + 1], -z * z / 4) \
        if z else (Num(1) if not nu else Num(0))


def _whole_order(nu):
    return nu.is_real() and nu.is_integer()


@_special_guard
def besselj(nu, z):
    """The Bessel function of the first kind J_nu(z), any real or complex
    order and argument."""
    nu, z = Num(nu), Num(z)
    if _asymptotic_ok(z) and z.real > 0:
        jy = _bessel_jy_asymptotic(nu, z)
        if jy is not None:
            return jy[0]
    return _besselj_series(nu, z)


def _limit_in_order(nu, f, target=None):
    """f at nu, or (for whole orders, where the formula is 0/0) the limit,
    by nudging the order at extra precision and checking. target is the
    number of digits needed (the working precision may include more, for
    cancellation)."""
    if not _whole_order(nu):
        return f(nu)
    old = Num.precision
    target = old if target is None else target
    try:
        Num.precision = old + target + 40
        values = [f(nu + Num(10) ** -(target + 20) * s) for s in (1, -1)]
        a, b = values
        if abs(a - b) > (abs(b) + Num(10) ** -(target + 10)) * Num(10) ** -(target + 2):
            raise ArithmeticError("couldn't settle the value at a whole order")
        return (a + b) / 2
    finally:
        Num.precision = old


@_special_guard
def bessely(nu, z):
    """The Bessel function of the second kind Y_nu(z)."""
    nu, z = Num(nu), Num(z)
    if not z:
        raise ValueError("Y is infinite at z = 0")
    if _asymptotic_ok(z) and z.real > 0:
        jy = _bessel_jy_asymptotic(nu, z)
        if jy is not None:
            return jy[1]

    def formula(v):
        return (_besselj_series(v, z) * cos(Num.pi() * v) - _besselj_series(-v, z)) / _sinpi(v)
    return _limit_in_order(nu, formula)


def _besseli_series(nu, z):
    if _is_pole(nu + 1):
        return _besseli_series(-nu, z)           # I_{-n} = I_n
    if not z:
        return Num(1) if not nu else Num(0)
    return exp(nu * ln(z / 2)) * _rgamma(nu + 1) * _series_with_guard([], [nu + 1], z * z / 4)


@_special_guard
def besseli(nu, z):
    """The modified Bessel function of the first kind I_nu(z)."""
    return _besseli_series(Num(nu), Num(z))


@_special_guard
def besselk(nu, z):
    """The modified Bessel function of the second kind K_nu(z)."""
    nu, z = Num(nu), Num(z)
    if not z:
        raise ValueError("K is infinite at z = 0")
    if _asymptotic_ok(z) and z.real > 0:
        mu = 4 * nu * nu
        total, term = Num(1), Num(1)
        tiny = Num(10) ** -(Num.precision + 2)
        ok, smallest = False, None
        for k in range(1, 4 * Num.precision + 200):
            term = term * (mu - (2 * k - 1) ** 2) / (k * 8 * z)
            total += term
            if abs(term) <= tiny:
                ok = True
                break
            if smallest is not None and abs(term) > smallest:
                break
            smallest = abs(term) if smallest is None else min(smallest, abs(term))
        if ok:
            return sqrt(Num.pi() / (2 * z)) * exp(-z) * total
    # K = pi/2 (I_-nu - I_nu) / sin(nu pi): much cancellation for large z
    extra = _to_int((abs(z.real) * Num("0.87"))._re) + 5
    old = Num.precision
    Num.precision = old + extra
    try:
        def formula(v):
            return Num.pi() / 2 * (_besseli_series(-v, z) - _besseli_series(v, z)) / _sinpi(v)
        return _limit_in_order(nu, formula, target=old)
    finally:
        Num.precision = old


@_special_guard
def hankel1(nu, z):
    """The Hankel function H1_nu(z) = J_nu(z) + i Y_nu(z)."""
    nu, z = Num(nu), Num(z)
    if z.imag > 0:          # H1 is small here: J + iY would cancel, so use K
        return 2 / (Num.pi() * I) * exp(-I * nu * Num.pi() / 2) * besselk(nu, -I * z)
    return besselj(nu, z) + I * bessely(nu, z)


@_special_guard
def hankel2(nu, z):
    """The Hankel function H2_nu(z) = J_nu(z) - i Y_nu(z)."""
    nu, z = Num(nu), Num(z)
    if z.imag < 0:
        return -2 / (Num.pi() * I) * exp(I * nu * Num.pi() / 2) * besselk(nu, I * z)
    return besselj(nu, z) - I * bessely(nu, z)


# ---------------------------------------------------------------------------
# The Riemann zeta function and friends
# ---------------------------------------------------------------------------

def _zeta_euler_maclaurin(s):
    """zeta(s) by Euler-Maclaurin summation; returns (value, size of the
    terms that were added up)."""
    d = Num.precision
    t = abs(s.imag)
    N = _to_int((Num(d) * Num("0.4") + t / (2 * Num.pi()))._re) + 10
    tiny = Num(10) ** -(d + 3)
    fact = [1]
    while True:
        total, size = Num(0), Num(0)
        for n in range(1, N):
            term = exp(-s * ln(Num(n)))
            total += term
            size += abs(term)
        Ns = exp(-s * ln(Num(N)))
        total += N * Ns / (s - 1) + Ns / 2
        # the Bernoulli correction terms
        rising = s                                   # s (s+1) ... (s+2k-2)
        power = Ns / N                               # N**(-s-1)
        ok, previous = False, None
        k = 1
        while k < 4 * d + 200:
            while len(fact) <= 2 * k:
                fact.append(fact[-1] * len(fact))
            a, b = _bernoulli_fraction(2 * k)
            term = Num(a) / (b * fact[2 * k]) * rising * power
            total += term
            size_t = abs(term)
            if size_t <= tiny * (abs(total) + tiny):
                ok = True
                break
            if previous is not None and size_t > previous:
                break                                # the series turned: need a bigger N
            previous = size_t
            rising = rising * (s + 2 * k - 1) * (s + 2 * k)
            power = power / (N * N)
            k += 1
        if ok:
            return total, max(size, Num(1))
        N = N * 3 // 2 + 10


def _zeta_value(s):
    """zeta(s) at the current precision, with extra digits when it is
    small next to the terms (near a zero)."""
    old = Num.precision
    try:
        for _ in range(6):
            value, size = _zeta_euler_maclaurin(s)
            if not value:
                return value
            lost = _digits(_to_int((size / abs(value))._re) + 1)
            if lost <= 2:
                return value
            Num.precision += lost + 5
            s = s + 0
        return value
    finally:
        Num.precision = old


@_special_guard
def zeta(s):
    """The Riemann zeta function zeta(s), for real or complex s != 1.

        zeta(2)                 # pi**2 / 6
        zeta(Num("0.5") + I*Num("14.134725141734693790457251983562470270784257115699"))   # ~0
        zeta(-1)                # -1/12
    """
    s = Num(s)
    if s == 1:
        raise ValueError("zeta has a pole at s = 1")
    if s.is_real() and s.is_integer():
        n = int(s)
        if n == 0:
            return Num(-1) / 2
        if n < 0:
            if n % 2 == 0:
                return Num(0)                        # the trivial zeros
            a, b = _bernoulli_fraction(1 - n)
            return -Num(a) / (b * (1 - n))
        if n % 2 == 0 and n <= 4 * Num.precision + 100:
            a, b = _bernoulli_fraction(n)
            fact = 1
            for k in range(2, n + 1):
                fact *= k
            return (-1) ** (n // 2 + 1) * Num(a) * (2 * Num.pi()) ** n / (b * 2 * fact)
    if s.real < 0:
        # functional equation: zeta(s) = 2^s pi^(s-1) sin(pi s/2) Gamma(1-s) zeta(1-s)
        Num.precision += _digits(_to_int(abs(s)._re) + 1) * 2
        return (exp(s * ln(Num(2))) * exp((s - 1) * ln(Num.pi())) * _sinpi(s / 2)
                * gamma(1 - s) * _zeta_value(1 - s))
    Num.precision += _digits(_to_int(abs(s.imag)._re) + 1)
    return _zeta_value(s)


@_special_guard
def xi(s):
    """The Riemann xi function xi(s) = s (s-1) pi^(-s/2) Gamma(s/2) zeta(s) / 2.
    It is entire, real on the real axis and on the critical line, and
    xi(s) = xi(1 - s)."""
    s = Num(s)
    if s == 0 or s == 1:
        return Num(1) / 2
    if s.real < Num("0.5"):
        s = 1 - s                                   # xi(s) = xi(1 - s)
    Num.precision += _digits(_to_int(abs(s)._re) + 1)
    value = s * (s - 1) / 2 * exp(-s / 2 * ln(Num.pi())) * gamma(s / 2) * zeta(s)
    if s.real == Num("0.5") or s.is_real():
        value = value.real
    return value


@_special_guard
def siegeltheta(t):
    """The Riemann-Siegel theta function:
    theta(t) = Im(log Gamma(1/4 + i t/2)) - (t/2) ln(pi), for real t
    (continuous, with no jumps of 2 pi). Complex t with |Im t| < 1/2 works too."""
    t = Num(t)
    if abs(t.imag) >= Num("0.5"):
        raise ValueError("siegeltheta needs |Im t| < 1/2")
    Num.precision += 2 * _digits(_to_int(abs(t)._re) + 2)
    a = loggamma(Num(1) / 4 + I * t / 2)
    if t.is_real():
        return a.imag - t / 2 * ln(Num.pi())
    b = loggamma(Num(1) / 4 - I * t / 2)
    return -I / 2 * (a - b) - t / 2 * ln(Num.pi())


@_special_guard
def siegelz(t):
    """The Riemann-Siegel Z function Z(t) = e^(i theta(t)) zeta(1/2 + i t).
    It is real for real t, with |Z(t)| = |zeta(1/2 + i t)|, and its sign
    changes mark the zeros of zeta on the critical line."""
    t = Num(t)
    Num.precision += 2 * _digits(_to_int(abs(t)._re) + 2)
    value = exp(I * siegeltheta(t)) * zeta(Num(1) / 2 + I * t)
    return value.real if t.is_real() else value


# ---------------------------------------------------------------------------
# Hurwitz zeta, Dirichlet eta/beta/L, polylogarithm, Lerch transcendent
# ---------------------------------------------------------------------------

def _bernoulli_poly(m, a):
    """The Bernoulli polynomial B_m(a)."""
    total = Num(0)
    for j in range(m + 1):
        num, den = _bernoulli_fraction(j)
        if num:
            total += _binomial(m, j) * Num(num) / den * a ** (m - j)
    return total


_em_cache = [None]     # (s0, a, dict) while lerchphi needs zeta(s0 - k, a) for many k


def _em_power(s, a, w, n):
    """w**-s with w = a + n, reusing w**-s0 when s = s0 - k (k a whole number)."""
    cache = _em_cache[0]
    if cache is not None and cache[1] == a:
        k = cache[0] - s
        if k.is_real() and k.is_integer() and 0 <= k:
            k = int(k)
            key = (n, Num.precision)
            entry = cache[2].get(key)
            if entry is None or entry[0] > k:
                entry = [0, exp(-cache[0] * ln(w))]
                cache[2][key] = entry
            if entry[0] < k:
                entry[1] = entry[1] * w ** (k - entry[0])
                entry[0] = k
            return entry[1]
    return exp(-s * ln(w))


def _hurwitz_em(s, a):
    """zeta(s, a) by Euler-Maclaurin; returns (value, size of the terms)."""
    d = Num.precision
    target = Num(d) * Num("0.4") + abs(s.imag) / (2 * Num.pi()) + abs(s) / 4 + 10
    N = max(0, _to_int((target - a.real)._re) + 1)
    tiny = Num(10) ** -(d + 3)
    fact = [1]
    while True:
        total, size = Num(0), Num(0)
        for n in range(N):
            w = a + n
            if not w:
                raise ValueError("the Hurwitz zeta function has a pole here (a + n = 0)")
            term = _em_power(s, a, w, n)
            total += term
            size += abs(term)
        w = a + N
        ws = _em_power(s, a, w, N)
        total += w * ws / (s - 1) + ws / 2
        size = max(size, abs(w * ws / (s - 1)), abs(ws))
        rising, power = s, ws / w
        ok, previous, k = False, None, 1
        while k < 4 * d + 200:
            while len(fact) <= 2 * k:
                fact.append(fact[-1] * len(fact))
            num, den = _bernoulli_fraction(2 * k)
            term = Num(num) / (den * fact[2 * k]) * rising * power
            total += term
            t = abs(term)
            if t <= tiny * (size + tiny):
                ok = True
                break
            if previous is not None and t > previous:
                break
            previous = t
            rising = rising * (s + 2 * k - 1) * (s + 2 * k)
            power = power / (w * w)
            k += 1
        if ok:
            return total, size
        N = N * 3 // 2 + 10


def _hurwitz(s, a):
    if s == 1:
        raise ValueError("the Hurwitz zeta function has a pole at s = 1")
    if s.is_real() and s.is_integer() and s <= 0:
        m = 1 - int(s)                                # zeta(-n, a) = -B_{n+1}(a)/(n+1)
        return -_bernoulli_poly(m, a) / m
    if a.is_real() and s.real < -(Num(Num.precision) * Num("0.3") + 5):
        return _hurwitz_fourier(s, a)
    old = Num.precision
    cache = _em_cache[0]
    added = cache[3] if cache is not None and cache[1] == a else 0
    Num.precision = old + added
    try:
        for _ in range(4):
            value, size = _hurwitz_em(s, a)
            if not value:
                return value
            lost = _digits(_to_int((size / abs(value))._re) + 1)
            if lost <= added + 2:
                return value
            added = lost + 5
            if cache is not None and cache[1] == a:
                cache[3] = added
            Num.precision = old + added
        return value
    finally:
        Num.precision = old


def _hurwitz_fourier(s, a):
    """zeta(s, a) for real a and Re s very negative, by Hurwitz's formula
    zeta(1 - x, a) = 2 Gamma(x) / (2 pi)^x * sum cos(pi x/2 - 2 pi n a) / n^x,
    after moving a into (0, 1]."""
    extra = Num(0)
    m = 0
    while a > 1:                                  # zeta(s, a) = zeta(s, a-1) - (a-1)^-s
        a -= 1
        extra -= exp(-s * ln(a))
    while a <= 0:                                 # zeta(s, a) = zeta(s, a+1) + a^-s
        extra += exp(-s * ln(a))
        a += 1
    x = 1 - s
    two_pi = 2 * Num.pi()
    total = Num(0)
    tiny = Num(10) ** -(Num.precision + 3)
    n = 1
    while True:
        term = cos(Num.pi() * x / 2 - two_pi * n * a) * exp(-x * ln(Num(n)))
        total += term
        if abs(exp(-x * ln(Num(n)))) <= tiny * (abs(total) + tiny) and n > 1:
            break
        n += 1
    return 2 * gamma(x) * exp(-x * ln(two_pi)) * total + extra


@_special_guard
def hurwitz_zeta(s, a=1):
    """The Hurwitz zeta function zeta(s, a) = sum of (n + a)**-s over
    n = 0, 1, 2, ... (continued to all s != 1). hurwitz_zeta(s, 1) = zeta(s)."""
    s, a = Num(s), Num(a)
    if _is_pole(a):
        raise ValueError("the Hurwitz zeta function isn't defined for a = 0, -1, -2, ...")
    Num.precision += _digits(_to_int(abs(s)._re) + 1)
    return _hurwitz(s, a)


def _cancel_guard(s, centre=1):
    """Extra digits for formulas that cancel near s = centre."""
    gap = abs(s - centre)
    if not gap:
        return 0
    return max(0, -_top(gap._re if gap.is_real() else gap._re)) + 5


@_special_guard
def dirichlet_eta(s):
    """The Dirichlet eta function (alternating zeta):
    eta(s) = 1 - 2**-s + 3**-s - ... = (1 - 2**(1-s)) zeta(s); eta(1) = ln 2."""
    s = Num(s)
    if s == 1:
        return ln(Num(2))
    Num.precision += _cancel_guard(s)
    return (1 - exp((1 - s) * ln(Num(2)))) * zeta(s)


@_special_guard
def dirichlet_beta(s):
    """The Dirichlet beta function beta(s) = 1 - 3**-s + 5**-s - 7**-s + ...
    beta(1) = pi/4, beta(2) is Catalan's constant."""
    s = Num(s)
    if s == 1:
        return Num.pi() / 4
    Num.precision += _cancel_guard(s)
    return exp(-s * ln(Num(4))) * (_hurwitz(s, Num(1) / 4) - _hurwitz(s, Num(3) / 4))


@_special_guard
def dirichlet_l(s, chi):
    """The Dirichlet L-function L(s, chi) = sum of chi(n) n**-s, for a
    periodic chi given by its values over one period [chi(0), chi(1), ...,
    chi(k-1)] (like mpmath.dirichlet).

        dirichlet_l(s, [0, 1, 0, -1])     # the Dirichlet beta function
        dirichlet_l(s, [1])               # the Riemann zeta function
    """
    s = Num(s)
    chi = [Num(c) for c in chi]
    k = len(chi)
    if not k:
        raise ValueError("chi needs at least one value")
    total_chi = sum(chi, Num(0))
    if s == 1:
        if total_chi:
            raise ValueError("L(s, chi) has a pole at s = 1 (the values of chi don't add to 0)")
        return -sum((chi[j % k] * digamma(Num(j) / k) for j in range(1, k + 1) if chi[j % k]),
                    Num(0)) / k
    if s.is_real() and s.is_integer() and s <= 0:
        # L(-n, chi) = -k^n/(n+1) sum chi(j) B_{n+1}(j/k), done in exact fractions
        m = 1 - int(s)
        den_all = 1
        parts = []
        for i in range(m + 1):
            bn, bd = _bernoulli_fraction(i)
            parts.append((_binomial(m, i) * bn, bd))
            den_all = den_all * bd // _gcd(den_all, bd)
        total = Num(0)
        for j in range(1, k + 1):
            c = chi[j % k]
            if c:
                # B_m(j/k) * k^m * den_all as an exact integer
                whole = sum(p * (den_all // d) * j ** (m - i) * k ** i for i, (p, d) in enumerate(parts))
                total += c * whole
        return -total * Num(k) ** (m - 1) / (Num(k) ** m * den_all * m)
    Num.precision += _cancel_guard(s) + _digits(_to_int(abs(s)._re) + 1)
    total = Num(0)
    for j in range(1, k + 1):
        c = chi[j % k]
        if c:
            total += c * _hurwitz(s, Num(j) / k)
    if s.is_real() and s.is_integer() and s <= 0:
        return Num(k) ** (-int(s)) * total          # exact rational values
    return exp(-s * ln(Num(k))) * total


def _eulerian_polylog(n, z):
    """Li_{-n}(z) exactly, a rational function of z."""
    w = z / (1 - z)
    # Stirling numbers of the second kind S(n+1, j)
    S = [[1]]
    for i in range(1, n + 2):
        row = [0] * (i + 1)
        for j in range(1, i + 1):
            row[j] = (S[i - 1][j - 1] if j - 1 < len(S[i - 1]) else 0) + \
                     j * (S[i - 1][j] if j < len(S[i - 1]) else 0)
        S.append(row)
    total, fact = Num(0), 1
    for k in range(n + 1):
        if k:
            fact *= k
        total += fact * S[n + 1][k + 1] * w ** (k + 1)
    return total


def _polylog_series(s, z):
    total, power = Num(0), z
    tiny = Num(10) ** -(Num.precision + 2)
    k = 1
    while True:
        term = power * exp(-s * ln(Num(k)))
        total += term
        if abs(term) <= tiny * (abs(total) + tiny) and k > 3:
            return total
        k += 1
        power *= z
        if k > 200000:
            raise ArithmeticError("the polylog series converges too slowly")


def _polylog_log_series(s, z):
    """Li_s(e^mu) = Gamma(1-s)(-mu)^(s-1) + sum zeta(s-k) mu^k/k!  (|mu| < 2 pi)."""
    mu = ln(z)
    tiny = Num(10) ** -(Num.precision + 2)
    integer = s.is_real() and s.is_integer()
    n = int(s) if integer else None
    if integer:
        H = sum((Num(1) / j for j in range(1, n)), Num(0))
        fact = 1
        for j in range(2, n):
            fact *= j
        total = mu ** (n - 1) / fact * (H - ln(-mu))
    else:
        total = gamma(1 - s) * exp((s - 1) * ln(-mu))
    term_power, kfact = Num(1), 1
    k = 0
    quiet = 0
    while True:
        if not (integer and k == n - 1):
            term = zeta(s - k) * term_power / kfact
            total += term
            if abs(term) <= tiny * (abs(total) + tiny):
                quiet += 1
                if quiet >= 3 and (not integer or k > n):
                    return total
            else:
                quiet = 0
        k += 1
        kfact *= k
        term_power *= mu
        if k > 5000:
            raise ArithmeticError("the polylog expansion converges too slowly")


@_special_guard
def polylog(s, z):
    """The polylogarithm Li_s(z) = z + z**2/2**s + z**3/3**s + ..., for any
    complex s and z (principal branch, cut along z > 1 for the usual s).

        polylog(2, 1)          # pi**2 / 6
        polylog(2, Num("0.5")) # pi**2/12 - ln(2)**2/2
        polylog(1, z)          # -ln(1 - z)
        polylog(-1, z)         # z / (1 - z)**2
    """
    s, z = Num(s), Num(z)
    if not z:
        return Num(0)
    if s.is_real() and s.is_integer() and s <= 0:
        if z == 1:
            raise ValueError(f"Li_{int(s)}(z) has a pole at z = 1")
        return _eulerian_polylog(-int(s), z)
    if z == 1:
        if s == 1:
            raise ValueError("Li_1(z) = -ln(1 - z) has a pole at z = 1")
        return zeta(s)
    if s == 1:
        return -ln(1 - z)
    size = abs(z)
    if size <= Num("0.75"):
        return _polylog_series(s, z)
    if size >= Num("1.4"):
        # inversion: Li_s(z) + e^(i pi s) Li_s(1/z) = (2 pi i)^s / Gamma(s) zeta(1-s, 1/2 + ln(-z)/(2 pi i))
        sign = 1 if z.imag > 0 or (z.is_real() and z < 0) else -1
        two_pi_i = 2 * Num.pi() * I * sign
        b = Num(1) / 2 + ln(-z) / two_pi_i
        right = exp(s * ln(two_pi_i)) * _rgamma(s) * _hurwitz(1 - s, b)
        value = right - exp(I * Num.pi() * s * sign) * _polylog_series(s, 1 / z)
        if s.is_real() and z.is_real() and z < 0:
            value = value.real                     # real there; drop rounding noise
        return value
    return _polylog_log_series(s, z)


@_special_guard
def lerchphi(z, s, a):
    """The Lerch transcendent Phi(z, s, a) = sum of z**n / (n + a)**s over
    n = 0, 1, 2, ...; Phi(1, s, a) is the Hurwitz zeta function and
    z Phi(z, s, 1) is the polylogarithm. Works for |z| < 1 and, by
    analytic continuation, where |ln z| < 2 pi."""
    z, s, a = Num(z), Num(s), Num(a)
    if _is_pole(a):
        raise ValueError("Phi isn't defined for a = 0, -1, -2, ...")
    if z == 1:
        return _hurwitz(s, a)
    if not z:
        return exp(-s * ln(a))
    if abs(z) <= Num("0.85"):
        old = Num.precision
        added = 0
        try:
            for _ in range(4):
                total, size, power = Num(0), Num(0), Num(1)
                tiny = Num(10) ** -(Num.precision + 2)
                n = 0
                while True:
                    term = power * exp(-s * ln(a + n))
                    total += term
                    size = max(size, abs(term))
                    if abs(term) <= tiny * (abs(total) + tiny) and n > 3 and abs(a + n) > abs(s):
                        break
                    n += 1
                    power *= z
                    if n > 200000:
                        raise ArithmeticError("the Lerch series converges too slowly")
                lost = _digits(_to_int((size / max(abs(total), tiny))._re) + 1)
                if lost <= added + 2:
                    return total
                added = lost + 5
                Num.precision = old + added
        finally:
            Num.precision = old
        return total
    mu = ln(z)
    if abs(mu) >= 2 * Num.pi() * Num("0.95"):
        raise ValueError("lerchphi here is for |z| < 1 or |ln z| < 2 pi")

    integer = s.is_real() and s.is_integer() and s >= 1

    def formula(s_):
        tiny = Num(10) ** -(Num.precision + 2)
        if integer:
            # at s = n the two singular pieces combine into a digamma term
            n = int(s_)
            fact = 1
            for j in range(2, n):
                fact *= j
            total = (digamma(Num(n)) - digamma(a) - ln(-mu)) * mu ** (n - 1) / fact
        else:
            total = gamma(1 - s_) * exp((s_ - 1) * ln(-mu))
        power, kfact, k, quiet = Num(1), 1, 0, 0
        while True:
            if integer and k == int(s_) - 1:
                k += 1
                kfact *= k
                power *= mu
                continue
            term = _hurwitz(s_ - k, a) * power / kfact
            total += term
            if abs(term) <= tiny * (abs(total) + tiny):
                quiet += 1
                if quiet >= 3:
                    break
            else:
                quiet = 0
            k += 1
            kfact *= k
            power *= mu
            if k > 5000:
                raise ArithmeticError("the Lerch expansion converges too slowly")
        return exp(-a * mu) * total
    _em_cache[0] = [s, a, {}, 0]
    try:
        value = formula(s)
    finally:
        _em_cache[0] = None
    if z.is_real() and s.is_real() and a.is_real() and z < 1 and a > 0:
        value = value.real                         # real there; drop rounding noise
    return value


# ---------------------------------------------------------------------------
# The error-function family, exponential and trigonometric integrals, Airy
# ---------------------------------------------------------------------------

def _big_cutoff():
    """|z| past which the large-z expansions of E1 (and |z|**2 for erfc)
    reach the working precision."""
    return Num(Num.precision + 5) * Num("2.31") + 10


def _asym_series(ratio, limit=None):
    """1 + t1 + t2 + ... with t_k = t_{k-1} * ratio(k), summed while the
    terms shrink; None if they start growing before reaching the precision."""
    tiny = Num(10) ** -(Num.precision + 3)
    total, term = Num(1), Num(1)
    previous = None
    k = 1
    while True:
        term = term * ratio(k)
        size = abs(term)
        if size <= tiny * abs(total):
            return total + term
        if previous is not None and size > previous:
            return None
        total += term
        previous = size
        k += 1
        if limit and k > limit:
            return None


def _with_digits(extra, fn, *args):
    """fn(*args) worked out with extra digits."""
    old = Num.precision
    Num.precision = old + max(0, _to_int(Num(extra)._re) + 1)
    try:
        args = [a + 0 if isinstance(a, Num) else a for a in args]
        return fn(*args)
    finally:
        Num.precision = old


def _real_part_if(flag, value):
    return value.real if flag else value


# ---- error functions ----

def _erf_series(z):
    """erf(z) = 2z/sqrt(pi) 1F1(1/2; 3/2; -z**2)."""
    return 2 * z / sqrt(Num.pi()) * _series_with_guard([Num(1) / 2], [Num(3) / 2], -z * z)


def _erfc_fraction(z):
    """erfc(z) for Re z > 0 by Laplace's continued fraction
    erfc(z) = e^(-z^2)/sqrt(pi) / (z + (1/2)/(z + 1/(z + (3/2)/(z + ...))))."""
    tiny = Num(10) ** -(2 * Num.precision)
    eps = Num(10) ** -(Num.precision + 2)
    f = z
    C, D = f, Num(0)
    k = 1
    while True:
        a = Num(k) / 2
        D = z + a * D
        D = 1 / (D if D else tiny)
        C = z + a / (C if C else tiny)
        delta = C * D
        f *= delta
        if abs(delta - 1) <= eps:
            break
        k += 1
        if k > 200000:
            raise ArithmeticError("the erfc continued fraction isn't converging")
    return exp(-z * z) / (sqrt(Num.pi()) * f)


def _erfc_asymptotic(z):
    """erfc(z) ~ e^(-z^2)/(z sqrt(pi)) sum (-1)^k (2k-1)!!/(2z^2)^k, Re z > 0."""
    w = 2 * z * z
    total = _asym_series(lambda k: -(2 * k - 1) / w)
    if total is None:
        return None
    return exp(-z * z) / (z * sqrt(Num.pi())) * total


def _fraction_region(z):
    return z.real >= 4 and z.real * 2 >= abs(z.imag)


def _erfc_right(z):
    """erfc(z) for Re z >= 0."""
    if abs(z) ** 2 > _big_cutoff():
        value = _erfc_asymptotic(z)
        if value is not None:
            return value
    if _fraction_region(z):
        return _erfc_fraction(z)
    # 1 - erf(z) loses about Re(z^2)/ln(10) digits
    extra = max(Num(0), (z * z).real) * Num("0.4343") + 5
    return _with_digits(extra, lambda w: 1 - _erf_series(w), z)


def _erf(z):
    if not z:
        return Num(0)
    if z.real < 0:
        return -_erf(-z)
    if abs(z) ** 2 > _big_cutoff() or _fraction_region(z):
        value = 1 - _erfc_right(z)
    else:
        value = _erf_series(z)
    if z.is_real():
        return value.real
    if not z.real:                       # erf(iy) = i erfi(y) is purely imaginary
        return I * value.imag
    return value


def _erfc(z):
    if z.real < 0:
        value = 2 - _erfc_right(-z)
    else:
        value = _erfc_right(z)
    return value.real if z.is_real() else value


@_special_guard
def erf(z):
    """The error function erf(z) = 2/sqrt(pi) * integral of e**(-t**2) from
    0 to z, for real or complex z."""
    return _erf(Num(z))


@_special_guard
def erfc(z):
    """The complementary error function erfc(z) = 1 - erf(z), accurate even
    when it is tiny (erfc(30) ~ 2.6e-393)."""
    return _erfc(Num(z))


@_special_guard
def erfi(z):
    """The imaginary error function erfi(z) = -i erf(iz)
    = 2/sqrt(pi) * integral of e**(t**2) from 0 to z."""
    z = Num(z)
    value = -I * _erf(I * z)
    return value.real if z.is_real() else value


@_special_guard
def erfinv(x):
    """The inverse error function: erfinv(erf(y)) = y, for real -1 < x < 1."""
    x = Num(x)
    if not x.is_real():
        raise ValueError("erfinv is for real x between -1 and 1")
    if not x:
        return Num(0)
    if abs(x) >= 1:
        raise ValueError("erfinv(x) needs -1 < x < 1")
    if x < 0:
        return -erfinv(-x)
    rest = 1 - x                                  # exact, since x is exact
    root_pi = sqrt(Num.pi())
    if x < Num("0.7"):
        y = root_pi / 2 * x * (1 + Num.pi() * x * x / 12)
    else:
        t = sqrt(-ln(rest))
        y = sqrt(max(Num("0.1"), -ln(rest * t * root_pi)))
    eps = Num(10) ** -(Num.precision // 3)
    close = False
    for _ in range(200):
        f = (rest - _erfc(y)) if y > 1 else (_erf(y) - x)     # erf(y) - x
        fp = 2 / root_pi * exp(-y * y)
        step = f / (fp + y * f)                               # Halley
        y -= step
        if close:                     # one more cubic step after getting close
            return y
        close = abs(step) <= eps * abs(y)
    raise ArithmeticError("erfinv didn't converge")


@_special_guard
def dawson(z):
    """Dawson's function F(z) = e**(-z**2) * integral of e**(t**2) from 0 to z
    = sqrt(pi)/2 e**(-z**2) erfi(z)."""
    z = Num(z)
    if not z:
        return Num(0)
    if abs(z) ** 2 > _big_cutoff():
        w = 2 * z * z
        total = _asym_series(lambda k: (2 * k - 1) / w)
        if total is not None:
            value = total / (2 * z)
            if z.is_real():
                return value
            sign = 1 if z.imag > 0 else -1
            return value + sign * I * sqrt(Num.pi()) / 2 * exp(-z * z)
    value = sqrt(Num.pi()) / 2 * exp(-z * z) * (-I * _erf(I * z))
    return value.real if z.is_real() else value


def _fresnel_series(z, sine):
    """S or C by their power series (for |z| up to a few)."""
    h = Num.pi() / 2
    tiny = Num(10) ** -(Num.precision + 3)
    if sine:
        power, k, total = h * z ** 3, 0, Num(0)       # (pi/2) z^3 / (1! * 3)
        fact = 1
        step = -(h * h) * z ** 4
        while True:
            term = power / (fact * (4 * k + 3))
            total += term
            if abs(term) <= tiny * abs(total):
                return total
            k += 1
            fact *= (2 * k) * (2 * k + 1)
            power *= step
    power, k, total = z, 0, Num(0)
    fact = 1
    step = -(h * h) * z ** 4
    while True:
        term = power / (fact * (4 * k + 1))
        total += term
        if abs(term) <= tiny * abs(total):
            return total
        k += 1
        fact *= (2 * k - 1) * (2 * k)
        power *= step


def _fresnel(z, sine):
    if not z:
        return Num(0)
    if abs(z) <= 2:
        extra = abs(z) ** 2 * Num("0.7") + 5
        value = _with_digits(extra, _fresnel_series, z, sine)
    else:
        k = sqrt(Num.pi()) / 2 * z
        a = _erf((1 + I) * k)
        b = _erf((1 - I) * k)
        if sine:
            value = (1 + I) / 4 * (a - I * b)
        else:
            value = (1 - I) / 4 * (a + I * b)
    return value.real if z.is_real() else value


@_special_guard
def fresnels(z):
    """The Fresnel integral S(z) = integral of sin(pi t**2 / 2) from 0 to z."""
    return _fresnel(Num(z), True)


@_special_guard
def fresnelc(z):
    """The Fresnel integral C(z) = integral of cos(pi t**2 / 2) from 0 to z."""
    return _fresnel(Num(z), False)


# ---- exponential integrals ----

def _e1_series(z):
    """E1(z) = -gamma - ln z - sum (-z)^k/(k k!)."""
    tiny = Num(10) ** -(Num.precision + 3)
    total, term, k = Num(0), Num(1), 1
    while True:
        term = term * -z / k
        piece = term / k
        total += piece
        if abs(piece) <= tiny * (abs(total) + 1):
            break
        k += 1
    return -euler_gamma() - ln(z) - total


def _e1(z):
    if not z:
        raise ValueError("E1 is infinite at z = 0")
    size = abs(z)
    if size > _big_cutoff():
        total = _asym_series(lambda k: -k / z)
        if total is not None:
            return exp(-z) / z * total
    if size >= 3 and z.real > 0:
        return _upper_fraction(Num(0), z)
    extra = (size + z.real) * Num("0.4343") + 5
    return _with_digits(extra, _e1_series, z)


def _ei_real(x):
    """Ei(x) for real x != 0."""
    if x < 0:
        return -_e1(-x).real
    if x > _big_cutoff():
        total = _asym_series(lambda k: k / x)
        if total is not None:
            return exp(x) / x * total
    tiny = Num(10) ** -(Num.precision + 3)
    total, term, k = Num(0), Num(1), 1
    while True:
        term = term * x / k
        piece = term / k
        total += piece
        if piece <= tiny * total:
            break
        k += 1
    return euler_gamma() + ln(x) + total


def _ei(z):
    if not z:
        raise ValueError("Ei is infinite at z = 0")
    if z.is_real():
        return _ei_real(z)
    sign = 1 if z.imag > 0 else -1
    return -_e1(-z) + sign * I * Num.pi()


@_special_guard
def e1(z):
    """The exponential integral E1(z) = integral of e**(-t)/t from z to
    infinity (principal branch, cut along the negative real axis)."""
    z = Num(z)
    value = _e1(z)
    return value.real if z.is_real() and z > 0 else value


@_special_guard
def ei(z):
    """The exponential integral Ei(z) = gamma + ln z + sum z**k/(k k!)
    (the principal value of the integral of e**t/t from -infinity to z
    for real z)."""
    return _ei(Num(z))


def _expint_whole(n, z):
    """E_n(z) for a whole number n >= 2 (series near 0, else the fraction)."""
    size = abs(z)
    if size >= 3 and z.real > 0:
        return _upper_fraction(Num(1 - n), z) * z ** (n - 1)

    def series(z):
        tiny = Num(10) ** -(Num.precision + 3)
        # E_n(z) = (-z)^(n-1)/(n-1)! (psi(n) - ln z) - sum_{k != n-1} (-z)^k / ((k - n + 1) k!)
        psi = -euler_gamma() + sum((Num(1) / j for j in range(1, n)), Num(0))
        fact = 1
        for j in range(2, n):
            fact *= j
        value = (-z) ** (n - 1) / fact * (psi - ln(z))
        total, term, k = Num(0), Num(1), 0
        while True:
            if k != n - 1:
                piece = term / (k - n + 1)
                total += piece
                if k > n and abs(piece) <= tiny * (abs(total) + abs(value) + tiny):
                    break
            k += 1
            term = term * -z / k
        return value - total
    extra = (size + z.real) * Num("0.4343") + 5
    return _with_digits(extra, series, z)


@_special_guard
def expint(n, z):
    """The generalized exponential integral E_n(z) = integral of
    e**(-z t)/t**n from 1 to infinity = z**(n-1) Gamma(1 - n, z).
    n may be any real or complex number; expint(1, z) = e1(z)."""
    n, z = Num(n), Num(z)
    real_answer = z.is_real() and z > 0 and n.is_real()
    if not z:
        if n.real > 1:
            return 1 / (n - 1)
        raise ValueError("E_n(0) is infinite when Re n <= 1")
    if abs(z) > _big_cutoff() + abs(n):
        total = _asym_series(lambda k: -(n + k - 1) / z)
        if total is not None:
            return _real_part_if(real_answer, exp(-z) / z * total)
    if n.is_real() and n.is_integer():
        m = int(n)
        if m == 0:
            value = exp(-z) / z
        elif m == 1:
            value = _e1(z)
        elif m > 1:
            value = _expint_whole(m, z)
        else:
            value = _expint_general(n, z)
    else:
        value = _expint_general(n, z)
    return _real_part_if(real_answer, value)


def _expint_general(n, z):
    # the power series inside upper_gamma cancels by about (|z| - Re z)/ln 10 digits
    extra = (abs(z) - z.real) * Num("0.4343") + 5
    return _with_digits(extra, lambda n, z: exp((n - 1) * ln(z)) * upper_gamma(1 - n, z), n, z)


@_special_guard
def li(z, offset=False):
    """The logarithmic integral li(z) = integral of 1/ln t from 0 to z
    (= Ei(ln z)). offset=True gives Li(z) = li(z) - li(2), the integral
    from 2, which is close to the number of primes up to z."""
    z = Num(z)
    if z == 1:
        raise ValueError("li is infinite at z = 1")
    value = Num(0) if not z else _ei(ln(z))
    if offset:
        value -= _ei(ln(Num(2)))
    return value.real if z.is_real() and z >= 0 else value


# ---- sine and cosine integrals ----

_TRIG_SERIES_LIMIT = 4


def _odd_series(z, sign):
    """sum sign^k z^(2k+1)/((2k+1)(2k+1)!)  (Si for sign -1, Shi for +1)."""
    tiny = Num(10) ** -(Num.precision + 3)
    z2 = sign * z * z
    total, term, k = Num(0), z, 0
    while True:
        piece = term / (2 * k + 1)
        total += piece
        if abs(piece) <= tiny * abs(total):
            return total
        k += 1
        term = term * z2 / ((2 * k) * (2 * k + 1))


def _even_series(z, sign):
    """sum_{k>=1} sign^k z^(2k)/(2k (2k)!)  (Ci for sign -1, Chi for +1)."""
    tiny = Num(10) ** -(Num.precision + 3)
    z2 = sign * z * z
    total, term, k = Num(0), Num(1), 0
    while True:
        k += 1
        term = term * z2 / ((2 * k - 1) * (2 * k))
        piece = term / (2 * k)
        total += piece
        if abs(piece) <= tiny * (abs(total) + 1):
            return total


def _series_guard(z):
    return abs(z) * Num("0.4343") + 5


def _shi_real(x):
    if abs(x) <= _TRIG_SERIES_LIMIT:
        return _with_digits(_series_guard(x), _odd_series, x, 1)
    a = abs(x)
    value = (_ei_real(a) + _e1(a).real) / 2
    return value if x > 0 else -value


def _chi_positive(x):
    if x <= _TRIG_SERIES_LIMIT:
        return euler_gamma() + ln(x) + _with_digits(_series_guard(x), _even_series, x, 1)
    return (_ei_real(x) - _e1(x).real) / 2


def _si(z):
    if not z:
        return Num(0)
    if z.real < 0:
        return -_si(-z)
    if not z.real:                                     # Si(iy) = i Shi(y)
        return I * _shi_real(z.imag)
    if abs(z) <= _TRIG_SERIES_LIMIT:
        return _with_digits(_series_guard(z), _odd_series, z, -1)
    return Num.pi() / 2 + (_e1(I * z) - _e1(-I * z)) / (2 * I)


def _ci(z):
    if not z:
        raise ValueError("Ci is infinite at z = 0")
    if z.real < 0:
        return _ci(-z) + ln(z) - ln(-z)
    if not z.real:                                     # Ci(iy) = Chi(|y|) + i pi/2 sign(y)
        y = z.imag
        return _chi_positive(abs(y)) + (1 if y > 0 else -1) * I * Num.pi() / 2
    if abs(z) <= _TRIG_SERIES_LIMIT:
        return euler_gamma() + ln(z) + _with_digits(_series_guard(z), _even_series, z, -1)
    return -(_e1(I * z) + _e1(-I * z)) / 2


@_special_guard
def si(z):
    """The sine integral Si(z) = integral of sin(t)/t from 0 to z."""
    z = Num(z)
    value = _si(z)
    return value.real if z.is_real() else value


@_special_guard
def ci(z):
    """The cosine integral Ci(z) = gamma + ln z + integral of (cos t - 1)/t
    from 0 to z (= -integral of cos(t)/t from z to infinity for z > 0)."""
    z = Num(z)
    value = _ci(z)
    return value.real if z.is_real() and z > 0 else value


@_special_guard
def shi(z):
    """The hyperbolic sine integral Shi(z) = integral of sinh(t)/t from 0 to z."""
    z = Num(z)
    if z.is_real():
        return _shi_real(z)
    return -I * _si(I * z)


@_special_guard
def chi(z):
    """The hyperbolic cosine integral Chi(z) = gamma + ln z + integral of
    (cosh t - 1)/t from 0 to z."""
    z = Num(z)
    if not z:
        raise ValueError("Chi is infinite at z = 0")
    if z.is_real():
        if z > 0:
            return _chi_positive(z)
        return _chi_positive(-z) + I * Num.pi()
    return _ci(I * z) - ln(I * z) + ln(z)


# ---- Airy functions ----

def _airy_series(z):
    """(Ai, Ai', Bi, Bi') by the Maclaurin series."""
    w = z ** 3 / 9
    third = Num(1) / 3
    c1 = exp(-2 * third * ln(Num(3))) * _rgamma(2 * third)
    c2 = exp(-third * ln(Num(3))) * _rgamma(third)
    f = _series_with_guard([], [2 * third], w)
    g = z * _series_with_guard([], [4 * third], w)
    fp = z * z / 2 * _series_with_guard([], [5 * third], w)
    gp = _series_with_guard([], [third], w)
    r3 = sqrt(Num(3))
    return c1 * f - c2 * g, c1 * fp - c2 * gp, r3 * (c1 * f + c2 * g), r3 * (c1 * fp + c2 * gp)


def _airy_uv(zeta):
    """The sums of u_k/zeta^k and v_k/zeta^k with signs (-1)^k, split into
    even and odd parts: returns (U_even, U_odd, V_even, V_odd) where the
    alternating sums are U_even - U_odd etc."""
    tiny = Num(10) ** -(Num.precision + 3)
    u = Num(1)
    power = Num(1)
    sums = [Num(0), Num(0), Num(0), Num(0)]
    previous = None
    k = 0
    while True:
        v = u if k == 0 else -u * (6 * k + 1) / (6 * k - 1)
        tu, tv = u * power, v * power
        sums[k % 2] += tu
        sums[2 + k % 2] += tv
        size = abs(tu) + abs(tv)
        if size <= tiny * (abs(sums[0]) + abs(sums[1]) + tiny) and k > 2:
            return sums
        if previous is not None and size > previous and k > 3:
            return None
        previous = size
        k += 1
        u = u * (6 * k - 5) * (6 * k - 3) * (6 * k - 1) / (216 * k * (2 * k - 1))
        power = power / zeta


def _airy_ai_asymptotic(z):
    """(Ai, Ai') for large |z|, or None."""
    root_pi = sqrt(Num.pi())
    if z.real >= -abs(z) / 2:                        # |arg z| <= 2 pi/3
        L = ln(z)
        q = exp(L / 4)
        zeta = Num(2) / 3 * exp(L * 3 / 2)
        s = _airy_uv(zeta)
        if s is None:
            return None
        U = s[0] - s[1]
        V = s[2] - s[3]
        e = exp(-zeta)
        return e / (2 * root_pi * q) * U, -q * e / (2 * root_pi) * V
    w = -z                                           # |arg w| < pi/3
    L = ln(w)
    q = exp(L / 4)
    zeta = Num(2) / 3 * exp(L * 3 / 2)
    s = _airy_uv_osc(zeta)
    if s is None:
        return None
    Ue, Uo, Ve, Vo = s
    angle = zeta - Num.pi() / 4
    c, sn = cos(angle), sin(angle)
    ai = (c * Ue + sn * Uo) / (root_pi * q)
    aip = q / root_pi * (sn * Ve - c * Vo)
    return ai, aip


def _airy_uv_osc(zeta):
    """sum (-1)^k u_2k/zeta^2k, sum (-1)^k u_(2k+1)/zeta^(2k+1), and the same for v."""
    tiny = Num(10) ** -(Num.precision + 3)
    u = Num(1)
    power = Num(1)
    sums = [Num(0), Num(0), Num(0), Num(0)]
    previous = None
    k = 0
    while True:
        v = u if k == 0 else -u * (6 * k + 1) / (6 * k - 1)
        sign = -1 if (k // 2) % 2 else 1
        tu, tv = sign * u * power, sign * v * power
        sums[k % 2] += tu
        sums[2 + k % 2] += tv
        size = abs(tu) + abs(tv)
        if size <= tiny * (abs(sums[0]) + abs(sums[1]) + tiny) and k > 2:
            return sums
        if previous is not None and size > previous and k > 3:
            return None
        previous = size
        k += 1
        u = u * (6 * k - 5) * (6 * k - 3) * (6 * k - 1) / (216 * k * (2 * k - 1))
        power = power / zeta


def _airy_cutoff():
    return Num(Num.precision + 5) * Num("1.15") + 5


def _zeta_of(z):
    return Num(2) / 3 * exp(ln(z) * 3 / 2) if z else Num(0)


def _ai_pair(z):
    """(Ai(z), Ai'(z))."""
    zeta = _zeta_of(z)
    if abs(zeta) > _airy_cutoff():
        pair = _airy_ai_asymptotic(z)
        if pair is not None:
            return pair
    extra = (abs(zeta) + zeta.real) * Num("0.4343") + 5
    values = _with_digits(extra, _airy_series, z)
    return values[0], values[1]


def _bi_pair(z):
    """(Bi(z), Bi'(z))."""
    zeta = _zeta_of(z)
    if abs(zeta) > _airy_cutoff():
        # Bi(z) = e^(i pi/6) Ai(omega z) + e^(-i pi/6) Ai(omega^-1 z)
        omega = exp(2 * I * Num.pi() / 3)
        a, ap = _ai_pair(omega * z)
        b, bp = _ai_pair(z / omega)
        p = exp(I * Num.pi() / 6)
        return p * a + b / p, p * omega * ap + bp / (p * omega)
    extra = (abs(zeta) - abs(zeta.real)) * Num("0.4343") + 5
    values = _with_digits(extra, _airy_series, z)
    return values[2], values[3]


def _airy_derivative(pair, z, n):
    """The n-th derivative from (F, F'), using F'' = z F:
    F^(n) = p_n(z) F + q_n(z) F', polynomials kept as coefficient lists."""
    if n == 0:
        return pair[0]
    if n == 1:
        return pair[1]
    p, q = [Num(0)], [Num(1)]                      # F' = 0 F + 1 F'

    def deriv(c):
        return [c[i] * i for i in range(1, len(c))] or [Num(0)]

    def add(a, b):
        out = [Num(0)] * max(len(a), len(b))
        for i, x in enumerate(a):
            out[i] += x
        for i, x in enumerate(b):
            out[i] += x
        return out
    for _ in range(n - 1):
        p, q = add(deriv(p), [Num(0)] + q), add(p, deriv(q))
    pv = sum((c * z ** i for i, c in enumerate(p)), Num(0))
    qv = sum((c * z ** i for i, c in enumerate(q)), Num(0))
    return pv * pair[0] + qv * pair[1]


def _airy(z, derivative, pair_fn):
    z = Num(z)
    n = int(Num(derivative))
    if Num(derivative) != n or n < 0:
        raise ValueError("derivative should be 0, 1, 2, ...")
    extra = n * 2 + 5
    value = _with_digits(extra, lambda w: _airy_derivative(pair_fn(w), w, n), z)
    return value.real if z.is_real() else value


@_special_guard
def airyai(z, derivative=0):
    """The Airy function Ai(z) (a solution of y'' = z y that decays for
    z -> +infinity), for real or complex z. derivative=n gives the n-th
    derivative (airyai(z, 1) is Ai'(z))."""
    return _airy(z, derivative, _ai_pair)


@_special_guard
def airybi(z, derivative=0):
    """The Airy function Bi(z) (the solution of y'' = z y that grows for
    z -> +infinity), for real or complex z. derivative=n gives the n-th
    derivative."""
    return _airy(z, derivative, _bi_pair)


# ---------------------------------------------------------------------------
# Elliptic integrals (Carlson forms and Legendre forms), theta functions,
# Jacobi elliptic functions and modular forms
# ---------------------------------------------------------------------------

def _log10_size(x):
    """Roughly log10 |x| (0 for x = 0)."""
    x = abs(Num(x))
    return _top(x._re) if x else 0


def _accurate_sum(terms):
    """The sum of terms(), redone with extra digits if the terms cancel."""
    old = Num.precision
    added = 0
    try:
        for _ in range(4):
            parts = terms()
            total = sum(parts, Num(0))
            biggest = max((abs(p) for p in parts), default=Num(0))
            if not total or not biggest:
                return total
            lost = _log10_size(biggest) - _log10_size(total)
            if lost <= added + 2:
                return total
            added = lost + 5
            Num.precision = old + added
        return total
    finally:
        Num.precision = old


def _carlson_tol():
    return Num(10) ** -(Num.precision + 2)


def _rc(x, y, pv=True):
    if y == 0:
        raise ValueError("R_C(x, 0) is infinite")
    if x == 0:
        return Num.pi() / sqrt(y) / 2
    if pv and y.is_real() and y < 0:                   # Cauchy principal value
        return sqrt(x / (x - y)) * _rc(x - y, -y)
    if x == y:
        return 1 / sqrt(x)
    extra = 2 * max(0, _log10_size(x) - _log10_size(x - y)) + 5

    def work(x, y):
        if x.is_real() and y.is_real():
            a = sqrt(x / y)
            if x < y:
                return acos(a) / sqrt(y - x)
            return acosh(a) / sqrt(x - y)
        sx, sy = sqrt(x), sqrt(y)
        return acos(sx / sy) / (sqrt(1 - x / y) * sy)
    return _with_digits(extra, work, x, y)


def _rf(x, y, z):
    if y == z:
        return _rc(x, y)
    if x == z:
        return _rc(y, x)
    if x == y:
        return _rc(z, x)
    xm, ym, zm = x, y, z
    A0 = Am = (x + y + z) / 3
    Q = exp(-ln(3 * _carlson_tol()) / 6) * max(abs(A0 - x), abs(A0 - y), abs(A0 - z))
    pow4 = Num(1)
    quarter = Num(1) / 4
    while True:
        xs, ys, zs = sqrt(xm), sqrt(ym), sqrt(zm)
        lm = xs * ys + xs * zs + ys * zs
        Am1 = (Am + lm) * quarter
        xm, ym, zm = (xm + lm) * quarter, (ym + lm) * quarter, (zm + lm) * quarter
        if pow4 * Q < abs(Am):
            break
        Am = Am1
        pow4 *= quarter
    t = pow4 / Am
    X = (A0 - x) * t
    Y = (A0 - y) * t
    Z = -X - Y
    E2 = X * Y - Z * Z
    E3 = X * Y * Z
    return exp(-ln(Am) / 2) * (9240 - 924 * E2 + 385 * E2 * E2 + 660 * E3 - 630 * E2 * E3) / 9240


def _rj(x, y, z, p):
    if not p:
        raise ValueError("R_J is infinite when p = 0")
    if (not x) + (not y) + (not z) > 1:
        raise ValueError("R_J is infinite when two of x, y, z are 0")
    if p.is_real() and p < 0 and all(t.is_real() and t >= 0 for t in (x, y, z)):
        # DLMF 19.20.14 gives the principal value from an R_J with p > 0;
        # the integral passing just above the pole adds -3 pi i/(2 sqrt(...))
        a, b, c = sorted([x, y, z])
        q = -p
        pp = (c * (a + b + q) - a * b) / (c + q)
        pv = _accurate_sum(lambda: [(pp - c) * _rj(a, b, c, pp), -3 * _rf(a, b, c),
                                    3 * sqrt(a * b * c / (a * b + pp * q)) * _rc(a * b + pp * q, pp * q)]) / (q + c)
        return pv - 3 * Num.pi() * I / (2 * sqrt((x + q) * (y + q) * (z + q)))
    initial = Num(0)
    ok = x.real >= 0 and y.real >= 0 and z.real >= 0 and p.real > 0
    if not ok and (x == p or y == p or z == p):
        ok = True
    if not ok and (p.imag or p.real >= 0):
        if (x.is_real() and x >= 0 and conjugate(y) == z) or \
           (y.is_real() and y >= 0 and conjugate(x) == z) or \
           (z.is_real() and z >= 0 and conjugate(x) == y):
            ok = True
    if not ok:
        # integrate past the trouble first, then use Carlson's method from there
        N = Num(_to_int((-min(x.real, y.real, z.real, p.real))._re) + 2)
        params = [x, y, z, p]
        if all(t.imag >= 0 or t.real > 0 for t in params):
            margin = I
        elif all(t.imag < 0 or t.real > 0 for t in params):
            margin = -I
        else:
            margin = Num(1)
            for t in params:
                if t.imag >= 0 or t.real > 0:
                    continue
                margin = min(margin, abs(t.imag) / 2)
            margin = margin * I
        N = N + margin
        # t = u^2 (same straight path from 0 to N) removes a 1/sqrt(t) at t = 0
        G = lambda u: 2 * u / (sqrt(u * u + x) * sqrt(u * u + y) * sqrt(u * u + z) * (u * u + p))
        initial = Num(3) / 2 * integral(0, sqrt(N), G, precision=Num.precision + 5)
        x, y, z, p = x + N, y + N, z + N, p + N
    xm, ym, zm, pm = x, y, z, p
    A0 = Am = (x + y + z + 2 * p) / 5
    delta = (p - x) * (p - y) * (p - z)
    Q = exp(-ln(_carlson_tol() / 4) / 6) * max(abs(A0 - x), abs(A0 - y), abs(A0 - z), abs(A0 - p))
    quarter = Num(1) / 4
    pow4 = Num(1)
    S = Num(0)
    while True:
        sx, sy, sz, sp = sqrt(xm), sqrt(ym), sqrt(zm), sqrt(pm)
        lm = sx * sy + sx * sz + sy * sz
        Am1 = (Am + lm) * quarter
        xm, ym, zm, pm = (xm + lm) * quarter, (ym + lm) * quarter, (zm + lm) * quarter, (pm + lm) * quarter
        dm = (sp + sx) * (sp + sy) * (sp + sz)
        em = delta * pow4 ** 3 / (dm * dm)
        if pow4 * Q < abs(Am):
            break
        S += _rc(Num(1), 1 + em) * pow4 / dm
        pow4 *= quarter
        Am = Am1
    t = pow4 / Am
    X, Y, Z = (A0 - x) * t, (A0 - y) * t, (A0 - z) * t
    P = (-X - Y - Z) / 2
    E2 = X * Y + X * Z + Y * Z - 3 * P * P
    E3 = X * Y * Z + 2 * E2 * P + 4 * P ** 3
    E4 = (2 * X * Y * Z + E2 * P + 3 * P ** 3) * P
    E5 = X * Y * Z * P * P
    poly = 24024 - 5148 * E2 + 2457 * E2 * E2 + 4004 * E3 - 4158 * E2 * E3 - 3276 * E4 + 2772 * E5
    return initial + pow4 * exp(-ln(Am) * 3 / 2) * poly / 24024 + 6 * S


def _rg(x, y, z):
    zeros = (not x) + (not y) + (not z)
    if zeros == 3:
        return Num(0)
    if zeros == 2:
        return sqrt(x + y + z) / 2
    if zeros == 1 and not z:
        x, z = z, x
    return _accurate_sum(lambda: [z * _rf(x, y, z) / 2,
                                  -(x - z) * (y - z) * _rj(x, y, z, z) / 6,
                                  sqrt(x) * sqrt(y) / (2 * sqrt(z))])


@_special_guard
def elliprf(x, y, z):
    """Carlson's symmetric elliptic integral of the first kind
    R_F(x, y, z) = 1/2 integral of ((t+x)(t+y)(t+z))**(-1/2) from 0 to infinity."""
    return _rf(Num(x), Num(y), Num(z))


@_special_guard
def elliprc(x, y, pv=True):
    """Carlson's degenerate integral R_C(x, y) = R_F(x, y, y); for y < 0 the
    Cauchy principal value (pv=False gives the complex value instead)."""
    return _rc(Num(x), Num(y), pv)


@_special_guard
def elliprj(x, y, z, p):
    """Carlson's symmetric elliptic integral of the third kind
    R_J(x, y, z, p) = 3/2 integral of 1/((t+p) sqrt((t+x)(t+y)(t+z))) from 0 to infinity."""
    return _rj(Num(x), Num(y), Num(z), Num(p))


@_special_guard
def elliprd(x, y, z):
    """Carlson's elliptic integral of the second kind R_D(x, y, z) = R_J(x, y, z, z)."""
    x, y, z = Num(x), Num(y), Num(z)
    return _rj(x, y, z, z)


@_special_guard
def elliprg(x, y, z):
    """Carlson's completely symmetric elliptic integral of the second kind R_G(x, y, z)."""
    return _rg(Num(x), Num(y), Num(z))


def _ellipk(m):
    if m == 1:
        raise ValueError("K(m) is infinite at m = 1")
    return _rf(Num(0), 1 - m, Num(1))


def _ellipe(m):
    if m == 1:
        return Num(1)
    y = 1 - m
    return _accurate_sum(lambda: [_rf(Num(0), y, Num(1)), -m * _rj(Num(0), y, Num(1), Num(1)) / 3])


@_special_guard
def ellipk(m):
    """The complete elliptic integral of the first kind
    K(m) = integral of 1/sqrt(1 - m sin(t)**2) from 0 to pi/2 (parameter m = k**2)."""
    return _ellipk(Num(m))


def _phi_reduce(phi):
    """phi = z + pi d with |Re z| <= pi/2; returns (z, d)."""
    x = phi.real
    if abs(x) > Num.pi() / 2:
        d = round(x / Num.pi())
        return phi - Num.pi() * d, d
    return phi, 0


@_special_guard
def ellipf(phi, m):
    """The incomplete elliptic integral of the first kind
    F(phi, m) = integral of 1/sqrt(1 - m sin(t)**2) from 0 to phi."""
    phi, m = Num(phi), Num(m)
    if not m:
        return phi
    if not phi:
        return Num(0)
    Num.precision += max(0, _log10_size(phi.real))
    z, d = _phi_reduce(phi)
    if m == 1 and d:
        raise ValueError("F(phi, 1) is infinite for |Re phi| > pi/2")
    P = 2 * d * _ellipk(m) if d else Num(0)
    c, s = cos(z), sin(z)
    return s * _rf(c * c, 1 - m * s * s, Num(1)) + P


@_special_guard
def ellipe(*args):
    """The elliptic integral of the second kind:
        ellipe(m)        complete:   E(m) = integral of sqrt(1 - m sin(t)**2) from 0 to pi/2
        ellipe(phi, m)   incomplete: the same integral from 0 to phi
    """
    if len(args) == 1:
        return _ellipe(Num(args[0]))
    phi, m = Num(args[0]), Num(args[1])
    if not m:
        return phi
    if not phi:
        return Num(0)
    Num.precision += max(0, _log10_size(phi.real))
    z, d = _phi_reduce(phi)
    P = 2 * d * _ellipe(m) if d else Num(0)

    def terms():
        c, s = cos(z), sin(z)
        x, y = c * c, 1 - m * s * s
        return [s * _rf(x, y, Num(1)), -m * s ** 3 * _rj(x, y, Num(1), Num(1)) / 3]
    return _accurate_sum(terms) + P


def _ellippi(n, z, m, complete):
    if complete:
        if m == 1 or n == 1:
            raise ValueError("Pi(n, m) is infinite when m = 1 or n = 1")
        c, s, P = Num(0), Num(1), Num(0)
    else:
        if not z:
            return Num(0)
        Num.precision += max(0, _log10_size(z.real))
        z, d = _phi_reduce(z)
        P = 2 * d * _ellippi(n, None, m, True) if d else Num(0)
        c, s = cos(z), sin(z)

    def terms():
        x, y = c * c, 1 - m * s * s
        return [s * _rf(x, y, Num(1)), n * s ** 3 * _rj(x, y, Num(1), 1 - n * s * s) / 3]
    return _accurate_sum(terms) + P


@_special_guard
def ellippi(*args):
    """The elliptic integral of the third kind:
        ellippi(n, m)        complete:   integral of dt/((1 - n sin(t)**2) sqrt(1 - m sin(t)**2)) from 0 to pi/2
        ellippi(n, phi, m)   incomplete: the same integral from 0 to phi
    For n > 1 the integrand has a pole; the value is mpmath's (the pole
    passed on one side), not the principal value."""
    if len(args) == 2:
        return _ellippi(Num(args[0]), None, Num(args[1]), True)
    n, phi, m = (Num(a) for a in args)
    return _ellippi(n, phi, m, False)


# ---- theta functions ----

def _theta_series(n, z, tau, derivative=0):
    """theta_n(z | tau) (q = e^(i pi tau), q^(1/4) = e^(i pi tau/4)) by its
    series, with extra digits if the terms cancel."""
    old = Num.precision
    added = 0
    try:
        for _ in range(4):
            tiny = Num(10) ** -(Num.precision + 3)
            ipt = I * Num.pi() * tau
            q = exp(ipt)
            k = derivative
            rot = k * Num.pi() / 2
            total, biggest = Num(0), Num(0)
            if n in (3, 4):
                if k == 0:
                    total = Num(1)
                biggest = abs(total)
                j = 1
                qpow, step = q, q ** 3          # q^(j^2), times q^(2j+1)
                sign = 1
                while True:
                    if n == 4:
                        sign = -sign
                    a = 2 * j
                    term = 2 * sign * qpow * a ** k * cos(a * z + rot)
                    total += term
                    size = abs(term)
                    biggest = max(biggest, size)
                    bound = abs(qpow) * exp(a * abs(z.imag)) * Num(a) ** k
                    if bound <= tiny * (abs(total) + tiny) and abs(step) * exp(2 * abs(z.imag)) < Num(1) / 2:
                        break
                    j += 1
                    qpow *= step
                    step *= q * q
            else:
                q4 = exp(ipt / 4)
                j = 0
                qpow, step = Num(1), q * q      # q^(j(j+1)), times q^(2j+2)
                while True:
                    a = 2 * j + 1
                    if n == 1:
                        term = 2 * (-1) ** j * q4 * qpow * a ** k * sin(a * z + rot)
                    else:
                        term = 2 * q4 * qpow * a ** k * cos(a * z + rot)
                    total += term
                    size = abs(term)
                    biggest = max(biggest, size)
                    bound = abs(q4 * qpow) * exp(a * abs(z.imag)) * Num(a) ** k
                    if bound <= tiny * (abs(total) + tiny) and abs(step) * exp(2 * abs(z.imag)) < Num(1) / 2:
                        break
                    j += 1
                    qpow *= step
                    step *= q * q
                    if j > 10 ** 6:
                        raise ArithmeticError("the theta series converges too slowly")
            if not total or not biggest:
                return total
            lost = _log10_size(biggest) - _log10_size(total)
            if lost <= added + 2:
                return total
            added = lost + 5
            Num.precision = old + added
            z, tau = z + 0, tau + 0
        return total
    finally:
        Num.precision = old


def _theta(n, z, tau, depth=0):
    """theta_n(z | tau) for any tau in the upper half-plane, moving tau to
    where the series is fast and z to the middle of its period box."""
    if depth > 200:
        raise ArithmeticError("couldn't reduce tau")
    shift = round(tau.real)
    if shift:
        tau0 = tau - shift
        if n in (1, 2):
            return exp(I * Num.pi() * shift / 4) * _theta(n, z, tau0, depth + 1)
        if shift % 2:
            n = 7 - n                           # 3 <-> 4
        return _theta(n, z, tau0, depth + 1)
    if tau.imag < Num("0.17"):
        # Jacobi's imaginary transformation tau -> -1/tau
        tp = -1 / tau
        zp = -z / tau
        factor = exp(-ln(-I * tau) / 2) * exp(I * tp * z * z / Num.pi())
        other = {1: 1, 2: 4, 3: 3, 4: 2}[n]
        value = factor * _theta(other, zp, tp, depth + 1)
        return -I * value if n == 1 else value
    # move z into the box |Re z| <= pi/2, |Im z| <= pi Im(tau)/2
    b = round(z.imag / (Num.pi() * tau.imag))
    z1 = z - b * Num.pi() * tau
    a = round(z1.real / Num.pi())
    z0 = z1 - a * Num.pi()
    factor = Num(1)
    if a and n in (1, 2) and a % 2:
        factor = -factor
    if b:
        s = -1 if n in (1, 4) and b % 2 else 1
        factor = factor * s * exp(-I * Num.pi() * tau * b * b - 2 * I * b * z1)
    return factor * _theta_series(n, z0, tau)


def _tau_from_q(q):
    if not q or abs(q) >= 1:
        raise ValueError("the nome q needs 0 < |q| < 1")
    return ln(q) / (I * Num.pi())


@_special_guard
def jtheta(n, z, q, derivative=0):
    """The Jacobi theta function theta_n(z, q) for n = 1, 2, 3, 4 and nome
    0 < |q| < 1 (the same convention as mpmath):

        theta_1 = 2 q**(1/4) sum (-1)**k q**(k(k+1)) sin((2k+1) z)
        theta_2 = 2 q**(1/4) sum q**(k(k+1)) cos((2k+1) z)
        theta_3 = 1 + 2 sum q**(k**2) cos(2kz)
        theta_4 = 1 + 2 sum (-1)**k q**(k**2) cos(2kz)

    derivative=k gives the k-th derivative in z."""
    n = int(n)
    if n not in (1, 2, 3, 4):
        raise ValueError("n should be 1, 2, 3 or 4")
    z, q = Num(z), Num(q)
    k = int(derivative)
    if k < 0:
        raise ValueError("derivative should be 0, 1, 2, ...")
    if not q:
        if n in (1, 2):
            return Num(0)
        return Num(1) if k == 0 else Num(0)
    tau = _tau_from_q(q)
    if k:
        value = _theta_series(n, z, tau, k)
    else:
        value = _theta(n, z, tau)
    return value.real if z.is_real() and q.is_real() and q > 0 else value


# ---- Jacobi elliptic functions ----

_JACOBI = {
    'sn': ([3], [2], [1], [4], 'sin', 'tanh'),
    'cn': ([4], [2], [2], [4], 'cos', 'sech'),
    'dn': ([4], [3], [3], [4], '1', 'sech'),
    'ns': ([2], [3], [4], [1], 'csc', 'coth'),
    'nc': ([2], [4], [4], [2], 'sec', 'cosh'),
    'nd': ([3], [4], [4], [3], '1', 'cosh'),
    'sc': ([3], [4], [1], [2], 'tan', 'sinh'),
    'sd': ([3, 3], [2, 4], [1], [3], 'sin', 'sinh'),
    'cd': ([3], [2], [2], [3], 'cos', '1'),
    'cs': ([4], [3], [2], [1], 'cot', 'csch'),
    'dc': ([2], [3], [3], [2], 'sec', '1'),
    'ds': ([2, 4], [3, 3], [3], [1], 'csc', 'csch'),
    'cc': None, 'ss': None, 'nn': None, 'dd': None,
}


def _nome_tau(m):
    """tau = i K(1-m)/K(m), so the nome is q = e^(i pi tau)."""
    return I * _ellipk(1 - m) / _ellipk(m)


@_special_guard
def nome(m):
    """The elliptic nome q = exp(-pi K(1-m)/K(m)) for parameter m."""
    m = Num(m)
    if not m:
        return Num(0)
    if m == 1:
        return Num(1)
    v = exp(I * Num.pi() * _nome_tau(m))
    if m.is_real() and m < 1:
        return v.real
    return v


def _elementary(name, u):
    if name == '1':
        return Num(1)
    table = {'sin': sin, 'cos': cos, 'tan': tan, 'tanh': tanh, 'sinh': sinh, 'cosh': cosh,
             'sec': lambda x: 1 / cos(x), 'csc': lambda x: 1 / sin(x), 'cot': lambda x: cos(x) / sin(x),
             'sech': lambda x: 1 / cosh(x), 'coth': lambda x: cosh(x) / sinh(x),
             'csch': lambda x: 1 / sinh(x)}
    return table[name](u)


@_special_guard
def ellipfun(kind, u, m):
    """The Jacobi elliptic functions: kind is 'sn', 'cn', 'dn', or any of
    the twelve two-letter names made from s, c, d, n ('ns', 'sc', 'cd', ...).

        ellipfun('sn', u, m)        # sn(u | m), parameter m = k**2
        ellipfun('sn', u, 0)        # sin(u)
        ellipfun('sn', u, 1)        # tanh(u)
    """
    if kind not in _JACOBI:
        raise ValueError("kind should be two letters from s, c, d, n, like 'sn'")
    spec = _JACOBI[kind]
    u, m = Num(u), Num(m)
    if spec is None:
        return Num(1)
    if not m:
        value = _elementary(spec[4], u)
    elif m == 1:
        value = _elementary(spec[5], u)
    else:
        tau = _nome_tau(m)
        if tau.imag <= 0:
            raise ValueError("ellipfun: this m gives a nome with |q| >= 1")
        zero = Num(0)
        t = u / _theta(3, zero, tau) ** 2
        value = Num(1)
        for a in spec[0]:
            value *= _theta(a, zero, tau)
        for b in spec[1]:
            value /= _theta(b, zero, tau)
        for c in spec[2]:
            value *= _theta(c, t, tau)
        for d in spec[3]:
            value /= _theta(d, t, tau)
    return value.real if u.is_real() and m.is_real() else value


@_special_guard
def jacobi_am(u, m):
    """The Jacobi amplitude am(u | m) for real u and real m < 1: the angle
    with F(am(u), m) = u, so sn = sin(am) and cn = cos(am)."""
    u, m = Num(u), Num(m)
    if not (u.is_real() and m.is_real()) or m >= 1:
        raise ValueError("jacobi_am is for real u and real m < 1")
    if not m:
        return u
    K = _ellipk(m)
    d = round(u / (2 * K))
    u0 = u - 2 * K * d
    sn = ellipfun('sn', u0, m)
    return asin(sn) + Num.pi() * d


# ---- modular forms ----

def _reduce_tau(tau):
    """Move tau into the fundamental domain |Re tau| <= 1/2, |tau| >= 1.
    Returns (tau', [[a, b], [c, d]]) with tau' = (a tau + b)/(c tau + d)."""
    if tau.imag <= 0:
        raise ValueError("tau must be in the upper half-plane (Im tau > 0)")
    a, b, c, d = 1, 0, 0, 1
    for _ in range(10000):
        n = round(tau.real)
        if n:
            tau = tau - n
            a, b = a - n * c, b - n * d
        if abs(tau) < 1 - Num(10) ** -(Num.precision + 5):
            tau = -1 / tau
            a, b, c, d = -c, -d, a, b
        else:
            return tau, (a, b, c, d)
    raise ArithmeticError("couldn't reduce tau")


def _eta_reduced(tau):
    """eta(tau) by the pentagonal-number series (fast when Im tau >= 0.8)."""
    tiny = Num(10) ** -(Num.precision + 3)
    q = exp(2 * I * Num.pi() * tau)
    total = Num(1)
    k = 1
    while True:
        e1 = k * (3 * k - 1) // 2
        e2 = k * (3 * k + 1) // 2
        term = (-1) ** k * (q ** e1 + q ** e2)
        total += term
        if abs(q) ** e1 <= tiny:
            break
        k += 1
    return exp(I * Num.pi() * tau / 12) * total


@_special_guard
def dedekind_eta(tau):
    """The Dedekind eta function eta(tau) = q**(1/24) prod (1 - q**n),
    q = e**(2 pi i tau), for tau in the upper half-plane."""
    tau = Num(tau)
    # follow the moves one at a time, using eta(tau + 1) = e^(i pi/12) eta(tau)
    # and eta(-1/tau) = sqrt(-i tau) eta(tau)
    factor = Num(1)
    for _ in range(10000):
        if tau.imag <= 0:
            raise ValueError("tau must be in the upper half-plane (Im tau > 0)")
        n = round(tau.real)
        if n:
            factor *= exp(I * Num.pi() * n / 12)
            tau = tau - n
        if abs(tau) < 1 - Num(10) ** -(Num.precision + 5):
            # eta(tau) = eta(-1/tau) / sqrt(-i tau)
            factor /= exp(ln(-I * tau) / 2)
            tau = -1 / tau
        else:
            return factor * _eta_reduced(tau)
    raise ArithmeticError("couldn't reduce tau")


@_special_guard
def kleinj(tau):
    """Klein's absolute invariant J(tau) (J(i) = 1, J(e^(2 pi i/3)) = 0);
    the j-invariant is 1728 J."""
    tau, _ = _reduce_tau(Num(tau))
    t2, t3, t4 = (_theta(k, Num(0), tau) for k in (2, 3, 4))
    P = (t2 ** 8 + t3 ** 8 + t4 ** 8) ** 3
    Q = 54 * (t2 * t3 * t4) ** 8
    return P / Q


@_special_guard
def jinvariant(tau):
    """The j-invariant j(tau) = 1728 J(tau) = 1/q + 744 + 196884 q + ...,
    q = e**(2 pi i tau). j(i) = 1728."""
    tau, _ = _reduce_tau(Num(tau))
    t2, t3, t4 = (_theta(k, Num(0), tau) for k in (2, 3, 4))
    return 32 * (t2 ** 8 + t3 ** 8 + t4 ** 8) ** 3 / (t2 * t3 * t4) ** 8


def _eisenstein_series(k, tau):
    """E_k by its q-series sum sigma_(k-1)(n) q^n = sum n^(k-1) q^n/(1 - q^n)."""
    tiny = Num(10) ** -(Num.precision + 3)
    q = exp(2 * I * Num.pi() * tau)
    total = Num(0)
    qn = Num(1)
    n = 1
    while True:
        qn *= q
        term = Num(n) ** (k - 1) * qn / (1 - qn)
        total += term
        if abs(term) <= tiny * (abs(total) + 1) and n > 2:
            break
        n += 1
    bn, bd = _bernoulli_fraction(k)
    return 1 - Num(2 * k * bd) / bn * total


@_special_guard
def eisenstein(k, tau):
    """The normalized Eisenstein series E_k(tau) = 1 - (2k/B_k) sum
    sigma_(k-1)(n) q**n (q = e**(2 pi i tau)) for even k >= 2.
    E_4 and E_6 are modular forms (weight k); E_2 is quasi-modular."""
    k = int(k)
    if k < 2 or k % 2:
        raise ValueError("k should be an even number, 2 or more")
    tau = Num(tau)
    reduced, (a, b, c, d) = _reduce_tau(tau)
    # reduced = (a tau + b)/(c tau + d); E_k(reduced) = (c tau + d)^k E_k(tau) (+ a term for k = 2)
    w = c * tau + d
    value = _eisenstein_series(k, reduced)
    if k == 2:
        value = value - 6 * c * w / (Num.pi() * I)
    return value / w ** k


@_special_guard
def modular_lambda(tau):
    """The modular lambda function lambda(tau) = theta_2**4/theta_3**4
    (with q = e**(i pi tau)); lambda(tau) = m when tau = i K(1-m)/K(m)."""
    tau = Num(tau)
    if tau.imag <= 0:
        raise ValueError("tau must be in the upper half-plane (Im tau > 0)")
    zero = Num(0)
    return (_theta(2, zero, tau) / _theta(3, zero, tau)) ** 4


@_special_guard
def modular_discriminant(tau):
    """The modular discriminant Delta(tau) = eta(tau)**24 = q prod (1 - q**n)**24
    = sum ramanujan_tau(n) q**n, a cusp form of weight 12."""
    tau = Num(tau)
    return dedekind_eta(tau) ** 24


def ramanujan_tau(n):
    """Ramanujan's tau function: the coefficients of q prod (1 - q**k)**24,
    exactly (tau(1) = 1, tau(2) = -24, tau(3) = 252, ...)."""
    n = int(n)
    if n < 1:
        raise ValueError("n should be 1 or more")
    N = n                               # need the coefficient of q^(n-1) in prod (1-q^k)^24
    # prod (1 - q^k) by Euler's pentagonal theorem, then raise to the 24th power
    base = [0] * N
    k = 0
    while True:
        for e, s in ((k * (3 * k - 1) // 2, (-1) ** k), (k * (3 * k + 1) // 2, (-1) ** k)):
            if e < N:
                base[e] = s
        if k * (3 * k - 1) // 2 >= N:
            break
        k += 1

    def mul(a, b):
        out = [0] * N
        for i, x in enumerate(a):
            if x:
                for j in range(N - i):
                    if b[j]:
                        out[i + j] += x * b[j]
        return out
    result = [1] + [0] * (N - 1)
    power, e = base, 24
    while e:
        if e & 1:
            result = mul(result, power)
        e >>= 1
        if e:
            power = mul(power, power)
    return result[n - 1]


# ---------------------------------------------------------------------------
# Orthogonal polynomials, associated Legendre functions, spherical harmonics
# and Gaussian quadrature rules
# ---------------------------------------------------------------------------

class _Q:
    """An exact fraction p/q (q > 0), just enough for polynomial coefficients."""
    __slots__ = ("p", "q")

    def __init__(self, p, q=1):
        if q < 0:
            p, q = -p, -q
        g = _gcd(abs(p), q) if p else q
        self.p, self.q = p // g, q // g

    @staticmethod
    def of(x):
        if isinstance(x, _Q):
            return x
        if isinstance(x, int):
            return _Q(x)
        x = Num(x)
        if not x.is_real():
            raise ValueError("exact coefficients need real parameters")
        m, e = x._re
        return _Q(m * 10 ** e) if e >= 0 else _Q(m, 10 ** -e)

    def __add__(self, o):
        o = _Q.of(o)
        return _Q(self.p * o.q + o.p * self.q, self.q * o.q)
    __radd__ = __add__

    def __neg__(self):
        return _Q(-self.p, self.q)

    def __sub__(self, o):
        return self + (-_Q.of(o))

    def __rsub__(self, o):
        return _Q.of(o) - self

    def __mul__(self, o):
        o = _Q.of(o)
        return _Q(self.p * o.p, self.q * o.q)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _Q.of(o)
        if not o.p:
            raise ZeroDivisionError("division by zero")
        return _Q(self.p * o.q, self.q * o.p)

    def __rtruediv__(self, o):
        return _Q.of(o) / self

    def __eq__(self, o):
        o = _Q.of(o)
        return self.p == o.p and self.q == o.q

    def __bool__(self):
        return self.p != 0

    def num(self):
        return Num(self.p) / self.q


class Polynomial:
    """A polynomial with exact rational coefficients. Call it like a
    function, print it to see the formula, and use it with derivative(),
    integral() and the rest.

        p = legendre(4)
        print(p)             # (35*x**4 - 30*x**2 + 3)/8
        p(Num("0.5"))        # -0.2890625
        p.coefficients       # [3/8, 0, -15/4, 0, 35/8] as Num, lowest power first
        p.derivative()       # (35*x**3 - 15*x)/2
        p.roots()            # its zeros

    Polynomial([1, 0, -2]) is 1 - 2*x**2 (coefficients lowest power first).
    """

    def __init__(self, coefficients, var="x", _evaluate=None):
        c = [_Q.of(a) for a in coefficients]
        while len(c) > 1 and not c[-1]:
            c.pop()
        self._c = c or [_Q(0)]
        self.var = var
        self._evaluate = _evaluate          # an accurate evaluator (recurrence), if known

    # -- information --
    @property
    def degree(self):
        return len(self._c) - 1 if any(self._c) else 0

    @property
    def coefficients(self):
        """The coefficients as Num, lowest power first."""
        return [a.num() for a in self._c]

    @property
    def exact(self):
        """The coefficients as exact (numerator, denominator) pairs, lowest power first."""
        return [(a.p, a.q) for a in self._c]

    @property
    def denominator(self):
        """The least common denominator of the coefficients."""
        d = 1
        for a in self._c:
            d = d * a.q // _gcd(d, a.q)
        return d

    @property
    def numerators(self):
        """The coefficients times the common denominator (whole numbers), lowest power first."""
        d = self.denominator
        return [a.p * (d // a.q) for a in self._c]

    # -- evaluation --
    def __call__(self, x):
        if self._evaluate is not None and not isinstance(x, (_Dual, Expr)) and not _tracing[0]:
            return self._evaluate(x)
        if not isinstance(x, (_Dual, Expr)) and not _tracing[0]:
            x = Num(x)
            old = Num.precision
            # Horner's rule can cancel; add digits for the size of the terms
            big = sum((abs(a.num()) * abs(x) ** k for k, a in enumerate(self._c)), Num(0))
            Num.precision = old + 10
            try:
                total = Num(0)
                for a in reversed(self._c):
                    total = total * x + Num(a.p) / a.q
                lost = _log10_size(big) - _log10_size(total) if total else 0
                if lost > 5:
                    Num.precision = old + lost + 10
                    total = Num(0)
                    for a in reversed(self._c):
                        total = total * x + Num(a.p) / a.q
            finally:
                Num.precision = old
            return total + 0
        d = self.denominator
        total = 0
        for k in range(len(self._c) - 1, -1, -1):
            total = total * x + self._c[k].p * (d // self._c[k].q)
        return total / d if d != 1 else total

    # -- printing --
    @property
    def text(self):
        d = self.denominator
        nums = self.numerators
        v = self.var
        parts = []
        for k in range(len(nums) - 1, -1, -1):
            c = nums[k]
            if not c:
                continue
            power = "" if k == 0 else (v if k == 1 else f"{v}**{k}")
            mag = abs(c)
            if not power:
                body = str(mag)
            elif mag == 1:
                body = power
            else:
                body = f"{mag}*{power}"
            parts.append(("-" if c < 0 else "+", body))
        if not parts:
            return "0"
        s = ("-" if parts[0][0] == "-" else "") + parts[0][1]
        for sign, body in parts[1:]:
            s += f" {sign} {body}"
        if d != 1:
            s = f"({s})/{d}" if len(parts) > 1 else f"{s}/{d}"
        return s

    def __repr__(self):
        return self.text

    __str__ = __repr__

    # -- algebra --
    def _other(self, o):
        return o if isinstance(o, Polynomial) else Polynomial([o], self.var)

    def __add__(self, o):
        o = self._other(o)
        n = max(len(self._c), len(o._c))
        a = self._c + [_Q(0)] * (n - len(self._c))
        b = o._c + [_Q(0)] * (n - len(o._c))
        return Polynomial([x + y for x, y in zip(a, b)], self.var)
    __radd__ = __add__

    def __neg__(self):
        return Polynomial([-a for a in self._c], self.var)

    def __sub__(self, o):
        return self + (-self._other(o))

    def __rsub__(self, o):
        return self._other(o) - self

    def __mul__(self, o):
        o = self._other(o)
        out = [_Q(0)] * (len(self._c) + len(o._c) - 1)
        for i, x in enumerate(self._c):
            if x:
                for j, y in enumerate(o._c):
                    out[i + j] = out[i + j] + x * y
        return Polynomial(out, self.var)
    __rmul__ = __mul__

    def __eq__(self, o):
        o = self._other(o)
        return len(self._c) == len(o._c) and all(x == y for x, y in zip(self._c, o._c))

    def derivative(self):
        """The derivative, exactly."""
        return Polynomial([a * k for k, a in enumerate(self._c)][1:] or [0], self.var)

    def antiderivative(self):
        """An antiderivative (constant term 0), exactly."""
        return Polynomial([_Q(0)] + [a / (k + 1) for k, a in enumerate(self._c)], self.var)

    def roots(self):
        """All the zeros (numerically, to the working precision)."""
        if self.degree < 1:
            return []
        return polyroots(list(reversed(self.numerators)))


def _poly_from_recurrence(first, second, step, n, var="x"):
    """Exact coefficient lists by a three-term recurrence:
    P_{k+1} = (A_k x + B_k) P_k - C_k P_(k-1), step(k) gives (A_k, B_k, C_k)."""
    if n == 0:
        return first
    prev, cur = first, second
    for k in range(1, n):
        A, B, C = step(k)
        new = [_Q(0)] * (len(cur) + 1)
        for i, a in enumerate(cur):
            new[i + 1] = new[i + 1] + A * a
            new[i] = new[i] + B * a
        for i, a in enumerate(prev):
            new[i] = new[i] - C * a
        prev, cur = cur, new
    return cur


def _recurrence_value(x, p0, p1, step, n):
    """Evaluate the same recurrence numerically, with guard digits."""
    if n == 0:
        return p0
    prev, cur = p0, p1
    for k in range(1, n):
        A, B, C = step(k)
        prev, cur = cur, (A * x + B) * cur - C * prev
    return cur


def _whole_n(n):
    n = Num(n)
    return n.is_real() and n.is_integer()


def _check_degree(n):
    if not _whole_n(n) or Num(n) < 0:
        raise ValueError("without x, n must be a whole number 0, 1, 2, ... (giving the polynomial)")
    return int(Num(n))


def _numeric(fn):
    """Guard digits for the numeric orthogonal-polynomial evaluations."""
    def inner(*args):
        old = Num.precision
        Num.precision = old + 15
        try:
            result = fn(*args)
        finally:
            Num.precision = old
        return result + 0
    return inner


def _poly_guard(n):
    return _digits(abs(int(n)) + 1) + 5


def _hyp2f1_reg(a, b, c, w):
    """2F1(a, b; c; w) / Gamma(c), also when c = 0, -1, -2, ..."""
    if _is_pole(c):
        m = 1 - int(c)
        front = Num(1)
        for j in range(m):
            front *= (a + j) * (b + j)
        fact = 1
        for j in range(2, m + 1):
            fact *= j
        if not front:
            return Num(0)
        return front * w ** m / fact * hyp2f1(a + m, b + m, m + 1, w)
    return hyp2f1(a, b, c, w) * _rgamma(c)


# ---- Legendre ----

def _legendre_step(k):
    return _Q(2 * k + 1, k + 1), _Q(0), _Q(k, k + 1)


@_numeric
def _legendre_value(n, x):
    if _whole_n(n):
        n = int(n)
        if n < 0:
            n = -n - 1
        Num.precision += _poly_guard(n)
        step = lambda k: (Num(2 * k + 1) / (k + 1), 0, Num(k) / (k + 1))
        return _recurrence_value(x, Num(1), x, step, n)
    return hyp2f1(-n, n + 1, 1, (1 - x) / 2)


def legendre(n, x=None):
    """The Legendre polynomial P_n(x).

        legendre(3, Num("0.5"))   # a number (any real or complex n and x)
        legendre(3)               # the polynomial itself: (5*x**3 - 3*x)/2
    """
    if x is None:
        n = _check_degree(n)
        c = _poly_from_recurrence([_Q(1)], [_Q(0), _Q(1)], _legendre_step, n)
        return Polynomial(c, _evaluate=lambda x: legendre(n, x))
    return _legendre_value(Num(n), Num(x))


# ---- Chebyshev ----

@_numeric
def _cheby_value(n, x, kind):
    if _whole_n(n):
        n = int(n)
        if kind == 1 and n < 0:
            n = -n
        if kind == 2 and n < 0:
            if n == -1:
                return Num(0)
            return -_cheby_value(Num(-n - 2), x, 2)
        Num.precision += _poly_guard(n)
        step = lambda k: (2, 0, 1)
        return _recurrence_value(x, Num(1), x if kind == 1 else 2 * x, step, n)
    if kind == 1:
        return hyp2f1(-n, n, Num(1) / 2, (1 - x) / 2)
    return (n + 1) * hyp2f1(-n, n + 2, Num(3) / 2, (1 - x) / 2)


def chebyt(n, x=None):
    """The Chebyshev polynomial of the first kind T_n(x) (T_n(cos t) = cos(nt)).
    chebyt(n) without x gives the polynomial: chebyt(3) is 4*x**3 - 3*x."""
    if x is None:
        n = _check_degree(n)
        c = _poly_from_recurrence([_Q(1)], [_Q(0), _Q(1)], lambda k: (_Q(2), _Q(0), _Q(1)), n)
        return Polynomial(c, _evaluate=lambda x: chebyt(n, x))
    return _cheby_value(Num(n), Num(x), 1)


def chebyu(n, x=None):
    """The Chebyshev polynomial of the second kind U_n(x)
    (U_n(cos t) = sin((n+1)t)/sin t). chebyu(n) gives the polynomial."""
    if x is None:
        n = _check_degree(n)
        c = _poly_from_recurrence([_Q(1)], [_Q(0), _Q(2)], lambda k: (_Q(2), _Q(0), _Q(1)), n)
        return Polynomial(c, _evaluate=lambda x: chebyu(n, x))
    return _cheby_value(Num(n), Num(x), 2)


# ---- Hermite ----

@_numeric
def _hermite_value(n, z):
    if _whole_n(n) and n >= 0:
        n = int(n)
        Num.precision += _poly_guard(n)
        step = lambda k: (2, 0, 2 * k)
        return _recurrence_value(z, Num(1), 2 * z, step, n)
    # general n: H_n(z) = 2^n sqrt(pi) [1F1(-n/2; 1/2; z^2)/Gamma((1-n)/2)
    #                                   - 2z 1F1((1-n)/2; 3/2; z^2)/Gamma(-n/2)]
    z2 = z * z
    if z.real > 0 and abs(z2) > _big_cutoff() and abs(z.imag) < z.real:
        # H_n(z) = (2z)^n 2F0(-n/2, (1-n)/2;; -1/z^2), an asymptotic series
        w = -1 / z2
        total = _asym_series(lambda k: (-n / 2 + k - 1) * ((1 - n) / 2 + k - 1) / k * w)
        if total is not None:
            return exp(n * ln(2 * z)) * total
    extra = abs(z2) * Num("0.87") + 5

    def work(n, z):
        z2 = z * z
        a = hyp1f1(-n / 2, Num(1) / 2, z2) * _rgamma((1 - n) / 2)
        b = 2 * z * hyp1f1((1 - n) / 2, Num(3) / 2, z2) * _rgamma(-n / 2)
        return exp(n * ln(Num(2))) * sqrt(Num.pi()) * (a - b)
    return _with_digits(extra, work, n, z)


def hermite(n, x=None):
    """The (physicists') Hermite polynomial H_n(x), orthogonal with weight
    e**(-x**2). hermite(n) gives the polynomial: hermite(3) is 8*x**3 - 12*x.
    With x, n may be any real or complex number (the Hermite function)."""
    if x is None:
        n = _check_degree(n)
        c = _poly_from_recurrence([_Q(1)], [_Q(0), _Q(2)], lambda k: (_Q(2), _Q(0), _Q(2 * k)), n)
        return Polynomial(c, _evaluate=lambda x: hermite(n, x))
    return _hermite_value(Num(n), Num(x))


# ---- Laguerre ----

@_numeric
def _laguerre_value(n, a, x):
    if _whole_n(n) and n >= 0:
        n = int(n)
        Num.precision += _poly_guard(n)
        step = lambda k: (Num(-1) / (k + 1), (2 * k + 1 + a) / (k + 1), (k + a) / (k + 1))
        return _recurrence_value(x, Num(1), 1 + a - x, step, n)
    # binomial(n + a, n) 1F1(-n; a + 1; x)
    front = gamma(n + a + 1) * _rgamma(n + 1) * _rgamma(a + 1)
    return front * hyp1f1(-n, a + 1, x)


def laguerre(n, a=0, x=None):
    """The (generalized) Laguerre polynomial L_n^(a)(x), orthogonal with
    weight x**a e**(-x) on 0..infinity. laguerre(n, a, x) is a number
    (like mpmath); laguerre(n) or laguerre(n, a) gives the polynomial:
    laguerre(2) is (x**2 - 4*x + 2)/2."""
    if x is None:
        n = _check_degree(n)
        A = _Q.of(a)
        step = lambda k: (_Q(-1, k + 1), (A + 2 * k + 1) / (k + 1), (A + k) / (k + 1))
        c = _poly_from_recurrence([_Q(1)], [A + 1, _Q(-1)], step, n)
        return Polynomial(c, _evaluate=lambda x: laguerre(n, a, x))
    return _laguerre_value(Num(n), Num(a), Num(x))


# ---- Jacobi ----

def _jacobi_sum_coeffs(n, a, b):
    """P_n^(a,b) = sum_k c_k ((1-x)/2)^k with
    c_k = (-n)_k (1+a+b+n)_k (a+k+1)_(n-k) / (n! k!)  (never 0/0)."""
    fact_n = 1
    for j in range(2, n + 1):
        fact_n *= j
    coeffs = []
    for k in range(n + 1):
        t = 1
        for j in range(k):
            t = t * (-n + j) * (1 + a + b + n + j)
        for j in range(n - k):
            t = t * (a + k + 1 + j)
        fk = 1
        for j in range(2, k + 1):
            fk *= j
        coeffs.append(t / (fact_n * fk))
    return coeffs


@_numeric
def _jacobi_value(n, a, b, x):
    if _whole_n(n) and n >= 0:
        n = int(n)
        degenerate = any(not (2 * k + a + b) or not (k + a + b + 1) for k in range(1, n + 1)) \
            or not (a + b + 2)
        if not degenerate:
            Num.precision += _poly_guard(n)

            def step(k):
                s = 2 * k + a + b
                den = 2 * (k + 1) * (k + a + b + 1) * s
                A = (s + 1) * (s + 2) * s / den
                B = (s + 1) * (a * a - b * b) / den
                C = 2 * (k + a) * (k + b) * (s + 2) / den
                return A, B, C
            p1 = (a + 1) + (a + b + 2) * (x - 1) / 2
            return _recurrence_value(x, Num(1), p1, step, n)
        w = (1 - x) / 2
        extra = n * Num("0.7") + 5

        def work(a, b, w):
            total, power = Num(0), Num(1)
            for c in _jacobi_sum_coeffs(n, a, b):
                total += c * power
                power *= w
            return total
        return _with_digits(extra, work, a, b, w)
    if _is_pole(a) and not _whole_n(b):
        # mpmath's form for a = 0, -1, -2, ...: Gamma(-b)/(n! Gamma(-b-n)) 2F1(-n, a+b+n+1; b+1; (1+x)/2)
        return gamma(-b) * _rgamma(n + 1) * _rgamma(-b - n) * hyp2f1(-n, a + b + n + 1, b + 1, (1 + x) / 2)
    front = gamma(n + a + 1) * _rgamma(n + 1) * _rgamma(a + 1)
    return front * hyp2f1(-n, 1 + a + b + n, a + 1, (1 - x) / 2)


def jacobi(n, a, b, x=None):
    """The Jacobi polynomial P_n^(a,b)(x), orthogonal with weight
    (1-x)**a (1+x)**b on -1..1. jacobi(n, a, b) gives the polynomial."""
    if x is None:
        n = _check_degree(n)
        A, B = _Q.of(a), _Q.of(b)
        coeffs = _jacobi_sum_coeffs(n, A, B)
        poly = Polynomial([0])
        w = Polynomial([_Q(1, 2), _Q(-1, 2)])          # (1 - x)/2
        power = Polynomial([1])
        for c in coeffs:
            poly = poly + power * Polynomial([c])
            power = power * w
        return Polynomial(poly._c, _evaluate=lambda x: jacobi(n, a, b, x))
    return _jacobi_value(Num(n), Num(a), Num(b), Num(x))


# ---- Gegenbauer ----

@_numeric
def _gegenbauer_value(n, a, x):
    if _is_pole(a):
        return Num(0)                      # mpmath's convention for a = 0, -1, -2, ...
    if _whole_n(n) and n >= 0:
        n = int(n)
        Num.precision += _poly_guard(n)
        step = lambda k: (2 * (k + a) / (k + 1), 0, (k + 2 * a - 1) / (k + 1))
        return _recurrence_value(x, Num(1), 2 * a * x, step, n)
    # binomial(n + 2a - 1, n) 2F1(-n, n + 2a; a + 1/2; (1 - x)/2), with
    # Gamma(a + 1/2)/Gamma(2a) = sqrt(pi)/(2^(2a-1) Gamma(a)) so a + 1/2 = 0, -1, ... works too
    front = gamma(n + 2 * a) * _rgamma(n + 1) * sqrt(Num.pi()) * _rgamma(a) / exp((2 * a - 1) * ln(Num(2)))
    return front * _hyp2f1_reg(-n, n + 2 * a, a + Num(1) / 2, (1 - x) / 2)


def gegenbauer(n, a, x=None):
    """The Gegenbauer (ultraspherical) polynomial C_n^(a)(x), orthogonal
    with weight (1-x**2)**(a-1/2) on -1..1. gegenbauer(n, a) gives the
    polynomial."""
    if x is None:
        n = _check_degree(n)
        if _is_pole(Num(a)):
            return Polynomial([0], _evaluate=lambda x: Num(0))
        A = _Q.of(a)
        step = lambda k: (2 * (A + k) / (k + 1), _Q(0), (A * 2 + k - 1) / (k + 1))
        c = _poly_from_recurrence([_Q(1)], [_Q(0), 2 * A], step, n)
        return Polynomial(c, _evaluate=lambda x: gegenbauer(n, a, x))
    return _gegenbauer_value(Num(n), Num(a), Num(x))


# ---- associated Legendre functions and spherical harmonics ----

@_special_guard
def legenp(n, m, z, type=2):
    """The associated Legendre function of the first kind P_n^m(z) (with
    the Condon-Shortley phase (-1)**m, like mpmath). type=2 is the usual
    one for -1 < z < 1; type=3 is the one for z outside, cut along -inf..1.
    n and m may be any real or complex numbers."""
    n, m, z = Num(n), Num(m), Num(z)
    if not m:
        return _legendre_value(n, z)
    g = m / 2
    w = (1 - z) / 2
    if type == 2:
        front = exp(g * ln(1 + z) - g * ln(1 - z))
    elif type == 3:
        front = exp(g * ln(z + 1) - g * ln(z - 1))
    else:
        raise ValueError("type should be 2 or 3")
    return front * _hyp2f1_reg(-n, n + 1, 1 - m, w)


@_special_guard
def legenq(n, m, z, type=2):
    """The associated Legendre function of the second kind Q_n^m(z)
    (mpmath's convention; type 2 or 3 as for legenp)."""
    n, m, z = Num(n), Num(m), Num(z)
    if type == 2 and _whole_n(m) and not _whole_n(n + m):
        # DLMF 14.9.10: P(-x) = cos((n+m) pi) P(x) - (2/pi) sin((n+m) pi) Q(x); no limit needed
        g = m / 2

        def P(z):
            front = exp(g * ln(1 + z) - g * ln(1 - z))
            return front * _hyp2f1_reg(-n, n + 1, 1 - m, (1 - z) / 2)
        t = n + m
        return Num.pi() / 2 * (cos(Num.pi() * t) * P(z) - P(-z)) / _sinpi(t)

    if type == 2:
        def formula(m):
            s = 2 * _sinpi(m) / Num.pi()
            c = cos(Num.pi() * m)
            u = m / 2
            w = (1 - z) / 2
            a, b = 1 + z, 1 - z
            t1 = c / s * exp(u * ln(a) - u * ln(b)) * _hyp2f1_reg(-n, n + 1, 1 - m, w)
            t2 = -exp(-u * ln(a) + u * ln(b)) / s * gamma(n + m + 1) * _rgamma(n - m + 1) \
                * _hyp2f1_reg(-n, n + 1, m + 1, w)
            return t1 + t2
    elif type == 3:
        if abs(z) > 1:
            def formula(m):
                front = exp(I * Num.pi() * m) * sqrt(Num.pi()) * exp(-(n + 1) * ln(Num(2)))
                front *= exp(-(n + m + 1) * ln(z) + m / 2 * ln(z - 1) + m / 2 * ln(z + 1))
                return front * gamma(n + m + 1) * _hyp2f1_reg((2 + n + m) / 2, (1 + n + m) / 2,
                                                             n + Num(3) / 2, 1 / (z * z))
            return formula(m)
        else:
            def formula(m):
                s = 2 * _sinpi(m) / Num.pi()
                c = exp(I * Num.pi() * m)
                u = m / 2
                w = (1 - z) / 2
                a, b = 1 + z, z - 1
                t1 = c / s * exp(u * ln(a) - u * ln(b)) * _hyp2f1_reg(-n, n + 1, 1 - m, w)
                t2 = -c / s * exp(-u * ln(a) + u * ln(b)) * gamma(n + m + 1) * _rgamma(n - m + 1) \
                    * _hyp2f1_reg(-n, n + 1, m + 1, w)
                return t1 + t2
    else:
        raise ValueError("type should be 2 or 3")
    return _limit_in_order(m, formula)


@_special_guard
def spherharm(l, m, theta, phi):
    """The spherical harmonic Y_l^m(theta, phi) (theta from the z axis,
    phi around it; orthonormal on the sphere, Condon-Shortley phase):

        Y_l^m = sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!) P_l^m(cos theta) e**(i m phi)
    """
    l, m, theta, phi = Num(l), Num(m), Num(theta), Num(phi)
    if _whole_n(l) and l < 0 and _whole_n(m):
        l = -l - 1
    if _whole_n(l) and _whole_n(m):
        L, M = int(l), int(m)
        if abs(M) > L:
            return Num(0)
        A = abs(M)
        # exact factorial ratio and an exact recurrence-friendly form:
        # P_l^|m|(cos t) = (-1)^m (2m-1)!! sin^m t * (polynomial in cos t)
        ratio = 1
        for j in range(L - A + 1, L + A + 1):
            ratio *= j                              # (l+|m|)!/(l-|m|)!
        c, s = cos(theta), sin(theta)
        # P_l^A(c) by the stable recurrence in l
        # P_A^A = (-1)^A (2A-1)!! (sin^2 t)^(A/2)
        pmm = Num(1)
        for j in range(1, A + 1):
            pmm = pmm * -(2 * j - 1)
        if A:
            s2 = s * s
            pmm = pmm * exp(A * ln(s2) / 2) if s2 else Num(0)
        if L == A:
            plm = pmm
        else:
            prev, cur = pmm, c * (2 * A + 1) * pmm
            for ll in range(A + 1, L):
                prev, cur = cur, ((2 * ll + 1) * c * cur - (ll + A) * prev) / (ll - A + 1)
            plm = cur
        # Y_l^(-m) uses P_l^(-m) = (-1)^m (l-m)!/(l+m)! P_l^m
        sign = (-1) ** A if M < 0 else 1
        return sign * sqrt((2 * L + 1) / (4 * Num.pi() * ratio)) * plm * exp(I * M * phi)
    # general l, m
    for bad in (l - m + 1, l + m + 1, 1 - m):
        if _is_pole(bad):
            return Num(0)
    c, s = cos(theta / 2), sin(theta / 2)
    front = exp(I * m * phi) / 2 * sqrt((2 * l + 1) / Num.pi()) * sqrt(gamma(l - m + 1)) / sqrt(gamma(l + m + 1))
    front *= exp(m / 2 * ln(c * c) - m / 2 * ln(s * s))
    return front * _hyp2f1_reg(-l, l + 1, 1 - m, s * s)


# ---- Gaussian quadrature ----

def _tridiagonal_eigenvalues(diag, off):
    """Eigenvalues of a symmetric tridiagonal matrix, in floats (starting
    points for Newton's method), by the implicit QL method."""
    n = len(diag)
    d = [float(Num._float(x._re)) if isinstance(x, Num) else float(x) for x in diag]
    e = [float(Num._float(x._re)) if isinstance(x, Num) else float(x) for x in off] + [0.0]
    for l in range(n):
        it = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 1e-17 * dd:
                    break
                m += 1
            if m == l:
                break
            it += 1
            if it > 60:
                break
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = (g * g + 1.0) ** 0.5
            g = d[m] - d[l] + e[l] / (g + (r if g >= 0 else -r))
            s = c = 1.0
            p = 0.0
            i = m - 1
            while i >= l:
                f = s * e[i]
                b = c * e[i]
                r = (f * f + g * g) ** 0.5
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                i -= 1
            else:
                d[l] -= p
                e[l] = g
                e[m] = 0.0
    return sorted(d)


def _gauss_recurrence(kind, n, a, b):
    """Monic recurrence p_(k+1) = (x - alpha_k) p_k - beta_k p_(k-1) and
    mu0 = integral of the weight. Returns (alpha list, beta list, mu0)."""
    alpha, beta = [], [Num(0)]
    if kind == "legendre":
        alpha = [Num(0)] * n
        beta += [Num(k * k) / (4 * k * k - 1) for k in range(1, n)]
        mu0 = Num(2)
    elif kind == "hermite":
        alpha = [Num(0)] * n
        beta += [Num(k) / 2 for k in range(1, n)]
        mu0 = sqrt(Num.pi())
    elif kind == "laguerre":
        alpha = [2 * k + a + 1 for k in range(n)]
        beta += [k * (k + a) for k in range(1, n)]
        mu0 = gamma(a + 1)
    elif kind == "jacobi":
        ab = a + b
        for k in range(n):
            s = 2 * k + ab
            if k == 0:
                alpha.append((b - a) / (ab + 2))
            else:
                alpha.append((b * b - a * a) / (s * (s + 2)))
        for k in range(1, n):
            s = 2 * k + ab
            if k == 1:
                beta.append(4 * (1 + a) * (1 + b) / ((2 + ab) ** 2 * (3 + ab)))
            else:
                beta.append(4 * k * (k + a) * (k + b) * (k + ab) / (s * s * (s + 1) * (s - 1)))
        mu0 = exp((ab + 1) * ln(Num(2))) * gamma(a + 1) * gamma(b + 1) * _rgamma(ab + 2)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return alpha, beta, mu0


_gauss_rule_cache = {}


def gauss_rule(kind, n, a=0, b=0):
    """The n-point Gaussian quadrature rule: (nodes, weights), so that
    sum of w_i f(x_i) = integral of weight(x) f(x), exactly when f is a
    polynomial of degree up to 2n - 1. Every digit is checked.

        kind          weight(x)                   interval
        "legendre"    1                           -1..1
        "chebyshev1"  1/sqrt(1 - x**2)            -1..1
        "chebyshev2"  sqrt(1 - x**2)              -1..1
        "hermite"     e**(-x**2)                  -inf..inf
        "laguerre"    x**a e**(-x)                0..inf
        "jacobi"      (1-x)**a (1+x)**b           -1..1
        "gegenbauer"  (1 - x**2)**(a - 1/2)       -1..1
    """
    n = int(n)
    if n < 1:
        raise ValueError("n should be 1 or more")
    a, b = Num(a), Num(b)
    key = (kind, n, repr(a), repr(b), Num.precision)
    if key in _gauss_rule_cache:
        nodes, weights = _gauss_rule_cache[key]
        return list(nodes), list(weights)
    old = Num.precision
    Num.precision = old + 10 + _digits(n)
    try:
        if kind == "chebyshev1":
            nodes = [cos((2 * i - 1) * Num.pi() / (2 * n)) for i in range(n, 0, -1)]
            weights = [Num.pi() / n] * n
        elif kind == "chebyshev2":
            nodes, weights = [], []
            for i in range(n, 0, -1):
                t = i * Num.pi() / (n + 1)
                nodes.append(cos(t))
                weights.append(Num.pi() / (n + 1) * sin(t) ** 2)
        else:
            kk, aa, bb = kind, a, b
            if kind == "gegenbauer":
                kk, aa, bb = "jacobi", a - Num(1) / 2, a - Num(1) / 2
            if kk == "laguerre" and aa <= -1 or kk == "jacobi" and (aa <= -1 or bb <= -1):
                raise ValueError("the weight must be integrable: need a > -1 (and b > -1)")
            alpha, beta, mu0 = _gauss_recurrence(kk, n, aa, bb)
            root_beta = [sqrt(x) for x in beta]
            guesses = _tridiagonal_eigenvalues(alpha, root_beta[1:])
            tol = Num(10) ** -(Num.precision - 3)

            def value_and_slope(x):
                """p_n(x), p_n'(x) (monic) and sum of orthonormal q_k(x)^2."""
                p_prev, p = Num(0), Num(1)
                sb = root_beta
                d_prev, d = Num(0), Num(0)
                q_prev, q = Num(0), Num(1)            # orthonormal up to 1/sqrt(mu0)
                total = Num(1)
                for k in range(n):
                    p_new = (x - alpha[k]) * p - beta[k] * p_prev
                    d_new = p + (x - alpha[k]) * d - beta[k] * d_prev
                    p_prev, p, d_prev, d = p, p_new, d, d_new
                    if k < n - 1:
                        q_new = ((x - alpha[k]) * q - (sb[k] * q_prev if k else 0)) / sb[k + 1]
                        q_prev, q = q, q_new
                        total += q * q
                return p, d, total
            nodes, weights = [], []
            for g in guesses:
                x = Num(repr(g)) if g else Num(0)
                for _ in range(100):
                    p, d, _t = value_and_slope(x)
                    if not d:
                        break
                    step = p / d
                    x -= step
                    if abs(step) <= tol * (abs(x) + tol):
                        break
                p, d, total = value_and_slope(x)
                nodes.append(x)
                weights.append(mu0 / total)
            for i in range(1, n):
                if abs(nodes[i] - nodes[i - 1]) <= tol * (abs(nodes[i]) + 1):
                    raise ArithmeticError("two nodes came out the same; try a smaller n")
        nodes = [x + 0 for x in nodes]
        weights = [w + 0 for w in weights]
    finally:
        Num.precision = old
    nodes = [x + 0 for x in nodes]
    weights = [w + 0 for w in weights]
    if kind in ("legendre", "chebyshev1", "chebyshev2", "hermite", "gegenbauer") or \
            (kind == "jacobi" and a == b):
        # symmetric rules: make x_i = -x_(n-1-i) exactly, and the middle node 0
        for i in range(n // 2):
            x = (nodes[n - 1 - i] - nodes[i]) / 2
            w = (weights[i] + weights[n - 1 - i]) / 2
            nodes[i], nodes[n - 1 - i] = -x, x
            weights[i], weights[n - 1 - i] = w, w
        if n % 2:
            nodes[n // 2] = Num(0)
    _gauss_rule_cache[key] = (nodes, weights)
    return list(nodes), list(weights)


def gauss_quadrature(f, n, kind="legendre", a=0, b=0, lower=None, upper=None):
    """The n-point Gaussian quadrature sum of w_i f(x_i) for the weight of
    `kind` (see gauss_rule):

        gauss_quadrature(lambda x: x**4, 5, "hermite")   # integral of x**4 e**(-x**2) = 3 sqrt(pi)/4
        gauss_quadrature(cos, 20, "laguerre")             # integral of cos(x) e**(-x) on 0..inf = 1/2
        gauss_quadrature(exp, 10, lower=0, upper=1)       # e - 1 (Gauss-Legendre on 0..1)

    For the finite kinds, lower and upper move the interval from -1..1
    (the weight moves with it)."""
    nodes, weights = gauss_rule(kind, n, a, b)
    old = Num.precision
    Num.precision = old + 5
    try:
        scale, shift = Num(1), Num(0)
        if lower is not None or upper is not None:
            if kind in ("hermite", "laguerre"):
                raise ValueError(f"{kind} rules are on a fixed interval")
            lo = Num(-1 if lower is None else lower)
            hi = Num(1 if upper is None else upper)
            scale, shift = (hi - lo) / 2, (hi + lo) / 2
        total = Num(0)
        for x, w in zip(nodes, weights):
            total += w * f(scale * x + shift)
        total *= scale
    finally:
        Num.precision = old
    return total + 0


# ---------------------------------------------------------------------------
# Bernoulli, Euler and Stirling numbers, their polynomials, and the
# Stieltjes constants
# ---------------------------------------------------------------------------

def bernfrac(n):
    """The Bernoulli number B_n as an exact fraction (numerator, denominator):
    bernfrac(10) = (5, 66). B_1 = -1/2."""
    n = _whole_number(n, "bernfrac")
    if n < 0:
        raise ValueError("bernfrac needs n >= 0")
    return _bernoulli_fraction(n)


def bernpoly(n, x=None):
    """The Bernoulli polynomial B_n(x) = sum C(n,k) B_k x**(n-k).
    bernpoly(n) gives the polynomial (exact coefficients); bernpoly(n, x)
    a number."""
    n = _whole_number(n, "bernpoly")
    if n < 0:
        raise ValueError("bernpoly needs n >= 0")
    coeffs = [_Q(0)] * (n + 1)
    for k in range(n + 1):
        p, q = _bernoulli_fraction(k)
        if p:
            coeffs[n - k] = _Q(_binomial(n, k) * p, q)
    poly = Polynomial(coeffs)
    if x is None:
        return poly
    return poly(x)


_euler_cache = [1]


def eulernum(n):
    """The Euler number E_n (the secant numbers with signs):
    E_0 = 1, E_2 = -1, E_4 = 5, E_6 = -61, and E_n = 0 for odd n.
    Exact whole numbers."""
    n = _whole_number(n, "eulernum")
    if n < 0:
        raise ValueError("eulernum needs n >= 0")
    if n % 2:
        return 0
    cache = _euler_cache
    if len(cache) <= n // 2:
        # Seidel's boustrophedon triangle gives the zigzag numbers;
        # |E_2k| is the 2k-th one
        row = [1]
        zig = [1]
        for m in range(1, n + 1):
            new = [0]
            for v in reversed(row):
                new.append(new[-1] + v)
            row = new
            zig.append(row[-1])
        cache[:] = [(-1) ** k * zig[2 * k] for k in range(n // 2 + 1)]
    return cache[n // 2]


def eulerpoly(n, x=None):
    """The Euler polynomial E_n(x) = sum C(n,k) E_k/2**k (x - 1/2)**(n-k).
    eulerpoly(n) gives the polynomial; eulerpoly(n, x) a number."""
    n = _whole_number(n, "eulerpoly")
    if n < 0:
        raise ValueError("eulerpoly needs n >= 0")
    shift = Polynomial([_Q(-1, 2), _Q(1)])          # x - 1/2
    poly = Polynomial([0])
    power = Polynomial([1])
    terms = []
    for j in range(n + 1):                          # power = (x - 1/2)^j
        terms.append(power)
        power = power * shift
    for k in range(0, n + 1, 2):
        e = eulernum(k)
        if e:
            poly = poly + terms[n - k] * Polynomial([_Q(_binomial(n, k) * e, 2 ** k)])
    if x is None:
        return poly
    return poly(x)


_stirling1_rows = [[1]]


def stirling1(n, k):
    """The (signed) Stirling number of the first kind s(n, k): the
    coefficient of x**k in x(x-1)(x-2)...(x-n+1). stirling1(5, 2) = -50.
    abs(s(n, k)) counts permutations of n things with k cycles."""
    n = _whole_number(n, "stirling1")
    k = _whole_number(k, "stirling1")
    if n < 0 or k < 0:
        raise ValueError("stirling1 needs n, k >= 0")
    if k > n:
        return 0
    rows = _stirling1_rows
    while len(rows) <= n:
        m = len(rows) - 1                           # build row m + 1 from row m
        prev = rows[-1]
        new = [0] * (m + 2)
        for j in range(m + 2):
            a = prev[j - 1] if j >= 1 else 0
            b = prev[j] if j <= m else 0
            new[j] = a - m * b                      # s(m+1, j) = s(m, j-1) - m s(m, j)
        rows.append(new)
    return rows[n][k]


def stirling2(n, k):
    """The Stirling number of the second kind S(n, k): the number of ways
    to split n things into k non-empty groups. stirling2(5, 2) = 15."""
    n = _whole_number(n, "stirling2")
    k = _whole_number(k, "stirling2")
    if n < 0 or k < 0:
        raise ValueError("stirling2 needs n, k >= 0")
    if k > n:
        return 0
    if n == 0:
        return 1
    if k == 0:
        return 0
    # S(n, k) = (1/k!) sum (-1)^(k-j) C(k, j) j^n
    total = 0
    c = 1
    for j in range(k + 1):
        if j:
            c = c * (k - j + 1) // j
        term = c * j ** n
        total += -term if (k - j) % 2 else term
    fact = 1
    for j in range(2, k + 1):
        fact *= j
    return total // fact


# ---- Stieltjes constants ----

def _log_derivatives(n):
    """The derivatives of f(y) = ln(y)^n / y, one after another: the m-th
    is sum_i c[i] ln(y)^i / y^(m+1), with whole-number c[i]."""
    cur = [0] * n + [1]                    # ln^n y / y
    m = 0
    while True:
        yield cur
        m += 1
        new = [0] * (n + 1)
        for i, c in enumerate(cur):
            if c:
                # d/dy ln^i y / y^m = (i ln^(i-1) y - m ln^i y) / y^(m+1)
                if i:
                    new[i - 1] += c * i
                new[i] -= c * m
        cur = new


def _stieltjes(n, a):
    """gamma_n(a) by Euler-Maclaurin; returns (value, size of the parts)."""
    N = _to_int((Num(Num.precision) * Num("0.4") + 3 * n + 10)._re) + max(0, -_to_int(a.real._re))
    for _ in range(12):
        result = _stieltjes_at(n, a, N)
        if result is not None:
            return result
        N = N * 2
    raise ArithmeticError("stieltjes didn't converge")


def _stieltjes_at(n, a, N):
    d = Num.precision
    tiny = Num(10) ** -(d + 3)
    total, size = Num(0), Num(0)
    for k in range(N):
        y = a + k
        if not y:
            raise ValueError("the Stieltjes constants aren't defined for a = 0, -1, -2, ...")
        L = ln(y)
        term = L ** n / y
        total += term
        size = max(size, abs(total))
    y = a + N
    L = ln(y)
    tail = -L ** (n + 1) / (n + 1) + L ** n / (2 * y)
    total += tail
    size = max(size, abs(tail))
    # - sum_j B_2j/(2j)! f^(2j-1)(N)
    maxj = 4 * d + 100
    derivs = _log_derivatives(n)
    next(derivs)                                  # the 0th: f itself
    powers_L = [Num(1)]
    for i in range(n):
        powers_L.append(powers_L[-1] * L)
    fact = 1
    previous = None
    for j in range(1, maxj):
        m = 2 * j - 1
        fact = fact * (2 * j - 1) * (2 * j) if j > 1 else 2
        num, den = _bernoulli_fraction(2 * j)
        if j > 1:
            next(derivs)                          # skip the even one
        c = next(derivs)                          # the (2j-1)-th
        val = sum((ci * powers_L[i] for i, ci in enumerate(c) if ci), Num(0)) / y ** (m + 1)
        term = Num(num) / (den * fact) * val
        total -= term
        t = abs(term)
        if t <= tiny * (abs(total) + tiny):
            return total, size
        if previous is not None and t > previous and j > 3:
            return None                          # start further out
        previous = t
    return None


@_special_guard
def stieltjes(n, a=1):
    """The Stieltjes constant gamma_n(a): the coefficients in
    zeta(s, a) = 1/(s-1) + sum (-1)**n gamma_n(a)/n! (s-1)**n.
    gamma_0 = Euler's gamma; gamma_0(a) = -digamma(a). a may be complex."""
    n = _whole_number(n, "stieltjes")
    if n < 0:
        raise ValueError("stieltjes needs n >= 0")
    a = Num(a)
    if _is_pole(a):
        raise ValueError("the Stieltjes constants aren't defined for a = 0, -1, -2, ...")
    old = Num.precision
    added = 0
    try:
        for _ in range(4):
            value, size = _stieltjes(n, a)
            if not value:
                return value
            lost = _log10_size(size) - _log10_size(value)
            if lost <= added + 2:
                return value
            added = lost + 5
            Num.precision = old + added
            a = a + 0
        return value
    finally:
        Num.precision = old


# ---------------------------------------------------------------------------
# Infinite sums, infinite products, limits, and series acceleration
# ---------------------------------------------------------------------------

class _Infinity:
    """inf and -inf, as end points for nsum, nprod and limit (not a number)."""
    __slots__ = ("sign",)

    def __init__(self, sign):
        self.sign = sign

    def __neg__(self):
        return _Infinity(-self.sign)

    def __pos__(self):
        return self

    def __eq__(self, other):
        return isinstance(other, _Infinity) and other.sign == self.sign

    def __hash__(self):
        return hash(("inf", self.sign))

    def __repr__(self):
        return "inf" if self.sign > 0 else "-inf"


inf = _Infinity(1)


def _infinite(x):
    """1 or -1 for inf or -inf (also Python's float ones), otherwise 0."""
    if isinstance(x, _Infinity):
        return x.sign
    if isinstance(x, float) and x in (float("inf"), float("-inf")):
        return 1 if x > 0 else -1
    return 0


def _levin_u(sums, terms, n0, k):
    """Levin's u-transform from sums[n0 .. n0+k]; (value, rounding error), or None."""
    if n0 + k >= len(terms):
        return None
    top, bottom, biggest = Num(0), Num(0), Num(0)
    c = 1
    for j in range(k + 1):
        i = n0 + j
        if not terms[i]:
            return None
        w = Num((-c if j % 2 else c) * (i + 1) ** max(k - 2, 0)) / terms[i]
        top += w * sums[i]
        bottom += w
        biggest = max(biggest, abs(w) * (abs(sums[i]) + abs(terms[i])))
        c = c * (k - j) // (j + 1)
    if not bottom:
        return None
    return top / bottom, biggest / abs(bottom) * Num(10) ** -(Num.precision - 3)


def _wynn_epsilon(seq):
    """Wynn's epsilon algorithm (iterated Shanks); the last even-column entry."""
    before = [Num(0)] * (len(seq) + 1)
    row = list(seq)
    best = row[-1]
    column = 0
    while len(row) > 1:
        new = []
        for i in range(len(row) - 1):
            d = row[i + 1] - row[i]
            if not d:                       # already settled
                return row[i + 1] if column % 2 == 0 else best
            new.append(before[i + 1] + 1 / d)
        before, row = row, new
        column += 1
        if column % 2 == 0:
            best = row[-1]
    return best


def _cvz(b, n):
    """b_0 - b_1 + b_2 - ... from n terms (Cohen, Rodriguez Villegas, Zagier)."""
    # d = ((3 + sqrt 8)^n + (3 - sqrt 8)^n)/2, a whole number
    p, d = 1, 3
    for _ in range(n - 1):
        p, d = d, 6 * d - p
    x, c, total = -1, -d, Num(0)
    for k in range(n):
        c = x - c
        total += c * b[k]
        x = x * 2 * (k + n) * (k - n) // ((2 * k + 1) * (k + 1))
    return total / d


class _TermCache:
    """f(start), f(start+1), ... and the running totals, worked out once."""

    def __init__(self, f, start):
        self.f, self.start = f, start
        self.terms, self.sums = [], []

    def at(self, i):
        return Num(self.f(Num(self.start + i)))

    def upto(self, n):
        while len(self.terms) < n:
            t = self.at(len(self.terms))
            self.terms.append(t)
            self.sums.append(self.sums[-1] + t if self.sums else t)


def _agree(a, b, scale, digits):
    return abs(a - b) <= Num(10) ** -digits * max(abs(b), scale)


def _shrinking(terms, factor="0.98"):
    """Do the terms look like they go to 0? (compares blocks)"""
    n = len(terms)
    late = max(abs(t) for t in terms[n // 2:])
    early = max(abs(t) for t in terms[n // 4:n // 2])
    return late < early * Num(factor)


def _extrapolate(xs, ys):
    """The value at x = 0 of the polynomial through the points."""
    ys = list(ys)
    for step in range(1, len(xs)):
        for i in range(len(xs) - step):
            ys[i] = (xs[i + step] * ys[i] - xs[i] * ys[i + 1]) / (xs[i + step] - xs[i])
    return ys[0]


def _shape(term, powers=(14, 22)):
    """If term(n) behaves like r**-n * n**-p * (c0 + c1/n + ...), the pair
    (r, p), else None. Looked at far out and at two scales, because over a
    short stretch cos(n/1000)/n**2, say, can't be told from a power law
    (and the transforms then agree on a wrong answer)."""
    for power in powers:
        found = []
        for base in (2 ** power, 2 ** (power + 1)):
            points = [base + i * base // 4 for i in range(9)]
            xs, rs = [], []
            for i in points:
                try:
                    here, after = term(i), term(i + 1)
                except (ArithmeticError, ValueError):
                    return None
                if not here or not after:
                    return None
                rs.append(here / after)
                xs.append(Num(1) / (i + 1))
                if len(rs) == 2 and abs(rs[1] - rs[0]) > Num("0.01") * abs(rs[0]):
                    return None
            r = _extrapolate(xs, rs)
            if not r:
                return None
            found.append((r, _extrapolate(xs, [(v / r - 1) / x for v, x in zip(rs, xs)])))
        (r1, p1), (r2, p2) = found
        if abs(r1 - r2) <= Num(10) ** -12 * abs(r2) and abs(p1 - p2) <= Num(10) ** -9 * (abs(p2) + 1):
            return r2, p2
    return None


def _shape_converges(shape):
    """Does a sum of terms of this shape converge?"""
    r, p = shape
    small = Num(10) ** -7
    if abs(abs(r) - 1) > small:
        return abs(r) > 1
    return p.real > (1 if abs(r - 1) <= small else 0) + small


def _accept(a, b, scale, digits):
    """b if the estimates a and b agree to `digits`, 0 if both are 0 as far
    as can be told next to the size of the terms, None if they don't agree."""
    if abs(a - b) <= Num(10) ** -digits * abs(b):
        return b
    if max(abs(a), abs(b)) <= Num(10) ** (4 - digits) * scale:
        return Num(0)
    return None


def _levin_checked(terms, sums, digits, term, powers=(14, 22)):
    """The Levin value if separate estimates agree to `digits`, else None.
    term(i) works out any single term, to check how they behave far out."""
    if not _shrinking(terms, 1):
        return None                                # not before they start shrinking
    shape = _shape(term, powers)
    if shape is None or not _shape_converges(shape):
        return None
    scale = max(abs(t) for t in terms)
    for factor in (9, 13, 19, 28):
        k = digits * factor // 10 + 4
        for n0 in (0, 12):
            one = _levin_u(sums, terms, n0, k)
            two = _levin_u(sums, terms, n0 + 3, k + 2)
            if one is None or two is None:
                continue
            value = _accept(one[0], two[0], scale, digits)
            if value is None:
                continue
            room = Num(10) ** -digits * abs(value) if value else Num(10) ** (4 - digits) * scale
            if one[1] < room and two[1] < room:
                return value
    return None


def _condensed(cache, digits):
    """Van Wijngaarden's trick for terms of one sign: b_k = sum 2^j a(2^j k)
    turns the sum into the alternating one b_1 - b_2 + b_3 - ..., which
    also copes with logarithms in the terms."""
    skip = 8                                       # add the first few directly
    n = digits * 131 // 100 + 14
    tiny = Num(10) ** -(digits + 6)
    b, work = [], 0
    for k in range(1, n + 1):
        total, j, last = Num(0), 0, None
        while True:
            t = cache.at(skip - 1 + (k << j)) * (1 << j)
            total += t
            work += 1
            size = abs(t)
            if last is not None and j > 12:
                if size >= last * Num("0.985"):
                    return None                    # not shrinking: diverges or too slow
                if size * last <= tiny * abs(total) * (last - size):
                    break
            last = size
            j += 1
            if work > 150000:
                return None
        b.append(total)
    one, two = _cvz(b, n - 8), _cvz(b, n)
    head = cache.sums[skip - 1]
    scale = max(abs(t) for t in cache.terms)
    return _accept(head + one, head + two, scale, digits)


class _Cancelled(Exception):
    """The terms cancel down to the rounding noise."""


def _direct_sum(cache, digits, limit, patient=False):
    """Plain adding, if the terms become negligible within `limit` terms.
    patient: don't give up before 2000 terms, however it looks."""
    n = 32
    tiny = Num(10) ** -(digits + 3)
    while True:
        cache.upto(n)
        t, value = cache.terms, cache.sums[-1]
        late = max(abs(x) for x in t[3 * n // 4:])
        early = max(abs(x) for x in t[n // 2:3 * n // 4])
        noise = max(abs(x) for x in t) * n * Num(10) ** -Num.precision
        goal = max(tiny * abs(value), noise)
        if late * 2 <= early or not late:
            if late * n * 3 <= goal:
                if noise and noise > tiny * abs(value):
                    raise _Cancelled
                return value
        if n >= limit:
            return None
        if n >= (2000 if patient else 100) and late and early:
            # digits still to go against digits gained per quarter of n
            gain = _log10_size(early) - _log10_size(late)
            need = _log10_size(late) - _log10_size(goal)
            if gain > 0:
                if n + need * (n // 4) // gain > limit:
                    return None
            elif late <= early or n >= 400:
                return None
        n = min(limit, n * 5 // 4 + 1)


def _infinite_sum(f, start, digits):
    """sum of f(n) for n = start, start + 1, ...; correct to about `digits`."""
    for times in (3, 12, 48):
        try:
            return _infinite_sum_at(f, start, digits, times * digits + 30)
        except _Cancelled:                         # try again with more digits
            pass
    return Num(0)


def _infinite_sum_at(f, start, digits, precision):
    old = Num.precision
    Num.precision = precision
    try:
        cache = _TermCache(f, start)
        value = _direct_sum(cache, digits, 1500)
        if value is not None:
            return value
        n = digits * 28 // 10 + 24
        cache.upto(n)
        terms, sums = cache.terms[:n], cache.sums[:n]
        if not _shrinking(terms, 1):
            value = _direct_sum(cache, digits, 12000, patient=True)   # they may shrink later
            if value is not None:
                return value
            raise ArithmeticError("the terms don't seem to go to 0, so the sum diverges")
        value = _levin_checked(terms, sums, digits, cache.at)
        if value is not None:
            return value
        scale = max(abs(t) for t in terms)
        tail = terms[8:]
        fading = _shrinking(terms)
        if not fading:
            shape = _shape(cache.at)
            fading = shape is not None and _shape_converges(shape)
        if fading and all(t.is_real() for t in tail):
            signs = [1 if t > 0 else -1 if t < 0 else 0 for t in tail]
            if 0 not in signs and all(a == -b for a, b in zip(signs, signs[1:])):
                b = [t if i % 2 == 0 else -t for i, t in enumerate(tail)]
                m = digits * 131 // 100 + 14
                one, two = sums[7] + _cvz(b, m - 8), sums[7] + _cvz(b, m)
                value = _accept(one, two, scale, digits)
                if value is not None:
                    return value
            if 0 not in signs and len(set(signs)) == 1:
                shape = _shape(cache.at)
                if shape is not None and not _shape_converges(shape):
                    raise ArithmeticError("the terms shrink like 1/n or slower, so the sum diverges")
                value = _condensed(cache, digits)
                if value is None:
                    value = _direct_sum(cache, digits, 12000, patient=True)
                if value is not None:
                    return value
                raise ArithmeticError("couldn't sum this: it diverges or converges too slowly")
        # patterns that repeat: add the terms in blocks, which makes them smooth
        for p in (2, 3, 4, 5, 6, 7, 8, 10, 12):
            count = digits * 21 // 10 + 24
            cache.upto(p * count)
            bs = [cache.sums[p * i + p - 1] for i in range(count)]
            bt = [bs[0]] + [bs[i] - bs[i - 1] for i in range(1, count)]
            if max(abs(t) for t in bt[8:]) <= Num(10) ** -(2 * digits) * scale:
                return bs[-1]                      # the blocks cancel completely
            if any(bt):
                value = _levin_checked(bt, bs, digits, lambda i: sum((cache.at(p * i + j) for j in range(p)), Num(0)))
                if value is not None:
                    return value
        # several oscillations at once: Shanks
        for m in (3 * digits, 5 * digits) if fading else ():
            m |= 1
            cache.upto(m + 8)
            one, two = _wynn_epsilon(cache.sums[:m]), _wynn_epsilon(cache.sums[5:m + 6])
            value = _accept(one, two, scale, digits)
            if value is not None:
                return value
        value = _direct_sum(cache, digits, 12000)
        if value is not None:
            return value
        raise ArithmeticError("couldn't sum this: it diverges or converges too slowly")
    finally:
        Num.precision = old


def _sum_bounds(start, end, name):
    out = []
    for x in (start, end):
        if _infinite(x):
            out.append(inf if _infinite(x) > 0 else -inf)
        else:
            out.append(_whole_number(x, name))
    return out


def _sum_any(f, a, b, digits):
    """The sum over a..b, where either end may be infinite."""
    if a == inf or b == -inf:
        return Num(0)
    if a == -inf and b == inf:
        return _infinite_sum(f, 0, digits) + _infinite_sum(lambda n: f(-n), 1, digits)
    if b == inf:
        return _infinite_sum(f, a, digits)
    if a == -inf:
        return _infinite_sum(lambda n: f(-n), -b, digits)
    total = Num(0)
    for n in range(a, b + 1):
        total += f(Num(n))
    return total


def nsum(f, start, end=inf):
    """The sum of f(n) for n = start, start + 1, ..., end, where end is
    usually inf. Slowly converging sums are accelerated, so they come out
    to the full precision too:

        nsum(lambda n: 1 / n**2, 1, inf)              # pi**2/6
        nsum(lambda n: (-1)**n / (2*n + 1), 0, inf)   # pi/4
        nsum(lambda n: ln(n) / n**2, 1, inf)          # -zeta'(2)
        nsum(lambda n: 1 / (n**2 + 1), -inf, inf)     # pi coth(pi)

    An answer is only given when separate estimates agree; a sum that
    diverges (or that can't be confirmed) raises ArithmeticError. f gets n
    as a Num, and is called with a higher Num.precision than yours."""
    a, b = _sum_bounds(start, end, "nsum")
    old = Num.precision
    Num.precision = old + 10
    try:
        value = _sum_any(f, a, b, old + 6)
    finally:
        Num.precision = old
    return value + 0


class _ZeroFactor(Exception):
    pass


def nprod(f, start, end=inf):
    """The product of f(n) for n = start, ..., end (usually inf):

        nprod(lambda n: 4*n**2 / (4*n**2 - 1), 1, inf)    # pi/2 (Wallis)
        nprod(lambda n: 1 - 1/n**2, 2, inf)               # 1/2

    Works like nsum, on the logarithms. A product whose factors don't go
    to 1, or that shrinks to 0 or grows without end, raises ArithmeticError."""
    a, b = _sum_bounds(start, end, "nprod")
    old = Num.precision
    Num.precision = old + 10
    try:
        if a != -inf and b != inf and a != inf and b != -inf:
            value = Num(1)
            for n in range(a, b + 1):
                value *= f(Num(n))
        else:
            def log_term(n):
                v = Num(f(n))
                if not v:
                    raise _ZeroFactor
                return ln(v)
            try:
                value = exp(_sum_any(log_term, a, b, old + 8))
                if all(Num(f(Num(n))).is_real() for n in (range(a, a + 9) if b == inf and a != -inf
                                                          else range(-4, 5) if b == inf else range(b - 8, b + 1))):
                    value = value.real
            except _ZeroFactor:
                value = Num(0)
            except ArithmeticError:
                raise ArithmeticError("couldn't work out this product: it doesn't converge "
                                      "to a nonzero number, or does so too slowly") from None
    finally:
        Num.precision = old
    return value + 0


def _settle(g, digits, others=None):
    """The limit of g(s) as s (a power of ten, 10**s away) grows; None if
    it can't be confirmed. g(s, c) is f at distance c * 10**-s; others(s)
    gives more values that have to agree."""
    old = Num.precision
    try:
        for reach in (digits + 6, 4 * digits):
            Num.precision = 10 * reach + 30
            try:
                a, b = g(reach, 1), g(reach, 3)
                if others and not all(_agree(v, b, Num(10) ** -digits, digits) for v in others(reach)):
                    continue
                far, mid = g(reach // 8 + 1, 1), g(reach // 3 + 1, 1)
            except (ArithmeticError, ValueError):
                continue
            if _agree(a, b, Num(0), digits) if (a or b) else True:
                # the values further out must be heading to the same place
                near, wide = abs(mid - b), abs(far - b)
                if near <= wide * Num("0.9") or wide <= Num(10) ** -digits * abs(b) or not wide:
                    return b
            elif abs(b) <= Num(10) ** -digits and abs(a) <= Num(10) ** -digits \
                    and abs(b) < abs(mid) < abs(far):
                return Num(0)
        return None
    finally:
        Num.precision = old


def _limit_at_infinity(f, sign, digits):
    h = (lambda n: Num(f(n))) if sign > 0 else (lambda n: Num(f(-n)))
    old = Num.precision
    # first from f(1), f(2), f(3), ..., treated as the running totals of a sum
    for first in (1, 20):
        Num.precision = 3 * digits + 30
        try:
            count = digits * 28 // 10 + 24
            sums = [h(Num(first + i)) for i in range(count)]
            terms = [sums[0]] + [sums[i] - sums[i - 1] for i in range(1, count)]
            if not any(terms[count // 2:]):
                return sums[-1]
            if all(terms):
                value = _levin_checked(terms, sums, digits,
                                       lambda i: h(Num(first + i)) - h(Num(first + i - 1)), (10,))
                if value is not None:
                    return value
            break
        except (ArithmeticError, ValueError):
            continue
        finally:
            Num.precision = old
    # then far out, where little is left of the difference
    # (also at odd numbers and so on, to catch things like (-1)**n)
    return _settle(lambda s, c: h(c * Num(10) ** s), digits,
                   lambda s: [h(3 * Num(10) ** s + j) for j in (1, 2, 5)])


def limit(f, x0, direction=0):
    """The limit of f(x) as x goes to x0, a number or inf or -inf:

        limit(lambda x: sin(x) / x, 0)              # 1
        limit(lambda n: (1 + 1/n)**n, inf)          # e
        limit(lambda x: abs(x) / x, 0, direction=1) # 1 (from above)

    direction: 1 comes from above, -1 from below, 0 (the default) from both
    sides, which must agree. For inf, f is only looked at on whole numbers,
    so sequences work too. Raises ArithmeticError when f doesn't settle
    down to one number, or does so too slowly to be sure."""
    old = Num.precision
    digits = old + 5
    Num.precision = old + 10
    try:
        sign = _infinite(x0)
        if sign:
            values = [_limit_at_infinity(f, sign, digits)]
        else:
            if direction not in (-1, 0, 1):
                raise ValueError("direction should be 1 (from above), -1 (from below) or 0 (both)")
            x0 = Num(x0)
            sides = (direction,) if direction else (1, -1)
            values = [_settle(lambda s, c: Num(f(x0 + side * c * Num(10) ** -s)), digits)
                      for side in sides]
        if any(v is None for v in values):
            raise ArithmeticError("couldn't find the limit: f doesn't settle down to one number, "
                                  "or does so too slowly")
        if len(values) == 2 and not _agree(values[0], values[1], Num(1), digits - 2):
            raise ArithmeticError("the limits from above and below are different; "
                                  "use direction=1 or direction=-1")
        value = values[0]
    finally:
        Num.precision = old
    return value + 0


# ---- the transforms on their own ----

def _sequence(seq, least, name):
    seq = [Num(s) for s in seq]
    if len(seq) < least:
        raise ValueError(f"{name} needs at least {least} values")
    return seq


@_special_guard
def shanks(seq):
    """The repeated Shanks transformation (Wynn's epsilon algorithm) of a list
    of running totals: a guess at where they are heading. Best for
    alternating and geometric-like series."""
    return _wynn_epsilon(_sequence(seq, 3, "shanks"))


@_special_guard
def richardson(seq):
    """Richardson extrapolation of s_1, s_2, ..., s_N, assuming
    s_n = S + c1/n + c2/n**2 + ...; the first value must be the n = 1 one."""
    seq = _sequence(seq, 2, "richardson")
    N = len(seq) - 1
    total, c, fact = Num(0), 1, 1
    for j in range(2, N + 1):
        fact *= j
    for k in range(N + 1):                   # sum (-1)^(N-k) (k+1)^N C(N, k) s_(k+1) / N!
        total += (-1) ** (N - k) * (k + 1) ** N * c * seq[k]
        c = c * (N - k) // (k + 1)
    return total / fact


@_special_guard
def levin(seq):
    """Levin's u-transform of a list of running totals: the strongest
    general method, for alternating, geometric and power-like series. It
    also gives values to some divergent series."""
    seq = _sequence(seq, 3, "levin")
    terms = [seq[0]] + [seq[i] - seq[i - 1] for i in range(1, len(seq))]
    start = 0 if terms[0] else 1
    if not all(terms[start:]):
        if not terms[-1]:
            return seq[-1]                   # already settled
        raise ArithmeticError("levin needs every step in the list to be nonzero; try shanks")
    result = _levin_u(seq, terms, start, len(seq) - 1 - start)
    if result is None:
        raise ArithmeticError("levin broke down on this list; try shanks")
    return result[0]


# x.sin() and so on also work on the stand-in for x
for _name in ("sqrt", "root", "exp", "ln", "log", "sin", "cos", "tan", "sec",
              "csc", "cot", "asin", "acos", "atan", "sinh", "cosh", "tanh",
              "asinh", "acosh", "atanh", "arg", "conjugate"):
    setattr(Expr, _name, getattr(_Dual, _name))


I = Num(0, 1)     # the imaginary unit

# what "from num import *" brings in
__all__ = ["Num", "I", "derivative", "formula", "integral",
           "find_root", "partial",
           "contour_integral", "circle", "arc", "line", "curve", "Path",
           "Vector", "VectorFunction", "dot", "cross",
           "VectorField", "gradient", "divergence", "curl", "line_integral",
           "laplacian", "directional_derivative",
           "Matrix", "det", "solve", "inverse", "jacobian", "polyroots",
           "rref", "rank", "nullity", "null_space", "column_space", "row_space",
           "left_null_space", "Subspace", "span", "basis", "dimension", "is_independent",
           "linear_combination", "coordinates", "change_of_basis", "LinearMap",
           "characteristic_polynomial", "eigenvalues", "eigenvectors", "is_diagonalizable",
           "diagonalize", "jordan_form", "inner", "norm", "angle", "project",
           "gram_schmidt", "orthogonal_complement", "is_orthogonal_set",
           "is_orthonormal_set", "lu", "qr", "cholesky", "svd", "pinv", "least_squares",
           "cond", "expm", "adjugate", "minor", "cofactor", "kron",
           "sieve", "isprime", "factorint", "primepi", "nextprime", "prevprime",
           "gcd", "lcm", "divisors", "divisor_sigma", "totient", "carmichael", "mobius",
           "primeomega", "primenu", "liouville", "radical", "mangoldt",
           "chebyshev_theta", "chebyshev_psi", "partition",
           "gamma", "loggamma", "beta", "polygamma", "digamma", "euler_gamma", "bernoulli",
           "lower_gamma", "upper_gamma", "incomplete_beta", "barnes_g", "k_function",
           "hyper", "hyp0f1", "hyp1f1", "hyp2f1", "meijerg", "foxh",
           "lambertw", "agm", "besselj", "bessely", "besseli", "besselk", "hankel1", "hankel2",
           "zeta", "xi", "siegeltheta", "siegelz",
           "hurwitz_zeta", "dirichlet_eta", "dirichlet_beta", "dirichlet_l", "polylog", "lerchphi",
           "erf", "erfc", "erfi", "erfinv", "dawson", "fresnels", "fresnelc",
           "ei", "e1", "expint", "li", "si", "ci", "shi", "chi", "airyai", "airybi",
           "elliprf", "elliprc", "elliprj", "elliprd", "elliprg", "ellipk", "ellipe", "ellipf",
           "ellippi", "jtheta", "nome", "ellipfun", "jacobi_am", "dedekind_eta", "kleinj",
           "jinvariant", "eisenstein", "modular_lambda", "modular_discriminant", "ramanujan_tau",
           "Polynomial", "legendre", "chebyt", "chebyu", "hermite", "laguerre", "jacobi", "gegenbauer",
           "legenp", "legenq", "spherharm", "gauss_rule", "gauss_quadrature",
           "bernfrac", "bernpoly", "eulernum", "eulerpoly", "stirling1", "stirling2", "stieltjes",
           "inf", "nsum", "nprod", "limit", "shanks", "richardson", "levin",
           "solve_ode", "ODESolution", "solve_bvp", "BVPSolution",
           "solve_pde", "PDESolution", "dirichlet", "neumann", "robin", "periodic",
           "sqrt", "root", "exp", "ln", "log",
           "sin", "cos", "tan", "sec", "csc", "cot",
           "asin", "acos", "atan", "sinh", "cosh", "tanh",
           "asinh", "acosh", "atanh",
           "arg", "conjugate", "real", "imag", "is_real", "is_integer",
           "pi", "e"]


if __name__ == "__main__":
    print("1/3           =", Num(1) / 3)
    print("0.1 + 0.2     =", Num("0.1") + Num("0.2"))
    print("2 ** 200      =", Num(2) ** 200)
    print("sqrt(2)       =", Num(2).sqrt())
    print("sqrt(-4)      =", Num(-4).sqrt())
    print("(3+4i)(1-2i)  =", Num("3+4i") * Num("1-2i"))
    print("(3+4i)(3-4i)  =", Num("3+4i") * Num("3-4i"))
    print("i * i         =", I * I)
    print("e ** (i*pi)   =", (I * Num.pi()).exp())
    Num.precision = 100
    print("pi, 100 digits =", Num.pi())
    Num.precision = 50
    f = lambda x: x ** 2 * sin(x)
    print("derivative of x**2*sin(x):", derivative(f))
    print("  at x = 2:", derivative(f)(2))
    print("second derivative of tan:", derivative(tan, 2))
    print("integral of sin from 0 to pi:", integral(0, pi(), sin))
    print("integral of exp(-x**2) from 0 to 1, 40 digits:",
          integral(0, 1, lambda x: exp(-x ** 2), precision=40))
    print("double integral of x*y, 0<x<1, 0<y<x:",
          integral([0, 0], [1, lambda x: x], lambda x, y: x * y, n=2))
    g = lambda x, y: x ** 2 * y + sin(x * y)
    print("partial of x**2*y + sin(x*y) by x:", partial(g, "x"))
    print("mixed partial, by x then y:", partial(g, "x", "y"))
    print("contour integral of 1/z around the unit circle:",
          contour_integral(lambda z: 1 / z, circle(0, 1)))
    v, w = Vector(1, 2, 3), Vector(4, 5, 6)
    print("dot and cross of", v, "and", w, ":", dot(v, w), cross(v, w))
    helix = Vector(cos, sin, lambda t: t)
    print("velocity of the helix", helix, ":", derivative(helix))
    print("its speed:", abs(derivative(helix)))
    F = VectorField(lambda x, y: -y, lambda x, y: x)
    print("work done by", F, "around the unit circle:",
          line_integral(F, Vector(cos, sin), 0, 2 * pi()))
    print("laplacian of 1/r in 3D:",
          laplacian(lambda x, y, z: 1 / sqrt(x ** 2 + y ** 2 + z ** 2)))
    print("directional derivative of x**2*y toward (3, 4):",
          directional_derivative(lambda x, y: x ** 2 * y, Vector(3, 4)))
    print("solution of y'' = -y, y(0) = 1, y'(0) = 0:", solve_ode(lambda t, y, dy: -y, 0, [1, 0]))
    sol = solve_ode(lambda t, y: y ** 2 - t, 0, Num("0.5"))
    print("nonlinear y' = y**2 - t, y(0) = 0.5, at t = 1:", sol(1))
    bvp = solve_bvp(lambda t, y, dy: -exp(y), 0, 1, left=[0, None], right=[0, None])
    print("boundary value problem y'' = -exp(y), y(0) = y(1) = 0, at t = 0.5:", bvp(Num("0.5")))
    heat = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1), boundary={"all": 0},
                     initial=lambda x: sin(pi() * x))
    print("heat equation:", heat)
    M = Matrix([[2, 1], [1, 2]])
    print("eigenvalues and eigenvectors of", M, ":", eigenvectors(M))
    print("null space of [[1, 2, 3], [2, 4, 6]]:", null_space(Matrix([[1, 2, 3], [2, 4, 6]])))
    print("primes up to 50:", sieve(50))
    print("factorint(2**64 + 1):", factorint(2 ** 64 + 1), " isprime(2**61 - 1):", isprime(2 ** 61 - 1),
          " primepi(10**9):", primepi(10 ** 9))
    print("sigma(12), phi(36), mu(30), p(100):", divisor_sigma(12), totient(36), mobius(30), partition(100))
    print("gamma(1/2) =", gamma(Num("0.5")), " Barnes G(1/2) =", barnes_g(Num("0.5")))
    print("2F1(1, 1; 2; 1/2) = 2 ln 2:", hyper([1, 1], [2], Num("0.5")))
    print("Meijer G for ln(1 + z) at z = 3:", meijerg([[1, 1], []], [[1], [0]], 3))
    print("Lambert W(1):", lambertw(1), " agm(1, sqrt(2)):", agm(1, sqrt(2)))
    print("Bessel J0(1):", besselj(0, 1))
    print("zeta(2):", zeta(2), " Z(10):", siegelz(10))
    print("Li2(1/2):", polylog(2, Num("0.5")), " Catalan:", dirichlet_beta(2))
    print("eta(1):", dirichlet_eta(1), " L(1, chi mod 3):", dirichlet_l(1, [0, 1, -1]))
    print("zeta(2, 1/2):", hurwitz_zeta(2, Num("0.5")), " Phi(1/2, 2, 1):", lerchphi(Num("0.5"), 2, 1))
    print("erf(1):", erf(1), " erfc(10):", erfc(10))
    print("Ei(1):", ei(1), " li(10**6):", li(10**6))
    print("Si(pi):", si(pi()), " Ci(1):", ci(1))
    print("Ai(0):", airyai(0), " Bi'(1):", airybi(1, derivative=1))
    print("K(1/2):", ellipk(Num("0.5")), " E(1/2):", ellipe(Num("0.5")))
    print("sn(1 | 1/2):", ellipfun("sn", 1, Num("0.5")), " theta_3(0, 1/2):", jtheta(3, 0, Num("0.5")))
    print("eta(i):", dedekind_eta(I), " j(i):", jinvariant(I), " tau(12):", ramanujan_tau(12))
    print("legendre(4):", legendre(4), " hermite(4):", hermite(4), " P_4(1/2):", legendre(4, Num("0.5")))
    print("Y_2^1(1, 2):", spherharm(2, 1, 1, 2))
    print("Gauss-Hermite, x**4 e**(-x**2):", gauss_quadrature(lambda x: x ** 4, 5, "hermite"))
    print("B_10:", bernfrac(10), " E_10:", eulernum(10), " s(5,2):", stirling1(5, 2), " S(5,2):", stirling2(5, 2))
    print("gamma_1:", stieltjes(1), " bernpoly(3):", bernpoly(3))
    print("sum of 1/n**2:", nsum(lambda n: 1 / n**2, 1, inf), " Wallis product:", nprod(lambda n: 4*n**2 / (4*n**2 - 1), 1, inf))
    print("limit of (1 + 1/n)**n:", limit(lambda n: (1 + 1/n)**n, inf))
    print("root of cos(x) = x:", find_root(lambda x: cos(x) - x, 1))
    print("root of x**3 - x - 1 between 1 and 2:",
          find_root(lambda x: x ** 3 - x - 1, (1, 2)))