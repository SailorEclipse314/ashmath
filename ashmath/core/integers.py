"""Helpers on Python whole numbers: digits, square roots, gcd, binomials."""

try:
    from .. import _native
    _native.gcd_bytes, _native.small_gcd
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = []


_TENS = [10 ** k for k in range(1300)]           # kept, because every sum and product counts digits


def _digits(n):
    """How many decimal digits abs(n) has (0 has none)."""
    n = abs(n)
    if n == 0:
        return 0
    bits = n.bit_length()
    d = bits * 30103 // 100000                  # right, or one off
    if bits < 4000:
        if d and _TENS[d - 1] > n:
            d -= 1
        while _TENS[d] <= n:
            d += 1
        return d
    while 10 ** d <= n:
        d += 1
    while 10 ** (d - 1) > n:
        d -= 1
    return d


def _isqrt(n):
    """Floor of the square root of n (Newton's method)."""
    if n < 1 << 104:
        x = int(n ** 0.5)                       # right to 52 bits, so this is it or next to it
        while x * x > n:
            x -= 1
        while (x + 1) * (x + 1) <= n:
            x += 1
        return x
    if n.bit_length() < 2000:
        shift = (n.bit_length() - 100) // 2
        x = (int((n >> 2 * shift) ** 0.5) + 2) << shift           # a bit too large, with 50 right bits
    else:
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


# ---- tidying a formula ----
#
# A formula is rewritten as a sum of terms, each term being
#     (fraction) * base1**power1 * base2**power2 * ...
# which makes it easy to combine like terms (x*y + 2*x*y is 3*x*y) and
# powers (x * x**2 is x**3). Then it's written back out, pulling out any
# factor every term shares: 2*exp(-t)*cos(t) - 2*exp(-t)*sin(t) becomes
# 2*exp(-t)*(cos(t) - sin(t)).
def _gcd(a, b):
    if _native:
        small = _native.small_gcd(a, b)
        if small is not None:
            return small
        a, b = abs(b), abs(a) % abs(b) if b else abs(a)
        if b.bit_length() < 65:
            return _native.small_gcd(b, a % b) if b else a
    if _native and b and a.bit_length() > 150 and b.bit_length() > 150:
        a, b = abs(b), abs(a) % abs(b)                  # now they have about the same size
        n = a.bit_length() // 64 * 8 + 8
        return int.from_bytes(_native.gcd_bytes(a.to_bytes(n, "little"),
                                                b.to_bytes(n, "little")), "little")
    while b:
        a, b = b, a % b
    return abs(a)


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
