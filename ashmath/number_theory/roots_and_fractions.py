"""Whole-number roots, continued fractions, best approximations and Pell's equation."""

from ..core.arithmetic import _top
from ..core.integers import _digits, _gcd, _isqrt
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import _is_function
from .primes import factorint

__all__ = ["integer_root", "continued_fraction", "convergents", "periodic_continued_fraction",
           "from_continued_fraction", "best_approximation", "best_approximations", "pell"]


def integer_root(n, k=2):
    """The largest whole number r with r**k <= n: the k-th root rounded down,
    exactly. k is 2 if you leave it out.

        integer_root(17)           # 4
        integer_root(10**60, 3)    # 10**20
    """
    n, k = _whole_number(n, "integer_root"), _whole_number(k, "integer_root")
    if k < 1:
        raise ValueError("integer_root needs k >= 1")
    if n < 0:
        if k % 2 == 0:
            raise ValueError("a negative number has no real root of an even order")
        r = integer_root(-n, k)
        return -r if r ** k == -n else -r - 1
    if n < 2 or k == 1:
        return n
    if k >= n.bit_length():
        return 1
    x = 1 << -(-n.bit_length() // k)                # more than the root
    while True:                                     # Newton's method, going down
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            return x
        x = y


def _expand(p, q):
    """The continued fraction of p/q."""
    out = []
    while q:
        a, rest = divmod(p, q)
        out.append(a)
        p, q = q, rest
    return out


def _simplest_between(low, high):
    """(terms, sure): the continued fraction of the fraction with the smallest
    denominator from low to high, both (p, q), and how many of the terms every
    number between them shares."""
    (p, q), (r, s) = low, high
    out = []
    while True:
        a, b = p // q, r // s
        if a * q == p:                              # low is a whole number
            return out + [a], len(out)
        if a < b:
            return out + [a + 1], len(out)
        out.append(a)
        p, q, r, s = s, r - a * s, q, p - a * q     # 1/(x - a) turns them around


def _ends(x, what):
    """(low, high): two fractions (p, q) that a real number is between. They are the
    same if it's known exactly, or as good as exactly."""
    if isinstance(x, (list, tuple)):
        if len(x) != 2:
            raise ValueError("a fraction needs two whole numbers, like (1, 3)")
        p, q = [_whole_number(n, "a fraction") for n in x]
        if not q:
            raise ZeroDivisionError("division by zero")
        return ((p, q) if q > 0 else (-p, -q),) * 2
    x = Num(x)
    if not x.is_real():
        raise ValueError(f"{what} needs a real number")
    m, e = x._re
    if e >= 0 or _digits(m) < Num.precision - 5:    # short, so not a rounded number
        return ((m * 10 ** max(e, 0), 10 ** max(-e, 0)),) * 2
    # The true number is anywhere within 2 of the last digit. If there's a fraction
    # there that is far simpler than chance would give, it must be that.
    last = _top(x._re) + 1 - Num.precision          # the place of the last digit
    unit = min(e, last)
    m, slack = m * 10 ** (e - unit), 2 * 10 ** (last - unit)
    scale = 10 ** -unit
    low, high = (m - slack, scale), (m + slack, scale)
    p, q = convergents(_simplest_between(low, high)[0])[-1]
    if q * q * 2 * slack * 10 ** 10 < scale:
        return (p, q), (p, q)
    return low, high


def continued_fraction(x, terms=None):
    """The continued fraction of a real number, as the list of whole numbers
    [a, b, c, ...] in a + 1/(b + 1/(c + ...)).

        continued_fraction(sqrt(2), 5)     # [1, 2, 2, 2, 2]
        continued_fraction(Num(1)/3)       # [0, 3]
        continued_fraction((415, 93))      # [4, 2, 6, 7], for the fraction 415/93
        continued_fraction(tan)            # x/(1 - x**2/(3 - x**2/(5 - ...)))

    terms is how many you want at most; a fraction may have fewer. Without it
    you get all that are certain. A number like sqrt(2) is only known to
    Num.precision digits, so for more terms raise that first, or use
    periodic_continued_fraction, which gives them all.

    A function, or a PowerSeries, gives a FunctionFraction. help(FunctionFraction)
    says what you can do with it.
    """
    from ..calculus.power_series import PowerSeries
    if _is_function(x) or isinstance(x, PowerSeries):
        from ..calculus.function_fractions import FunctionFraction
        if terms is not None:
            raise TypeError("for a function, use continued_fraction(f).terms(n)")
        return FunctionFraction(x)
    if terms is not None:
        terms = _whole_number(terms, "terms")
        if terms < 1:
            raise ValueError("terms must be 1 or more")
    low, high = _ends(x, "continued_fraction")
    if low == high:
        return _expand(*low)[:terms]
    found, sure = _simplest_between(low, high)
    if terms is not None and terms > sure:
        raise ValueError(f"only {sure} terms are certain with {Num.precision} digits. "
                         "Raise Num.precision, then work out the number again")
    return found[:sure if terms is None else terms]


def convergents(terms):
    """The fractions you get by stopping a continued fraction after each term,
    as pairs (numerator, denominator). Each is the best approximation with a
    denominator of that size or less.

        convergents([3, 7, 15, 1])                      # [(3, 1), (22, 7), (333, 106), (355, 113)]
        convergents(continued_fraction(pi()))[3]        # (355, 113)
    """
    out = []
    p, q, before_p, before_q = 1, 0, 0, 1
    for a in terms:
        a = _whole_number(a, "convergents")
        p, q, before_p, before_q = a * p + before_p, a * q + before_q, p, q
        out.append((p, q))
    return out


# ---------------------------------------------------------------------------
# Continued fractions that repeat: exactly those of the numbers (p + sqrt(d))/q
# ---------------------------------------------------------------------------

def _not_a_square(d, what):
    d = _whole_number(d, what)
    if d < 1 or _isqrt(d) ** 2 == d:
        raise ValueError(f"{what} needs a positive d that isn't a square, not {d}")
    return d


def _steps(d, p, q):
    """(p, q, a) for each term a of the continued fraction of (p + sqrt(d))/q. q must
    divide d - p**2, and then it stays that way."""
    root = _isqrt(d)
    while True:
        a = (p + root + (q < 0)) // q
        yield p, q, a
        p = a * q - p
        q = (d - p * p) // q


def periodic_continued_fraction(d, p=0, q=1):
    """The whole continued fraction of sqrt(d), or of (p + sqrt(d))/q, as
    (start, repeat): the terms before it repeats, and those that repeat forever.

        periodic_continued_fraction(7)          # ([2], [1, 1, 1, 4]): 2, 1, 1, 1, 4, 1, 1, 1, 4, ...
        periodic_continued_fraction(5, 1, 2)    # ([], [1]), the golden ratio

    from_continued_fraction goes back.
    """
    d = _not_a_square(d, "periodic_continued_fraction")
    p, q = _whole_number(p, "p"), _whole_number(q, "q")
    if not q:
        raise ZeroDivisionError("division by zero")
    if (d - p * p) % q:
        d, p, q = d * q * q, p * abs(q), q * abs(q)
    terms, seen = [], {}
    for p, q, a in _steps(d, p, q):
        if (p, q) in seen:
            k = seen[p, q]
            return terms[:k], terms[k:]
        seen[p, q] = len(terms)
        terms.append(a)


def from_continued_fraction(start, repeat=(), exact=False):
    """The number with this continued fraction: the terms in start, and then those in
    repeat over and over.

        from_continued_fraction([3, 7, 15, 1])                  # 355/113 = 3.14159...
        from_continued_fraction([1], [2])                       # sqrt(2)
        from_continued_fraction([3, 7, 15, 1], exact=True)      # (355, 113), meaning 355/113
        from_continued_fraction([0], [3, 1], exact=True)        # (21, -3, 6), meaning (-3 + sqrt(21))/6

    With exact=True you get whole numbers: (p, q) for p/q, or (d, p, q) for
    (p + sqrt(d))/q if there is a part that repeats.
    """
    start = [_whole_number(a, "a term") for a in start]
    repeat = [_whole_number(a, "a term") for a in repeat]
    if not start and not repeat:
        raise ValueError("a continued fraction needs at least one term")
    if any(a < 1 for a in start[1:] + repeat):
        raise ValueError("every term after the first must be 1 or more")
    (a, b), (c, e) = _last_two(start)
    if not repeat:
        return (a, b) if exact else Num(a) / b
    # The part y that repeats is (A*y + B)/(C*y + D), a quadratic equation.
    (A, C), (B, D) = _last_two(repeat)
    p, q, d = A - D, 2 * C, (A - D) ** 2 + 4 * B * C
    # The number is (a*y + c)/(b*y + e) = (top + a*sqrt(d))/(below + b*sqrt(d)).
    top, below = a * p + c * q, b * p + e * q
    p, q, times = top * below - a * b * d, below * below - b * b * d, a * below - b * top
    if times < 0:
        p, q, times = -p, -q, -times
    g = _gcd(_gcd(p, q), times)
    p, q, d = p // g, q // g, d * (times // g) ** 2
    for prime in factorint(_gcd(p, q)):
        while p % prime == q % prime == d % prime ** 2 == 0:
            p, q, d = p // prime, q // prime, d // prime ** 2
    if exact:
        return d, p, q
    old = Num.precision
    Num.precision = old + _digits(d) + _digits(p) + 5        # p and sqrt(d) can nearly cancel
    try:
        value = (p + Num(d).sqrt()) / q
    finally:
        Num.precision = old
    return value + 0


def _last_two(terms):
    """The last convergent of a continued fraction and the one before it."""
    if len(terms) > 200:                    # numbers of the same size multiply faster
        half = len(terms) // 2
        ((a, b), (c, e)), ((p, q), (r, s)) = _last_two(terms[:half]), _last_two(terms[half:])
        return (a * p + c * q, b * p + e * q), (a * r + c * s, b * r + e * s)
    now, before = (1, 0), (0, 1)
    for a in terms:
        now, before = (a * now[0] + before[0], a * now[1] + before[1]), now
    return now, before


# ---------------------------------------------------------------------------
# Best approximations
# ---------------------------------------------------------------------------

def _closer(a, b, x):
    """Is the fraction a closer to x than b?"""
    (p, q), (r, s), (m, n) = a, b, x
    return abs(p * n - m * q) * s < abs(r * n - m * s) * q


def _closest(x, most):
    """The closest fraction to the fraction x with a denominator of at most `most`."""
    (n, d), now, before = x, (1, 0), (0, 1)
    while d:
        a, rest = divmod(n, d)
        if a * now[1] + before[1] > most:
            k = (most - before[1]) // now[1]
            between = k * now[0] + before[0], k * now[1] + before[1]
            return between if _closer(between, now, x) else now
        now, before = (a * now[0] + before[0], a * now[1] + before[1]), now
        n, d = d, rest
    return now


def _all_closest(x, most):
    """Every fraction that is closer to x than all with a smaller or the same denominator."""
    (n, d), now, before = x, (1, 0), (0, 1)
    out = []
    while d:
        a, rest = divmod(n, d)
        last = a if not now[1] else min(a, (most - before[1]) // now[1])
        first = a if not now[1] else max(a // 2, 1)              # those below a/2 are no closer
        if last - first > 10 ** 6:
            raise ValueError(f"there are more than {last - first}, too many to list")
        for k in range(first, last + 1):
            new = k * now[0] + before[0], k * now[1] + before[1]
            if not out or _closer(new, out[-1], x):
                if out and out[-1][1] == new[1]:
                    out.pop()
                out.append(new)
        if last < a:
            break
        now, before = (a * now[0] + before[0], a * now[1] + before[1]), now
        n, d = d, rest
    return out


def _approximate(x, most, find, what):
    most = _whole_number(most, "the largest denominator")
    if most < 1:
        raise ValueError("the largest denominator must be 1 or more")
    low, high = _ends(x, what)
    found = find(low, most)
    if low != high and find(high, most) != found:
        raise ValueError(f"{Num.precision} digits aren't enough to be certain. "
                         "Raise Num.precision, then work out the number again")
    return found


def best_approximation(x, max_denominator):
    """The fraction closest to a real number whose denominator is max_denominator or
    less, as a pair (numerator, denominator).

        best_approximation(pi(), 100)        # (311, 99)
        best_approximation(pi(), 1000)       # (355, 113)
        best_approximation((415, 93), 10)    # (40, 9), for the fraction 415/93
    """
    return _approximate(x, max_denominator, _closest, "best_approximation")


def best_approximations(x, max_denominator):
    """All the fractions that are closer to a real number than every other one with a
    denominator of the same size or less, up to max_denominator.

        best_approximations(pi(), 60)     # [(3, 1), (13, 4), (16, 5), (19, 6), (22, 7), (179, 57)]

    The convergents are among them (but for the first at times), and so are some fractions
    between two convergents.
    """
    return _approximate(x, max_denominator, _all_closest, "best_approximations")


# ---------------------------------------------------------------------------
# Pell's equation
# ---------------------------------------------------------------------------

def _square_roots(a, m):
    """Every z from 0 to m - 1 with z**2 = a modulo m."""
    from ..abstract_algebra.modular import sqrt_mod
    out, size = [0], 1
    for p, e in factorint(m).items():
        try:
            r = sqrt_mod(a, p)
        except ValueError:
            return []
        roots, power = {r, -r % p}, p
        for _ in range(e - 1):
            power *= p
            if p > 2 and a % p:                          # each root goes on in one way
                roots = {(r - (r * r - a) * pow(2 * r, power // p * (p - 1) - 1, power)) % power
                         for r in roots}
            else:
                roots = {z for r in roots for z in range(r, power, power // p)
                         if (z * z - a) % power == 0}
        back = pow(size, power // p * (p - 1) - 1, power)
        out = [z + size * ((r - z) * back % power) for z in out for r in roots]
        size *= power
    return out


def _with_norm(d, z, m):
    """(x, y, x**2 - d*y**2) from the continued fraction of (z + sqrt(d))/m, where that is
    m or -m, or None. m must divide z**2 - d."""
    terms, seen = [], set()
    for k, (p, q, a) in enumerate(_steps(d, z, m)):
        if k and abs(q) == 1:
            (x, y), _ = _last_two(terms)
            x = m * x - z * y
            return x, y, x * x - d * y * y
        if (p, q) in seen:
            return None
        seen.add((p, q))
        terms.append(a)


def pell(d, n=1, count=None):
    """Solves x**2 - d*y**2 = n in positive whole numbers, with d not a square. Gives the
    smallest solution (x, y), or None if there is none. With count you get a list of
    that many, smallest first (an empty one if there are none).

        pell(61)                 # (1766319049, 226153980)
        pell(2, count=3)         # [(3, 2), (17, 12), (99, 70)]
        pell(7, -3)              # (2, 1), as 2**2 - 7*1**2 = -3
        pell(3, -1)              # None
    """
    d, n = _not_a_square(d, "pell"), _whole_number(n, "n")
    if not n:
        raise ValueError("x**2 - d*y**2 is only 0 for x = y = 0, as d isn't a square")
    wanted = 1 if count is None else _whole_number(count, "count")
    if wanted < 0:
        raise ValueError("count must be 0 or more")

    def times(a, b):
        return a[0] * b[0] + d * a[1] * b[1], a[0] * b[1] + a[1] * b[0]

    # A solution for 1 turns every solution into others. The rest is to find one
    # of each kind, for n without some square f**2 (Lagrange, Matthews and Mollin).
    x, y, norm = _with_norm(d, 0, 1)
    minus = (x, y) if norm == -1 else None
    unit = times(minus, minus) if minus else (x, y)
    back = unit[0], -unit[1]
    kinds, squares = [], [1]
    for p, e in factorint(abs(n)).items():
        squares = [f * p ** k for f in squares for k in range(e // 2 + 1)]
    for f in squares:
        m = n // f ** 2
        for z in _square_roots(d % abs(m), abs(m)):
            found = _with_norm(d, z, abs(m))
            if found is None:
                continue
            x, y, norm = found
            if norm != m:
                if minus is None:
                    continue
                x, y = times((x, y), minus)
            kinds.append((f * x, f * y))
    found = set()
    for s in kinds:
        while s[0] * s[1] < 0:
            s = times(s, unit)
        s = abs(s[0]), abs(s[1])
        while True:                                      # down to the smallest of its kind
            less = times(s, back)
            if min(less) < 0:
                break
            s = less
        for _ in range(wanted + 1):                      # 1 more, as x or y can be 0 in the first
            if min(s) > 0:
                found.add(s)
            s = times(s, unit)
    found = sorted(found)[:wanted]
    return found if count is not None else found[0] if found else None
