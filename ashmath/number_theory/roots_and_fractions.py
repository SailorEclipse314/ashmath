"""Whole-number roots, and continued fractions."""

from ..core.arithmetic import _top
from ..core.integers import _digits
from ..core.num import Num
from ..core.precision import _whole_number

__all__ = ["integer_root", "continued_fraction", "convergents"]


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


def continued_fraction(x, terms=None):
    """The continued fraction of a real number, as the list of whole numbers
    [a, b, c, ...] in a + 1/(b + 1/(c + ...)).

        continued_fraction(sqrt(2), 5)     # [1, 2, 2, 2, 2]
        continued_fraction(Num(1)/3)       # [0, 3]
        continued_fraction((415, 93))      # [4, 2, 6, 7], for the fraction 415/93

    terms is how many you want at most; a fraction may have fewer. Without it
    you get all that are certain. A number like sqrt(2) is only known to
    Num.precision digits, so for more terms raise that first.
    """
    if terms is not None:
        terms = _whole_number(terms, "terms")
        if terms < 1:
            raise ValueError("terms must be 1 or more")
    if isinstance(x, (list, tuple)):
        p, q = [_whole_number(n, "a fraction") for n in x]
        if not q:
            raise ZeroDivisionError("division by zero")
        return _expand(p, q)[:terms] if q > 0 else _expand(-p, -q)[:terms]
    x = Num(x)
    if not x.is_real():
        raise ValueError("continued_fraction needs a real number")
    m, e = x._re
    if e >= 0 or _digits(m) < Num.precision - 5:    # short, so not a rounded number
        return _expand(m * 10 ** max(e, 0), 10 ** max(-e, 0))[:terms]
    # The true number is anywhere within 2 of the last digit. If there's a fraction
    # there that is far simpler than chance would give, it must be that.
    last = _top(x._re) + 1 - Num.precision          # the place of the last digit
    unit = min(e, last)
    m, slack = m * 10 ** (e - unit), 2 * 10 ** (last - unit)
    scale = 10 ** -unit
    found, sure = _simplest_between((m - slack, scale), (m + slack, scale))
    q = convergents(found)[-1][1]
    if q * q * 2 * slack * 10 ** 10 < scale:
        return found[:terms]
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
