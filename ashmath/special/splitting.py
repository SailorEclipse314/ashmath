"""Long sums of fractions by binary splitting, and constants from them.

The terms are weight(k) * p(1)...p(k) / (q(1)...q(k)). A sum over a range of k is kept as three whole numbers

    P = the product of p(k),   Q = the product of q(k),   T with   sum = T/Q,

and two neighboring ranges are put together by P = P1 P2, Q = Q1 Q2, T = T1 Q2 + P1 T2. So the big multiplications come last, and there are few of them.
"""

from ..core.arithmetic import ZERO
from ..core.functions import ln
from ..core.num import Num

__all__ = []


def _split(p, q, weight, low, high):
    """(P, Q, T) for the terms from low to high - 1."""
    if high - low == 1:
        a, b = p(low), q(low)
        return a, b, a * weight(low)
    if high - low == 2:
        a, b, c, d = p(low), q(low), p(low + 1), q(low + 1)
        return a * c, b * d, a * weight(low) * d + a * c * weight(low + 1)
    middle = (low + high) // 2
    a, b, s = _split(p, q, weight, low, middle)
    c, d, t = _split(p, q, weight, middle, high)
    return a * c, b * d, s * d + a * t


def _fraction(top, bottom, digits):
    """top/bottom as a Num, with an error below 10**-digits."""
    scaled = top * 10 ** digits
    return Num._make(((scaled // bottom, -digits), ZERO)) if bottom > 0 else _fraction(-top, -bottom, digits)


_kept = {}                     # {name: (digits, value)}, the longest version so far


def _to_digits(f):
    """f(digits) gives a constant with an error below 10**-digits. This one gives it to Num.precision, and keeps it."""
    def value():
        want = Num.precision
        if _kept.get(f.__name__, (0,))[0] < want:
            old = want
            Num.precision = want + 15
            try:
                _kept[f.__name__] = want, f(want + 10) + 0
            finally:
                Num.precision = old
        return _kept[f.__name__][1] + 0
    value.__doc__ = f.__doc__
    return value


@_to_digits
def _zeta3(digits):
    """zeta(3), by the series of Amdeberhan and Zeilberger. Each term gives 3 digits, and the signs alternate."""
    count = digits * 100 // 301 + 2
    _, bottom, top = _split(lambda k: -k ** 5 if k else 1, lambda k: 32 * (2 * k + 1) ** 5 if k else 1,
                            lambda k: 205 * k * k + 250 * k + 77, 0, count)
    return _fraction(top, 64 * bottom, digits)


@_to_digits
def _catalan(digits):
    """Catalan's constant, by a series of Ramanujan: pi*ln(2 + sqrt(3))/8 + 3/8 * (sum of 1/((2k + 1)**2 * binomial(2k, k)))."""
    count = digits * 100 // 60 + 2
    # the term k is weight 1/(2k + 1)**2, so the last factor (2k + 1) of q goes into p of the next one
    _, bottom, top = _split(lambda k: k * (2 * k - 1) if k else 1, lambda k: 2 * (2 * k + 1) ** 2 if k else 1, lambda k: 1, 0, count)
    return Num.pi() * ln(2 + Num(3).sqrt()) / 8 + 3 * _fraction(top, bottom, digits) / 8


@_to_digits
def _euler(digits):
    """Euler's constant, by Brent and McMillan: with n a power of 2 it is A/B - ln(n), where B is the sum of (n**k/k!)**2, and A the same with
    1 + 1/2 + ... + 1/k in each term. The error is below pi*exp(-4n)."""
    power = 1
    while 2 ** power * 1737 < digits * 1000 + 1000:       # exp(-4n) = 10**(-1.737 n)
        power += 1
    n = 2 ** power
    # terms after 3.6 n are smaller than exp(-4n) times the sum. There, k*(ln(k/n) - 1) is about n
    count = 4 * n + 10
    square = n * n

    def split(low, high):
        """(P, Q, T, C, D, V): sums of the terms as above, C/D = the sum of 1/k, and V/(Q D) = the sum of the terms times that of 1/k in this range."""
        if high - low == 1:
            return square, low * low, square, 1, low, square
        middle = (low + high) // 2
        p, q, t, c, d, v = split(low, middle)
        p2, q2, t2, c2, d2, v2 = split(middle, high)
        # a later term has the whole sum of 1/k of the first range besides its own
        return p * p2, q * q2, t * q2 + p * t2, c * d2 + c2 * d, d * d2, d2 * (v * q2 + c * p * t2) + d * p * v2
    _, q, t, _, d, v = split(1, count)
    return _fraction(v, d * (t + q), digits) - power * ln(Num(2))
