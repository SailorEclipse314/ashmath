"""Sums to very many digits, and digits far behind the point without those before."""

from ..core.float_functions import log2
from ..core.num import Num
from ..core.precision import _whole_number
from ..special.splitting import _fraction, _split

__all__ = ["split_sum", "bbp_digits"]

_MOST_TERMS = 5_000_000


def _log(n):
    """log2 of a whole number, which may be far too large for a float."""
    n = abs(n)
    shift = max(n.bit_length() - 60, 0)
    return log2(n >> shift) + shift


def _function(f, name):
    if callable(f) and not isinstance(f, Num):
        return lambda k: _whole_number(f(k), name)
    value = _whole_number(f, name)
    return lambda k: value


def split_sum(p, q, weight=1):
    """The sum of ``weight(k) * p(1)*p(2)*...*p(k) / (q(1)*q(2)*...*q(k))`` for k = 0, 1, 2, ..., to very many digits.

    Parameters
    ----------
    p, q : function or int
        The top and bottom of what each term is multiplied by to get the next one. They must give whole numbers for k = 1, 2, 3, ...
    weight : function or int, optional
        A whole number for each k = 0, 1, 2, ..., that isn't part of the products.

    Returns
    -------
    Num
        The sum, to Num.precision digits.

    Raises
    ------
    ValueError
        If p, q or weight gives something else than a whole number.
    ArithmeticError
        If the terms don't get smaller, or so slowly that it would take more than 5 million of them.

    See Also
    --------
    nsum : For all other sums, also those that go to their value slowly.
    bbp_digits : Digits far behind the point.

    Notes
    -----
    It puts the fractions together in pairs, then the pairs in pairs, and so on (binary splitting). So there is only one long division at the end, and
    rounding can't spoil anything. The constants zeta(3), catalan_constant() and euler_gamma() are worked out in the same way.

    Examples
    --------
    e is the sum of 1/k!, so each term is the one before divided by k:

    >>> split_sum(1, lambda k: k) == e()
    True

    The series of the brothers Chudnovsky for pi, where each term gives 14 more digits:

    >>> Num.precision = 1000
    >>> s = split_sum(lambda k: -(6*k - 5)*(2*k - 1)*(6*k - 1), lambda k: 10939058860032000*k**3, lambda k: 13591409 + 545140134*k)
    >>> abs(426880*sqrt(10005)/s - pi()) < Num("1e-997")
    True
    >>> Num.precision = 50
    """
    p, q, weight = _function(p, "p"), _function(q, "q"), _function(weight, "weight")
    digits = Num.precision + 15
    walk, places, k = _sizes(p, q, weight), digits, 0
    for _ in range(4):
        # go on until the rest of the sum is below 10**-places of the largest term, or of 1 if that is smaller
        for k, rest, largest in walk:
            if rest is None or rest < min(largest, 0) - places * 3.3219280949 - 10:
                break
        _, bottom, top = _split(lambda j: p(j) if j else 1, lambda j: q(j) if j else 1, weight, 0, k + 1)
        missing = 0
        if top:
            size = _log(top) - _log(bottom)
            if rest is None or rest < size - digits * 3.3219280949:
                return _fraction(top, bottom, digits + max(int(-size * 0.30103) + 1, 0)) + 0
            missing = max(int(-size * 0.30103), 0)
        elif rest is None:
            return Num(0)
        places = max(2 * places, digits + missing + 10)     # nearly all of it cancels, so it takes more terms
    return Num(0)


def _sizes(p, q, weight):
    """For k = 0, 1, 2, ...: (k, about log2 of all terms after k together, log2 of the largest term so far). Only where the terms are getting smaller. If
    there are no more terms, the second is None, and nothing comes after that."""
    size, k, largest, before, falling, last_rate = 0.0, 0, None, None, 0, None
    while k <= _MOST_TERMS:
        w = weight(k)
        if w:
            now = size + _log(w)
            largest = now if largest is None else max(largest, now)
            if before is not None:
                steps, value = before
                rate = (now - value) / (k - steps)
                falling = falling + 1 if rate < -1e-5 else 0
                if falling >= 3:
                    yield k, now - log2(2 ** -rate - 1), largest
                if k >= 1024 and not k & k - 1:             # is there any hope?
                    if last_rate is not None and rate > last_rate - 1e-9 and rate * (_MOST_TERMS - k) > -Num.precision * 3.4 - now + min(largest, 0):
                        break
                    last_rate = rate
            before = k, now
        a, b = p(k + 1), q(k + 1)
        if not b:
            raise ZeroDivisionError(f"q({k + 1}) is 0")
        if not a:
            yield k, None, largest or 0
            return
        size += _log(a) - _log(b)
        k += 1
    raise ArithmeticError("the terms of this sum don't get small quickly enough. Try nsum")


# ---------------------------------------------------------------------------
# Digits far behind the point. With 16**start in front, the terms of such a sum are whole numbers plus fractions, and powers modulo the bottom
# give the fractions without the rest (Bailey, Borwein and Plouffe, 1995).
#
# (bits, period, power, numbers, below): the sum over k of 2**(-bits*k) times the sum of numbers[j]/(period*k + j + 1)**power, divided by below
# ---------------------------------------------------------------------------

_FORMULAS = {
    "pi": (4, 8, 1, (4, 0, 0, -2, -1, -1, 0, 0), 1),
    "ln2": (1, 1, 1, (1,), 2),
    "pi**2": (6, 6, 2, (144, -216, -72, -54, 9, 0), 8),
}


def bbp_digits(start, count=10, constant="pi"):
    """Digits of pi in base 16 from any place on, without working out those before.

    Parameters
    ----------
    start : int
        How many digits after the point to skip.
    count : int, optional
        How many digits you want.
    constant : {"pi", "ln2", "pi**2"}, optional
        The number: pi, ln(2) or pi squared.

    Returns
    -------
    str
        The digits, from 0 to 9 and a to f.

    Raises
    ------
    ValueError
        If start is negative, count is less than 1, or the constant isn't one of these.

    See Also
    --------
    split_sum : All digits, in base 10.
    integer_relation : How this formula for pi was found in 1995.
    Base : Numbers in other bases.

    Notes
    -----
    It uses little memory, and the time grows a bit faster than start. The error is known, so the digits are sure to be right.

    Examples
    --------
    pi is 3.243f6a88... in base 16:

    >>> bbp_digits(0, 20)
    '243f6a8885a308d31319'
    >>> bbp_digits(10000, 12)
    '8ac8fcfb8016'
    """
    start, count = _whole_number(start, "start"), _whole_number(count, "count")
    if start < 0 or count < 1:
        raise ValueError("start must be 0 or more, and count 1 or more")
    if constant not in _FORMULAS:
        raise ValueError("the constant must be one of " + ", ".join(_FORMULAS))
    bits, period, power, numbers, below = _FORMULAS[constant]
    places = 4 * start                                      # the fraction of 2**places * constant is wanted
    extra = 40
    while True:
        width = 4 * count + (places + 100).bit_length() * 2 + extra
        total, error, k = 0, 0, 0
        divide = below.bit_length() - 1                     # below is a power of 2
        while places - divide - bits * k > -width - 8:
            up = places - divide - bits * k
            for j, a in enumerate(numbers):
                if a:
                    d = (period * k + j + 1) ** power
                    if up >= 0:
                        total += (a * pow(2, up, d) % d << width) // d
                    else:
                        total += (a << width >> -up) // d
                    error += 2
            k += 1
        error += sum(map(abs, numbers))                     # the terms that are left out
        total &= (1 << width) - 1
        low, high = total - error, total + error
        cut = width - 4 * count
        if low >= 0 and low >> cut == high >> cut:
            return format(total >> cut, "x").zfill(count)
        extra *= 2                                          # it was too close to the next digit
