"""The Mittag-Leffler function."""

from ..core.num import I, Num
from ..core.functions import arg, exp, ln
from ..core.precision import (
    _fraction_near, _log10_size, _real_part_if, _special_guard, _whole_number, _whole_order)
from .gamma_family import _rgamma, _sinpi, gamma

__all__ = ["mittag_leffler"]


# ---------------------------------------------------------------------------
# E_{a,b}(z) is the sum of z**k / gamma(a k + b). With r = |z|**(1/a), its terms grow until
# a k is about r, up to about e**r. For larger r there is another expansion:
#
#     E_{a,b}(z) = 1/a * sum of w**(1-b) * e**w  -  sum of z**-k / gamma(b - a k), k = 1, 2, ...
#
# where w runs over the roots z**(1/a) whose angle is at most pi. The second sum doesn't
# converge, but its terms shrink to about e**-r. So once e**-r is below the precision, that is
# enough, and until then the first series is still short.
#
# The function with c is the sum of c (c+1) ... (c+k-1)/k! * z**k / gamma(a k + b). For large r
# it follows from that with c - 1:
#     a c E(b, c + 1) = E(b - 1, c) + (1 - b + a c) E(b, c)
# ---------------------------------------------------------------------------

def _inverse_gammas(a, b):
    """1/gamma(a k + b) for k = 0, 1, 2, ..."""
    near = _fraction_near(a, Num.precision)
    p, q = near if near else (0, 0)
    if not near or p > 60 or q > 60 or a != Num(p) / q:
        k = 0
        while True:
            yield _rgamma(a * k + b)
            k += 1
    last, k = [], 0                         # gamma(x + p) = x (x + 1) ... (x + p - 1) gamma(x)
    while True:
        x = b + Num(p * k) / q
        if k >= q and last[k % q]:
            value = last[k % q]
            for j in range(1, p + 1):
                value = value / (x - j)
        else:
            value = _rgamma(x)
        if k < q:
            last.append(value)
        else:
            last[k % q] = value
        yield value
        k += 1


def _series(z, a, b, c):
    """(the sum of the power series, the size of its biggest term)."""
    total, power, biggest = Num(0), Num(1), Num(0)
    tiny = Num(10) ** -(Num.precision + 2)
    size, past = abs(z), 0
    for k, g in enumerate(_inverse_gammas(a, b)):
        term = power * g
        total += term
        biggest = max(biggest, abs(term))
        # from here on, the terms only shrink, and gamma(a k + b) grows
        if abs(term) <= tiny * abs(total) and (not size or a * k + b.real > 2):
            past += 1
            if past > 2 and size * (k + c) < (k + 1) * (abs(a * k + b)) ** a:
                return total, biggest
        else:
            past = 0
        if k > 200000:
            raise ArithmeticError("the series of mittag_leffler takes too long here")
        power = power * z * (c + k) / (k + 1) if c > 1 else power * z


def _expansion(z, a, b, r):
    """(the expansion for large r, the size of its biggest term), or None if it isn't good enough."""
    parts = []
    turn, pi = arg(z), Num.pi()
    close = Num(10) ** -(Num.precision - 5)
    m = 0
    while True:                              # the angles turn + 2 pi m, from the middle out
        found = False
        for n in ({m, -m} if a != 1 else {0}):
            angle = turn + 2 * pi * n
            gap = a * pi - abs(angle)
            if a == 1 or gap >= -close:
                found = True
                w = r * exp(I * angle / a)
                # an angle of exactly pi is there twice, once from each side
                share = Num(1) / 2 if a != 1 and abs(gap) <= close else 1
                parts.append(share * exp(w + (1 - b) * (ln(r) + I * angle / a)) / a)
        if a == 1 or not found and m:
            break
        m += 1
    total = sum(parts, Num(0))
    biggest = max([abs(p) for p in parts] + [Num(0)])
    tiny = Num(10) ** -(Num.precision + 2)
    ends = _whole_order(a) and _whole_order(b)   # then 1/gamma(b - a k) is 0 from some k on
    k, power, before = 1, 1 / z, None
    while not ends or b - a * k > 0:
        x = 1 - b + a * k
        if x.real < 1:
            term, bound = -power * _rgamma(1 - x), None
        else:                                    # sin can be 0 by chance, so look at the rest
            bound = power * gamma(x) / pi
            term, bound = -bound * _sinpi(1 - x), abs(bound)
        total += term
        biggest = max(biggest, abs(term))
        if bound is not None:
            if bound <= tiny * abs(total):
                break
            if before is not None and bound > before:
                return None
            before = bound
        k += 1
        power /= z
    return total, biggest


def _value(z, a, b, c, r):
    """(the function, the size of the biggest number on the way)."""
    if r > (Num.precision + 5) * Num("2.31") + 5:
        if c == 1:
            found = _expansion(z, a, b, r)
        else:
            one, two = _value(z, a, b - 1, c - 1, r), _value(z, a, b, c - 1, r)
            front = 1 - b + a * (c - 1)
            found = ((one[0] + front * two[0]) / (a * (c - 1)), max(one[1], abs(front) * two[1]))
        if found is not None:
            return found
    return _series(z, a, b, c)


@_special_guard
def mittag_leffler(z, a, b=1, c=1):
    """The Mittag-Leffler function E_{a,b}(z), which is for fractional calculus what exp is for calculus.

    Parameters
    ----------
    z : number
        A real or complex number.
    a : number
        The first parameter, a real number above 0.
    b : number, optional
        The second parameter. It can be complex.
    c : int, optional
        The third parameter, for Prabhakar's function: a whole number of 1 or more.

    Returns
    -------
    Num
        The sum of ``z**k / gamma(a*k + b)`` for k = 0, 1, 2, ... With c, term k is also multiplied by
        ``c (c + 1) ... (c + k - 1) / k!``.

    Raises
    ------
    ValueError
        If a isn't a real number above 0, or c isn't a whole number of 1 or more.
    ArithmeticError
        If the series takes too long, which can happen for a very small a.

    See Also
    --------
    solve_fde : Fractional differential equations, whose solutions are often made of it.
    fractional_derivative : Derivatives of an order that isn't whole.
    exp, erfc, cosh : Special cases.

    Notes
    -----
    With a = 1 it is exp(z), with a = 2 it is cosh(sqrt(z)), and with a = 1/2 it is
    ``exp(z**2) * erfc(-z)``. The derivative of order a of ``mittag_leffler(k*t**a, a)``, in the sense of
    Caputo, is k times the function itself.

    For z = -t**a with a below 1 it falls quickly at first, but in the end only like a power of t.

    Formulas know this function, as long as only z depends on the variable.

    Examples
    --------
    e*erfc(1):

    >>> mittag_leffler(-1, 0.5)
    Num('0.42758357615580700441075034449051518082015950316425')
    >>> mittag_leffler(3, 1, 2)
    Num('6.3618456410625559136428432181939059656626359461847')
    >>> derivative(lambda x: mittag_leffler(x, 0.5))
    lambda x: mittag_leffler(x, 0.5, 1.5, 2)
    """
    z, a, b = Num(z), Num(a), Num(b)
    c = _whole_number(c, "c")
    if not a.is_real() or a <= 0:
        raise ValueError(f"mittag_leffler needs a real number above 0 for a, not {a}")
    if c < 1:
        raise ValueError("c must be 1 or more")
    if not z:
        return _rgamma(b)
    real = z.is_real() and b.is_real()
    old, added = Num.precision, 0
    try:
        for _ in range(8):
            size = abs(z)
            r = exp(ln(size) / a)
            if r > 10:                           # exp(r) loses the digits before r's point
                Num.precision = old + added + _log10_size(r) + 3
                r = exp(ln(abs(z)) / a)
            total, biggest = _value(z, a, b, c, r)
            if not total and not biggest:
                return total
            lost = _log10_size(biggest) - _log10_size(total) if total else 2 * added + old
            if lost <= added + 3:
                return _real_part_if(real, total)
            if not total and added > 4 * old:
                return total
            added = lost + 10
            Num.precision = old + added
        return _real_part_if(real, total)
    finally:
        Num.precision = old
