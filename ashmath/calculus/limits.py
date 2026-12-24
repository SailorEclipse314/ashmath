"""Limits of functions and sequences."""

from ..core.num import Num
from .series import _agree, _infinite, _levin_checked

__all__ = ["limit"]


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
    """The limit of a function or a sequence.

    Parameters
    ----------
    f : function
        A function of one variable.
    x0 : number, inf or -inf
        Where x goes.
    direction : int, optional
        1 comes from above, -1 from below, and 0 from both sides, which must agree.

    Returns
    -------
    Num
        The number that f(x) gets closer and closer to.

    Raises
    ------
    ArithmeticError
        If f doesn't settle down to one number, or does so too slowly to be sure, or if the limits from
        above and below are different.
    ValueError
        If direction isn't 1, -1 or 0.

    See Also
    --------
    nsum : Sums without end.
    derivative : The limit that gives the slope.

    Notes
    -----
    For inf, f is only looked at on whole numbers, so sequences work too.

    Examples
    --------
    >>> limit(lambda x: sin(x)/x, 0)
    Num('1')
    >>> limit(lambda n: (1 + 1/n)**n, inf)
    Num('2.7182818284590452353602874713526624977572470937')
    >>> limit(lambda x: abs(x)/x, 0, direction=1)
    Num('1')
    """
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
