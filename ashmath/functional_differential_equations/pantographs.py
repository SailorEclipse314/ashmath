"""The pantograph equation."""

from ..core.num import Num
from ..core.precision import _round_to

__all__ = ["pantograph"]


def pantograph(a, b, q, t):
    """The function with y'(t) = a*y(t) + b*y(q*t) and y(0) = 1.

    Parameters
    ----------
    a, b : number
        The numbers in the equation. They can be complex.
    q : number
        Where the equation looks, from -1 to 1.
    t : number
        Where you want the value.

    Returns
    -------
    Num
        The value, with all digits.

    Raises
    ------
    ValueError
        If q isn't from -1 to 1. With a larger q the equation looks ahead.
    ArithmeticError
        If t is too large for the series.

    See Also
    --------
    solve_functional : Other equations of this kind.
    q_pochhammer : Products like those in the series.

    Notes
    -----
    It is the sum of (a + b)*(a + b*q)*...*(a + b*q**(n - 1))*t**n/n!. The name comes from the arm that takes current from the wire above a train. The equation came up
    when its motion was worked out.

    Examples
    --------
    >>> pantograph(1, 0, "0.5", 1)                  # this is exp(1)
    2.7182818284590452353602874713526624977572470937
    >>> pantograph(0, -1, "0.5", 2)
    -0.15650771607957349212707877109708935374338943000176
    """
    a, b, q, t = Num(a), Num(b), Num(q), Num(t)
    if not q.is_real() or abs(q) > 1:
        raise ValueError("q must be from -1 to 1")
    old, extra = Num.precision, 10
    try:
        while True:
            Num.precision = old + extra
            total = term = largest = Num(1)
            power, n = Num(1), 0
            while True:
                n += 1
                term = term * (a + b * power) * t / n
                power = power * q
                total += term
                largest = max(largest, abs(term))
                if abs(term) <= largest * Num(10) ** -(old + extra) and n > 2 * abs((a + b * power) * t):
                    break
                if n > 100000:
                    raise ArithmeticError("t is too large for the series")
            lost = largest * Num(10) ** -(old + extra - 3)
            if abs(total) * Num(10) ** -old >= lost or extra > 40 * old:
                break
            extra = extra * 2 + 20
    finally:
        Num.precision = old
    return _round_to(total, max(abs(total), lost), old)
