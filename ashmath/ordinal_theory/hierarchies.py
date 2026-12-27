"""Hierarchies of functions with an ordinal as level."""

from .ordinals import Ordinal, _needed

__all__ = ["hardy", "slow_growing"]

_MANY = 1000


def _level(level):
    return Ordinal(level) if isinstance(level, str) else _needed(level)


def _number(n):
    """n as a LargeNumber."""
    from ..large_numbers.large_number import LargeNumber
    n = LargeNumber(n)
    if not isinstance(n.value, (int, type(None))):
        raise ValueError("n must be a whole number of 0 or more")
    return n


def _short(x):
    return x if x.value is None else x.value


def hardy(level, n):
    """The Hardy hierarchy: H_level(n).

    Parameters
    ----------
    level : int, Ordinal or str
        A whole number, or an ordinal such as ``omega**2 + 1`` or "w^2+1".
    n : int or LargeNumber
        A whole number of 0 or more.

    Returns
    -------
    int or LargeNumber
        The value, as an int if it has at most 100,000 digits.

    Raises
    ------
    ValueError
        If the level isn't an ordinal, n isn't a whole number of 0 or more, or it would take too many steps.

    See Also
    --------
    fast_growing : Grows much faster with the level.
    slow_growing : Grows much slower.

    Notes
    -----
    H_0(n) is n, and H_(a+1)(n) is H_a(n + 1). For a limit a, H_a(n) is H_b(n), where b is step n on the way to
    a (`Ordinal.step`). The level counts down while n counts up, and what n is at the end is the value.

    Below epsilon_0, H_(w^a) is the same as f_a of the fast-growing hierarchy.

    Examples
    --------
    >>> hardy(5, 3), hardy(omega, 3), hardy(omega**2, 3)
    (8, 6, 24)
    >>> hardy(omega**omega, 3) == fast_growing(omega, 3)
    True
    """
    from ..large_numbers.large_number import growing
    level, n = _level(level), _number(n)
    for _ in range(_MANY):
        if not level.terms:
            return _short(n)
        *rest, (exponent, c) = level.terms
        rest = Ordinal(tuple(rest))
        if not exponent.terms:
            n = n + c
        elif exponent.arguments:                       # H_(w^e) isn't f_e where w^e is e
            if n.value is None or n.value > 100:
                raise ValueError("n is too large for this level")
            rest = rest + (Ordinal(((exponent, c - 1),)) if c > 1 else 0) + exponent.step(n.value)
        elif n.value == 0:
            pass                                       # f_a(0) is 0 for a > 0
        elif c > _MANY:
            break
        else:
            for _ in range(c):
                n = growing(exponent, _short(n))
        level = rest
    raise ValueError("this takes too many steps")


def slow_growing(level, n):
    """The slow-growing hierarchy: g_level(n).

    Parameters
    ----------
    level : int, Ordinal or str
        A whole number, or an ordinal such as ``omega**2 + 1`` or "w^2+1".
    n : int
        A whole number of 0 or more.

    Returns
    -------
    int or LargeNumber
        The value, as an int if it has at most 100,000 digits.

    Raises
    ------
    ValueError
        If the level isn't an ordinal, or n isn't a whole number of 0 or more.

    See Also
    --------
    fast_growing, hardy : Grow much faster.
    Ordinal.from_base : The other way around.

    Notes
    -----
    g_0(n) is 0, and g_(a+1)(n) is g_a(n) + 1. For a limit a, g_a(n) is g_b(n), where b is step n on the way to
    a (`Ordinal.step`). Below epsilon_0 this only puts n in the place of each omega.

    Examples
    --------
    >>> slow_growing(omega**2 * 3 + omega + 4, 10)
    314
    >>> slow_growing("w^w^w", 3)
    7625597484987
    >>> [slow_growing("e_0", n) for n in range(4)]
    [0, 1, 2, 27]
    """
    from ..large_numbers.large_number import LargeNumber
    level, n = _level(level), _number(n)
    if n.value is None:
        raise ValueError("n is too large")

    def value(a):
        total = LargeNumber(0)
        for exponent, c in a.terms:
            if exponent.arguments:
                if n.value > 100:
                    raise ValueError("n is too large for this level")
                part = value(exponent.step(n.value))
            elif not exponent.terms:
                part = LargeNumber(1)
            elif n.value < 2:                           # 1**anything is 1, and 0**anything above 0 is 0
                part = n if value(exponent).value != 0 else LargeNumber(1)
            else:
                part = n ** value(exponent)
            total = total + part * c
        return total
    return _short(value(level))
