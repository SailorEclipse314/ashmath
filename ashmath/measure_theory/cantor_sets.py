"""Cantor sets, the devil's staircase, and the dimension of sets that are made of small copies of themselves."""

from ..calculus.roots import find_root
from ..calculus.series import nprod
from ..core.functions import ln
from ..core.num import Num
from ..topology.real_sets import RealSet
from .integrating import _real

__all__ = ["CantorSet", "cantor_function", "similarity_dimension"]


class CantorSet:
    """What is left of [0, 1] if you take out the middle of each interval again and again.

    Parameters
    ----------
    removed : number, str or function, optional
        How much of each interval goes, between 0 and 1. 1/3 gives Cantor's own set. A function removed(n) can give another
        part for each step n = 1, 2, 3 and so on. If those get small fast, the set has a length above 0.

    Raises
    ------
    ValueError
        If a part isn't between 0 and 1.

    See Also
    --------
    cantor_measure : A measure on Cantor's own set.
    cantor_function : The devil's staircase.
    similarity_dimension : For other sets like it.
    Plot.copies : Draws fractals.

    Notes
    -----
    All of these sets are closed, have no interval in them, and have as many points as the real line. ``x in C`` follows x
    for as many steps as there are digits.

    Examples
    --------
    >>> C = CantorSet()
    >>> C.step(2)
    RealSet('[0, 0.11111111111111111111111111111111111111111111111111]', '[0.22222222222222222222222222222222222222222222222222, 0.33333333333333333333333333333333333333333333333333]', '[0.66666666666666666666666666666666666666666666666667, 0.77777777777777777777777777777777777777777777777778]', '[0.88888888888888888888888888888888888888888888888889, 1]')
    >>> "1/4" in C, 0.5 in C
    (True, False)
    >>> C.measure(), C.dimension()
    (Num('0'), Num('0.63092975357145743709952711434276085429958564013189'))

    One of the fat ones, after Smith, Volterra and Cantor. It has no interval in it, and still a length:

    >>> fat = CantorSet(lambda n: Num(2)/(2**n + 2)/2)
    >>> fat.measure()
    Num('0.5')
    """

    def __init__(self, removed="1/3"):
        self._removed = removed if callable(removed) else None
        old = Num.precision
        Num.precision = old + 20
        try:
            self._part = None if callable(removed) else _real(removed, "the part that goes")
        finally:
            Num.precision = old
        if any(not 0 < self._cut(n) < 1 for n in range(1, 20)):
            raise ValueError("the part that goes must be between 0 and 1")

    def _cut(self, n):
        return _real(self._removed(n), "the part that goes") if self._removed else self._part

    def __repr__(self):
        return f"<Cantor set: {'a part that changes' if self._removed else f'{self._part + 0}'} of each interval goes>"

    def step(self, n):
        """What is left after n steps, a RealSet of 2**n closed intervals."""
        if not isinstance(n, int) or not 0 <= n <= 14:
            raise ValueError("n must be a whole number from 0 to 14")
        old = Num.precision
        Num.precision = old + 20
        try:
            pieces = [(Num(0), Num(1))]
            for k in range(1, n + 1):
                keep = (1 - self._cut(k)) / 2
                pieces = [p for a, b in pieces for p in ((a, a + (b - a) * keep), (b - (b - a) * keep, b))]
        finally:
            Num.precision = old
        return RealSet(*[RealSet.interval(a + 0, b + 0, "[]") for a, b in pieces])

    def __contains__(self, x):
        old = Num.precision
        Num.precision = old + 20
        try:
            x = _real(x, "x")
            if not 0 <= x <= 1:
                return False
            size, room = Num(1), Num(10) ** -old            # x is only known this well
            for n in range(1, 4 * old):
                keep = (1 - self._cut(n)) / 2
                x = min(x, 1 - x)                          # the two halves are mirror images
                if x > keep + room / size:
                    return False
                x, size = min(x / keep, Num(1)), size * keep
                if size < room:
                    return True
            return True
        finally:
            Num.precision = old

    def measure(self):
        """Its length: the product of all parts that stay."""
        if not self._removed:
            return Num(0)
        try:
            value = nprod(lambda n: 1 - self._cut(n), 1)
        except ArithmeticError:                           # the product goes to 0
            return Num(0)
        return Num(0) if abs(value) < Num(10) ** (5 - Num.precision) else value

    def dimension(self):
        """Its Hausdorff dimension, if the part that goes is always the same."""
        if self._removed:
            raise ValueError("this only works if the part that goes is always the same")
        return similarity_dimension([(1 - self._part) / 2] * 2)


def cantor_function(x):
    """Cantor's function, the devil's staircase: it goes from 0 to 1 without a jump, but its slope is 0 almost everywhere.

    Parameters
    ----------
    x : number
        A real number.

    Returns
    -------
    Num
        The part of Cantor's measure up to x.

    See Also
    --------
    cantor_measure : The measure with this cdf.
    CantorSet : All places where it goes up.

    Examples
    --------
    >>> cantor_function(0.5), cantor_function("1/4"), cantor_function(1)
    (Num('0.5'), Num('0.33333333333333333333333333333333333333333333333333'), Num('1'))
    """
    old = Num.precision
    Num.precision = old + 20
    try:
        x = _real(x, "x")
        if x <= 0 or x >= 1:
            return Num(int(x >= 1))
        total, part = Num(0), Num(1) / 2
        while part > Num(10) ** -(old + 15):
            x *= 3
            if x >= 1:
                total += part
                if x <= 2:
                    break
                x -= 2
            part /= 2
    finally:
        Num.precision = old
    return total + 0


def similarity_dimension(ratios):
    """The dimension of a set that is made of smaller copies of itself.

    Parameters
    ----------
    ratios : list
        The size of each copy next to the whole, between 0 and 1.

    Returns
    -------
    Num
        The d where the sum of all ``ratio**d`` is 1 (Moran's equation). If the copies don't overlap, except at their
        edges, it's also the Hausdorff dimension.

    Raises
    ------
    ValueError
        If there are no copies, or a size isn't between 0 and 1.

    See Also
    --------
    CantorSet : Sets with two copies.
    Plot.copies : Draws them.

    Examples
    --------
    >>> similarity_dimension([0.5, 0.5, 0.5]) == log(3, 2)                 # Sierpinski's triangle
    True
    >>> similarity_dimension(["1/3"]*4) == log(4, 3)                       # Koch's snowflake curve
    True
    >>> abs(similarity_dimension([0.5, 0.25]) - log(golden_ratio(), 2)) < Num("1e-48")
    True
    """
    old = Num.precision
    Num.precision = old + 15
    try:
        ratios = [_real(r, "a size") for r in ratios]
        if not ratios or any(not 0 < r < 1 for r in ratios):
            raise ValueError("this needs sizes between 0 and 1")
        if all(r == ratios[0] for r in ratios):
            d = -ln(Num(len(ratios))) / ln(ratios[0])
        else:
            low, high = -ln(Num(len(ratios))) / ln(min(ratios)), -ln(Num(len(ratios))) / ln(max(ratios))
            d = find_root(lambda d: sum((r ** d for r in ratios), Num(0)) - 1, (low, high))
    finally:
        Num.precision = old
    return d + 0
