"""Digits that are proven to be right, and how many a formula loses."""

from ..core import state
from ..core.arithmetic import _round, _top
from ..core.interval import Interval
from ..core.num import Num
from ..core.precision import _whole_number

__all__ = ["proven_value", "digits_lost"]


def _digits(n, what):
    n = _whole_number(n, what)
    if n < 1:
        raise ValueError(f"{what} must be 1 or more")
    return n


def proven_value(f, precision=None):
    """A number whose digits are all proven to be right, also the last one.

    Parameters
    ----------
    f : function
        A function without inputs that works the number out, like ``lambda: exp(pi()*sqrt(163))``.
    precision : int, optional
        How many digits you want. Without it, Num.precision.

    Returns
    -------
    Num
        The number, correctly rounded: no number with this many digits is closer.

    Raises
    ------
    TypeError
        If f uses a function that doesn't work with intervals, or gives a complex number.
    ArithmeticError
        If even with 10 times as many digits the number can't be rounded. That happens if it is exactly 0 or exactly halfway between two others, but not in a
        way that intervals can see, like ``sin(pi())``.

    See Also
    --------
    Interval : What it calculates with.
    proven_integral, proven_roots : Integrals and roots with proven digits.
    digits_lost : Shows why more digits are needed.

    Notes
    -----
    While f runs, sqrt(2), pi() and so on are intervals that are sure to hold the true number. If the ends of the answer aren't the same after rounding, it
    starts again with more digits. A decimal in the function is taken as it is written, but write ``Interval(1)/3`` or ``1/Interval(3)`` for a third, as Python works out
    ``1/3`` on its own, with 16 digits.

    Examples
    --------
    This is almost a whole number. With 20 digits it looks like one:

    >>> proven_value(lambda: exp(pi()*sqrt(163)), 20)
    Num('262537412640768744')
    >>> proven_value(lambda: exp(pi()*sqrt(163)), 40)
    Num('262537412640768743.9999999999992500725972')

    Here nearly all digits cancel, and it takes more of them by itself:

    >>> proven_value(lambda: exp(exp(-Interval(100))) - 1, 20)
    Num('3.720075976020835963e-44')
    """
    if not callable(f) or isinstance(f, Num):
        raise TypeError("give a function without inputs, like lambda: exp(pi())")
    want = Num.precision if precision is None else _digits(precision, "precision")
    old, digits = Num.precision, want + 10
    saved = state._proving[0], state._proving_complex[0]
    try:
        while digits <= 10 * want + 1000:
            Num.precision = digits
            state._proving[0], state._proving_complex[0] = 1, 0
            try:
                x = f()
            except ZeroDivisionError:                       # perhaps only because an interval was too wide
                x = None
            finally:
                state._proving[0], state._proving_complex[0] = saved
            if x is not None:
                if not isinstance(x, Interval):
                    try:
                        x = Interval(x)
                    except (TypeError, ValueError):
                        raise TypeError("this needs a function with a real value, made of functions that work with intervals") from None
                low, high = (_round(end, want) for end in x._ends)
                if low == high:
                    return Interval._make((low, low)).lower
            digits *= 2
    finally:
        Num.precision = old
    raise ArithmeticError("the digits can't be settled. Perhaps the number is exactly 0, or exactly between two others")


def digits_lost(f, *inputs, precision=None):
    """How many digits of an answer are wrong because of rounding on the way.

    Parameters
    ----------
    f : function
        A function that gives a number.
    *inputs : number
        What to call it with. They are taken as exact.
    precision : int, optional
        How many digits f calculates with. Without it, Num.precision.

    Returns
    -------
    int
        About how many of the digits at the end are wrong. 0 means that all are right, up to the last one, and the precision itself that none is.

    Raises
    ------
    TypeError
        If f doesn't give a number.

    See Also
    --------
    proven_value : Takes as many digits as it needs.
    condition_estimate : How much the solution of linear equations depends on small changes, whatever the method.

    Notes
    -----
    It works the answer out once more with twice as many digits plus 30, and compares. That is no proof: a formula that loses even more digits can be wrong both times.

    Examples
    --------
    ``1 - cos(x)`` for a small x is a difference of two numbers that are almost the same. The second formula has no such difference:

    >>> digits_lost(lambda x: 1 - cos(x), Num("1e-10"))
    19
    >>> digits_lost(lambda x: 2*sin(x/2)**2, Num("1e-10"))
    0
    """
    if not callable(f) or isinstance(f, Num):
        raise TypeError("give a function, like lambda x: 1 - cos(x)")
    want, old = Num.precision if precision is None else _digits(precision, "precision"), Num.precision
    inputs = [Num(x) for x in inputs]
    try:
        Num.precision = want
        rough = Num(f(*inputs))
        Num.precision = 2 * want + 30
        exact = Num(f(*inputs))
        gap = abs(rough - exact)
        if not gap:
            return 0
        if not exact:
            return want
        right = _top(abs(exact)._re) - _top(gap._re)
    finally:
        Num.precision = old
    return min(max(want - right - 1, 0), want)
