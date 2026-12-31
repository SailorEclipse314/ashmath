"""Your own derivative rules, less memory for long loops, and a check."""

from ..core.dual import _Dual, _dual
from ..core.flows import _apart, _Block, _combined, _has_flow, _outer_tag
from ..core.num import Num
from .backwards import pullback, value_and_gradient
from .shapes import _numbers_in, _refilled, _the_number

__all__ = ["with_slopes", "checkpointed", "check_gradient"]


def with_slopes(f, *slopes):
    """A function whose derivatives you know yourself, for all automatic derivatives.

    Parameters
    ----------
    f : function
        A function that returns a number. Inside, it can do anything, such as call another library.
    *slopes : function
        The derivative of f by each of its inputs. Each of them gets the same inputs as f. For an input that is a Vector or a Matrix, it returns one with the derivatives.

    Returns
    -------
    function
        It does the same as f, but derivative, value_and_gradient and so on use your slopes and never look inside f.

    Raises
    ------
    TypeError
        If there are no slopes. When it's called, if the number of slopes isn't the number of inputs.

    See Also
    --------
    check_gradient : Finds mistakes in the slopes.
    checkpointed : Uses less memory.

    Notes
    -----
    There are three reasons to do this: f does something that derivatives can't go through, there is a much quicker formula, or the usual rules lose digits.

    For second derivatives the slopes have to be functions that have derivatives themselves.

    Examples
    --------
    >>> import math
    >>> f = with_slopes(lambda x: Num(math.erf(float(x))), lambda x: 2*exp(-x**2)/sqrt(pi()))
    >>> derivative(f)(0)
    1.128379167095512573896158903121545171688101258658
    >>> reverse_gradient(lambda x, y: f(x)*y, 0, 3)
    (3.385137501286537721688476709364635515064303775974, 0)
    """
    if not callable(f) or not slopes or not all(map(callable, slopes)):
        raise TypeError("with_slopes needs a function and its slope by each input, as functions")

    def inner(*inputs):
        if len(inputs) != len(slopes):
            raise TypeError(f"there are {len(inputs)} inputs, but {len(slopes)} slopes")
        numbers = _numbers_in(inputs)
        tag = _outer_tag(numbers)
        if tag is None:
            return f(*inputs)
        inside, changes = _apart(numbers, tag)
        plain, places, weights = _refilled(inputs, iter(inside)), iter(changes), []
        for x, slope in zip(plain, slopes):
            mine = [next(places) for _ in _numbers_in(x)]
            if any(isinstance(c, _Dual) or c for c in mine):
                found = _numbers_in(slope(*plain))
                if len(found) != len(mine):
                    raise ValueError(f"a slope has {len(found)} numbers, but its input has {len(mine)}")
                weights += found
            else:
                weights += [Num(0)] * len(mine)
        return _dual(tag, _the_number(inner(*plain)), _combined(weights, changes))
    inner.__name__ = inner.__qualname__ = getattr(f, "__name__", "f")
    names = getattr(getattr(f, "__code__", None), "co_varnames", ())
    inner._names = list(names[:len(slopes)]) if len(names) >= len(slopes) else [f"x{k}" for k in range(len(slopes))]
    return inner


def checkpointed(f):
    """A function that doesn't keep its steps in memory for the way backwards, but works them out again when they are needed.

    Parameters
    ----------
    f : function
        It can return a number, a Vector, a Matrix, or a list or dict of those. All numbers that you take derivatives by must be among its inputs.

    Returns
    -------
    function
        It does the same as f.

    Raises
    ------
    ValueError
        When it's called, if f uses a number that you take derivatives by, but that isn't one of its inputs.

    See Also
    --------
    value_and_gradient : Uses it on the way back.

    Notes
    -----
    `value_and_gradient` remembers every step of a calculation. For a loop with a million steps that can be too much. Put a thousand of them in a function, make it
    checkpointed, and call it a thousand times: then only a thousand states and the steps of one such call are in memory at a time. The price is that f runs once more.

    f must give the same answers when it runs again, so it can't use new random numbers.

    Examples
    --------
    The logistic map, 10 times 20 steps:

    >>> def steps(x, r):
    ...     for _ in range(20):
    ...         x = r*x*(1 - x)
    ...     return x
    >>> def many(x, r, steps):
    ...     for _ in range(10):
    ...         x = steps(x, r)
    ...     return x
    >>> f, g = (lambda x, r: many(x, r, steps)), (lambda x, r: many(x, r, checkpointed(steps)))
    >>> value_and_gradient(f, Num("0.3"), 3) == value_and_gradient(g, Num("0.3"), 3)
    True
    """
    if not callable(f):
        raise TypeError("checkpointed needs a function")

    def inner(*inputs):
        numbers = _numbers_in(inputs)
        tag = _outer_tag(numbers)
        if tag is None:
            return f(*inputs)
        inside, changes = _apart(numbers, tag)
        if not _has_flow(changes):
            return f(*inputs)                            # going forwards keeps nothing anyway
        plain = _refilled(inputs, iter(inside))
        answer = inner(*plain)
        values = _numbers_in(answer)
        if any(isinstance(v, _Dual) and v.tag == tag for v in values):
            raise ValueError("a checkpointed function must get all numbers that you take derivatives by as inputs")

        def back(p):
            slopes = pullback(f, *plain)[1](_refilled(answer, iter([v if isinstance(v, _Dual) else Num(v) for v in p])))
            return _numbers_in(slopes if len(inputs) > 1 else (slopes,))
        new = _Block(changes, back, len(values)).answers()
        return _refilled(answer, iter([_dual(tag, v, s) for v, s in zip(values, new)]))
    inner.__name__ = inner.__qualname__ = getattr(f, "__name__", "f")
    return inner


def check_gradient(f, *inputs):
    """How far the automatic derivatives of a function are from what its values say.

    Parameters
    ----------
    f : function
        A function that returns a number.
    *inputs : number, Vector, Matrix or list
        Where to check. They must be real.

    Returns
    -------
    Num
        The largest difference between a derivative from `value_and_gradient` and one from values of f on both sides, divided by the size of the largest derivative if that is more
        than 1. It is tiny if all is well.

    Raises
    ------
    TypeError
        If f doesn't return a number.

    See Also
    --------
    with_slopes : Where mistakes can happen.

    Notes
    -----
    Without your own slopes there is little to check. But a function that rounds its numbers, or jumps, has no useful derivative, and this shows it. The values are worked
    out with twice as many digits, so if f only has 15 digits, the difference is large too. It calls f twice for each number in the inputs.

    Examples
    --------
    >>> check_gradient(lambda x, y: x**2*sin(y), 2, 3) < Num("1e-30")
    True
    >>> wrong = with_slopes(lambda x: x**3, lambda x: 2*x**2)
    >>> check_gradient(wrong, 2)
    0.5
    """
    slopes = _numbers_in((value_and_gradient(f, *inputs)[1],))
    numbers, old = _numbers_in(inputs), Num.precision
    if not all(v.is_real() for v in numbers):
        raise ValueError("check_gradient needs real numbers")
    most = Num(0)
    Num.precision = 2 * old + 10
    try:
        for k, (v, slope) in enumerate(zip(numbers, slopes)):
            h = max(abs(v), Num(1)) * Num(10) ** -(old // 2 + 5)
            ends = [_the_number(f(*_refilled(inputs, iter(numbers[:k] + [v + s * h] + numbers[k + 1:])))) for s in (1, -1)]
            most = max(most, abs((ends[0] - ends[1]) / (2 * h) - slope))
        most = most / max([abs(s) for s in slopes] + [Num(1)])
    finally:
        Num.precision = old
    return most + 0
