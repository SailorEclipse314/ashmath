"""Forwards: how all answers change if the inputs move in one direction."""

from ..core.dual import _Dual, _split
from ..core.flows import _rounded_slopes
from ..core.num import Num
from .backwards import value_and_gradient
from .shapes import _MoreDigits, _new_tag, _numbers_in, _refilled, _same_shape

__all__ = ["pushforward", "hessian_times"]


def _moved(x, direction):
    """x + direction*eps, and the tag of that eps."""
    tag = _new_tag()
    return _refilled(x, iter([_Dual(tag, v, k) for v, k in zip(_numbers_in(x), _same_shape(x, direction, "the direction"))])), tag


def _apart(y, tag):
    """The value and the slopes with this tag, each in the shape of y."""
    parts = [_split(v, tag) for v in _numbers_in(y)]
    values = [_rounded_slopes(v) for v, _ in parts]
    slopes = [_rounded_slopes(s if isinstance(s, _Dual) else Num(s)) for _, s in parts]
    return _refilled(y, iter(values)), _refilled(y, iter(slopes))


def pushforward(f, x, direction):
    """The value of a function, and how fast it changes when its input moves in a direction.

    Parameters
    ----------
    f : function
        It can return a number, a Vector, a Matrix, or a list or dict of those.
    x : number, Vector, Matrix, list or tuple
        What f gets. A tuple stands for several inputs: f(\\*x).
    direction : like x
        How x moves, with a number for each number in x.

    Returns
    -------
    (value, change)
        f(x), and the derivative of ``f(x + t*direction)`` by t at t = 0. Both have the same shape.

    Raises
    ------
    ValueError
        If the direction has another shape than x.

    See Also
    --------
    pullback : The other direction.
    directional_derivative : As a formula.
    hessian_times : For the gradient of f.

    Notes
    -----
    If J is the Jacobian matrix of f, the change is ``J @ direction``, without ever making J. It takes about three times as long as f and needs no extra memory. For many
    answers and few inputs this is the right way, and for many inputs and few answers it is `value_and_gradient`.

    Examples
    --------
    >>> pushforward(lambda v: Vector(v[0]*v[1], v[0] + v[1]), Vector(3, 5), Vector(1, 0))
    (Vector(15, 8), Vector(5, 1))

    How the square of a matrix changes if one number in it does:

    >>> pushforward(lambda A: A @ A, Matrix([[1, 2], [3, 4]]), Matrix([[0, 1], [0, 0]]))[1]
    Matrix([[3, 5],
            [0, 3]])
    """
    if not callable(f):
        raise TypeError("pushforward needs a function, its input and a direction")
    with _MoreDigits():
        moving, tag = _moved(x, direction)
        y = f(*moving) if isinstance(moving, tuple) else f(moving)
    return _apart(y, tag)


def hessian_times(f, x, direction):
    """The matrix of second derivatives of a function times a vector, without ever making the matrix.

    Parameters
    ----------
    f : function
        A function that returns a number.
    x : Vector, Matrix, list or tuple
        What f gets. A tuple stands for several inputs: f(\\*x).
    direction : like x
        What to multiply by.

    Returns
    -------
    like x
        The Hessian matrix at x times the direction: how the gradient changes if x moves that way.

    Raises
    ------
    TypeError
        If f doesn't return a number.
    ValueError
        If the direction has another shape than x.

    See Also
    --------
    hessian : The whole matrix, as formulas.
    conjugate_gradient : Solves equations with only such products.

    Notes
    -----
    It takes a few times as long as f, for any number of variables, because it goes forwards through the backward pass of `value_and_gradient`. With `conjugate_gradient`
    that makes Newton's method possible for thousands of variables.

    Examples
    --------
    >>> f = lambda v: v[0]**2*v[1] + v[1]**3
    >>> hessian_times(f, Vector(1, 2), Vector(1, 0))
    Vector(4, 2)

    A step of Newton's method for 200 variables:

    >>> f = lambda v: sum(exp(x) - 2*x for x in v) + sum(v)**2/2
    >>> x = Vector([0]*200)
    >>> step = conjugate_gradient(lambda d: hessian_times(f, x, d), -reverse_gradient(f, x))
    >>> step.steps, round(201*step.x[0], 30)
    (1, 1)
    """
    if not callable(f):
        raise TypeError("hessian_times needs a function, its input and a direction")
    with _MoreDigits():
        moving, tag = _moved(x, direction)
        slopes = value_and_gradient(f, *(moving if isinstance(moving, tuple) else (moving,)))[1]
    return _apart(slopes, tag)[1]
