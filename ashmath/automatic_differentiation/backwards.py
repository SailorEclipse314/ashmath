"""Backwards: the slopes of one answer by all inputs in one go."""

from ..core.dual import _split
from ..core.flows import _pull, _rounded_slopes
from ..core.num import Num
from .shapes import _MoreDigits, _numbers_in, _refilled, _same_shape, _slopes_at, _the_number, _traced

__all__ = ["value_and_gradient", "reverse_gradient", "pullback"]


# ---------------------------------------------------------------------------
# f runs once, with numbers that keep a record of every step (core/flows.py).
# Then the record is read backwards, from the answer to the inputs. That takes
# about as long as f itself, no matter how many inputs there are, while going
# forwards, as derivative and partial do, needs one run for each input.
# ---------------------------------------------------------------------------

def value_and_gradient(f, *inputs):
    """The value of a function and its derivatives by all of its inputs, however many there are, in one go.

    Parameters
    ----------
    f : function
        A function that returns a number. It can use loops, ``if``, all functions of ashmath for numbers, Vectors, products and powers of matrices, `det`, `solve`,
        `inverse`, `eigenvalues`, `fft`, and also `integral`, `nsum`, `find_root` and `minimize`.
    *inputs : number, Vector, Matrix or list
        What f gets. Lists, tuples and dicts can hold any of these.

    Returns
    -------
    (Num, gradient)
        f(\\*inputs), and the derivatives by all numbers in the input, in the same places: for a Vector they are a Vector, and for a Matrix a Matrix. With several inputs, a
        tuple with one gradient for each.

    Raises
    ------
    TypeError
        If f doesn't return a number.
    ValueError
        If an input is complex and f has no complex derivative there.

    See Also
    --------
    reverse_gradient : Only the gradient.
    gradient : The gradient as a formula.
    pullback : For functions that return several numbers.
    checkpointed : For loops that are too long for the memory.
    ode_gradient : Through differential equations.

    Notes
    -----
    This is reverse mode automatic differentiation, also known as backpropagation. It takes a few times as long as f, for ten inputs as for ten thousand. The derivatives
    are exact up to rounding. The steps of f are kept in memory until it is done.

    If f has an ``if``, the derivatives are those of the branch that it takes.

    Examples
    --------
    >>> value_and_gradient(lambda x, y: x**2*y + sin(y), 3, 0)
    (0, (0, 10))

    How a determinant depends on each number in the matrix:

    >>> value, slopes = value_and_gradient(det, Matrix([[1, 2], [3, 4]]))
    >>> value, slopes
    (-2, Matrix([[ 4, -3],
            [-2,  1]]))

    A thousand inputs:

    >>> value, slopes = value_and_gradient(lambda v: sum(x**2 for x in v)/2, Vector(list(range(1000))))
    >>> value, slopes[7]
    (166416750, 7)
    """
    if not callable(f):
        raise TypeError("value_and_gradient needs a function and its inputs")
    if not inputs:
        raise TypeError("value_and_gradient needs the inputs of the function too")
    with _MoreDigits():
        moving, flows, tag = _traced(inputs)
        value, slope = _split(_the_number(f(*moving)), tag)
        found = _pull([(slope, Num(1))])
    slopes = _refilled(inputs, iter(_slopes_at(flows, found, _numbers_in(inputs))))
    return _rounded_slopes(value), slopes if len(inputs) > 1 else slopes[0]


def reverse_gradient(f, *inputs):
    """The derivatives of a function by all of its inputs, however many there are, in one go.

    Parameters
    ----------
    f : function
        A function that returns a number, as in `value_and_gradient`.
    *inputs : number, Vector, Matrix or list
        What f gets.

    Returns
    -------
    number, Vector, Matrix or list
        The derivatives by all numbers in the input, in the same places. With several inputs, a tuple with one gradient for each.

    Raises
    ------
    TypeError
        If f doesn't return a number.

    See Also
    --------
    value_and_gradient : The value too, which costs nothing more.
    gradient : The gradient as a formula.

    Examples
    --------
    The sum of all numbers in the inverse of a matrix:

    >>> A = Matrix([[2, 1], [1, 1]])
    >>> reverse_gradient(lambda A: sum(sum(row) for row in inverse(A)), A)
    Matrix([[0,  0],
            [0, -1]])

    Through a solver: how the root of x**3 + a*x = b depends on a and b.

    >>> reverse_gradient(lambda a, b: find_root(lambda x: x**3 + a*x - b, 1), 1, 2)
    (-0.25, 0.25)
    """
    return value_and_gradient(f, *inputs)[1]


def pullback(f, *inputs):
    """The value of a function with many answers, and a function that carries derivatives by the answers back to the inputs.

    Parameters
    ----------
    f : function
        It can return a number, a Vector, a Matrix, or a list or dict of those.
    *inputs : number, Vector, Matrix or list
        What f gets.

    Returns
    -------
    (value, function)
        f(\\*inputs), and back. back(w) needs a number for each number in the value, in the same places. It gives the gradient of the sum of w times the value.

    Raises
    ------
    ValueError
        By back, if w has the wrong shape.

    See Also
    --------
    pushforward : The other direction.
    value_and_gradient : For one answer.
    jacobian : The whole matrix, as formulas.

    Notes
    -----
    If J is the Jacobian matrix of f, back(w) is ``J.T @ w``, without ever making J. Each call of back takes about as long as f, and f itself runs only once.

    Examples
    --------
    >>> value, back = pullback(lambda x, y: Vector(x*y, x + y, x**2), 3, 5)
    >>> value
    Vector(15, 8, 9)
    >>> back(Vector(1, 0, 0)), back(Vector(0, 0, 1))
    ((5, 3), (6, 0))
    """
    if not callable(f):
        raise TypeError("pullback needs a function and its inputs")
    if not inputs:
        raise TypeError("pullback needs the inputs of the function too")
    with _MoreDigits():
        moving, flows, tag = _traced(inputs)
        answer = f(*moving)
        parts = [_split(v, tag) for v in _numbers_in(answer)]
    value = _refilled(answer, iter([_rounded_slopes(v) for v, _ in parts]))

    def back(w):
        with _MoreDigits():
            found = _pull([(slope, k) for (_, slope), k in zip(parts, _same_shape(value, w, "w"))])
        slopes = _refilled(inputs, iter(_slopes_at(flows, found, _numbers_in(inputs))))
        return slopes if len(inputs) > 1 else slopes[0]
    return value, back
