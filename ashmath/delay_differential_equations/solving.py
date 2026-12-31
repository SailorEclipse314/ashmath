"""The solver for equations with delays, and the solution that it gives."""

from ..core.expressions import _arity, _CantWrite, Expr
from ..core.num import Num
from ..core.vector import _is_function, Vector
from .stepping import _Before, _checked_digits, _listed, _Solution, _Solver, _start_values

__all__ = ["DDESolution", "solve_dde"]


class DDESolution(_Solution):
    """The solution of a delay differential equation, as solve_dde gives it.

    See Also
    --------
    solve_dde : How to get one.

    Notes
    -----
    ``y(t)`` is the value at t, or a Vector for several unknown functions. Before t0 it is the history. You can also give y to integral, find_root, derivative
    and Plot. More steps are made when you ask for a later time.

    Examples
    --------
    >>> y = solve_dde(lambda t, y, late: -late, 1, 0, 1)
    >>> y(1), y(2), y(-3)
    (0, -0.5, 1)
    >>> y.corners(3)
    [(0, 1), (1, 2), (2, 3), (3, 4)]
    >>> y.slope(1.5), y.residual(1.5)
    (-0.5, 0)
    >>> find_root(y, (0, 2), precision=12)
    1
    """

    def __init__(self, solver, precision, delays):
        self._solver, self._precision, self._delays = solver, precision, delays

    def __repr__(self):
        s = self._solver
        what = "a delay differential equation" if s.unknowns == 1 else f"{s.unknowns} delay differential equations"
        return f"<solution of {what}{f' of order {s.order}' if s.order > 1 else ''} from t = {s.t0} on>"


def _delay_functions(delays, count):
    """Each delay as a function of t and the state."""
    out = []
    for d in delays if isinstance(delays, (list, tuple)) else [delays]:
        if not _is_function(d):
            d = Num(d)
            if not d.is_real() or d < 0:
                raise ValueError("a delay must be a real number that isn't negative, or a function")
            out.append(lambda t, state, d=d: d)
        elif _arity(d) == 1:
            out.append(lambda t, state, d=d: Num(d(t)))
        elif _arity(d) == count + 1:
            out.append(lambda t, state, d=d: Num(d(t, *state)))
        else:
            raise ValueError(f"a delay is a number, a function of t, or one of t and the {count} value{'s' * (count > 1)} at t")
    if not out:
        raise ValueError("this needs a delay. Without one, use solve_ode")
    return out


def solve_dde(f, delays, t0, history, start=None, corners=(), precision=15):
    """Solve a delay differential equation, where the change depends on what was some time ago: y'(t) = f(t, y(t), y(t - delay)).

    Parameters
    ----------
    f : function
        The equation. It takes t, then the values at t, and then the values at t - delay in the same order. With several delays, the values for each of them come one
        after the other. For several unknown functions it gives a Vector.
    delays : number, function or list
        How long ago. A delay can be a number, a function of t, or a function of t and all the values at t. For several delays give a list.
    t0 : number
        Where the solution starts.
    history : number, list or function
        What y was before t0: a constant, or a function of t. For several unknown functions it gives a list. For an equation of the second order it gives [y, y'], and f
        takes both and gives y''.
    start : number or list, optional
        The value at t0, if y jumps there. Without it, that is history(t0).
    corners : list, optional
        Places before t0 where the history jumps or has a corner.
    precision : int, optional
        How many digits you want.

    Returns
    -------
    DDESolution
        y, which you can call.

    Raises
    ------
    ValueError
        If the arguments don't fit together, or a delay gets negative on the way.
    ArithmeticError
        If the solution blows up on the way.

    See Also
    --------
    DelaySystem : Does everything die out in the long run?
    delay_formulas : The first pieces of the solution as formulas.
    solve_functional : Integrals over the past, slopes of the past, and equations that look ahead.
    solve_ode : Without a delay.

    Notes
    -----
    At t0 the slope of y usually jumps, since the history knows nothing of the equation. One delay later the second derivative jumps, then the third, and so on. The
    steps end at these places, also if the delay changes. In between the solution is a polynomial of a high degree, and it is checked that the equation holds between
    the points that were used. The last one or two digits can be wrong after a long time, and more of them if small changes grow, as in chaos. A larger precision
    tells.

    Examples
    --------
    y'(t) = -y(t - 1), and y was 1 until now:

    >>> y = solve_dde(lambda t, y, late: -late, 1, 0, 1)
    >>> y(1.5), y(10)
    (-0.375, 0.0202411265432099)

    Animals that need a time of 2 to grow up. Their number goes up and down:

    >>> y = solve_dde(lambda t, y, late: y*(1 - late), 2, 0, 0.5)
    >>> [round(y(t), 6) for t in (2, 6, 10, 14)]
    [1.359141, 0.355227, 1.549181, 0.176222]

    A delay that depends on y itself, y'(t) = y(y(t))/t, whose solution is t until t = e:

    >>> y = solve_dde(lambda t, y, late: late/t, lambda t, y: t - ln(y), 1, 1, precision=10)
    >>> y(2), 1 + ln(2)
    (1.693147181, 1.6931471805599453094172321214581765680755001343603)

    Two unknown functions, and a second derivative:

    >>> z = solve_dde(lambda t, x, y, x1, y1: Vector(-y1, x1), 1, 0, lambda t: [cos(t), sin(t)])
    >>> z(2)
    Vector(1.07792440345582, 2.14263966374765)
    >>> swing = solve_dde(lambda t, x, v, x1, v1: -x - x1/2, 1, 0, [1, 0])
    >>> swing(3)
    -1.60534523143224
    """
    if not _is_function(f):
        raise TypeError("f must be a function, like lambda t, y, late: -late")
    precision, t0 = _checked_digits(precision), Num(t0)
    if isinstance(t0, Expr):
        raise _CantWrite
    if not t0.is_real():
        raise ValueError("t0 must be real")
    old = Num.precision
    Num.precision = 2 * precision + 6
    try:
        initial, fresh = _start_values(history, t0, start)
        count = len(initial)
        if not count:
            raise ValueError("the history has no values")
        functions = _delay_functions(delays, count)
        wanted = 1 + count * (1 + len(functions))
        if _arity(f) != wanted:
            raise ValueError(f"f must take {wanted} numbers: t, {count} value{'s' * (count > 1)} at t, and as many for each delay. This one takes {_arity(f)}")
        try:
            first = f(t0, *initial * (1 + len(functions)))
        except ArithmeticError:
            first = None
        unknowns = len(_listed(first)) if first is not None else 1
        if count % unknowns:
            raise ValueError(f"the history has {count} values, but f gives {unknowns} derivatives")

        def slope(t, y):
            here = y.state(t)
            values = [t] + here
            for d in functions:
                late = d(t, here)
                if late < 0:
                    raise ValueError(f"a delay gets negative at t = {float(t):.6g}")
                values += y.state(t - late)
            return f(*values)
        solver = _Solver(slope, t0, _Before(history, count, unknowns, corners), initial, count // unknowns, precision, fresh)
    finally:
        Num.precision = old
    out = DDESolution(solver, precision, delays)
    out._again = lambda digits: solve_dde(f, delays, t0, history, start, corners, digits)
    return out
