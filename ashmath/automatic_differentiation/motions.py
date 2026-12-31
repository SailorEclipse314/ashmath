"""Gradients through differential equations."""

from ..calculus.derivatives import _partial_once, partial
from ..core.expressions import _arity, _CantWrite
from ..core.num import Num
from ..core.vector import Vector
from ..differential_equations.ode import solve_ode
from .backwards import value_and_gradient

__all__ = ["ode_gradient", "ODEGradient"]


class ODEGradient:
    """How a result of a differential equation depends on where it starts and on its parameters. `ode_gradient` gives it.

    Parameters
    ----------
    value : Num
        The result.
    end : Vector
        The solution at the end.
    initial, parameters : Vector
        The derivatives of the result by the initial values and by the parameters.
    t0, t1 : Num
        The derivatives by the start time and the end time.

    See Also
    --------
    ode_gradient : Makes it.

    Examples
    --------
    >>> ode_gradient(lambda t, y, k: -k*y, 0, 1, 2, [1])
    <0.135335283236613, slopes: initial Vector(0.135335283236613), parameters Vector(-0.270670566473225)>
    """

    def __init__(self, value, end, initial, parameters, t0, t1):
        self.value, self.end, self.initial, self.parameters, self.t0, self.t1 = value, end, initial, parameters, t0, t1

    def __repr__(self):
        return f"<{self.value}, slopes: initial {self.initial}" + (f", parameters {self.parameters}" if self.parameters is not None else "") + ">"


def _as_list(x):
    return [Num(v) for v in (x if isinstance(x, (list, tuple, Vector)) else [x])]


def ode_gradient(f, t0, initial, t1, parameters=(), loss=None, precision=15):
    """How the solution of a differential equation at the end depends on its initial values and parameters.

    Parameters
    ----------
    f : function
        The right side of y' = f(t, y1, y2, ..., p1, p2, ...): a number for one unknown, or a Vector. After the unknowns it gets the parameters.
    t0 : number
        The time at the start.
    initial : number or list
        The values of the unknowns at t0.
    t1 : number
        The time at the end. It can be before t0.
    parameters : list, optional
        The values of the parameters.
    loss : function, optional
        What the result is: a function of the unknowns at t1 that returns a number. With one unknown you can leave it out, and then it is that one.
    precision : int, optional
        How many significant digits to work out.

    Returns
    -------
    ODEGradient
        .value is the result, .end the solution at t1, and .initial, .parameters, .t0 and .t1 have the derivatives of the result.

    Raises
    ------
    ValueError
        If f doesn't take t, the unknowns and the parameters, or if there are several unknowns and no loss.

    See Also
    --------
    solve_ode : The solution itself.
    value_and_gradient : For everything else.

    Notes
    -----
    It uses the adjoint method: after the solution, a second differential equation runs back from t1 to t0 and collects the derivatives. So it solves two equations, no
    matter how many parameters there are.

    Write an equation of second order as two of first order, with the speed as another unknown.

    Examples
    --------
    A pendulum that starts at an angle of 1 swings for 2 seconds. This is how its angle then depends on the start, the speed at the start, and g/length:

    >>> swing = ode_gradient(lambda t, angle, speed, k: Vector(speed, -k*sin(angle)), 0, [1, 0], 2, [9], loss=lambda angle, speed: angle)
    >>> swing.value
    0.798638419385099
    >>> swing.initial
    Vector(0.367492867112575, -0.222244003505117)
    >>> swing.parameters
    Vector(0.187011880497101)
    """
    if not callable(f):
        raise TypeError("ode_gradient needs a function, like lambda t, y, k: -k*y")
    y, p = _as_list(initial), _as_list(parameters)
    n, m = len(y), len(p)
    if not n:
        raise ValueError("there must be an initial value")
    if _arity(f) != 1 + n + m:
        raise ValueError(f"f must take t, {n} unknown{'s' * (n != 1)} and {m} parameter{'s' * (m != 1)}, but it takes {_arity(f)} numbers")
    if loss is None:
        if n > 1:
            raise ValueError("with several unknowns, say what the result is, like loss=lambda x, y: x")

        def loss(y):
            return y
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")

    def named(g, count):
        g._names = [f"x{k}" for k in range(count)]
        return g

    def right(i):
        """Part i of f, as a function of everything."""
        def part(*x):
            out = f(*x)
            if isinstance(out, (Vector, list, tuple)):
                if len(out) != n:
                    raise ValueError(f"f returns {len(out)} numbers, but there are {n} unknowns")
                return out[i]
            if n > 1:
                raise ValueError(f"f returns one number, but there are {n} unknowns")
            return out
        return named(part, 1 + n + m)

    parts = [right(i) for i in range(n)]
    slopes = [[_formula_or_values(g, k) for k in range(1, 1 + n + m)] for g in parts]
    old = Num.precision
    Num.precision = precision + 15
    try:
        t0, t1 = Num(t0), Num(t1)
        digits = precision + 5
        if t0 == t1:
            end = y
        else:
            there = solve_ode(named(lambda t, *x: Vector([g(t, *x, *p) for g in parts]), 1 + n), t0, y, precision=digits)(t1)
            end = _as_list(there)
        value, pull = value_and_gradient(loss, *end)
        pull = list(pull) if n > 1 else [pull]
        fall_1 = sum((a * g(t1, *end, *p) for a, g in zip(pull, parts)), Num(0))

        def back(t, *x):
            now, a = x[:n], x[n:2 * n]
            by = [sum((-a[i] * slopes[i][k](t, *now, *p) for i in range(n)), Num(0)) for k in range(n + m)]
            return Vector([g(t, *now, *p) for g in parts] + by)
        if t0 != t1:
            start = _as_list(solve_ode(named(back, 1 + 2 * n + m), t1, end + pull + [0] * m, precision=digits)(t0))
            pull = start[n:]
        else:
            pull = pull + [Num(0)] * m
        fall_0 = -sum((a * g(t0, *y, *p) for a, g in zip(pull, parts)), Num(0))
        Num.precision = precision
        return ODEGradient(value + 0, Vector([v + 0 for v in end]), Vector([v + 0 for v in pull[:n]]), Vector([v + 0 for v in pull[n:]]) if m else None,
                           fall_0 + 0, fall_1 + 0)
    finally:
        Num.precision = old


def _formula_or_values(g, k):
    """The derivative of g by variable k: a formula, if it has one, so that the equation can be solved quickly."""
    try:
        return partial(g, k)
    except (_CantWrite, ValueError):
        return _partial_once(g, k)
