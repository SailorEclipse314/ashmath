"""Equations in which y stands as a whole function: integrals over the past, slopes of the past, the future."""

from ..core.expressions import _arity
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector
from ..delay_differential_equations.stepping import _Before, _checked_digits, _listed, _Solution, _Solver, _start_values
from .both_sides import _Between

__all__ = ["FunctionalSolution", "solve_functional"]


class FunctionalSolution(_Solution):
    """The solution of a functional differential equation, as solve_functional gives it.

    See Also
    --------
    solve_functional : How to get one.

    Notes
    -----
    ``y(t)`` is the value at t, or a Vector for several unknown functions. Where y was given, it is that. You can also give y to integral, find_root, derivative and
    Plot.

    Examples
    --------
    >>> y = solve_functional(lambda t, y: y.slope(t - 1) - y(t), 0, lambda t: t)
    >>> y(1), 1 - exp(-1)
    (0.632120558828558, 0.63212055882855767840447622983853913255418886896823)
    >>> y.corners(2)
    [(0, 1), (1, 1), (2, 1)]
    >>> y.residual(1.7)
    0
    """

    def __init__(self, solver, precision, kind):
        self._solver, self._precision, self._kind = solver, precision, kind

    def __repr__(self):
        s = self._solver
        what = "a functional differential equation" if s.unknowns == 1 else f"{s.unknowns} functional differential equations"
        where = {"past": f"from t = {s.t0} on", "future": f"up to t = {-s.t0 if s.t0 else 0}"}.get(self._kind) or f"from t = {s.t0} to {s.t1}"
        return f"<solution of {what}{f' of order {s.order}' if s.order > 1 else ''} {where}>"

    # An equation that only looks ahead is solved backwards, as a function of -t

    def _full(self, t):
        if self._kind == "both" and t > self._solver.t1:
            return self._solver.after.state(t)
        if self._kind != "future":
            return super()._full(t)
        s = self._solver
        return [-v if (k // s.unknowns) % 2 else v for k, v in enumerate(super()._full(-t))]

    def _number(self, t, k):
        s = self._solver
        if self._kind == "both" and t > s.t1 and k == s.order:
            return s.after.top(t)
        if self._kind != "future":
            return super()._number(t, k)
        if k < s.order:
            return self._full(t)[k * s.unknowns:(k + 1) * s.unknowns]
        return [-v if k % 2 else v for v in super()._number(-t, k)]

    def _size(self, t):
        if self._kind == "both" and t > self._solver.t1:
            return Num(10) ** -300
        return super()._size(-t if self._kind == "future" else t)

    def corners(self, t=None):
        """The places up to t where the solution isn't smooth, as a list of (place, which derivative jumps there). Without t, all of them, if the solution ends
        somewhere. If the equation only looks ahead, they are those from t on."""
        if t is None:
            if self._kind != "both":
                raise ValueError("this solution has no end, so say up to where")
            t = self._solver.t1
        if self._kind != "future":
            return super().corners(t)
        return [(-p if p else p, k) for p, k in super().corners(-self._span(t))]

    def residual(self, t):
        """The highest derivative minus what f gives, at t. It is about 0 if the solution is right."""
        if self._kind != "future":
            return super().residual(t)
        out = super().residual(-self._span(t))
        return -out if self._solver.order % 2 else out


class _Mirrored:
    """y(t) for an equation that is solved as a function of -t."""

    def __init__(self, past):
        self._past = past

    def __call__(self, s):
        return self._past(-Num(s))

    def slope(self, s, order=1):
        v = self._past.slope(-Num(s), order)
        return -v if order % 2 else v

    def integral(self, a, b, g=None):
        from ..calculus.series import _infinite
        back = None if g is None else (lambda s, y: g(-s, y)) if _arity(g) == 2 else (lambda s: g(-s))
        if _infinite(b):
            if _infinite(b) < 0 or _infinite(a):
                raise ValueError("only the upper end of the integral can be infinite here")
            return self._past.integral(-b, -Num(a), back)
        return self._past.integral(-Num(b), -Num(a), back)


def solve_functional(f, t0, history=None, future=None, end=None, order=1, start=None, corners=(), precision=15):
    """Solve y'(t) = f(t, y), where f gets y as a function and can use all of its past: values, slopes and integrals.

    Parameters
    ----------
    f : function
        Takes t and y, and gives the highest derivative at t, or a Vector for several unknown functions. In f you can use ``y(s)`` for s up to t, ``y.slope(s)`` for the
        derivative there, and ``y.integral(a, b)``. ``y.integral(a, b, g)`` is the integral of g(s)*y(s), or of g(s, y(s)) if g takes two inputs. a can be -inf.
    t0 : number
        Where the solution starts.
    history : number, list or function, optional
        What y was before t0: a constant, or a function of t that gives a number, or a list for several unknown functions.
    future : number, list or function, optional
        What y is later, for equations that look ahead. Alone, it is y from t0 on, and the solution goes backwards from there. With a history it is y after ``end``.
    end : number, optional
        Where the solution ends, if there are both a history and a future.
    order : int, optional
        2 for an equation that gives y''. The history then gives the list [y, y'], and f uses y.slope(t) for y'(t).
    start : number or list, optional
        The value at t0, if y jumps there.
    corners : list, optional
        Places where the history or the future jumps or has a corner.
    precision : int, optional
        How many digits you want.

    Returns
    -------
    FunctionalSolution
        y, which you can call.

    Raises
    ------
    ValueError
        If the arguments don't fit together, or f asks for something that isn't known yet.
    ArithmeticError
        If the solution blows up on the way, or Newton's method doesn't settle down.
    ZeroDivisionError
        If a linear equation that looks both ways has no solution, or many.

    See Also
    --------
    solve_dde : Simpler, if there are only values at some delays.
    solve_ide : Integrals from t0 to t, also with formulas.
    pantograph : A function with y'(t) = a*y(t) + b*y(q*t).

    Notes
    -----
    If the slope depends on earlier slopes, the equation is called neutral. Then the corner at t0 comes back after each delay and doesn't get weaker. Integrals over the
    past are called distributed delays.

    If f looks both back and ahead, everything depends on everything, so all is found at once with Newton's method. Usually y jumps at the end then, since the future is
    given and not a result. Such an equation can have no solution or many.

    What g gives must be smooth. The last one or two digits can be wrong after a long time.

    Examples
    --------
    A memory of one unit of time, y'(t) = -(the integral of y from t - 1 to t):

    >>> y = solve_functional(lambda t, y: -y.integral(t - 1, t), 0, 1)
    >>> round(y(3), 12)
    -0.019669939521

    All of the past, but it fades: y'(t) = -(the integral of exp(s - t)*y(s) for s from -infinity to t). Here y is exp(-t/2)*cos(sqrt(3)*t/2) and some of the sine:

    >>> y = solve_functional(lambda t, y: -y.integral(-inf, t, lambda s: exp(s - t)), 0, 1)
    >>> z = solve_ode(lambda t, y, z: Vector(-z, y - z), 0, [1, 1])
    >>> abs(y(2) - z(2)[0]) < 1e-13
    True

    A neutral equation, y'(t) = y'(t - 1)/2 - y(t):

    >>> y = solve_functional(lambda t, y: y.slope(t - 1)/2 - y(t), 0, lambda t: 1 + t)
    >>> y(1), 1/Num(2) + exp(-1)/2
    (0.683939720585721, 0.68393972058572116079776188508073043372290556551588)

    The pantograph equation, y'(t) = -y(t/2):

    >>> solve_functional(lambda t, y: -y(t/2), 0, 1)(1), pantograph(0, -1, 0.5, 1)
    (0.229809612603507, 0.22980961260350697936780160794092614577903051630032)

    One that looks ahead, y'(t) = y(t + 1), with y = 1 from 0 on:

    >>> solve_functional(lambda t, y: y(t + 1), 0, future=1)(-1.5)
    -0.375

    One that looks both ways, with y = 0 before 0 and y = 1 after 3:

    >>> y = solve_functional(lambda t, y: y(t - 1) - 2*y(t) + y(t + 1), 0, history=0, future=1, end=3)
    >>> y
    <solution of a functional differential equation from t = 0 to 3>
    """
    if not _is_function(f) or _arity(f) != 2:
        raise TypeError("f must be a function of t and y, like lambda t, y: -y(t - 1)")
    precision, t0 = _checked_digits(precision), Num(t0)
    if not t0.is_real():
        raise ValueError("t0 must be real")
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a whole number, 1 or more")
    if history is None and future is None:
        raise ValueError("this needs a history or a future")
    if (end is not None) != (history is not None and future is not None):
        raise ValueError("end goes with a history and a future together")

    def finished(y):
        y._again = lambda digits: solve_functional(f, t0, history, future, end, order, start, corners, digits)
        return y
    old = Num.precision
    Num.precision = 2 * precision + 6
    try:
        corners = [Num(c) for c in corners]
        if history is None:
            initial, fresh = _start_values(future, t0, start)
        else:
            initial, fresh = _start_values(history, t0, start)
        count = len(initial)
        if not count or count % order:
            raise ValueError(f"an equation of order {order} needs {order} values for each unknown function: y, y' and so on")
        unknowns = count // order
        if history is None:
            def turned(v):
                return [-c if (k // unknowns) % 2 else c for k, c in enumerate(_listed(v))]
            given = (lambda s: turned(future(-s))) if _is_function(future) else turned(future)
            sign = -1 if order % 2 else 1

            def backwards(s, y):
                return [sign * v for v in _listed(f(-s if s else s, _Mirrored(y)))]
            solver = _Solver(backwards, -t0 if t0 else t0, _MirroredBefore(given, count, unknowns, [-c for c in corners], future), turned(initial), order, precision, fresh)
            return finished(FunctionalSolution(solver, precision, "future"))
        if end is None:
            solver = _Solver(f, t0, _Before(history, count, unknowns, corners), initial, order, precision, fresh)
            return finished(FunctionalSolution(solver, precision, "past"))
        end = Num(end)
        if not end.is_real() or end <= t0:
            raise ValueError("the end must be after t0")
        last = _listed(future(end)) if _is_function(future) else _listed(future)
        if len(last) != count:
            raise ValueError(f"the future has {len(last)} values, but the history has {count}")
        before = _Before(history, count, unknowns, [c for c in corners if c <= t0])
        after = _Before(future, count, unknowns, [c for c in corners if c >= end])
        return FunctionalSolution(_Between(f, t0, end, before, after, initial, order, precision), precision, "both")
    finally:
        Num.precision = old


class _MirroredBefore(_Before):
    """What is given later, as a function of -t."""

    def __init__(self, given, count, unknowns, corners, future):
        super().__init__(given, count, unknowns, corners)
        self._plain = _Before(future, count, unknowns)

    def top(self, s):
        out = self._plain.top(-s)
        return [-v for v in out] if (self.count // self.unknowns) % 2 else out
