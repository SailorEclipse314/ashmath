"""Solving differential-algebraic equations, and what you can do with the solution."""

from ..core.dual import _dual, _Dual, _times
from ..core.expressions import _CantWrite, Expr
from ..core.num import Num
from ..core.precision import _round_to
from ..core.state import _wanted
from ..core.vector import Vector
from ..delay_differential_equations.stepping import _checked_digits
from .stepping import _Stepper
from .systems import DAE

__all__ = ["DAESolution", "solve_dae"]


class _Part:
    """One unknown function of a solution."""

    _names = ("t",)

    def __init__(self, solution, k, order, name):
        self._solution, self._k, self._order, self.__name__ = solution, k, order, name

    def __repr__(self):
        return f"<{self.__name__}(t) of {self._solution!r}>"

    def __call__(self, t):
        return self._solution._any(t, self._k, self._order)


class DAESolution:
    """The solution of differential-algebraic equations, as solve_dae gives it.

    See Also
    --------
    solve_dae : How to get one.

    Notes
    -----
    ``y(t)`` has the values of all unknown functions at t, as a Vector, or as a number if there is only one. ``y["x"]`` is the one with that name, as a function that
    you can give to integral, find_root, derivative and Plot. More steps are made when you ask for a later time, or for one before t0. ``y.start`` has the values at t0, and
    ``y.dae`` the equations.

    Examples
    --------
    >>> y = solve_dae(lambda t, x, z, dx, dz: [dx - z, x + z - 1], 0, [0])
    >>> y
    <solution of a DAE for x, z of index 1 from t = 0 on>
    >>> y.start
    {'x': 0, 'z': 1, 'dx': 1}
    >>> y["z"](1), y.slope(1)
    (0.367879441171442, Vector(0.367879441171442, -0.367879441171442))
    >>> find_root(lambda t: y["x"](t) - 0.5, (0, 2), precision=12)
    0.69314718056
    """

    def __init__(self, dae, structure, t0, z, precision, again):
        self.dae, self._structure, self._t0, self._z, self._precision, self._again = dae, structure, t0, z, precision, again
        self._sides, self._more, self._last = {}, None, None

    def __repr__(self):
        return f"<solution of a DAE for {', '.join(self.dae.names)} of index {self.dae.index} from t = {_round_to(self._t0, abs(self._t0) + 1, 6)} on>"

    @property
    def start(self):
        """All values at t0, by their names."""
        return self.state(self._t0)

    def _full(self, t):
        """(all values at t, their sizes), with all digits that there are."""
        if self._last is not None and self._last[0] == t:
            return self._last[1]
        old, Num.precision = Num.precision, self._precision + 20
        try:
            sign = 1 if t >= self._t0 else -1
            if sign not in self._sides:
                self._sides[sign] = _Stepper(self._structure, self._t0, self._z, self._precision, sign)
            out = (self._z, [abs(v) for v in self._z]) if t == self._t0 else self._sides[sign].at(t)
        finally:
            Num.precision = old
        self._last = t, out
        return out

    def _number(self, t, k, order):
        """(the derivative of this order of unknown number k at t, its size)."""
        S = self._structure
        z, sizes = self._full(t)
        if order <= S.d[k]:
            place = S.place[1 + k + S.n * order]
            return z[place], sizes[place]
        old, Num.precision = Num.precision, self._precision + 20
        try:
            out = S.higher(t, z, order - S.d[k])[-1][k]
        finally:
            Num.precision = old
        return out, abs(out)

    def _any(self, t, k, order):
        """Values that derivative() can use."""
        if isinstance(t, Expr):
            raise _CantWrite                               # there is no formula
        more = _wanted[0]
        if more and more > self._precision and self._again is not None:
            if self._more is None or self._more._precision < more:
                self._more = self._again(min(more, 200))
                self._more._again = None
            return self._more._any(t, k, order)
        if isinstance(t, _Dual):
            return _dual(t.tag, self._any(t.val, k, order), _times(self._any(t.val, k, order + 1), t.eps))
        t = Num(t)
        if not t.is_real():
            raise ValueError("t must be real")
        v, size = self._number(t, k, order)
        return _round_to(v, max(abs(v), size, Num(10) ** -300), self._precision)

    def __call__(self, t):
        return self._one([self._any(t, k, 0) for k in range(self._structure.n)])

    def _one(self, values):
        return values[0] if len(values) == 1 else Vector(values)

    def __getitem__(self, name):
        S = self._structure
        if name in S.names[1:]:
            v = S.names.index(name) - 1
            return _Part(self, v % S.n, v // S.n, name)
        raise KeyError(f"there is no {name} here, only {', '.join(S.names[1:])}")

    def slope(self, t, order=1):
        """The derivatives at t, or higher ones. They come from the equations, so they have as many digits as the values.

        >>> y = solve_dae(lambda t, x, z, dx, dz: [dx - z, x - t**4], 0)
        >>> y.slope(2), y.slope(2, 3)
        (Vector(32, 48), Vector(48, 24))
        """
        if not isinstance(order, int) or isinstance(order, bool) or order < 0:
            raise ValueError("order must be a whole number, 0 or more")
        return self._one([self._any(t, k, order) for k in range(self._structure.n)])

    def state(self, t):
        """All values at t by their names, with the derivatives that the equations use.

        >>> solve_dae(lambda t, x, z, dx, dz: [dx - z, x - t**4], 0).state(2)
        {'x': 16, 'z': 32, 'dx': 32}
        """
        S = self._structure
        return {S.name(v): self._any(t, (v - 1) % S.n, (v - 1) // S.n) for v in sorted(S.vars)}


def solve_dae(f, t0, start=None, near=None, precision=15):
    """Solve differential-algebraic equations, where some equations have no derivatives.

    Parameters
    ----------
    f : function or DAE
        It gives a list of everything that must be 0. It takes t, then the unknown functions, then their first derivatives, then the second ones and so on.
        It must be a formula, without if statements.
    t0 : number
        Where the solution starts.
    start : list or dict, optional
        The starting values. Either a list in the order of f's inputs, or a dict with their names. Leave out what you don't know, or put None there in a list. What follows
        from the equations is found, and there is an error if values don't fit or are missing.
    near : list or dict, optional
        Where to look for the values that you didn't give, if there are several solutions.
    precision : int, optional
        How many significant digits you want.

    Returns
    -------
    DAESolution
        The solution, which you can call.

    Raises
    ------
    ValueError
        If the starting values don't fit, there are too few of them, or the equations don't determine the solution.
    TypeError
        If f isn't a function.
    ArithmeticError
        When you call the solution past a point where it ends.

    See Also
    --------
    DAE : The index, hidden conditions, and starting values that fit.
    LinearDAE : For E x' = A x + push(t).
    solve_pdae : If the unknown functions depend on a place too.
    solve_ode : If every equation says what a derivative is.

    Notes
    -----
    Equations are differentiated until all derivatives are known, for any index. In each step as many unknowns as there are free starting values are followed with Radau's method,
    which is also good for stiff equations. All others come from the equations and their derivatives. So nothing drifts away from the conditions, also after a long time.

    How far the equations are off between the points of a step decides how long it is. The last one or two digits can be wrong after a long time, and more of them in chaos.
    A larger precision tells.

    Examples
    --------
    x' = z, where z must always be 1 - x:

    >>> y = solve_dae(lambda t, x, z, dx, dz: [dx - z, x + z - 1], 0, [0])
    >>> y(1)
    Vector(0.632120558828558, 0.367879441171442)

    A pendulum of length 1 in x and y. L is the force along it, and it follows from the rest:

    >>> pendulum = lambda t, x, y, L, dx, dy, dL, ddx, ddy, ddL: [ddx + L*x, ddy + L*y + 9.81, x**2 + y**2 - 1]
    >>> y = solve_dae(pendulum, 0, {"x": 1, "y": 0, "dy": 0})
    >>> y(1)
    Vector(-0.986291751131875, -0.165010853125541, 4.85626940748468)

    Robertson's chemical reaction, which is very stiff. The amounts always add up to 1:

    >>> y = solve_dae(lambda t, a, b, c, da, db, dc: [da + 0.04*a - 10**4*b*c, db - 0.04*a + 10**4*b*c + 3*10**7*b**2, a + b + c - 1], 0, [1, 0], precision=10)
    >>> y(40)
    Vector(0.7158270687, 0.000009185534765, 0.2841637457)
    """
    precision, dae = _checked_digits(precision), f if isinstance(f, DAE) else None
    if isinstance(t0, Expr):
        raise _CantWrite
    old = Num.precision
    Num.precision = precision + 20
    try:
        dae = dae or DAE(f)
        structure, z = dae._started(t0, start, near, precision)
        t0 = Num(t0)
    finally:
        Num.precision = old
    found = dict(zip(map(structure.name, structure.vars), z))

    def again(digits):
        # the same solution: what was found is now a hint
        hints = {name: v for name, v in found.items() if name in structure.names}
        return solve_dae(dae, t0, start, hints, digits)
    return DAESolution(dae, structure, t0, z, precision, again)
