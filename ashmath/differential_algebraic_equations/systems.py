"""Differential-algebraic equations themselves: their index, their hidden conditions, and forms with a smaller index."""

from ..core.expressions import _arity, _evaluate, _Formula, _put, _simplify, _var_names, Expr
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector
from ..probability_theory.formulas import _ids
from ..stochastic_calculus.ito_formulas import _traced
from .starting import _consistent, _read
from .structure import _Structure

__all__ = ["DAE"]


def _formulas_of(f):
    """(the equations as formulas, the names of f's inputs)."""
    if isinstance(f, _Equations):
        return f.trees, f._names
    if not _is_function(f):
        raise TypeError("the equations must be a function, like lambda t, x, z, dx, dz: [dx - z, x + z - 1]")
    count = _arity(f)
    trees = _traced(f, count, "the equations")
    trees = trees if isinstance(trees, list) else [trees]
    n = len(trees)
    if any(isinstance(t, list) for t in trees):
        raise ValueError("the function must give a list of what is 0, one for each equation")
    if (count - 1) % n or count < 1 + n:
        raise ValueError(f"with {n} equation{'s' * (n > 1)} the function must take t, {n} unknown{'s' * (n > 1)}, then their derivatives. It takes {count} numbers")
    return trees, _var_names(f)


class _Equations:
    """Formulas as a function that DAE takes."""

    def __init__(self, trees, names):
        self.trees, self._names = trees, names

    def __call__(self, *x):
        memo = {}
        return [_evaluate(t, list(x), memo) for t in self.trees]


class DAE:
    """Differential-algebraic equations: some have derivatives, and others only say how the unknown functions belong together.

    Parameters
    ----------
    f : function
        It gives a list of everything that must be 0, one for each unknown function. It takes t, then the unknown functions, then their first derivatives, then the
        second ones and so on, as far as you need them. It must be a formula, without if statements.

    Raises
    ------
    ValueError
        If the numbers of equations and inputs don't fit, or the equations don't determine the solution.
    TypeError
        If f isn't a function.

    See Also
    --------
    solve_dae : The solutions.
    LinearDAE : For E x' = A x + push(t).
    solve_ode : If every equation says what a derivative is.
    Lagrangian : Mechanics with constraints.

    Notes
    -----
    A pendulum of length 1 obeys x'' = -L x, y'' = -L y - g and x**2 + y**2 = 1. No equation says what L' is. To find it, some equations must be differentiated. The
    index says how many times, until all derivatives are known. It is 0 for ordinary differential equations. Above 1 there are hidden conditions, such as 2 x x' + 2 y y' = 0,
    which the starting values must obey too.

    The index is found from which derivatives are in which equation, by Pryce's method. Where the highest derivatives cancel, equations are combined first.
    In rare cases the number is larger than what other definitions of the index give. `LinearDAE.index` is exact.

    Examples
    --------
    >>> pendulum = DAE(lambda t, x, y, L, dx, dy, dL, ddx, ddy, ddL: [ddx + L*x, ddy + L*y + 9.81, x**2 + y**2 - 1])
    >>> pendulum
    <DAE for x, y, L: index 3, 2 free starting values>
    >>> pendulum.differentiated
    [0, 0, 2]
    >>> pendulum.hidden_conditions()
    [lambda x, y, dx, dy: 2*x*dx + 2*y*dy, lambda x, y, dx, dy, ddx, ddy: 2*dx**2 + 2*dy**2 + 2*x*ddx + 2*y*ddy]
    >>> pendulum.consistent(0, {"x": 1, "y": 0, "dy": 2})
    {'x': 1, 'y': 0, 'L': 4, 'dx': 0, 'dy': 2, 'ddx': -4, 'ddy': -9.81}

    A circuit where the voltage v at a capacitor is given. The current needs one derivative of it:

    >>> DAE(lambda t, v, i, dv, di: [i - 2*dv, v - sin(t)]).index
    2
    """

    def __init__(self, f):
        self._f, self._ready = f, {}
        self._structure(Num.precision)

    def _structure(self, digits):
        """What is known about the equations. Numbers that f works out for itself need as many digits."""
        digits = max(digits, 50)
        for known, s in self._ready.items():
            if known >= digits:
                return s
        old = Num.precision
        Num.precision = digits
        try:
            trees, names = _formulas_of(self._f)
            self._ready[digits] = _Structure(trees, names)
        finally:
            Num.precision = old
        return self._ready[digits]

    @property
    def _known(self):
        return self._ready[min(self._ready)]

    def __repr__(self):
        S = self._known
        return f"<DAE for {', '.join(self.names)}: index {S.index}, {S.freedom} free starting value{'s' * (S.freedom != 1)}>"

    @property
    def names(self):
        """The names of the unknown functions."""
        S = self._known
        return list(S.names[1:1 + S.n])

    @property
    def index(self):
        """How many times equations must be differentiated until all derivatives are known."""
        return self._known.index

    @property
    def freedom(self):
        """How many starting values can be chosen. The others follow from them."""
        return self._known.freedom

    @property
    def differentiated(self):
        """How many times each equation must be differentiated to find the highest derivatives of the unknown functions, as a list. Those without a derivative at all, like L for the
        pendulum, need one more time for their first one."""
        S = self._known
        return [a + b for a, b in zip(S.c, S.depth)]

    def _shown(self, tree):
        """The formula as a function of only what is in it."""
        S, tree = self._known, _simplify(tree)
        ids = sorted(_ids(tree))
        places = [Expr("x", ids.index(v)) if v in ids else None for v in range(1 + max(ids, default=0))]
        return _Formula(_put(tree, places, {}) if ids else tree, [S.name(v) for v in ids] or ["t"])

    def equations(self):
        """What must be 0, as a list of formulas.

        >>> DAE(lambda t, x, z, dx, dz: [dx - z, x + z - sin(t)]).equations()
        [lambda z, dx: dx - z, lambda t, x, z: x + z - sin(t)]
        """
        return [self._shown(t) for t in self._known.given]

    def hidden_conditions(self):
        """What must be 0 too, because it follows from derivatives or combinations of the equations: a list of formulas. The starting values must obey them all.

        >>> DAE(lambda t, x, z, dx, dz: [dx - z, x - t**2]).hidden_conditions()
        [lambda t, dx: dx - 2*t]

        A derivative that isn't in the function gets a name like x_tt:

        >>> DAE(lambda t, x, y, z, dx, dy, dz: [dx - y, dy - z, x - sin(t)]).hidden_conditions()[-1]
        lambda t, x_tt: x_tt + sin(t)
        """
        S = self._known
        return [self._shown(S.derived(i, k)) for i, k in S.levels if k or i in S.changed]

    def _started(self, t0, start, near, digits):
        """(the structure, z at t0)."""
        S = self._structure(Num.precision)
        t0 = Num(t0)
        if not t0.is_real():
            raise ValueError("t0 must be real")
        return S, _consistent(S, t0, _read(start, S, "start"), _read(near, S, "near"), digits)

    def consistent(self, t0, start=None, near=None, precision=15):
        """Starting values that obey all equations and hidden conditions.

        Parameters
        ----------
        t0 : number
            The time.
        start : list or dict, optional
            What you choose. Either a list in the order of f's inputs, with None for what you don't know, or a dict with their names. It must be as many values as `freedom` says.
            More are fine if they fit.
        near : list or dict, optional
            Where to look for the others, if there are several solutions.
        precision : int, optional
            How many digits you want.

        Returns
        -------
        dict
            The values of f's inputs without t, and of higher derivatives that are needed. Derivatives that the equations don't give at once are left out.

        Raises
        ------
        ValueError
            If the values don't fit, or if there are too few of them.

        Examples
        --------
        >>> D = DAE(lambda t, x, z, dx, dz: [dx - z, z**2 + x**2 - 25])
        >>> D.consistent(0, [3], near={"z": 5})
        {'x': 3, 'z': 4, 'dx': 4}
        >>> D.consistent(0, [3], near={"z": -5})
        {'x': 3, 'z': -4, 'dx': -4}
        """
        old = Num.precision
        Num.precision = precision + 20
        try:
            S, z = self._started(t0, start, near, precision)
        finally:
            Num.precision = old
        size = max([abs(v) for v in z] + [Num(1)])
        return {S.name(v): _round_to(z[S.place[v]], size, precision) for v in sorted(S.vars)}

    def reduced(self, t0, start=None, near=None):
        """The same with index 1 or 0: the equations together with their derivatives, where some derivatives become unknown functions of their own (dummy derivatives).

        Which ones depends on the place, so it is good near the solution that starts at t0. start and near are as for `consistent`.

        >>> pendulum = DAE(lambda t, x, y, L, dx, dy, dL, ddx, ddy, ddL: [ddx + L*x, ddy + L*y + 9.81, x**2 + y**2 - 1])
        >>> easier = pendulum.reduced(0, {"x": 1, "y": 0, "dy": 0})
        >>> easier
        <DAE for x, y, L, dx, dy, ddx: index 1, 2 free starting values>
        """
        from .stepping import _Stepper
        old = Num.precision
        Num.precision = 35
        try:
            S, z = self._started(t0, start, near, 15)
            states = _Stepper(S, Num(t0), z, 15, 1).choose(Num(t0), z)
        finally:
            Num.precision = old
        gone = {S.after[k] for k in states if S.after[k] not in states}
        kept = sorted(v for k, v in enumerate(S.vars) if k not in gone)
        m, new = len(kept), [None] * S.width
        new[0] = Expr("x", 0)
        for place, v in enumerate(kept, 1):
            new[v] = Expr("x", place)
        extra = []
        for k in states:
            slope = Expr("x", new[S.vars[k]].args[0] + m)
            a = S.vars[S.after[k]]
            if S.after[k] in gone:
                new[a] = slope
            else:
                extra.append(new[a] - slope)
        trees = [_put(S.derived(i, k), new[:1 + max(_ids(S.derived(i, k)), default=0)], {}) for i, k in S.levels]
        names = [S.name(v) for v in kept]
        slopes = [f"{name}_t" for name in names]
        return DAE(_Equations(trees + extra, [S.names[0]] + names + slopes))

    @classmethod
    def from_lagrangian(cls, L, constants=None):
        """The equations of motion of a `Lagrangian`, with its constraints and the multipliers that hold them. constants are the values of its constants.

        >>> x, y = UnknownFunction("x", "t"), UnknownFunction("y", "t")
        >>> L = Lagrangian(lambda t, g: (derivative(x)(t)**2 + derivative(y)(t)**2)/2 - g*y(t), zero=lambda t: x(t)**2 + y(t)**2 - 1)
        >>> D = DAE.from_lagrangian(L, {"g": 9.81})
        >>> D
        <DAE for x, y, mu: index 3, 2 free starting values>
        >>> solve_dae(D, 0, {"x": 1, "y": 0, "dx": 0, "dy": 0})(1)
        Vector(-0.986291751131875, -0.165010853125541, -2.42813470374234)
        """
        names, m = L.names + L._multipliers, len(L.names)
        n = len(names)
        # _numbered puts the coordinates in 1 to m and the velocities after that. Here come the accelerations and then the multipliers
        more = {L._piece(name, 2).key: Expr("x", 1 + 2 * m + k) for k, name in enumerate(L.names)}
        more.update({L._multiplier(name).key: Expr("x", 1 + 3 * m + k) for k, name in enumerate(L._multipliers)})
        number = L._numbered(constants, more)
        places = [Expr("x", 0)] + [Expr("x", 1 + k + order * n) for order in range(3) for k in range(m)] + [Expr("x", 1 + k) for k in range(m, n)]
        trees = [_put(number(t), places, {}) for t in L._trees() + L._zero + L._rolling]
        inputs = [L._action.names[L._t]] + names + ["d" + v for v in names] + ["dd" + v for v in names]
        return cls(_Equations(trees, inputs))
