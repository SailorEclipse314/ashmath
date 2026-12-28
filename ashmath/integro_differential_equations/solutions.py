"""The solver, and the solution that it gives."""

from ..calculus.quadrature import gauss_rule
from ..calculus.roots import polyroots
from ..core.expressions import _arity, _diff, _Formula, _is_c, _K, _put, _simplify, _trace, Expr
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector
from ..integral_equations.kernels import _of_difference, _two_ends
from ..integral_equations.volterra import _lowest_terms, _plus, _times, _transformed, _turned_back
from ..measure_theory.integrating import _infinite
from .by_numbers import _OnInterval, _StepByStep

__all__ = ["IntegroDifferentialSolution", "solve_ide"]

_X = Expr("x", 0)


class _Equation:
    """The equation: y^(m) = f(t, y, y', ..., z1, z2, ...), where each z is an integral with a kernel."""

    def __init__(self, f, kernels, t0, initial, on):
        self.f, self.t0, self.initial, self.on = f, t0, initial, on
        self.count = len(initial)                         # how many functions the state has, derivatives too
        self.kernels = [self._checked(k) for k in kernels]
        wanted = 1 + self.count + len(kernels)
        if _arity(f) != wanted:
            raise ValueError(f"f must take {wanted} numbers: t, the {self.count} values that initial has, and {len(kernels)} "
                             f"integral{'s' if len(kernels) > 1 else ''}. This one takes {_arity(f)}")
        first = self.slope(t0, initial, [Num(0)] * len(kernels), probe=True)
        self.unknowns = 1 if first is None else len(first)
        if self.count % self.unknowns:
            raise ValueError(f"initial has {self.count} values, but f gives {self.unknowns} derivatives")
        self.order = self.count // self.unknowns

    def _checked(self, kernel):
        """(kernel, True if y(s) has to be multiplied with it)."""
        if isinstance(kernel, (int, float, Num)):
            c = Num(kernel)
            kernel = lambda t, s: c
        if not _is_function(kernel):
            raise TypeError("the kernel must be a function of t and s, or a list of such functions")
        n = _arity(kernel)
        if n == 2 and self.count >= 1:
            return kernel, True
        if n != 2 + self.count:
            raise ValueError(f"the kernel must be a function of t and s, or of t, s and the {self.count} values at s that initial has")
        return kernel, False

    def slope(self, t, state, z, probe=False):
        """The highest derivatives, as a list. While probing, None if they can't be worked out here."""
        try:
            v = self.f(t, *state, *z)
        except (ArithmeticError, ValueError):
            if probe:
                return None
            raise
        return [Num(c) for c in v] if isinstance(v, (Vector, list, tuple)) else [Num(v)]

    def inside(self, k, t, s, state):
        """What is integrated for the k-th integral."""
        kernel, plain = self.kernels[k]
        return Num(kernel(t, s)) * state[0] if plain else Num(kernel(t, s, *state))


class IntegroDifferentialSolution:
    """The solution of an integro-differential equation, as solve_ide gives it.

    See Also
    --------
    solve_ide : How to get one.

    Notes
    -----
    ``y(t)`` is the value at t, or a Vector for several unknown functions, and ``y.state(t)`` has the derivatives below the highest one too. ``y.formula`` is
    the formula as a function, or None if there is none.

    ``y.rates`` belongs to a formula made of powers and exponentials: the solution is a sum of parts like exp(r*t) for the numbers r in this list. It goes to
    0 if they all have a negative real part. Otherwise ``y.rates`` is None.

    Examples
    --------
    >>> y = solve_ide(lambda t, y, z: -2*y - z, lambda t, s: 1, 0, 1)
    >>> y
    <solution y(t) = exp(-t)*(1 - t)>
    >>> y(2), y.rates
    (Num('-0.135335283236613'), [Num('-1'), Num('-1')])
    >>> y.residual(2)
    Num('0')
    """

    def __init__(self, equation, tree=None, rates=None, numbers=None):
        self._equation, self._numbers, self.rates = equation, numbers, rates
        self.formula = None if tree is None else _Formula(tree, ["t"])
        self._trees = [tree]
        for _ in range(equation.order if tree is not None else 0):
            self._trees.append(_simplify(_diff(self._trees[-1], {})))
        self._names = ["t"]

    def __repr__(self):
        from ..distribution_theory.distributions import _plain
        if self.formula is None:
            return "<solution of an integro-differential equation, which can be called with a number>"
        return f"<solution y(t) = {_plain(self.formula.text)}>"

    def _full(self, t):
        """The state with all its digits."""
        e = self._equation
        t = Num(t)
        if not t.is_real() or (t < e.t0 if e.on is None else not e.on[0] <= t <= e.on[1]):
            raise ValueError("t must not be before the start" if e.on is None else "t must be in the interval of the integral")
        if self.formula is not None:
            return [Num(_Formula(tree, ["t"])(t)) for tree in self._trees[:-1]]
        return self._numbers.state(t)

    def state(self, t):
        """The list [y(t), y'(t), ...], in the same order as the initial values."""
        return [_round_to(v, max(abs(v), Num("1e-300")), 15) for v in self._full(t)]

    def __call__(self, t):
        values = self.state(t)[:self._equation.unknowns]
        return values[0] if len(values) == 1 else Vector(values)

    def residual(self, t):
        """The highest derivative minus what f gives, at t. It is about 0 if the solution is right. The derivative and the integral are worked out anew."""
        e, t = self._equation, Num(t)
        state = self._full(t)
        low, high = (e.t0, t) if e.on is None else e.on
        cuts = self._numbers.cuts(low, high) if self._numbers else [low + (high - low) * k / 4 for k in range(5)]
        cuts = sorted(set(cuts) | {t})
        x, w = gauss_rule("legendre", 30)
        z = [Num(0)] * len(e.kernels)
        for a, b in zip(cuts, cuts[1:]):
            for c, v in zip(x, w):
                s = (a + b) / 2 + (b - a) / 2 * c
                there = self._full(s)
                for k in range(len(z)):
                    z[k] += (b - a) / 2 * v * e.inside(k, t, s, there)
        right = e.slope(t, state, z)
        if self.formula is not None:
            left = [Num(_Formula(self._trees[-1], ["t"])(t))]
        else:
            left = self._numbers.highest(t)
        out = [_round_to(a - b, max(abs(a), abs(b), Num(1)), 12) for a, b in zip(left, right)]
        return out[0] if len(out) == 1 else Vector(out)


def solve_ide(f, kernel, t0, initial, on=None, conditions=None):
    """Solve an equation with derivatives of y and an integral of y: y'(t) = f(t, y(t), z(t)), where z(t) is the integral of kernel(t, s)*y(s).

    Parameters
    ----------
    f : function
        Gives the highest derivative. It takes t, then y, y' and so on up to the derivative below the highest one, and then the integral z. For several unknown
        functions it takes all of them, then all their first derivatives, and gives a Vector.
    kernel : function, number or list
        A function of t and s, with which y(s) is multiplied. For anything else, give a function of t, s and the values at s, in the same order as f takes
        them: ``kernel(t, s, y)`` is then all that is integrated. For several integrals give a list, and f takes one z for each.
    t0 : number
        Where the starting values are. The integral goes from there to t.
    initial : number or list
        y(t0), or a list of all values at t0 in the order in which f takes them.
    on : str or pair, optional
        The interval of the integral, if it has fixed ends. It must begin at t0, and the solution is for this interval.
    conditions : function, optional
        Only with ``on``: other conditions, as for solve_bvp. It takes the lists of values at the two ends, and returns a list that must be all 0. Then
        ``initial`` is only a first guess.

    Returns
    -------
    IntegroDifferentialSolution
        y, which you can call. It has a formula if f is linear with constant numbers in front of y and z, the kernel depends only on t - s, and the Laplace
        transforms are simple enough.

    Raises
    ------
    ArithmeticError
        If the solution blows up on the way, or the numbers don't settle down.
    ZeroDivisionError
        If a linear equation with fixed ends has no solution, or many.
    ValueError
        If the arguments don't fit together.

    See Also
    --------
    solve_ode : Without an integral.
    solve_volterra, solve_fredholm : Without a derivative.
    solve_fde : Fractional derivatives, which are integrals over the past too.

    Notes
    -----
    Such an equation remembers its past: how fast something changes depends on all that was before. A convolution becomes a product under the Laplace transform,
    and that gives the formulas. Otherwise y is worked out step by step with polynomials of degree 15, or for fixed ends all at once with Newton's method. The
    numbers have about 13 to 15 digits. That needs kernels that are smooth for s below t.

    Examples
    --------
    y' = 1 - (the integral of y from 0 to t), with y(0) = 0:

    >>> solve_ide(lambda t, y, z: 1 - z, 1, 0, 0)
    <solution y(t) = sin(t)>

    A population that is poisoned by its own waste, y' = y*(1 - y - z):

    >>> y = solve_ide(lambda t, y, z: y*(1 - y - z), 1, 0, 0.1)
    >>> [f"{y(t):.6f}" for t in (2, 5, 20)]
    ['0.335521', '0.172752', '0.000018']
    >>> abs(y.residual(5)) < 1e-11
    True

    Fixed ends: y' = 1 - (the integral of t*s*y(s) from 0 to 1), with y(0) = 0:

    >>> y = solve_ide(lambda t, y, z: 1 - z, lambda t, s: t*s, 0, 0, on=(0, 1))
    >>> round(y(1), 12), round(1 - Num(4)/27, 12)
    (Num('0.851851851852'), Num('0.851851851852'))
    """
    if not _is_function(f):
        raise TypeError("f must be a function, like lambda t, y, z: -y + z")
    kernels = list(kernel) if isinstance(kernel, (list, tuple)) else [kernel]
    values = list(initial) if isinstance(initial, (list, tuple, Vector)) else [initial]
    if not kernels or not values:
        raise ValueError("this needs a kernel and a starting value. Without an integral, use solve_ode")
    t0, values = Num(t0), [Num(v) for v in values]
    if not t0.is_real():
        raise ValueError("t0 must be real")
    if on is None:
        if conditions is not None:
            raise ValueError("conditions are only for an integral with fixed ends: give on= too")
        equation = _Equation(f, kernels, t0, values, None)
        found = _with_transforms(equation)
        if found is not None:
            return found
        return IntegroDifferentialSolution(equation, numbers=_StepByStep(equation))
    low, high = _two_ends(on)
    if _infinite(low) or _infinite(high):
        raise ValueError("the interval must be finite")
    if low != t0:
        raise ValueError("the interval must begin at t0")
    if conditions is not None and not _is_function(conditions):
        raise TypeError("conditions must be a function of the values at the two ends")
    equation = _Equation(f, kernels, t0, values, (low, high))
    return IntegroDifferentialSolution(equation, numbers=_OnInterval(equation, conditions))


# ---------------------------------------------------------------------------
# With Laplace transforms
# ---------------------------------------------------------------------------

def _linear_parts(tree, count):
    """(what is left if variables 1 to count are 0, the constant numbers in front of them), or None if the formula isn't of this kind."""
    numbers = []
    for k in range(1, count + 1):
        c = _simplify(_diff(tree, {}, k))
        if not _is_c(c):
            c = _constant_value(c)
            if c is None:
                return None
            numbers.append(c)
        else:
            numbers.append(Num(c.args[0]))
    try:
        return _simplify(_put(tree, [_X] + [_K(0)] * count, {})), numbers
    except (ArithmeticError, ValueError):
        return None


def _constant_value(t):
    """The number that a formula without variables stands for, such as sqrt(2), or None."""
    from ..distribution_theory.smoothness import _variables
    if _variables(t):
        return None
    return Num(_Formula(t, [])())


def _power(k):
    """s**k as a polynomial in sqrt(s)."""
    return [Num(0)] * (2 * k) + [Num(1)]


def _with_transforms(e):
    """The solution as a formula, or None."""
    if e.unknowns != 1 or not all(plain for _, plain in e.kernels):
        return None
    tree = _trace(e.f)[0]
    parts = None if tree is None else _linear_parts(tree, e.count + len(e.kernels))
    if parts is None:
        return None
    own, numbers = parts
    m, start = e.order, e.initial
    if e.t0:
        own = _simplify(_put(own, [_X + _K(e.t0)], {}))
    top, below = ([Num(0)], [Num(1)]) if _is_c(own, 0) else _transformed(own) or (None, None)
    if top is None:
        return None
    # Y*(s**m - sum of c*s**k - sum of c*K) = G + what the starting values give
    first, whole = [Num(0)], _power(m)
    for j in range(m):
        first = _plus(first, _power(m - 1 - j), start[j])
    for k in range(m):
        whole = _plus(whole, _power(k), -numbers[k])
        for j in range(k):
            first = _plus(first, _power(k - 1 - j), -numbers[k] * start[j])
    bottom = [Num(1)]                                     # whole/bottom is what Y is multiplied with
    for (kernel, _), c in zip(e.kernels, numbers[m:]):
        k = _of_difference(_trace(kernel)[0])
        K = None if k is None else _transformed(k)
        if K is None:
            return None
        whole, bottom = _plus(_times(whole, K[1]), _times(bottom, K[0]), -c), _times(bottom, K[1])
    top = _times(_plus(top, _times(first, below)), bottom)
    below = _times(below, whole)
    try:
        y = _turned_back(top, below)
    except (ArithmeticError, ValueError):
        return None
    if y is None:
        return None
    a, b = _lowest_terms(top, below)
    rates = None
    if not any(a[1::2]) and not any(b[1::2]):
        rates = sorted((_round_to(r, max(abs(r), Num(1)), 15) + 0 for r in polyroots(b[::2][::-1])), key=lambda r: (-r.real, r.imag)) if len(b) > 1 else []
    out = IntegroDifferentialSolution(e, _simplify(_put(y, [_X - _K(e.t0)], {})) if e.t0 else y, rates)
    try:
        good = all(abs(out.residual(e.t0 + Num(p))) < Num("1e-9") for p in ("0.37", "0.83"))
    except (ArithmeticError, ValueError):
        return None
    return out if good else None
