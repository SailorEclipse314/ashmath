"""Derivatives and partial derivatives that print as formulas."""

from ..core.state import _tracing, _WithUnits
from ..core.functions import _SLOPES
from ..core.num import Num
from ..core.dual import _Dual, _split
from ..core.expressions import Expr, _arity, _SPECIAL_SLOPES, _unknown_value, _NAMES, _CantWrite, _diff, _Formula, _simplify, _trace, _var_names
from ..core.vector import Vector, _is_function, _vector_function_of
from ..core.matrix import Matrix

__all__ = ["UnknownFunction", "derivative", "formula", "partial", "jacobian", "hessian"]


class UnknownFunction:
    """A function that hasn't been chosen yet, to use inside formulas.

    Parameters
    ----------
    name : str
        Its name in the formulas.
    variables : str, optional
        The names of its variables, like "x, t".

    Raises
    ------
    ValueError
        If the name can't be used, or already means something in ashmath.

    See Also
    --------
    derivative, partial : Its derivatives.
    euler_lagrange : The equation for the function that makes an integral smallest.
    Metric : Curvature with unknown functions in it.

    Notes
    -----
    If a is an UnknownFunction, derivative(a)(t) is its derivative at t, and derivative(a, 2)(t) the
    second one. With several variables, use partial(u, "x").

    It works in derivative, partial, formula, gradient and so on, and in Metric, TensorField, Curve,
    Surface and differential forms. A formula f with a in it has f.replace(a=...), which puts a real
    function in its place.

    It has no values until you replace it: a(2) raises a ValueError, and so do integral, find_root and
    others that need numbers. Unknown functions with the same name are the same function.

    Examples
    --------
    >>> a = UnknownFunction("a")
    >>> f = derivative(lambda t: a(t)**2)
    >>> f
    lambda t: 2*a(t)*derivative(a)(t)
    >>> f.replace(a=lambda t: t**3)
    lambda t: 6*t**5

    With two variables:

    >>> u = UnknownFunction("u", "x, t")
    >>> partial(u, "x")
    lambda x, t: partial(u, "x")(x, t)
    >>> partial(lambda x, t: u(x - 3*t, 0), "t")
    lambda x, t: -3*partial(u, "x")(x - 3*t, 0)
    """

    def __init__(self, name, variables="x"):
        names = variables.replace(",", " ").split() if isinstance(variables, str) else list(variables)
        for word in [name] + names:
            if not isinstance(word, str) or not word.isidentifier():
                raise ValueError(f"{word!r} can't be a name, use something like 'a'")
        if name in _NAMES or name in _SLOPES or name in _SPECIAL_SLOPES:
            raise ValueError(f"{name} already means something in ashmath, so choose another name")
        if not names or len(set(names)) != len(names):
            raise ValueError("the variables need different names, like 'x, t'")
        self.name, self._names = name, names

    def __call__(self, *x):
        if len(x) != len(self._names):
            raise TypeError(f"{self.name} takes {len(self._names)} "
                            f"number{'s' if len(self._names) > 1 else ''}, not {len(x)}")
        x = [v if isinstance(v, (_Dual, Expr)) else Num(v) for v in x]
        return _unknown_value(self.name, tuple(self._names), (0,) * len(x), x)

    def __repr__(self):
        return f"UnknownFunction({self.name!r}, {', '.join(self._names)!r})"


def derivative(f, n=1):
    """The derivative of a function, as a new function you can call and print.

    Parameters
    ----------
    f : function
        A function of one variable. It can use ``+ - * / **``, abs and the functions in ashmath. It can
        also be a VectorFunction or a Polynomial.
    n : int, optional
        Which derivative: 2 for the second one. 0 gives f itself.

    Returns
    -------
    function
        The n-th derivative of f. It prints as a formula.

    Raises
    ------
    TypeError
        If f isn't a function, or has several variables.
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    partial : Derivatives of functions of several variables.
    reverse_gradient : The slopes at one place by very many variables.
    antiderivative : The opposite.
    taylor : All derivatives at one point, as a polynomial.
    difference : f(x + 1) - f(x), and other steps.

    Notes
    -----
    The derivative is exact. It comes from the rules of calculus and not from small steps.

    If f has an if statement or a comparison on x, the derivative still works and is still exact, but
    it can't be printed as one formula. Complex numbers work too.

    `find_root`, `minimize`, `integral`, `nsum` and solving matrices also work inside f, and their answers
    keep their slopes. Then there is no formula either, only values.

    Numbers with units work: a length by a time gives a speed. A derivative by a temperature is per
    kelvin, and one by an angle per radian.

    Examples
    --------
    >>> f = lambda x: x**2 * sin(x)
    >>> df = derivative(f)
    >>> df
    lambda x: x**2*cos(x) + 2*x*sin(x)
    >>> df(3)
    -8.0632124210448057828396863357326900424615122840267
    >>> derivative(f, 2)
    lambda x: 4*x*cos(x) - x**2*sin(x) + 2*sin(x)
    >>> derivative(Vector(cos, sin))
    lambda x: Vector(-sin(x), cos(x))

    The speed after falling for 3 s:

    >>> speed = derivative(lambda t: Quantity("9.8 m/s^2")*t**2/2)
    >>> speed
    lambda t: Quantity('9.8 m/s^2')*t
    >>> speed(Quantity("3 s"))
    Quantity('29.4 m/s')
    """
    if not callable(f):
        raise TypeError("derivative() needs a function, like derivative(sin)")
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a whole number, 0 or more")
    if n == 0:
        return f
    vector = _vector_function_of(f)
    if vector is not None:                 # a vector function: part by part
        return vector.derivative(n)
    tree, var = _trace(f)
    why = _trace.why if tree is None else None
    if tree is not None:
        if len(var) != 1:
            raise TypeError(f"f has {len(var)} variables; use partial() to say "
                            f"which one to take the derivative for")
        try:
            for _ in range(n):
                tree = _simplify(_diff(tree, {}))
            return _Formula(tree, var, _repeated(f, n))
        except _CantWrite as problem:
            why = str(problem)
    return _Unprintable(_repeated(f, n),   # can't be written as a formula
                        getattr(f, "__name__", "f"), f"derivative {n}", why)


def formula(f):
    """Turn a Python function into a formula you can print.

    Parameters
    ----------
    f : function
        A function of one or more variables.

    Returns
    -------
    function
        The same function, simplified. It prints as a formula.

    Raises
    ------
    ValueError
        If f can't be written as one formula, for example because it has an if statement.

    See Also
    --------
    derivative : Its answers print as formulas too.

    Examples
    --------
    >>> formula(lambda x: x*x + x*x)
    lambda x: 2*x**2
    >>> formula(lambda x, y: (x + y)/(x + y)**2)
    lambda x, y: 1/(x + y)
    """
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: "
                         f"{_trace.why}")
    return _Formula(_simplify(tree), var)


def _repeated(f, n):
    """The n-th derivative's values, without a formula."""
    for _ in range(n):
        f = _derivative_once(f)
    return f


def _derivative_once(f):
    """The derivative's values, by automatic differentiation (no formula)."""
    def df(x):
        _Dual.count += 1
        tag = _Dual.count
        if not isinstance(x, (_Dual, _WithUnits)):
            x = Num(x)
        y = f(_nudged(x, tag))
        if isinstance(x, _WithUnits) or isinstance(y, _WithUnits):
            return _slope_with_units(y, x, tag)
        if isinstance(y, Vector):          # a vector function
            return Vector([_slope_of(c, tag) for c in y])
        return _slope_of(y, tag)
    name = getattr(f, "__name__", "f")
    df.__name__ = df.__qualname__ = name + "'"
    return df


def _nudged(x, tag):
    """x + eps, for the derivative with this tag."""
    if isinstance(x, _WithUnits):
        return x._as_variable()._with(lambda value: _Dual(tag, value, Num(1)))
    return _Dual(tag, x, Num(1))


def _slope_with_units(y, x, tag):
    """The derivative part of y, in the unit of y divided by that of x."""
    def slope(value):
        if isinstance(value, Vector):
            return Vector([_slope_of(c, tag) for c in value])
        return _slope_of(value, tag)
    top = y._with(slope) if isinstance(y, _WithUnits) else slope(y)
    return top / x._one_of_it() if isinstance(x, _WithUnits) else top


def _value_and_slope(f, x):
    """f(x) and f'(x) together, for a number x: quicker than one at a time."""
    _Dual.count += 1
    tag = _Dual.count
    y = f(_Dual(tag, x, Num(1)))
    return Num(_split(y, tag)[0]), _slope_of(y, tag)


def partial(f, *wrt):
    """A partial derivative of a function of several variables.

    Parameters
    ----------
    f : function
        A function of several variables.
    *wrt : str or int
        The variables to take the derivative by, in order. Name each as written in f, or give its
        position, 0 for the first.

    Returns
    -------
    function
        The partial derivative, a function of all of f's variables. It prints as a formula.

    Raises
    ------
    TypeError
        If f isn't a function, or you don't say which variable.
    ValueError
        If a name isn't one of the variables.

    See Also
    --------
    derivative : For functions of one variable.
    gradient : All first partial derivatives.
    hessian : All second partial derivatives.

    Notes
    -----
    As with derivative, a function with an if statement on its variables still works but can't be
    printed. Numbers with units work too.

    Examples
    --------
    >>> f = lambda x, y: x**2 * y + sin(x*y)
    >>> partial(f, "x")
    lambda x, y: 2*x*y + y*cos(x*y)
    >>> partial(f, "y")
    lambda x, y: x**2 + x*cos(x*y)
    >>> partial(f, "x")(1, 0)
    0

    First by x, then by y:

    >>> partial(f, "x", "y")
    lambda x, y: 2*x - x*y*sin(x*y) + cos(x*y)
    """
    if not callable(f):
        raise TypeError("partial() needs a function, like partial(f, 'x')")
    if not wrt:
        raise TypeError("say which variable, like partial(f, 'x')")
    code = getattr(f, "__code__", None)
    if isinstance(f, _Formula):
        names = list(f.vars)
    elif isinstance(f, _Unprintable):
        names = f._names
    elif getattr(f, "_names", None) is not None:
        names = list(f._names)
    elif code is not None:
        names = list(code.co_varnames[:code.co_argcount])
    else:
        names = ["x"]
    shown = _var_names(f) if not isinstance(f, (_Formula, _Unprintable)) else names
    order = []
    for w in wrt:
        if isinstance(w, int) and not isinstance(w, bool) and 0 <= w < len(names):
            order.append(w)
        elif isinstance(w, str) and w in names:
            order.append(names.index(w))
        elif isinstance(w, str) and w in shown:
            order.append(shown.index(w))
        else:
            raise ValueError(f"{w!r} isn't one of the variables {names}")
    def by_values():
        g = f
        for k in order:
            g = _partial_once(g, k)
        return g
    label = "partial derivative by " + ", ".join(shown[k] for k in order)
    tree, var = _trace(f)
    why = _trace.why if tree is None else None
    if tree is not None:
        try:
            for k in order:
                tree = _simplify(_diff(tree, {}, k))
            return _Formula(tree, var, by_values())
        except _CantWrite as problem:
            why = str(problem)
    g = by_values()                        # can't be written as a formula
    result = _Unprintable(g, getattr(f, "__name__", "f"), label, why)
    result._names = names
    return result


def _partial_once(f, k):
    """Values of the partial derivative by variable k (no formula)."""
    def df(*x):
        _Dual.count += 1
        tag = _Dual.count
        x = [v if isinstance(v, (_Dual, _WithUnits)) else Num(v) for v in x]
        y = f(*[_nudged(v, tag) if i == k else v for i, v in enumerate(x)])
        if isinstance(x[k], _WithUnits) or isinstance(y, _WithUnits):
            return _slope_with_units(y, x[k], tag)
        if isinstance(y, _Dual) and y.tag == tag:
            slope = y.eps
        elif isinstance(y, (_Dual, Num, int, float, complex)):
            slope = 0
        else:
            raise TypeError("the function must return a number")
        return slope if isinstance(slope, (_Dual, Num)) else Num(slope)
    return df


def _slope_of(y, tag):
    """The derivative part of f's answer y, for the derivative with this tag."""
    if isinstance(y, _Dual) and y.tag == tag:
        slope = y.eps
    elif isinstance(y, (_Dual, Num, int, float, complex)):
        slope = 0                          # f doesn't change with x
    else:
        raise TypeError("the function must return a number")
    return slope if isinstance(slope, (_Dual, Num)) else Num(slope)


class _Unprintable:
    """A derivative that works but has no single formula."""

    def __init__(self, function, name, n, why):
        self._function, self._name, self._n, self._why = function, name, n, why
        self._names = ["x"]

    def __call__(self, *x):
        return self._function(*x)

    def __repr__(self):
        return (f"<{self._n} of {self._name}: no single formula, "
                f"because {self._why}>")


class _MatrixFormula:
    """A matrix of formulas (like a Jacobian): call it to get a Matrix."""

    def __init__(self, rows, names):
        self.rows, self.names = rows, names

    def __call__(self, *x):
        if len(x) == 1 and isinstance(x[0], Vector):
            x = tuple(x[0])
        return Matrix([[f(*x) for f in r] for r in self.rows])

    def __repr__(self):
        def text(f):
            return f.text if isinstance(f, _Formula) else "<no formula>"
        return (f"lambda {', '.join(self.names)}: Matrix([" +
                ", ".join("[" + ", ".join(text(f) for f in r) + "]" for r in self.rows) + "])")

    __str__ = __repr__


def jacobian(F):
    """The Jacobian matrix: all first partial derivatives of a vector field.

    Parameters
    ----------
    F : VectorField or function
        A vector field, or a function that returns a Vector.

    Returns
    -------
    function
        A function of the same variables that gives a Matrix. Row i holds the partial derivatives of
        part i.

    Raises
    ------
    TypeError
        If F isn't a vector field or a function that returns a Vector.

    See Also
    --------
    gradient : For a function that returns a number.
    hessian : Second partial derivatives.
    det : The Jacobian determinant is det(J(x, y)).

    Examples
    --------
    >>> J = jacobian(Vector(lambda x, y: x*y, lambda x, y: x + y**2))
    >>> J
    lambda x, y: Matrix([[y, x], [1, 2*y]])
    >>> J(1, 2)
    Matrix([[2, 1],
            [1, 4]])
    """
    from .vector_calculus import _n_part, _vector_field_of
    field = _vector_field_of(F)
    if field is None and _is_function(F) and _arity(F) >= 1:
        # a function of n variables returning a Vector of a different size
        names = _var_names(F)
        n = len(names)
        _tracing[0] += 1
        try:
            sample = F(*[Expr("x", k) for k in range(n)])
        except Exception:
            sample = None
        finally:
            _tracing[0] -= 1
        if isinstance(sample, Vector):
            parts = [_n_part(lambda *x, i=i: F(*x)[i], names) for i in range(len(sample))]
            return _MatrixFormula([[partial(p, j) for j in range(n)] for p in parts], names)
    if field is None:
        raise TypeError("jacobian needs a vector field or a function that returns a Vector")
    parts = [_n_part(c, field.names) for c in field]
    return _MatrixFormula([[partial(p, j) for j in range(len(field))] for p in parts],
                          field.names)


def hessian(f):
    """The Hessian matrix: all second partial derivatives of a function.

    Parameters
    ----------
    f : function
        A function of several variables that returns a number.

    Returns
    -------
    function
        A function of the same variables that gives a Matrix. Row i, column j has the derivative by
        variables i and j.

    Raises
    ------
    TypeError
        If f isn't a function with named variables.

    See Also
    --------
    gradient : First partial derivatives.
    minimize : Finds the lowest point.

    Notes
    -----
    Where the gradient is 0, the Hessian H says what kind of point it is: a lowest point if
    H(...).is_positive_definite(), and a highest point if that's true of -H(...).

    Examples
    --------
    >>> H = hessian(lambda x, y: x**2 * y + y**3)
    >>> H
    lambda x, y: Matrix([[2*y, 2*x], [2*x, 6*y]])
    >>> H(1, 2)
    Matrix([[4,  2],
            [2, 12]])
    """
    if not _is_function(f):
        raise TypeError("hessian needs a function, like hessian(lambda x, y: x*y)")
    first = [partial(f, j) for j in range(_arity(f))]
    if not first:
        raise TypeError("hessian needs a function with named variables, not lambda *x")
    rows = [[partial(g, k) for k in range(j + 1)] for j, g in enumerate(first)]
    n = len(rows)
    return _MatrixFormula([[rows[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)],
                          _var_names(f))
