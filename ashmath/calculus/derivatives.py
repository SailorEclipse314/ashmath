"""Derivatives and partial derivatives that print as formulas."""

from ..core.state import _tracing
from ..core.num import Num
from ..core.dual import _Dual, _split
from ..core.expressions import Expr, _arity, _CantWrite, _diff, _Formula, _simplify, _trace, _var_names
from ..core.vector import Vector, _is_function, _vector_function_of
from ..core.matrix import Matrix

__all__ = ["derivative", "formula", "partial", "jacobian", "hessian"]


def derivative(f, n=1):
    """Return the derivative of f as a new function you can call and print.

        f = lambda x: x**2 * sin(x)
        df = derivative(f)
        print(df)                 # lambda x: x**2*cos(x) + 2*x*sin(x)
        df(3)                     # its value at 3
        derivative(f, 2)          # second derivative

    f can be any Python function of one number that uses +, -, *, /, **,
    abs and the functions in this file. Complex numbers work too.

    If f uses an if statement or a comparison on x, the derivative still
    works and is still exact, but it can't be printed as one formula.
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
            return _Formula(tree, var)
        except _CantWrite as problem:
            why = str(problem)
    g = f                                  # can't be written as a formula
    for _ in range(n):
        g = _derivative_once(g)
    return _Unprintable(g, getattr(f, "__name__", "f"), f"derivative {n}", why)


def formula(f):
    """Turn a Python function into a printable formula: formula(lambda x: x*x)."""
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: "
                         f"{_trace.why}")
    return _Formula(_simplify(tree), var)


def _derivative_once(f):
    """The derivative's values, by automatic differentiation (no formula)."""
    def df(x):
        _Dual.count += 1
        tag = _Dual.count
        if not isinstance(x, _Dual):
            x = Num(x)
        y = f(_Dual(tag, x, Num(1)))
        if isinstance(y, Vector):          # a vector function
            return Vector([_slope_of(c, tag) for c in y])
        return _slope_of(y, tag)
    name = getattr(f, "__name__", "f")
    df.__name__ = df.__qualname__ = name + "'"
    return df


def _value_and_slope(f, x):
    """f(x) and f'(x) together, for a number x: quicker than one at a time."""
    _Dual.count += 1
    tag = _Dual.count
    y = f(_Dual(tag, x, Num(1)))
    return Num(_split(y, tag)[0]), _slope_of(y, tag)


def partial(f, *wrt):
    """Partial derivative of a function of several variables.

        f = lambda x, y: x**2 * y + sin(x * y)
        partial(f, "x")           # lambda x, y: 2*x*y + y*cos(x*y)
        partial(f, "y")           # lambda x, y: x**2 + x*cos(x*y)
        partial(f, "x", "y")      # mixed: first by x, then by y
        partial(f, "x", "x")      # second partial by x
        partial(f, "x")(1, 2)     # its value at x=1, y=2

    Name each variable as written in f, or give its position (0 for the
    first). The result can be called with all of f's variables, and prints
    as a formula. As with derivative(), a function with an if statement on
    its variables still works but can't be printed.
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
    label = "partial derivative by " + ", ".join(shown[k] for k in order)
    tree, var = _trace(f)
    why = _trace.why if tree is None else None
    if tree is not None:
        try:
            for k in order:
                tree = _simplify(_diff(tree, {}, k))
            return _Formula(tree, var)
        except _CantWrite as problem:
            why = str(problem)
    g = f                                  # can't be written as a formula
    for k in order:
        g = _partial_once(g, k)
    result = _Unprintable(g, getattr(f, "__name__", "f"), label, why)
    result._names = names
    return result


def _partial_once(f, k):
    """Values of the partial derivative by variable k (no formula)."""
    def df(*x):
        _Dual.count += 1
        tag = _Dual.count
        x = [v if isinstance(v, _Dual) else Num(v) for v in x]
        x[k] = _Dual(tag, x[k], Num(1))
        y = f(*x)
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
    """The Jacobian matrix of a vector field (or a function returning a Vector):
    row i holds the partial derivatives of part i.

        J = jacobian(Vector(lambda x, y: x*y, lambda x, y: x + y**2))
        J            # lambda x, y: Matrix([[y, x], [1, 2*y]])
        J(1, 2)      # the matrix at x=1, y=2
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
    """The Hessian matrix of a function of several variables: all its second
    partial derivatives. Row i, column j has the one by variables i and j.

        H = hessian(lambda x, y: x**2 * y + y**3)
        H            # lambda x, y: Matrix([[2*y, 2*x], [2*x, 6*y]])
        H(1, 2)      # the matrix at x=1, y=2

    Where the gradient is 0, H says what kind of point it is: a lowest point if
    H(...).is_positive_definite(), a highest point if that's true of -H(...).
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
