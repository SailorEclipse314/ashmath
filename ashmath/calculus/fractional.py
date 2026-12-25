"""Fractional calculus: integrals and derivatives of any order, such as 1/2."""

from ..core.state import _wanted
from ..core.num import Num
from ..core.dual import _Dual
from ..core.expressions import (
    _arity, _as_expr, _call, _CantWrite, _evaluate, _Formula, _K, _of, _simplify, _terms, _trace, Expr)
from ..core.precision import _round_to
from .antiderivatives import _put, _recognized
from .derivatives import derivative
from .fractions import _as_ratio, _NoFormula
from .integrals import integral
from .series import _Infinity
from .to_infinity import _as_infinity

__all__ = ["fractional_integral", "fractional_derivative"]


# ---------------------------------------------------------------------------
# The integral of order q > 0 from a is
#     J^q f(x) = 1/gamma(q) * the integral of (x - s)**(q-1) f(s) for s from a to x.
# With n the first whole number above q, the derivatives of order q are
#     Riemann-Liouville:  D^n J^(n-q) f        Caputo:  J^(n-q) D^n f
#
# Formulas: a table for powers, exp, sin and cos, term by term. D^q is then J^-q.
#
# Numbers: the integral is cut in the middle, at c. Left of it, nothing blows up but perhaps f at a.
# Right of it, s = x - (x - c) v**(1/q) takes the (x - s)**(q-1) away. For the derivative of Riemann and
# Liouville, the left part is the integral with -q for q (differentiate under the integral), and
# the right part is the derivative from c, where f is smooth:
#     the sum of f^(k)(c) (x - c)**(k-q)/gamma(k+1-q) for k < n, plus J^(n-q) D^n f from c.
#
# Hadamard's kind is the same for f(exp(u)), with u = ln(x).
# ---------------------------------------------------------------------------

_KINDS = ("riemann-liouville", "caputo", "hadamard")
X = Expr("x", 0)


def _gamma(x):
    """gamma(x) as a formula. For halves it is a fraction times sqrt(pi)."""
    if x.is_integer():
        return _call("gamma", _K(x))
    if (2 * x).is_integer():
        top, bottom = 1, 1
        while x > 1:
            x -= 1
            top, bottom = top * int(2 * x), bottom * 2
        while x < 0:
            top, bottom = top * 2, bottom * int(2 * x)
            x += 1
        return _K(top) * _call("sqrt", Expr("pi")) / _K(bottom)
    return _call("gamma", _K(x))


def _over_gamma(x):
    """1/gamma(x) as a formula, 0 where gamma is infinite."""
    return _K(0) if x.is_integer() and x <= 0 else _K(1) / _gamma(x)


def _polynomial(t):
    """The coefficients of a polynomial, as formulas, lowest power first. None: it isn't one."""
    try:
        ratio = _as_ratio(_recognized(t))
    except (_NoFormula, ArithmeticError, ValueError, TypeError):
        return None
    if ratio is None or len(ratio.d) > 1:
        return None
    return [_K(c.p) / _K(c.q) for c in ratio.n]


def _is_free(t):
    return t.op != "x" and all(_is_free(a) for a in t.args if isinstance(a, Expr))


def _line(t):
    """(k, c) if t is k*x + c, else None."""
    c = _simplify(_put(t, _K(0)))
    k = _simplify(_put(t, _K(1)) - c)
    if not _is_free(k) or _simplify(t - k * X - c).key != _K(0).key:
        return None
    try:
        size = Num(_evaluate(k, [], {}))
    except (ArithmeticError, ValueError):
        return None
    return (k, c, size) if size.is_real() and size else None


def _power_rule(c, p, q, caputo):
    """J^q of c * x**p."""
    if p <= -1:
        raise _NoFormula
    if caputo and p.is_integer() and p < _above(-q):      # it's gone after n derivatives
        return _K(0)
    if caputo and p <= _above(-q) - 1:
        raise _NoFormula
    return c * _gamma(p + 1) * _over_gamma(p + 1 + q) * X ** (p + q)


def _above(q):
    """The first whole number that isn't below q."""
    n = int(q)
    return n + 1 if n < q else n


def _written(tree, q, caputo, whole_line):
    """J^q, from 0 or from -inf, of a formula in x. Raises _NoFormula if there is none here."""
    n = _above(-q) if caputo else 0
    if not whole_line:
        c = _polynomial(tree)
        if c is not None:
            return sum((_power_rule(a, Num(p), q, caputo) for p, a in enumerate(c)), _K(0))
    total = _K(0)
    for coef, factors in _terms(_simplify(tree), {}).values():
        c, p, wave = _K(coef[0]) / _K(coef[1]), Num(0), None
        for base, power in factors.values():
            if _is_free(base):
                c = c * base ** power
            elif base.op == "x" and power.is_real():
                p = power
            elif base.op == "f" and base.args[0] in ("exp", "sin", "cos") and wave is None and (
                    power == 1 or base.args[0] == "exp" and power.is_real()):
                wave = base.args[0], base.args[1] * _K(power)
            elif base.op == "**" and _is_free(base.args[0]) and wave is None and power.is_real():
                wave = "exp", base.args[1] * _K(power) * _call("ln", base.args[0])
            else:
                raise _NoFormula
        if wave is None:
            if whole_line:
                raise _NoFormula
            total = total + _power_rule(c, p, q, caputo)
            continue
        line = _line(wave[1])
        if p or line is None:
            raise _NoFormula
        name, (k, shift, size) = wave[0], line
        if whole_line:
            if size < 0 and name != "exp":                 # cos(-x) is cos(x), sin(-x) is -sin(x)
                k, shift, c = -k, -shift, -c if name == "sin" else c
            elif size < 0 or name != "exp" and q >= 1:     # it has no such integral
                raise _NoFormula
            turn = _K(q) * Expr("pi") / _K(-2) if name != "exp" else _K(0)
            total = total + c * k ** _K(-q) * _call(name, k * X + shift + turn)
            continue
        if name == "exp":
            c = c * _call("exp", shift)
            total = total + c * k ** _K(n) * X ** (n + q) * _of("mittag_leffler", k * X, _K(1), _K(1 + n + q))
            continue
        # sin(k x + s) = cos(s) sin(k x) + sin(s) cos(k x), and those have the powers 1, 3, ... and 0, 2, ...
        for front, first in ((_call("cos", shift), 1), (_call("sin", shift), 0)) if name == "sin" else (
                (-_call("sin", shift), 1), (_call("cos", shift), 0)):
            start = first
            while start < n:
                start += 2
            sign = -1 if (start - first) % 4 else 1
            total = total + sign * c * front * k ** _K(start) * X ** (start + q) * _of(
                "mittag_leffler", -(k ** _K(2)) * X ** _K(2), _K(2), _K(1 + start + q))
    return total


class _Differintegral(_Formula):
    """The integral or derivative of a fractional order, as a function: call it, and print it if
    there is a formula."""

    def __init__(self, f, q, lower, kind, precision):
        self.f, self.q, self.lower, self.kind, self.precision = f, q, lower, kind, precision
        self.tree, self.vars, self._names = None, ["x"], ["x"]
        self.what = f"derivative of order {-q}" if q < 0 else f"integral of order {q}"
        try:
            tree, self.vars = _trace(f)
            self._names = self.vars
            if tree is None:
                return
            hadamard = kind == "hadamard"
            if hadamard:
                tree = _simplify(self._logs(_put(tree, _call("exp", X))))
            whole_line = isinstance(lower, _Infinity)
            start = _K(0) if whole_line else _call("ln", _as_expr(lower)) if hadamard else _as_expr(lower)
            tree = _written(_simplify(_put(tree, X + start)), q, kind == "caputo", whole_line)
            tree = _simplify(tree)                     # x**2 is easier to read before x becomes x - a
            tree = _put(tree, X - start)
            self.tree = _simplify(_put(tree, _call("ln", X)) if hadamard else tree)
        except (_NoFormula, _CantWrite, ArithmeticError, ValueError, TypeError, RecursionError):
            self.tree = None

    @staticmethod
    def _logs(t):
        """ln(exp(x)) is x, and exp(x)**p is exp(p*x)."""
        args = [_Differintegral._logs(a) if isinstance(a, Expr) else a for a in t.args]
        if t.op == "f" and args[0] == "ln" and args[1].op == "f" and args[1].args[0] == "exp":
            return args[1].args[1]
        if t.op == "**" and args[0].op == "f" and args[0].args[0] == "exp":
            return _call("exp", args[0].args[1] * args[1])
        if t.op == "f" and args[0] == "sqrt" and args[1].op == "f" and args[1].args[0] == "exp":
            return _call("exp", args[1].args[1] / 2)
        return Expr(t.op, *args)

    def __call__(self, *x):
        if len(x) != 1:
            raise TypeError(f"this function takes 1 number, not {len(x)}")
        x, = x
        if not isinstance(x, (_Dual, Expr)):
            x = Num(x)
            if not x.is_real():
                raise ValueError("a fractional integral or derivative needs a real number")
            if not isinstance(self.lower, _Infinity) and x < self.lower:
                raise ValueError(f"it starts at {self.lower}, so it has no value at {x}")
        if self.tree is not None:
            return _Formula.__call__(self, x)
        if isinstance(x, Expr):
            raise _CantWrite("there is no formula for this " + self.what)
        if isinstance(x, _Dual):
            return self._slope(x)
        digits = max(self.precision, _wanted[0] or 0)
        old = Num.precision
        Num.precision = digits + 15
        try:
            value, size = self._number(x, digits + 5)
            return _round_to(value, size, digits)
        finally:
            Num.precision = old

    def _slope(self, x):
        """derivative() needs the value and the slope of this at x. The slope is that of order q - 1."""
        if self.kind != "riemann-liouville":
            raise TypeError(f"the derivative of a {self.kind} {self.what} needs a formula, and there is none")
        next_one = _Differintegral(self.f, self.q - 1, self.lower, self.kind, self.precision)
        return _Dual(x.tag, self(x.val), next_one(x.val) * x.eps)

    @property
    def text(self):
        if self.tree is None:
            raise ValueError(f"there is no formula for this {self.what}")
        return _Formula.text.fget(self)

    def __repr__(self):
        if self.tree is None:
            return f"<{self.what}: no formula found, but it can be called with a number>"
        return _Formula.__repr__(self)

    __str__ = __repr__

    # ---- without a formula ----

    def _number(self, x, digits):
        """(value, size) at x. The size is that of the parts it was added up from."""
        f, a = self.f, self.lower
        if self.kind == "hadamard":
            from ..core.functions import exp, ln
            f, x = (lambda u: self.f(exp(u))), ln(x)
            a = a if isinstance(a, _Infinity) else ln(a)
        n = _above(-self.q)
        if x == a:
            if self.q > 0 or self.kind == "caputo":
                return Num(0), Num(0)
            raise ValueError(f"this derivative has no value at {self.lower}, where it starts")
        c = x - 1 if isinstance(a, _Infinity) else (a + x) / 2
        if self.q > 0:
            parts = [_far(f, self.q, a, c, x, digits), _near(f, self.q, c, x, digits)]
        elif self.kind == "caputo":
            slope = derivative(f, n)
            parts = [_far(slope, n + self.q, a, c, x, digits), _near(slope, n + self.q, c, x, digits)]
        else:
            parts = [_far(f, self.q, a, c, x, digits), _near(derivative(f, n), n + self.q, c, x, digits)]
            for k in range(n):
                value = Num(derivative(f, k)(c) if k else f(c))
                parts.append(value * (x - c) ** (k + self.q) * _rgamma(k + 1 + self.q))
        return sum(parts, Num(0)), max(abs(p) for p in parts)


def _rgamma(x):
    from ..special.gamma_family import _rgamma
    return _rgamma(x)


def _far(f, q, a, c, x, digits):
    """1/gamma(q) * the integral of (x - s)**(q - 1) f(s) from a to c, which is below x."""
    if isinstance(a, _Infinity):
        return integral(a, c, lambda s: (x - s) ** (q - 1) * f(s), precision=digits) * _rgamma(q)

    def g(v):                                    # s = a + width v**4 softens what f does at a
        s = a + width * v ** 4
        return (x - s) ** (q - 1) * f(s) * v ** 3
    width = c - a
    return integral(0, 1, g, precision=digits) * 4 * width * _rgamma(q)


def _near(f, q, c, x, digits):
    """1/gamma(q) * the integral of (x - s)**(q - 1) f(s) from c to x."""
    width, r = x - c, 1 / q
    return integral(0, 1, lambda v: f(x - width * v ** r), precision=digits) * width ** q * _rgamma(q + 1)


def _checked(f, order, lower, kind, precision, name):
    """The order as a Num, and the lower limit."""
    if not callable(f) or isinstance(f, Num):
        raise TypeError(f"f must be a function, like {name}(sin, 0.5)")
    if _arity(f) != 1:
        raise TypeError(f"f has {_arity(f)} variables, but {name} takes a function of one")
    order = Num(order)
    if not order.is_real():
        raise ValueError("the order must be a real number")
    if kind not in _KINDS:
        raise ValueError(f"kind must be {', '.join(map(repr, _KINDS[:-1]))} or {_KINDS[-1]!r}")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    if lower is None:
        lower = 1 if kind == "hadamard" else 0
    far = _as_infinity(lower)
    if far:
        if kind == "hadamard" or far != _as_infinity(-_inf()):
            raise ValueError("lower must be a real number or -inf" if kind != "hadamard" else
                             "lower must be a number above 0")
        return order, far
    lower = Num(lower)
    if not lower.is_real():
        raise ValueError("lower must be a real number or -inf")
    if kind == "hadamard" and lower <= 0:
        raise ValueError("lower must be a number above 0")
    return order, lower


def _inf():
    from .series import inf
    return inf


def fractional_integral(f, order, lower=None, kind="riemann-liouville", precision=15):
    """The integral of a function of any order, such as half an integral.

    Parameters
    ----------
    f : function
        A function of one variable.
    order : number
        The order, a real number. Below 0 gives the derivative.
    lower : number or -inf, optional
        Where the integral starts. The usual is 0, or 1 for Hadamard's.
    kind : {"riemann-liouville", "hadamard"}, optional
        Which integral, see the notes.
    precision : int, optional
        How many significant digits to work out if there is no formula.

    Returns
    -------
    function
        The integral as a function of x, for x from lower on. It prints as a formula if there is one.

    Raises
    ------
    TypeError
        If f isn't a function of one variable.
    ValueError
        If order, lower, kind or precision doesn't make sense, or when you call the answer below lower.
    ArithmeticError
        When you call the answer, if the integral can't be worked out.

    See Also
    --------
    fractional_derivative : The opposite.
    antiderivative : The usual integral as a formula.
    solve_fde : Fractional differential equations.

    Notes
    -----
    The integral of order q is the integral of ``(x - s)**(q - 1) * f(s) / gamma(q)`` from lower to x. For a
    whole q that is the same as integrating q times. Two integrals in a row add their orders.

    Hadamard's integral has ``ln(x/s)**(q - 1) / s`` in place of ``(x - s)**(q - 1)``. It suits powers and
    logarithms.

    There are formulas for sums of powers, exp, sin and cos.

    Examples
    --------
    >>> fractional_integral(lambda x: x, 0.5)
    lambda x: 4*x*sqrt(x)/(3*sqrt(pi()))
    >>> fractional_integral(lambda x: x**2, 2)
    lambda x: x**4/12

    Half an integral, twice, is a whole one:

    >>> half = fractional_integral(lambda x: x**2, 0.5)
    >>> fractional_integral(half, 0.5)
    lambda x: x**3/3

    Without a formula you can still call it:

    >>> fractional_integral(lambda x: 1/(1 + x**2), 0.5)(2)
    Num('0.673283687527607')
    """
    order, lower = _checked(f, order, lower, kind, precision, "fractional_integral")
    if order > 0 and kind == "caputo":
        raise ValueError("kind='caputo' is only for derivatives")
    return _of_order(f, order, lower, kind, precision)


def fractional_derivative(f, order, lower=None, kind="riemann-liouville", precision=15):
    """The derivative of a function of any order, such as half a derivative.

    Parameters
    ----------
    f : function
        A function of one variable. If it can't be written as a formula, it must be smooth.
    order : number
        The order, a real number. Below 0 gives the integral.
    lower : number or -inf, optional
        Where it starts, because this depends on all values of f from there to x. The usual is 0,
        or 1 for Hadamard's.
    kind : {"riemann-liouville", "caputo", "hadamard"}, optional
        Which derivative, see the notes.
    precision : int, optional
        How many significant digits to work out if there is no formula.

    Returns
    -------
    function
        The derivative as a function of x, for x from lower on. It prints as a formula if there is one.

    Raises
    ------
    TypeError
        If f isn't a function of one variable.
    ValueError
        If order, lower, kind or precision doesn't make sense, or when you call the answer below lower.
    ArithmeticError
        When you call the answer, if it can't be worked out.

    See Also
    --------
    fractional_integral : The opposite.
    derivative : Whole orders.
    solve_fde : Fractional differential equations.
    mittag_leffler : What the derivatives of exp, sin and cos are made of.

    Notes
    -----
    Let n be the order rounded up. "riemann-liouville" first integrates by n minus the order and then takes
    n derivatives. "caputo" does it the other way round, so that a constant has derivative 0. The two
    are the same if f and its first n - 1 derivatives are 0 at lower, or if lower is -inf.

    "hadamard" is Riemann and Liouville's for f as a function of ln(x), so that ``x*derivative(f)(x)`` is
    the first derivative.

    For a whole order they are all the usual derivative, except Hadamard's.

    Examples
    --------
    >>> fractional_derivative(lambda x: x**2, 0.5)
    lambda x: 8*x*sqrt(x)/(3*sqrt(pi()))

    A constant:

    >>> fractional_derivative(lambda x: 1, 0.5)
    lambda x: 1/(sqrt(pi())*sqrt(x))
    >>> fractional_derivative(lambda x: 1, 0.5, kind="caputo")
    lambda x: 0

    From -inf, exp stays the same and waves are shifted:

    >>> fractional_derivative(lambda x: exp(2*x), 0.5, lower=-inf)
    lambda x: sqrt(2)*exp(2*x)
    >>> fractional_derivative(sin, 0.5, lower=-inf)
    lambda x: sin(x + pi()/4)

    Without a formula you can still call it:

    >>> fractional_derivative(lambda x: exp(-x**2), 0.5)(1)
    Num('-0.22826366079731')
    """
    order, lower = _checked(f, order, lower, kind, precision, "fractional_derivative")
    if order < 0 and kind == "caputo":
        kind = "riemann-liouville"
    return _of_order(f, -order, lower, kind, precision)


def _of_order(f, q, lower, kind, precision):
    if not q:
        return f
    if q < 0 and q.is_integer():
        if kind != "hadamard":
            return derivative(f, int(-q))
        for _ in range(int(-q)):
            f = _times_slope(f)
        return f
    return _Differintegral(f, q, lower, kind, precision)


def _times_slope(f):
    """x * f'(x) as a function."""
    slope = derivative(f)
    tree, var = _trace(slope)
    return (lambda x: x * slope(x)) if tree is None else _Formula(_simplify(X * tree), var)
