"""Automatic differentiation: numbers that carry their slope along."""

from numbers import Rational

from .num import Num
from .functions import conjugate, imag, ln, real
from . import functions as _functions

__all__ = []


# ---------------------------------------------------------------------------
# Derivatives
#
# derivative(f) works by "automatic differentiation": it calls f with a
# special number x + 1*eps, where eps is an infinitely small amount with
# eps * eps = 0. Every operation carries the slope along using the rules
# of calculus (product rule, chain rule, ...), so what comes out of f is
# f(x) + f'(x)*eps. That gives the exact derivative, not an estimate,
# for any function built from the operations and functions in this file,
# including loops and if statements.
# ---------------------------------------------------------------------------

def _primal(x):
    """The plain number underneath, with all slopes removed."""
    while isinstance(x, _Dual):
        x = x.val
    return x


def _is_zero(x):
    return isinstance(x, (int, Num)) and not x


def _times(x, y):
    if _is_zero(x) or _is_zero(y):
        return 0
    return x * y


def _plus(x, y):
    if _is_zero(x):
        return y
    if _is_zero(y):
        return x
    return x + y


def _dual(tag, val, eps):
    return val if _is_zero(eps) else _Dual(tag, val, eps)


def _lift(x):
    if isinstance(x, (_Dual, Num)):
        return x
    if isinstance(x, (int, float, complex, Rational)):
        return Num(x)
    return None


def _split(x, tag):
    """(value, slope) of x for the derivative with this tag."""
    if isinstance(x, _Dual) and x.tag == tag:
        return x.val, x.eps
    return x, 0


def _tag(x, y):
    return max(x.tag if isinstance(x, _Dual) else -1,
               y.tag if isinstance(y, _Dual) else -1)


def _binary(rule):
    """Turn rule(a, da, b, db, tag) into a pair of operator methods."""
    def forward(self, other):
        other = _lift(other)
        if other is None:
            return NotImplemented
        t = _tag(self, other)
        return rule(*_split(self, t), *_split(other, t), t)

    def backward(self, other):
        other = _lift(other)
        if other is None:
            return NotImplemented
        t = _tag(self, other)
        return rule(*_split(other, t), *_split(self, t), t)
    return forward, backward


def _add_rule(a, da, b, db, t):
    return _dual(t, a + b, _plus(da, db))


def _mul_rule(a, da, b, db, t):
    return _dual(t, a * b, _plus(_times(a, db), _times(da, b)))


def _div_rule(a, da, b, db, t):
    q = a / b
    top = _plus(da, -_times(q, db))
    return _dual(t, q, 0 if _is_zero(top) else top / b)


def _pow_rule(a, da, b, db, t):
    if _is_zero(db):                       # x ** constant
        if _is_zero(b):
            return Num(1)
        return _dual(t, a ** b, _times(b * a ** (b - 1), da))
    value = a ** b
    if _is_zero(da):                       # constant ** x
        if _is_zero(a):
            return value
        return _dual(t, value, _times(value * ln(a), db))
    return _dual(t, value, value * (db * ln(a) + b * da / a))


class _Dual:
    """value + slope*eps, used inside derivative(). You never make these."""

    __slots__ = ("tag", "val", "eps")
    count = 0           # each derivative call gets its own tag

    def __init__(self, tag, val, eps):
        self.tag, self.val, self.eps = tag, val, eps

    def __repr__(self):
        return f"<{_primal(self)} inside derivative()>"

    __str__ = __repr__

    __add__, __radd__ = _binary(_add_rule)
    __mul__, __rmul__ = _binary(_mul_rule)
    __truediv__, __rtruediv__ = _binary(_div_rule)
    __pow__, __rpow__ = _binary(_pow_rule)

    def __neg__(self):
        return _Dual(self.tag, -self.val, -self.eps)

    def __pos__(self):
        return self

    def __sub__(self, other):
        other = _lift(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        other = _lift(other)
        return NotImplemented if other is None else -self + other

    def __abs__(self):
        v = self.val
        size = abs(v)
        if not _primal(size):
            raise ValueError("abs has no derivative at 0")
        return _dual(self.tag, size,
                     _times(real(conjugate(v) * self.eps), 1 / size))

    @property
    def real(self):
        return real(self)

    @property
    def imag(self):
        return imag(self)

    # Steps like rounding and // are flat, so their slope is 0.
    def __floordiv__(self, other):
        return Num(_primal(self)) // _primal(other)

    def __rfloordiv__(self, other):
        return Num(_primal(other)) // _primal(self)

    def __mod__(self, other):
        return self - other * (self // other)

    def __rmod__(self, other):
        return other - self * (other // self)

    def __round__(self, places=None):
        return round(Num(_primal(self)), places)

    # Comparisons look at the plain value, so if statements work.
    def __eq__(self, other):
        return Num(_primal(self)) == _primal(other)

    def __ne__(self, other):
        return not self == other

    def __lt__(self, other):
        return Num(_primal(self)) < _primal(other)

    def __le__(self, other):
        return Num(_primal(self)) <= _primal(other)

    def __gt__(self, other):
        return Num(_primal(self)) > _primal(other)

    def __ge__(self, other):
        return Num(_primal(self)) >= _primal(other)

    __hash__ = None

    def __bool__(self):
        return bool(_primal(self))

    def _no_convert(self, *args):
        raise TypeError("inside derivative(), use the functions from num "
                        "(sqrt, sin, ...) rather than math's, and don't "
                        "convert to int or float")

    __float__ = __int__ = __complex__ = __index__ = _no_convert


# x.sqrt(), x.sin(), ... also work on the special numbers derivative() uses
for _name in ("sqrt", "root", "exp", "ln", "log", "sin", "cos", "tan", "sec",
              "csc", "cot", "asin", "acos", "atan", "sinh", "cosh", "tanh",
              "asinh", "acosh", "atanh", "arg", "conjugate", "is_real",
              "is_integer"):
    _method = (lambda f: lambda self, *a: f(self, *a))(getattr(_functions, _name))
    setattr(_Dual, _name, _method)
