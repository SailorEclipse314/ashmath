"""Plain functions: sqrt(x), exp(x), sin(x), ... and pi() and e()."""

from .state import _proving, _proving_complex, _tracing
from .num import Num

__all__ = ["sqrt", "root", "exp", "ln", "log", "sin", "cos", "tan", "sec", "csc", "cot",
           "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "arg",
           "conjugate", "real", "imag", "is_real", "is_integer", "pi", "e"]


# ---------------------------------------------------------------------------
# Plain functions, so you can write sqrt(x) instead of x.sqrt().
# They also take ordinary Python numbers and strings: sqrt(2), sqrt("3+4i").
# Each one also knows its own derivative, which is what derivative() uses.
# ---------------------------------------------------------------------------

_SLOPES = {}       # each function's derivative rule, by name


def _number(z):
    """What a function works on when z isn't part of a formula or a derivative."""
    if isinstance(z, (Interval, _Taylor, ComplexInterval)):
        return z
    if _proving_complex[0]:
        return ComplexInterval(z)
    return Interval(z) if _proving[0] else Num(z)


def _function(name, slope):
    """Make a function like sin from the Num method of that name.

    slope(x, y) is its derivative at x, where y is the function's value at x.
    """
    _SLOPES[name] = slope

    def f(z):
        if isinstance(z, Expr) or (_tracing[0] and not isinstance(z, _Dual)):
            return _call(name, _as_expr(z))     # writing out a formula
        if isinstance(z, _Dual):
            value = f(z.val)
            return _dual(z.tag, value, _times(slope(z.val, value), z.eps))
        return getattr(_number(z), name)()
    f.__name__ = f.__qualname__ = name
    return f


# The derivative rules, written with x for the input and y for the output.
sqrt = _function("sqrt", lambda x, y: 1 / (2 * y))
exp = _function("exp", lambda x, y: y)
ln = _function("ln", lambda x, y: 1 / x)
sin = _function("sin", lambda x, y: cos(x))
cos = _function("cos", lambda x, y: -sin(x))
tan = _function("tan", lambda x, y: 1 / cos(x) ** 2)
sec = _function("sec", lambda x, y: y * tan(x))
csc = _function("csc", lambda x, y: -y * cot(x))
cot = _function("cot", lambda x, y: -1 / sin(x) ** 2)
asin = _function("asin", lambda x, y: 1 / sqrt(1 - x * x))
acos = _function("acos", lambda x, y: -1 / sqrt(1 - x * x))
atan = _function("atan", lambda x, y: 1 / (1 + x * x))
sinh = _function("sinh", lambda x, y: cosh(x))
cosh = _function("cosh", lambda x, y: sinh(x))
tanh = _function("tanh", lambda x, y: 1 / cosh(x) ** 2)
asinh = _function("asinh", lambda x, y: 1 / sqrt(x * x + 1))
acosh = _function("acosh", lambda x, y: 1 / (sqrt(x - 1) * sqrt(x + 1)))
atanh = _function("atanh", lambda x, y: 1 / (1 - x * x))


def root(z, n):
    """The principal n-th root: root(8, 3) is 2."""
    if _tracing[0] and not isinstance(z, _Dual):
        z = _as_expr(z)
    if isinstance(z, Expr):
        return Expr("root", z, n)
    if isinstance(z, _Dual):
        value = root(z.val, n)
        return _dual(z.tag, value, _times(value / (n * z.val), z.eps))
    return _number(z).root(n)


def log(z, base=10):
    """Log in any base. Base 10 if you leave it out; use ln for natural log."""
    if isinstance(z, Expr) or isinstance(base, Expr) or (
            _tracing[0] and not isinstance(z, _Dual) and not isinstance(base, _Dual)):
        return ln(_as_expr(z)) / _call("ln", _as_expr(base))
    if isinstance(z, _Dual) or isinstance(base, _Dual):
        return ln(z) / ln(base)
    if isinstance(base, _Taylor):
        return ln(z) / ln(base)
    if isinstance(z, ComplexInterval) or isinstance(base, ComplexInterval):
        return ComplexInterval(z).log(base)
    if isinstance(base, Interval) and not isinstance(z, _Taylor):
        z = Interval(z)
    return _number(z).log(base)


def real(z):
    if isinstance(z, Expr):
        return _call("real", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, real(z.val), real(z.eps))
    if isinstance(z, ComplexInterval):
        return z.real
    return Num(z).real


def imag(z):
    if isinstance(z, Expr):
        return _call("imag", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, imag(z.val), imag(z.eps))
    if isinstance(z, ComplexInterval):
        return z.imag
    return Num(z).imag


def conjugate(z):
    if isinstance(z, Expr):
        return _call("conjugate", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, conjugate(z.val), conjugate(z.eps))
    if isinstance(z, ComplexInterval):
        return z.conjugate()
    return Num(z).conjugate()


def arg(z):
    if isinstance(z, Expr):
        return _call("arg", z)
    if isinstance(z, _Dual):
        v = z.val
        return _dual(z.tag, arg(v),
                     _times(imag(conjugate(v) * z.eps), 1 / (abs(v) ** 2)))
    if isinstance(z, ComplexInterval):
        return z.arg()
    return Num(z).arg()


def is_real(z):
    return Num(_primal(z)).is_real()


def is_integer(z):
    return Num(_primal(z)).is_integer()


def pi():
    if _proving[0]:
        return ComplexInterval(Interval.pi()) if _proving_complex[0] else Interval.pi()
    return Expr("pi") if _tracing[0] else Num.pi()


def e():
    if _proving[0]:
        return ComplexInterval(Interval.e()) if _proving_complex[0] else Interval.e()
    return Expr("e") if _tracing[0] else Num.e()


# These files need this one, and it needs them, so they are imported last,
# once everything above exists.
from .interval import Interval   # noqa: E402
from .complex_interval import ComplexInterval   # noqa: E402
from .taylor import _Taylor   # noqa: E402
from .dual import _Dual, _dual, _primal, _times   # noqa: E402
from .expressions import Expr, _as_expr, _call   # noqa: E402
