"""Plain functions: sqrt(x), exp(x), sin(x), ... and pi() and e()."""

from .arithmetic import _to_int, _top
from .state import _drawing, _proving, _proving_complex, _tracing
from .num import Num

__all__ = ["sqrt", "root", "exp", "ln", "log", "sin", "cos", "tan", "sec", "csc", "cot",
           "asin", "acos", "atan", "asec", "acsc", "acot", "atan2", "sinh", "cosh", "tanh", "sech",
           "csch", "coth", "asinh", "acosh", "atanh", "floor", "ceil", "sign", "arg", "conjugate", "real", "imag", "is_real", "is_integer", "pi", "e"]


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


def sech(z):
    """The hyperbolic secant, 1/cosh(z)."""
    return 1 / cosh(z)


def csch(z):
    """The hyperbolic cosecant, 1/sinh(z)."""
    return 1 / sinh(z)


def coth(z):
    """The hyperbolic cotangent, 1/tanh(z)."""
    return 1 / tanh(z)


def _of_reciprocal(f, slope, z):
    """f(1/z), where slope is the derivative rule for the whole of that."""
    if isinstance(z, _Dual):
        return _dual(z.tag, _of_reciprocal(f, slope, z.val), _times(slope(z.val), z.eps))
    if not isinstance(z, (int, float, complex, str, Num)):
        return f(1 / z)                         # part of a formula or a proof
    z = Num(z)
    if _tracing[0]:
        return f(1 / _as_expr(z))
    if _proving[0]:
        return f(1 / _number(z))
    # Near 1, -1, i and -i, rounding 1/z would spoil many digits of the answer.
    old = Num.precision
    gaps = [abs(z - point) for point in (1, -1, Num(0, 1), Num(0, -1))]
    Num.precision = old + 10 + max([0] + [-_top(gap._re) for gap in gaps if gap])
    try:
        result = f(1 / z)
    finally:
        Num.precision = old
    return result + 0


def asec(z):
    """The inverse of sec: acos(1/z), which is from 0 to pi when z is 1 or
    more, or -1 or less. In between, the answer is complex."""
    return _of_reciprocal(acos, lambda x: 1 / (x * x * sqrt((x - 1) / x) * sqrt((x + 1) / x)), z)


def acsc(z):
    """The inverse of csc: asin(1/z), which is from -pi/2 to pi/2 when z is 1
    or more, or -1 or less. In between, the answer is complex."""
    return _of_reciprocal(asin, lambda x: -1 / (x * x * sqrt((x - 1) / x) * sqrt((x + 1) / x)), z)


def acot(z):
    """The inverse of cot: atan(1/z), from -pi/2 to pi/2. It jumps from one to
    the other at 0, and acot(0) is pi/2. (Some books use 0 to pi instead.
    That is pi()/2 - atan(z).)"""
    if isinstance(z, (int, float, complex, Num, _Dual)) and z == 0:
        if isinstance(z, _Dual):
            return _dual(z.tag, acot(z.val), -z.eps)
        return pi() / 2
    return _of_reciprocal(atan, lambda x: -1 / (1 + x * x), z)


def atan2(y, x):
    """The angle of the point (x, y), from -pi to pi. Note that y comes first,
    like in y/x. Unlike atan(y/x) it can tell opposite points apart.

        atan2(1, 1)        # pi/4
        atan2(-1, -1)      # -3*pi/4
    """
    if any(isinstance(v, (Interval, _Taylor)) for v in (x, y)) or (
            _proving[0] and not _proving_complex[0]):
        return _angle_of_box(y, x)
    if not all(is_real(v) for v in (x, y) if not isinstance(v, (Expr, ComplexInterval))):
        raise ValueError("atan2 needs real numbers")
    if _proving_complex[0]:
        return ComplexInterval(arg(_number(x) + Num(0, 1) * _number(y)))
    x, y = (v if isinstance(v, (Expr, _Dual, ComplexInterval)) else Num(v) for v in (x, y))
    if _tracing[0] and not isinstance(x, _Dual) and not isinstance(y, _Dual):
        x, y = _as_expr(x), _as_expr(y)
    return arg(x + Num(0, 1) * y)


def _angle_of_box(y, x):
    """atan2 for intervals, or for what a proof uses in place of a number."""
    x, y = (v if isinstance(v, (Interval, _Taylor)) else Interval(v) for v in (x, y))
    across, up = (v.c[0] if isinstance(v, _Taylor) else v for v in (x, y))
    if across.lower > 0:
        return atan(y / x)
    if up.lower > 0:
        return Interval.pi() / 2 - atan(x / y)
    if up.upper < 0:
        return -Interval.pi() / 2 - atan(x / y)
    if across.upper < 0 and up.lower >= 0 and not isinstance(y, _Taylor):
        return Interval.pi() + atan(y / x)
    raise ValueError("atan2 jumps somewhere in there: at (0, 0), or on the line left of it")


# ---- functions with steps ----

def _steps(name, rule, z):
    """rule(x) for a real x, where rule never falls. It's flat between its jumps."""
    if isinstance(z, Expr):
        if _drawing[0]:
            return Expr("f", name, z)
        raise _CantWrite(f"{name} can't be part of a formula")
    if isinstance(z, _Dual):
        return _steps(name, rule, _primal(z))
    if isinstance(z, _Taylor):
        low, high = rule(z.c[0].lower), rule(z.c[0].upper)
        if low != high and len(z.c) > 1:
            raise ValueError(f"{name} jumps somewhere in this interval")
        return _Taylor([Interval(low, high)] + [0] * (len(z.c) - 1))
    if isinstance(z, Interval):
        return Interval(rule(z.lower), rule(z.upper))
    if isinstance(z, ComplexInterval):
        raise ValueError(f"{name} needs real numbers")
    z = Num(z)
    if not z.is_real():
        raise ValueError(f"{name} needs a real number")
    return _number(rule(z))


def _floor(x):
    if x.is_integer():
        return x
    return Num(_to_int(x._re) - (1 if x < 0 else 0))


def floor(x):
    """The largest whole number that is x or less: floor(2.7) is 2 and
    floor(-2.7) is -3."""
    return _steps("floor", _floor, x)


def ceil(x):
    """The smallest whole number that is x or more: ceil(2.2) is 3 and
    ceil(-2.2) is -2."""
    return _steps("ceil", lambda x: -_floor(-x), x)


def sign(z):
    """1 for a positive number, -1 for a negative one and 0 for 0. For a complex
    number it is z/abs(z), the number of size 1 in the same direction."""
    if isinstance(z, (complex, str, Num, _Dual)):
        plain = Num(_primal(z))
        if not plain.is_real():
            z = z if isinstance(z, _Dual) else plain
            return z / abs(z)
    return _steps("sign", lambda x: Num((x > 0) - (x < 0)), z)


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
from .expressions import _CantWrite, Expr, _as_expr, _call   # noqa: E402
