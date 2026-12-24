"""Formulas for the distributions that plots can work out in C++.

The functions in distributions.py check what they get and take care of every digit, which only
works with numbers. While a plot reads a function, normal_pdf(x, m, s) is written down as
Expr("of", "normal_pdf", x, m, s) instead, and here is what that means with ordinary floats."""

from functools import wraps
from inspect import signature

from ..core.expressions import _as_expr, Expr
from ..core.functions import exp, floor, ln, sign, sqrt
from ..core.num import Num
from ..core.state import _drawing, _tracing

__all__ = []


def _drawn(f):
    """f, so that plots write it down by its name."""
    names = signature(f)

    @wraps(f)
    def inner(*args, **more):
        if _drawing[0] and _tracing[0]:
            given = dict(names.bind(*args, **more).arguments)
            upper = given.pop("upper", False)
            order = list(names.parameters)
            while order[-1] not in given:         # what comes after those that are given isn't needed
                order.pop()
            inputs = [_as_expr(given.get(name, names.parameters[name].default)) for name in order]
            if all(v is not None for v in inputs):
                found = Expr("of", f.__name__, *inputs)
                return 1 - found if upper else found
        return f(*args, **more)
    return inner


def _written(t):
    """The formula for Expr("of", name, inputs)."""
    _tracing[0] += 1
    _drawing[0] += 1
    try:
        return _as_expr(_FORMULAS[t.args[0]](*t.args[1:]))
    finally:
        _tracing[0] -= 1
        _drawing[0] -= 1


# ---- parts of them ----
def _call(name, *inputs):
    return Expr("f", name, _as_expr(inputs[0])) if len(inputs) == 1 else Expr(name, *map(_as_expr, inputs))


def _log_gamma(x):
    return _call("loggamma", x)


def _not_below(x):
    """1 where x >= 0, and 0 elsewhere."""
    return sign(sign(x) + 1)


def _only(inside, log):
    """e**log where inside is 1, and 0 where it's 0. log must be real everywhere."""
    return exp(log - (1 - inside) * 10**6)


def _positive(x):
    """x if it's above 0, and no value elsewhere."""
    return x + 0.5 * _call("gamma_part", x, 0)


def _size(x):
    return _call("abs", x)


def _ln(x):
    return ln(_size(x))


def _log_beta(a, b):
    return _log_gamma(a) + _log_gamma(b) - _log_gamma(a + b)


# ---- the distributions ----
def _normal_pdf(x, mean=0, sd=1):
    sd = _positive(sd)
    return exp(-((x - mean) / sd)**2 / 2) / (sd * sqrt(2 * Num.pi()))


def _normal_cdf(x, mean=0, sd=1):
    return _call("erfc", (mean - x) / (_positive(sd) * sqrt(Num(2)))) / 2


def _gamma_pdf(x, shape, scale=1):
    k, scale = _positive(shape), _positive(scale)
    y = _size(x / scale)
    return _only(_not_below(x), (k - 1) * ln(y) - y - _log_gamma(k)) / scale


def _gamma_cdf(x, shape, scale=1):
    return _call("gamma_part", shape, x / _positive(scale))


def _beta_pdf(x, a, b):
    a, b = _positive(a), _positive(b)
    return _only(_not_below(x) * _not_below(1 - x),
                 (a - 1) * _ln(x) + (b - 1) * _ln(1 - x) - _log_beta(a, b))


def _beta_cdf(x, a, b):
    return _call("beta_part", x, _positive(a), _positive(b))


def _t_pdf(x, df):
    df = _positive(df)
    return exp(-(df + 1) / 2 * ln(1 + x * x / df) - _log_beta(df / 2, Num("0.5"))) / sqrt(df)


def _t_cdf(x, df):
    df = _positive(df)
    return (1 + sign(x) * (1 - _call("beta_part", df / (df + x * x), df / 2, Num("0.5")))) / 2


def _f_pdf(x, df1, df2):
    a, b = _positive(df1) / 2, _positive(df2) / 2
    return _only(_not_below(x), a * ln(a / b) + (a - 1) * _ln(x) - (a + b) * ln(1 + a / b * _size(x))
                 - _log_beta(a, b))


def _f_cdf(x, df1, df2):
    a, b = _positive(df1) / 2, _positive(df2) / 2
    x = x * _not_below(x)
    return _call("beta_part", a * x / (a * x + b), a, b)


def _exponential_pdf(x, scale=1):
    scale = _positive(scale)
    return _only(_not_below(x), -_size(x) / scale) / scale


def _exponential_cdf(x, scale=1):
    return _not_below(x) * (1 - exp(-_size(x) / _positive(scale)))


def _uniform_pdf(x, a=0, b=1):
    return _not_below(x - a) * _not_below(b - x) / _positive(b - a)


def _uniform_cdf(x, a=0, b=1):
    part = (x - a) / _positive(b - a)
    return (_size(part) - _size(part - 1) + 1) / 2        # from 0 to 1


def _whole(k):
    """1 at whole numbers, and 0 elsewhere."""
    return 1 + sign(floor(k) - k)


def _ln_chance(p):
    """ln(p), so that 0*ln(0) is 0."""
    return ln(p + Num("1e-300"))


def _binomial_pmf(k, n, p):
    rest, inside = n - k, _not_below(k) * _not_below(n - k) * _whole(k)
    return _only(inside, _log_gamma(n + 1) - _log_gamma(_size(k) + 1) - _log_gamma(_size(rest) + 1)
                 + k * _ln_chance(p) + rest * _ln_chance(1 - p))


def _binomial_cdf(k, n, p):
    k = floor(k)
    return _not_below(k) * _call("beta_part", 1 - p, n - k, k + 1)


def _poisson_pmf(k, mean):
    return _only(_not_below(k) * _whole(k), k * _ln_chance(mean) - mean - _log_gamma(_size(k) + 1))


def _poisson_cdf(k, mean):
    k = floor(k)
    return _not_below(k) * (1 - _call("gamma_part", _size(k) + 1, mean))


_FORMULAS = {
    "normal_pdf": _normal_pdf, "normal_cdf": _normal_cdf,
    "gamma_pdf": _gamma_pdf, "gamma_cdf": _gamma_cdf,
    "beta_pdf": _beta_pdf, "beta_cdf": _beta_cdf,
    "t_pdf": _t_pdf, "t_cdf": _t_cdf,
    "chi_square_pdf": lambda x, df: _gamma_pdf(x, df / 2, _as_expr(2)),
    "chi_square_cdf": lambda x, df: _gamma_cdf(x, df / 2, _as_expr(2)),
    "f_pdf": _f_pdf, "f_cdf": _f_cdf,
    "exponential_pdf": _exponential_pdf, "exponential_cdf": _exponential_cdf,
    "uniform_pdf": _uniform_pdf, "uniform_cdf": _uniform_cdf,
    "binomial_pmf": _binomial_pmf, "binomial_cdf": _binomial_cdf,
    "poisson_pmf": _poisson_pmf, "poisson_cdf": _poisson_cdf,
}
