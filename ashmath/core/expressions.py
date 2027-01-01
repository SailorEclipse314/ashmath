"""Formulas: tracing a function, simplifying it and printing it."""

from numbers import Rational
from types import MethodType

from .integers import _digits, _gcd, _int_to_str, _product
from .state import _comparing, _keeps_units, LIBRARY, _Live, _naming, _only_numbers, _tracing, _units, _WithUnits
from .num import Num
from .functions import imag, real, root, _SLOPES
from .dual import _Dual
from . import functions as _functions

__all__ = []


# ---------------------------------------------------------------------------
# Formulas
#
# To find a formula, f is called once with a stand-in for x (an Expr).
# Instead of computing, every operation records itself, so what comes back
# is f written out as a tree: x**2 * sin(x) becomes * ( ** (x, 2), sin(x) ).
# The derivative is then worked out on that tree with the usual rules,
# tidying up as it goes (0 + a is a, 1 * a is a, x * x is x**2, ...).
# ---------------------------------------------------------------------------

class _CantWrite(Exception):
    """f did something (like an if statement) that a formula can't record."""


class _Condition:
    """An inequality between formulas, such as x**2 + y**2 < 4. It holds where `inside` is above 0,
    or where it is 0 too if it isn't strict. Join two with & or |, and turn one around with ~."""

    __slots__ = ("inside", "strict", "parts")

    def __init__(self, inside, strict, *parts):
        self.inside, self.strict = inside, strict
        self.parts = parts            # how it was written: "<" and its two sides, "&" and two
        #                               conditions, or "~" and one

    def _text(self, var):
        op, *parts = self.parts
        texts = [_text(p, var)[0] if isinstance(p, Expr) else p._text(var) for p in parts]
        if op == "~":
            return f"~({texts[0]})"
        if op in "&|":                # < binds less than &, so each needs brackets
            texts = [f"({t})" if p.parts[0] not in ("~", op) else t for p, t in zip(parts, texts)]
        return f"{texts[0]} {op} {texts[1]}"

    def _with(self, other, sign):
        if not isinstance(other, _Condition):
            return NotImplemented
        a, b = self.inside, other.inside          # the lower or the higher of the two
        return _Condition((a + b + sign * abs(a - b)) / 2, self.strict and other.strict,
                          "&" if sign < 0 else "|", self, other)

    def __and__(self, other):
        return self._with(other, -1)

    def __or__(self, other):
        return self._with(other, 1)

    def __invert__(self):
        return _Condition(-self.inside, not self.strict, "~", self)

    def __bool__(self):                           # "and" and "a < x < b" need a yes or no
        raise _CantWrite


def _comparison(op):
    def compare(self, other):
        other = _as_expr(other) if _comparing[0] else None
        if other is None:
            raise _CantWrite
        return _Condition(self - other if op[0] == ">" else other - self, len(op) == 1, op, self, other)
    return compare


class Expr:
    """A piece of a formula. derivative() and formula() make these."""

    __slots__ = ("op", "args", "key")

    def __init__(self, op, *args):
        self.op, self.args = op, args
        self.key = (op,) + tuple(
            a.key if isinstance(a, Expr) else
            ("num", str(a)) if isinstance(a, (Num, _WithUnits)) else a for a in args)

    def __repr__(self):
        return _text(self, _NAMES_IN_ORDER)[0]

    def _stop(self, *args):
        raise _CantWrite

    __bool__ = __float__ = __int__ = __complex__ = __index__ = _stop
    __lt__, __le__, __gt__, __ge__ = map(_comparison, ("<", "<=", ">", ">="))
    __eq__ = __ne__ = _stop
    __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = __round__ = _stop
    is_real = is_integer = _stop
    __hash__ = None

    def __add__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_add(self, other)

    def __radd__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_add(other, self)

    def __sub__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_sub(self, other)

    def __rsub__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_sub(other, self)

    def __mul__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_mul(self, other)

    def __rmul__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_mul(other, self)

    def __truediv__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_div(self, other)

    def __rtruediv__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_div(other, self)

    def __pow__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_pow(self, other)

    def __rpow__(self, other):
        other = _as_expr(other)
        return NotImplemented if other is None else _s_pow(other, self)

    def __neg__(self):
        return _s_neg(self)

    def __pos__(self):
        return self

    def __abs__(self):
        return _call("abs", self)

    @property
    def real(self):
        return real(self)

    @property
    def imag(self):
        return imag(self)


def _as_expr(v):
    """A number or Expr as an Expr (None if it isn't one)."""
    if isinstance(v, _Live):
        v = v._now()
    if isinstance(v, Expr):
        return v
    if isinstance(v, (int, float, complex)):
        v = Num(v)
    if isinstance(v, _WithUnits) and not _units[0]:
        return v._as_letter()
    if not isinstance(v, Num):
        return Expr("c", Num(v.numerator)) / Expr("c", Num(v.denominator)) if isinstance(v, Rational) else None
    if v.is_real() and not v.is_integer():
        if v == Num.pi():
            return Expr("pi")
        if v == Num.e():
            return Expr("e")
    return Expr("c", v)


def _K(v):
    return Expr("c", Num(v))


def _is_c(a, v=None):
    """Is a a plain number (and equal to v, if v is given)?"""
    return a.op == "c" and (v is None or a.args[0] == v)


def _cv(a):
    return a.args[0]


def _is_negative(a):
    return a.op == "c" and _cv(a).is_real() and _cv(a) < 0


def _power_parts(a):
    """a as (base, exponent): x**3 is (x, 3), x is (x, 1)."""
    if a.op == "**" and _is_c(a.args[1]):
        return a.args[0], _cv(a.args[1])
    return a, Num(1)


# The special functions a formula can hold, with their derivative rules (x is
# the input and y the output). None: no rule that is itself such a formula.
_SPECIAL_SLOPES = {
    "erf": lambda x, y: 2 * _call("exp", -x**2) / _call("sqrt", Expr("pi")),
    "erfc": lambda x, y: -2 * _call("exp", -x**2) / _call("sqrt", Expr("pi")),
    "erfi": lambda x, y: 2 * _call("exp", x**2) / _call("sqrt", Expr("pi")),
    "dawson": lambda x, y: 1 - 2 * x * y,
    "fresnels": lambda x, y: _call("sin", Expr("pi") * x**2 / 2),
    "fresnelc": lambda x, y: _call("cos", Expr("pi") * x**2 / 2),
    "ei": lambda x, y: _call("exp", x) / x,
    "e1": lambda x, y: -_call("exp", -x) / x,
    "li": lambda x, y: 1 / _call("ln", x),
    "si": lambda x, y: _call("sin", x) / x,
    "ci": lambda x, y: _call("cos", x) / x,
    "shi": lambda x, y: _call("sinh", x) / x,
    "chi": lambda x, y: _call("cosh", x) / x,
    "lambertw": lambda x, y: _call("exp", -y) / (1 + y),
    "gamma": lambda x, y: y * _call("digamma", x),
    "loggamma": lambda x, y: _call("digamma", x),
    "digamma": None,
    "zeta": None,
    "dirichlet_eta": None,
}


def _of(name, *args):
    """name(x, a, b, ...) as a formula, for a function with parameters."""
    while len(args) > 2 and _is_c(args[-1], 1):     # those that are 1 can be left out
        args = args[:-1]
    return Expr("of", name, *args)


# The special functions with parameters that a formula can hold, with their derivative by the first
# input. The parameters after that may not depend on the variable.
_PARAMETER_SLOPES = {
    "mittag_leffler": lambda x, a, b=None, c=None:
        (_K(1) if c is None else c) * _of("mittag_leffler", x, a, a + (_K(1) if b is None else b),
                                          (_K(1) if c is None else c) + 1),
}


def _named(name):
    """The function of that name: sin, or a special function like erf."""
    return LIBRARY[name] if name in _SPECIAL_SLOPES else getattr(_functions, name)


# Building blocks that tidy up as they go.
def _s_neg(a):
    if _is_c(a):
        return _K(-_cv(a))
    if a.op == "neg":
        return a.args[0]
    if a.op == "-":
        return Expr("-", a.args[1], a.args[0])
    return Expr("neg", a)


def _s_add(a, b):
    if _is_c(a, 0):
        return b
    if _is_c(b, 0):
        return a
    if _is_c(a) and _is_c(b):
        return _K(_cv(a) + _cv(b))
    if b.op == "neg":
        return _s_sub(a, b.args[0])
    if _is_negative(b):
        return _s_sub(a, _K(-_cv(b)))
    if a.op == "neg":
        return _s_sub(b, a.args[0])
    if a.key == b.key:
        return _s_mul(_K(2), a)
    return Expr("+", a, b)


def _s_sub(a, b):
    if _is_c(b, 0):
        return a
    if _is_c(a, 0):
        return _s_neg(b)
    if _is_c(a) and _is_c(b):
        return _K(_cv(a) - _cv(b))
    if a.key == b.key:
        return _K(0)
    if b.op == "neg":
        return _s_add(a, b.args[0])
    if _is_negative(b):
        return _s_add(a, _K(-_cv(b)))
    return Expr("-", a, b)


def _s_mul(a, b):
    if _is_c(a, 0) or _is_c(b, 0):
        return _K(0)
    if _is_c(a, 1):
        return b
    if _is_c(b, 1):
        return a
    if _is_c(a) and _is_c(b):
        return _K(_cv(a) * _cv(b))
    if _is_c(b):                                   # numbers go first
        return _s_mul(b, a)
    if a.op == "neg":
        return _s_neg(_s_mul(a.args[0], b))
    if b.op == "neg":
        return _s_neg(_s_mul(a, b.args[0]))
    if _is_negative(a):
        return _s_neg(_s_mul(_K(-_cv(a)), b))
    if b.op == "*" and _is_c(b.args[0]):           # 2*(3*x) is 6*x
        return _s_mul(_s_mul(a, b.args[0]), b.args[1])
    if a.op == "*" and _is_c(a.args[0]) and not _is_c(a.args[1]):
        return _s_mul(a.args[0], _s_mul(a.args[1], b))
    if b.op == "/":                                # a*(b/c) is a*b/c
        return _s_div(_s_mul(a, b.args[0]), b.args[1])
    if a.op == "/" and not _is_c(a):
        return _s_div(_s_mul(a.args[0], b), a.args[1])
    (x, m), (y, n) = _power_parts(a), _power_parts(b)
    if x.key == y.key and not _is_c(x):            # x**m * x**n is x**(m+n)
        return _s_pow(x, _K(m + n))
    return Expr("*", a, b)


def _s_div(a, b):
    if _is_c(b, 0):
        raise ZeroDivisionError("division by zero")
    if _is_c(a, 0):
        return _K(0)
    if _is_c(b, 1):
        return a
    if _is_c(b, -1):
        return _s_neg(a)
    if a.key == b.key:
        return _K(1)
    if _is_c(a) and _is_c(b):
        q = _cv(a) / _cv(b)
        short = all(not part[0] or _digits(part[0]) < Num.precision - 5 for part in q._z)
        if short and q * _cv(b) == _cv(a):         # only if exact: keep 1/3
            return _K(q)
    if a.op == "neg":
        return _s_neg(_s_div(a.args[0], b))
    if b.op == "neg":
        return _s_neg(_s_div(a, b.args[0]))
    if _is_negative(b):
        return _s_neg(_s_div(a, _K(-_cv(b))))
    if a.op == "/":                                # (a/b)/c is a/(b*c)
        return _s_div(a.args[0], _s_mul(a.args[1], b))
    if b.op == "/":                                # a/(b/c) is a*c/b
        return _s_div(_s_mul(a, b.args[1]), b.args[0])
    (x, m), (y, n) = _power_parts(a), _power_parts(b)
    if x.key == y.key and not _is_c(x):            # x**m / x**n is x**(m-n)
        return _s_pow(x, _K(m - n))
    return Expr("/", a, b)


def _s_pow(a, b):
    if _is_c(b, 0) or _is_c(a, 1):
        return _K(1)
    if _is_c(b, 1):
        return a
    if _is_c(b, -1):
        return _s_div(_K(1), a)
    if _is_c(a) and _is_c(b) and _cv(b).is_integer() and 0 <= _cv(b) <= 64:
        return _K(_cv(a) ** _cv(b))
    if (a.op == "**" and _is_c(a.args[1]) and _is_c(b)
            and _cv(b).is_integer()):             # (x**m)**n is x**(m*n)
        return _s_pow(a.args[0], _K(_cv(a.args[1]) * _cv(b)))
    return Expr("**", a, b)


def _call(name, a):
    """name(a) as a formula, e.g. sin(x)."""
    if _is_c(a):                    # sin(0) is 0, but sin(2) stays sin(2)
        saved, _tracing[0] = _tracing[0], 0
        try:
            v = abs(_cv(a)) if name == "abs" else _named(name)(_cv(a))
            if v.is_integer() and _digits(v._re[0]) <= 30:
                return Expr("c", v)
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
        finally:
            _tracing[0] = saved
    if name == "ln" and a.op == "e":
        return _K(1)
    if name == "exp" and a.op == "f" and a.args[0] == "ln":
        return a.args[1]                           # exp(ln(x)) is x
    if name == "real" and a.op == "f" and a.args[0] == "conjugate":
        return _call("real", a.args[1])
    return Expr("f", name, a)


# ---- the derivative of a formula ----
def _diff(t, memo, k=0):
    """The derivative of formula t, with respect to variable number k."""
    if id(t) in memo:
        return memo[id(t)][1]
    op, args = t.op, t.args
    if op == "x":
        d = _K(1 if args[0] == k else 0)
    elif op in ("c", "pi", "e", "euler_gamma", "q"):
        d = _K(0)
    elif op == "neg":
        d = _s_neg(_diff(args[0], memo, k))
    elif op == "f" and args[0] in ("real", "imag", "conjugate", "abs", "arg"):
        name, a = args
        da = _diff(a, memo, k)
        if name in ("real", "imag", "conjugate"):
            d = _call(name, da)
        elif name == "abs":            # slope along the real axis
            if _is_c(da) and _cv(da).is_real():
                d = _s_mul(da, _s_div(_call("real", a), t))
            else:
                d = _s_div(_call("real", _s_mul(_call("conjugate", a), da)), t)
        else:
            d = _s_div(_call("imag", _s_mul(_call("conjugate", a), da)),
                       _s_pow(_call("abs", a), _K(2)))
    elif op == "f" and args[0] == "Num":
        d = _K(0)
    elif op == "f":
        name, a = args
        da = _diff(a, memo, k)
        rule = _SLOPES.get(name) or _SPECIAL_SLOPES[name]
        if _is_c(da, 0):
            d = da
        elif rule is None:
            raise _CantWrite(f"there is no formula for the derivative of {name}")
        else:
            d = _s_mul(_as_expr(rule(a, t)), da)
    elif op == "of":
        name, a, *parameters = args
        da = _diff(a, memo, k)
        if name not in _PARAMETER_SLOPES or not all(_is_c(_diff(p, memo, k), 0) for p in parameters):
            raise _CantWrite(f"there is no formula for the derivative of {name}")
        d = da if _is_c(da, 0) else _s_mul(_PARAMETER_SLOPES[name](a, *parameters), da)
    elif op == "u":
        d = _unknown_slope(t, memo, k)
    elif op == "root":
        a, n = args
        d = _s_mul(_s_div(t, _s_mul(_K(n), a)), _diff(a, memo, k))
    else:
        a, b = args
        da, db = _diff(a, memo, k), _diff(b, memo, k)
        if op == "+":
            d = _s_add(da, db)
        elif op == "-":
            d = _s_sub(da, db)
        elif op == "*":                            # product rule
            d = _s_add(_s_mul(da, b), _s_mul(a, db))
        elif op == "/":                            # quotient rule
            if _is_c(db, 0):
                d = _s_div(da, b)
            else:
                d = _s_div(_s_sub(_s_mul(da, b), _s_mul(a, db)),
                           _s_pow(b, _K(2)))
        elif _is_c(db, 0):                         # x**n
            d = _s_mul(_s_mul(b, _s_pow(a, _s_sub(b, _K(1)))), da)
        elif _is_c(da, 0):                         # n**x
            d = _s_mul(_s_mul(t, _call("ln", a)), db)
        else:                                      # f**g
            d = _s_mul(t, _s_add(_s_mul(db, _call("ln", a)),
                                 _s_div(_s_mul(b, da), a)))
    memo[id(t)] = (t, d)          # keep t alive so its id isn't reused
    return d


def _unknown_slope(t, memo, k):
    """The derivative of an unknown function, by the chain rule."""
    name, names, orders, *inside = t.args
    d = _K(0)
    for i, a in enumerate(inside):
        more = orders[:i] + (orders[i] + 1,) + orders[i + 1:]
        d = _s_add(d, _s_mul(Expr("u", name, names, more, *inside), _diff(a, memo, k)))
    return d


def _fraction(n, d=1):
    """A coefficient n/d, kept exact and in lowest terms."""
    n, d = Num(n), Num(d)
    if not d:
        raise ZeroDivisionError("division by zero")
    if d < 0:
        n, d = -n, -d
    if n.is_real():
        shift = max(0, -n._re[1], -d._re[1])     # make both whole numbers
        if shift <= 50:
            n, d = n * 10 ** shift, d * 10 ** shift
            if n.is_integer() and d.is_integer():
                g = _gcd(int(n), int(d))
                if g > 1:
                    n, d = Num(int(n) // g), Num(int(d) // g)
    return n, d


def _f_mul(a, b):
    return _fraction(a[0] * b[0], a[1] * b[1])


def _f_add(a, b):
    return _fraction(a[0] * b[1] + b[0] * a[1], a[1] * b[1])


def _term_key(factors):
    return tuple(sorted((k, str(p)) for k, (b, p) in factors.items()))


def _single(coef, factors):
    """A sum holding just one term."""
    if not coef[0]:
        return {}
    for k, (b, p) in factors.items():            # sqrt(2)**2 is 2
        if b.op == "f" and b.args[0] == "sqrt" and _is_c(b.args[1]) and p.is_integer() \
                and abs(p) >= 2 and _cv(b.args[1]).is_real():
            n = int(p / 2) if p > 0 else -int(-p / 2)
            inside, rest = _cv(b.args[1]) ** abs(n), {j: v for j, v in factors.items() if j != k}
            if p - 2 * n:
                rest[k] = (b, p - 2 * n)
            return _single(_f_mul(coef, (inside, Num(1)) if n > 0 else (Num(1), inside)), rest)
    return {_term_key(factors): (coef, factors)}


def _atom(base, power=1):
    return _single((Num(1), Num(1)), {repr(base.key): (base, Num(power))})


def _sum_add(s, t):
    out = dict(s)
    for k, (c, f) in t.items():
        if k in out:
            c = _f_add(out[k][0], c)
            if not c[0]:
                del out[k]
                continue
        out[k] = (c, f)
    return out


def _sum_scale(s, coef):
    return {k: (_f_mul(c, coef), f) for k, (c, f) in s.items()}


def _sum_mul(s, t, expand=False):
    if not expand and len(s) > 1 and len(t) > 1:  # keep (a+b)*(c+d) as is
        s, t = _atomize(s), _atomize(t)
    for big, small in ((s, t), (t, s)):          # (a+b) * (a+b)**2 is (a+b)**3
        if not expand and len(big) > 1 and len(small) == 1:
            key = repr(_build(big).key)
            if key in next(iter(small.values()))[1]:
                s, t = small, _atomize(big)
    out = {}
    for c1, f1 in s.values():
        for c2, f2 in t.values():
            f = dict(f1)
            for k, (b, p) in f2.items():
                p = f[k][1] + p if k in f else p
                if p:
                    f[k] = (b, p)
                else:
                    del f[k]
            out = _sum_add(out, _single(_f_mul(c1, c2), f))
    return out


def _constant_of(s):
    """The value of s if it's a plain number, else None."""
    if not s:
        return Num(0)
    if len(s) == 1:
        (c, f), = s.values()
        if not f:
            return c[0] / c[1]
    return None


def _terms(t, memo):
    """Formula t as a sum of terms (see above)."""
    if id(t) in memo:
        return memo[id(t)][1]
    op, args = t.op, t.args
    if op in ("x", "pi", "e", "euler_gamma", "q"):
        s = _atom(t)
    elif op == "c":
        s = _single(_fraction(args[0]), {})
    elif op == "f" and args[0] == "sqrt":       # sqrt(y) is y**0.5
        inner = _terms(args[1], memo)
        n = _constant_of(inner)
        if n is not None:
            r = _call("sqrt", _K(n))
            s = _single(_fraction(r.args[0]), {}) if r.op == "c" else _atom(r)
        else:
            s = _power(inner, Num("0.5"))
    elif op == "f":
        inner = _simplify(args[1])
        r = _call(args[0], inner)
        s = _single(_fraction(r.args[0]), {}) if r.op == "c" else _atom(r)
    elif op == "u":
        s = _atom(Expr("u", *args[:3], *[_simplify(a) for a in args[3:]]))
    elif op == "of":
        s = _atom(Expr("of", args[0], *[a if a.op == "c" else _simplify(a) for a in args[1:]]))
    elif op == "root":
        s = _atom(Expr("root", _simplify(args[0]), args[1]))
    elif op == "neg":
        s = _sum_scale(_terms(args[0], memo), (Num(-1), Num(1)))
    else:
        a, b = _terms(args[0], memo), _terms(args[1], memo)
        if op == "+":
            s = _sum_add(a, b)
        elif op == "-":
            s = _sum_add(a, _sum_scale(b, (Num(-1), Num(1))))
        elif op == "*":
            s = _sum_mul(a, b)
        elif op == "/":
            s = _sum_mul(a, _power(b, Num(-1)))
        else:
            n = _constant_of(b)
            s = _power(a, n) if n is not None and n.is_real() else \
                _atom(Expr("**", _build(a), _build(b)))
    memo[id(t)] = (t, s)
    return s


def _power(s, n):
    """s ** n for a real number n."""
    if len(s) > 1:
        s = _pythagoras(dict(s))
    if not n:
        return _single((Num(1), Num(1)), {})
    if n == 1:
        return s
    if not s:
        if n < 0:
            raise ZeroDivisionError("division by zero")
        return {}
    if len(s) == 1 and n.is_integer():           # (2*x**3)**2 is 4*x**6
        (c, f), = s.values()
        if c[0].is_real() or n > 0:
            k = int(n)
            coef = _fraction(c[0] ** abs(k), c[1] ** abs(k))
            if k < 0:
                coef = _fraction(coef[1], coef[0])
            return _single(coef, {key: (b, p * n) for key, (b, p) in f.items()})
    if len(s) == 1:
        (c, f), = s.values()
        if c == (Num(1), Num(1)) and len(f) == 1:  # x**a ** b
            (key, (b, p)), = f.items()
            if p == 1:
                return _single(c, {key: (b, n)})
    whole = _atomize(s)
    if not whole:                                # it was 0 after all
        return _power(whole, n)
    (c, f), = whole.values()
    if n.is_integer() and (c[0].is_real() or n > 0):
        return _power(whole, n)
    return _atom(_build_plain(s), n)


def _simplify(t):
    return _build(_terms(t, {}))


def _sorted_terms(s):
    def x_power(term):
        for b, p in term[1].values():
            if b.op == "x" and p.is_real():
                return p
        return Num(0)
    return sorted(s.values(), key=lambda term: -x_power(term))  # x**2 before x


def _pythagoras(s):
    """Use sin(u)**2 + cos(u)**2 = 1: a*sin(u)**2*R + a*cos(u)**2*R is a*R."""
    changed = True
    while changed:
        changed = False
        for key, (c, f) in list(s.items()):
            for k, (b, p) in f.items():
                if not (b.op == "f" and b.args[0] == "sin" and p == 2):
                    continue
                partner = Expr("f", "cos", b.args[1])
                pk = repr(partner.key)
                rest = {kk: v for kk, v in f.items() if kk != k}
                other = dict(rest)               # R may have a cos(u) in it as well
                _merge(other, pk, partner, Num(2))
                ok = _term_key(other)
                if ok in s and s[ok][0] == c:
                    del s[key], s[ok]
                    s = _sum_add(s, _single(c, rest))
                    changed = True
                    break
            if changed:
                break
    return s


def _build(s):
    """Write a sum of terms back out as a formula."""
    s = _pythagoras(dict(s))
    if len(s) == 1:
        return _build_term(*next(iter(s.values())))
    pulled = _factor_out(s)
    return _build_term(*pulled) if pulled else _build_plain(s)


def _build_plain(s):
    """Write a sum out term by term, without pulling anything out."""
    s = _pythagoras(dict(s))
    if not s:
        return _K(0)
    return _build_sum([_build_term(c, f) for c, f in _sorted_terms(s)])


def _atomize(s):
    """s as a single term: 2*x + 2 becomes 2 * (x + 1)."""
    if len(s) <= 1:
        return s
    s = _pythagoras(dict(s))
    if len(s) <= 1:
        return s
    pulled = _factor_out(s, numbers_alone=True)
    return _single(*pulled) if pulled else _atom(_build_plain(s))


def _merge(factors, key, base, power):
    p = factors[key][1] + power if key in factors else power
    if p:
        factors[key] = (base, p)
    else:
        factors.pop(key, None)


def _factor_out(s, numbers_alone=False):
    """(coefficient, factors) for s with what every term shares pulled out,
    the rest left as one factor in brackets. None if nothing is shared."""
    terms = _sorted_terms(s)
    if len(terms) < 2:
        return None
    common = {}
    for k, (b, p) in terms[0][1].items():
        powers = [f[k][1] for c, f in terms if k in f]
        if len(powers) == len(terms) and all(q.is_real() for q in powers):
            if all(q > 0 for q in powers) and b.op != "x":
                common[k] = (b, min(powers))
            elif all(q < 0 for q in powers):     # common denominator
                common[k] = (b, min(powers))
    coefs = [c for c, f in terms]
    g, d = Num(1), Num(1)
    if all(n.is_integer() and n.is_real() and dd.is_integer() for n, dd in coefs):
        g = Num(0)
        for n, dd in coefs:
            g = Num(_gcd(int(g), int(n)))
        if all(dd == coefs[0][1] for n, dd in coefs):
            d = coefs[0][1]
    if not common and not numbers_alone:   # a number only along with something else
        g = Num(1)
    if all(n.is_real() and n < 0 for n, dd in coefs):
        g = -g                           # -a - b is -(a + b)
    if not common and d == 1 and g == 1:
        return None
    inner = {}
    for c, f in terms:
        f = dict(f)
        spread = []
        for k, (b, p) in common.items():
            q = f[k][1] - p
            if b.op in "+-" and q.is_integer() and 0 < q <= 3:
                spread.append((b, int(q)))       # multiply this one out
                del f[k]
            elif q:
                f[k] = (b, q)
            else:
                del f[k]
        for k, (b, p) in list(f.items()):  # multiply out brackets left inside
            if b.op in "+-" and p.is_integer() and 0 < p <= 3:
                spread.append((b, int(p)))
                del f[k]
        term = _single(_f_mul(c, (d, g)), f)
        for b, q in spread:
            for _ in range(q):
                term = _sum_mul(term, _terms(b, {}), expand=True)
        inner = _sum_add(inner, term)
    if not inner:                      # it all cancels once the brackets are gone
        return (Num(0), Num(1)), {}
    factors = dict(common)
    for k, (b, p) in common.items():   # cancel: (x**2 - 1)/(x - 1)**3 is 1/(x - 1)**2
        while p < 0:
            smaller = _poly_divide(inner, _terms(b, {}))
            if smaller is None:
                break
            inner, p = smaller, p + 1
        if p:
            factors[k] = (b, p)
        else:
            del factors[k]
    coef = _fraction(g, d)
    leading = _sorted_terms(inner)[0][0][0]
    if coef[0].is_real() and coef[0] < 0 and leading.is_real() and leading < 0:
        coef = (-coef[0], coef[1])     # -2*(3*x - x**3) is 2*(x**3 - 3*x)
        inner = _sum_scale(inner, (Num(-1), Num(1)))
    if len(inner) > 1:                 # what's left may share something too
        inner = _atomize(inner)
        if not inner:                  # 1 - sin(x)**2 - cos(x)**2 is 0
            return (Num(0), Num(1)), {}
    for c, f in inner.values():
        coef = _f_mul(coef, c)
        for k, (b, p) in f.items():
            _merge(factors, k, b, p)
    return coef, factors


def _poly(s):
    """A sum as (variable, {power: coefficient}), or None if it isn't a
    polynomial in one variable."""
    out, var = {}, None
    for c, f in s.values():
        if not c[0].is_real() or len(f) > 1:
            return None
        power = 0
        if f:
            (b, p), = f.values()
            if b.op != "x" or not p.is_integer() or p < 0:
                return None
            if var is not None and b.args[0] != var:
                return None
            var, power = b.args[0], int(p)
        out[power] = c
    return var, out


def _poly_divide(top, bottom):
    """top / bottom if it divides exactly (both polynomials in x), else None."""
    a, b = _poly(top), _poly(bottom)
    if not a or not b or a[0] is None or (b[0] is not None and a[0] != b[0]):
        return None
    var, a, b = a[0], a[1], b[1]
    if not a or not b or max(b) == 0 or max(a) < max(b):
        return None
    lead = max(b)
    quotient = {}
    while a and max(a) >= lead:
        k = max(a) - lead
        q = _f_mul(a[max(a)], (b[lead][1], b[lead][0]))
        quotient[k] = q
        for j, c in b.items():
            v = _f_add(a.get(j + k, (Num(0), Num(1))), _f_mul((-q[0], q[1]), c))
            if v[0]:
                a[j + k] = v
            else:
                a.pop(j + k, None)
    if a:
        return None
    out = {}
    x = Expr("x", var)
    for k, c in quotient.items():
        out = _sum_add(out, _single(c, {repr(x.key): (x, Num(k))} if k else {}))
    return out


def _build_sum(parts):
    # start with a term that isn't negative, if there is one
    for i, p in enumerate(parts):
        if p.op != "neg":
            parts.insert(0, parts.pop(i))
            break
    out = parts[0]
    for p in parts[1:]:
        out = Expr("-", out, p.args[0]) if p.op == "neg" else Expr("+", out, p)
    return out


def _build_term(coef, factors):
    n, d = coef
    # x first, then other factors, then sums in brackets
    def place(bp):
        op = bp[0].op
        if op == "x":
            return 1, bp[0].args[0]      # x before y before z
        return (0 if op in ("pi", "e", "euler_gamma", "q") else 3 if op in "+-" else 2), 0
    order = sorted(factors.values(), key=place)
    top, bottom = [], []
    def show(b, p):                     # b**p, with y**0.5 written sqrt(y)
        whole, half = p, False
        if p.is_real() and not p.is_integer() and (p * 2).is_integer():
            whole, half = p - Num("0.5"), True
        parts = [] if not whole else [b if whole == 1 else Expr("**", b, Expr("c", whole))]
        return parts + ([Expr("f", "sqrt", b)] if half else [])

    for b, p in order:
        if p.is_real() and p < 0:
            bottom.extend(show(b, -p))
        else:
            top.extend(show(b, p))
    # 21/2 shows as 10.5, but 1/2 * x shows as x/2
    if d != 1 and (abs(n) != 1 or d == 10 ** (_digits(int(d)) - 1)):
        dd = int(d) if d.is_integer() else 0
        while dd and dd % 2 == 0:
            dd //= 2
        while dd and dd % 5 == 0:
            dd //= 5
        if dd == 1:                       # it's a terminating decimal
            n, d = n / d, Num(1)
    negative = n.real < 0 or (not n.real and n.imag < 0)
    if negative:
        n = -n
    if not top and not bottom and d != 1:
        # a bare fraction: written Num(2)/49 so Python reads it back exactly
        top.insert(0, Expr("f", "Num", Expr("c", n)))
    elif n != 1 or not top:
        top.insert(0, Expr("c", n))
    if d != 1:
        bottom.insert(0, Expr("c", d))
    out = _product(top)
    if bottom:
        out = Expr("/", out, _product(bottom))
    return Expr("neg", out) if negative else out


# ---- turning formulas back into numbers, and into text ----
def _evaluate(t, x, memo):
    """The value of formula t, where x is the list of variable values."""
    if id(t) in memo:
        return memo[id(t)][1]
    op, args = t.op, t.args
    if op == "x":
        v = x[args[0]]
    elif op == "c":
        v = args[0]
    elif op == "q":                       # a number with a unit
        v = args[0].si().value if _only_numbers[0] else args[0]
    elif op == "pi":
        v = Num.pi()
    elif op == "e":
        v = Num.e()
    elif op == "euler_gamma":
        v = LIBRARY[op]()
    elif op == "neg":
        v = -_evaluate(args[0], x, memo)
    elif op == "f":
        a = _evaluate(args[1], x, memo)
        v = abs(a) if args[0] == "abs" else _named(args[0])(a)
    elif op == "u":
        v = _unknown_value(args[0], args[1], args[2], [_evaluate(a, x, memo) for a in args[3:]])
    elif op == "root":
        v = root(_evaluate(args[0], x, memo), args[1])
    elif op == "of":                      # normal_pdf and so on, in a plot
        v = LIBRARY[args[0]](*[_evaluate(a, x, memo) for a in args[1:]])
    else:
        a, b = _evaluate(args[0], x, memo), _evaluate(args[1], x, memo)
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            v = a / b
        else:
            v = a ** b
    memo[id(t)] = (t, v)
    return v


def _unknown_value(name, names, orders, x):
    """The unknown function of that name, differentiated orders[i] times by its
    input number i, at x. Only another formula can hold it."""
    if any(isinstance(v, _Dual) for v in x) or not (_tracing[0] or any(isinstance(v, Expr) for v in x)):
        raise ValueError(f"{name} is an unknown function, so it has no values. To choose what it "
                         f"is, use replace: formula(f).replace({name}=lambda {', '.join(names)}: ...)")
    return Expr("u", name, names, orders, *[_as_expr(v) for v in x])


def _unknown_names(trees):
    """The names of the unknown functions in these formulas."""
    found, seen, waiting = set(), set(), list(trees)
    while waiting:
        t = waiting.pop()
        if id(t) not in seen:
            seen.add(id(t))
            if t.op == "u":
                found.add(t.args[0])
            waiting.extend(a for a in t.args if isinstance(a, Expr))
    return found


def _replaced(t, functions, memo):
    """Formula t with {name: (formula, how many inputs)} in place of unknown functions."""
    if id(t) in memo:
        return memo[id(t)][1]
    args = [_replaced(a, functions, memo) if isinstance(a, Expr) else a for a in t.args]
    if t.op == "u" and t.args[0] in functions:
        tree, count = functions[t.args[0]]
        name, names, orders, *inside = args
        if count != len(names):
            raise ValueError(f"{name} takes {len(names)} number{'s' if len(names) > 1 else ''}, "
                             f"but the function given for it takes {count}")
        for i, n in enumerate(orders):
            for _ in range(n):
                tree = _simplify(_diff(tree, {}, i))
        new = _as_expr(_evaluate(tree, inside, {}))
    elif t.op == "f":                                      # sin(0) becomes 0
        new = _call(*args)
    elif t.op in _REBUILD:
        new = _REBUILD[t.op](*args)
    else:
        new = Expr(t.op, *args)
    memo[id(t)] = t, new
    return new


_REBUILD = {"+": _s_add, "-": _s_sub, "*": _s_mul, "/": _s_div, "**": _s_pow, "neg": _s_neg}


def _put(t, x, memo):
    """Formula t with the formulas x[0], x[1], ... in place of its variables. Unlike _evaluate this also
    works with special functions, and nothing is worked out in decimals."""
    if t.op == "x":
        return x[t.args[0]]
    if id(t) not in memo:
        args = [_put(a, x, memo) if isinstance(a, Expr) else a for a in t.args]
        new = _call(*args) if t.op == "f" else _REBUILD[t.op](*args) if t.op in _REBUILD else Expr(t.op, *args)
        memo[id(t)] = t, new
    return memo[id(t)][1]


def _choices(functions, trees):
    """{name: function} from replace(), checked and written out, for _replaced."""
    there = _unknown_names(trees)
    out = {}
    for name, f in functions.items():
        if name not in there:
            raise ValueError(f"there is no unknown function {name} here"
                             + (f", only {', '.join(sorted(there))}" if there else ""))
        if not callable(f) or isinstance(f, Num):
            raise TypeError(f"give a function for {name}, like {name}=lambda t: t**2")
        tree, var = _trace(f)
        if tree is None:
            raise ValueError(f"the function for {name} can't be written as a formula: {_trace.why}")
        out[name] = tree, len(var)
    return out


_as_program = [0]        # above 0 while formulas are written for a program, which must read all digits back


def _number_text(v):
    """(text, precedence) for a number."""
    if not v.is_real():
        if v.real:
            if _as_program[0]:
                return f"Num('{v}')", 5
            im = _number_text(Num(0, abs(v.imag)))
            return f"({_number_text(v.real)[0]} {'-' if v.imag < 0 else '+'} {im[0]})", 5
        im = v.imag
        if im == 1:
            return "I", 5
        if im == -1:
            return "-I", 3
        return _number_text(im)[0] + "*I", 2
    if v.is_integer() and _digits(v._re[0]) + v._re[1] <= 40:
        text = _int_to_str(int(v))
    elif _digits(v._re[0]) <= 15:      # Python reads it back exactly
        text = str(v)
    else:
        text = f"Num('{v}')" if _as_program[0] else str(v)
    return text, 3 if text.startswith("-") else 5


def _text(t, var):
    """(text, precedence): 1 for + -, 2 for * /, 3 for unary -, 4 for **.
    var is the list of variable names."""
    op, args = t.op, t.args
    if op == "x":
        return var[args[0]], 5
    if op == "c":
        return _number_text(args[0])
    if op in ("pi", "e", "euler_gamma"):
        return op + "()", 5
    if op == "q":
        return repr(args[0]), 5
    if op == "f":
        return f"{args[0]}({_text(args[1], var)[0]})", 5
    if op == "of":
        return f"{args[0]}({', '.join(_text(a, var)[0] for a in args[1:])})", 5
    if op == "u":                           # derivative(a, 2)(t), partial(u, "x")(x, y)
        name, names, orders, *inside = args
        if len(names) == 1 and orders[0]:
            name = f"derivative({name}{'' if orders[0] == 1 else f', {orders[0]}'})"
        elif any(orders):
            by = [f'"{v}"' for v, n in zip(names, orders) for _ in range(n)]
            name = f"partial({', '.join([name] + by)})"
        return f"{name}({', '.join(_text(a, var)[0] for a in inside)})", 5
    if op == "root":
        return f"root({_text(args[0], var)[0]}, {args[1]})", 5

    def wrap(part, need):
        s, level = _text(part, var)
        return s if level >= need else f"({s})"

    if op == "neg":
        s, level = _text(args[0], var)      # -x/2 needs brackets in 2**(-x/2)
        return ("-" + s, min(level, 3)) if level >= 2 else (f"-({s})", 3)
    a, b = args
    if op == "+":
        return f"{wrap(a, 1)} + {wrap(b, 1)}", 1
    if op == "-":
        return f"{wrap(a, 1)} - {wrap(b, 2)}", 1
    if op == "*":
        return f"{wrap(a, 2)}*{wrap(b, 2)}", 2
    if op == "/":
        return f"{wrap(a, 2)}/{wrap(b, 3)}", 2
    if a.op == "c" and b.op == "c" and not _cv(b).is_integer() and _cv(a).is_integer():
        return f"Num({wrap(a, 0)})**{wrap(b, 3)}", 4    # 2**0.3 would be a float
    return f"{wrap(a, 5)}**{wrap(b, 3)}", 4


_NAMES = {"pi", "e", "I", "Num", "derivative", "formula", "root", "log", "abs",
          "partial", "integral", "find_root", "contour_integral", "circle",
          "arc", "line", "curve", "Vector", "dot", "cross", "gradient",
          "divergence", "curl", "line_integral", "laplacian",
          "directional_derivative", "Matrix", "det", "solve", "inverse",
          "antiderivative", "euler_gamma", "jacobian", "polyroots", "solve_ode", "solve_fde", "solve_bvp", "solve_pde"}


_NAMES_IN_ORDER = ["x", "y", "z", "w", "u", "v", "s", "t"] + \
    [f"x{i}" for i in range(1, 100)]


def _var_names(f):
    """The names of f's variables, for printing: ['x', 'y'] for lambda x, y: ..."""
    code = getattr(f, "__code__", None)
    if getattr(f, "_names", None) is not None:
        return list(f._names)            # parts of vector fields
    if isinstance(f, _Formula):
        return list(f.vars)
    if code is None or LIBRARY.get(getattr(f, "__name__", None)) is f:
        return ["x"]                     # sin, cos, ... from this file
    names = list(code.co_varnames[:code.co_argcount])
    if isinstance(f, MethodType):        # like X.cdf(x, upper=False): only x
        names = names[1:len(names) - len(f.__defaults__ or ())] or names[:1]
    if not names:
        raise TypeError("the function needs at least one variable")
    spare = (n for n in _NAMES_IN_ORDER if n not in names)
    taken = _NAMES | _SLOPES.keys() | _SPECIAL_SLOPES.keys() | _PARAMETER_SLOPES.keys()
    return [next(spare) if n in taken else n for n in names]


def _trace(f):
    """f written out as a formula tree, or None if that can't be done."""
    if isinstance(f, _Formula):
        if f.tree is None:               # a transform or a fractional derivative without one
            _trace.why = "it has no formula itself"
        return f.tree, f.vars
    var = _var_names(f)
    _tracing[0] += 1
    _naming[0] += 1
    try:
        tree = _as_expr(f(*[Expr("x", k) for k in range(len(var))]))
        if tree is None:
            raise TypeError("the function must return a number")
        return tree, var
    except _CantWrite as problem:
        _trace.why = str(problem) or "it uses an if statement or a comparison on its variables"
    except Exception as problem:
        _trace.why = f"writing it out gave {type(problem).__name__}: {problem}"
    finally:
        _tracing[0] -= 1
        _naming[0] -= 1
    return None, var


def _has_units(t):
    """Is there a number with a unit in this formula?"""
    todo, seen = [t], set()              # parts can be shared, so look at each only once
    while todo:
        t = todo.pop()
        if t.op == "q":
            return True
        if id(t) not in seen:
            seen.add(id(t))
            todo.extend(a for a in t.args if isinstance(a, Expr))
    return False


class _Formula:
    """A function that is also a formula: call it, or print it."""

    _direct, _has_units = None, False    # for kinds of formulas that set themselves up

    def __init__(self, tree, var=("x",), direct=None):
        self.tree, self.vars = tree, list(var)
        self._direct = direct        # does the same without the formula, and looks after units
        self._has_units = direct is not None and _has_units(tree)

    def __call__(self, *x):
        if len(x) != len(self.vars):
            raise TypeError(f"this function takes {len(self.vars)} "
                            f"number{'s' if len(self.vars) > 1 else ''}, "
                            f"not {len(x)}")
        # tidying a formula can lose the unit of a 0 or hide units that don't fit
        if self._direct is not None and (self._has_units and not _tracing[0]
                                         or any(_keeps_units(v) for v in x)):
            return self._direct(*x)
        x = [v if isinstance(v, (_Dual, Expr, _WithUnits)) else Num(v) for v in x]
        v = _evaluate(self.tree, x, {})
        return v if isinstance(v, (Num, _Dual, Expr, _WithUnits)) else Num(v)

    @property
    def text(self):
        """Just the formula, without 'lambda x:'."""
        return _text(self.tree, self.vars)[0]

    def __repr__(self):
        return f"lambda {', '.join(self.vars)}: {self.text}"

    __str__ = __repr__

    def replace(self, **functions):
        """The formula with real functions in place of unknown ones, see UnknownFunction:

            f = derivative(lambda t: a(t)**2)       # lambda t: 2*a(t)*derivative(a)(t)
            f.replace(a=sin)                        # lambda t: 2*sin(t)*cos(t)
        """
        return _Formula(_simplify(_replaced(self.tree, _choices(functions, [self.tree]), {})), self.vars)


def _arity(f):
    """How many variables f takes (1 for sin, cos, ... from this file)."""
    from ..calculus.derivatives import _Unprintable
    names = getattr(f, "_names", None)
    if names is not None:
        return len(names)
    if isinstance(f, _Formula):
        return len(f.vars)
    if isinstance(f, _Unprintable):
        return len(f._names)
    code = getattr(f, "__code__", None)
    if code is None or LIBRARY.get(getattr(f, "__name__", None)) is f:
        return 1
    if isinstance(f, MethodType):
        return max(1, code.co_argcount - 1 - len(f.__defaults__ or ()))
    return code.co_argcount


# x.sin() and so on also work on the stand-in for x
for _name in ("sqrt", "root", "exp", "ln", "log", "sin", "cos", "tan", "sec",
              "csc", "cot", "asin", "acos", "atan", "sinh", "cosh", "tanh",
              "asinh", "acosh", "atanh", "arg", "conjugate"):
    setattr(Expr, _name, getattr(_Dual, _name))
