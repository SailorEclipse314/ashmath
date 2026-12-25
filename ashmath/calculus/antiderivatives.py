"""Indefinite integrals: antiderivatives that print as formulas."""

from ..core.integers import _digits, _gcd
from ..core.num import Num
from ..core.expressions import (
    Expr, _as_expr, _build_term, _call, _CantWrite, _diff, _evaluate, _Formula, _is_c, _K,
    _simplify, _terms, _trace, _unknown_names)
from ..core.polynomial import _Q
from ..core.precision import _fraction_near
from ..core.state import _only_numbers
from .fractions import (
    _as_ratio, _calculated, _coefficients, _exact, _Ext, _is_free, _neat, _NoFormula, _partial_fractions,
    _poly_scale, _poly_slope, _poly_add, _poly_mul, _Ratio, _trim, _whole_power, _written,
    _written_poly, _written_sqrt)
from .waves import _integral_of_waves, _is_zero, _number, _poly_text, _shortened, _waves, PI, X

__all__ = ["antiderivative"]


# ---------------------------------------------------------------------------
# antiderivative(f) writes f as a formula (see core/expressions.py) and looks
# for a formula whose derivative is f. It tries, for the whole function and
# then for its parts:
#
#   - functions with a known antiderivative, like tan or erf
#   - products of powers, exp, sin and cos (waves.py)
#   - fractions of polynomials, by partial fractions (fractions.py)
#   - fractions in sin and cos, in exp, or with the root of a quadratic,
#     which a substitution turns into fractions of polynomials
#   - other substitutions u = g(x), and integration by parts
#
# At the end the derivative of the answer is compared with f at some points,
# so a formula is only given if it is right.
# ---------------------------------------------------------------------------

def antiderivative(f):
    """The indefinite integral of a function, as a formula.

    Parameters
    ----------
    f : function
        A function of one variable, without if statements.

    Returns
    -------
    function
        A function whose derivative is f. It prints as a formula.

    Raises
    ------
    ValueError
        If no formula is found. Many functions have none, and some have one that isn't found. Then
        integral(a, b, f) still gives numbers.
    TypeError
        If f isn't a function of one variable.

    See Also
    --------
    integral : The integral between two limits.
    derivative : The opposite.
    antidifference : The same for sums.

    Notes
    -----
    Any constant can be added to the answer. The one left out here is not written.

    The answer F can have jumps that f doesn't have, for example where tan(x/2) in it blows up. Don't
    use F(b) - F(a) across a jump.

    ln(x) is used without abs, because it also works for negative and complex numbers. There it adds a
    constant like ``pi()*I``, which goes away in F(b) - F(a).

    f can have numbers with units in it, like ``Quantity("5 m/s")``.

    Examples
    --------
    >>> F = antiderivative(lambda x: x**2 * exp(x))
    >>> F
    lambda x: exp(x)*(x**2 - 2*x + 2)
    >>> F(1) - F(0)
    Num('0.7182818284590452353602874713526624977572470937')
    >>> antiderivative(lambda x: 1/(x**2 + 1))
    lambda x: atan(x)
    >>> antiderivative(lambda x: exp(-x**2))
    lambda x: sqrt(pi())*erf(x)/2
    >>> antiderivative(lambda t: Quantity("9.8 m/s^2")*t)
    lambda t: Quantity('9.8 m/s^2')*t**2/2
    """
    if not callable(f) or isinstance(f, Num):
        raise TypeError("antiderivative() needs a function, like antiderivative(sin)")
    from ..core.vector import Vector, _vector_function_of
    vector = _vector_function_of(f)
    if vector is not None:                     # a vector function: part by part
        return Vector(*[antiderivative(part) for part in vector.parts])
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: {_trace.why}")
    if _unknown_names([tree]):
        raise ValueError("antiderivative() can't work with unknown functions, so replace them first")
    if len(var) != 1:
        raise TypeError(f"f has {len(var)} variables, but antiderivative() takes a function of one")
    try:
        return _Formula(_find(tree), var)
    except _NoFormula:
        raise ValueError(f"couldn't find a formula for the antiderivative of {_Formula(tree, var).text}. "
                         f"integral(a, b, f) works out the integral between two numbers.") from None


def _find(tree):
    """An antiderivative of the formula tree, checked, or _NoFormula."""
    tree = _recognized(tree)
    old = Num.precision
    Num.precision = max(old, 50)
    _only_numbers[0] += 1
    try:
        answer = _tidy(_Search().find(_simplify(tree), 0))
        if not _checks(answer, tree):
            raise _NoFormula
    except (ArithmeticError, ValueError, TypeError, RecursionError, _CantWrite):
        raise _NoFormula from None
    finally:
        Num.precision = old
        _only_numbers[0] -= 1
    return answer


def _recognized(t):
    """t with a constant like 0.333... (50 digits) written as 1/3."""
    if t.op == "c":
        v = t.args[0]
        if v.is_real() and not v.is_integer() and _digits(v._re[0]) >= Num.precision - 3:
            near = _fraction_near(v, Num.precision)
            if near is not None:
                return _K(near[0]) / near[1]
        return t
    return _rebuilt(t, _recognized)


def _rebuilt(t, change):
    """The formula t with change() done to each of its parts."""
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    a = [change(p) if isinstance(p, Expr) else p for p in t.args]
    op = t.op
    if op == "neg":
        return -a[0]
    if op == "f":
        return t if a[0] == "Num" else _call(a[0], a[1])
    if op in ("root", "u", "of"):
        return Expr(op, *a)
    x, y = a
    return x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else \
        x / y if op == "/" else x ** y


def _checks(answer, f):
    """Is the derivative of answer equal to f, at points where both exist?"""
    slope, tried, real = _diff(answer, {}), 0, not _has_imaginary(f)
    for x in ("0.3137", "0.7391", "1.2713", "2.7177", "11.317", "-0.4171", "-1.8313", "-7.137"):
        try:
            want = Num(_evaluate(f, [Num(x)], {}))
            if real and not want.is_real():    # outside of where f is meant for
                continue
            have = Num(_evaluate(slope, [Num(x)], {}))
        except (ArithmeticError, ValueError):
            continue
        if abs(want - have) > Num(10) ** -25 * max(abs(want), Num(10) ** -5):
            return False
        tried += 1
    return tried >= 2


def _has_imaginary(t):
    if t.op == "c":
        return not t.args[0].is_real()
    return any(isinstance(a, Expr) and _has_imaginary(a) for a in t.args)


# ---- tidying the answer ----

_ODD = {"sin", "tan", "sinh", "tanh", "asin", "atan", "asinh", "atanh", "erf", "erfi", "si", "shi",
        "fresnels", "fresnelc", "dawson"}


def _tidy(t):
    """The answer in its simplest form: exp(2*ln(x)) is x**2, and so on."""
    return _simplify(_undone(_simplify(_undone(t))))


def _undone(t):
    t = _rebuilt(t, _undone)
    if t.op == "**":
        base, n = t.args
        if base.op == "f" and base.args[0] == "exp" and _is_free(n):
            return _call("exp", _simplify(n * base.args[1]))
    if t.op != "f":
        return t
    name, u = t.args
    if u.op == "f" and (name, u.args[0]) in (("ln", "exp"), ("atan", "tan")):
        return u.args[1]
    if u.op == "neg" and name in _ODD:
        return -_call(name, u.args[0])
    if u.op == "neg" and name in ("cos", "cosh"):
        return _call(name, u.args[0])
    if name == "sqrt" and _is_free(u) and _number(u).is_real() and _number(u) > 0:
        return _written_sqrt(u)
    if name == "abs":
        if u.op == "neg":
            return _call("abs", u.args[0])
        if u.op == "f" and u.args[0] == "abs":
            return u
    if name == "ei" and u.op == "f" and u.args[0] == "ln":
        return _call("li", u.args[1])
    if name == "exp" and not _is_free(u):
        c, rest = _split(u)
        if rest.op == "f" and rest.args[0] == "ln":
            return rest.args[1] ** c
    if name == "ln" and _is_free(u) and _exact(u) is not None:
        return _call("ln", _written(_exact(u)))
    return t


def _split(t):
    """t as (constant, the rest), with t = constant * rest."""
    s = _terms(t, {})
    if len(s) != 1:
        return _K(1), t
    (c, factors), = s.values()
    still = {k: v for k, v in factors.items() if _is_free(v[0])}
    moving = {k: v for k, v in factors.items() if k not in still}
    one = (Num(1), Num(1))
    return _build_term(c, still), _build_term(one, moving) if moving else _K(1)


def _put(t, x):
    """The formula t with x (a formula) in place of the variable."""
    if t.op == "x":
        return x
    return _rebuilt(t, lambda part: _put(part, x))


def _nodes(t, found=None):
    """Every different part of the formula t that has the variable in it."""
    found = {} if found is None else found
    if t.key not in found and not _is_free(t):
        for a in t.args:
            if isinstance(a, Expr):
                _nodes(a, found)
        found[t.key] = t
    return found


def _straight(t):
    """(b, a) if t is a*x + b, else None."""
    p = _coefficients(t, 1)
    if p is None:
        return None
    p = _shortened(p)
    return (p[0], p[1]) if len(p) == 2 else None


# ---- known antiderivatives ----

def _f(name):
    return lambda u: _call(name, u)


sqrt, exp, ln, sin, cos = _f("sqrt"), _f("exp"), _f("ln"), _f("sin"), _f("cos")

_KNOWN = {
    "sin": lambda u: -cos(u),
    "cos": sin,
    "tan": lambda u: -ln(cos(u)),
    "cot": lambda u: ln(sin(u)),
    "sec": lambda u: ln(_call("sec", u) + _call("tan", u)),
    "csc": lambda u: -ln(_call("csc", u) + _call("cot", u)),
    "sinh": _f("cosh"),
    "cosh": _f("sinh"),
    "tanh": lambda u: ln(_call("cosh", u)),
    "ln": lambda u: u * ln(u) - u,
    "asin": lambda u: u * _call("asin", u) + sqrt(1 - u**2),
    "acos": lambda u: u * _call("acos", u) - sqrt(1 - u**2),
    "atan": lambda u: u * _call("atan", u) - ln(u**2 + 1) / 2,
    "asinh": lambda u: u * _call("asinh", u) - sqrt(u**2 + 1),
    "acosh": lambda u: u * _call("acosh", u) - sqrt(u - 1) * sqrt(u + 1),
    "atanh": lambda u: u * _call("atanh", u) + ln(1 - u**2) / 2,
    "erf": lambda u: u * _call("erf", u) + exp(-u**2) / sqrt(PI),
    "erfc": lambda u: u * _call("erfc", u) - exp(-u**2) / sqrt(PI),
    "erfi": lambda u: u * _call("erfi", u) - exp(u**2) / sqrt(PI),
    "fresnels": lambda u: u * _call("fresnels", u) + cos(PI * u**2 / 2) / PI,
    "fresnelc": lambda u: u * _call("fresnelc", u) - sin(PI * u**2 / 2) / PI,
    "ei": lambda u: u * _call("ei", u) - exp(u),
    "e1": lambda u: u * _call("e1", u) - exp(-u),
    "li": lambda u: u * _call("li", u) - _call("ei", 2 * ln(u)),
    "si": lambda u: u * _call("si", u) + cos(u),
    "ci": lambda u: u * _call("ci", u) - sin(u),
    "shi": lambda u: u * _call("shi", u) - _call("cosh", u),
    "chi": lambda u: u * _call("chi", u) - _call("sinh", u),
    "digamma": _f("loggamma"),
}

# 1/cosh(u)**2 and 1/sinh(u)**2 would come out with exp
_KNOWN_SQUARES = {"cosh": _f("tanh"), "sinh": lambda u: -_call("cosh", u) / _call("sinh", u)}

# integration by parts takes the derivative of these
_BY_PARTS = {"ln", "asin", "acos", "atan", "asinh", "acosh", "atanh", "erf", "erfc", "erfi", "fresnels",
             "fresnelc", "ei", "e1", "li", "si", "ci", "shi", "chi"}

_CIRCULAR = ("sin", "cos", "tan", "sec", "csc", "cot")
_HYPERBOLIC = ("exp", "sinh", "cosh", "tanh")


# ---- fractions of polynomials ----

def _of_ratio(r, x):
    """The antiderivative of a _Ratio, as a formula in x."""
    whole, parts = _partial_fractions(r.n, r.d)
    total = _written_poly([_Q(0)] + [c / (k + 1) for k, c in enumerate(whole)], x)
    for top, factor, power in parts:
        scale = _K(1)
        if len(factor) == 2 and isinstance(factor[0], _Q):     # 2*x + 1, not x + 0.5
            scale = _K(factor[0].q)
        elif isinstance(factor[0], _Q):
            scale = _K(_common(factor))
        top = [_written(c) * scale ** power for c in top]
        total = total + _of_fraction(top, [_simplify(_written(c) * scale) for c in factor], power, x)
    return total


def _common(p):
    d = 1
    for c in p:
        d = d * c.q // _gcd(d, c.q)
    return d


def _of_fraction(top, bottom, n, x):
    """The antiderivative of top/bottom**n. The coefficients are constant
    formulas; bottom has degree 1 or 2 and top is of lower degree."""
    under = _poly_text(bottom, x)
    if len(bottom) == 2:
        c = top[0] / bottom[1]
        return c * ln(under) if n == 1 else c * under ** (1 - n) / (1 - n)
    c, b, a = bottom
    B, A = top[0], top[1] if len(top) > 1 else _K(0)
    total = _K(0)
    if not _is_zero(A):                    # A*x + B = A/(2a) * (2a*x + b) + rest
        front = _neat(A / (2 * a))
        total = front * (ln(under) if n == 1 else under ** (1 - n) / (1 - n))
        B = _neat(B - front * b)
    if _is_zero(B):
        return total
    slope, gap = 2 * a * x + b, _neat(4 * a * c - b * b)
    size = _number(gap)
    if _is_zero(gap) or not size.is_real():
        raise _NoFormula
    while n > 1:
        total = total + B * slope / ((n - 1) * gap * under ** (n - 1))
        B, n = _simplify(B * (2 * n - 3) * 2 * a / ((n - 1) * gap)), n - 1
    root = _simplify(_written_sqrt(gap if size > 0 else _simplify(-gap)))
    if size > 0:
        return total + 2 * B / root * _call("atan", _over(slope, root))
    if x.op == "x":
        return total + B / root * ln((slope - root) / (slope + root))
    return total + B / root * (ln(slope - root) - ln(slope + root))


def _over(p, root):
    """p/root for a polynomial p, with numbers they share cancelled."""
    terms = _coefficients(p)
    return p / root if terms is None else _poly_text([_simplify(c / root) for c in terms], X)


# ---- the search ----

class _Search:
    """Looks for an antiderivative. find(t, depth) gives it or raises _NoFormula."""

    def __init__(self):
        self.answers, self.steps = {}, 0

    def find(self, t, depth):
        if _is_free(t):
            return t * X
        key = t.key
        if key in self.answers:
            if self.answers[key] is None:      # failed before, or being worked on
                raise _NoFormula
            return self.answers[key]
        self.steps += 1
        if depth > 7 or self.steps > 250:
            raise _NoFormula
        self.answers[key] = None
        c, rest = _split(t)
        if not _is_c(c, 1):
            answer = c * self.find(_simplify(rest), depth)
        else:
            answer = self.look(t, depth)
        self.answers[key] = answer
        return answer

    def look(self, t, depth):
        for way in (self.known, self.steep_power, self.waves, self.fraction, self.termwise,
                    self.circular, self.exponential, self.square_root, self.substitution,
                    self.straight_root, self.by_parts, self.of_logarithm, self.shifted, self.multiplied_out):
            try:
                return way(t, depth)
            except (_NoFormula, ArithmeticError, ValueError):
                pass
        raise _NoFormula

    # -- one step --
    def known(self, t, depth):
        """tan(2*x + 1), (3*x + 1)**5, 1/cosh(x)**2, abs(x)"""
        base, power = t, _K(1)
        if t.op == "/" and _is_c(t.args[0], 1):
            base, power = t.args[1], _K(-1)
        if base.op == "**" and _is_free(base.args[1]):
            power, base = power * base.args[1], base.args[0]
        if base.op == "f" and base.args[0] == "sqrt":
            power, base = power / 2, base.args[1]
        if base.op == "root":
            power, base = power / _as_expr(base.args[1]), base.args[0]
        line = _straight(base)
        if line and base.op != "x":
            b, a = line
            if _is_zero(power + 1):
                return ln(base) / a
            if base.key != t.key:
                n = _simplify(power + 1)
                if t.op == "root":
                    return base * t / (a * n)
                return base ** (n if _exact(n) is None else _as_power(_exact(n))) / (a * n)
        if t.op == "root" and base.op == "x":
            return X * t / (power + 1)
        if base.op != "f":
            raise _NoFormula
        name, u = base.args
        line = _straight(u)
        if line is None:
            raise _NoFormula
        if name == "abs" and _number(power).is_real() and _number(power) > 0:
            return u * t / (line[1] * (power + 1))
        if _is_c(power, 1) and name in _KNOWN:
            return _KNOWN[name](u) / line[1]
        if _is_c(power, -2) and name in _KNOWN_SQUARES:
            return _KNOWN_SQUARES[name](u) / line[1]
        raise _NoFormula

    def steep_power(self, t, depth):
        """x*(x**2 + 1)**7 without multiplying it out"""
        if not any(p.op == "**" and _whole_power(p.args[1]) is not None and _whole_power(p.args[1]) > 3
                   and p.args[0].op in "+-" for p in _nodes(t).values()):
            raise _NoFormula
        return self.substitution(t, depth, only_simple=True)

    def waves(self, t, depth):
        return _integral_of_waves(_waves(t))

    def fraction(self, t, depth):
        try:
            return _of_ratio(_as_ratio(t), X)
        except _NoFormula:
            pass
        if t.op != "/":                        # one quadratic with pi or the like
            raise _NoFormula
        top, (bottom, n) = _coefficients(t.args[0]), (t.args[1], 1)
        if bottom.op == "**":
            bottom, n = bottom.args[0], _whole_power(bottom.args[1])
        bottom = _coefficients(bottom)
        if not n or top is None or bottom is None:
            raise _NoFormula
        top, bottom = _shortened(top), _shortened(bottom)
        if not len(top) < len(bottom) <= 3:
            raise _NoFormula
        return _of_fraction(top, bottom, n, X)

    def termwise(self, t, depth):
        terms = list(_terms(t, {}).values())
        if len(terms) < 2:
            raise _NoFormula
        total = _K(0)
        for c, factors in terms:
            total = total + self.find(_simplify(_build_term(c, factors)), depth + 1)
        return total

    # -- fractions in something else --
    def circular(self, t, depth):
        """Fractions in sin and cos of the same angle."""
        parts = [p for p in _nodes(t).values() if p.op == "f" and p.args[0] in _CIRCULAR]
        angle, times = _shared_angle([p.args[1] for p in parts])
        slope = _straight(angle)[1]
        one = _Ratio([_Q(1)], [_Q(1)], True)
        u = _Ratio([_Q(0), _Q(1)], [_Q(1)], True)

        def value(S, C):
            """t with sin(angle) = S and cos(angle) = C."""
            def atom(p):
                if _is_free(p):
                    c = _exact(p)
                    if c is None:
                        raise _NoFormula
                    return S * 0 + c
                if p.op == "f" and p.args[0] in _CIRCULAR:
                    s, c = S * 0, S * 0 + 1          # turn k times by the angle
                    k = times[p.args[1].key]
                    for _ in range(abs(k)):
                        s, c = s * C + c * S, c * C - s * S
                    s = -s if k < 0 else s
                    return {"sin": lambda: s, "cos": lambda: c, "tan": lambda: s / c, "sec": lambda: (s * 0 + 1) / c,
                            "csc": lambda: (s * 0 + 1) / s, "cot": lambda: c / s}[p.args[0]]()
                if p.op == "x" or p.op in ("f", "root"):
                    raise _NoFormula
                return None
            return _calculated(t, atom)

        zero = one * 0
        pair = _Ext(zero, one, one - u * u)          # sqrt(1 - u**2)
        plain = _Ext(u, zero, one - u * u)
        found = []
        q = one / (one + u * u)                      # u = tan(angle): cos = sqrt(q)
        v = value(_Ext(zero, u, q), _Ext(zero, one, q))
        if not v.b:
            found.append(_put(_of_ratio(v.a * q, _U), _call("tan", angle)))
        for S, C, sign, back in ((plain, pair, 1, sin(angle)), (pair, plain, -1, cos(angle))):
            v = value(S, C)
            if not v.a:                              # t is odd in the other one
                found.append(sign * _flipped(_of_ratio(v.b, _U), back))
        if found:                                    # the shortest answer
            return min((_tidy(F / slope) for F in found), key=lambda F: len(repr(F)))
        S, C = u * 2 * q, (one - u * u) * q          # u = tan(angle/2)
        half = _simplify(angle / 2)
        return _put(_of_ratio(value(S, C) * q * 2, _U), _call("tan", half)) / slope

    def exponential(self, t, depth):
        """Fractions in exp(x), which sinh, cosh and tanh also are."""
        parts = [p for p in _nodes(t).values() if p.op == "f" and p.args[0] in _HYPERBOLIC]
        angle, times = _shared_angle([p.args[1] for p in parts])
        slope = _straight(angle)[1]
        u = _Ratio([_Q(0), _Q(1)], [_Q(1)], True)

        def atom(p):
            if _is_free(p):
                c = _exact(p)
                if c is None:
                    raise _NoFormula
                return u * 0 + c
            if p.op == "f" and p.args[0] in _HYPERBOLIC:
                k = times[p.args[1].key]
                E = u * 0 + 1
                for _ in range(abs(k)):
                    E = E * u
                E = E if k > 0 else (u * 0 + 1) / E
                back = (u * 0 + 1) / E
                return {"exp": lambda: E, "sinh": lambda: (E - back) / 2, "cosh": lambda: (E + back) / 2,
                        "tanh": lambda: (E - back) / (E + back)}[p.args[0]]()
            if p.op == "x" or p.op in ("f", "root"):
                raise _NoFormula
            return None
        return _put(_of_ratio(_calculated(t, atom) / u, _U), exp(angle)) / slope

    def square_root(self, t, depth):
        """Fractions in x and sqrt(a*x**2 + b*x + c)."""
        q = None
        for p in _nodes(t).values():
            base = p.args[1] if p.op == "f" and p.args[0] == "sqrt" else \
                p.args[0] if p.op == "**" and _is_free(p.args[1]) and _whole_power(p.args[1]) is None else None
            if base is None:
                continue
            r = _as_ratio(base)
            if len(r.d) > 1 or len(r.n) != 3 or q is not None and _poly_add(q, _poly_scale(r.n, _Q(-1))):
                raise _NoFormula
            q = r.n
        if q is None:
            raise _NoFormula
        one = _Ratio([_Q(1)], [_Q(1)], True)
        zero, square = one * 0, _Ratio(q, [_Q(1)], True)
        root = _Ext(zero, one, square)

        def atom(p):
            if p.op == "f" and p.args[0] == "sqrt" and not _is_free(p):
                return root
            if p.op == "**" and _whole_power(p.args[1]) is None:
                twice = _exact(p.args[1] * 2)
                if twice is None or twice.q != 1 or abs(twice.p) > 15:
                    raise _NoFormula
                out = root
                for _ in range(abs(twice.p) - 1):
                    out = out * root
                return out if twice.p > 0 else (root * 0 + one) / out
            if _is_free(p) or p.op == "x":
                return root * 0 + _as_ratio(p)
            if p.op in ("f", "root"):
                raise _NoFormula
            return None
        v = _calculated(t, atom)
        return _of_ratio(v.a, X) + _over_root(v.b * square, q)

    # -- substitutions --
    def substitution(self, t, depth, only_simple=False):
        """If t is g(u) * u', the answer is G(u)."""
        inner = {}
        for p in _nodes(t).values():
            if p.op == "f" or p.op == "root":
                inner[p.key] = p
                part = p.args[1] if p.op == "f" else p.args[0]
                inner[part.key] = part
            elif p.op == "**":
                for part in p.args:
                    inner[part.key] = part
            elif p.op == "/":
                inner[p.args[1].key] = p.args[1]
        order = sorted((p for p in inner.values() if p.op != "x" and not _is_free(p)),
                       key=lambda p: -len(repr(p.key)))
        powers = [_whole_power(p.args[1]) for p in _nodes(t).values()
                  if p.op == "**" and p.args[0].op == "x"]
        if powers and None not in powers and not only_simple:
            order += [X ** k for k in sorted({abs(n) for n in powers if abs(n) > 1}, reverse=True)]
        for u in order:
            if _straight(u) is not None:
                continue
            slope = _simplify(_diff(u, {}))
            if _is_free(slope):
                continue
            g = _in_terms_of(_simplify(t / slope), u)
            if g is None and not _is_free(u):
                g = _in_terms_of(_simplify(_common_bottom(t / slope)), u)
            if g is None:
                continue
            try:
                return _put(self.find(_simplify(g), depth + 1), u)
            except _NoFormula:
                continue
        raise _NoFormula

    def straight_root(self, t, depth):
        """u = sqrt(a*x + b) or root(a*x + b, n): then x is (u**n - b)/a."""
        for p in _nodes(t).values():
            if p.op == "f" and p.args[0] == "sqrt":
                base, n = p.args[1], 2
            elif p.op == "root":
                base, n = p.args[0], p.args[1]
            else:
                continue
            line = _straight(base)
            if line is None or not isinstance(n, int) or not 2 <= n <= 12:
                continue
            b, a = line

            def change(q):
                if q.key == p.key:
                    return X
                if q.key == base.key:
                    return X ** n
                if q.op == "x":
                    return (X ** n - b) / a
                return _rebuilt(q, change)
            g = _simplify(change(t) * n * X ** (n - 1) / a)
            return _put(self.find(g, depth + 1), p)
        raise _NoFormula

    def of_logarithm(self, t, depth):
        """u = ln(x): then x is exp(u)."""
        logs = [p for p in _nodes(t).values() if p.op == "f" and p.args[0] == "ln" and p.args[1].op == "x"]
        if not logs:
            raise _NoFormula

        def change(p):
            if p.key == logs[0].key:
                return X
            return exp(X) if p.op == "x" else _rebuilt(p, change)
        g = _simplify(_undone(change(t) * exp(X)))
        return _undone(_put(_undone(self.find(g, depth + 1)), ln(X)))

    def shifted(self, t, depth):
        """u = x + b where 1/(x + b) stands next to exp or sin."""
        for p in _nodes(t).values():
            if p.op in "+-":
                line = _straight(p)
                if line is None or _is_zero(line[0]):
                    continue
                b, a = line
                g = _simplify(_flat(_rebuilt_line(t, p, b, a)) / a)
                return _put(self.find(g, depth + 1), p)
        raise _NoFormula

    # -- integration by parts --
    def by_parts(self, t, depth):
        """t = v' * u gives u*v minus the antiderivative of u'*v."""
        if depth > 5:
            raise _NoFormula
        s = _terms(t, {})
        if len(s) != 1:
            raise _NoFormula
        (c, factors), = s.values()
        one = (Num(1), Num(1))
        choices = []
        for k, (b, p) in factors.items():
            if b.op == "f" and b.args[0] in _BY_PARTS and p.is_integer() and p > 0:
                choices.append((b, p, {j: v for j, v in factors.items() if j != k}))
        for k, (b, p) in factors.items():           # x**2 * (something with an antiderivative)
            if b.op == "x" and p.is_integer() and 0 < p < 12 and len(factors) > 1:
                choices.append((b, p, {j: v for j, v in factors.items() if j != k}))
        for b, p, others in choices:
            u = _build_term(one, {0: (b, p)})
            try:
                v = X if not others else _simplify(_tidy(self.find(_simplify(_build_term(one, others)), depth + 1)))
                rest = self.find(_simplify(_diff(u, {}) * v), depth + 1)
                return _build_term(c, {}) * (u * v - rest)
            except _NoFormula:
                continue
        raise _NoFormula

    def multiplied_out(self, t, depth):
        flat = _simplify(_flat(t))
        if flat.key == t.key or len(_terms(flat, {})) < 2:
            raise _NoFormula
        return self.termwise(flat, depth + 1)


_U = X            # the new variable in a substitution


def _as_power(q):
    return _as_expr(Num(q.p) / q.q)


def _flipped(t, back):
    """Put sin or cos in for u. ln(u - 1) becomes ln(1 - u), which is real."""
    def change(p):
        if p.op == "f" and p.args[0] == "ln":
            line = _straight(p.args[1])
            if line and _number(line[0]) < 0:
                return ln(_simplify(-p.args[1]))
        return _rebuilt(p, change)
    return _put(change(t), back)


def _shared_angle(angles):
    """(angle, times) where every one of the angles is a whole number times
    angle; times has that number by key. They must be a*x + b."""
    lines = [_straight(a) for a in angles]
    if not lines or None in lines:
        raise _NoFormula
    b0, a0 = lines[0]
    ratios = []
    for b, a in lines:
        k = _exact(_simplify(a / a0))
        if k is None:
            v = _number(a / a0)
            near = _fraction_near(v, 40) if v.is_real() else None
            if near is None:
                raise _NoFormula
            k = _Q(*near)
        if not _is_zero(b - _written(k) * b0):
            raise _NoFormula
        ratios.append(k)
    top, bottom = 0, 1
    for k in ratios:
        bottom = bottom * k.q // _gcd(bottom, k.q)
    for k in ratios:
        top = _gcd(top, abs(k.p) * (bottom // k.q))
    unit = _Q(top, bottom)
    times = {a.key: int((k / unit).p) for a, k in zip(angles, ratios)}
    if max(abs(k) for k in times.values()) > 12:
        raise _NoFormula
    return _simplify(angles[0] * _written(unit / ratios[0])), times


def _over_root(r, q):
    """The antiderivative of r/sqrt(q), where r is a _Ratio and q a quadratic."""
    if not r:
        return _K(0)
    c, b, a = q
    under = _written_poly(q, X)
    root = sqrt(under)
    whole, parts = _partial_fractions(r.n, r.d)
    # whole/sqrt(q) = d(Q*sqrt(q)) + k/sqrt(q), so whole = Q'*q + Q*q'/2 + k
    Q, left = [], whole
    while len(left) > 1:
        n = len(left) - 2                      # the next power in Q
        piece = [_Q(0)] * n + [left[-1] / (a * (n + 1))]
        Q = _poly_add(Q, piece)
        used = _poly_add(_poly_mul(_poly_slope(piece), q), _poly_scale(_poly_mul(piece, _poly_slope(q)), _Q(1, 2)))
        left = _poly_add(left, _poly_scale(used, _Q(-1)))
    base = _one_over_root(q)
    total = _written_poly(Q, X) * root + (_written(left[0]) * base if left else _K(0))
    for top, f, k in parts:
        if any(isinstance(z, _Ext) for z in f):
            raise _NoFormula
        if len(f) == 3:
            # (A*x + B)/q**(3/2)
            if k > 1 or _poly_add(f, _poly_scale(q, _Q(-1) / a)):
                raise _NoFormula
            B, A = top[0], top[1] if len(top) > 1 else _Q(0)
            gap = a * c * 4 - b * b
            up = [b * B * 2 - c * A * 4, a * B * 4 - b * A * 2]
            total = total + _written_poly(_poly_scale(up, a / gap), X) / root
            continue
        # top/((x - r)**k * sqrt(q)). In y = x - r, q is a*y**2 + e*y + d.
        r0 = -f[0]
        y = _written_poly(f, X)
        d, e = c + r0 * (b + r0 * a), b + r0 * a * 2
        if not d:
            if k > 1:
                raise _NoFormula
            total = total - _written(top[0] * 2 / e) * root / y
            continue
        size = _written_sqrt(_written(d if d.p > 0 else -d))
        middle = _written_poly(_trim([d - e * r0 / 2, e / 2]), X)
        last, now = base, (-ln((middle + size * root) / y) / size if d.p > 0 else
                           _call("atan", middle / (size * root)) / size)
        for j in range(2, k + 1):              # from 1/y**(j-1) to 1/y**j
            last, now = now, (-root * y ** (1 - j) + _written(e * _Q(3 - 2 * j, 2)) * now
                              + _written(a * (2 - j)) * last) / _written(d * (j - 1))
        total = total + _written(top[0]) * now
    return total


def _one_over_root(q):
    """The antiderivative of 1/sqrt(a*x**2 + b*x + c)."""
    c, b, a = q
    gap = b * b - a * c * 4
    if not gap:
        raise _NoFormula
    size = _written_sqrt(_written(a if a.p > 0 else -a))
    slope = [b, a * 2]
    if a.p < 0:
        if gap.p < 0:
            raise _NoFormula
        slope = [-s for s in slope]
    root = _written_sqrt(_written(gap if gap.p > 0 else -gap))
    if a.p > 0 and gap.p > 0:
        if _exact(size) is not None:
            return ln(X + _written(b / (a * 2)) + sqrt(_written_poly(q, X)) / size) / size
        return ln(_written_poly(slope, X) + 2 * size * sqrt(_written_poly(q, X))) / size
    inside = sum([_simplify(_written(s) / root) * X ** k for k, s in enumerate(slope)], _K(0))
    return _call("asinh" if a.p > 0 else "asin", _simplify(inside)) / size


def _common_bottom(t):
    """A sum of fractions as one fraction, if they are fractions in x."""
    try:
        r = _as_ratio(t)
    except _NoFormula:
        return t
    return _written_poly(r.n, X) / _written_poly(r.d, X)


def _in_terms_of(t, u):
    """The formula t written with a new variable in place of u, or None if
    the old variable is left over."""
    mark = Expr("x", 99)
    n = _whole_power(u.args[1]) if u.op == "**" and u.args[0].op == "x" else None
    c, core = _split(u.args[1]) if u.op == "f" and u.args[0] == "exp" else (None, None)

    def change(p):
        if p.key == u.key:
            return mark
        if n and p.op == "**" and p.args[0].op == "x":
            k = _whole_power(p.args[1])
            if k is not None and k % n == 0:
                return mark ** (k // n)
        if core is not None and p.op == "f" and p.args[0] == "exp":
            c2, core2 = _split(p.args[1])
            if core2.key == core.key:
                k = _exact(_simplify(c2 / c))
                if k is not None and k.q == 1:
                    return mark ** k.p
        if p.op == "x" and p.args[0] == 0:
            raise _NoFormula
        return _rebuilt(p, change)

    def rename(p):
        return X if p.op == "x" else _rebuilt(p, rename)
    try:
        return rename(change(t))
    except _NoFormula:
        return None


def _rebuilt_line(t, p, b, a):
    """t with u = p = a*x + b as its variable, so x is (u - b)/a."""
    def change(q):
        if q.key == p.key:
            return X
        return (X - b) / a if q.op == "x" else _rebuilt(q, change)
    return change(t)


def _flat(t):
    """The formula t with its brackets multiplied out, and insides simplified."""
    if _is_free(t):
        return t
    op, args = t.op, t.args
    if op == "neg":
        return -_flat(args[0])
    if op == "f":
        u = _coefficients(args[1])
        return t if u is None else _call(args[0], _simplify(_poly_text(_shortened(u), X)))
    if op in "+-":
        return _flat(args[0]) + _flat(args[1]) if op == "+" else _flat(args[0]) - _flat(args[1])
    if op == "**" and _whole_power(args[1]) is not None and 1 < _whole_power(args[1]) < 8:
        out = args[0]
        for _ in range(_whole_power(args[1]) - 1):
            out = _spread(out, _flat(args[0]))
        return out
    if op == "*":
        return _spread(_flat(args[0]), _flat(args[1]))
    if op == "/":
        return _shared_out(_flat(args[0]), args[1])
    return t


def _addends(t):
    if t.op == "+":
        return _addends(t.args[0]) + _addends(t.args[1])
    if t.op == "-":
        return _addends(t.args[0]) + [-p for p in _addends(t.args[1])]
    if t.op == "neg":
        return [-p for p in _addends(t.args[0])] if t.args[0].op in "+-" else [t]
    return [t]


def _spread(a, b):
    some, others = _addends(a), _addends(b)
    if len(some) * len(others) > 60:
        raise _NoFormula
    return sum([p * q for p in some for q in others], _K(0))


def _shared_out(a, bottom):
    return sum([p / bottom for p in _addends(a)], _K(0))
