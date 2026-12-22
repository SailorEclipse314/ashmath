"""Formulas for the integral transforms, like 1/(s**2 + 1) for the Laplace transform of sin."""

from ..core.num import I, Num
from ..core.expressions import (
    Expr, _as_expr, _build_term, _call, _CantWrite, _diff, _evaluate, _Formula, _is_c, _K, _simplify,
    _terms, _trace)
from ..core.polynomial import _Q
from ..core.precision import _round_to
from ..calculus.fractions import (
    _as_ratio, _coefficients, _Ext, _is_free, _lcm, _neat, _NoFormula, _partial_fractions, _pieces,
    _poly_mul, _poly_scale, _Ratio, _repeats, _surd, _trim, _written, _written_poly, _written_sqrt)
from ..calculus.waves import (
    _exponential, _is_zero, _number, _poly_text, _shortened, _varies, _Wave, _waves, PI, X)
from ..calculus.antiderivatives import _flat, _nodes, _put, _rebuilt, _recognized, _split, _straight, _tidy, _undone
from .half_line import _digits_wanted, _working

__all__ = []


# ---------------------------------------------------------------------------
# Every transform has a function here that takes f written as a formula and
# gives (formula, where): the formula of the transform, and a test for the
# numbers where it is valid (as Re s > 0). They raise _NoFormula if they don't
# know one. A sum is done term by term. What the terms may be:
#
#   - waves, like t**2 * exp(-t) * cos(3*t) (see calculus/waves.py)
#   - fractions of polynomials, by partial fractions
#   - a table of others, such as ln(t), erf(t) or 1/cosh(t)
#
# The formulas and the integrals in integral_transforms.py don't use each
# other, so the tests compare the two.
# ---------------------------------------------------------------------------

GAMMA = Expr("euler_gamma")
IM = _K(I)
ZERO, ONE = _K(0), _K(1)
FAR = Num(10) ** 30


def _f(name):
    return lambda u: _call(name, u)


sqrt, exp, ln, sin, cos, size = _f("sqrt"), _f("exp"), _f("ln"), _f("sin"), _f("cos"), _f("abs")


class _Transform(_Formula):
    """A transform as a function: call it, and print it if there is a formula.

    slow(x) works out the value from the integral. With a formula, that is
    only used where the formula isn't valid, or can't be worked out (sin(w)/w
    at w = 0)."""

    def __init__(self, name, f, slow, find, var, precision=None):
        self.name, self.slow, self.precision = name, slow, precision
        self.vars, self._names = [var], [var]
        self.tree, self.digits = None, Num.precision
        try:
            tree, names = _trace(f)
            if tree is None or len(names) != 1:
                raise _NoFormula
            tree = _simplify(_recognized(tree))
            old = Num.precision
            Num.precision = max(old, 50)
            try:
                tree, self.where = find(tree)
                self.tree = _tidy(tree)
            finally:
                Num.precision = old
        except (_NoFormula, ArithmeticError, ValueError, TypeError, RecursionError, _CantWrite):
            self.tree = None

    def __call__(self, *x):
        if len(x) != 1:
            raise TypeError(f"this function takes 1 number, not {len(x)}")
        x, = x
        if self.tree is None:
            return self.slow(x)
        if not isinstance(x, (Num, int, float, complex, str)):
            return _Formula.__call__(self, x)
        x = Num(x)
        p = Num.precision if self.precision is None else _digits_wanted(self.precision)
        if p <= self.digits or not _has_long_numbers(self.tree):
            try:
                with _working(p):
                    v = Num(_evaluate(self.tree, [x], {})) if self.where(x) else None
                if v is not None:
                    return Num(_round_to(v.real, abs(v.real), p), _round_to(v.imag, abs(v.imag), p))
            except (ArithmeticError, ValueError):
                pass
        return self.slow(x)

    @property
    def text(self):
        if self.tree is None:
            raise ValueError(f"there is no formula for this {self.name}")
        return _Formula.text.fget(self)

    def __repr__(self):
        if self.tree is None:
            return f"<{self.name}: no formula found, but it can be called with a number>"
        return _Formula.__repr__(self)

    __str__ = __repr__


def _has_long_numbers(t):
    """Does t hold a number that was rounded to the working precision?"""
    if t.op == "c":
        return any(len(str(abs(part[0]))) > 40 for part in t.args[0]._z)
    return any(isinstance(a, Expr) and _has_long_numbers(a) for a in t.args)


def _anywhere(x):
    return True


def _on_real_line(x):
    return x.is_real()


def _above_zero(x):
    return x.is_real() and x > 0


def _addends(t):
    """The terms of a sum, simplified."""
    return [_simplify(_build_term(c, factors)) for c, factors in _terms(t, {}).values()] or [ZERO]


def _spread_out(t):
    """The formula t as a list of terms, brackets multiplied out where that
    gives more than one."""
    out = []
    for term in _addends(t):
        try:
            out += _addends(_simplify(_flat(term)))
        except _NoFormula:
            out.append(term)
    return out


def _first_that_works(t, *ways):
    for way in ways:
        try:
            return way(t)
        except (_NoFormula, ArithmeticError, ValueError):
            pass
    raise _NoFormula


def _sum_of(t, one):
    """one() for every term of t, added up. one gives (formula, bound)."""
    total, bounds = ZERO, []
    for term in _spread_out(t):
        c, rest = _split(term)
        value, bound = one(rest)
        total = total + c * value
        bounds.append(bound)
    return total, bounds


def _factors(t):
    """t as (constant, {key: (base, power)})."""
    s = _terms(t, {})
    if len(s) != 1:
        return ONE, {repr(t.key): (t, Num(1))}
    (c, factors), = s.values()
    still = {k: v for k, v in factors.items() if _is_free(v[0])}
    return _build_term(c, still), {k: v for k, v in factors.items() if k not in still}


def _from_factors(factors):
    return _simplify(_build_term((Num(1), Num(1)), factors)) if factors else ONE


def _real(c):
    """The value of a constant formula, which must be real."""
    v = _number(c)
    if not v.is_real():
        raise _NoFormula
    return v


def _factorial(n):
    out = 1
    for k in range(2, n + 1):
        out *= k
    return out


def _gamma_of(p):
    """gamma(p) for a real number p, written with sqrt(pi()) for halves."""
    if p.is_integer():
        if p <= 0:
            raise _NoFormula
        return _K(_factorial(int(p) - 1)) if p <= 100 else _call("gamma", _K(p))
    if (2 * p).is_integer() and abs(p) < 40:
        out, half = sqrt(PI), Num("0.5")
        while p > half:
            p -= 1
            out = out * _K(2 * p) / 2
        while p < half:
            out = out * 2 / _K(2 * p)
            p += 1
        return out
    return _call("gamma", _as_expr(p))


def _digamma_of(p):
    if p.is_integer() and 0 < p <= 30:
        return sum([_K(1) / k for k in range(1, int(p))], ZERO) - GAMMA
    return _call("digamma", _as_expr(p))


# ---- fractions of polynomials ----

def _poles_of(t):
    """_poles for the formula t. Its coefficients must be fractions, except in
    (A*x + B)/(x**2 + b*x + c), where they can also be pi() and the like."""
    try:
        r = _as_ratio(t)
        return _poles(r.n, r.d)
    except _NoFormula:
        if t.op != "/":
            raise
    top, bottom = _coefficients(t.args[0], 1), _coefficients(t.args[1], 2)
    if top is None or bottom is None:
        raise _NoFormula
    top, bottom = _shortened(top), _shortened(bottom)
    if len(bottom) != 3 or not 0 < len(top) < 3:
        raise _NoFormula
    c, b, A, B = bottom[0] / bottom[2], bottom[1] / bottom[2], ZERO, top[0] / bottom[2]
    if len(top) > 1:
        A = top[1] / bottom[2]
    for v in (b, c, A, B):
        _real(v)
    return [], [], [_quadratic_pole(A, B, b, c)]


def _quadratic_pole(A, B, b, c):
    """The pair for (A*x + B)/(x**2 + b*x + c), see _poles."""
    a, gap = _neat(b / -2), _neat(b * b / 4 - c)
    if _is_zero(gap):
        raise _NoFormula
    is_round = _number(gap) < 0
    b = _written_sqrt(_neat(-gap) if is_round else gap)
    u, v = _neat(A / 2), _neat((A * a + B) / 2) / b
    return [a, b, 1, u, -v if is_round else v, is_round]


def _poles(n, d):
    """n/d, with real coefficients, as (polynomial, single, pairs):

    single  [(r, k, c), ...]            the terms c/(t - r)**k
    pairs   [(a, b, k, u, v, round), ...]  the terms (u + v*j)/(t - a - b*j)**k
            plus the same with -j, where j is I (round is True) or 1
    All but k and round are constant formulas; b > 0."""
    whole, parts = _partial_fractions(n, d)
    single, pairs = [], {}
    for top, f, power in parts:
        if len(f) == 2:
            single.append((_written(-f[0]), power, _written(top[0])))
            continue
        c0, b0 = f[0], f[1]
        B, A = top[0], top[1] if len(top) > 1 else top[0] * 0
        if isinstance(c0, _Ext):                 # only one power, from a quartic
            pairs[(repr(c0.a.p), len(pairs))] = _quadratic_pole(*[_written(z) for z in (A, B, b0, c0)])
            continue
        k, r = _surd(b0 * b0 / 4 - c0)
        a, b = b0 / -2, k
        zero, one = _Q(0), _Q(1)
        # around the root p = a + b*sqrt(r): top(p + y) / (y + 2b*sqrt(r))**power
        start = [_Ext(A * a + B, A * b, r), _Ext(A, zero, r)]
        twist = _Ext(zero, b * 2, r)
        inverse = _Ext(one, zero, r) / twist
        series = [_Ext(one, zero, r)]
        for _ in range(power):                   # 1/(twist + y)**power
            step = [inverse]
            for _ in range(power):
                step.append(-(step[-1] * inverse))
            series = _poly_mul(series, step)[:power]
        values = _poly_mul(start, series)[:power]
        root = _call("sqrt", _K(abs(r)))
        for i, w in enumerate(values):
            if not w:
                continue
            key = (repr((a.p, a.q)), repr((b.p, b.q, r)), power - i)
            u, v = _written(w.a), _written(w.b) * root
            if key in pairs:
                old = pairs[key]
                old[3], old[4] = _simplify(old[3] + u), _simplify(old[4] + v)
            else:
                pairs[key] = [_written(a), _simplify(_written(b) * root), power - i, u, v, r < 0]
    return whole, single, list(pairs.values())


def _joined(t):
    """A sum of fractions in one variable as a single fraction with real
    factors below, such as 2/(w**2 + 1) for 1/(1 + I*w) + 1/(1 - I*w)."""
    try:
        r = _as_ratio(t, imaginary=True)
    except _NoFormula:
        return t
    return _written_ratio(r.n, r.d)


def _written_ratio(n, d):
    if not n:
        return ZERO
    if any(c.b for c in d):
        d2 = [c.conjugate() for c in d]
        n, d = _poly_mul(n, d2), _poly_mul(d, d2)
    lead, d = d[-1].a, [c.a / d[-1].a for c in d]
    n = [_Ext(c.a / lead, c.b / lead, -1) for c in n]
    bottom, scale = ONE, _Q(1)
    try:
        found = [(f, k) for single, k in _repeats(d) for f in _pieces(single)] if len(d) > 1 else []
    except _NoFormula:
        found = [(d, 1)]
    for f, k in found:
        m = 1
        for c in f:                              # 4*w**2 + 1, not w**2 + 1/4
            m = _lcm(m, c.q)
        bottom = bottom * _written_poly([c * m for c in f], X) ** k
        for _ in range(k):
            scale = scale * m
    return _simplify(_written_poly(_poly_scale(n, _Ext(scale, _Q(0), -1)), X)) / bottom


# ---- Laplace ----

def _for_positive(t):
    """The formula t for a variable above 0, where abs(x) is x."""
    if t.op == "f" and t.args[0] == "abs":
        c, rest = _split(t.args[1])
        if rest.op == "x":
            return _call("abs", c) * X
    return _rebuilt(t, _for_positive)


def _laplace(t):
    """The integral of t * e**(-s*t) from 0 to infinity: (F, where)."""
    t = _simplify(_for_positive(t))
    F, bound = _laplace_with_bound(t)
    return F, lambda s: s.real > bound


def _laplace_with_bound(t):
    """(F, b): F is right for Re s > b."""
    try:
        return _laplace_of_waves(_waves(t))
    except _NoFormula:
        pass
    F, bounds = _sum_of(t, _laplace_term)
    return F, max(bounds)


def _laplace_term(t):
    return _first_that_works(t, lambda t: _laplace_of_waves(_waves(t)), _laplace_of_log,
                             _laplace_of_fraction, _laplace_by_slope, _laplace_shifted)


def _line_parts(E):
    """(constant, slope) of a polynomial of degree 1 or less."""
    if len(E) > 2:
        raise _NoFormula
    return E[0] if E else ZERO, E[1] if len(E) > 1 else ZERO


def _laplace_of_waves(waves):
    total, bounds, over_t = ZERO, [-FAR], []
    s = X
    for w in waves:
        if len(w.E) == 3:
            total = total + _laplace_of_bell(w)
            continue
        e0, a = _line_parts(w.E)
        bounds.append(_number(a).real)
        front = w.c * exp(e0)
        if w.n == -1:
            over_t.append(w)
            continue
        if w.n < -1:
            raise _NoFormula
        shifted = _simplify(s - a)
        if not w.kind:
            total = total + front * _gamma_of(w.n + 1) / shifted ** _as_expr(w.n + 1)
            continue
        phase, b = _line_parts(w.A)
        _real(b)
        if not w.n.is_integer() or w.n > 12:
            raise _NoFormula
        c0, s0 = cos(phase), sin(phase)
        top = c0 * shifted - s0 * b if w.kind == "cos" else c0 * b + s0 * shifted
        F = _simplify(top / (shifted ** 2 + b ** 2))
        for _ in range(int(w.n)):                # t*f(t) goes with -F'(s)
            F = _simplify(-_diff(F, {}))
        total = total + front * F
    return total + _laplace_over_t(over_t), max(bounds)


def _laplace_over_t(waves):
    """A sum of waves with 1/t that has a finite value at 0, like sin(t)/t."""
    total, at_zero = ZERO, ZERO
    for w in waves:
        e0, a = _line_parts(w.E)
        front, shifted = w.c * exp(e0), _simplify(X - a)
        if not w.kind:
            at_zero = at_zero + front
            total = total - front * ln(shifted)
            continue
        phase, b = _line_parts(w.A)
        _real(b)
        c0, s0 = cos(phase), sin(phase)
        at_zero = at_zero + front * (c0 if w.kind == "cos" else s0)
        log, angle = ln(shifted ** 2 + b ** 2) / 2, _call("atan", b / shifted)
        total = total + front * (-c0 * log - s0 * angle if w.kind == "cos" else c0 * angle - s0 * log)
    if waves and not _is_zero(at_zero):
        raise _NoFormula
    return total


def _laplace_of_bell(w):
    """exp(-a*t**2 + b*t + c)"""
    c, b, a = w.E
    if w.kind or w.n or _real(a) >= 0:
        raise _NoFormula
    a = -a
    root = _written_sqrt(a)
    shifted = _simplify(X - b)
    return w.c * exp(c) * sqrt(PI) / (2 * root) * exp(shifted ** 2 / (4 * a)) * _call("erfc", shifted / (2 * root))


def _laplace_of_log(t):
    """t**p * exp(a*t) * ln(k*t)"""
    c, factors = _factors(t)
    logs = [k for k, (b, p) in factors.items() if b.op == "f" and b.args[0] == "ln" and p == 1]
    if len(logs) != 1:
        raise _NoFormula
    inside = _waves(factors.pop(logs[0])[0].args[1])
    rest = _waves(_from_factors(factors))
    if len(inside) != 1 or len(rest) != 1 or inside[0].kind or inside[0].E or rest[0].kind:
        raise _NoFormula
    u, w = inside[0], rest[0]
    e0, a = _line_parts(w.E)
    if _real(u.c) <= 0 or w.n <= -1:
        raise _NoFormula
    s = _simplify(X - a)
    p = w.n + 1
    F = _gamma_of(p) / s ** _as_expr(p) * (_as_expr(u.n) * (_digamma_of(p) - ln(s)) + ln(u.c))
    return c * w.c * exp(e0) * F, _number(a).real


def _laplace_of_fraction(t):
    """1/(t + a), by the exponential integral"""
    if t.op != "/" or not _is_free(t.args[0]):
        raise _NoFormula
    line = _straight(t.args[1])
    if line is None:
        raise _NoFormula
    a = _simplify(line[0] / line[1])
    if _real(a) <= 0:
        raise _NoFormula
    return t.args[0] / line[1] * exp(a * X) * _call("e1", a * X), Num(0)


def _laplace_by_slope(t):
    """erf(t), si(t), ln(t + 1), ...: f' has a transform, and F = (f(0) + F1)/s"""
    if t.op != "f" or t.args[0] in ("abs", "tan", "sec", "csc", "cot"):
        raise _NoFormula
    start = _put(t, ZERO)
    if not _number(start).is_real():
        raise _NoFormula
    F, bound = _laplace_with_bound(_simplify(_diff(t, {})))
    return (start + F) / X, max(bound, Num(0))


def _laplace_shifted(t):
    """exp(a*t) * g(t)"""
    c, factors = _factors(t)
    for k, (b, p) in factors.items():
        if b.op == "f" and b.args[0] == "exp" and len(factors) > 1:
            line = _straight(b.args[1])
            if line is None or not _is_zero(line[0]):
                continue
            a = _simplify(line[1] * _as_expr(p))
            F, bound = _laplace_with_bound(_from_factors({j: v for j, v in factors.items() if j != k}))
            return c * _put(F, X - a), bound + _number(a).real
    raise _NoFormula


def _inverse_laplace(F):
    """The function whose Laplace transform is F: (f, where)."""
    return _first_that_works(F, _inverse_of_ratio, _inverse_of_terms, _inverse_by_slope), _above_zero


def _inverse_of_ratio(F):
    whole, single, pairs = _poles_of(F)
    if whole:
        raise _NoFormula                         # a spike at t = 0
    t, total = X, ZERO
    for p, k, c in single:
        total = total + c * t ** (k - 1) / _factorial(k - 1) * exp(p * t)
    for a, b, k, u, v, is_round in pairs:
        wave = u * cos(b * t) - v * sin(b * t) if is_round else \
            u * _call("cosh", b * t) + v * _call("sinh", b * t)
        total = total + 2 * t ** (k - 1) / _factorial(k - 1) * exp(a * t) * wave
    return total


def _inverse_of_terms(F):
    total = ZERO
    for term in _spread_out(F):
        c, rest = _split(term)
        total = total + c * _first_that_works(rest, _inverse_of_ratio, _inverse_of_power, _inverse_of_root_exp,
                                              _inverse_by_slope)
    return total


def _inverse_of_power(F):
    """1/(s + a)**p, also for p = 1/2, and with ln(s + a) on top"""
    c, factors = _factors(F)
    p, line, log = Num(0), None, False
    for b, power in factors.values():
        if b.op == "f" and b.args[0] == "ln" and power == 1 and not log:
            b, log = b.args[1], True
        else:
            p -= power
        here = _straight(b)
        if here is None or line is not None and not (
                _is_zero(here[0] - line[0]) and _is_zero(here[1] - line[1])):
            raise _NoFormula
        line = here
    if line is None or p <= 0 or _real(line[1]) <= 0:
        raise _NoFormula
    b, a = line
    t, q = X, _as_expr(p)
    f = t ** _as_expr(p - 1) * exp(-_simplify(b / a) * t) / _gamma_of(p) / a ** q
    return c * f * (_digamma_of(p) - ln(t) + ln(a)) if log else c * f


def _inverse_of_root_exp(F):
    """exp(-a*sqrt(s)), alone or over sqrt(s) or s"""
    c, factors = _factors(F)
    a, p = None, Num(0)
    for b, power in factors.values():
        if b.op == "x":
            p = power
        elif b.op == "f" and b.args[0] == "exp" and a is None:
            k, rest = _split(b.args[1])
            if rest.key != sqrt(X).key:
                raise _NoFormula
            a = _simplify(-k * _as_expr(power))
        else:
            raise _NoFormula
    if a is None or _real(a) <= 0:
        raise _NoFormula
    t = X
    bell = exp(-a ** 2 / (4 * t))
    if p == 0:
        return c * a * bell / (2 * sqrt(PI) * t * sqrt(t))
    if p == Num("-0.5"):
        return c * bell / (sqrt(PI) * sqrt(t))
    if p == -1:
        return c * _call("erfc", a / (2 * sqrt(t)))
    raise _NoFormula


def _inverse_by_slope(F):
    """atan(1/s), ln((s + 1)/(s + 2)): -F'(s) goes with t*f(t)"""
    if not any(p.op == "f" and p.args[0] in ("ln", "atan") for p in _nodes(F).values()):
        raise _NoFormula
    if abs(_evaluate(F, [Num(10) ** 25], {})) > Num(10) ** -15:
        raise _NoFormula
    return -_inverse_of_ratio(_simplify(_diff(F, {}))) / X


# ---- Fourier ----

def _fourier(t):
    """The integral of t * e**(-i*w*t) over the real line: (F, where)."""
    if any(p.op == "f" and p.args[0] == "abs" for p in _nodes(t).values()):
        return _first_that_works(t, _two_halves, lambda t: _sum_of(t, _fourier_term)[0]), _on_real_line
    return _sum_of(t, _fourier_term)[0], _on_real_line


def _fourier_term(t):
    return _first_that_works(t, _fourier_of_bell, _fourier_of_fraction, _fourier_of_size,
                             _fourier_of_cosh, _two_halves), None


def _two_halves(t):
    """A function with abs(t) in it: the Laplace transforms of both sides."""
    if not any(p.op == "f" and p.args[0] == "abs" for p in _nodes(t).values()):
        raise _NoFormula
    total, halves = ZERO, []
    for sign in (1, -1):
        def change(p):
            if p.op == "f" and p.args[0] == "abs":
                c, rest = _split(p.args[1])
                if rest.op != "x":
                    raise _NoFormula
                return size(c) * X
            return (X if sign > 0 else -X) if p.op == "x" else _rebuilt(p, change)
        halves.append(_simplify(_undone(change(t))))
        F, bound = _laplace_with_bound(halves[-1])
        if bound >= 0:
            raise _NoFormula
        total = total + _put(F, IM * X if sign > 0 else -IM * X)
    if halves[0].key == halves[1].key:           # an even function
        try:
            return 2 * _half_of_waves(halves[0], "cos")
        except _NoFormula:
            pass
    return _joined(_simplify(total))


def _as_shifts(waves):
    """Waves without powers or growth as [(c, b), ...], the sum of c*e**(i*b*t)."""
    out = []
    for w in waves:
        e0, a = _line_parts(w.E)
        if w.n or _number(a).real:
            raise _NoFormula
        b0 = _simplify(a / IM)
        c = w.c * exp(e0)
        if not w.kind:
            out.append((c, b0))
            continue
        phase, b = _line_parts(w.A)
        _real(b)
        turn = exp(IM * phase)
        if w.kind == "cos":
            out += [(c / 2 * turn, b0 + b), (c / 2 / turn, b0 - b)]
        else:
            out += [(c / 2 * turn / IM, b0 + b), (-c / 2 / turn / IM, b0 - b)]
    return out


def _fourier_of_bell(t):
    """t**n * exp(-a*t**2 + b*t + c), also with sin and cos"""
    total = ZERO
    for w in _waves(t):
        if len(w.E) != 3 or not w.n.is_integer() or not 0 <= w.n <= 12 or _real(w.E[2]) >= 0:
            raise _NoFormula
        c, b, a = w.E
        a = -a
        grow = _K(_number(b).real) if _number(b).imag else b
        turn = _simplify((b - grow) / IM)
        for k, shift in _as_shifts([_Wave(w.c, 0, (), w.kind, w.A)]):
            u = _simplify(X - shift - turn)
            G = sqrt(PI) / _written_sqrt(a) * exp(_simplify(c + grow ** 2 / (4 * a)) - u ** 2 / (4 * a)
                                                  - IM * grow * u / (2 * a))
            for _ in range(int(w.n)):            # t*f(t) goes with i*F'(w)
                G = _simplify(IM * _diff(G, {}))
            total = total + k * G
    return total


def _fourier_of_fraction(t):
    """A fraction of polynomials, also times sin(b*t) or cos(b*t)"""
    c, factors = _factors(t)
    waves, rest = {}, {}
    for k, (b, p) in factors.items():
        (waves if b.op == "f" and b.args[0] in ("sin", "cos", "exp") or b.op == "**" else rest)[k] = (b, p)
    F = _fourier_of_ratio(_from_factors(rest))
    total = ZERO
    for k, shift in _as_shifts(_waves(_from_factors(waves))):
        total = total + k * _put(F, _simplify(X - shift))
    return c * total


def _fourier_of_ratio(t):
    whole, single, pairs = _poles_of(t)
    if whole:
        raise _NoFormula
    w, total = X, ZERO
    for p, k, c in single:
        if k > 1 or not _is_zero(p):             # not even the principal value exists
            raise _NoFormula
        total = total - IM * PI * c * w / size(w)
    for a, b, k, u, v, is_round in pairs:
        if not is_round:
            raise _NoFormula
        # 2*pi*|w|**(k-1)/(k-1)! * e**(-i*w*a - b*|w|) * (Re z + i*sign(w)*Im z),
        # where z = (-i)**k * (u - i*v)
        re, im = [(u, -v), (-v, -u), (-u, v), (v, u)][k % 4]
        re, im = _simplify(re), _simplify(im)
        front = 2 * PI * exp(-IM * w * a - b * size(w)) / _factorial(k - 1)
        even = w ** (k - 1) if k % 2 else size(w) * w ** (k - 2)    # |w|**(k-1)
        odd = w / size(w) if k == 1 else size(w) * w ** (k - 2) if k % 2 else w ** (k - 1)
        total = total + front * (re * even + IM * im * odd)
    return total


def _fourier_of_size(t):
    """abs(t)**p for -1 < p < 0"""
    c, factors = _factors(t)
    if len(factors) != 1:
        raise _NoFormula
    (b, p), = factors.values()
    if b.op == "f" and b.args[0] == "sqrt":
        b, p = b.args[1], p / 2
    if b.op != "f" or b.args[0] != "abs" or not -1 < p < 0:
        raise _NoFormula
    k, rest = _split(b.args[1])
    if rest.op != "x":
        raise _NoFormula
    return 2 * c * size(k) ** _as_expr(p) * _half_power(p, "cos")


def _half_power(p, kind):
    """The integral of t**p * cos(w*t), or sin, from 0 to infinity."""
    if p == -1 and kind == "sin":
        return PI / 2 * X / size(X)
    if not (-1 if kind == "cos" else -2) < p < 0 or p == -1:
        raise _NoFormula
    turn = _call(kind, _as_expr(p + 1) * PI / 2)
    if p == Num("-0.5"):
        turn = 1 / sqrt(_K(2))
    elif p == Num("-1.5"):
        turn = -1 / sqrt(_K(2))
    F = _gamma_of(p + 1) * turn / size(X) ** _as_expr(p + 1)
    return F if kind == "cos" else F * X / size(X)


def _fourier_of_cosh(t):
    """1/cosh(a*t) and 1/cosh(a*t)**2"""
    c, factors = _factors(t)
    if len(factors) != 1:
        raise _NoFormula
    (b, p), = factors.values()
    if b.op != "f" or b.args[0] != "cosh" or p not in (-1, -2):
        raise _NoFormula
    k, rest = _split(b.args[1])
    if rest.op != "x":
        raise _NoFormula
    a = _simplify(size(k))
    u = PI * X / (2 * a)
    return c * (PI / a / _call("cosh", u) if p == -1 else PI * X / a ** 2 / _call("sinh", u))


def _inverse_fourier(F):
    f, where = _fourier(F)
    return _simplify(_undone(_put(f, -X))) / (2 * PI), where


def _one_sided(kind, inverse=False):
    """The sine or cosine transform, as a function of the formula."""
    def find(t):
        t = _simplify(_for_positive(t))
        F = _first_that_works(t, lambda t: _half_of_waves(t, kind), lambda t: _half_by_symmetry(t, kind),
                              lambda t: sum([_half_term(term, kind) for term in _spread_out(t)], ZERO))
        return (2 * F / PI if inverse else F), _on_real_line
    return find


def _half_term(t, kind):
    c, rest = _split(t)
    return c * _first_that_works(rest, lambda t: _half_of_waves(t, kind), lambda t: _half_of_power(t, kind),
                                 lambda t: _half_by_symmetry(t, kind))


def _half_of_power(t, kind):
    w, = _waves(t)
    if w.E or w.kind:
        raise _NoFormula
    return w.c * _half_power(w.n, kind)


def _half_of_waves(t, kind):
    """From the Laplace transform at s = i*w: its real part, or minus its
    imaginary part."""
    F, bound = _laplace_with_bound(t)
    if bound >= 0:
        raise _NoFormula
    try:
        r = _as_ratio(_put(F, IM * X), imaginary=True)
        n, d = r.n, r.d
        back = [c.conjugate() for c in d]
        n, d = _poly_mul(n, back), _poly_mul(d, back)
        if any(c.b for c in d):
            raise _NoFormula
        zero = _Q(0)
        part = _trim([_Ext(c.a if kind == "cos" else -c.b, zero, -1) for c in n])
        r = _Ratio(part, d)
        return _written_ratio(r.n, r.d)
    except _NoFormula:
        pass
    total = ZERO                                 # exp(-a*t) with a like pi
    for w in _waves(t):
        e0, a = _line_parts(w.E)
        if w.n or w.kind or len(w.E) != 2:
            raise _NoFormula
        _real(a)
        total = total + w.c * exp(e0) * (-a if kind == "cos" else X) / (a ** 2 + X ** 2)
    return total


def _half_by_symmetry(t, kind):
    """For an even or odd function: half of its Fourier transform."""
    sign = 1 if kind == "cos" else -1
    for x in ("0.3137", "1.2713", "2.7177"):
        a, b = _evaluate(t, [Num(x)], {}), _evaluate(t, [-Num(x)], {})
        if abs(a - sign * b) > Num(10) ** -30 * abs(a):
            raise _NoFormula
    F, _ = _fourier(t)
    return F / 2 if kind == "cos" else IM * F / 2


# ---- Mellin ----

def _mellin(t):
    """The integral of t * x**(s - 1) from 0 to infinity: (F, where)."""
    F, strips = _sum_of(_simplify(_for_positive(t)), _mellin_term)
    low, high = max(a for a, b in strips), min(b for a, b in strips)
    if low >= high:
        raise _NoFormula
    return F, lambda s: low < s.real < high


def _mellin_term(t):
    """x**p * K(a*x**q) for one of the functions K below."""
    c, factors = _factors(t)
    p, core = Num(0), []
    for b, power in factors.values():
        if b.op == "x":
            p += power
        elif b.op == "f" and b.args[0] == "sqrt" and b.args[1].op == "x":
            p += power / 2
        else:
            core.append((b, power))
    if len(core) != 1:
        raise _NoFormula
    (b, power), = core
    s = X
    H = _mellin_kernel(b, power)
    front, a, q, F, low, high = H
    if _real(a) <= 0 or not q:
        raise _NoFormula
    # x**p * K(a*x**q) has a**(-(s + p)/q) * F((s + p)/q) / |q|
    u = _simplify((s + _as_expr(p)) / _as_expr(q))
    ends = sorted((low * q - p, high * q - p))
    return c * front * a ** (-u) * _put(F, u) / _as_expr(abs(q)), tuple(ends)


def _one_power(t):
    """(a, q) if t is a*x**q."""
    some = _waves(t)
    if len(some) != 1 or some[0].kind or some[0].E:
        raise _NoFormula
    return some[0].c, some[0].n


def _mellin_kernel(b, power):
    """b**power as front * K(a*x**q): (front, a, q, transform of K, strip)."""
    s, gamma = X, _f("gamma")
    if b.op in "+-":
        try:                                     # (c + d*x**q)**(-n)
            still, moving = [w for w in _waves(b) if not w.n and not w.E], [w for w in _waves(b) if w.n]
        except _NoFormula:
            still = moving = []
        if len(still) == len(moving) == 1 and power < 0 and not moving[0].kind and not moving[0].E:
            c, w = still[0].c, moving[0]
            if _real(c) <= 0:
                raise _NoFormula
            n = -power
            F = PI / sin(PI * s) if n == 1 else gamma(s) * gamma(_as_expr(n) - s) / _gamma_of(n)
            return c ** _as_expr(power), _simplify(w.c / c), w.n, F, Num(0), n
        c, rest = _split(_simplify(b - 1)), _split(_simplify(b + 1))   # 1/(exp(a*x) - 1) and + 1
        for (k, core), F, low in ((rest, gamma(s) * _call("zeta", s), Num(1)),
                                  (c, gamma(s) * _call("dirichlet_eta", s), Num(0))):
            if power == -1 and core.op == "f" and core.args[0] == "exp" and _is_c(k, 1):
                a, q = _one_power(core.args[1])
                return ONE, a, q, F, low, FAR
        raise _NoFormula
    if b.op != "f":
        raise _NoFormula
    name, u = b.args
    if name == "exp":
        a, q = _one_power(u)
        return ONE, _simplify(-a * _as_expr(power)), q, gamma(s), Num(0), FAR
    if power != 1:
        raise _NoFormula
    if name == "ln":
        parts = _waves(u)
        still, moving = [w for w in parts if not w.n], [w for w in parts if w.n]
        if len(still) != 1 or len(moving) != 1 or not _is_c(still[0].c, 1) or \
                any(w.kind or w.E for w in parts):
            raise _NoFormula
        return ONE, moving[0].c, moving[0].n, PI / (s * sin(PI * s)), Num(-1), Num(0)
    table = {
        "sin": (gamma(s) * sin(PI * s / 2), Num(-1), Num(1)),
        "cos": (gamma(s) * cos(PI * s / 2), Num(0), Num(1)),
        "atan": (-PI / (2 * s * cos(PI * s / 2)), Num(-1), Num(0)),
        "erfc": (gamma((s + 1) / 2) / (sqrt(PI) * s), Num(0), FAR),
        "e1": (gamma(s) / s, Num(0), FAR),
    }
    if name not in table:
        raise _NoFormula
    a, q = _one_power(u)
    return (ONE, a, q) + table[name]


def _inverse_mellin(c):
    """The inverse Mellin transform along Re s = c, as a function of the formula."""
    def find(F):
        total = ZERO
        for term in _spread_out(F):
            k, rest = _split(term)
            total = total + k * _inverse_mellin_term(rest, c)
        return total, _above_zero
    return find


def _inverse_mellin_term(F, c):
    k, factors = _factors(F)
    log, gammas, waves = ZERO, [], []            # log: the factor is exp(log*s)
    for b, power in factors.values():
        if b.op == "**" and _is_free(b.args[0]):
            b0, b1 = _straight(b.args[1]) or (None, None)
            if b1 is None:
                raise _NoFormula
            rate = ln(b.args[0]) * _as_expr(power)
            k, log = k * exp(rate * b0), log + rate * b1
        elif b.op == "f" and b.args[0] == "exp":
            b0, b1 = _straight(b.args[1]) or (None, None)
            if b1 is None:
                raise _NoFormula
            k, log = k * exp(b0 * _as_expr(power)), log + b1 * _as_expr(power)
        elif b.op == "f" and b.args[0] == "gamma" and power == 1:
            gammas.append(_straight(b.args[1]))
        elif b.op == "f" and b.args[0] in ("sin", "cos") and abs(power) == 1:
            waves.append((b.args[0], power, _straight(b.args[1])))
        else:
            raise _NoFormula
    if None in gammas or None in [w[2] for w in waves]:
        raise _NoFormula
    f = _inverse_mellin_table(gammas, waves, c)
    # with exp(log*s) = A**s the function is f(x/A)
    return k * _put(f, X * exp(-_simplify(log)))


def _inverse_mellin_table(gammas, waves, c):
    x = X
    if len(gammas) == 1 and not waves:
        p, q = gammas[0]                         # gamma(q*s + p)
        if _real(q) <= 0:
            raise _NoFormula
        m, start = _simplify(1 / q), _number(q) * c + _real(p)
        u, series = x ** m, ZERO
        if start.is_integer() and start <= 0 or start < -20:
            raise _NoFormula                     # on a pole
        n = 0
        while start + n < 0:                     # another strip
            series = series + _K((-1) ** n) * u ** n / _factorial(n)
            n += 1
        return x ** _simplify(p / q) / q * (exp(-u) - series)
    if len(gammas) == 2 and not waves:           # gamma(s)*gamma(n - s)
        (p, q), (n, minus) = sorted(gammas, key=lambda g: -_real(g[1]))
        if not (_is_zero(p) and _is_zero(q - 1) and _is_zero(minus + 1)) or not 0 < c < _real(n):
            raise _NoFormula
        return _gamma_of(_real(n)) / (1 + x) ** n
    if len(waves) != 1:
        raise _NoFormula
    (name, power, (phase, rate)), = waves
    if not _is_zero(phase):
        raise _NoFormula
    if len(gammas) == 1 and power == 1 and _is_zero(rate - PI / 2) and _is_zero(gammas[0][0]) \
            and _is_zero(gammas[0][1] - 1) and (0 if name == "cos" else -1) < c < 1:
        return _call(name, x)
    if not gammas and power == -1 and name == "sin" and _is_zero(rate - PI) and not c.is_integer():
        n = int(c) if c > 0 else int(c) - 1      # the strip n < Re s < n + 1
        return _K((-1) ** n) / PI * x ** (-n) / (1 + x)
    raise _NoFormula


# ---- Hankel ----

def _hankel(nu):
    """The Hankel transform with J_nu, as a function of the formula."""
    def find(t):
        return _sum_of(t, lambda term: (_hankel_term(term, nu), None))[0], _above_zero
    return find


def _hankel_term(t, nu):
    k, v = X, _as_expr(nu)
    try:
        w, = _waves(t)
    except (_NoFormula, ValueError):
        return _hankel_of_root(t, nu)
    if w.kind:
        raise _NoFormula
    n = w.n
    if not w.E:                                  # r**n
        if not -nu - 2 < n < Num("-0.5"):
            raise _NoFormula
        bottom = (nu - n) / 2
        if bottom.is_integer() and bottom <= 0:
            raise _NoFormula
        return w.c * _K(2) ** _as_expr(n + 1) * _gamma_of((nu + n) / 2 + 1) / _gamma_of(bottom) / \
            k ** _as_expr(n + 2)
    a = -w.E[-1]
    if _real(a) <= 0 or len(w.E) == 3 and not _is_zero(w.E[1]):
        raise _NoFormula
    front = w.c * exp(w.E[0])
    if len(w.E) == 3:                            # r**nu * exp(-a*r**2)
        base, step = nu, 2
        F = k ** v / (2 * a) ** (v + 1) * exp(-k ** 2 / (4 * a))
    else:                                        # exp(-a*r)/r
        root = sqrt(k ** 2 + a ** 2)
        F = ((root - a) / k) ** v / root
        base, step = Num(-1), 1
    times = (n - base) / step
    if not times.is_integer() or not 0 <= times <= 8:
        raise _NoFormula
    if step == 1:                                # r*f goes with -dF/da
        F = _by_rate(F, a, int(times), v)
        return front * F
    for _ in range(int(times)):                  # r**2*f goes with -(F'' + F'/k - nu**2*F/k**2)
        D = _simplify(_diff(F, {}))
        F = _simplify(-_diff(D, {}) - D / k + v ** 2 * F / k ** 2)
    return front * F


def _by_rate(F, a, times, v):
    """(-d/da)**times of the transform of exp(-a*r)/r."""
    k, rate = X, Expr("x", 1)
    root = sqrt(k ** 2 + rate ** 2)
    G = ((root - rate) / k) ** v / root
    for _ in range(times):
        G = _simplify(-_diff(G, {}, 1))

    def change(p):
        return a if p.op == "x" and p.args[0] == 1 else _rebuilt(p, change)
    return change(G)


def _hankel_of_root(t, nu):
    """(r**2 + a)**(-1/2) and (r**2 + a)**(-3/2), for nu = 0"""
    c, factors = _factors(t)
    if nu or len(factors) != 1:
        raise _NoFormula
    (b, p), = factors.values()
    if b.op == "f" and b.args[0] == "sqrt":
        b, p = b.args[1], p / 2
    q = _coefficients(b, 2)
    if q is None or p not in (Num("-0.5"), Num("-1.5")):
        raise _NoFormula
    q = _shortened(q)
    if len(q) != 3 or not _is_zero(q[1]) or _real(q[0]) <= 0 or _real(q[2]) <= 0:
        raise _NoFormula
    a = _written_sqrt(_simplify(q[0] / q[2]))
    return c * q[2] ** _as_expr(p) * exp(-a * X) / (X if p == Num("-0.5") else a)


# ---- Hilbert ----

def _hilbert(t):
    """1/pi times the integral of t(x)/(t - x) over the real line: (H, where)."""
    return _sum_of(t, lambda term: (_hilbert_term(term), None))[0], _on_real_line


def _hilbert_term(t):
    return _first_that_works(t, _hilbert_of_waves, _hilbert_of_ratio, _hilbert_of_sinc)


def _hilbert_of_waves(t):
    total = ZERO
    for w in _waves(t):
        if w.n:
            raise _NoFormula
        if len(w.E) == 3 and not w.kind and _real(w.E[2]) < 0:
            c, b, a = w.E                        # a bell curve gives Dawson's function
            _real(b)
            a = -a
            r = _written_sqrt(a)
            total = total + w.c * exp(c + b ** 2 / (4 * a)) * 2 / sqrt(PI) * _call("dawson", r * X - b / (2 * r))
        elif not _varies(w.E) and w.kind and len(w.A) == 2:
            u = _poly_text(w.A, X)               # sin turns into -cos, cos into sin
            _real(w.A[1])
            total = total + w.c * _exponential(w.E) * (sin(u) if w.kind == "cos" else -cos(u))
        elif w.kind or w.E:
            raise _NoFormula                     # a constant alone gives 0
    return total


def _hilbert_of_ratio(t):
    whole, single, pairs = _poles_of(t)
    if len(whole) > 1 or single or not all(p[-1] for p in pairs):
        raise _NoFormula
    total = ZERO
    for a, b, k, u, v, _ in pairs:
        # c/(x - p)**k becomes i*c/(x - p)**k when p is above the real line.
        # 1/(y - i*b)**k is (y + i*b)**k / (y**2 + b**2)**k
        y = _simplify(X - a)
        re, im = ONE, ZERO
        for _ in range(k):
            re, im = _simplify(re * y - im * b), _simplify(re * b + im * y)
        total = total + 2 * (-v * re - u * im) / _simplify(y ** 2 + b ** 2) ** k
    return total if len(pairs) < 2 else _joined(_simplify(total))


def _hilbert_of_sinc(t):
    """sin(b*x)/x"""
    w, = _waves(t)
    if w.n != -1 or w.E or w.kind != "sin" or len(w.A) != 2 or not _is_zero(w.A[0]):
        raise _NoFormula
    _real(w.A[1])
    return w.c * (1 - cos(w.A[1] * X)) / X


def _inverse_hilbert(t):
    H, where = _hilbert(t)
    return -H, where
