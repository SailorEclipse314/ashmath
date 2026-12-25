"""Exact solutions of linear ODEs with constant coefficients."""

from ..core.integers import _binomial, _falling
from ..core.num import I, Num
from ..core.functions import cos, exp, sin
from ..core.expressions import (
    Expr, _as_expr, _call, _diff, _evaluate, _K, _s_add, _s_div, _s_mul, _s_neg, _s_pow,
    _s_sub, _simplify, _terms)
from ..core.precision import _nice, _round_to
from ..core.vector import Vector
from ..core.matrix import Matrix, solve
from ..calculus.roots import polyroots

__all__ = []


# ---------------------------------------------------------------------------
# Exact solutions of linear equations with constant coefficients
#
#     y^(q) = a[q-1] y^(q-1) + ... + a[0] y + g(t)
#
# The homogeneous part comes from the roots r of the characteristic
# polynomial: t^k * e^(r t) for each root (k below its multiplicity). For
# g made of polynomials, exponentials, sines and cosines, a particular
# solution comes from undetermined coefficients. Everything is done with
# complex exponentials, then turned into cos and sin when the answer is real.
# ---------------------------------------------------------------------------

def _free_of_vars(t):
    if t.op == "x":
        return False
    return all(_free_of_vars(a) for a in t.args if isinstance(a, Expr))


def _constant_value(t):
    """The value of a formula with no variables in it."""
    return Num(_evaluate(t, [], {}))


def _exp_polynomial(t, var=0):
    """A formula in t as {lambda: {k: c}}, meaning the sum of c t^k e^(lambda t);
    None if it isn't of that kind."""
    if _free_of_vars(t):
        v = _constant_value(t)
        return {Num(0): {0: v}} if v else {}
    total = {}
    for c, factors in _terms(t, {}).values():
        piece = {Num(0): {0: c[0] / c[1]}}
        for b, p in factors.values():
            if not (p.is_real() and p.is_integer()):
                return None
            k = int(p)
            if b.op == "x" and b.args[0] == var and k >= 0:
                factor = {Num(0): {1: Num(1)}}
            elif b.op == "f" and b.args[0] in ("exp", "sin", "cos"):
                line = _linear_in(b.args[1], var)
                if line is None:
                    return None
                a, shift = line
                if b.args[0] == "exp":
                    factor = {a: {0: exp(shift)}}
                else:
                    e1, e2 = exp(I * shift), exp(-I * shift)
                    if b.args[0] == "cos":
                        factor = {I * a: {0: e1 / 2}, -I * a: {0: e2 / 2}}
                    else:
                        factor = {I * a: {0: e1 / (2 * I)}, -I * a: {0: -e2 / (2 * I)}}
                factor = factor if k > 0 else None
                if factor is None:
                    return None
            elif _free_of_vars(b):
                piece = _ep_mul(piece, {Num(0): {0: _constant_value(b) ** p}})
                continue
            else:
                return None
            power = factor
            for _ in range(k - 1):
                power = _ep_mul(power, factor)
            piece = _ep_mul(piece, power)
        total = _ep_add(total, piece)
    return total


def _linear_in(t, var):
    """(a, b) if formula t is a*t + b with a, b constants, else None."""
    if _free_of_vars(t):
        return Num(0), _constant_value(t)
    a, b = Num(0), Num(0)
    for c, factors in _terms(t, {}).values():
        value = c[0] / c[1]
        if not factors:
            b += value
            continue
        if len(factors) != 1:
            return None
        (base, p), = factors.values()
        if base.op == "x" and base.args[0] == var and p == 1:
            a += value
        elif _free_of_vars(base):
            b += value * _constant_value(base) ** p
        else:
            return None
    return a, b


def _ep_add(x, y):
    out = {lam: dict(ks) for lam, ks in x.items()}
    for lam, ks in y.items():
        target = None
        for other in out:
            if other == lam:
                target = other
        if target is None:
            out[lam] = dict(ks)
            continue
        for k, c in ks.items():
            out[target][k] = out[target].get(k, Num(0)) + c
    return out


def _ep_mul(x, y):
    out = {}
    for l1, k1 in x.items():
        for l2, k2 in y.items():
            term = {}
            for a, c in k1.items():
                for b, d in k2.items():
                    term[a + b] = term.get(a + b, Num(0)) + c * d
            out = _ep_add(out, {l1 + l2: term})
    return out


def _exact_solution(problem, precision):
    """A printable formula for the solution, or None."""
    if problem.m != 1 or problem.trees is None:
        return None
    q = problem.size
    tree = problem.trees[0]
    coefficients = []
    for j in range(q):                     # a_j = dF/d(y^(j)) must be constant
        slope = _simplify(_diff(tree, {}, j + 1))
        if not _free_of_vars(slope):
            return None
        coefficients.append(_constant_value(slope))
    # the forcing g(t): F with every y^(j) set to 0
    zero = {j + 1: _K(0) for j in range(q)}
    g = _simplify(_substitute(tree, zero))
    forcing = _exp_polynomial(g)
    if forcing is None:
        return None
    wp = precision + 15
    # characteristic polynomial P(r) = r^q - a[q-1] r^(q-1) - ... - a[0]
    P = [Num(1)] + [-coefficients[j] for j in range(q - 1, -1, -1)]
    roots = polyroots(P, precision=wp)
    groups = []                            # [root, multiplicity]
    for r in roots:
        for g_ in groups:
            if abs(g_[0] - r) <= Num(10) ** -(wp - 5) * max(abs(r), Num(1)):
                g_[1] += 1
                break
        else:
            groups.append([r, 1])

    def multiplicity(lam):
        for r, mu in groups:
            if abs(r - lam) <= Num(10) ** -(wp - 5) * max(abs(r), Num(1)):
                return mu
        return 0

    def P_derivative(i, x):                # P^(i)(x) / i!
        total = Num(0)
        n = len(P) - 1
        for idx, c in enumerate(P):
            power = n - idx
            if power >= i:
                total += c * _binomial(power, i) * x ** (power - i)
        return total

    old = Num.precision
    Num.precision = wp
    try:
        t0 = problem.t0
        terms = []                         # (coefficient, k, lambda, shifted?)
        # particular solution: t^mu * sum_j A_j t^j e^(lam t)
        for lam, ks in forcing.items():
            K = max(ks)
            mu = multiplicity(lam)
            rows, rhs = [], []
            for m_ in range(K + 1):        # match the coefficient of t^m e^(lam t)
                row = []
                for j in range(K + 1):
                    n = j + mu
                    i = n - m_
                    row.append(P_derivative(i, lam) * _falling(n, i) if 0 <= i <= n else Num(0))
                rows.append(row)
                rhs.append(ks.get(m_, Num(0)))
            A = solve(Matrix(rows), Vector(rhs))
            for j in range(K + 1):
                if A[j]:
                    terms.append((A[j], j + mu, lam, False))
        # homogeneous part: C * s^k e^(r s), s = t - t0, fitted to the initial values
        basis = [(k, r) for r, mu in groups for k in range(mu)]
        rows = []
        for j in range(q):
            rows.append([_falling(j, k) * r ** (j - k) if j >= k else Num(0) for k, r in basis])
        rhs = []
        for j in range(q):
            value = Num(0)                 # the particular part's j-th derivative at t0
            for A_, n, lam, _ in terms:
                for i in range(min(j, n) + 1):
                    value += (A_ * _binomial(j, i) * _falling(n, i) * t0 ** (n - i)
                              * lam ** (j - i) * exp(lam * t0))
            rhs.append(problem.initial[j] - value)
        C = solve(Matrix(rows), Vector(rhs))
        for (k, r), c in zip(basis, C):
            if c:
                terms.append((c, k, r, True))
        expr = _terms_to_formula(terms, t0, precision)
    finally:
        Num.precision = old
    return expr


def _substitute(t, mapping):
    """Formula t with variable k replaced by mapping[k]."""
    if t.op == "x":
        return mapping.get(t.args[0], t)
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    args = [_substitute(a, mapping) if isinstance(a, Expr) else a for a in t.args]
    if t.op == "of":
        return Expr("of", *args)
    if t.op == "f":
        return _call(args[0], args[1])
    if t.op == "root":
        return Expr("root", args[0], args[1])
    if t.op == "neg":
        return _s_neg(args[0])
    return {"+": _s_add, "-": _s_sub, "*": _s_mul, "/": _s_div, "**": _s_pow}[t.op](*args)


def _terms_to_formula(terms, t0, precision):
    """Sum of c * v^k * e^(lambda v) (v = t, or t - t0 if shifted) as a
    formula, written with cos and sin when it's real."""
    t = Expr("x", 0)
    s = t if not t0 else _s_sub(t, _as_expr(t0))
    biggest = max([abs(c) for c, k, lam, sh in terms] + [Num(0)])
    floor = biggest * Num(10) ** -(precision + 5)
    groups = {}
    for c, k, lam, shifted in terms:
        var = s if shifted else t
        lam_key = (str(_round_to(lam, abs(lam) + 1, precision + 5)), shifted or not t0, k)
        if lam_key in groups:
            groups[lam_key][0] += c
        else:
            groups[lam_key] = [c, k, lam, var]
    # is it real? every complex lambda needs its conjugate with the conjugate coefficient
    real = True
    for key, (c, k, lam, var) in groups.items():
        if lam.is_real():
            if abs(c.imag) > floor + abs(c) * Num(10) ** -(precision + 5):
                real = False
        else:
            partner = (str(_round_to(lam.conjugate(), abs(lam) + 1, precision + 5)), key[1], k)
            if partner not in groups or abs(groups[partner][0] - c.conjugate()) > \
                    floor + abs(c) * Num(10) ** -(precision + 3):
                real = False

    def number(x):
        if x.is_real():
            return _nice(x, precision + 8, precision)
        return _s_add(_nice(x.real, precision + 8, precision),
                      _s_mul(_nice(x.imag, precision + 8, precision), _as_expr(I)))

    total = _K(0)
    for key, (c, k, lam, var) in groups.items():
        if abs(c) <= floor:
            continue
        power = var ** k if k else _K(1)
        if real and not lam.is_real():
            if lam.imag < 0:
                continue                   # its partner covers it
            a, b = lam.real, lam.imag
            grow = exp(number(a) * var) if a else _K(1)
            wave = number(2 * c.real) * cos(number(b) * var) - number(2 * c.imag) * sin(number(b) * var)
            total = total + power * grow * wave
        else:
            value = c.real if real else c
            grow = exp(number(lam if not real else lam.real) * var) if lam else _K(1)
            total = total + number(value) * power * grow
    return _simplify(_as_expr(total))
