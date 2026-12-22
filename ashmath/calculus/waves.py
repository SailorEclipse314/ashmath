"""Sums of terms like x**2 * exp(3*x) * cos(2*x), and their antiderivatives."""

from ..core.num import Num
from ..core.expressions import Expr, _as_expr, _call, _evaluate, _is_c, _K, _simplify
from .fractions import _coefficients, _is_free, _NoFormula, _whole_power, _written_sqrt

__all__ = []


# ---------------------------------------------------------------------------
# A wave is c * x**n * exp(E(x)) * cos(A(x)), or with sin or without either.
# E and A are polynomials of degree 1 or 2 at most, n any real number. Every
# product of powers, exp, sin, cos, sinh and cosh is a sum of waves, because
# sin(a)*cos(b) = (sin(a + b) + sin(a - b))/2 and so on.
# ---------------------------------------------------------------------------

PI = Expr("pi")
X = Expr("x", 0)
MOST = 300            # give up when there are more terms than this


def _number(t):
    """The value of a constant formula."""
    return Num(_evaluate(t, [], {}))


def _is_zero(t):
    if _is_c(t):
        return not t.args[0]
    return abs(_number(t)) < Num(10) ** -(Num.precision - 12)


def _shortened(p):
    """Polynomial coefficients, simplified and without zeros at the end."""
    p = [_simplify(c) for c in p]
    while p and _is_zero(p[-1]):
        p.pop()
    return p


def _added(p, q, sign=1):
    out = []
    for i in range(max(len(p), len(q))):
        a, b = p[i] if i < len(p) else _K(0), q[i] if i < len(q) else _K(0)
        out.append(a + b if sign > 0 else a - b)
    return _shortened(out)


def _poly_text(p, x):
    """A polynomial with constant formulas as coefficients, in x."""
    total = _K(0)
    for k in range(len(p) - 1, -1, -1):
        total = total + p[k] * x ** k
    return total


class _Wave:
    """c * x**n * exp(E) * (cos or sin)(A). kind is "cos", "sin" or None."""

    __slots__ = ("c", "n", "E", "kind", "A")

    def __init__(self, c, n=0, E=(), kind=None, A=()):
        E, A = list(E), list(A)
        if kind and not A:
            c, kind = (c if kind == "cos" else _K(0)), None
        elif kind:                       # cos(-x) is cos(x), sin(-x) is -sin(x)
            top = _number(A[-1])
            if top.is_real() and top < 0:
                A = [_simplify(-a) for a in A]
                c = -c if kind == "sin" else c
        self.c, self.n, self.E, self.kind, self.A = c, Num(n), E, kind, A

    def shape(self):
        """What two waves must share to be added up."""
        return (tuple(repr(a.key) for a in self.E), tuple(repr(a.key) for a in self.A))


def _wave_product(a, b):
    c, n, E = a.c * b.c, a.n + b.n, _added(a.E, b.E)
    if not a.kind or not b.kind:
        return [_Wave(c, n, E, a.kind or b.kind, a.A if a.kind else b.A)]
    c, plus, minus = c / 2, _added(a.A, b.A), _added(a.A, b.A, -1)
    if a.kind == b.kind:                 # cos cos or sin sin
        return [_Wave(c, n, E, "cos", minus),
                _Wave(c if a.kind == "cos" else -c, n, E, "cos", plus)]
    return [_Wave(c, n, E, "sin", plus),
            _Wave(c if a.kind == "sin" else -c, n, E, "sin", minus)]


def _tidy_waves(waves):
    """Add up the ones that only differ in c."""
    if len(waves) > MOST:
        raise _NoFormula
    found = {}
    for w in waves:
        key = (str(w.n), w.kind, w.shape())
        if key in found:
            found[key].c = found[key].c + w.c
        else:
            found[key] = _Wave(w.c, w.n, w.E, w.kind, w.A)
    out = []
    for w in found.values():
        w.c = _simplify(w.c)
        if not _is_zero(w.c):
            out.append(w)
    return out


def _inside(t):
    """Polynomial coefficients of what is inside an exp, sin or cos."""
    p = _coefficients(t, 2)
    if p is None or len(p) > 3:
        raise _NoFormula
    return _shortened(p)


def _waves(t):
    """The formula t, in the variable x, as a list of waves, or _NoFormula."""
    if _is_free(t):
        return _tidy_waves([_Wave(t)])
    op, args = t.op, t.args
    if op == "x":
        return [_Wave(_K(1), 1)]
    if op == "neg":
        return [_Wave(-w.c, w.n, w.E, w.kind, w.A) for w in _waves(args[0])]
    if op in "+-":
        a, b = _waves(args[0]), _waves(args[1])
        if op == "-":
            b = [_Wave(-w.c, w.n, w.E, w.kind, w.A) for w in b]
        return _tidy_waves(a + b)
    if op == "*":
        return _all_products(_waves(args[0]), _waves(args[1]))
    if op == "/":
        return _all_products(_waves(args[0]), [_wave_power(_waves(args[1]), Num(-1))])
    if op == "root":
        return [_wave_power(_waves(args[0]), Num(1) / args[1])]
    if op == "**":
        base, power = args
        if _is_free(base):               # 2**x is exp(x*ln(2))
            if not _number(base).is_real() or _number(base) <= 0:
                raise _NoFormula
            rate = _call("ln", base)
            return [_Wave(_K(1), 0, _shortened([c * rate for c in _inside(power)]))]
        if not _is_free(power) or not _number(power).is_real():
            raise _NoFormula
        n, some = _whole_power(power), _waves(base)
        if n is not None and 0 < n <= 40 and (len(some) > 1 or some and some[0].kind):
            out = some
            for _ in range(n - 1):
                out = _all_products(out, some)
            return out
        return [_wave_power(some, _number(power))]
    if op == "f":
        name, u = args
        if name == "sqrt":
            return [_wave_power(_waves(u), Num("0.5"))]
        if name == "exp":
            return [_Wave(_K(1), 0, _inside(u))]
        if name in ("sin", "cos"):
            return _tidy_waves([_Wave(_K(1), 0, (), name, _inside(u))])
        if name in ("sinh", "cosh"):
            E = _inside(u)
            half = _K(1) / 2
            return [_Wave(half, 0, E),
                    _Wave(half if name == "cosh" else -half, 0, [_simplify(-a) for a in E])]
    raise _NoFormula


def _wave_power(waves, power):
    """(c * x**n * exp(E)) ** power, if that is all there is."""
    if len(waves) != 1 or waves[0].kind:
        raise _NoFormula
    w = waves[0]
    if not power.is_integer():
        c = _number(w.c)
        # (x**2)**0.5 is abs(x), and (-x)**0.5 isn't a constant times x**0.5
        if not c.is_real() or c < 0 or w.n and not (w.n == 1 or w.n * power == 1 and not w.n.is_integer()):
            raise _NoFormula
    c = w.c ** _as_expr(power) if power != Num("0.5") else _written_sqrt(w.c)
    return _Wave(c, w.n * power, _shortened([a * _as_expr(power) for a in w.E]))


def _all_products(some, others):
    if len(some) * len(others) > MOST:
        raise _NoFormula
    return _tidy_waves([w for a in some for b in others for w in _wave_product(a, b)])


# ---- antiderivatives of waves ----

def _exponential(E, x=X):
    """exp(E) as a formula, written 2**x where that is what it is."""
    if not E:
        return _K(1)
    if len(E) == 2 and _is_zero(E[0]):
        a = E[1]
        flipped = a.op == "neg"
        inner = a.args[0] if flipped else a
        if inner.op == "f" and inner.args[0] == "ln":
            return inner.args[1] ** (-x if flipped else x)
    return _call("exp", _poly_text(E, x))


def _integral_of_waves(waves):
    """An antiderivative of a sum of waves, or _NoFormula."""
    groups = {}
    for w in waves:
        E, A, cos_part, sin_part = groups.setdefault(w.shape(), (w.E, w.A, {}, {}))
        (sin_part if w.kind == "sin" else cos_part)[w.n] = w.c
    total = _K(0)
    for E, A, P, Q in groups.values():
        if not _varies(E) and not _varies(A):
            still = P if not A else {n: P.get(n, _K(0)) * _call("cos", A[0]) + Q.get(n, _K(0)) * _call("sin", A[0])
                                     for n in {**P, **Q}}
            total = total + _exponential(E) * _of_powers(still)
        elif any(not n.is_integer() for n in {**P, **Q}):
            raise _NoFormula
        elif len(E) < 3 and len(A) < 3:
            total = total + _of_linear(E, A, P, Q)
        elif min({**P, **Q}) < 0:
            raise _NoFormula
        elif len(E) == 3 and not A:
            total = total + _of_bell(E, P)
        elif len(A) == 3 and not E:
            total = total + _of_chirp(A, P, Q)
        else:
            raise _NoFormula
    return total


def _varies(p):
    return len(p) > 1


def _of_powers(P):
    total = _K(0)
    for n, c in P.items():
        total = total + (c * _call("ln", X) if n == -1 else c * X ** _as_expr(n + 1) / _as_expr(n + 1))
    return total


def _of_linear(E, A, P, Q):
    """The antiderivative of exp(a*x + ..) * (P(x)*cos(A) + Q(x)*sin(A)).

    For whole powers it is exp(..) * (U*cos(A) + V*sin(A)), and comparing the
    slope with P and Q gives U and V from the highest power down. Negative
    powers go up one at a time by parts, until 1/x is left."""
    zero = _K(0)
    a = E[1] if len(E) > 1 else zero
    b = A[1] if len(A) > 1 else zero
    P, Q = dict(P), dict(Q)
    front, U, V = _exponential(E), {}, {}
    extra = zero
    low = min({**P, **Q})
    for n in range(int(low), 0):
        p, q = P.pop(Num(n), zero), Q.pop(Num(n), zero)
        if n < -1:
            U[n + 1], V[n + 1] = p / (n + 1), q / (n + 1)
            k = Num(n + 1)
            P[k] = _simplify(P.get(k, zero) - (a * p + b * q) / (n + 1))
            Q[k] = _simplify(Q.get(k, zero) - (a * q - b * p) / (n + 1))
        elif not (_is_zero(p) and _is_zero(q)):
            extra = _over_x(E, A, a, b, p, q)
    size = a * a + b * b
    for n in range(int(max({**P, **Q}, default=Num(-1))), -1, -1):
        p = P.get(Num(n), zero) - (n + 1) * U.get(n + 1, zero) if n + 1 > 0 else zero
        q = Q.get(Num(n), zero) - (n + 1) * V.get(n + 1, zero) if n + 1 > 0 else zero
        U[n], V[n] = _simplify((a * p - b * q) / size), _simplify((b * p + a * q) / size)
    def poly(W):
        total = zero
        for n in sorted(W, reverse=True):
            total = total + W[n] * X ** n
        return total
    if not A:
        return front * poly(U) + extra
    angle = _poly_text(A, X)
    return front * (poly(U) * _call("cos", angle) + poly(V) * _call("sin", angle)) + extra


def _over_x(E, A, a, b, p, q):
    """The antiderivative of exp(E) * (p*cos(A) + q*sin(A)) / x."""
    if not _varies(A):
        c = p * _call("cos", A[0]) + q * _call("sin", A[0]) if A else p
        return c * _exponential(E[:1]) * _call("ei", a * X)
    if _varies(E):
        raise _NoFormula
    cos0, sin0 = _call("cos", A[0]), _call("sin", A[0])
    u = b * X
    return _exponential(E) * ((p * cos0 + q * sin0) * _call("ci", u) + (q * cos0 - p * sin0) * _call("si", u))


def _of_bell(E, P):
    """The antiderivative of P(x) * exp(a*x**2 + b*x + c), with erf or erfi."""
    c, b, a = E
    if not _number(a).is_real():
        raise _NoFormula
    down = _number(a) < 0
    r = _written_sqrt(-a if down else a)
    inside = r * X - b / (2 * r) if down else r * X + b / (2 * r)
    base = _call("sqrt", PI) / (2 * r) * _call("exp", c - b * b / (4 * a)) * \
        _call("erf" if down else "erfi", inside)
    front = _exponential(E)
    # d(x**(n-1) * exp) = ((n-1)*x**(n-2) + 2*a*x**n + b*x**(n-1)) * exp
    P, Q = dict(P), _K(0)
    for n in range(int(max(P)), 0, -1):
        p = P.pop(Num(n), _K(0)) / (2 * a)
        Q = Q + p * X ** (n - 1)
        P[Num(n - 1)] = P.get(Num(n - 1), _K(0)) - b * p
        if n > 1:
            P[Num(n - 2)] = P.get(Num(n - 2), _K(0)) - (n - 1) * p
    return Q * front + _simplify(P.get(Num(0), _K(0))) * base


def _of_chirp(A, P, Q):
    """The antiderivative of P*cos(a*x**2 + b*x + c) + Q*sin(..), with the
    Fresnel integrals. a > 0."""
    c, b, a = A
    if not _number(a).is_real():
        raise _NoFormula
    angle = _poly_text(A, X)
    cosine, sine = _call("cos", angle), _call("sin", angle)
    zero = _K(0)
    P, Q, total = dict(P), dict(Q), zero
    def add(R, n, v):
        R[Num(n)] = R.get(Num(n), zero) + v
    for n in range(int(max({**P, **Q})), 0, -1):
        p, q = P.pop(Num(n), zero) / (2 * a), Q.pop(Num(n), zero) / (2 * a)
        total = total + X ** (n - 1) * (p * sine - q * cosine)
        add(P, n - 1, -b * p)
        add(Q, n - 1, -b * q)
        if n > 1:
            add(Q, n - 2, -(n - 1) * p)
            add(P, n - 2, (n - 1) * q)
    p, q = _simplify(P.get(Num(0), zero)), _simplify(Q.get(Num(0), zero))
    r = _written_sqrt(2 * a / PI)
    u = r * (X + b / (2 * a))
    rest = _simplify(c - b * b / (4 * a))
    cos0, sin0 = _call("cos", rest), _call("sin", rest)
    return total + ((p * cos0 + q * sin0) * _call("fresnelc", u) + (q * cos0 - p * sin0) * _call("fresnels", u)) / r
