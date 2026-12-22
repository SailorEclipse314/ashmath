"""Fourier series solutions of the classic PDEs."""

from ..core.state import _tracing
from ..core.num import Num
from ..core.functions import cos, exp, sin, sqrt
from ..core.dual import _Dual
from ..core.expressions import (
    Expr, _as_expr, _call, _Formula, _K, _s_add, _s_div, _s_mul, _s_neg, _s_pow, _s_sub,
    _simplify, _terms)
from ..core.precision import _fraction_near, _nice, _round_to
from ..calculus.integrals import integral

__all__ = []


# ---------------------------------------------------------------------------
# Separation of variables: Fourier series solutions of the classic problems
#
#   heat     u_t  = k u_xx     on an interval
#   wave     u_tt = k u_xx     on an interval
#   Laplace  u_xx + u_yy = 0   on a rectangle
#
# with zero Dirichlet ends (sine series), zero Neumann ends (cosine series)
# or periodic ends (full Fourier series), and for Laplace any Dirichlet
# values on the four sides. The coefficients are integrals, worked out with
# integral(); the series is summed until its terms stop mattering.
# ---------------------------------------------------------------------------

def _pde_formula(F, dims, time):
    """F written out with D(...) as extra variables: (tree, {orders: var index})."""
    keys = {}
    first = (1 if time else 0) + dims + 1

    def D(*key):
        names = ["x", "y"][:dims]
        orders = [0] * dims
        for k in key:
            orders[_pde_formula.names.index(k)] += 1
        orders = tuple(orders)
        if orders not in keys:
            keys[orders] = first + len(keys)
        return Expr("x", keys[orders])
    args = [Expr("x", i) for i in range(first)]
    _tracing[0] += 1
    try:
        tree = _as_expr(F(*args, D))
    except Exception:
        return None, None
    finally:
        _tracing[0] -= 1
    return (_simplify(tree) if tree is not None else None), keys


def _single_term(tree, var):
    """k if tree is k * (variable var), else None."""
    terms = _terms(tree, {})
    if len(terms) != 1:
        return None
    (c, f), = terms.values()
    if len(f) != 1:
        return None
    (b, p), = f.values()
    if b.op == "x" and b.args[0] == var and p == 1:
        return c[0] / c[1]
    return None


def _zero_condition(c, kind):
    return c is not None and c.kind == kind and not callable(c.g) and not Num(c.g)


class _Series:
    """Fourier modes on [a, b] and the coefficients of a function in them."""

    def __init__(self, kind, a, b, precision):
        self.kind, self.a, self.b, self.L = kind, a, b, b - a
        self.precision = precision
        self.cache = {}

    def modes(self):
        """(n, 'sin' or 'cos') in order."""
        n = 0 if self.kind != "sin" else 1
        while True:
            if self.kind == "sin":
                yield n, "sin"
            elif self.kind == "cos":
                yield n, "cos"
            else:
                yield n, "cos"
                if n:
                    yield n, "sin"
            n += 1

    def frequency(self, n):
        return (2 if self.kind == "periodic" else 1) * Num.pi() * n / self.L

    def basis(self, mode, x):
        n, kind = mode
        w = self.frequency(n) * (x - self.a)
        return sin(w) if kind == "sin" else cos(w)

    def coefficient(self, f, mode, tag):
        key = (tag, mode)
        if key not in self.cache:
            n, kind = mode
            if not callable(f):
                value = Num(f)
                f_ = lambda x: value
            else:
                f_ = f
            scale = (1 if n == 0 else 2) / self.L
            self.cache[key] = scale * integral(self.a, self.b,
                                               lambda x: f_(x) * self.basis(mode, x),
                                               precision=self.precision + 5)
        return self.cache[key]


def _series_pde(F, domain, dims, time, conditions, periodic_dims, initial, order, precision):
    """A SeriesSolution if the problem is one of the classic ones, else None."""
    _pde_formula.names = ["x", "y"][:dims]
    tree, keys = _pde_formula(F, dims, time)
    if tree is None:
        return None
    if time and dims == 1:
        if (2,) not in keys:
            return None
        k = _single_term(tree, keys[(2,)])
        if k is None or not k.is_real() or k <= 0:
            return None
        if 0 in periodic_dims:
            kind = "periodic"
        elif _zero_condition(conditions["left"], "dirichlet") and _zero_condition(conditions["right"], "dirichlet"):
            kind = "sin"
        elif _zero_condition(conditions["left"], "neumann") and _zero_condition(conditions["right"], "neumann"):
            kind = "cos"
        else:
            return None
        (a, b), = domain
        return _EvolutionSeries(_Series(kind, a, b, precision), k, initial, order, precision)
    if not time and dims == 2 and not periodic_dims:
        kx, ky = keys.get((2, 0)), keys.get((0, 2))
        if kx is None or ky is None or len(keys) != 2:
            return None
        terms = _terms(tree, {})
        if len(terms) != 2:
            return None
        coefs = {}
        for c, f in terms.values():
            if len(f) != 1:
                return None
            (b_, p), = f.values()
            if b_.op != "x" or p != 1:
                return None
            coefs[b_.args[0]] = c[0] / c[1]
        if set(coefs) != {kx, ky} or coefs[kx] != coefs[ky]:
            return None
        if any(conditions[s] is None or conditions[s].kind != "dirichlet"
               for s in ("left", "right", "bottom", "top")):
            return None
        return _LaplaceSeries(domain, conditions, precision)
    return None


class _EvolutionSeries:
    """Heat (order 1) or wave (order 2) equation as a Fourier series."""

    def __init__(self, series, k, initial, order, precision):
        self.s, self.k, self.initial, self.order = series, k, initial, order
        self.precision = precision

    def time_part(self, mode, t):
        """(factor for the u coefficient, factor for the u_t coefficient)."""
        lam = self.s.frequency(mode[0]) ** 2
        if self.order == 1:
            return exp(-self.k * lam * t), Num(0)
        w = sqrt(self.k * lam)
        if not w:
            return Num(1), t
        return cos(w * t), sin(w * t) / w

    def value(self, t, x):
        if not t and self.order >= 1:
            f = self.initial[0]
            return Num(f(x) if callable(f) else f)
        total, quiet, scale = Num(0), 0, Num(0)
        tiny = Num(10) ** -(self.precision + 3)
        for count, mode in enumerate(self.s.modes()):
            a_, b_ = self.time_part(mode, t)
            term = self.s.coefficient(self.initial[0], mode, 0) * a_
            if self.order == 2 and b_:
                term += self.s.coefficient(self.initial[1], mode, 1) * b_
            term *= self.s.basis(mode, x)
            total += term
            scale = max(scale, abs(term), abs(total))
            # stop once the terms are tiny and the time factors say they'll stay tiny
            if abs(term) <= tiny * max(scale, Num(1)):
                quiet += 1
            else:
                quiet = 0
            if quiet >= 8 and (self.order == 1 and abs(a_) <= tiny or quiet >= 12):
                return total
            if count > 400:
                raise ArithmeticError("the Fourier series converges too slowly here "
                                      "(the initial values may not be smooth, or may not "
                                      "match the boundary conditions)")

    def formula(self, names):
        """The series written out, when it ends after a few terms."""
        t, x = Expr("x", 0), Expr("x", 1)
        terms, zeros = [], 0
        for count, mode in enumerate(self.s.modes()):
            c0 = self.s.coefficient(self.initial[0], mode, 0)
            c1 = self.s.coefficient(self.initial[1], mode, 1) if self.order == 2 else Num(0)
            if abs(c0) + abs(c1) <= Num(10) ** -(self.precision + 2):
                zeros += 1
                if zeros >= 12:
                    break
                continue
            zeros = 0
            terms.append((mode, c0, c1))
            if count > 40:
                return None
        n_term = []
        L, a = self.s.L, self.s.a
        exact = Num.precision - 5            # domain and k are exact inputs
        p, show = self.precision + 3, self.precision

        def nice(v):
            return _nice(v, p, show)
        for (n, kind), c0, c1 in terms:
            w_val = self.s.frequency(n)
            ratio = _fraction_near(w_val / Num.pi(), exact)
            if ratio is not None:            # a rational multiple of pi
                w = _s_mul(_s_div(_K(ratio[0]), _K(ratio[1])), Expr("pi"))
            else:
                w = _nice(w_val, exact)
            space = _call(kind, _s_mul(w, _s_sub(x, _nice(a, exact)))) if n else _K(1)
            lam = _s_pow(w, _K(2))
            if self.order == 1:
                timef = _call("exp", _s_neg(_s_mul(_s_mul(_nice(self.k, exact), lam), t))) if n else _K(1)
                piece = _s_mul(nice(c0), timef)
            else:
                omega = _s_mul(_call("sqrt", _nice(self.k, exact)), w)
                if n:
                    piece = _s_add(_s_mul(nice(c0), _call("cos", _s_mul(omega, t))),
                                   _s_div(_s_mul(nice(c1), _call("sin", _s_mul(omega, t))), omega))
                else:
                    piece = _s_add(nice(c0), _s_mul(nice(c1), t))
            n_term.append(_s_mul(piece, space))
        total = _K(0)
        for p in n_term:
            total = _s_add(total, p)
        return _Formula(_simplify(total), names)


class _LaplaceSeries:
    """Laplace's equation on a rectangle, one sine series per side."""

    def __init__(self, domain, conditions, precision):
        (self.a, self.b), (self.c, self.d) = domain
        self.conditions, self.precision = conditions, precision
        self.x_series = _Series("sin", self.a, self.b, precision)
        self.y_series = _Series("sin", self.c, self.d, precision)

    def _g(self, side):
        g = self.conditions[side].g
        if callable(g):
            if side in ("bottom", "top"):
                y = self.c if side == "bottom" else self.d
                return lambda x: g(x, y)
            x = self.a if side == "left" else self.b
            return lambda y: g(x, y)
        return Num(g)

    @staticmethod
    def _ratio(alpha, beta):
        """sinh(alpha)/sinh(beta) for 0 <= alpha <= beta, without overflow."""
        if not alpha:
            return Num(0)
        return exp(alpha - beta) * (1 - exp(-2 * alpha)) / (1 - exp(-2 * beta))

    def value(self, x, y):
        a, b, c, d = self.a, self.b, self.c, self.d
        for side, test in (("left", x == a), ("right", x == b), ("bottom", y == c), ("top", y == d)):
            if test:
                g = self._g(side)
                return Num(g(y if side in ("left", "right") else x) if callable(g) else g)
        Lx, Ly = b - a, d - c
        total = Num(0)
        tiny = Num(10) ** -(self.precision + 3)
        for side in ("bottom", "top", "left", "right"):
            g = self._g(side)
            if not callable(g) and not g:
                continue
            series = self.x_series if side in ("bottom", "top") else self.y_series
            quiet, scale = 0, Num(0)
            for n in range(1, 2000):
                mode = (n, "sin")
                coef = series.coefficient(g, mode, side)
                w = Num.pi() * n
                if side == "bottom":
                    prof = self._ratio(w * (d - y) / Lx, w * Ly / Lx)
                    term = coef * prof * series.basis(mode, x)
                elif side == "top":
                    prof = self._ratio(w * (y - c) / Lx, w * Ly / Lx)
                    term = coef * prof * series.basis(mode, x)
                elif side == "left":
                    prof = self._ratio(w * (b - x) / Ly, w * Lx / Ly)
                    term = coef * prof * series.basis(mode, y)
                else:
                    prof = self._ratio(w * (x - a) / Ly, w * Lx / Ly)
                    term = coef * prof * series.basis(mode, y)
                total += term
                scale = max(scale, abs(term))
                if prof <= tiny * Num("1e-3") and abs(term) <= tiny * max(scale, Num(1)):
                    quiet += 1
                    if quiet >= 3:
                        break
                if n > 300:
                    raise ArithmeticError("this point is too close to the edge for the "
                                          "series to converge quickly")
        return total


def _series_solution(series, names, time, precision, label):
    from .pde import PDESolution
    def value(args):
        saved = Num.precision
        Num.precision = precision + 15
        try:
            if any(isinstance(v, _Dual) for v in args):
                raise TypeError("use the numeric solver for derivatives of this solution")
            nums = [Num(v) for v in args]
            if time:
                if nums[0] < 0:
                    raise ValueError("t must be at least the start time")
                v = series.value(*nums)
            else:
                v = series.value(*nums)
        finally:
            Num.precision = saved
        return _round_to(v, abs(v) + Num(10) ** -(precision + 3), precision)
    solution = PDESolution(value, names, time, precision, label)
    return solution
