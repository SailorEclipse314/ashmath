"""Volterra equations, where the integral goes from the start to s, and Abel's equation."""

from ..calculus.quadrature import gauss_rule
from ..calculus.roots import polyroots
from ..core.expressions import _arity, _call, _diff, _evaluate, _Formula, _is_c, _K, _put, _simplify, _trace, Expr
from ..core.functions import sqrt
from ..core.num import Num
from ..core.polynomial import _Q
from ..core.precision import _round_to
from ..differential_equations.chebyshev import _barycentric
from .fredholm import _right_side, IntegralEquationSolution
from .kernels import _checked_kernel, _known, _of_difference, _tree_of

__all__ = ["solve_abel", "solve_volterra"]

_X, _HALF = Expr("x", 0), _Q(1, 2)


# ---------------------------------------------------------------------------
# With Laplace transforms: fractions of polynomials in q = sqrt(s)
# ---------------------------------------------------------------------------

def _times(a, b):
    out = [Num(0)] * (len(a) + len(b) - 1)
    for i, v in enumerate(a):
        for j, w in enumerate(b):
            out[i + j] += v * w
    return out


def _plus(a, b, c=1):
    size = max(len(a), len(b))
    out = [(a[k] if k < len(a) else 0) + c * (b[k] if k < len(b) else 0) for k in range(size)]
    return [Num(v) for v in out]


def _quotient(t):
    """The formula in s as (top, bottom), two lists of coefficients of powers of q = sqrt(s). None if it's something else."""
    if t.op == "x":
        return [Num(0), Num(0), Num(1)], [Num(1)]
    if t.op == "f" and t.args[0] == "sqrt":
        if t.args[1].op == "x":
            return [Num(0), Num(1)], [Num(1)]
        inside = _quotient(t.args[1])                     # like sqrt(3*s)
        if inside is None or any(sum(map(bool, p)) != 1 for p in inside):
            return _constant(t)
        out = []
        for p in inside:
            k = max(j for j, v in enumerate(p) if v)
            if k % 2:
                return None
            out.append([Num(0)] * (k // 2) + [sqrt(p[k])])
        return tuple(out)
    if t.op in ("neg", "+", "-", "*", "/"):
        parts = [_quotient(a) for a in t.args]
        if None in parts:
            return None
        a, b = parts[0]
        if t.op == "neg":
            return [-v for v in a], b
        c, d = parts[1]
        if t.op == "*":
            return _times(a, c), _times(b, d)
        if t.op == "/":
            return _times(a, d), _times(b, c)
        return _plus(_times(a, d), _times(c, b), 1 if t.op == "+" else -1), _times(b, d)
    if t.op == "**" and _is_c(t.args[1]):
        n, base = t.args[1].args[0], _quotient(t.args[0])
        if base is not None and n.is_real() and (2 * n).is_integer() and abs(n) <= 20:
            if not n.is_integer():
                base = _quotient(_call("sqrt", t.args[0]))
                n = 2 * n
            if base is not None:
                top, bottom = [Num(1)], [Num(1)]
                for _ in range(abs(int(n))):
                    top, bottom = _times(top, base[0]), _times(bottom, base[1])
                return (top, bottom) if n > 0 else (bottom, top)
    return _constant(t)


def _constant(t):
    from ..distribution_theory.smoothness import _variables
    if _variables(t):
        return None
    try:
        return [Num(_evaluate(t, [], {}))], [Num(1)]
    except (ArithmeticError, ValueError, TypeError):
        return None


def _short_form(p):
    """The polynomial without what is only rounding."""
    size = max(map(abs, p))
    p = [v if abs(v) > size * Num("1e-42") else Num(0) for v in p]
    while len(p) > 1 and not p[-1]:
        p.pop()
    return p


def _lowest_terms(a, b):
    """The fraction without the factors that both have."""
    a, b = _short_form(a), _short_form(b)
    if len(b) == 1 or len(a) == 1 and not a[0]:
        return a, b
    k = 0
    while not a[k] and not b[k]:
        k += 1
    a, b = a[k:], b[k:]

    def rest(u, v):
        u = list(u)
        while len(u) >= len(v):
            c = u[-1] / v[-1]
            for j in range(len(v)):
                u[len(u) - len(v) + j] -= c * v[j]
            u.pop()
        return u or [Num(0)]

    def divided(u, v):
        u, out = list(u), []
        while len(u) >= len(v):
            c = u[-1] / v[-1]
            out.append(c)
            for j in range(len(v)):
                u[len(u) - len(v) + j] -= c * v[j]
            u.pop()
        return out[::-1]
    u, v = (a, b) if len(a) >= len(b) else (b, a)
    while True:
        r, big = rest(u, v), max(map(abs, u))
        while r and abs(r[-1]) <= big * Num("1e-30"):
            r.pop()
        if not r:
            break
        u, v = v, [c / r[-1] for c in r]
    return (_short_form(divided(a, v)), _short_form(divided(b, v))) if len(v) > 1 else (a, b)


def _turned_back(a, b):
    """The function of variable 0 whose Laplace transform is a/b, polynomials in q = sqrt(s). None if there is no formula for it here."""
    a, b = _lowest_terms(a, b)
    if not any(a):
        return _K(0)
    if len(a) >= len(b):
        return None
    a, b = [v / b[-1] for v in a], [v / b[-1] for v in b]
    if not any(a[1::2]) and not any(b[1::2]):
        from ..transforms.integral_transforms import inverse_laplace_transform

        def polynomial(p):
            out = _K(0)
            for k, v in enumerate(p[::2]):
                if v:
                    if not v.is_real():
                        return None
                    out = out + _known(v) * _X**k
            return out
        top, bottom = polynomial(a), polynomial(b)
        if top is None or bottom is None:
            return None
        return getattr(inverse_laplace_transform(_Formula(_simplify(top / bottom), ["s"])), "tree", None)
    # b = q**k * (different factors q - r), and 1/(q - r) belongs to 1/sqrt(pi*t) + r*exp(r**2*t)*erfc(-r*sqrt(t))
    k = next(j for j, v in enumerate(b) if v)
    below = b[k:]
    roots = polyroots(below[::-1]) if len(below) > 1 else []
    if any(not r.is_real() for r in roots) or any(abs(r - s) < Num("1e-15") for i, r in enumerate(roots) for s in roots[:i]):
        return None

    def value(p, x):
        out = Num(0)
        for c in reversed(p):
            out = out * x + c
        return out
    root, out, first = _call("sqrt", _X), _K(0), Num(0)
    series, left = [], [Num(0)] * k                      # a/below as a power series gives the powers of 1/q
    for j in range(k):
        c = (a[j] if j < len(a) else Num(0)) - sum((below[i] * series[j - i] for i in range(1, min(j, len(below) - 1) + 1)), Num(0))
        series.append(c / below[0])
        left[k - j - 1] = series[-1]                      # belongs to q**-(k - j)
    slope = [j * v for j, v in enumerate(b)][1:]
    for r in roots:
        c = value(a, r) / value(slope, r)
        first += c
        out = out + _known(c * r) * _call("exp", _known(r * r) * _X) * _call("erfc", _known(-r) * root)
    from ..special.gamma_family import gamma
    for j, c in enumerate(left, 1):
        if j == 1:
            c, first = c + first, Num(0)
        if abs(c) > Num("1e-38"):
            c = c / gamma(Num(j) / 2) * (sqrt(Num.pi()) if j % 2 else 1)
            power = _X**(j // 2 - 1) if j % 2 == 0 else _X**((j - 1) // 2) / root
            out = out + _known(c) * (power / _call("sqrt", Expr("pi")) if j % 2 else power)
    if abs(first) > Num("1e-38"):
        out = out + _known(first) / (_call("sqrt", Expr("pi")) * root)
    return _simplify(out)


def _transformed(tree):
    """The Laplace transform of a formula as (top, bottom)."""
    from ..transforms.integral_transforms import laplace_transform
    try:
        F = laplace_transform(_Formula(tree, ["t"]))
    except (ArithmeticError, ValueError):
        return None
    t = getattr(F, "tree", None)
    return None if t is None else _quotient(t)


def _resolvent_of(k, z):
    """The resolvent kernel of k(s - t) as a formula, or None."""
    K = _transformed(k)
    if K is None:
        return None
    a, b = K
    return _turned_back(a, _plus(b, a, -z))


def _power_of(k, n):
    """k used n times, as a formula, or None."""
    K = _transformed(k)
    if K is None:
        return None
    a, b = [Num(1)], [Num(1)]
    for _ in range(n):
        a, b = _times(a, K[0]), _times(b, K[1])
    return _turned_back(a, b)


# ---------------------------------------------------------------------------
# With numbers: one step after the other
# ---------------------------------------------------------------------------

_POINTS, _INSIDE = 18, 24


class _Steps:
    """f = g + z*(integral), solved from the start on. More steps are made when they are needed."""

    def __init__(self, kernel, g, z, start, end):
        self.kernel, self.g, self.z, self.end = kernel, g, z, end
        self.linear = _arity(kernel) == 2
        x, w = gauss_rule("legendre", _POINTS)
        self.u = [(-1) ** j * sqrt((1 - x[j] ** 2) * w[j]) for j in range(_POINTS)]
        self.x, (self.t, self.w) = x, gauss_rule("legendre", _INSIDE)
        self.shares = [self._share((1 + s) / 2) for s in x]       # for the integral from -1 to s of the interpolating polynomial
        self.whole, self.checks = self._share(Num(1)), [(c, self._share(c)) for c in (Num("0.13"), Num("0.62"), Num("0.991"))]
        self.begin, self.done, self.reach, self.size = start, [], start, Num(1) if end is None else end - start

    def _share(self, part):
        """The points of a rule on the first part of a step, and the interpolation to them."""
        out = []
        for t, w in zip(self.t, self.w):
            t = -1 + part * (1 + t)
            near = [u / (t - x) if t != x else None for u, x in zip(self.u, self.x)]
            total = None if None in near else sum(near)
            out.append((t, part * w, [Num(int(v is None)) for v in near] if total is None else [v / total for v in near]))
        return out

    def _k(self, s, t, f):
        return Num(self.kernel(s, t)) * f if self.linear else Num(self.kernel(s, t, f))

    def _before(self, s):
        """g and the integral over the steps that are done."""
        total = Num(0)
        for _, _, _, rule in self.done:
            total += sum((w * self._k(s, t, f) for t, w, f in rule), Num(0))
        return self.g(s) + self.z * total

    def _step(self):
        low, h = self.reach, self.size
        if self.end is not None:
            h = min(h, self.end - low)
        first = h
        while True:
            values = self._tried(low, h)
            if values is not None:
                break
            h = h / 2
            if h > Num("1e-5") * max(first, low - self.begin):
                continue
            raise ArithmeticError(f"this gets stuck at s = {float(low):.6g}. The solution may blow up there, or the kernel isn't smooth for t below s")
        rule = [(low + h * (1 + t) / 2, h * w / 2, sum((p * v for p, v in zip(near, values)), Num(0))) for t, w, near in self.whole]
        self.done.append((low, low + h, values, rule))
        self.reach, self.size = low + h, 2 * h if h == first else h

    def _tried(self, low, h):
        """The values at the points of one step, or None if it's too long."""
        try:
            def places(share):
                return [(low + h * (1 + t) / 2, self.z * h * w / 2, near) for t, w, near in share]
            x = [low + h * (1 + c) / 2 for c in self.x]
            rules = [places(s) for s in self.shares]
            right = [self._before(s) for s in x]
            if self.linear:
                rules = [[(t, w * Num(self.kernel(s, t)), near) for t, w, near in rule] for s, rule in zip(x, rules)]
                rows = [[sum((w * near[j] for _, w, near in rule), Num(0)) for j in range(_POINTS)] for rule in rules]
            values, old = right, None
            for _ in range(60):
                if self.linear:
                    new = [r + sum((a * v for a, v in zip(row, values)), Num(0)) for r, row in zip(right, rows)]
                else:
                    new = [r + sum((w * self._k(s, t, sum((p * v for p, v in zip(near, values)), Num(0))) for t, w, near in rule), Num(0))
                           for s, r, rule in zip(x, right, rules)]
                gap, size = max(abs(a - b) for a, b in zip(new, values)), max(1, *map(abs, new))
                values = new
                if gap <= size * Num("1e-22"):
                    break
                if old is not None and gap > old / 2 or size > Num("1e40"):
                    return None
                old = gap
            else:
                return None
            for c, share in self.checks:                 # does the equation hold in between too?
                s = low + h * c
                inside = sum((w * self._k(s, t, sum((p * v for p, v in zip(near, values)), Num(0))) for t, w, near in places(share)), Num(0))
                if abs(self._before(s) + inside - _barycentric(x, self.u, values, s)) > size * Num("1e-17"):
                    return None
            return values
        except (ZeroDivisionError, OverflowError):
            return None

    def __call__(self, s):
        s = Num(s)
        while self.reach < s:
            if len(self.done) > 400:
                raise ArithmeticError("this takes too many steps")
            old = Num.precision
            Num.precision = 32
            try:
                self._step()
            finally:
                Num.precision = old
        if not self.done:
            return self.g(s)
        for low, high, values, _ in self.done:
            if s <= high:
                x = [low + (high - low) * (1 + c) / 2 for c in self.x]
                return _barycentric(x, self.u, values, s)


def solve_volterra(kernel, g, z=1, start=0, end=None, kind=2):
    """Solve an integral equation whose integral goes up to s: f(s) = g(s) + z * (integral of kernel(s, t)*f(t) from start to s).

    Parameters
    ----------
    kernel : function of s and t
        What f is multiplied with. A function of three numbers, ``kernel(s, t, f)``, makes an equation that isn't linear.
    g : function or number
        The part without the integral.
    z : number, optional
        What the integral is multiplied with.
    start : number, optional
        Where the integral starts.
    end : number, optional
        How far the solution is wanted. If you leave it out, it goes as far as you ask for.
    kind : {2, 1}, optional
        1 for an equation of the first kind, g(s) = z * (integral of kernel(s, t)*f(t) from start to s).

    Returns
    -------
    IntegralEquationSolution
        f, which you can call. It has a formula if the kernel depends only on s - t and its Laplace transform and that of g are simple enough.

    Raises
    ------
    ArithmeticError
        If the solution blows up on the way, or the numbers don't settle down.
    ValueError
        If an argument can't be used, or no function solves an equation of the first kind.

    See Also
    --------
    solve_abel : For the kernel 1/(s - t)**alpha.
    solve_fredholm : For fixed limits.
    resolvent_kernel : Solves the equation for all g at once.
    solve_ode : Differential equations. A Volterra equation is one that remembers all of the past.
    solve_ide : Equations that also have a derivative of f.

    Notes
    -----
    An equation of the second kind always has exactly one solution. If the kernel depends only on s - t, the integral is a convolution, so the Laplace
    transform turns the equation into F = G/(1 - z*K). Otherwise the solution is worked out step by step, with about 15 digits.

    One of the first kind is differentiated until it is of the second kind. For that g(start) must be 0, and both functions need formulas.

    Examples
    --------
    >>> solve_volterra(lambda s, t: s - t, 1)
    <solution f(s) = (exp(-s) + exp(s))/2>
    >>> solve_volterra(lambda s, t: 1/sqrt(s - t), 1, z=-1)
    <solution f(s) = exp(pi()*s)*erfc(sqrt(pi())*sqrt(s))>
    >>> solve_volterra(lambda s, t: cos(s - t), sin, kind=1)
    <solution f(s) = 1>

    Without a formula, and an equation that isn't linear, f' = 1 + f**2:

    >>> f = solve_volterra(lambda s, t: exp(s*t), 1)
    >>> f(1), f.residual(1)
    (Num('5.14686990635748'), Num('0'))
    >>> f = solve_volterra(lambda s, t, f: 1 + f**2, 0)
    >>> round(f(1) - tan(1), 13)
    Num('0')
    """
    kernel, right, z, start = _checked_kernel(kernel, 3), _right_side(g), Num(z), Num(start)
    if kind not in (1, 2):
        raise ValueError("kind must be 1 or 2")
    end = None if end is None else Num(end)
    if not start.is_real() or end is not None and not start < end:
        raise ValueError("start must be a number below end")
    if kind == 1 and not z:
        raise ValueError("z must not be 0 in an equation of the first kind")
    equation = (kernel, right, z, (start, end), kind, True)
    if _arity(kernel) == 3:
        if kind == 1:
            raise ValueError("equations of the first kind must be linear here")
        return IntegralEquationSolution(equation, direct=_Steps(kernel, right, z, start, end))
    tree, own = _trace(kernel)[0], _tree_of(g)
    k = _of_difference(tree)
    f = None if k is None or own is None else _with_transforms(k, own, z, start, kind)
    if f is not None:
        out = IntegralEquationSolution(equation, f)
        if _fits(out, start, 1 if end is None else end - start):
            return out
    if kind == 1:
        kernel, right, z = _differentiated(tree, own, z, start)
    return IntegralEquationSolution(equation, direct=_Steps(kernel, right, z, start, end))


def _fits(f, start, size):
    try:
        return all(abs(f.residual(start + size * Num(p))) < Num("1e-9") for p in ("0.37", "0.83"))
    except (ArithmeticError, ValueError):
        return False


def _with_transforms(k, own, z, start, kind):
    K = _transformed(k)
    G = K and _transformed(_simplify(_put(own, [_X + start], {})) if start else own)
    if not G:
        return None
    (a, b), (c, d) = K, G
    if kind == 1:
        f = _turned_back(_times(c, b), _times(d, [z * v for v in a]))
    else:
        f = _turned_back(_times(c, b), _times(d, _plus(b, a, -z)))
    return None if f is None else _simplify(_put(f, [_X - start], {})) if start else f


def _differentiated(tree, own, z, start):
    """An equation of the first kind as (kernel, g, z) of one of the second kind."""
    if tree is None or own is None:
        raise ValueError("an equation of the first kind needs formulas for g and the kernel, because it is differentiated")
    s = Expr("x", 0)
    for _ in range(5):
        at = _Formula(own, ["s"])
        if abs(Num(at(start))) > Num("1e-40"):
            raise ValueError("no function solves this, because the integral is 0 at the start and g (or what it becomes) isn't")
        edge = _simplify(_put(tree, [s, s], {}))
        own, slope = _simplify(_diff(own, {})), _simplify(_diff(tree, {}))
        if not _is_c(edge, 0):
            break
        tree = slope
    else:
        raise ValueError("the kernel is too flat at s = t to solve this")
    g, below = _Formula(_simplify(own / (edge * z)), ["s"]), _Formula(edge, ["s"])
    if not Num(below(start)):
        raise ValueError("the kernel must not be 0 at s = t = start, unless it's 0 everywhere on s = t")
    return _Formula(_simplify(slope / edge), ["s", "t"]), lambda v: Num(g(v)), Num(-1)


def solve_abel(g, alpha=0.5, start=0):
    """Solve Abel's equation: the integral of f(t)/(s - t)**alpha from start to s is g(s).

    Parameters
    ----------
    g : function
        The right side, as a formula.
    alpha : number, optional
        The power, between 0 and 1.
    start : number, optional
        Where the integral starts.

    Returns
    -------
    IntegralEquationSolution
        f, which you can call. It has a formula if the fractional derivative of g has one.

    Raises
    ------
    ValueError
        If alpha isn't between 0 and 1.

    See Also
    --------
    solve_volterra : For other kernels.
    fractional_derivative : f is the derivative of g of the order 1 - alpha, divided by gamma(1 - alpha).

    Notes
    -----
    Abel looked for the curve on which a ball takes a given time to roll down from any height. With alpha = 1/2 the equation also gives the density of a round
    cloud from its shadow.

    Examples
    --------
    >>> solve_abel(lambda s: s)
    <solution f(s) = 2*sqrt(s)/pi()>
    >>> f = solve_abel(sin, alpha=0.3)
    >>> abs(f.residual(2)) < 1e-10
    True
    """
    right, alpha, start = _right_side(g), Num(alpha), Num(start)
    if not alpha.is_real() or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    from ..calculus.fractional import fractional_derivative
    from ..special.gamma_family import gamma
    own = _tree_of(g)
    if own is None:
        raise ValueError("g must be a formula")
    moved = _Formula(_simplify(_put(own, [_X + start], {})) if start else own, ["s"])
    f, size = fractional_derivative(moved, 1 - alpha), gamma(1 - alpha)
    if alpha == Num("0.5"):
        share = 1 / _call("sqrt", Expr("pi"))
    else:
        share = _K(_round_to(1 / size, Num(1), 40))
    equation = (lambda s, t: 1 / (s - t) ** alpha, right, Num(1), (start, None), 1, True)
    tree = getattr(f, "tree", None)
    if tree is not None:
        return IntegralEquationSolution(equation, _simplify(_put(tree, [_X - start] if start else [_X], {}) * share))
    return IntegralEquationSolution(equation, direct=lambda s: Num(f(s - start)) / size)
