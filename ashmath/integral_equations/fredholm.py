"""Fredholm equations, where the integral goes over a fixed interval."""

from ..calculus.quadrature import gauss_rule
from ..core.expressions import _arity, _Formula, _K, _simplify, _trace
from ..core.functions import sqrt
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector
from ..differential_equations.chebyshev import _barycentric
from ..measure_theory.integrating import _infinite, _integrate
from .kernels import _checked_kernel, _in_parts, _inner, _matrix, _nicely, _reduced, _tree_of, _two_ends

__all__ = ["solve_fredholm", "IntegralEquationSolution"]


class IntegralEquationSolution:
    """The solution of an integral equation, as solve_fredholm, solve_volterra and solve_abel give it.

    See Also
    --------
    solve_fredholm, solve_volterra, solve_abel : How to get one.

    Notes
    -----
    ``f(s)`` is the value at s. ``f.formula`` is the formula as a function, or None if there is none, and ``f.free`` holds the solutions of the equation
    without its right side: any multiple of them can be added to f. Nearly always that list is empty.

    Examples
    --------
    >>> f = solve_fredholm(lambda s, t: s*t, lambda s: s)
    >>> f
    <solution f(s) = 1.5*s>
    >>> f(2), f.formula(2)
    (Num('3'), Num('3'))
    """

    def __init__(self, equation, tree=None, direct=None, free=(), digits=15):
        self._equation, self._direct, self._digits = equation, direct, digits
        self.formula = None if tree is None else _Formula(tree, ["s"])
        self.free = [_Formula(t, ["s"]) for t in free]
        self._names = ["s"]

    def __repr__(self):
        from ..distribution_theory.distributions import _plain
        if self.formula is None:
            return "<solution of an integral equation, which can be called with a number>"
        more = "".join(f" + c{k if len(self.free) > 1 else ''}*({_plain(f.text)})" for k, f in enumerate(self.free, 1))
        return f"<solution f(s) = {_plain(self.formula.text)}{more}{' for any c' if more else ''}>"

    def __call__(self, s):
        s = Num(s)
        self._check(s)
        v = Num(self.formula(s)) if self.formula is not None else self._direct(s)
        return _round_to(v, max(abs(v), Num("1e-300")), self._digits)

    def _check(self, s):
        low, high = self._equation[3]
        if self._equation[5]:                             # a Volterra equation says nothing about what is before its start
            wrong = s < low or high is not None and s > high
        else:
            wrong = self.formula is None and not low <= s <= high
        if not s.is_real() or wrong:
            raise ValueError("s must be in the interval of the equation")

    def residual(self, s):
        """What is left at s if f is put into the equation: g(s) + z*(the integral) - f(s), or g(s) - z*(the integral) for one of the first kind. It is
        about 0 if f is right, and it's worked out with a new integral."""
        kernel, g, z, (low, high), kind, volterra = self._equation
        s = Num(s)
        value = self.formula if self.formula is not None else self._direct

        def inside(t):
            f = Num(value(t))
            return Num(kernel(s, t, f)) if _arity(kernel) == 3 else Num(kernel(s, t)) * f
        end = s if volterra else high
        if volterra and s == low:
            part = Num(0)
        elif self.formula is not None:
            part = z * _integrate(inside, _whole(low, end), [s])
        else:
            x, w = gauss_rule("legendre", 40)
            cuts = sorted({low, s, end})
            part = z * sum(((b - a) / 2 * v * inside((a + b) / 2 + (b - a) / 2 * c) for a, b in zip(cuts, cuts[1:]) for c, v in zip(x, w)), Num(0))
        rest = g(s) - part if kind == 1 else g(s) + part - Num(value(s))
        size = max(abs(g(s)), abs(part), Num(1))
        return _round_to(rest, size, 13)


def _whole(low, high):
    from ..measure_theory.integrating import _as_set
    return _as_set((low, high))


def _right_side(g):
    if isinstance(g, (int, float, Num)):
        c = Num(g)
        return lambda s: c
    if not _is_function(g):
        raise TypeError("g must be a function or a number")
    return lambda s: Num(g(s))


def solve_fredholm(kernel, g, z=1, on="[0, 1]", kind=2, start=None, noise=1e-10):
    """Solve an integral equation with fixed limits: f(s) = g(s) + z * (integral of kernel(s, t)*f(t) dt).

    Parameters
    ----------
    kernel : function of s and t
        What f is multiplied with. A function of three numbers, ``kernel(s, t, f)``, makes an equation that isn't linear.
    g : function or number
        The part without the integral.
    z : number, optional
        What the integral is multiplied with.
    on : str or pair, optional
        The interval.
    kind : {2, 1}, optional
        1 for an equation of the first kind, g(s) = z * (integral of kernel(s, t)*f(t) dt).
    start : function, optional
        Where to begin to look, if the equation isn't linear. Such an equation can have several solutions. It's g if you leave it out.
    noise : number, optional
        How exactly to fit g in an equation of the first kind, compared to the size of g.

    Returns
    -------
    IntegralEquationSolution
        f, which you can call. It has a formula if the kernel is a sum of functions of s times functions of t.

    Raises
    ------
    ZeroDivisionError
        If 1/z is an eigenvalue of the kernel, and the equation has no solution for this g.
    ArithmeticError
        If the numbers don't settle down.
    ValueError
        If an argument can't be used, or no f fits in an equation of the first kind.

    See Also
    --------
    solve_volterra : For integrals that go up to s.
    resolvent_kernel : Solves the equation for all g at once.
    IntegralOperator : Its eigenvalues, and more about the operator.

    Notes
    -----
    For a sum of products a(s)*b(t) the solution is g(s) and a sum of the a(s), and the numbers in front come from a small system of linear equations. If 1/z
    is an eigenvalue, there are either no solutions or a whole family (the Fredholm alternative), and then ``f.free`` says what can be added.
    For other kernels the integral becomes a sum over the points of a Gauss rule (Nystrom's method), and Newton's method does the rest if the equation isn't
    linear.

    Equations of the first kind are hard: a tiny change of g can change f a lot. So this looks for the smoothest f that fits g up to ``noise``
    (Tikhonov's method). With measured numbers in g, set it to the size of their errors.

    Examples
    --------
    >>> solve_fredholm(lambda s, t: s*t, exp)
    <solution f(s) = 1.5*s + exp(s)>
    >>> solve_fredholm(lambda s, t: cos(s - t), sin, z=1/pi(), on=(0, pi()))
    <solution f(s) = 2*sin(s)>

    A kernel without such a sum, and an equation that isn't linear:

    >>> f = solve_fredholm(lambda s, t: exp(-abs(s - t)), 1, z=0.5)
    >>> round(f(0.5), 10), abs(f.residual(0.3)) < 1e-12
    (Num('1.625'), True)
    >>> f = solve_fredholm(lambda s, t, f: s*t*f**2, lambda s: 3*s/4)
    >>> round(f(0.5), 12)                            # f(s) = s
    Num('0.5')

    If 1/z is an eigenvalue, there is no solution or there are many:

    >>> solve_fredholm(lambda s, t: 1, lambda s: s - 0.5)
    <solution f(s) = s - 1/2 + c*(1) for any c>
    """
    kernel, right, z = _checked_kernel(kernel, 3), _right_side(g), Num(z)
    low, high = _two_ends(on)
    if kind not in (1, 2):
        raise ValueError("kind must be 1 or 2")
    equation = (kernel, right, z, (low, high), kind, False)
    if _arity(kernel) == 3:
        if kind == 1:
            raise ValueError("equations of the first kind must be linear here")
        return _not_linear(equation, right if start is None else _right_side(start))
    if kind == 1:
        return _first_kind(equation, Num(noise))
    parts, own = _in_parts(_trace(kernel)[0]), _tree_of(g)
    if parts is not None:
        out = _from_parts(equation, parts, own)
        if out is not None:
            return out
    if _infinite(low) or _infinite(high):
        raise ValueError("on an infinite interval the kernel must be a sum of functions of s times functions of t")
    from ..operator_theory.integral_operators import IntegralOperator
    f = IntegralOperator(kernel, (low, high)).solve(right, z)
    return IntegralEquationSolution(equation, direct=f)


def _from_parts(equation, parts, own):
    """f = g + z*(sum of c_i*a_i), where c_i is the integral of b_i*f."""
    kernel, g, z, (low, high), _, _ = equation
    n = len(parts)
    M = _matrix(parts, low, high)
    if own is not None:
        r = [_inner(b, own, low, high) for _, b in parts]
    else:
        whole = _whole(low, high)
        r = [_integrate(lambda t, b=b: Num(b(t)) * g(t), whole, precision=25) for b in (_Formula(b, ["t"]) for _, b in parts)]
    c, free = _reduced([[int(i == j) - z * M[i][j] for j in range(n)] for i in range(n)], r, 1) if n else ([], [])
    if c is None:
        raise ZeroDivisionError("1/z is an eigenvalue, and for this g there is no solution")

    def added(v):
        out = _K(0)
        for number, (a, _) in zip(v, parts):
            if abs(number) > Num("1e-22") * max(1, *map(abs, v)):
                out = out + _nicely(number) * a
        return _simplify(out)
    more = added([z * v for v in c]) if n else _K(0)
    free = [t for t in map(added, free) if not (t.op == "c" and not t.args[0])]
    if own is not None:
        return IntegralEquationSolution(equation, _simplify(own + more), free=free)
    if free:
        raise ZeroDivisionError("1/z is an eigenvalue, so there is more than one solution")
    more = _Formula(more, ["s"])
    return IntegralEquationSolution(equation, direct=lambda s: g(s) + Num(more(s)))


def _first_kind(equation, noise):
    from ..operator_theory.integral_operators import IntegralOperator
    kernel, g, z, (low, high), _, _ = equation
    if not 0 < noise < 1:
        raise ValueError("noise must be between 0 and 1")
    if _infinite(low) or _infinite(high):
        raise ValueError("this needs a finite interval")
    n = 36
    x, w, A = IntegralOperator(kernel, (low, high))._section(n)
    A, b = A * z, Vector([sqrt(c) * g(s) for s, c in zip(x, w)])
    H = A.H
    square, size = A @ H, sqrt(sum((abs(v) ** 2 for v in b), Num(0)))
    if not size:
        return IntegralEquationSolution(equation, _K(0))
    top = max(abs(square[k, k]) for k in range(n)) * n

    def fit(a):
        """(what doesn't fit, r) with f = A.H*r."""
        r = solve(square + Matrix.identity(n) * a, b)
        return sqrt(sum((abs(v * a) ** 2 for v in r), Num(0))) / size, r
    power, rest = 0, None
    while power < 32:
        rest, r = fit(top * Num(10) ** -power)
        if rest <= noise:
            break
        power += 2
    else:
        raise ValueError(f"no smooth f fits g this well. The best one misses it by {float(rest):.1g} of its size, so try a larger noise")
    a, b_ = Num(power - 2), Num(power)                    # the largest one that is good enough gives the smoothest f
    for _ in range(5):
        middle = (a + b_) / 2
        rest, now = fit(top * Num(10) ** -middle)
        a, b_, r = (a, middle, now) if rest <= noise else (middle, b_, r)
    v = H @ r
    base, more = gauss_rule("legendre", n)
    u = [(-1) ** j * sqrt((1 - base[j] ** 2) * more[j]) for j in range(n)]
    values = [c / sqrt(d) for c, d in zip(v, w)]
    return IntegralEquationSolution(equation, direct=lambda s: _barycentric(x, u, values, s))



def _not_linear(equation, start):
    """Newton's method for the values of f at the Gauss points."""
    kernel, g, z, (low, high), _, _ = equation
    if _infinite(low) or _infinite(high):
        raise ValueError("this needs a finite interval")
    h, old, f = Num("1e-18"), None, start
    looks = [low + (high - low) * Num(p) for p in ("0.05", "0.33", "0.71", "0.98")]
    for n in (8, 14, 22, 34):
        base, more = gauss_rule("legendre", n)
        u = [(-1) ** j * sqrt((1 - base[j] ** 2) * more[j]) for j in range(n)]
        x = [(low + high) / 2 + (high - low) / 2 * c for c in base]
        rules = []
        for s in x:                                       # cut at s = t, where the kernel may have a corner
            rule = []
            for a, b in ((low, s), (s, high)):
                for c, v in zip(base, more):
                    t = (a + b) / 2 + (b - a) / 2 * c
                    parts = [q / (t - y) if t != y else None for q, y in zip(u, x)]
                    if None in parts:
                        row = [Num(int(p is None)) for p in parts]
                    else:
                        total = sum(parts)
                        row = [p / total for p in parts]
                    rule.append((t, (b - a) / 2 * v * z, row))
            rules.append(rule)
        right, values = [g(s) for s in x], [f(s) for s in x]
        for _ in range(40):
            rows, rest = [], []
            for i, (s, rule) in enumerate(zip(x, rules)):
                row, total = [Num(0)] * n, right[i] - values[i]
                for t, c, near in rule:
                    y = sum((p * q for p, q in zip(near, values)), Num(0))
                    step = h * max(1, abs(y))
                    up, down = Num(kernel(s, t, y + step)), Num(kernel(s, t, y - step))
                    slope = c * (up - down) / (2 * step)
                    total += c * (up + down) / 2
                    for j in range(n):
                        row[j] -= slope * near[j]
                row[i] += 1
                rows.append(row)
                rest.append(total)
            try:
                change = list(solve(Matrix(rows), Vector(rest)))
            except ZeroDivisionError:
                raise ArithmeticError("Newton's method is stuck here. Try another start") from None
            values = [v + c for v, c in zip(values, change)]
            size = max(1, *map(abs, values))
            if size > Num("1e30"):
                raise ArithmeticError("this runs away. There may be no solution, or it needs another start")
            if max(map(abs, change)) <= size * Num("1e-20"):
                break
        else:
            raise ArithmeticError("Newton's method doesn't get there. There may be no solution, or it needs another start")

        def f(s, x=x, u=u, values=values):
            return _barycentric(x, u, values, Num(s))
        new = [f(s) for s in looks]
        if old is not None and all(abs(a - b) <= size * Num("1e-14") for a, b in zip(old, new)):
            return IntegralEquationSolution(equation, direct=f, digits=13)
        old = new
    raise ArithmeticError("this doesn't settle down. Are g and the kernel smooth, except where s = t?")
