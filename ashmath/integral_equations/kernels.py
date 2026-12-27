"""Kernels of integral equations: taking them apart, iterated kernels and resolvent kernels."""

from ..calculus.integrals import integral
from ..calculus.quadrature import gauss_rule
from ..core.expressions import _arity, _call, _Formula, _is_negative, _K, _put, _simplify, _trace, Expr
from ..core.functions import sqrt
from ..core.matrix import Matrix, solve
from ..core.num import I, Num
from ..core.precision import _fraction_near, _nice, _round_to, _whole_number
from ..core.vector import _is_function, Vector
from ..differential_equations.chebyshev import _barycentric
from ..distribution_theory.distributions import _separated
from ..distribution_theory.smoothness import _variables
from ..measure_theory.integrating import _as_set, _ends, _infinite
from ..transforms.fourier_series import _written

__all__ = ["iterated_kernel", "resolvent_kernel"]

_S, _T = Expr("x", 0), Expr("x", 1)
_SURE = 25                             # digits that integrals and sums of them have for certain


def _two_ends(on):
    ends = list(_ends(_as_set(on)))
    if len(ends) != 1:
        raise ValueError("this needs one interval")
    return ends[0]


def _tree_of(f):
    """The formula of a function or number, or None."""
    if isinstance(f, (int, float, Num)):
        return _K(Num(f))
    return _trace(f)[0]


def _checked_kernel(kernel, most=2):
    if isinstance(kernel, (int, float, Num)):
        c = Num(kernel)
        return lambda s, t: c
    if not _is_function(kernel):
        raise TypeError("the kernel must be a function of s and t")
    if not 2 <= _arity(kernel) <= most:
        raise ValueError("the kernel must be a function of s and t" + (", or of s, t and f(t)" if most == 3 else ""))
    return kernel


def _nicely(v):
    """A number as part of a formula."""
    if v.is_real():
        return _written(v, _SURE)
    return _written(v.real, _SURE) + _written(v.imag, _SURE) * _K(I)


def _known(v, digits=38):
    """A number as part of a formula, also with a power of sqrt(pi) in it."""
    if v.is_real():
        for p in (0, -1, 1, -2, 2, -3, 3, 4):
            part = v / sqrt(Num.pi()) ** p
            t = _nice(part, digits)
            if t.op != "c" or _fraction_near(part, digits) is not None:
                return t * _call("sqrt", Expr("pi"))**p if p % 2 else t * Expr("pi")**(p // 2)
    return _nice(v, digits)


# ---------------------------------------------------------------------------
# Kernels that are sums of a(s)*b(t)
# ---------------------------------------------------------------------------

def _opened(t):
    """The formula with sin(s + t) and the like written as products."""
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    args = [_opened(a) if isinstance(a, Expr) else a for a in t.args]
    if t.op == "f" and args[0] in ("sin", "cos", "sinh", "cosh") and len(args) == 2 and _variables(args[1]) >= {0, 1}:
        parts = _separated(args[1], {0, 1})
        if parts and all(len(d.keys() - {None}) <= 1 for d in parts):
            u, v = _K(0), _K(0)
            for d in parts:
                whole = _K(1)
                for f in d.values():
                    whole = whole * f
                u, v = (u + whole, v) if 0 in d else (u, v + whole)
            u, v, name = _simplify(u), _simplify(v), args[0]
            odd, even = ("sin", "cos") if name in ("sin", "cos") else ("sinh", "cosh")
            sign = _is_negative(v)
            v = _simplify(-v) if sign else v
            across, other = _call(odd, u) * _call(even, v), _call(even, u) * _call(odd, v)
            if name == odd:
                return across - other if sign else across + other
            both = _call(odd, u) * _call(odd, v)
            both = -both if sign else both
            return _call(even, u) * _call(even, v) + (both if odd == "sinh" else -both)
    return _put(Expr(t.op, *args), [_S, _T], {})


def _in_parts(tree):
    """[(a(s), b(t))] with the kernel as the sum of a*b, both as formulas of variable 0. None if it isn't such a sum."""
    if tree is None:
        return None
    parts = _separated(_opened(tree), {0, 1})
    if parts is None:
        parts = _separated(_opened(_simplify(tree)), {0, 1})
    if parts is None:
        return None
    found = {}
    for d in parts:
        a, b = _simplify(d.get(0, _K(1))), _simplify(d.get(1, _K(1)) * d.get(None, _K(1)))
        if a.key in found:
            found[a.key][1] = _simplify(found[a.key][1] + b)
        else:
            found[a.key] = [a, b]
    return [(a, _put(b, [_S, _S], {})) for a, b in found.values() if not (b.op == "c" and not b.args[0])]


def _inner(f, g, low, high):
    """The integral of f*g, both formulas of variable 0."""
    whole = _simplify(f * g)
    if whole.op == "c" and not whole.args[0]:
        return Num(0)
    return Num(integral(low, high, _Formula(whole, ["t"]), precision=_SURE + 7))


def _reduced(A, b=None, least=0):
    """All solutions of A*x = b, as (one of them, [solutions of A*x = 0]). The first is None if there is none. What is tiny next to the largest number in A,
    or next to least, counts as 0."""
    n = len(A)
    rows = [list(r) + [v] for r, v in zip(A, b or [Num(0)] * n)]
    size, where, k = max(max(max(abs(v) for v in r) for r in A), Num(least)) or Num(1), [], 0
    for j in range(n):
        best = max(range(k, n), key=lambda i: abs(rows[i][j]), default=None)
        if best is None or abs(rows[best][j]) <= size * Num(10) ** (3 - _SURE):
            continue
        rows[k], rows[best] = rows[best], rows[k]
        rows[k] = [v / rows[k][j] for v in rows[k]]
        for i in range(n):
            if i != k and rows[i][j]:
                c = rows[i][j]
                rows[i] = [v - c * w for v, w in zip(rows[i], rows[k])]
        where.append(j)
        k += 1
    rest, big = max((abs(rows[i][n]) for i in range(k, n)), default=Num(0)), max((abs(v) for v in b or []), default=Num(0))
    one = None
    if rest <= max(big, Num(1)) * Num(10) ** (3 - _SURE):
        one = [Num(0)] * n
        for i, j in enumerate(where):
            one[j] = rows[i][n]
    free = []
    for j in range(n):
        if j not in where:
            v = [Num(0)] * n
            v[j] = Num(1)
            for i, m in enumerate(where):
                v[m] = -rows[i][j]
            free.append(v)
    return one, free


# ---------------------------------------------------------------------------
# Other kernels, on a grid that is cut where they may have a corner
# ---------------------------------------------------------------------------

class _Grid:
    """Gauss points on the pieces between the cuts, and the integral operator as a matrix there."""

    def __init__(self, kernel, cuts, n, volterra):
        base, more = gauss_rule("legendre", n)
        self.u = [(-1) ** j * sqrt((1 - base[j] ** 2) * more[j]) for j in range(n)]
        self.pieces = [(a, b, [(a + b) / 2 + (b - a) / 2 * c for c in base]) for a, b in zip(cuts, cuts[1:])]
        self.x = [v for _, _, x in self.pieces for v in x]
        rows = []
        for i, s in enumerate(self.x):
            row = [Num(0)] * len(self.x)
            for p, (a, b, x) in enumerate(self.pieces):
                own = i // n == p
                if volterra and a >= s:
                    continue
                for low, high in ([(a, s)] + [(s, b)] * (not volterra) if own else [(a, b)]):
                    half, middle = (high - low) / 2, (high + low) / 2
                    for c, v in zip(base, more):
                        t = middle + half * c
                        value = half * v * Num(kernel(s, t))
                        if not own:
                            row[p * n + base.index(c)] += value
                            continue
                        parts = [w / (t - y) if t != y else None for w, y in zip(self.u, x)]
                        if None in parts:
                            row[p * n + parts.index(None)] += value
                            continue
                        value = value / sum(parts)
                        for j in range(n):
                            row[p * n + j] += value * parts[j]
            rows.append(row)
        self.A, self.n = Matrix(rows), n

    def at(self, values, s):
        """The function with these values, at s."""
        for p, (a, b, x) in enumerate(self.pieces):
            if a <= s <= b:
                return _barycentric(x, self.u, values[p * self.n:(p + 1) * self.n], s)
        raise ValueError("this is outside the interval")


class _ByNumbers:
    """A kernel that is worked out with numbers: for each t it is a function of s."""

    def __init__(self, kernel, low, high, volterra, work, name, starts=True):
        if _infinite(low) or _infinite(high):
            raise ValueError("without a formula this needs a finite interval")
        self._kernel, self._ends, self._volterra, self._work, self._name = kernel, (low, high), volterra, work, name
        self._names, self._known, self._starts = ["s", "t"], {}, starts           # does R(t, t) = kernel(t, t) hold for Volterra?

    def __repr__(self):
        return f"<{self._name}, a function of s and t on [{self._ends[0]}, {self._ends[1]}]>"

    def __call__(self, s, t):
        s, t = Num(s), Num(t)
        low, high = self._ends
        if not (low <= s <= high and low <= t <= high):
            raise ValueError("s and t must be in the interval")
        if self._volterra and t >= s:
            return Num(self._kernel(s, t)) if t == s and self._starts else Num(0)
        if str(t) not in self._known:
            cuts, old = [low, t, high] if low < t < high else [low, high], None
            for n in (12, 20, 28, 40):
                grid = _Grid(self._kernel, cuts, n, self._volterra)
                right = [Num(0) if self._volterra and v < t else Num(self._kernel(v, t)) for v in grid.x]
                values = list(self._work(grid.A, Vector(right)))
                looks = [grid.at(values, a + (b - a) * Num(p)) for a, b in zip(cuts, cuts[1:]) for p in ("0.21", "0.87")]
                size = max(max(abs(v) for v in looks), Num("1e-300"))
                if old is not None and all(abs(a - b) <= size * Num("1e-14") for a, b in zip(old, looks)):
                    break
                old = looks
            else:
                raise ArithmeticError("this doesn't settle down. Is the kernel smooth, except where s = t?")
            self._known[str(t)] = grid, values, size
        grid, values, size = self._known[str(t)]
        return _round_to(grid.at(values, s), size, 13)


# ---------------------------------------------------------------------------
# The functions
# ---------------------------------------------------------------------------

def _of_difference(tree):
    """k as a formula of u with kernel(s, t) = k(s - t), or None if there is no such k."""
    if tree is None:
        return None
    k = _simplify(_put(tree, [_S, _K(0)], {}))
    places = [(Num("0.731"), Num("0.214")), (Num("1.618"), Num("1.103")), (Num("2.9"), Num("0.47"))]
    try:
        f, g = _Formula(tree, ["s", "t"]), _Formula(k, ["u"])
        pairs = [(Num(f(s, t)), Num(g(s - t))) for s, t in places]
    except (ArithmeticError, ValueError, TypeError):
        return None
    return k if all(abs(a - b) <= Num("1e-40") * max(1, abs(a)) for a, b in pairs) else None


def resolvent_kernel(kernel, z=1, on="[0, 1]", volterra=False):
    """The kernel that solves an integral equation for any right side.

    f(s) = g(s) + z * (integral of kernel(s, t)*f(t) dt) has the solution f(s) = g(s) + z * (integral of R(s, t)*g(t) dt), and R is what you get here.

    Parameters
    ----------
    kernel : function of s and t
        The kernel of the equation.
    z : number, optional
        What the integral is multiplied with.
    on : str or pair, optional
        The interval. A Volterra kernel with a formula doesn't need it.
    volterra : bool, optional
        True if the integral only goes from the start to s. Then R(s, t) is for t below s.

    Returns
    -------
    function
        R as a function of s and t. It prints as a formula if there is one.

    Raises
    ------
    ZeroDivisionError
        If 1/z is an eigenvalue of the kernel, so that the equation can't be solved for every right side.
    ValueError
        If the interval or the kernel can't be used.

    See Also
    --------
    iterated_kernel : R is the sum of z**(n - 1) times the n-th of them.
    solve_fredholm, solve_volterra : Solve an equation for one right side.
    IntegralOperator : The operator that belongs to a kernel.

    Notes
    -----
    There is a formula if the kernel is a sum of functions of s times functions of t, or for a Volterra equation if it depends only on s - t and has a simple
    Laplace transform. Otherwise R is worked out with about 13 digits. The kernel may have a corner or a jump where s = t.

    Examples
    --------
    >>> resolvent_kernel(lambda s, t: s*t)
    lambda s, t: 1.5*s*t
    >>> resolvent_kernel(lambda s, t: 1, volterra=True)
    lambda s, t: exp(s - t)
    >>> R = resolvent_kernel(lambda s, t: min(s, t))
    >>> abs(R(0.5, 0.25) - sin(0.25)*cos(0.5)/cos(1)) < 1e-12
    True
    """
    kernel, z = _checked_kernel(kernel), Num(z)
    tree = _trace(kernel)[0]
    if volterra:
        k = _of_difference(tree)
        if k is not None:
            from .volterra import _resolvent_of
            f = _resolvent_of(k, z)
            if f is not None:
                return _Formula(_simplify(_put(f, [_S - _T], {})), ["s", "t"])
        low, high = _two_ends(on)
    else:
        low, high = _two_ends(on)
        parts = _in_parts(tree)
        if parts is not None:
            return _joined(parts, _inverse(parts, z, low, high))

    def work(A, right):
        return solve(Matrix.identity(len(right)) - A * z, right)
    R = _ByNumbers(kernel, low, high, volterra, work, "resolvent kernel")
    if not volterra:
        from ..operator_theory.integral_operators import IntegralOperator
        if abs(IntegralOperator(kernel, (low, high)).determinant(z)) < Num("1e-9"):
            raise ZeroDivisionError("1/z is an eigenvalue, so there is no resolvent kernel")
    return R


def _matrix(parts, low, high):
    """The integrals of b_i*a_j."""
    return [[_inner(b, a, low, high) for a, _ in parts] for _, b in parts]


def _inverse(parts, z, low, high):
    """1/(1 - z*M) for the matrix M of the integrals."""
    M, n = _matrix(parts, low, high), len(parts)
    A = [[int(i == j) - z * M[i][j] for j in range(n)] for i in range(n)]
    if n and _reduced(A, least=1)[1]:
        raise ZeroDivisionError("1/z is an eigenvalue, so there is no resolvent kernel")
    columns = [_reduced(A, [Num(int(i == j)) for i in range(n)], 1)[0] for j in range(n)]
    return [[columns[j][i] for j in range(n)] for i in range(n)]


def _joined(parts, C):
    """The sum of C[i][j]*a_i(s)*b_j(t), as a function."""
    total = _K(0)
    for i, (a, _) in enumerate(parts):
        for j, (_, b) in enumerate(parts):
            if abs(C[i][j]) > Num(10) ** (2 - _SURE):
                total = total + _nicely(C[i][j]) * a * _put(b, [_T], {})
    return _Formula(_simplify(total), ["s", "t"])


def iterated_kernel(kernel, n, on="[0, 1]", volterra=False):
    """The kernel of an integral operator that is used n times.

    Parameters
    ----------
    kernel : function of s and t
        The kernel of the operator.
    n : int
        How many times, from 1 on.
    on : str or pair, optional
        The interval. A Volterra kernel with a formula doesn't need it.
    volterra : bool, optional
        True if the integral only goes from the start to s. Then the result is for t below s.

    Returns
    -------
    function
        A function of s and t. It prints as a formula if there is one.

    Raises
    ------
    ValueError
        If n is below 1, or the interval or the kernel can't be used.

    See Also
    --------
    resolvent_kernel : The sum of all of them.

    Notes
    -----
    The n-th one is the integral of kernel(s, u) * (the one before)(u, t) over u. The solution of an integral equation is a sum with all of them, the Neumann
    series.

    Examples
    --------
    >>> iterated_kernel(lambda s, t: s*t, 3)
    lambda s, t: s*t/9
    >>> iterated_kernel(lambda s, t: 1, 3, volterra=True)
    lambda s, t: (s - t)**2/2
    >>> round(iterated_kernel(lambda s, t: min(s, t), 2)(1, 1), 12)       # the integral of t**2
    Num('0.333333333333')
    """
    kernel, n = _checked_kernel(kernel), _whole_number(n, "n")
    if n < 1:
        raise ValueError("n must be at least 1")
    tree = _trace(kernel)[0]
    if volterra:
        k = _of_difference(tree)
        if k is not None:
            from .volterra import _power_of
            f = _power_of(k, n)
            if f is not None:
                return _Formula(_simplify(_put(f, [_S - _T], {})), ["s", "t"])
        low, high = _two_ends(on)
    else:
        low, high = _two_ends(on)
        parts = _in_parts(tree)
        if parts is not None:
            size = len(parts)
            M, P = _matrix(parts, low, high), [[Num(int(i == j)) for j in range(size)] for i in range(size)]
            for _ in range(n - 1):
                P = [[sum((a * M[k][j] for k, a in enumerate(row)), Num(0)) for j in range(size)] for row in P]
            return _joined(parts, P)

    def work(A, right):
        for _ in range(n - 1):
            right = A @ right
        return right
    return _ByNumbers(kernel, low, high, volterra, work, "iterated kernel", n == 1)
