"""Is a point the best one? The conditions of Lagrange, Karush, Kuhn and Tucker, and all points that satisfy them."""

from itertools import combinations

from ..calculus.constraints import _rules
from ..calculus.float_code import _all_digits, _float_function, _from_floats, _NoCode, _outputs, _slopes_of, _solved, _Unsettled, _zeros_in_box
from ..core.expressions import _arity, _evaluate
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector
from ..linear_algebra.eigen import eigenvalues
from .linear_programs import _Standard
from .reading import _exact

__all__ = ["check_optimum", "critical_points", "OptimumCheck"]


class OptimumCheck:
    """What the slopes and curvatures of a function say about a point, as check_optimum gives it.

    Parameters
    ----------
    point : Num or Vector
        The point.
    value : Num
        The value of the function there.
    kind : str
        "strict local minimum", "strict local maximum", "saddle point", "undecided", "not stationary", "only point nearby" if the
        constraints leave no other, or "not allowed" if they are broken.
    zero_multipliers, multipliers : list of Num or None
        Lagrange multipliers: one for each function in zero, and one for each in nonnegative.
    curvatures : list of Num
        How the function (with the constraints) curves along the directions that are left.
    regular : bool
        Are the slopes of the constraints that hold it back independent?

    See Also
    --------
    check_optimum : Makes it.
    critical_points : All such points in a box.

    Notes
    -----
    With f the function, g the constraints in zero and h those in nonnegative, the slopes satisfy
    ``f' = sum of zero_multipliers*g' + sum of multipliers*h'``. A multiplier says how fast the best value changes if its constraint
    becomes ``g = t`` or ``h >= t``. At a minimum those of h can't be negative.

    Examples
    --------
    >>> check = check_optimum(lambda x, y: x**2 + y**2, [1, 1], zero=lambda x, y: x + y - 2)
    >>> check
    <strict local minimum at (1, 1), value 2>
    >>> check.zero_multipliers, check.curvatures
    ([Num('2')], [Num('2')])
    """

    def __init__(self, point, value, kind, zero_multipliers=None, multipliers=None, curvatures=(), regular=True):
        self.point, self.value, self.kind, self.regular = point, value, kind, regular
        self.zero_multipliers, self.multipliers, self.curvatures = zero_multipliers, multipliers, list(curvatures)

    def __repr__(self):
        def short(v):
            return f"{v:.6}" if len(str(v)) > 12 else str(v)
        place = f"({', '.join(map(short, self.point))})" if isinstance(self.point, Vector) else short(self.point)
        return f"<{self.kind} at {place}, value {short(self.value)}>" if self.value is not None else f"<{self.kind} at {place}>"


class _Problem:
    """A function and its constraints as formulas, with all first and second derivatives."""

    def __init__(self, f, n, zero, nonnegative):
        self.n = n
        if not _is_function(f):
            raise TypeError("f must be a function")
        if _arity(f) not in (0, n):
            raise ValueError(f"f has {_arity(f)} variables, but there are {n} numbers")
        self.trees = _outputs(f, n)
        if self.trees is None or len(self.trees) != 1:
            raise ValueError("f must be one formula that gives a number, without if statements")
        self.zero, self.above = _rules(zero, n, "zero"), _rules(nonnegative, n, "nonnegative")
        for g in self.zero + self.above:
            tree = _outputs(g, n)
            if tree is None or len(tree) != 1:
                raise ValueError("the constraints must be formulas, without if statements")
            self.trees += tree
        self.first = _slopes_of(self.trees, n)
        self.second = [_slopes_of(row, n) for row in self.first]

    def numbers(self, trees, x):
        memo = {}
        return [Num(_evaluate(t, x, memo)) for t in trees]


def _lengths(rows):
    return [sum((c * c for c in row), Num(0)).sqrt() for row in rows]


def _across(rows, n, small):
    """(is no row made of the others?, directions at a right angle to all rows and each other)"""
    basis, independent = [], True

    def rest(v):
        for _ in range(2):
            for b in basis:
                part = sum((a * c for a, c in zip(v, b)), Num(0))
                v = [a - part * c for a, c in zip(v, b)]
        return v
    for row in rows:
        size, = _lengths([row])
        v = rest(row)
        length, = _lengths([v])
        if length <= small * size or not size:
            independent = False
        else:
            basis.append([a / length for a in v])
    left, k = [], len(basis)
    units = [[Num(int(i == j)) for i in range(n)] for j in range(n)]
    while len(basis) < n:                              # the unit vector that is furthest from the others
        best = max((rest(u) for u in units), key=lambda v: _lengths([v])[0])
        length, = _lengths([best])
        basis.append([a / length for a in best])
        left.append(basis[-1])
    return independent, left if k < n else []


def _multipliers(slope, rows, signs, small):
    """The numbers m with slope = sum of m*rows, or None. signs[k] is True if m[k] must not be negative. Used if there are many."""
    def split(v):
        return _exact(_round_to(v, max(abs(v), Num(1)), 30))
    names = [f"m{k}" for k in range(len(rows))]
    conditions = []
    for i, s in enumerate(slope):                      # the rest e with the smallest sum of sizes
        form = {name: split(row[i]) for name, row in zip(names, rows) if row[i]}
        conditions.append(({**form, f"p{i}": _exact(1), f"q{i}": _exact(-1)}, "=", split(s)))
    extra = [f"{c}{i}" for c in "pq" for i in range(len(slope))]
    S = _Standard(names + extra, {name for name, s in zip(names, signs) if s} | set(extra), conditions)
    S.possible()
    S.solve({name: _exact(1) for name in extra})
    x = S.values()
    size = max([abs(v) for v in slope] + [Num(1)])
    if sum(x[name] for name in extra) > _exact(size * small):
        return None
    return [Num(x[name].numerator) / x[name].denominator for name in names]


def _judged(P, x, one, p):
    """The OptimumCheck for x, a list of Nums with p digits."""
    old = Num.precision
    small = Num(10) ** -(p // 2)
    try:
        Num.precision = p + 15
        n, e = P.n, len(P.zero)
        values, slopes = P.numbers(P.trees, x), [P.numbers(row, x) for row in P.first]
        size = max([abs(v) for v in x] + [Num(1)])

        def tidy(v, scale=Num(1)):
            return _round_to(v, max(abs(v), scale), p) if v is not None else None
        point = tidy(x[0], size * small) if one else Vector([tidy(v, size * small) for v in x])
        lengths = _lengths(slopes)
        edges = [small * max(l * size, Num("1e-6")) for l in lengths[1:]]
        value = tidy(values[0], small)
        if any(abs(v) > w for v, w in zip(values[1:e + 1], edges)) or any(v < -w for v, w in zip(values[e + 1:], edges[e:])):
            return OptimumCheck(point, value, "not allowed")
        held = list(range(1, e + 1)) + [k for k in range(e + 1, len(values)) if values[k] <= edges[k - 1]]
        rows = [slopes[k] for k in held]
        regular, _ = _across(rows, n, small)
        scale = max([abs(c) for row in P.second[0] for c in P.numbers(row, x)] + [Num(0)]) * size
        level = small * max(lengths[0], scale, Num("1e-6"))
        if regular and rows:                           # least squares, which is exact if there is an answer
            A = Matrix([[sum((a * b for a, b in zip(r, s)), Num(0)) for s in rows] for r in rows])
            m = list(solve(A, Vector([sum((a * b for a, b in zip(r, slopes[0])), Num(0)) for r in rows])))
        elif rows:
            signs = [k > e for k in held]
            m = _multipliers(slopes[0], rows, signs, small)
            if m is None:
                m = _multipliers([-v for v in slopes[0]], rows, signs, small)
                m = None if m is None else [-v for v in m]
        else:
            m = []
        off = None if m is None else [s - sum((a * r[i] for a, r in zip(m, rows)), Num(0)) for i, s in enumerate(slopes[0])]
        if off is None or any(abs(v) > level for v in off):
            return OptimumCheck(point, value, "not stationary", regular=regular)
        of = dict(zip(held, m))
        strong = {k: abs(v) * lengths[k] > level for k, v in of.items() if k > e}
        up = any(of[k] > 0 for k in strong if strong[k])
        down = any(of[k] < 0 for k in strong if strong[k])
        weak = not all(strong.values())
        _, free = _across([slopes[k] for k in held if k <= e or strong[k]], n, small)
        L = [[Num(0)] * n for _ in range(n)]
        for k, v in [(0, Num(-1))] + list(of.items()):
            if v:
                for i in range(n):
                    L[i] = [a - v * b for a, b in zip(L[i], P.numbers(P.second[k][i], x))]
        if free:
            bent = [[sum((a * sum((r * c for r, c in zip(row, w)), Num(0)) for a, row in zip(v, L)), Num(0)) for w in free] for v in free]
            bent = [[(bent[i][j] + bent[j][i]) / 2 for j in range(len(free))] for i in range(len(free))]
            curves = [v.real for v in eigenvalues(Matrix(bent))]
        else:
            curves = []
        flat = small * max([abs(c) for row in L for c in row] + [lengths[0] / size, Num("1e-6")])
        low, high = any(c < -flat for c in curves), any(c > flat for c in curves)
        zero = any(abs(c) <= flat for c in curves)
        lowest, highest = not (down or low or zero), not (up or high or zero)      # what is certain
        cannot = regular and (down or low and not weak) and (up or high and not weak)
        kind = "only point nearby" if lowest and highest else "strict local minimum" if lowest else "strict local maximum" if highest \
            else "saddle point" if cannot else "undecided"
        return OptimumCheck(point, value, kind, [tidy(of[k], small) for k in range(1, e + 1)],
                            [tidy(of.get(k, Num(0)), small) for k in range(e + 1, len(values))], [tidy(c, small) for c in curves], regular)
    finally:
        Num.precision = old


def check_optimum(f, point, zero=None, nonnegative=None, precision=None):
    """Find out if a function has a minimum or a maximum at a point, also with constraints.

    Parameters
    ----------
    f : function
        A function of one or more variables, as one formula.
    point : number, list or Vector
        The point, with at least about half as many right digits as precision.
    zero : function or list of functions, optional
        Constraints: what must be 0.
    nonnegative : function or list of functions, optional
        Constraints: what must be 0 or more.
    precision : int, optional
        How many digits the point has, Num.precision if left out.

    Returns
    -------
    OptimumCheck
        Its .kind, the Lagrange multipliers and the curvatures.

    Raises
    ------
    ValueError
        If f or a constraint isn't a formula, or the numbers of variables don't fit.

    See Also
    --------
    minimize, maximize : Find such points from a guess.
    critical_points : Finds all of them in a box.

    Notes
    -----
    First it checks the Karush-Kuhn-Tucker conditions (KKT): the slope of f is made of the slopes of the constraints that hold it
    back, and those in nonnegative push the right way. Then it looks at the second derivatives along the directions that are left. If those are
    0, as for x**4 at 0, it says "undecided".

    Examples
    --------
    >>> check_optimum(lambda x, y: x**2 - y**2, [0, 0])
    <saddle point at (0, 0), value 0>
    >>> check = check_optimum(lambda x, y: (x - 2)**2 + y**2, [1, 0], nonnegative=lambda x, y: 1 - x**2 - y**2)
    >>> check
    <strict local minimum at (1, 0), value 1>
    >>> check.multipliers
    [Num('1')]
    """
    one = not isinstance(point, (list, tuple, Vector))
    x = [Num(point)] if one else [Num(v) for v in point]
    if not all(v.is_real() for v in x):
        raise ValueError("the point must be real")
    p = Num.precision if precision is None else precision
    return _judged(_Problem(f, len(x), zero, nonnegative), x, one, p)


def critical_points(f, *ranges, zero=None, nonnegative=None, precision=None):
    """All places in a box where a function can have a minimum or a maximum, with what they are.

    Parameters
    ----------
    f : function
        A function of one or more variables, as one formula.
    *ranges : (number, number)
        Where to look: the ends for each variable. The ends themselves aren't constraints.
    zero : function or list of functions, optional
        Constraints: what must be 0.
    nonnegative : function or list of functions, optional
        Constraints: what must be 0 or more.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    list of OptimumCheck
        Those with the lowest values first. Each has a .point, .value and .kind.

    Raises
    ------
    ValueError
        If f or a constraint isn't a formula, or the number of ranges doesn't fit.

    See Also
    --------
    check_optimum : One point, and what the answers mean.
    minimize : Goes down from a guess.
    proven_minimum : The lowest value of all in an interval, with proof.

    Notes
    -----
    It starts Newton's method from 600 places, for each choice of constraints that could hold it back. So it can miss points that are
    very close to each other or hard to reach.

    Where the slopes of constraints depend on each other, like at a tip, there can be a minimum that this doesn't find.

    Examples
    --------
    >>> critical_points(lambda x, y: x**3 - 3*x + y**2, (-2, 2), (-2, 2))
    [<strict local minimum at (1, 0), value -2>, <saddle point at (-1, 0), value 2>]

    The highest and lowest places of x*y on a circle:

    >>> for c in critical_points(lambda x, y: x*y, (-2, 2), (-2, 2), zero=lambda x, y: x**2 + y**2 - 2):
    ...     print(c)
    <strict local minimum at (-1, 1), value -1>
    <strict local minimum at (1, -1), value -1>
    <strict local maximum at (-1, -1), value 1>
    <strict local maximum at (1, 1), value 1>
    """
    n = _arity(f) or len(ranges)
    if len(ranges) != n:
        raise ValueError(f"f has {n} variables, so critical_points needs {n} pair{'s' * (n > 1)} like (-1, 1)")
    box = [tuple(float(Num(v).real) for v in r) for r in ranges]
    if any(not a < b for a, b in box):
        raise ValueError("each range needs a lower and a higher number")
    P, p = _Problem(f, n, zero, nonnegative), Num.precision if precision is None else precision
    e, found = len(P.zero), []
    try:
        values = _float_function(P.trees, n)
        first = _float_function([t for row in P.first for t in row], n)
        second = _float_function([t for M in P.second for row in M for t in row], n)
    except _NoCode:
        raise ValueError("f or a constraint has a function that this can't look at") from None
    inner = range(e + 1, len(P.trees))
    for count in range(0, min(len(inner), n - e) + 1):
        for chosen in combinations(inner, count):
            held = list(range(1, e + 1)) + list(chosen)
            k = len(held)

            def F(y):
                x, m = y[:n], y[n:]
                v, s = values(*x), first(*x)
                return [s[i] - sum(a * s[h * n + i] for a, h in zip(m, held)) for i in range(n)] + [v[h] for h in held]

            def J(y):
                x, m = y[:n], y[n:]
                s, b = first(*x), second(*x)
                rows = [[b[i * n + j] - sum(a * b[(h * n + i) * n + j] for a, h in zip(m, held)) for j in range(n)] +
                        [-s[h * n + i] for h in held] for i in range(n)]
                return rows + [[s[h * n + j] for j in range(n)] + [0.0] * k for h in held]

            def guess(x):
                s = first(*x)
                rows = [s[h * n:h * n + n] for h in held]
                A = [[sum(a * b for a, b in zip(r, t)) for t in rows] for r in rows]
                return _solved(A, [sum(a * b for a, b in zip(r, s)) for r in rows]) or [0.0] * k

            def exactly(y):
                x, m, memo = y[:n], y[n:], {}
                s = [[Num(_evaluate(t, x, memo)) for t in P.first[h]] for h in [0] + held]
                return [s[0][i] - sum((a * r[i] for a, r in zip(m, s[1:])), Num(0)) for i in range(n)] + \
                    [Num(_evaluate(P.trees[h], x, memo)) for h in held]
            for y in _zeros_in_box(F, J, box, 600 if not count else 200, guess if k else None):
                try:
                    x, digits = _all_digits(exactly, y, p)[:n], p
                except (_Unsettled, ArithmeticError, ValueError):
                    x, digits = [_from_floats(v) for v in y[:n]], 12
                if any(all(abs(a - b) < Num("1e-7") * (h - l) for a, b, (l, h) in zip(x, o, box)) for o, _ in found):
                    continue
                if any(abs(float(a) - b) > 1e-4 * (h - l) for a, b, (l, h) in zip(x, y, box)):
                    continue
                check = _judged(P, x, n == 1, digits)
                if check.kind not in ("not allowed", "not stationary"):
                    found.append((x, check))
    return [c for _, c in sorted(found, key=lambda pair: (pair[1].value, pair[0]))]
