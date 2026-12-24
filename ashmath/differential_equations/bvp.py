"""Boundary value problems for ODEs."""

from ..core.integers import _digits
from ..core.state import _wanted
from ..core.num import Num
from ..core.dual import _Dual, _dual, _primal, _times
from ..core.expressions import Expr, _arity, _CantWrite
from ..core.precision import _round_to
from ..core.vector import Vector
from ..core.matrix import _lu, _lu_solve, _mat_mul, _mat_vec
from ..calculus.derivatives import _slope_of
from .chebyshev import _barycentric, _chebyshev
from .ode_engines import _FastLU
from .ode import solve_ode, _ODEProblem

__all__ = ["solve_bvp", "BVPSolution"]


class BVPSolution:
    """The solution of a problem with conditions at both ends. This is what solve_bvp returns.

    See Also
    --------
    solve_bvp : How to get one.

    Notes
    -----
    ``sol(t)`` is the unknown at t, or a Vector of them for a system. You can also give sol to
    integral, find_root and derivative.

    Examples
    --------
    >>> sol = solve_bvp(lambda t, y, dy: 2, 0, 1, left=[0, None], right=[1, None])
    >>> sol(0.5)
    Num('0.25')
    >>> sol.state(0.5)
    [Num('0.25'), Num('1')]
    """

    def __init__(self, x, w, values, D, m, q, precision, a, b):
        self.x, self.w, self.D = x, w, D
        self.m, self.q, self.precision = m, q, precision
        self.a, self.b = a, b
        # values of every derivative at the grid points, for state()
        self.layers = [values]
        for _ in range(q - 1):
            self.layers.append([_mat_vec(D, comp) for comp in self.layers[-1]])

    def state(self, t):
        """The unknowns at t and all their derivatives that f takes, as a list."""
        if isinstance(t, Expr):
            raise _CantWrite
        if isinstance(t, _Dual) and getattr(self, "problem", None):
            # for derivative(): the slopes come from the equation itself
            y = self.state(t.val)
            return [_dual(t.tag, v, _times(slope, t.eps)) for v, slope in zip(y, self.problem.G(t.val, y))]
        wanted = _wanted[0] or 0
        if wanted > self.precision and getattr(self, "_again", None):
            # another tool (integral, find_root) needs more digits: re-solve
            if wanted not in self._finer:
                self._finer[wanted] = self._again(wanted)
            return self._finer[wanted].state(t)
        if not (self.a <= _primal(t) <= self.b or self.b <= _primal(t) <= self.a):
            raise ValueError(f"t = {_primal(t)} is outside the interval "
                             f"from {self.a} to {self.b}")
        old = Num.precision
        Num.precision = self.precision + 10
        try:
            out = [_barycentric(self.x, self.w, comp, t) for layer in self.layers for comp in layer]
        finally:
            Num.precision = old
        size = max([abs(_primal(v)) for v in out] + [Num(10) ** -(self.precision + 5)])
        return [_round_to(v, size, self.precision) if isinstance(v, Num) else v for v in out]

    def __call__(self, t):
        y = self.state(t)
        return y[0] if self.m == 1 else Vector(y[:self.m])

    def __repr__(self):
        what = "an equation" if self.m == 1 else f"a system of {self.m} equations"
        return (f"<solution of a boundary value problem: {what} of order {self.q} "
                f"from t = {self.a} to {self.b} ({len(self.x)} grid points)>")


def _boundary_function(conditions, left, right, s):
    """The boundary conditions as one function bc(ya, yb) -> residuals."""
    if conditions is not None:
        if left is not None or right is not None:
            raise ValueError("give either conditions, or left and right, not both")
        return conditions
    left = list(left) if isinstance(left, (list, tuple)) else ([left] if left is not None else [])
    right = list(right) if isinstance(right, (list, tuple)) else ([right] if right is not None else [])
    left += [None] * (s - len(left))
    right += [None] * (s - len(right))
    given = sum(v is not None for v in left) + sum(v is not None for v in right)
    if given != s:
        raise ValueError(f"there must be {s} boundary values in all (one per "
                         f"initial value an ODE of this size would need), not {given}")

    def bc(ya, yb):
        out = [ya[i] - Num(v) for i, v in enumerate(left) if v is not None]
        out += [yb[i] - Num(v) for i, v in enumerate(right) if v is not None]
        return out
    bc.left, bc.right = left, right
    return bc


def _bc_slopes(bc, ya, yb):
    """Residuals of bc and their derivatives with respect to ya and yb."""
    base = [Num(v) for v in bc(ya, yb)]
    slopes = []
    for side in (0, 1):
        cols = []
        for i in range(len(ya)):
            _Dual.count += 1
            tag = _Dual.count
            a, b = list(ya), list(yb)
            target = a if side == 0 else b
            target[i] = _Dual(tag, target[i], Num(1))
            cols.append([_slope_of(v, tag) for v in bc(a, b)])
        slopes.append(cols)
    return base, slopes


def solve_bvp(f, a, b, left=None, right=None, conditions=None, precision=15,
              guess=None, method="collocation"):
    """Solve a differential equation with conditions at both ends.

    Parameters
    ----------
    f : function
        The equation, written as for solve_ode.
    a, b : number
        The two ends.
    left, right : list, optional
        The values at each end, in the order [y, y', ...]. Put None where nothing is given.
    conditions : function, optional
        Any other conditions, instead of left and right. It takes the lists [y, y', ...] at a
        and at b, and returns a list that must be all 0.
    precision : int, optional
        How many significant digits you want.
    guess : function, optional
        A first guess for the solution. It helps if the equation isn't linear, and picks one if
        there are several solutions.
    method : {"collocation", "shooting"}, optional
        How to solve it.

    Returns
    -------
    BVPSolution
        The solution, which you can call at any t from a to b.

    Raises
    ------
    ValueError
        If there are too many or too few conditions, or an option isn't one of the choices.
    TypeError
        If f isn't a function.
    ArithmeticError
        If no solution was found. There may be none, or it needs a better guess.

    See Also
    --------
    solve_ode : All conditions at one end.
    extremal : Finds the function that makes an integral smallest.

    Notes
    -----
    There must be as many conditions as the order of the equation. Every digit you get is checked.

    Examples
    --------
    y'' = -y with y(0) = 0 and y(pi/2) = 1, which is sin(t):

    >>> sol = solve_bvp(lambda t, y, dy: -y, 0, pi()/2, left=[0, None], right=[1, None])
    >>> sol(1)
    Num('0.841470984807897')
    >>> sin(1)
    Num('0.84147098480789650665250232163029899962256306079837')

    Any conditions, here y'(0) + y(0) = 1 and y(1) = 0:

    >>> sol = solve_bvp(lambda t, y, dy: -y, 0, 1,
    ...                 conditions=lambda ya, yb: [ya[1] + ya[0] - 1, yb[0]])
    >>> sol(0)
    Num('2.79401891249195')
    """
    if not callable(f):
        raise TypeError("f must be a function, like solve_bvp(lambda t, y, dy: -y, ...)")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    s = _arity(f) - 1
    if s < 1:
        raise ValueError("f must take t and at least one unknown")
    a, b = Num(a), Num(b)
    if a == b or not (a.is_real() and b.is_real()):
        raise ValueError("the ends must be two different real numbers")
    old = Num.precision
    Num.precision = precision + 15
    try:
        sample = None
        for trial in (Num(1), Num("0.5")):
            try:
                sample = f((a + b) / 2, *[trial] * s)
                break
            except (ZeroDivisionError, ValueError):
                continue
    finally:
        Num.precision = old
    if sample is None:
        raise ValueError("couldn't evaluate f")
    m = len(sample) if isinstance(sample, Vector) else 1
    if s % m:
        raise ValueError(f"f returns {m} values but takes {s}; there should be a whole "
                         f"number of values per unknown")
    q = s // m
    bc = _boundary_function(conditions, left, right, s)
    problem = _ODEProblem(f, a, [Num(0)] * s, m)
    if method == "shooting":
        return _shooting(problem, f, a, b, bc, s, m, q, precision, guess)
    if method != "collocation":
        raise ValueError("method must be 'collocation' or 'shooting'")
    solution = _collocation(problem, a, b, bc, s, m, q, precision, guess)

    def again(digits):
        saved = _wanted[0]
        _wanted[0] = None
        try:
            return _collocation(problem, a, b, bc, s, m, q, digits, guess)
        finally:
            _wanted[0] = saved
    solution._again, solution._finer, solution.problem = again, {}, problem
    return solution


def _guess_values(guess, bc, x, a, b, m):
    """Starting values at the grid points."""
    if guess is not None:
        rows = []
        for t in x:
            g = guess(t)
            rows.append(list(g) if isinstance(g, Vector) else [Num(g)])
        return [[rows[i][r] for i in range(len(x))] for r in range(m)]
    left = getattr(bc, "left", None)
    out = []
    for r in range(m):
        ya = Num(left[r]) if left and left[r] is not None else Num(0)
        yb = Num(bc.right[r]) if left and bc.right[r] is not None else ya
        out.append([ya + (yb - ya) * (t - a) / (b - a) for t in x])
    return out


def _collocation(problem, a, b, bc, s, m, q, precision, guess):
    old = Num.precision
    wp = precision + 15 + 4 * q
    previous, values = None, None
    checks = [a + (b - a) * Num(k) / 7 for k in (1, 2, 3, 4, 5, 6)]
    try:
        for n in (12, 16, 24, 32, 48, 64, 96, 128):
            Num.precision = wp + 2 * q * _digits(n)
            x, w, D = _chebyshev(n, a, b)
            if values is None:
                values = _guess_values(guess, bc, x, a, b, m)
            else:                                   # start from the last answer
                values = [[_barycentric(px, pw, comp, t) for t in x] for comp in values_prev]
            values = _newton_collocation(problem, x, D, bc, values, s, m, q, precision + 8)
            px, pw, values_prev = x, w, values
            solution = BVPSolution(x, w, values, D, m, q, precision + 5, a, b)
            here = [solution.state(t) for t in checks]
            if previous is not None:
                size = max(abs(v) for st in here for v in st) or Num(1)
                gap = max(abs(u - v) for st, sp in zip(here, previous) for u, v in zip(st, sp))
                if gap <= size * Num(10) ** -(precision + 1):
                    return BVPSolution(x, w, values, D, m, q, precision, a, b)
            previous = here
    finally:
        Num.precision = old
    raise ArithmeticError(f"couldn't get the solution to {precision} digits: it may not "
                          f"be smooth, or the grid would need to be too fine")


def _newton_collocation(problem, x, D, bc, values, s, m, q, digits):
    """Newton's method for the grid values."""
    n1 = len(x)
    powers = [None, D]
    for k in range(2, q + 1):
        powers.append(_mat_mul(powers[-1], D))
    total = m * n1
    drop = [r * n1 + i for r in range(m)
            for i in list(range((q + 1) // 2)) + list(range(n1 - q // 2, n1))]
    last_change = None
    for _ in range(60):
        layers = [values] + [[_mat_vec(powers[k], comp) for comp in values] for k in range(1, q + 1)]
        residual, rows = [], []
        for i in range(n1):
            state = [layers[k][r][i] for k in range(q) for r in range(m)]
            F = problem.G(x[i], state)[s - m:]
            J = problem.jacobian(x[i], state)[s - m:]
            for r in range(m):
                residual.append(layers[q][r][i] - F[r])
                row = [Num(0)] * total
                for j in range(n1):
                    v = powers[q][i][j]
                    if v:
                        row[r * n1 + j] += v
                for k in range(q):
                    for r2 in range(m):
                        slope = J[r][k * m + r2]
                        if not slope:
                            continue
                        if k == 0:
                            row[r2 * n1 + i] -= slope
                        else:
                            for j in range(n1):
                                v = powers[k][i][j]
                                if v:
                                    row[r2 * n1 + j] -= slope * v
                rows.append(row)
        # boundary conditions replace the dropped rows
        ya = [layers[k][r][0] for k in range(q) for r in range(m)]
        yb = [layers[k][r][n1 - 1] for k in range(q) for r in range(m)]
        base, slopes = _bc_slopes(bc, ya, yb)
        if len(base) != s:
            raise ValueError(f"the conditions give {len(base)} equations, but {s} are needed")
        for idx, row_number in enumerate(drop):
            residual[row_number] = base[idx]
            row = [Num(0)] * total
            for side, end in ((0, 0), (1, n1 - 1)):
                for entry in range(s):
                    slope = slopes[side][entry][idx]
                    if not slope:
                        continue
                    k, r2 = divmod(entry, m)
                    if k == 0:
                        row[r2 * n1 + end] += slope
                    else:
                        for j in range(n1):
                            v = powers[k][end][j]
                            if v:
                                row[r2 * n1 + j] += slope * v
            rows[row_number] = row
        step = _FastLU(rows, Num.precision + 10).solve([-v for v in residual])
        flat = [v for comp in values for v in comp]
        flat = [u + d for u, d in zip(flat, step)]
        values = [flat[r * n1:(r + 1) * n1] for r in range(m)]
        size = max(abs(v) for v in flat) or Num(1)
        change = max(abs(d) for d in step) / size
        if change <= Num(10) ** -digits:
            return values
        if last_change is not None and change > 10 * last_change and _ > 20:
            break
        last_change = change
    raise ArithmeticError("Newton's method didn't converge: try giving a guess "
                          "for the solution")


def _shooting(problem, f, a, b, bc, s, m, q, precision, guess):
    """Guess the starting values, solve forward, adjust until bc holds."""
    left = getattr(bc, "left", None)
    known = {i: Num(v) for i, v in enumerate(left) if v is not None} if left else {}
    unknown = [i for i in range(s) if i not in known]
    if guess is not None:
        g0 = guess(a)
        g0 = list(g0) if isinstance(g0, Vector) else [Num(g0)]
        start = {i: (g0[i] if i < len(g0) else Num(0)) for i in unknown}
    else:
        start = {i: Num(0) for i in unknown}
    old = Num.precision
    digits = precision + 10
    Num.precision = digits + 10

    def residual(values):
        initial = [known.get(i, values.get(i)) for i in range(s)]
        sol = solve_ode(f, a, initial, precision=digits)
        yb = sol.state(b)
        if left:                         # the left values are built in already
            return [yb[i] - Num(v) for i, v in enumerate(bc.right) if v is not None], sol
        return bc(initial, yb), sol

    try:
        x = dict(start)
        for _ in range(50):
            r, sol = residual(x)
            r = [Num(v) for v in r]
            size = max([abs(v) for v in r] + [Num(0)])
            if size <= Num(10) ** -(precision + 5):
                break
            h = Num(10) ** -(digits // 2)
            cols = []
            for i in unknown:
                x2 = dict(x)
                x2[i] = x[i] + h * max(abs(x[i]), Num(1))
                r2, _ = residual(x2)
                cols.append([(Num(u) - v) / (x2[i] - x[i]) for u, v in zip(r2, r)])
            A = [[cols[j][k] for j in range(len(unknown))] for k in range(len(r))]
            if len(r) != len(unknown):
                raise ValueError(f"the conditions give {len(r)} equations for "
                                 f"{len(unknown)} unknown starting values")
            lu, order, _ = _lu(A)
            step = _lu_solve(lu, order, [-v for v in r])
            for i, d in zip(unknown, step):
                x[i] = x[i] + d
        else:
            raise ArithmeticError("shooting didn't converge: try a guess, or "
                                  "method='collocation'")
        initial = [known.get(i, x.get(i)) for i in range(s)]
    finally:
        Num.precision = old
    return solve_ode(f, a, initial, precision=precision)
