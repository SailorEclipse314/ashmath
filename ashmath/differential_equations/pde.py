"""Partial differential equations."""

from ..core.integers import _digits
from ..core.num import Num
from ..core.functions import cos, sin
from ..core.dual import _Dual, _primal
from ..core.expressions import Expr, _CantWrite, _var_names
from ..core.precision import _round_to
from ..core.matrix import _lu, _lu_solve, _mat_mul, _mat_vec
from ..calculus.derivatives import _slope_of
from .chebyshev import _barycentric, _cheb_cache, _chebyshev
from .ode_engines import _FastLU, _StiffEngine
from .pde_series import _series_pde, _series_solution

__all__ = ["solve_pde", "PDESolution", "dirichlet", "neumann", "robin", "periodic"]


# ---------------------------------------------------------------------------
# Partial differential equations
#
# u is represented by its values on a grid: Chebyshev points in each space
# variable, or equally spaced (Fourier) points where the problem is
# periodic. Derivatives of u come from differentiation matrices, so the
# PDE becomes equations for the grid values:
#   * steady problems: one system of equations, solved by Newton's method;
#   * time-dependent problems: a system of ODEs in time (the method of
#     lines), with the boundary conditions as algebraic equations, solved
#     with the Radau method.
# The grid is refined until the answer stops changing, so every digit
# returned is checked.
# ---------------------------------------------------------------------------

class _Condition:
    """A boundary condition: a*u + b*(du/dn) = g on one side."""

    def __init__(self, kind, a, b, g):
        self.kind, self.a, self.b, self.g = kind, a, b, g

    def __repr__(self):
        return f"<{self.kind} boundary condition>"


def dirichlet(g=0):
    """The condition u = g on a side, for solve_pde.

    Parameters
    ----------
    g : number or function, optional
        The value. A function takes the same variables as u, time first.

    Returns
    -------
    BoundaryCondition
        Something to put in boundary.

    See Also
    --------
    neumann : Gives the derivative.
    solve_pde : Where to use it.

    Notes
    -----
    You can also put g in boundary without this.

    Examples
    --------
    >>> u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1),
    ...               boundary={"all": dirichlet(0)}, initial=lambda x: sin(pi()*x))
    >>> u(0.1, 0.5)
    0.3727078389
    """
    return _Condition("dirichlet", Num(1), Num(0), g)


def neumann(g=0):
    """The condition du/dn = g on a side, for solve_pde.

    Parameters
    ----------
    g : number or function, optional
        The value. A function takes the same variables as u, time first.

    Returns
    -------
    BoundaryCondition
        Something to put in boundary.

    See Also
    --------
    dirichlet : Gives u itself.
    solve_pde : Where to use it.

    Notes
    -----
    du/dn is the derivative straight across the side, pointing out. With g = 0 nothing gets through,
    like the ends of a bar that is wrapped up.

    Examples
    --------
    >>> u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1),
    ...               boundary={"all": neumann(0)}, initial=lambda x: cos(pi()*x))
    >>> u(0.1, 0)
    0.3727078389
    """
    return _Condition("neumann", Num(0), Num(1), g)


def robin(a, b, g=0):
    """The condition a u + b du/dn = g on a side, for solve_pde.

    Parameters
    ----------
    a, b : number
        The factors.
    g : number or function, optional
        The value. A function takes the same variables as u, time first.

    Returns
    -------
    BoundaryCondition
        Something to put in boundary.

    See Also
    --------
    dirichlet, neumann : The same with b = 0 or a = 0.
    solve_pde : Where to use it.

    Notes
    -----
    du/dn is the derivative straight across the side, pointing out. This describes a bar that loses
    heat to the air at its ends.

    Examples
    --------
    >>> u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1), precision=4,
    ...               boundary={"left": 0, "right": robin(1, 1)}, initial=lambda x: x*(3 - 2*x))
    >>> u(0.1, 0.5)
    0.6532
    """
    return _Condition("robin", Num(a), Num(b), g)


def periodic():
    """The condition that u wraps around, for solve_pde.

    Returns
    -------
    BoundaryCondition
        Something to put in boundary, on both opposite sides.

    See Also
    --------
    solve_pde : Where to use it.

    Notes
    -----
    What leaves on one side comes back in on the other, as on a ring.

    Examples
    --------
    >>> u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1),
    ...               boundary={"all": periodic()}, initial=lambda x: sin(2*pi()*x))
    >>> u(0.01, 0.25)
    0.6738254512
    """
    return _Condition("periodic", None, None, None)


def _fourier(n, a, b):
    """n equally spaced points on [a, b) and the periodic differentiation matrix."""
    key = ("fourier", n, str(a), str(b), Num.precision)
    if key in _cheb_cache:
        return _cheb_cache[key]
    a, b = Num(a), Num(b)
    L = b - a
    x = [a + L * j / n for j in range(n)]
    pi = Num.pi()
    D = [[Num(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                k = i - j
                D[i][j] = pi / L * (-1) ** k * cos(pi * k / n) / sin(pi * k / n)
    result = (x, None, D)
    _cheb_cache[key] = result
    return result


def _periodic_interpolate(x, values, t, L):
    pi = Num.pi()
    top = bottom = 0
    for j, (xj, fj) in enumerate(zip(x, values)):
        gap = t - xj
        if not _primal(sin(pi * gap / L)):
            return fj
        q = (-1) ** j * cos(pi * gap / L) / sin(pi * gap / L)
        top = top + q * fj
        bottom = bottom + q
    return top / bottom


class _Grid:
    """A tensor grid over the domain, with derivative operators."""

    SIDES = (("left", "right"), ("bottom", "top"))

    def __init__(self, domain, sizes, periodic_dims):
        self.domain, self.sizes = domain, sizes
        self.dims = len(domain)
        self.axes = []                           # (points, weights, D, periodic)
        for d, ((a, b), n) in enumerate(zip(domain, sizes)):
            if d in periodic_dims:
                x, w, D = _fourier(n, a, b)
                self.axes.append((x, w, D, True))
            else:
                x, w, D = _chebyshev(n, a, b)
                self.axes.append((x, w, D, False))
        self.shape = [len(ax[0]) for ax in self.axes]
        self.points = []
        if self.dims == 1:
            self.points = [(x,) for x in self.axes[0][0]]
        else:
            self.points = [(x, y) for x in self.axes[0][0] for y in self.axes[1][0]]
        self.count = len(self.points)
        self._powers = {}

    def index(self, i, j=0):
        return i * (self.shape[1] if self.dims == 2 else 1) + j

    def power(self, d, k):
        """The k-th derivative matrix along axis d."""
        if (d, k) not in self._powers:
            D = self.axes[d][2]
            P = D if k == 1 else _mat_mul(self.power(d, k - 1), D)
            self._powers[(d, k)] = P
        return self._powers[(d, k)]

    def derivative(self, orders, U):
        """Apply d^a/dx^a d^b/dy^b to grid values U (a list)."""
        out = list(U)
        for d, k in enumerate(orders):
            if not k:
                continue
            P = self.power(d, k)
            if self.dims == 1:
                out = _mat_vec(P, out)
            elif d == 0:
                nx, ny = self.shape
                new = [Num(0)] * len(out)
                for j in range(ny):
                    col = [out[self.index(i, j)] for i in range(nx)]
                    res = _mat_vec(P, col)
                    for i in range(nx):
                        new[self.index(i, j)] = res[i]
                out = new
            else:
                nx, ny = self.shape
                new = [Num(0)] * len(out)
                for i in range(nx):
                    row = [out[self.index(i, j)] for j in range(ny)]
                    res = _mat_vec(P, row)
                    for j in range(ny):
                        new[self.index(i, j)] = res[j]
                out = new
        return out

    def operator_row(self, orders, point):
        """The row of the derivative operator at a grid point, as {column: value}."""
        if self.dims == 1:
            (i,) = point
            k = orders[0]
            if not k:
                return {i: Num(1)}
            P = self.power(0, k)
            return {j: v for j, v in enumerate(P[i]) if v}
        i, j = point
        ka, kb = orders
        rows_x = {i: Num(1)} if not ka else {a: v for a, v in enumerate(self.power(0, ka)[i]) if v}
        rows_y = {j: Num(1)} if not kb else {b: v for b, v in enumerate(self.power(1, kb)[j]) if v}
        return {self.index(a, b): va * vb for a, va in rows_x.items() for b, vb in rows_y.items()}

    def interpolate(self, U, where):
        """The value at a point (not necessarily on the grid)."""
        def along(d, values, t):
            x, w, D, per = self.axes[d]
            if per:
                a, b = self.domain[d]
                return _periodic_interpolate(x, values, t, Num(b) - Num(a))
            return _barycentric(x, w, values, t)
        if self.dims == 1:
            return along(0, U, where[0])
        nx, ny = self.shape
        lines = [along(1, [U[self.index(i, j)] for j in range(ny)], where[1]) for i in range(nx)]
        return along(0, lines, where[0])

    def boundary_points(self):
        """{grid index: (side name, axis, end)} for points on a non-periodic side.
        Corners go to the first axis."""
        out = {}
        for d in reversed(range(self.dims)):
            if self.axes[d][3]:
                continue
            n = self.shape[d]
            for end, name in ((0, self.SIDES[d][0]), (n - 1, self.SIDES[d][1])):
                for idx, pt in enumerate(self._grid_indices()):
                    if pt[d] == end:
                        out[idx] = (name, d, end)
        return out

    def _grid_indices(self):
        if self.dims == 1:
            return [(i,) for i in range(self.shape[0])]
        return [(i, j) for i in range(self.shape[0]) for j in range(self.shape[1])]


def _parse_key(names, key):
    """D("x", "x", "y") -> derivative orders per variable."""
    orders = [0] * len(names)
    for k in key:
        if k not in names:
            raise ValueError(f"D({', '.join(map(repr, key))}): {k!r} isn't one of {names}")
        orders[names.index(k)] += 1
    return tuple(orders)


class _PDEProblem:
    """The PDE on one grid: residuals, Jacobians, boundary rows."""

    def __init__(self, F, names, grid, conditions, time, order):
        self.F, self.names, self.grid = F, names, grid
        self.conditions, self.time, self.order = conditions, time, order
        self.keys = set()
        self.boundary = grid.boundary_points()
        self.boundary = {idx: info for idx, info in self.boundary.items()
                         if conditions.get(info[0]) is not None}

    def _g(self, condition, t, point):
        g = condition.g
        if callable(g):
            return Num(g(t, *point) if self.time else g(*point))
        return Num(g)

    def evaluate(self, t, U, slopes=False):
        """Residual of F at every grid point (u_t or u_tt for time problems,
        the equation itself for steady ones), and optionally its slopes
        with respect to u and each derivative D(...) used."""
        cache = {}

        def derivative_values(orders):
            if orders not in cache:
                cache[orders] = self.grid.derivative(orders, U)
            return cache[orders]

        values, partials = [], []
        for idx, point in enumerate(self.grid.points):
            def D(*key, idx=idx):
                orders = _parse_key(self.names, key)
                self.keys.add(orders)
                return derivative_values(orders)[idx]
            args = ([t] if self.time else []) + list(point)
            out = self.F(*args, U[idx], D)
            values.append(Num(out) if not isinstance(out, Num) else out)
            if slopes:
                row = {}
                for orders in [(0,) * self.grid.dims] + sorted(self.keys):
                    _Dual.count += 1
                    tag = _Dual.count

                    def Dd(*key, idx=idx, orders=orders, tag=tag):
                        o = _parse_key(self.names, key)
                        v = derivative_values(o)[idx]
                        return _Dual(tag, v, Num(1)) if o == orders else v
                    u = _Dual(tag, U[idx], Num(1)) if orders == (0,) * self.grid.dims else U[idx]
                    res = self.F(*args, u, Dd)
                    slope = _slope_of(res, tag)
                    if slope:
                        row[orders] = slope
                partials.append(row)
        return values, partials

    def boundary_residual(self, t, U):
        """The boundary conditions' residuals, at the boundary points."""
        out = {}
        normal_cache = {}
        for idx, (side, d, end) in self.boundary.items():
            c = self.conditions[side]
            point = self.grid.points[idx]
            value = c.a * U[idx] if c.a else Num(0)
            if c.b:
                orders = tuple(1 if k == d else 0 for k in range(self.grid.dims))
                if orders not in normal_cache:
                    normal_cache[orders] = self.grid.derivative(orders, U)
                sign = -1 if end == 0 else 1
                value += c.b * sign * normal_cache[orders][idx]
            out[idx] = value - self._g(c, t, point)
        return out

    def boundary_rows(self):
        """{boundary index: {column: value}} for the boundary conditions."""
        rows = {}
        for idx, (side, d, end) in self.boundary.items():
            c = self.conditions[side]
            row = {}
            if c.a:
                row[idx] = c.a
            if c.b:
                orders = tuple(1 if k == d else 0 for k in range(self.grid.dims))
                pt = self.grid._grid_indices()[idx]
                sign = -1 if end == 0 else 1
                for col, v in self.grid.operator_row(orders, pt).items():
                    row[col] = row.get(col, Num(0)) + c.b * sign * v
            rows[idx] = row
        return rows

    def jacobian_rows(self, partials):
        """d(residual)/dU for the interior equations."""
        rows = []
        pts = self.grid._grid_indices()
        for idx, part in enumerate(partials):
            row = {}
            for orders, slope in part.items():
                for col, v in self.grid.operator_row(orders, pts[idx]).items():
                    row[col] = row.get(col, Num(0)) + slope * v
            rows.append(row)
        return rows


def _dense(rows, n):
    out = []
    for r in rows:
        line = [Num(0)] * n
        for col, v in r.items():
            line[col] = v
        out.append(line)
    return out


class PDESolution:
    """The solution of a partial differential equation. This is what solve_pde returns.

    See Also
    --------
    solve_pde : How to get one.

    Notes
    -----
    Call it with x, or x and y, and with t first if it depends on time. The time can't be before the
    start. You can also give it to integral, find_root and partial.

    Examples
    --------
    >>> u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1),
    ...               boundary={"all": 0}, initial=lambda x: sin(pi()*x))
    >>> u(0, 0.5)
    1
    """

    def __init__(self, solver, names, time, precision, description):
        self._solver, self.names, self.time = solver, names, time
        self.precision, self.description = precision, description
        self.notes = []
        self.problem = None            # what solve_pde was given, for plots

    def __call__(self, *args):
        if any(isinstance(a, Expr) for a in args):
            raise _CantWrite
        expected = len(self.names) + (1 if self.time else 0)
        if len(args) != expected:
            raise TypeError(f"this solution takes {expected} numbers, not {len(args)}")
        return self._solver(args)

    def __repr__(self):
        note = (" Note: " + " ".join(self.notes)) if self.notes else ""
        formula = getattr(self, "formula", None)
        if formula is not None:
            return f"<solution of {self.description}: u = {formula}>{note}"
        return f"<solution of {self.description}>{note}"


def _pde_setup(F, domain, boundary, initial):
    """Sort out the variables, domain, conditions and time order."""
    if not callable(F):
        raise TypeError("the equation must be a function, like lambda x, y, u, D: ...")
    if isinstance(domain, (list, tuple)) and domain and not isinstance(domain[0], (list, tuple)):
        domain = [tuple(domain)]
    domain = [(Num(a), Num(b)) for a, b in domain]
    dims = len(domain)
    if dims not in (1, 2):
        raise ValueError("solve_pde handles 1 or 2 space variables (an interval or a "
                         "rectangle); 3 would need far too many grid points in pure Python")
    for a, b in domain:
        if not (a.is_real() and b.is_real() and a < b):
            raise ValueError("each part of the domain must be (low, high) with low < high")
    time = initial is not None
    names = _var_names(F)
    expected = dims + 2 + (1 if time else 0)
    if len(names) != expected:
        need = (["t"] if time else []) + ["x", "y"][:dims] + ["u", "D"]
        raise ValueError(f"the equation must take {expected} arguments: "
                         f"{', '.join(need)}" + ("" if time else
                         " (give initial values for a time-dependent problem)"))
    space = names[1:dims + 1] if time else names[:dims]
    # boundary conditions per side
    sides = [s for pair in _Grid.SIDES[:dims] for s in pair]
    conditions = {s: None for s in sides}
    for key, c in (boundary or {}).items():
        targets = sides if key == "all" else [key]
        for s_ in targets:
            if s_ not in conditions:
                raise ValueError(f"unknown side {key!r}; use {', '.join(sides)} or 'all'")
            if not isinstance(c, _Condition):
                c = dirichlet(c)
            conditions[s_] = c
    periodic_dims = set()
    for d in range(dims):
        lo, hi = _Grid.SIDES[d]
        kinds = [conditions[lo] and conditions[lo].kind, conditions[hi] and conditions[hi].kind]
        if "periodic" in kinds:
            if kinds != ["periodic", "periodic"]:
                raise ValueError(f"periodic must be on both {lo} and {hi}")
            periodic_dims.add(d)
            conditions[lo] = conditions[hi] = None
    order = 0
    if time:
        initial = list(initial) if isinstance(initial, (list, tuple)) else [initial]
        order = len(initial)
        if order not in (1, 2):
            raise ValueError("initial must be u at the start (for u_t = ...), or "
                             "[u, u_t] (for u_tt = ...)")
    return domain, dims, time, space, conditions, periodic_dims, initial, order


def _classify(problem, sample_U, t):
    """Check the type of a second-order equation against the problem given."""
    values, partials = problem.evaluate(t, sample_U, slopes=True)
    dims = problem.grid.dims
    mid = len(partials) // 2
    part = partials[mid]
    if dims == 1:
        A = part.get((2,), Num(0))
        B, C = Num(0), Num(0)
    else:
        A, B, C = part.get((2, 0), Num(0)), part.get((1, 1), Num(0)), part.get((0, 2), Num(0))
    return A, B, C


def solve_pde(F, domain, boundary=None, initial=None, precision=10, t0=0):
    """Solve a partial differential equation on an interval or a rectangle.

    Parameters
    ----------
    F : function
        The equation. It takes the variables, then u, then D, where D("x") is du/dx, D("x", "x")
        is the second derivative, and so on. See the notes for what it returns.
    domain : tuple or list
        (a, b) for one space variable, or [(a, b), (c, d)] for two.
    boundary : dict, optional
        A condition for each side: "left" and "right" for the first variable, "bottom" and "top"
        for the second, or "all". A number or a function means that u is equal to it. The others
        are dirichlet, neumann, robin and periodic.
    initial : number, function or list, optional
        u at the start, or [u, u_t] for a second derivative in time.
    precision : int, optional
        How many significant digits you want.
    t0 : number, optional
        The time at the start.

    Returns
    -------
    PDESolution
        The solution. Call it with the same variables, time first.

    Raises
    ------
    ValueError
        If the parts don't fit together, or it is a kind of problem that has no good solution.
    TypeError
        If F isn't a function.
    ArithmeticError
        If it can't reach the digits you want.

    See Also
    --------
    solve_ode, solve_bvp : Equations with one variable.
    FiniteElements : Other shapes than rectangles.
    ConservationLaw : Equations with shocks.
    solve_pdae : Several unknowns, not all with a time derivative.
    Metric.laplacian : The Laplace operator in other coordinates.

    Notes
    -----
    If nothing depends on time, leave out initial. F then returns something that must be 0, and
    every side needs a condition.

    If you give initial, the first variable is the time and F returns u_t, or u_tt if initial is a
    list of two. Leave out a side where no condition belongs, like the side where a wave leaves.

    More digits take longer, above all with two space variables.

    Examples
    --------
    Laplace's equation on a square, with u = x y on the edges:

    >>> u = solve_pde(lambda x, y, u, D: D("x", "x") + D("y", "y"),
    ...               [(0, 1), (0, 1)], boundary={"all": lambda x, y: x*y})
    >>> u(0.3, 0.6)
    0.18

    The heat equation u_t = u_xx, with both ends kept at 0:

    >>> u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1),
    ...               boundary={"all": 0}, initial=lambda x: sin(pi()*x))
    >>> u(0.1, 0.5)
    0.3727078389
    >>> exp(-pi()**2 / 10)
    0.37270783885343791357760209283935641313131600768077
    """
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    solution = _solved(F, domain, boundary, initial, precision, t0)
    if not Num(t0):
        solution.problem = F, domain, boundary, initial
    return solution


def _solved(F, domain, boundary, initial, precision, t0):
    domain, dims, time, space, conditions, periodic_dims, initial, order = \
        _pde_setup(F, domain, boundary, initial)
    t0 = Num(t0)
    # the classic problems have exact Fourier series solutions
    old = Num.precision
    Num.precision = precision + 15
    try:
        series = None if t0 else _series_pde(F, domain, dims, time, conditions,
                                              periodic_dims, initial, order, precision)
    except Exception:
        series = None
    finally:
        Num.precision = old
    if series is not None:
        names = ["t"] + space if time else space
        if time:
            label = ("the heat equation" if order == 1 else "the wave equation") + \
                    f" in t, {space[0]}, by Fourier series"
        else:
            label = f"Laplace's equation on a rectangle in {', '.join(space)}, by Fourier series"
        solution = _series_solution(series, space, time, precision, label)
        solution.formula = None
        if time:
            Num.precision = precision + 15
            try:
                solution.formula = series.formula(names)
            except Exception:
                solution.formula = None
            finally:
                Num.precision = old
        return solution
    if time:
        return _time_pde(F, domain, dims, space, conditions, periodic_dims,
                         initial, order, precision, t0)
    return _steady_pde(F, domain, dims, space, conditions, periodic_dims, precision)


def _check_points(domain):
    pts = []
    fractions = [Num("0.23"), Num("0.51"), Num("0.78")]
    if len(domain) == 1:
        (a, b), = domain
        return [(a + (b - a) * f,) for f in fractions]
    (a, b), (c, d) = domain
    return [(a + (b - a) * f, c + (d - c) * g) for f in fractions for g in fractions[::2]]


def _grid_sizes(dims, precision):
    """The sequence of grid sizes to try."""
    if dims == 1:
        return [8, 12, 16, 24, 32, 48, 64, 96]
    return [6, 8, 10, 12, 16, 20, 24]


def _steady_pde(F, domain, dims, space, conditions, periodic_dims, precision):
    old = Num.precision
    wp = precision + 15
    previous = None
    checks = _check_points(domain)
    warned = []
    try:
        U_prev, grid_prev = None, None
        for n in _grid_sizes(dims, precision):
            Num.precision = wp + 4 * _digits(n)
            sizes = [n + (n % 2 if d in periodic_dims else 0) for d in range(dims)]
            grid = _Grid(domain, sizes, periodic_dims)
            problem = _PDEProblem(F, space, grid, conditions, False, 0)
            if U_prev is None:
                U = [Num(0)] * grid.count
            else:
                U = [grid_prev.interpolate(U_prev, pt) for pt in grid.points]
            U = _newton_pde(problem, U, precision + 8)
            if not warned:
                A, B, C = _classify(problem, U, None)
                if dims == 2 and (B * B - 4 * A * C).real >= 0 and (A or B or C):
                    raise ValueError("this equation isn't elliptic (B**2 - 4AC >= 0), so "
                                     "boundary values on every side don't determine a "
                                     "solution: it should be a time-dependent problem")
                warned.append(True)
            here = [grid.interpolate(U, pt) for pt in checks]
            if previous is not None:
                size = max(abs(v) for v in here) or Num(1)
                if max(abs(a - b) for a, b in zip(here, previous)) <= size * Num(10) ** -(precision + 1):
                    break
            previous, U_prev, grid_prev = here, U, grid
        else:
            raise ArithmeticError(f"couldn't get the solution to {precision} digits: it may "
                                  f"not be smooth (a corner where the boundary values don't "
                                  f"match, say), or need a finer grid than is practical")
    finally:
        Num.precision = old
    final_grid, final_U = grid, U

    def value(args):
        saved = Num.precision
        Num.precision = precision + 15
        try:
            for (a, b), v in zip(domain, args):
                if not (a <= _primal(Num(v)) <= b):
                    raise ValueError(f"{_primal(v)} is outside the domain")
            v = final_grid.interpolate(final_U, [x if isinstance(x, _Dual) else Num(x) for x in args])
        finally:
            Num.precision = saved
        return _round_to(v, abs(v) + Num(10) ** -(precision + 3), precision) if isinstance(v, Num) else v
    names = ", ".join(space)
    return PDESolution(value, space, False, precision,
                       f"a steady PDE in {names} on a {final_grid.shape} grid")


def _newton_pde(problem, U, digits):
    n = problem.grid.count
    last = None
    for it in range(40):
        values, partials = problem.evaluate(None, U, slopes=True)
        rows = problem.jacobian_rows(partials)
        residual = list(values)
        brows = problem.boundary_rows()
        bres = problem.boundary_residual(None, U)
        for idx in problem.boundary:
            rows[idx] = brows[idx]
            residual[idx] = bres[idx]
        step = _FastLU(_dense(rows, n), Num.precision + 10).solve([-v for v in residual])
        U = [u + d for u, d in zip(U, step)]
        size = max(abs(v) for v in U) or Num(1)
        change = max(abs(d) for d in step) / size
        if change <= Num(10) ** -digits:
            return U
        if last is not None and change > last and it > 10:
            break
        last = change
    raise ArithmeticError("Newton's method didn't converge for this PDE")


class _MethodOfLines:
    """The PDE on a grid as a system of ODEs (with algebraic boundary rows),
    in the form the Radau engine wants: G(t, Y), jacobian(t, Y), mass."""

    def __init__(self, problem, order):
        self.problem, self.order = problem, order
        n = problem.grid.count
        self.n = n
        size = n * order
        self.mass = [[Num(0)] * size for _ in range(size)]
        for i in range(size):
            if not (i < n and i in problem.boundary):
                self.mass[i][i] = Num(1)

    def G(self, t, Y):
        n, p = self.n, self.problem
        U = Y[:n]
        values, _ = p.evaluate(t, U)
        bres = p.boundary_residual(t, U)
        if self.order == 1:
            out = list(values)
            for idx in p.boundary:
                out[idx] = -bres[idx]
            return out
        V = Y[n:]
        top = list(V)
        for idx in p.boundary:
            top[idx] = -bres[idx]
        bottom = [Num(0) if idx in p.boundary else values[idx] for idx in range(n)]
        return top + bottom

    def jacobian(self, t, Y):
        n, p = self.n, self.problem
        U = Y[:n]
        _, partials = p.evaluate(t, U, slopes=True)
        rows = p.jacobian_rows(partials)
        brows = p.boundary_rows()
        size = n * self.order
        J = [[Num(0)] * size for _ in range(size)]
        if self.order == 1:
            for i in range(n):
                source = brows[i] if i in p.boundary else rows[i]
                sign = -1 if i in p.boundary else 1
                for col, v in source.items():
                    J[i][col] = sign * v
            return J
        for i in range(n):
            if i in p.boundary:
                for col, v in brows[i].items():
                    J[i][col] = -v
            else:
                J[i][n + i] = Num(1)
                for col, v in rows[i].items():
                    J[n + i][col] = v
        return J


def _time_pde(F, domain, dims, space, conditions, periodic_dims, initial, order,
              precision, t0):
    """Method of lines, on a sequence of grids until they agree."""
    levels = {}                    # grid size -> (grid, track)
    sizes = _grid_sizes(dims, precision)
    notes = []

    def level(k):
        if k in levels:
            return levels[k]
        n = sizes[k]
        Num.precision = precision + 15 + 4 * _digits(n)
        gs = [n + (n % 2 if d in periodic_dims else 0) for d in range(dims)]
        grid = _Grid(domain, gs, periodic_dims)
        problem = _PDEProblem(F, space, grid, conditions, True, order)
        U0 = [Num(initial[0](*pt) if callable(initial[0]) else initial[0]) for pt in grid.points]
        if k == 0:
            A, B, C = _classify(problem, U0, t0)
            definite = (A.real > 0) if dims == 1 else (A.real > 0 and (4 * A * C - B * B).real > 0)
            if (A or B or C) and not definite:
                kind = "u_t" if order == 1 else "u_tt"
                raise ValueError(f"this problem is ill-posed: with {kind} = ... the "
                                 f"second-derivative terms must have positive coefficients "
                                 f"(like the heat or wave equation), or small errors blow up")
        # make the starting values satisfy the boundary conditions
        bres = problem.boundary_residual(t0, U0)
        worst = max([abs(v) for v in bres.values()] + [Num(0)])
        if worst > Num(10) ** -(precision) * (max(abs(v) for v in U0) or 1):
            if k == 0:
                notes.append("the initial values don't match the boundary conditions, "
                             "so the solution isn't smooth at the start; accuracy near "
                             "t = 0 may be limited.")
            brows = problem.boundary_rows()
            bidx = sorted(problem.boundary)
            A_ = [[brows[i].get(j, Num(0)) for j in bidx] for i in bidx]
            rhs = [-bres[i] for i in bidx]
            lu, ord_, _ = _lu(A_)
            fix = _lu_solve(lu, ord_, rhs)
            for i, d in zip(bidx, fix):
                U0[i] += d
        Y0 = list(U0)
        if order == 2:
            Y0 += [Num(initial[1](*pt) if callable(initial[1]) else initial[1]) for pt in grid.points]
        mol = _MethodOfLines(problem, order)
        engine_problem = mol
        engine_problem.t0 = t0
        track = _PDETrack(mol, Y0, t0, precision + 15 + 4 * _digits(n), precision + 3)
        levels[k] = (grid, track)
        return levels[k]

    def value(args):
        t, where = Num(_primal(args[0])), args[1:]
        if isinstance(args[0], _Dual):
            raise TypeError("derivatives in t of a PDE solution aren't supported; "
                            "use partial() in the space variables")
        if t < t0:
            raise ValueError(f"t must be at least the start time {t0}")
        for (a, b), v in zip(domain, where):
            if not (a <= _primal(Num(v)) <= b):
                raise ValueError(f"{_primal(v)} is outside the domain")
        saved = Num.precision
        try:
            previous = None
            for k in range(len(sizes)):
                grid, track = level(k)
                Num.precision = track.wp
                Y = track.state(t)
                U = Y[:grid.count]
                v = grid.interpolate(U, [x if isinstance(x, _Dual) else Num(x) for x in where])
                if previous is not None:
                    pv, pc = _primal(v), _primal(previous)
                    size = max(abs(pv), Num(10) ** -(precision + 3))
                    if abs(pv - pc) <= size * Num(10) ** -(precision + 1):
                        break
                previous = v
            else:
                raise ArithmeticError(f"couldn't get the solution to {precision} digits: "
                                      f"it may not be smooth, or need a finer grid "
                                      f"than is practical")
        finally:
            Num.precision = saved
        if isinstance(v, Num):
            return _round_to(v, abs(v) + Num(10) ** -(precision + 3), precision)
        return v

    kind = "u_t" if order == 1 else "u_tt"
    solution = PDESolution(value, space, True, precision,
                           f"a time-dependent PDE ({kind} = ...) in t, {', '.join(space)}")
    solution.notes = notes
    old = Num.precision
    try:
        level(0)                       # set up now, so problems show up early
    finally:
        Num.precision = old
    solution.notes = notes
    return solution


class _PDETrack:
    """Time stepping of the method-of-lines system on one grid."""

    def __init__(self, mol, Y0, t0, wp, digits):
        self.mol, self.t0, self.wp = mol, t0, wp
        self.engine = _StiffEngine(mol, wp, digits, mass=mol.mass)
        self.steps = [(t0, Y0)]

    def state(self, t):
        here, Y = self.steps[-1]
        for i, (ts, Ys) in enumerate(self.steps):
            if ts == t:
                return Ys
            if ts > t:
                here, Y = self.steps[i - 1]
                saved = self.engine.h
                while here != t:
                    seg = self.engine.step(here, Y, 1, t)
                    here, Y = seg.t1, seg.y1
                self.engine.h = saved
                return Y
        while here != t:
            seg = self.engine.step(here, Y, 1, t)
            here, Y = seg.t1, seg.y1
            self.steps.append((here, Y))
        return Y
