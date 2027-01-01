"""Finite elements: partial differential equations on any shape in the plane."""

from ..core.expressions import _arity
from ..core.float_functions import hypot
from ..core.vector import _is_function, Vector
from ..differential_equations.pde import _Condition
from ..fast_algorithms.multigrid import Multigrid
from ..numerical_algebra.sparse import SparseLU, SparseMatrix
from .elements import _along, _Coefficients, _EDGES, _element, _errors, _ON_EDGE, _on_edge, _place, _shape, _shape_slopes, _TABLES, _weights_slopes
from .motions import _heat, _vibrations, _waves
from .numbers import _count, _Given, _out, _positive, _real
from .triangles import TriangleMesh

__all__ = ["FiniteElements", "FiniteElementSolution"]


class FiniteElementSolution:
    """A function on a mesh of triangles, as FiniteElements finds it.

    See Also
    --------
    FiniteElements : How to get one.
    TriangleMesh : The triangles.

    Notes
    -----
    ``u(x, y)`` is the value at a place, and a ValueError outside of the shape. So `Plot.heatmap`, `Plot.contours` and, in 3D, `Plot.function` can draw it.

    ``u.mesh`` is the mesh, ``u.nodes`` the places where u has its own values, and ``u.values`` those values. ``u.error`` is an estimate of how wrong the slopes are,
    compared with their size: 0.01 means 1 %, on average over the shape. The values are usually much better than that. It is None if nothing was estimated.

    Examples
    --------
    >>> u = FiniteElements(TriangleMesh.rectangle(columns=4), source=1).solve()
    >>> u
    <solution on 32 triangles, 81 values, slopes about 6.8 % wrong>
    >>> round(u(0.5, 0.5), 3)
    0.074
    """

    _names = ("x", "y")                                          # its inputs, for plots

    def __init__(self, problem, values, error=None, errors=None):
        self._problem, self._values, self.mesh = problem, values, problem.mesh
        self.error = None if error is None else _out(error, 3)
        self._errors = errors

    def __repr__(self):
        wrong = "" if self.error is None else f", slopes about {self.error * 100:.2} % wrong"
        return f"<solution on {len(self.mesh.triangles)} triangles, {len(self._values)} values{wrong}>"

    @property
    def values(self):
        """The values at the nodes."""
        return Vector([_out(v) for v in self._values])

    @property
    def nodes(self):
        """The places (x, y) of the nodes: the corners of the triangles, and with degree 2 the middles of the edges."""
        return [(_out(x), _out(y)) for x, y in self._problem._places]

    @property
    def errors(self):
        """How much each triangle adds to the error, as a list. Their squares add up."""
        if self._errors is None:
            raise ValueError("no errors were estimated for this one")
        return [_out(e ** 0.5) for e in self._errors]

    def _look(self, x, y):
        x, y = _real(x, "x"), _real(y, "y")
        found = self.mesh._find(x, y, self._problem.degree == 2)
        if found is None:
            raise ValueError(f"({x:.6g}, {y:.6g}) is outside of the shape")
        return found

    def _at(self, x, y):
        k, w = self._look(x, y)
        return sum(self._values[i] * v for i, v in zip(self._problem._nodes[k], _shape(w, self._problem.degree)))

    def _near(self, x, y):
        """For another mesh of the same shape, whose points can be a tiny bit outside of this one."""
        found = self.mesh._find(x, y, self._problem.degree == 2)
        if found is not None:
            return sum(self._values[i] * v for i, v in zip(self._problem._nodes[found[0]], _shape(found[1], self._problem.degree)))
        i = min(range(len(self.mesh.points)), key=lambda i: hypot(self.mesh.points[i][0] - x, self.mesh.points[i][1] - y))
        return self._values[i]

    def __call__(self, x, y):
        return _out(self._at(x, y))

    def gradient(self, x, y):
        """The slopes (du/dx, du/dy) at a place.

        >>> u = FiniteElements(TriangleMesh.rectangle(columns=2), {"all": lambda x, y: x**2 - y**2}).solve()
        >>> [round(v, 10) for v in u.gradient(0.3, 0.6)]
        [0.6, -1.2]
        """
        k, w = self._look(x, y)
        return Vector([_out(v) for v in self._slopes(k, w)])

    def _slopes(self, k, w):
        P = self._problem
        _, g = _weights_slopes(P._corners(k), P._bends.get(k, ()), w)
        by = _shape_slopes(w, P.degree)
        parts = [sum(self._values[i] * d[m] for i, d in zip(P._nodes[k], by)) for m in range(3)]
        return [sum(p * g[m][e] for m, p in enumerate(parts)) for e in (0, 1)]

    def integral(self, f=None):
        """The integral of u over the shape, or of a function of x, y and u.

        >>> u = FiniteElements(TriangleMesh.rectangle(columns=2), {"all": lambda x, y: x}).solve()
        >>> round(u.integral(), 12), round(u.integral(lambda x, y, u: u**2), 12)
        (0.5, 0.333333333333)
        """
        f = None if f is None else _Given(f, ("x", "y", "u"), "f")
        P, total = self._problem, 0.0
        for k in range(len(self.mesh.triangles)):
            corners, bends, values = P._corners(k), P._bends.get(k, ()), [self._values[i] for i in P._nodes[k]]
            for w, part, shape, _ in P._table.at:
                u = sum(a * b for a, b in zip(values, shape))
                if f is not None:
                    u = f(*_place(corners, bends, w), u)
                total += part * _weights_slopes(corners, bends, w)[0] / 2 * u
        return _out(total, 14)

    def flux(self, name="all"):
        """How much flows out through a part of the edge: the integral of -conduct*du/dn over it.

        >>> u = FiniteElements(TriangleMesh.rectangle(columns=2), {"left": 1, "right": 0}).solve()
        >>> round(u.flux("right"), 12), round(u.flux("top"), 12)
        (1, 0)
        """
        P, chosen = self._problem, self.mesh._named(name)
        if self._errors is None:                                 # with time, the equation has a part more
            return _out(sum(self._through(edge) for edge in chosen), 14)
        # What the equation leaves over in the nodes of this part is what flows in there. That is much more exact than the slopes at the edge.
        on = {i for edge in chosen for i in P._on_side(edge)}
        some, left = set(chosen), dict.fromkeys(on, 0.0)
        for k, nodes in enumerate(P._nodes):
            rows = [(r, i) for r, i in enumerate(nodes) if i in on]
            if not rows:
                continue
            values = [self._values[i] for i in nodes]
            here = [sum(a * b for a, b in zip(values, shape)) for _, _, shape, _ in P._table.at]
            A, f = _element(P._corners(k), P._bends.get(k, ()), P._table, P._coefficients, lambda q, x, y: P._source(0.0, x, y, here[q]), lambda q: 0.0, P.degree)
            for r, i in rows:
                left[i] += f[r] - sum(a * v for a, v in zip(A[r], values))
        # A node at the end also belongs to the next side. What flows there is given, or else what doesn't fit goes half to each.
        for edge in self.mesh._sides:
            if edge not in some and not on.isdisjoint(P._on_side(edge)):
                for i in on.intersection(P._on_side(edge)):
                    left[i] -= self._through(edge, {i})
                    if not P._condition(edge)[1]:
                        own = sum(self._through(e, {i}) for e in chosen if i in e)
                        left[i] = (left[i] + own) / 2
        return _out(sum(left.values()), 13)

    def _through(self, edge, on=None):
        """What flows out through one side of a triangle, from the slopes there. With `on`, times the function that is 1 in these nodes and 0 in the others."""
        P, total, k = self._problem, 0.0, self.mesh._across[edge]
        i, corners, bends = self.mesh.triangles[k].index(edge[0]), P._corners(k), P._bends.get(k, ())
        a, b, g, _ = P._condition(edge)
        for s, part in _ON_EDGE:
            w = _on_edge(i, s)
            x, y = _place(corners, bends, w)
            dx, dy = _along(corners, bends, i, s)
            shape = _shape(w, P.degree)
            if on is not None:
                part *= sum(v for n, v in zip(P._nodes[k], shape) if n in on)
                if b:                                            # given by neumann or robin
                    u = sum(self._values[n] * v for n, v in zip(P._nodes[k], shape))
                    total -= part * hypot(dx, dy) * (g(0.0, x, y) - a * u) / b * P._out_factor(x, y)
                    continue
            u0, u1 = self._slopes(k, w)
            a0, a1, a2, a3 = P._coefficients.matrix(x, y)
            total -= part * ((a0 * u0 + a1 * u1) * dy - (a2 * u0 + a3 * u1) * dx)
        return total

    def _end(self, best):
        i = best(range(len(self._values)), key=self._values.__getitem__)
        return _out(self._values[i]), tuple(_out(c) for c in self._problem._places[i])

    def highest(self):
        """(value, place) of the node with the largest value."""
        return self._end(max)

    def lowest(self):
        """(value, place) of the node with the smallest value."""
        return self._end(min)


class FiniteElements:
    """The equation -div(conduct grad u) + flow . grad u + absorb u = source on a shape of any form.

    Parameters
    ----------
    mesh : TriangleMesh or shape
        The triangles, or what `TriangleMesh.of` can fill with them, such as a Polygon.
    boundary : dict or number, optional
        What holds on each part of the edge: ``{"outer": 0, "hole 1": neumann(1)}``. A number or a function of x and y means that u is equal to it. The others are neumann and
        robin. The most exact name wins, so that "all" is for the rest. Nothing flows through parts that you leave out. Without it, u is 0 on the whole edge.
    source : number or function, optional
        A function of x and y, or of x, y and u. For equations with time also of t, x, y or of t, x, y, u.
    conduct : number, function or 2x2 matrix, optional
        How well it conducts. A matrix is for materials that conduct better in one direction, and its parts can be functions.
    flow : list or function, optional
        The speed (vx, vy) of a wind or stream that takes u along.
    absorb : number or function, optional
        How fast u gets lost, or the potential in Schrodinger's equation.
    capacity : number or function, optional
        What stands before du/dt or d2u/dt2 in equations with time.
    degree : int, optional
        1 for a plane over each triangle, 2 for a quadratic function, which is much more exact.

    Raises
    ------
    ValueError
        If a part of the edge isn't known, or a number isn't possible.

    See Also
    --------
    TriangleMesh.of : Makes the triangles.
    solve_pde : All digits, but only on intervals and rectangles.
    ConservationLaw : For shocks and flows without friction.

    Notes
    -----
    This is a problem, and its methods solve it: `solve` if nothing changes with time, `heat` for things that spread, `waves`, and `vibrations` for the tones of a drum.

    All of them use floats. ``solve(error=0.01)`` makes smaller triangles where it is needed, until the slopes are that exact.

    With degree 2, triangles at a curved edge are curved too. If the source depends on u, Newton's method finds the solution. In a strong wind, test functions lean
    against it (streamline diffusion), so that the solution doesn't wiggle.

    The derivative du/dn in neumann and robin goes straight out. If conduct is a matrix, it means n . (conduct grad u).

    Examples
    --------
    How far a drum of the form of an L bends if you press on it evenly:

    >>> L = TriangleMesh.of([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], size=0.2)
    >>> u = FiniteElements(L, source=1).solve(error=0.01)
    >>> round(u(0.5, 0.5), 3)
    0.131

    Heat around a warm pipe. On a ring the exact solution is known:

    >>> ring = TriangleMesh.of(Circle((0, 0), 2), holes=[Circle((0, 0), 1)])
    >>> u = FiniteElements(ring, {"hole 1": 100, "outer": 20}).solve()
    >>> round(u(1.5, 0), 2), round(100 - 80*ln(1.5)/ln(2), 2)
    (53.22, 53.2)

    An equation that isn't linear:

    >>> u = FiniteElements(TriangleMesh.rectangle(), source=lambda x, y, u: exp(u)).solve()
    >>> round(u(0.5, 0.5), 3)
    0.078
    """

    def __init__(self, mesh, boundary=0, source=0, conduct=1, flow=None, absorb=0, capacity=1, degree=2):
        if degree not in (1, 2) or isinstance(degree, bool):
            raise ValueError("degree must be 1 or 2")
        self.mesh = mesh if isinstance(mesh, TriangleMesh) else TriangleMesh.of(mesh)
        self.degree = degree
        self._coefficients = _Coefficients(conduct, flow, absorb)
        self._capacity = _Given(capacity, ("x", "y"), "capacity")
        self._read_source(source)
        self._read_boundary(boundary)
        self._ready()

    def __repr__(self):
        return f"<finite elements of degree {self.degree} on {len(self.mesh.triangles)} triangles, {len(self._places)} values>"

    def _read_source(self, f):
        self._changes, self._has_u = False, False              # does it depend on the time, on u?
        if not _is_function(f):
            self._source = _Given(f, ("t", "x", "y", "u"), "the source")
            return
        n = _arity(f)
        if n not in (2, 3, 4):
            raise ValueError("the source must be a function of x and y, or also of the time t before them, and of u after them")
        if n == 3:
            from ..core.expressions import _var_names
            self._changes = _var_names(f)[0] == "t"
            self._has_u = not self._changes
            g = (lambda t, x, y, u: f(t, x, y)) if self._changes else (lambda t, x, y, u: f(x, y, u))
        elif n == 4:
            self._changes = self._has_u = True
            g = f
        else:
            g = lambda t, x, y, u: f(x, y)
        self._source = _Given(g, ("t", "x", "y", "u"), "the source")
        self._source_slopes = self._source.slopes() if self._has_u else None

    def _read_boundary(self, boundary):
        if not isinstance(boundary, dict):
            boundary = {"all": boundary}
        self._conditions = {}
        for name, g in boundary.items():
            self.mesh._named(name)                               # is there such a part?
            if not isinstance(g, _Condition):
                g = _Condition("dirichlet", 1, 0, g)
            if g.kind == "periodic":
                raise ValueError("periodic conditions only work in solve_pde")
            a, b = _real(g.a, "the factor of u"), _real(g.b, "the factor of du/dn")
            if not b and not a:
                raise ValueError("a condition needs u or du/dn")
            value = g.g
            changes = _is_function(value) and _arity(value) == 3
            if changes:
                value = _Given(value, ("t", "x", "y"), f"the condition for {name!r}")
            else:
                plain = _Given(value, ("x", "y"), f"the condition for {name!r}")
                value = lambda t, x, y, plain=plain: plain(x, y)
            self._conditions[name] = a, b, value, changes
        self._moving_edge = any(c[3] for c in self._conditions.values())

    def _condition(self, edge):
        """(a, b, g, changes) with a*u + b*du/dn = g(t, x, y) on this side."""
        for name in (*self.mesh._pieces[self.mesh._sides[edge][0]].names, "all"):
            if name in self._conditions:
                return self._conditions[name]
        return 0.0, 1.0, lambda t, x, y: 0.0, False

    def _ready(self):
        """Number the nodes, and see where u is given."""
        mesh, middle = self.mesh, {}
        self._table, self._bends = _TABLES[self.degree], mesh._bent() if self.degree == 2 else {}
        self._places, self._nodes = list(mesh.points), []
        for t in mesh.triangles:
            row = list(t)
            if self.degree == 2:
                for i, j in _EDGES:
                    a, b = t[i], t[j]
                    if (b, a) not in middle:
                        middle[a, b] = len(self._places)
                        self._places.append(mesh._middle(a, b) if (a, b) in mesh._sides else
                                            tuple((p + q) / 2 for p, q in zip(mesh.points[a], mesh.points[b])))
                    row.append(middle.get((b, a), middle.get((a, b))))
            self._nodes.append(row)
        self._given = {}                                         # node: g(t, x, y), where u is known
        for a, b in mesh._sides:
            u, dn, g, _ = self._condition((a, b))
            if not dn:
                for i in (a, b, *([middle[a, b]] if self.degree == 2 else [])):
                    self._given.setdefault(i, (g, u))
        self._free = [i for i in range(len(self._places)) if i not in self._given]
        self._number = {i: k for k, i in enumerate(self._free)}

    def _on_side(self, edge):
        """The nodes on a side of the shape."""
        k = self.mesh._across[edge]
        i = self.mesh.triangles[k].index(edge[0])
        return (*edge, self._nodes[k][3 + i]) if self.degree == 2 else edge

    def _corners(self, k):
        return [self.mesh.points[i] for i in self.mesh.triangles[k]]

    def _known(self, t=0.0):
        """{node: value} where u is given, at the time t."""
        return {i: g(t, *self._places[i]) / u for i, (g, u) in self._given.items()}

    # -- the large equations --

    def _edge_terms(self, t, rows=None, F=None):
        """What conditions with du/dn add to the matrix and to the right side."""
        for a, b in self.mesh._sides:
            u, dn, g, _ = self._condition((a, b))
            if not dn:
                continue
            k = self.mesh._across[a, b]
            i, corners, bends, nodes = self.mesh.triangles[k].index(a), self._corners(k), self._bends.get(k, ()), self._nodes[k]
            for s, part in _ON_EDGE:
                w = _on_edge(i, s)
                x, y = _place(corners, bends, w)
                ds = part * hypot(*_along(corners, bends, i, s)) * self._out_factor(x, y) / dn
                shape = [(n, v) for n, v in zip(nodes, _shape(w, self.degree)) if v]
                value = g(t, x, y) * ds if F is not None else 0.0
                for n, v in shape:
                    if value:
                        F[n] += value * v
                    if u and rows is not None:
                        for m, z in shape:
                            rows[n][m] = rows[n].get(m, 0.0) + u * ds * v * z

    def _out_factor(self, x, y):
        """du/dn times this is what flows in."""
        a = self._coefficients.a(x, y)
        return a if isinstance(a, float) else 1.0

    def _assembled(self, U=None):
        """(rows, right side) of all nodes, for one step of Newton's method from U if the source depends on u."""
        n, C = len(self._places), self._coefficients
        rows, F = [{} for _ in range(n)], [0.0] * n
        for k, nodes in enumerate(self._nodes):
            if self._has_u:
                values = [U[i] for i in nodes]
                here = [sum(a * b for a, b in zip(values, shape)) for _, _, shape, _ in self._table.at]
                corners, bends = self._corners(k), self._bends.get(k, ())
                bent = [self._source_slopes(0.0, *_place(corners, bends, w), u)[0][3] for (w, *_), u in zip(self._table.at, here)]
                source = lambda q, x, y: self._source(0.0, x, y, here[q]) - bent[q] * here[q]
                more = lambda q: -bent[q]
            else:
                source, more = lambda q, x, y: self._source(0.0, x, y, 0.0), lambda q: 0.0
            A, f = _element(self._corners(k), self._bends.get(k, ()), self._table, C, source, more, self.degree)
            for i, row, v in zip(nodes, A, f):
                F[i] += v
                mine = rows[i]
                for j, a in zip(nodes, row):
                    mine[j] = mine.get(j, 0.0) + a
        self._edge_terms(0.0, rows, F)
        return rows, F

    def _mass(self, weight=None):
        """The rows of the matrix with the integrals of weight*(function i)*(function j)."""
        rows = [{} for _ in self._places]
        for k, nodes in enumerate(self._nodes):
            corners, bends = self._corners(k), self._bends.get(k, ())
            A = [[0.0] * len(nodes) for _ in nodes]
            for w, part, shape, _ in self._table.at:
                dV = part * _weights_slopes(corners, bends, w)[0] / 2
                if weight is not None:
                    c = weight(*_place(corners, bends, w))
                    if c <= 0:
                        raise ValueError("capacity must be above 0")
                    dV *= c
                for i, v in enumerate(shape):
                    v *= dV
                    row = A[i]
                    for j, z in enumerate(shape):
                        row[j] += v * z
            for i, row in zip(nodes, A):
                mine = rows[i]
                for j, a in zip(nodes, row):
                    mine[j] = mine.get(j, 0.0) + a
        return rows

    def _inner(self, rows):
        """Only the rows and columns of the nodes where u isn't given."""
        number = self._number
        return SparseMatrix._make([{number[j]: v for j, v in rows[i].items() if j in number and v} for i in self._free], (len(self._free),) * 2, True)

    def _solver(self, A, symmetric, once=False):
        """A function that solves A x = b for lists. Taking A apart is slow, but then each solution is quick."""
        if symmetric and A.shape[0] > (2500 if once else 12000):
            M = Multigrid(A)

            def solve(b):
                s = M.solve(b, precision=11, steps=400)
                if not s.converged:
                    raise ArithmeticError("the equations are too hard to solve")
                return [float(v) for v in s.x]
            return solve
        return SparseLU(A)._solve

    def _solve_once(self, U):
        """The solution of the linear equations, or a step of Newton's method from U."""
        rows, F = self._assembled(U)
        known = self._known()
        out = [known.get(i, 0.0) for i in range(len(self._places))]
        if not self._free:
            return out
        b = [F[i] - sum(v * out[j] for j, v in rows[i].items() if j in known) for i in self._free]
        A = self._inner(rows)
        floating = not known and not any(c[0] for c in self._conditions.values()) and self._coefficients.c.constant == 0.0 and not self._has_u
        if floating:                                             # only the slopes of u are given, so u + 1 is a solution too
            size = sum(map(abs, b))
            if abs(sum(b)) > 1e-8 * size + 1e-14 and self._coefficients.b is None:
                raise ValueError("there is no solution: u is given nowhere, and what comes in isn't what goes out. Use heat() to see it grow, or give u somewhere")
            keep = A._rows[0].get(0, 1.0)
            A = SparseMatrix._make([{0: keep}] + [{j: v for j, v in row.items() if j} for row in A._rows[1:]], A.shape, True)
            b = [0.0] + b[1:]
        try:
            x = self._solver(A, self._coefficients.symmetric, True)(b)
        except ZeroDivisionError:
            raise ZeroDivisionError("this problem has no solution, or many") from None
        for i, v in zip(self._free, x):
            out[i] = v
        if floating:                                             # the one with the average 0
            some = FiniteElementSolution(self, out)
            middle = float(some.integral()) / float(FiniteElementSolution(self, [1.0] * len(out)).integral())
            out = [v - middle for v in out]
        return out

    def _with_mesh(self, mesh):
        """The same problem on another mesh."""
        new = object.__new__(FiniteElements)
        new.__dict__.update(self.__dict__)
        new.mesh = mesh
        new._ready()
        return new

    def _estimate(self, U):
        """(the squared error of each triangle, the squared size of the slopes)."""
        def edge_flux(edge, x, y, u):
            a, b, g, _ = self._condition(edge)
            return None if not b else (g(0.0, x, y) - a * u) / b * self._out_factor(x, y)
        errors = _errors(self.mesh, self._bends, self._nodes, U, self.degree, self._coefficients, lambda x, y, u: self._source(0.0, x, y, u), edge_flux)
        size, solution = 0.0, FiniteElementSolution(self, U)
        for k in range(len(self._nodes)):
            corners, bends = self._corners(k), self._bends.get(k, ())
            for w, part, _, _ in self._table.at:
                u, v = solution._slopes(k, w)
                a0, a1, a2, a3 = self._coefficients.matrix(*_place(corners, bends, w))
                size += part * _weights_slopes(corners, bends, w)[0] / 2 * (u * (a0 * u + a1 * v) + v * (a2 * u + a3 * v))
        return errors, size

    def solve(self, error=None, start=0, most=20000):
        """The solution, if nothing changes with time.

        Parameters
        ----------
        error : number, optional
            How wrong the slopes may be, such as 0.01 for 1 %. Then triangles where the error is large are cut, again and again. Without it, the mesh stays as it is.
        start : number or function, optional
            Where Newton's method begins, if the source depends on u. Another start can lead to another solution.
        most : int, optional
            The most values that it may use.

        Returns
        -------
        FiniteElementSolution
            u, which you can call.

        Raises
        ------
        ValueError
            If the source depends on the time, or there is no solution since more comes in than goes out.
        ArithmeticError
            If the error doesn't get small enough, or Newton's method doesn't settle down.

        Examples
        --------
        >>> u = FiniteElements([(0, 0), (1, 0), (0, 1)], source=1).solve(error=0.002)
        >>> u.error < 0.002
        True
        """
        if self._changes or self._moving_edge:
            raise ValueError("something here depends on the time, so use heat() or waves()")
        if error is not None:
            error = _positive(error, "error")
        most, P, before = _count(most, "most"), self, _Given(start, ("x", "y"), "start")
        while True:
            U = P._settled(before) if self._has_u else P._solve_once(None)
            errors, size = P._estimate(U)
            total = sum(errors)
            solution = FiniteElementSolution(P, U, (total / (size + total)) ** 0.5 if total else 0.0, errors)
            if error is None or total <= error ** 2 * (size + total):
                return solution
            if len(P._places) >= most:
                raise ArithmeticError(f"with {len(P._places)} values, the slopes are still about {solution.error * 100:.2} % wrong. Allow a larger error or a larger most")
            order, part, chosen = sorted(range(len(errors)), key=lambda k: -errors[k]), 0.0, []
            for k in order:                                      # the few that make up most of the error
                chosen.append(k)
                part += errors[k]
                if part >= 0.6 * total:
                    break
            P, before = P._with_mesh(P.mesh._refined(chosen)[0]), solution._near

    def _settled(self, start):
        """Newton's method."""
        known = self._known()
        U = [known[i] if i in known else start(*p) for i, p in enumerate(self._places)]
        last = None
        for _ in range(40):
            new = self._solve_once(U)
            step, size = max(abs(a - b) for a, b in zip(U, new)), max(map(abs, new)) + 1e-300
            if last is not None and step > 1e6 * (last + size) or step != step:
                break
            U, last = new, step
            if step <= 1e-11 * size:
                return U
        raise ArithmeticError("Newton's method doesn't settle down. Maybe there is no solution, or it needs a better start")

    def _start(self, f, what):
        """The values of a number or function at the nodes."""
        if isinstance(f, FiniteElementSolution):
            if f._problem is self or f._problem._places == self._places:
                return list(f._values)
            f = f._near
        else:
            f = _Given(f, ("x", "y"), what)
        return [f(*p) for p in self._places]

    # -- with time --

    def heat(self, start, time, error=0.001, most=5000):
        """How u changes with time: capacity du/dt = div(conduct grad u) - flow . grad u - absorb u + source.

        Parameters
        ----------
        start : number, function of x and y, or FiniteElementSolution
            u at the time 0.
        time : number
            How long.
        error : number, optional
            How wrong the steps in time may make u, compared with its largest value. The error from the triangles isn't in this.
        most : int, optional
            The most steps.

        Returns
        -------
        FiniteElementMotion
            u(t, x, y).

        Raises
        ------
        ArithmeticError
            If it needs too many steps, for example because u goes to infinity.

        Examples
        --------
        >>> problem = FiniteElements(TriangleMesh.rectangle(columns=8))
        >>> u = problem.heat(lambda x, y: sin(pi()*x)*sin(pi()*y), 0.1)
        >>> round(u(0.1, 0.5, 0.5), 3), round(exp(-2*pi()**2*0.1), 3)
        (0.139, 0.139)
        """
        return _heat(self, self._start(start, "start"), _positive(time, "the time"), _positive(error, "error"), _count(most, "most"))

    def waves(self, start, time, push=0, error=0.001, damping=0):
        """How u swings: capacity (d2u/dt2 + damping du/dt) = div(conduct grad u) - absorb u + source. The speed of the waves is sqrt(conduct/capacity).

        Parameters
        ----------
        start : number, function of x and y, or FiniteElementSolution
            u at the time 0.
        time : number
            How long.
        push : number, function of x and y, or FiniteElementSolution, optional
            du/dt at the time 0.
        error : number, optional
            How wrong the steps in time may make u, compared with its largest value. The error from the triangles isn't in this.
        damping : number, optional
            How fast the swings die out.

        Returns
        -------
        FiniteElementMotion
            u(t, x, y).

        Raises
        ------
        ValueError
            If there is a flow.
        ArithmeticError
            If the steps don't get exact enough. The start may have jumps then.

        Examples
        --------
        >>> problem = FiniteElements(TriangleMesh.rectangle(columns=8))
        >>> u = problem.waves(lambda x, y: sin(pi()*x)*sin(pi()*y), 1)
        >>> round(u(1, 0.5, 0.5), 2), round(cos(sqrt(2)*pi()), 2)
        (-0.27, -0.27)
        """
        if self._coefficients.b is not None:
            raise ValueError("waves can't have a flow")
        damping = _real(damping, "damping")
        if damping < 0:
            raise ValueError("damping must be 0 or more")
        return _waves(self, self._start(start, "start"), self._start(push, "push"), _positive(time, "the time"), _positive(error, "error"), damping)

    def vibrations(self, count=6):
        """The lowest tones of a drum: numbers k and functions u with -div(conduct grad u) + absorb u = k capacity u.

        Parameters
        ----------
        count : int, optional
            How many.

        Returns
        -------
        list
            Pairs (k, u), the lowest k first. The integral of capacity*u**2 is 1.

        Raises
        ------
        ValueError
            If there is a flow or a source, or a value on the edge isn't 0.

        Notes
        -----
        The drum swings like cos(sqrt(k)*t). In quantum mechanics k is an energy, and absorb is the potential. The numbers are a bit too high, and get lower with smaller triangles.

        Examples
        --------
        >>> tones = FiniteElements(TriangleMesh.rectangle(columns=8)).vibrations(3)
        >>> [round(k/pi()**2, 2) for k, u in tones]
        [2, 5.01, 5.01]
        """
        count = _count(count, "count")
        if not self._coefficients.symmetric:
            raise ValueError("this needs a symmetric problem, without a flow")
        if self._source.constant != 0.0 or any(self._known().values()):
            raise ValueError("vibrations need a problem without a source, and with 0 where u is given")
        if count > len(self._free) // 2:
            raise ValueError(f"this mesh is too rough for {count} vibrations")
        return [(_out(k, 12), FiniteElementSolution(self, U)) for k, U in _vibrations(self, count)]
