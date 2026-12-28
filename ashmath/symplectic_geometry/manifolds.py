"""Symplectic forms that change from place to place."""

from itertools import combinations

from ..core.expressions import _arity, _call, _diff, _Formula, _K, _put, _simplify, _var_names, Expr
from ..core.matrix import inverse, Matrix
from ..core.num import Num
from ..core.vector import _is_function, Vector
from ..calculus.float_code import _outputs
from ..calculus.vector_calculus import VectorField
from ..differential_equations.ode import solve_ode
from ..geometry.forms import differentials, DifferentialForm, exterior_derivative, interior_product, potential, wedge
from ..linear_algebra.subspaces import _independent_subset
from ..physics.hamiltonian import _is_zero, _trees, _written
from ..physics.lagrangian import _solved
from ..tensors.fields import _scalar, TensorField
from .spaces import SymplecticSpace

__all__ = ["SymplecticManifold"]


def _sum(parts):
    out = None
    for p in parts:
        out = p if out is None else out + p
    return out


def _field(V, n):
    if isinstance(V, VectorField):
        V = TensorField(V)
    if not isinstance(V, TensorField):
        if not _is_function(V):
            raise TypeError("a vector field must be a function of the coordinates that returns a list")
        V = TensorField(V, "u")
    if V.positions != "u" or V.dimension != n:
        raise ValueError(f"this needs a vector field with {n} parts")
    return V


def _places(names, count=12):
    """Some points to try things at."""
    n = len(names)
    return [[Num((37 * k + 53 * i) % 97 + 20) / 61 for i in range(n)] for k in range(1, count + 1)]


class SymplecticManifold:
    """A space with a symplectic form ω: a closed form of degree 2 that is nowhere degenerate. Every function on it is the energy of a motion.

    Parameters
    ----------
    form : DifferentialForm or function
        The form, such as ``dx*dy``, or a function of the coordinates that returns its antisymmetric matrix.

    Raises
    ------
    ValueError
        If the form isn't of degree 2, isn't closed, or is degenerate everywhere.

    See Also
    --------
    SymplecticSpace : One form for the whole space.
    Hamiltonian : Mechanics with coordinates and momenta, where ω is the standard form.
    differentials : Makes dx, dy and so on.
    MomentPolytope : Manifolds with as many symmetries as possible.

    Notes
    -----
    The motion X of a function H is the vector field with ω(X, .) = dH. For ``dq*dp`` those are Hamilton's equations, and the bracket of f and g is
    ω(X_f, X_g), the same as `poisson_bracket`. Names after the coordinates in a function are constants.

    Only one set of coordinates is used, so a sphere is without its poles.

    Examples
    --------
    >>> S = SymplecticManifold.sphere()
    >>> S
    <symplectic manifold with the form sin(theta)*dtheta*dphi>
    >>> S.vector_field(lambda theta: cos(theta))          # the height turns the sphere around its axis
    lambda theta, phi: Vector(0, 1)
    >>> S.darboux_coordinates()
    [(lambda theta, phi: phi, lambda theta, phi: cos(theta))]

    A particle in a magnetic field B: the form knows about the field, and the energy is only p**2/2:

    >>> dx, dy, du, dv = differentials("x, y, u, v")
    >>> M = SymplecticManifold(dx*du + dy*dv + 3*dx*dy)
    >>> M.bracket(lambda u: u, lambda v: v)
    lambda x, y, u, v: -3
    """

    def __init__(self, form):
        if not isinstance(form, DifferentialForm):
            form = DifferentialForm(form)
        if form.degree != 2:
            raise ValueError(f"a symplectic form has the degree 2, not {form.degree}")
        if not form.is_closed():
            raise ValueError("a symplectic form must be closed, and the exterior derivative of this one isn't 0")
        if form.dimension % 2:
            raise ValueError("a symplectic form needs an even number of coordinates")
        self.form = form
        n = form.dimension
        self._matrix = [[_K(0) if i == j else form[i, j].tree for j in range(n)] for i in range(n)]
        top = self.volume_form()
        if top.is_zero():
            raise ValueError("this form is degenerate, so it isn't symplectic")

    # ---- well-known ones ----

    @classmethod
    def cotangent(cls, coordinates):
        """The space of coordinates and momenta: ``cotangent("x, y")`` has x, y, p_x, p_y and the form dx*dp_x + dy*dp_y."""
        names = [name.strip() for name in coordinates.split(",")]
        d = differentials(", ".join(names + ["p_" + name for name in names]))
        return cls(_sum(d[k] * d[k + len(names)] for k in range(len(names))))

    @classmethod
    def sphere(cls, radius=1):
        """A sphere with its area as the form, in the angles theta (from the north pole) and phi."""
        r = Num(radius)
        if not r.is_real() or r <= 0:
            raise ValueError("the radius must be above 0")
        dtheta, dphi = differentials("theta, phi")
        theta = Expr("x", 0)
        return cls(_Formula(_simplify(_K(r * r) * _call("sin", theta)), ["theta", "phi"]) * dtheta * dphi)

    @classmethod
    def projective(cls, n=1):
        """The complex projective space of dimension n with the Fubini-Study form, in the coordinates x1, y1, x2, y2, ... with z1 = x1 + i*y1.

        A complex line in it has the area pi."""
        if not isinstance(n, int) or not 1 <= n <= 4:
            raise ValueError("n must be a whole number from 1 to 4")
        names = ["x", "y"] if n == 1 else [f"{c}{k}" for k in range(1, n + 1) for c in "xy"]
        d, x = differentials(", ".join(names)), [Expr("x", k) for k in range(2 * n)]

        def by(t, w):
            return _Formula(_simplify(t), names) * w
        size = _sum(v**2 for v in x) + 1
        inside = _sum(by(x[k], d[k]) for k in range(2 * n))
        around = _sum(by(x[k], d[k + 1]) - by(x[k + 1], d[k]) for k in range(0, 2 * n, 2))
        plain = _sum(d[k] * d[k + 1] for k in range(0, 2 * n, 2))
        return cls(by(1 / size, plain) - by(1 / size**2, wedge(inside, around)))

    @classmethod
    def half_plane(cls):
        """The hyperbolic plane with its area as the form, dx*dy/y**2 for y > 0."""
        dx, dy = differentials("x, y")
        return cls(_Formula(1 / Expr("x", 1)**2, ["x", "y"]) * dx * dy)

    # ---- the form ----

    def __repr__(self):
        return f"<symplectic manifold with the form {repr(self.form).partition(': ')[2]}>"

    def __eq__(self, other):
        return self.form == other.form if isinstance(other, SymplecticManifold) else NotImplemented

    __hash__ = None

    @property
    def coordinates(self):
        """The names of the coordinates."""
        return self.form.coordinates

    @property
    def dimension(self):
        """How many coordinates there are. It is even."""
        return self.form.dimension

    @property
    def _names(self):
        return list(self.form.names)

    def volume_form(self):
        """Liouville's volume: ω used n times and divided by n!, for 2n coordinates. Every motion keeps it."""
        out, n = self.form, self.dimension // 2
        for k in range(2, n + 1):
            out = wedge(out, self.form) / k
        return out

    def at(self, *point):
        """The form at a point, as a SymplecticSpace."""
        values = self.form(*point)
        n = self.dimension
        return SymplecticSpace([[values[i, j] for j in range(n)] for i in range(n)])

    def _read(self, f, what="the function"):
        """(formula of f, all names)."""
        (tree,), names = _trees([f], self._names, what)
        return tree, names

    # ---- motions ----

    def _motion(self, tree, names):
        """The formulas of the vector field X with ω(X, .) = dH."""
        n = self.dimension
        rows = [[self._matrix[i][j] for i in range(n)] + [_diff(tree, {}, j)] for j in range(n)]
        out = _solved(len(names), rows, names)
        if out is None:
            raise ValueError("this form is degenerate")
        return out

    def vector_field(self, H):
        """The motion that belongs to a function H, as a VectorField. It keeps ω and H."""
        tree, names = self._read(H)
        return VectorField(*[_written(t, names) for t in self._motion(tree, names)])

    def bracket(self, f, g):
        """The Poisson bracket of two functions: how fast f changes in the motion of g."""
        (a, b), names = _trees([f, g], self._names, "the function")
        out = _K(0)
        for k, t in enumerate(self._motion(b, names)):
            out = out + _diff(a, {}, k) * t
        return _written(out, names)

    def flow(self, H, start, t0=0, precision=15, **constants):
        """The motion of H from a starting point: an ODESolution, which you can call with a time. Constants of H need a value, like m=2."""
        tree, names = self._read(H)
        n = self.dimension
        missing = [name for name in names[n:] if name not in constants]
        if missing or len(constants) != len(names) - n:
            raise ValueError(f"give the value of {', '.join(missing)}" if missing else f"there are only the constants {', '.join(names[n:]) or 'none'}")
        start, values = [Num(v) for v in start], [Num(constants[name]) for name in names[n:]]
        if len(start) != n:
            raise ValueError(f"the starting point needs {n} numbers")
        fields = [_Formula(t, names) for t in self._motion(tree, names)]

        def slopes(t, *x):
            return Vector([f(*x, *values) for f in fields])
        slopes._names = ["t"] + names[:n]
        return solve_ode(slopes, t0, start, precision=precision)

    def is_symplectic_field(self, V):
        """Does the flow of this vector field keep ω?"""
        inside = interior_product(_field(V, self.dimension), self.form)
        return inside.is_closed()

    def hamiltonian(self, V):
        """The function whose motion is this vector field, up to a constant.

        A ValueError if the field doesn't keep ω. If it does and there is still no function without jumps, as for a shift around a torus, the answer has jumps."""
        inside = interior_product(_field(V, self.dimension), self.form)
        if not inside.is_closed():
            raise ValueError("the flow of this field doesn't keep the symplectic form, so it isn't the motion of a function")
        if inside.is_zero():
            return _written(_K(0), self._names)
        return potential(inside)

    def moment_map(self, *fields):
        """The moment map of some symmetries: for each vector field the function whose motion it is.

        If the fields are the motions of a group, these functions stay the same in every motion with that symmetry (Noether's theorem). Each is only known up to
        a constant."""
        if not fields:
            raise ValueError("give the vector field of each symmetry")
        return [self.hamiltonian(V) for V in fields]

    # ---- maps and subspaces ----

    def is_symplectic_map(self, f, other=None):
        """Does a map keep the form?

        f gives a point of this manifold for each point of ``other``, or of this one if you leave that out."""
        target = self if other is None else other
        try:
            return _same(self.form.pullback(f, target.dimension), target.form)
        except ValueError as error:
            raise ValueError(f"f must give {self.dimension} coordinates from {target.dimension}: {error}") from None

    def kind(self, f):
        """What a curve or surface in the manifold is: "isotropic", "coisotropic", "Lagrangian", "symplectic" or "mixed", as for SymplecticSpace.kind.

        f gives its points from as many numbers as it has dimensions. ω is worked out as a formula on it, and the rest at some points."""
        n, names = _arity(f), _var_names(f)
        trees, _ = _outputs_of(f, self.dimension)
        flat = n < 2 or self.form.pullback(f).is_zero()
        found = set()
        for x in _places(names):
            try:
                point = [Num(_Formula(t, names)(*x)) for t in trees]
                tangents = [Vector([Num(_Formula(_diff(t, {}, k), names)(*x)) for t in trees]) for k in range(n)]
                if len(_independent_subset(tangents)) == n:
                    found.add(self.at(*point).kind(*tangents))
            except (ArithmeticError, ValueError):
                continue
        if not found:
            raise ValueError("f has no tangent directions at the points that were tried. Does it use all of its variables?")
        if flat:
            return "Lagrangian" if 2 * n == self.dimension else "isotropic"
        return found.pop() if len(found) == 1 else "mixed"

    def reduced(self, moments, chart, values=None):
        """The space that is left after a symmetry is used up (Marsden and Weinstein).

        Parameters
        ----------
        moments : function or list
            The moment map of the symmetries.
        chart : function
            Gives a point with these moments for each point of the new space. It must cross each path of the symmetry only once.
        values : number or list, optional
            The values of the moments on the chart. If you leave them out, they only have to be constant there.

        Returns
        -------
        SymplecticManifold
            The new space, in the variables of the chart. It has two dimensions less for each symmetry.

        Raises
        ------
        ValueError
            If the moments aren't constant on the chart, or the dimensions don't fit.

        Examples
        --------
        The points of a sphere in four dimensions, up to a common turn in both planes, are an ordinary sphere with the radius 1/2 and the form
        sin(a)/4*da*db:

        >>> dx, dy, du, dv = differentials("x, y, u, v")
        >>> M = SymplecticManifold(dx*dy + du*dv)
        >>> M.reduced(lambda x, y, u, v: (x**2 + y**2 + u**2 + v**2)/2,
        ...           lambda a, b: [cos(a/2), 0, sin(a/2)*cos(b), sin(a/2)*sin(b)], 0.5)
        <symplectic manifold with the form sin(a/2)*cos(a/2)/2*da*db>
        """
        moments = list(moments) if isinstance(moments, (list, tuple)) else [moments]
        wanted = [None] * len(moments) if values is None else [Num(v) for v in (values if isinstance(values, (list, tuple, Vector)) else [values])]
        if len(wanted) != len(moments):
            raise ValueError("give one value for each moment")
        for a, b in combinations(moments, 2):
            if not _is_zero(_trees([self.bracket(a, b)], self._names, "the bracket")[0][0], len(self._names)):
                raise ValueError("the symmetries must commute: the bracket of two moments isn't 0")
        n, names = _arity(chart), _var_names(chart)
        if n != self.dimension - 2 * len(moments):
            raise ValueError(f"the chart must have {self.dimension - 2 * len(moments)} variables: two less for each moment")
        trees, _ = _outputs_of(chart, self.dimension)
        for f, value in zip(moments, wanted):
            tree, own = self._read(f, "the moment")
            if len(own) > self.dimension:
                raise ValueError("a moment must not have constants here")
            on = _simplify(_put(tree, trees, {}))
            if not all(_is_zero(_diff(on, {}, k), n) for k in range(n)):
                raise ValueError("the moments must be constant on the chart")
            if value is not None and not _is_zero(on - _K(value), n):
                raise ValueError(f"the moment isn't {value} on the chart")
        form = self.form.pullback(chart)
        if not isinstance(form, DifferentialForm) or form.is_zero():
            raise ValueError("the form is 0 on the chart, so the chart goes along the symmetry")
        return SymplecticManifold(form)

    # ---- Darboux ----

    def darboux_coordinates(self):
        """Coordinates in which ω is the standard form dQ1*dP1 + dQ2*dP2 + ...: a list of pairs (Q, P) of functions.

        They always exist near each point (Darboux's theorem). Formulas are found if half of the coordinates can be kept as the Q: the form must not
        have a part between two of the others. If the form has only constant numbers in it, that isn't needed. Otherwise a ValueError."""
        n, names = self.dimension, self._names
        best = None
        for kept in combinations(range(n), n // 2):
            rest = [k for k in range(n) if k not in kept]
            if any(not _is_zero(self._matrix[a][b], len(names)) for a, b in combinations(rest, 2)):
                continue
            try:
                found = self._with_kept(kept, rest)
            except (ValueError, ArithmeticError):
                continue
            size = sum(len(P.text) for _, P in found)
            if best is None or size < best[0]:
                best = size, found
        if best is not None:
            return best[1]
        if all(t.op == "c" for row in self._matrix for t in row):
            basis = SymplecticSpace([[t.args[0] for t in row] for row in self._matrix]).darboux_basis()
            rows = inverse(Matrix.from_columns(*basis)).entries
            flat = [_written(_sum(_K(c) * Expr("x", k) for k, c in enumerate(row)), names) for row in rows]
            return list(zip(flat[:n // 2], flat[n // 2:]))
        raise ValueError("no formula for Darboux coordinates was found")

    def _with_kept(self, kept, rest):
        """The coordinates in kept as the Q, and a P for each."""
        n, names = self.dimension, self._names
        d = differentials(", ".join(names[:n]))
        order = rest + list(kept) + list(range(n, len(names)))         # for the integral over the rest, the kept ones are constants
        moved = [names[k] for k in order]
        back = [order.index(k) for k in range(len(names))]
        trees = []
        for q in kept:
            slopes = [_put(self._matrix[q][k], [Expr("x", j) for j in back], {}) for k in rest]
            w = DifferentialForm(_listed(slopes, moved))
            P = _K(0) if w.is_zero() else potential(w).tree
            trees.append(_put(P, [Expr("x", k) for k in order], {}))

        def slope(t):
            return exterior_derivative(_scalar(_Formula(t, names), n))
        left = self.form - _sum(wedge(d[q], slope(t)) for q, t in zip(kept, trees))
        if not left.is_zero():                                        # it depends only on the kept ones, and is closed
            more = potential(left)
            trees = [t - more[q].tree for q, t in zip(kept, trees)]
            left = self.form - _sum(wedge(d[q], slope(t)) for q, t in zip(kept, trees))
            if not left.is_zero():
                raise ValueError("no formula")
        return [(_written(Expr("x", q), names), _written(t, names)) for q, t in zip(kept, trees)]


def _listed(trees, names):
    """A function of these names that returns a list of formulas."""
    def f(*x):
        return [_put(t, list(x), {}) for t in trees]
    f._names = list(names)
    return f


def _outputs_of(f, count):
    trees = _outputs(f, _arity(f))
    if trees is None or len(trees) != count:
        raise ValueError(f"the function must return {count} formulas")
    return trees, _var_names(f)


def _same(a, b):
    """Are two forms equal? Coordinates may have other names."""
    if not isinstance(a, DifferentialForm) or a.dimension != b.dimension:
        return False
    n = a.dimension
    names = list(a.names) + [c for c in b.names[n:] if c not in a.names]
    for i, j in combinations(range(n), 2):
        other = _put(b[i, j].tree, [Expr("x", k) for k in range(n)] + [Expr("x", names.index(c)) for c in b.names[n:]], {})
        if not _is_zero(a[i, j].tree - other, len(names)):
            return False
    return True
