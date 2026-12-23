"""Metrics: lengths, covariant derivatives, curvature and geodesics."""

from ..core.state import _tracing
from ..core.num import Num
from ..core.expressions import Expr, _as_expr, _build_term, _call, _Formula
from ..core.matrix import Matrix
from ..core.vector import Vector, _vector_function_of
from ..calculus.vector_calculus import VectorField
from ..differential_equations.ode import solve_ode
from .fields import (
    TensorField, _add_to, _answer, _as_field, _plain, _slopes, _together, _values, _written_out)
from .quotients import _put, _Ring
from .tensor import _indices, _place

__all__ = ["Metric"]


class Metric:
    """The metric of a surface or space, which says how long small steps are.
    Give a function that returns its matrix:

        sphere = Metric(lambda theta, phi: [[1, 0], [0, sin(theta)**2]])
        sphere = Metric(lambda theta, phi: [1, sin(theta)**2])      # only the diagonal

    Variables after the coordinates are constants, like the mass M here:

        Metric(lambda t, r, theta, phi, M:
               [-(1 - 2*M/r), 1/(1 - 2*M/r), r**2, r**2*sin(theta)**2])

    For a surface given by its points, or for other coordinates:

        Metric.from_map(lambda theta, phi: [sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta)])

    All answers are formulas:

        g.christoffel()                  # the Christoffel symbols
        g.riemann(), g.ricci()           # curvature
        g.scalar_curvature()             # for a surface, twice the Gaussian curvature
        g.einstein(), g.weyl(), g.kretschmann()
        g.covariant_derivative(T)        # of a TensorField or a function
        g.raise_index(T, 0), g.lower_index(T, 0)
        g.gradient(f), g.divergence(V), g.laplacian(f)
        g.tensor(), g.inverse()          # the metric with its indices down, or up
        g.det(), g.volume_element()
        g(1, 2)                          # its Matrix at a point
        g.geodesic(start, velocity)      # the straightest path, as numbers
        g.parallel_transport(v, path)

    The coordinates are taken to be real. The signs are those of Misner, Thorne and
    Wheeler: spheres have positive curvature, and riemann()[i, j, k, l] starts
    with the derivative by k of christoffel()[i, j, l].
    """

    def __init__(self, f):
        if isinstance(f, TensorField):
            if f.positions != "dd":
                raise ValueError('a metric is a tensor field with both indices down, "dd"')
            f = f._as_function()
        shape, trees, names = _written_out(f, "Metric")
        if len(shape) == 1:                                # only the diagonal
            n = shape[0]
            trees = [trees[i] if i == j else _as_expr(0) for i in range(n) for j in range(n)]
        elif len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError("a metric needs a square matrix, or a list for its diagonal")
        n = shape[0]
        if n > len(names):
            raise ValueError(f"a {n} x {n} metric needs {n} coordinates, but the function takes "
                             f"{len(names)} variable{'s' if len(names) > 1 else ''}")
        if len(set(names)) != len(names):
            raise ValueError("the variables need different names")
        ring = _Ring(len(names), trees)
        self._setup(TensorField._make(n, names, "dd", ring,
                                      {i: ring.quotient(t) for i, t in zip(_indices((n, n)), trees)}))

    def _setup(self, field):
        self._g, self._known = field, {}
        for (i, j), q in field._parts.items():
            if field._parts.get((j, i), field._ring.zero) != q:
                raise ValueError("a metric must be symmetric")
        self._up = self._invert()

    @staticmethod
    def from_map(f, coordinates=None):
        """The metric of the points f(u, v, ...), in ordinary flat space.

            Metric.from_map(lambda r, phi: [r*cos(phi), r*sin(phi)])        # polar coordinates
            Metric.from_map(lambda u, v, a: [u, v, a*u*v], coordinates=2)   # a is a constant

        All variables of f are coordinates, unless you say how many are.
        """
        shape, trees, names = _written_out(f, "Metric.from_map")
        if len(shape) != 1:
            raise ValueError("the function must return the coordinates of a point, like [x, y, z]")
        n = len(names) if coordinates is None else coordinates
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(names):
            raise ValueError(f"coordinates must be a whole number from 1 to {len(names)}")
        ring = _Ring(len(names), trees)
        steps = [[ring.slope(ring.quotient(t), k) for k in range(n)] for t in trees]
        parts = {}
        for i, j in _indices((n, n)):
            total = ring.zero
            for row in steps:
                total = total + row[i] * row[j]
            parts[i, j] = total
        g = object.__new__(Metric)
        g._setup(TensorField._make(n, names, "dd", ring, parts))
        return g

    # ---- looking inside ----

    @property
    def dimension(self):
        return self._g.dimension

    @property
    def names(self):
        """The names of all the variables: the coordinates, then the constants."""
        return self._g.names

    @property
    def coordinates(self):
        """The names of the coordinates."""
        return self._g.coordinates

    @property
    def constants(self):
        """The names of the variables that are constants."""
        return self._g.constants

    def __getitem__(self, index):
        return self._g[index]

    def __call__(self, *x):
        return Matrix(self._g(*x))

    def __repr__(self):
        return repr(self._g).replace("Tensor(", "Matrix(", 1)

    __str__ = __repr__

    def __eq__(self, other):
        return self._g == other._g if isinstance(other, Metric) else NotImplemented

    __hash__ = None

    def tensor(self):
        """The metric as a TensorField, with both indices down."""
        return self._g

    def inverse(self):
        """The inverse metric, as a TensorField with both indices up."""
        return self._up

    def det(self):
        """The determinant of the matrix."""
        return _Formula(self._g._ring.formula(self._det), self.names)

    def volume_element(self):
        """sqrt(abs(det)): what to multiply by in an integral over the space.

            sphere.volume_element()       # abs(sin(theta))
        """
        ring = self._g._ring
        n, d, powers, sums = ring.factors(self._det)
        whole = lambda k: abs(k) // 2 * (1 if k > 0 else -1)       # the pairs of factors
        root = ring.written(abs(n), d, [k - 2 * whole(k) for k in powers],
                            [(p, k - 2 * whole(k)) for p, k in sums])
        if not _never_negative(root):
            root = Expr("f", "abs", root)
        factors = {}
        for base, power in ring.product([whole(k) for k in powers],
                                        [(p, whole(k)) for p, k in sums]).values():
            if not (power / 2).is_integer() and not _never_negative(base):
                base = Expr("f", "abs", base)
            _put(factors, base, power)
        _put(factors, _call("sqrt", root), Num(1))
        return _Formula(_build_term((Num(1), Num(1)), factors), self.names)

    def _invert(self):
        """The inverse, by row reduction. Also finds the determinant."""
        n, ring = self.dimension, self._g._ring
        rows = [[self._g._parts.get((i, j), ring.zero) for j in range(n)]
                + [ring.one if i == j else ring.zero for j in range(n)] for i in range(n)]
        self._det = ring.one
        for k in range(n):
            choices = [i for i in range(k, n) if rows[i][k]]
            if not choices:
                raise ValueError("this isn't a metric: its determinant is 0")
            best = min(choices, key=lambda i: (sum(map(bool, rows[i][:n])),
                                               len(rows[i][k].top) + len(rows[i][k].bottom)))
            if best != k:
                rows[k], rows[best] = rows[best], rows[k]
                self._det = -self._det
            pivot = rows[k][k]
            self._det = self._det * pivot
            rows[k] = [c / pivot for c in rows[k]]
            for i in range(n):
                if i != k and rows[i][k]:
                    by = rows[i][k]
                    rows[i] = [c - by * d for c, d in zip(rows[i], rows[k])]
        return _plain(self._g, {(i, j): rows[i][n + j] for i in range(n) for j in range(n)}, "uu")

    def _remember(self, name, make):
        if name not in self._known:
            self._known[name] = make()
        return self._known[name]

    def _with(self, T):
        """(this metric, T), in one ring."""
        T = _as_field(T, self.dimension)
        g, T = _together([self._g, T])
        if g is self._g:
            return self, T
        other = object.__new__(Metric)
        other._setup(g)
        return other, T

    # ---- moving indices ----

    def _move(self, T, place, up):
        me, T = self._with(T)
        place = _place(place, T.rank)
        if T.positions[place] == ("u" if up else "d"):
            raise ValueError(f"index {place} is already {'up' if up else 'down'}")
        rows = {}
        for (i, j), q in (me._up if up else me._g)._parts.items():
            rows.setdefault(j, []).append((i, q))
        out = {}
        for index, q in T._parts.items():
            for i, c in rows.get(index[place], ()):
                _add_to(out, index[:place] + (i,) + index[place + 1:], c * q)
        positions = T.positions[:place] + ("u" if up else "d") + T.positions[place + 1:]
        return _plain(T, out, positions)

    def raise_index(self, T, place=0):
        """T with the index at this place, counted from 0, moved up."""
        return self._move(T, place, True)

    def lower_index(self, T, place=0):
        """T with the index at this place, counted from 0, moved down."""
        return self._move(T, place, False)

    # ---- derivatives ----

    def christoffel(self):
        """The Christoffel symbols of the second kind. [i, j, k] has i up, and j and k
        down. They say how the coordinate directions turn, and are not a tensor."""
        return self._remember("christoffel", self._christoffel)

    def _christoffel(self):
        n, ring = self.dimension, self._g._ring
        slopes = self._remember("slopes", lambda: _slopes(self._g))
        lower = {}
        for l, j, k in _indices((n, n, n)):
            if j <= k:
                total = ring.zero
                for key, sign in (((l, k, j), 1), ((l, j, k), 1), ((j, k, l), -1)):
                    if key in slopes:
                        total = total.__add__(slopes[key], sign)
                if total:
                    lower[l, j, k] = total.times(1, 2)
        self._known["lower"] = lower
        out = {}
        for (i, l), up in self._up._parts.items():
            for (m, j, k), q in lower.items():
                if m == l:
                    _add_to(out, (i, j, k), up * q)
        for (i, j, k), q in list(out.items()):
            out[i, k, j] = q
        return TensorField._make(n, self.names, "udd", ring, out, "Christoffel symbols")

    def covariant_derivative(self, T):
        """The covariant derivative of a TensorField, or of a function. The new
        index, for the direction, comes last and is down: for a vector V,
        [i, k] is the derivative of V[i] along coordinate k.

            g.covariant_derivative(g.tensor()).is_zero()     # True for every metric
        """
        me, T = self._with(T)
        out = _slopes(T)
        turn = me.christoffel()._parts
        for index, q in T._parts.items():
            for place, position in enumerate(T.positions):
                for (i, j, k), c in turn.items():
                    if position == "u" and index[place] == j:
                        _add_to(out, index[:place] + (i,) + index[place + 1:] + (k,), c * q)
                    elif position == "d" and index[place] == i:
                        _add_to(out, index[:place] + (j,) + index[place + 1:] + (k,), -(c * q))
        return _plain(T, out, T.positions + "d")

    def gradient(self, f):
        """The gradient of a function, as a vector field (index up)."""
        return self.raise_index(self.covariant_derivative(self._function(f)))

    def divergence(self, T, place=0):
        """The divergence of a vector field, as a function. For a TensorField with more
        indices, it's taken in the index at this place, and the others are left."""
        T = _as_field(T, self.dimension)
        if not T.rank:
            raise TypeError("divergence needs a vector field")
        place = _place(place, T.rank)
        if T.positions[place] == "d":
            T = self.raise_index(T, place)
        return self.covariant_derivative(T).contract(place, -1)

    def laplacian(self, f):
        """The Laplace operator (Laplace-Beltrami) of a function, or the wave
        operator if the metric has a time.

            sphere.laplacian(lambda theta, phi: cos(theta))      # -2*cos(theta)
        """
        return self.divergence(self.gradient(f))

    def _function(self, f):
        if isinstance(f, (TensorField, VectorField, Metric)):
            raise TypeError("this needs a function that returns one number")
        return f

    # ---- curvature ----

    def _lowered_riemann(self):
        """The Riemann tensor with all indices down."""
        n, ring = self.dimension, self._g._ring
        turn = self.christoffel()._parts
        lower, slopes = self._known["lower"], self._known["slopes"]
        second = {}

        def twice(a, b, c, d):                             # g[a, b] by c, then by d
            key = (min(a, b), max(a, b), min(c, d), max(c, d))
            if key not in second:
                first = slopes.get(key[:3])
                second[key] = ring.slope(first, key[3]) if first else ring.zero
            return second[key]

        out = {}
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for a, (i, j) in enumerate(pairs):
            for k, l in pairs[a:]:
                total = (twice(i, l, j, k) + twice(j, k, i, l)
                         - twice(i, k, j, l) - twice(j, l, i, k)).times(1, 2)
                for m in range(n):
                    for x, y, sign in (((j, k), (i, l), 1), ((j, l), (i, k), -1)):
                        p, q = lower.get((m, min(x), max(x))), turn.get((m,) + y)
                        if p and q:
                            total = total.__add__(p * q, sign)
                if total:
                    for (a1, a2, s), (b1, b2, t) in [(u, v) for u in ((i, j, 1), (j, i, -1))
                                                     for v in ((k, l, 1), (l, k, -1))]:
                        value = total if s * t > 0 else -total
                        out[a1, a2, b1, b2] = out[b1, b2, a1, a2] = value
        return _plain(self._g, out, "dddd")

    def riemann(self):
        """The Riemann curvature tensor. [i, j, k, l] has i up and the rest down.
        It is 0 everywhere exactly when the space is flat.
        lower_index(riemann()) has all of them down."""
        return self._remember("riemann", lambda: self.raise_index(self._lowered()))

    def ricci(self):
        """The Ricci tensor, with both indices down. It is 0 in empty space in
        general relativity."""
        return self._remember("ricci", lambda: self.riemann().contract(0, 2))

    def _scalar(self):
        total = self._g._ring.zero
        for index, q in self.ricci()._parts.items():
            if index in self._up._parts:
                total = total + self._up._parts[index] * q
        return total

    def scalar_curvature(self):
        """The scalar curvature, as a function. For a surface it is twice the
        Gaussian curvature: 2/r**2 for a sphere of radius r."""
        return _answer(_plain(self._g, {(): self._remember("scalar", self._scalar)}, ""))

    def einstein(self):
        """The Einstein tensor, ricci - scalar_curvature * metric / 2, with both
        indices down."""
        def make():
            half = self._remember("scalar", self._scalar).times(1, 2)
            return self.ricci() - _plain(self._g, {i: q * half for i, q in self._g._parts.items()}, "dd")
        return self._remember("einstein", make)

    def weyl(self):
        """The Weyl tensor, with all indices down: the part of the curvature that the
        Ricci tensor doesn't hold. Needs 3 dimensions or more (in 3 it is 0)."""
        n = self.dimension
        if n < 3:
            raise ValueError("the Weyl tensor needs 3 dimensions or more")

        def make():
            zero = self._g._ring.zero
            g, ricci = self._g._parts, self.ricci()._parts
            scalar = self._remember("scalar", self._scalar)
            out = dict(self._lowered()._parts)
            for i, j, k, l in _indices((n,) * 4):
                if i == j or k == l:
                    continue
                for a, b, c, d, sign in ((i, l, j, k, 1), (i, k, j, l, -1), (j, k, i, l, 1), (j, l, i, k, -1)):
                    if (a, b) in ricci and (c, d) in g:
                        _add_to(out, (i, j, k, l), (ricci[a, b] * g[c, d]).times(sign, n - 2))
                area = g.get((i, k), zero) * g.get((j, l), zero) - g.get((i, l), zero) * g.get((j, k), zero)
                if area:
                    _add_to(out, (i, j, k, l), (scalar * area).times(1, (n - 1) * (n - 2)))
            return _plain(self._g, out, "dddd")
        return self._remember("weyl", make)

    def kretschmann(self):
        """The sum of the squares of the Riemann tensor, riemann[a, b, c, d] with
        all indices down times the same with all up. It shows which places where the
        metric is infinite are real singularities."""
        half = self.raise_index(self.raise_index(self._lowered(), 0), 1)._parts     # uudd
        total = self._g._ring.zero
        for (a, b, c, d), q in half.items():
            if a < b and c < d and (c, d, a, b) in half:
                total = total + q * half[c, d, a, b]
        return _answer(_plain(self._g, {(): total.times(4)}, ""))

    def _lowered(self):
        return self._remember("lowered", self._lowered_riemann)

    # ---- paths ----

    def _constant_values(self, constants):
        names = self.constants
        if isinstance(constants, dict):
            if set(constants) != set(names):
                raise ValueError(f"give a value for each of the constants {', '.join(names) or '(none)'}")
            constants = [constants[c] for c in names]
        elif not isinstance(constants, (list, tuple, Vector)):
            constants = [constants]
        if len(constants) != len(names):
            raise ValueError(f"this metric has the constants {', '.join(names) or '(none)'}, so give "
                             f"{len(names)} value{'' if len(names) == 1 else 's'} for them, "
                             f"like constants={{'M': 1}}")
        return [Num(c) for c in constants]

    def _numbers(self, x, what):
        x = list(x) if isinstance(x, (list, tuple, Vector)) else [x]
        if len(x) != self.dimension:
            raise ValueError(f"{what} needs {self.dimension} numbers, one for each coordinate, not {len(x)}")
        return [Num(c) for c in x]

    def geodesic(self, start, velocity, constants=(), precision=15):
        """The path that goes as straight as it can: it leaves the point `start` with
        this velocity, and never turns or speeds up.

            path = sphere.geodesic([pi()/2, 0], [0, 1])      # along the equator
            path(2)                                          # Vector(pi/2, 2)

        path(s) is the point at s, and path.state(s) lists its coordinates and then
        its velocity. If the metric has constants, give their values, like
        constants={"M": 1}. It is worked out as numbers, by solve_ode.
        """
        n = self.dimension
        start, velocity = self._numbers(start, "the start"), self._numbers(velocity, "the velocity")
        constants = self._constant_values(constants)
        turn = self.christoffel()._trees()

        def acceleration(s, *state):
            x, v = list(state[:n]), state[n:]
            values = _values(turn, x + _alike(constants))
            out = [Num(0)] * n
            for (i, j, k), c in values.items():
                if j <= k:
                    out[i] = out[i] - (c if j == k else 2 * c) * v[j] * v[k]
            return Vector(out) if n > 1 else out[0]
        acceleration._names = ["s"] + [f"x{i}" for i in range(2 * n)]
        return solve_ode(acceleration, 0, start + velocity, precision)

    def parallel_transport(self, vector, path, start=0, constants=(), precision=15):
        """Carry a vector along a path without turning it. The path is a vector function
        of one variable, and the vector is its value at `start`.

            circle_of_latitude = Vector(lambda t: 1, lambda t: t)
            carried = sphere.parallel_transport([1, 0], circle_of_latitude)
            carried(2*pi())          # after a round trip, it has turned

        If the metric has constants, give their values, like constants={"M": 1}.
        """
        n = self.dimension
        vector = self._numbers(vector, "the vector")
        constants = self._constant_values(constants)
        r = _vector_function_of(path)
        if r is None or len(r) != n:
            raise TypeError(f"the path must be a vector function with {n} part{'s' if n > 1 else ''}, "
                            f"like Vector(cos, sin)")
        turn, velocity = self.christoffel()._trees(), r.derivative()

        def change(t, *v):
            values = _values(turn, list(r(t)) + _alike(constants))
            step = velocity(t)
            out = [Num(0)] * n
            for (i, j, k), c in values.items():
                out[i] = out[i] - c * v[j] * step[k]
            return Vector(out) if n > 1 else out[0]
        change._names = ["t"] + [f"x{i}" for i in range(n)]
        return solve_ode(change, start, vector, precision)


def _alike(constants):
    """The constants, as formulas while a formula is being written out."""
    return [_as_expr(c) for c in constants] if _tracing[0] else constants


def _never_negative(t):
    """Can we see at a glance that this formula is never negative?"""
    op, args = t.op, t.args
    if op == "c":
        return args[0].is_real() and args[0] >= 0
    if op == "f":
        return args[0] in ("exp", "cosh", "abs", "sqrt")
    if op == "**" and args[1].op == "c" and (args[1].args[0] / 2).is_integer():
        return True
    return op in ("pi", "e", "euler_gamma") or op in ("+", "*", "/") and all(map(_never_negative, args))
