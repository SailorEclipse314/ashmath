"""Spacetimes: what curved spacetime does to matter, light and clocks."""

from ..calculus.derivatives import formula
from ..core.expressions import _Formula, _s_neg, _var_names
from ..core.functions import pi, sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.vector import _is_function, Vector
from ..tensors.fields import _values, TensorField
from ..tensors.metric import Metric
from ..tensors.tensor import einsum
from .geometric_units import _has_unit, to_geometric

__all__ = ["Spacetime"]


def _geometric(value):
    """A number for a formula: what has a unit goes into meters."""
    return to_geometric(value) if _has_unit(value) else Num(value)


def _as_function(value, names):
    """value as a function of these coordinates: a function, a number, or the name of a new constant."""
    names = list(names)
    if isinstance(value, _Formula) or _is_function(value):
        return value
    if isinstance(value, str) and value.isidentifier():
        if value in names:
            raise ValueError(f"{value} is already the name of a coordinate")
        f = lambda *x: x[-1]
        f._names = names + [value]
        return f
    number = _geometric(value)
    f = lambda *x: number
    f._names = names
    return f


class Spacetime(Metric):
    """A spacetime: a metric with a time, and what follows from it in general relativity.

    Parameters
    ----------
    f : function or Metric
        A function of the coordinates that returns the matrix of the metric, or a list with only its
        diagonal. The time comes first. Variables after the coordinates are constants.
    name : str, optional
        A name for it.

    Raises
    ------
    ValueError
        If the matrix isn't square and symmetric, or its determinant is 0.

    See Also
    --------
    schwarzschild_spacetime, kerr_spacetime, friedmann_spacetime : Some of the ready-made ones.
    spacetimes : A list of them.
    einstein_field_equations : Checks them for your own matter.
    BlackHole : Black holes with units.

    Notes
    -----
    It does all that a Metric does too: christoffel, riemann, ricci, einstein, weyl, kretschmann,
    covariant_derivative, killing_fields and so on.

    Units are geometric ones, where c = G = 1. to_geometric turns ordinary units into them. The signs are
    those of Misner, Thorne and Wheeler: -, +, +, + for the metric, and G + Lambda*g = 8*pi*T.

    Examples
    --------
    A universe that expands like t**p. Its energy density and pressure follow from the field equations:

    >>> U = Spacetime(lambda t, x, y, z, p: [-1, t**(2*p), t**(2*p), t**(2*p)], name="Expanding")
    >>> U.energy_density()
    lambda t, x, y, z, p: 0.375*p**2/(pi()*t**2)
    >>> U.energy_momentum().nonzero()[1, 1]
    lambda t, x, y, z, p: -p*t**(2*p)*(3*p - 2)/(8*pi()*t**2)

    So for p = 2/3 there is no pressure. That is a universe full of dust.
    """

    def __init__(self, f, name=""):
        super().__init__(f.tensor() if isinstance(f, Metric) else f)
        if self.dimension < 2:
            raise ValueError("a spacetime needs a time and at least one direction in space")
        self.name, self._horizons = name, []

    def replace(self, **functions):
        """This spacetime with real functions in place of unknown ones:
        U.replace(a=lambda t: t**2)."""
        return self._named(self._g.replace(**functions))

    def _named(self, field):
        new = Spacetime(field, self.name)
        new._horizons = self._horizons
        return new

    def with_values(self, **values):
        """This spacetime with numbers in place of some constants. What has a unit is turned into meters.

            schwarzschild_spacetime().with_values(M=1)
            schwarzschild_spacetime().with_values(M="1 Msun")
        """
        for name in values:
            if name not in self.constants:
                raise ValueError(f"there is no constant {name} here, only {', '.join(self.constants) or 'none'}")
        values = {name: _geometric(value) for name, value in values.items()}
        kept = [name for name in self.names if name not in values]

        def f(*x):
            given = {**dict(zip(kept, x)), **values}
            return self._g(*[given[name] for name in self.names])
        f._names = kept
        new = self._named(TensorField(f, "dd"))
        new._horizons = [_fewer(r, values) for r in self._horizons]
        return new

    # ---- as text ----

    def line_element(self):
        """The metric as text, like 'ds**2 = -dt**2 + dx**2'."""
        n, trees, parts = self.dimension, self._g._trees(), []
        for i in range(n):
            for j in range(i, n):
                if (i, j) not in trees:
                    continue
                tree = trees[i, j]
                text, sign = _Formula(tree, self.names).text, "+"
                if text.startswith("-"):
                    text, sign = _Formula(_s_neg(tree), self.names).text, "-"
                a, b = self.coordinates[i], self.coordinates[j]
                step = f"d{a}**2" if i == j else f"d{a}*d{b}"
                factors = [] if i == j else ["2"]
                if text != "1":
                    factors.append(f"({text})" if _is_sum(text) else text)
                parts.append((sign, "*".join(factors + [step])))
        first, *rest = parts
        return "ds**2 = " + ("-" if first[0] == "-" else "") + first[1] + "".join(f" {s} {t}" for s, t in rest)

    def __repr__(self):
        return f"<{self.name or 'Spacetime'}: {self.line_element()}>"

    __str__ = __repr__

    @property
    def horizons(self):
        """Where the horizons are in the coordinate r, as numbers, or as formulas if there are constants. It is
        an empty list for spacetimes without them, and for your own ones."""
        return self._horizons[:]

    # ---- Einstein's equations ----

    def energy_momentum(self, cosmological_constant=0):
        """The energy-momentum tensor that this spacetime needs, by Einstein's equations.

        It is (G + Lambda*g)/(8*pi), with both indices down. The cosmological constant can be a number, or
        a name such as "Lambda".
        """
        return self._left_side(cosmological_constant) * _eighth(self.coordinates)

    def _left_side(self, constant):
        """G + Lambda*g."""
        G = self.einstein()
        if _is_function(constant) or isinstance(constant, str) and constant.isidentifier() or _geometric(constant):
            G = G + self._g * _as_function(constant, self.coordinates)
        return G

    def is_vacuum(self, cosmological_constant=0):
        """Is there nothing in it? Then Einstein's equations hold without matter.

            de_sitter_spacetime().is_vacuum(lambda t, r, theta, phi, L: 3/L**2)      # True
        """
        return self._left_side(cosmological_constant).is_zero()

    def energy_density(self, cosmological_constant=0):
        """The energy per volume that this spacetime needs, for someone who moves at a right angle to the
        slices of equal time."""
        T = self.energy_momentum(cosmological_constant)
        return self._normal_part(self.raise_index(self.raise_index(T, 0), 1))

    def _normal_part(self, T):
        """T[0, 0] / -g[0, 0], with the indices up."""
        me, T = self._with(T)
        up = me._up._parts.get((0, 0))
        if not up:
            raise ValueError("the slices of equal time are light-like here, so nobody moves at a right angle "
                             "to them")
        part = T._parts.get((0, 0))
        return _Formula(T._ring.formula(-(part / up) if part else T._ring.zero), T.names)

    # ---- how things move ----

    def geodesic_equations(self):
        """How things fall: the second derivative of each coordinate, by the time on a clock that falls too.

        It is a dict with a formula for each coordinate. Their variables are the coordinates, then their first
        derivatives, then the constants. For light it is the same with a parameter in place of the time.

            minkowski_spacetime("spherical").geodesic_equations()["r"]
        """
        n = self.dimension
        steps = [f"d{c}" for c in self.coordinates]
        if set(steps) & set(self.names):
            raise ValueError("a variable of this metric has a name like dt, so the equations can't be written")

        def f(*x):
            v = x[n:2 * n]
            turn = _values(self.christoffel()._trees(), list(x[:n]) + list(x[2 * n:]))
            out = [Num(0)] * n
            for (i, j, k), c in turn.items():
                if j <= k:
                    out[i] = out[i] - (1 if j == k else 2) * c * v[j] * v[k]
            return out
        f._names = [*self.coordinates, *steps, *self.constants]
        found = TensorField(f)
        return {c: found[c] for c in self.coordinates}

    def conserved_quantities(self):
        """What stays the same along every geodesic because the metric doesn't change along a coordinate.

        It is a dict with a formula for each of those coordinates, with the same variables as in
        .geodesic_equations(). The one for t is minus the energy, and the one for phi the angular momentum, for
        each unit of mass. "length" is the product of the velocity with itself: -1 for things and 0 for
        light. killing_fields() can find more.
        """
        n = self.dimension
        steps = [f"d{c}" for c in self.coordinates]
        names = [*self.coordinates, *steps, *self.constants]
        moving = {k for part in self._g._parts for k in range(n)
                  if self._g._ring.slope(self._g._parts[part], k)}

        def quantity(pick):
            def f(*x):
                g = _values(self._g._trees(), list(x[:n]) + list(x[2 * n:]))
                return pick(g, x[n:2 * n])
            f._names = names
            return self._simple(f)
        out = {}
        for k in range(n):
            if k not in moving:
                out[self.coordinates[k]] = quantity(
                    lambda g, v, k=k: sum((c * v[j] for (i, j), c in g.items() if i == k), Num(0)))
        out["length"] = quantity(lambda g, v: sum((c * v[i] * v[j] for (i, j), c in g.items()), Num(0)))
        return out

    @staticmethod
    def _simple(f):
        field = TensorField(_repeated(f))
        return field[0]

    def _way(self, place, direction, constants):
        """(place, direction, g[0, 0], what stands with dt once, and without dt) for a step along (dt, direction)."""
        n = self.dimension
        place = self._numbers(place, "the start")
        direction = list(direction) if isinstance(direction, (list, tuple, Vector)) else [direction]
        if len(direction) != n - 1:
            raise ValueError(f"this needs {n - 1} numbers, one for each of {', '.join(self.coordinates[1:])}")
        v = [Num(c) for c in direction]
        g = self(*place, *constants).entries
        return (place, v, g[0][0], 2 * sum(g[0][i + 1] * v[i] for i in range(n - 1)),
                sum(g[i + 1][j + 1] * v[i] * v[j] for i in range(n - 1) for j in range(n - 1)))

    def free_fall(self, start, velocity=None, constants=(), precision=15, stop=None):
        """The way of something that falls freely, by the time on its own clock.

        velocity says how fast the coordinates after the first one change at the start, by the first one:
        [dr/dt, dtheta/dt, dphi/dt]. Without it, it is dropped at rest.

            hole = schwarzschild_spacetime(M=1)
            fall = hole.free_fall([0, 10, pi()/2, 0], stop=lambda t, r, theta, phi: r - 3)
            fall(5)                # Vector(t, r, theta, phi) after 5 units of time
            fall.end               # when r is 3

        The answer is like the one of .geodesic.
        """
        constants = self._constant_values(constants)
        place, v, a, b, c = self._way(start, velocity or [0] * (self.dimension - 1), constants)
        size = -(a + b + c)
        if size <= 0:
            raise ValueError("nothing can move like this here: it would be as fast as light, or faster")
        rate = 1 / sqrt(size)
        return self.geodesic(place, [rate] + [rate * part for part in v], constants, precision, stop)

    def light_ray(self, start, direction, constants=(), precision=15, stop=None):
        """The way of light that starts in this direction.

        direction says how the coordinates after the first one change. Only their ratios matter for the
        way, and the speed of the first one follows from them. If light has two speeds in this direction, as
        behind a horizon, it is the faster one.

            hole = schwarzschild_spacetime(M=1)
            ray = hole.light_ray([0, 3, pi()/2, 0], [0, 0, 1])       # it goes around in a circle
        """
        constants = self._constant_values(constants)
        place, v, a, b, c = self._way(start, direction, constants)
        if not any(v):
            raise ValueError("light needs a direction that isn't 0")
        under = b**2 - 4 * a * c
        if not a:
            times = [-c / b] if b else []
        else:
            times = [] if under < 0 else [(-b - sqrt(under)) / (2 * a), (-b + sqrt(under)) / (2 * a)]
        times = [t for t in times if t > 0] or ([Num(0)] if not c else [])
        if not times:
            raise ValueError("light can't go this way from here")
        return self.geodesic(place, [min(times)] + v, constants, precision, stop)

    def clock_rate(self):
        """How fast a clock goes that stays where it is, compared to the time coordinate: sqrt(-g[t, t]).

            schwarzschild_spacetime().clock_rate()       # sqrt(1 - 2*M/r), written another way
        """
        part = self._g._parts.get((0, 0))
        if not part:
            raise ValueError("nothing can stay where it is in these coordinates")
        return _Formula(self._g._ring.root(-part), self.names)

    def redshift(self, start, end, constants=()):
        """How much redder light is that goes from a clock at one place to a clock at another.

        Both stay where they are, in a spacetime that doesn't change with t. It is the z where 1 + z is the
        wavelength that arrives divided by the one that was sent, so below 0 for light that falls.
        """
        if any(self._g._ring.slope(q, 0) for q in self._g._parts.values()):
            raise ValueError("this spacetime changes with the time, so the redshift depends on the way")
        constants, sizes = self._constant_values(constants), []
        for place in (start, end):
            size = -self(*self._numbers(place, "a place"), *constants)[0, 0]
            if size <= 0:
                raise ValueError("nothing can stay at rest at one of these places")
            sizes.append(size)
        return sqrt(sizes[1] / sizes[0]) - 1

    def tidal_tensor(self, velocity):
        """What pulls falling things apart: Riemann[a, b, c, d]*u[b]*u[d], with both indices down.

        Two things that fall next to each other with the four-velocity u, a list of formulas or a
        TensorField, speed up toward each other by this times the vector between them.
        """
        u = self._direction_field(velocity)
        return einsum("abcd,b,d->ac", self._lowered(), u, u)

    def _direction_field(self, u):
        if isinstance(u, TensorField):
            if u.positions != "u":
                raise ValueError("a velocity has one index, and it is up")
            return u
        if _is_function(u):
            return TensorField(u)
        parts = [_as_function(part, self.coordinates) for part in u]
        if len(parts) != self.dimension:
            raise ValueError(f"the velocity needs {self.dimension} parts")
        return _joined_parts(parts, self.coordinates)

    # ---- time and space apart ----

    def lapse(self):
        """How much time passes between two slices of equal time, for someone who crosses them at a right
        angle."""
        up = self._up._parts.get((0, 0))
        if not up:
            raise ValueError("the slices of equal time are light-like here")
        ring = self._g._ring
        return _Formula(ring.root(-(ring.one / up)), self.names)

    def shift(self):
        """How the places with the same coordinates move from one slice to the next: a list of formulas, with
        the index up."""
        parts, ring = self._up._parts, self._g._ring
        time = parts.get((0, 0))
        if not time:
            raise ValueError("the slices of equal time are light-like here")
        return [_Formula(ring.formula(-(parts.get((0, i), ring.zero) / time)), self.names)
                for i in range(1, self.dimension)]

    def space(self):
        """The metric of space at one time. If it changes, the time is one of its constants."""
        return Metric(self._sliced(self._g, "dd"))

    def _sliced(self, T, positions):
        """T without the time, which becomes a constant if it is still there."""
        n, first = self.dimension, self.coordinates[0]
        keeps = any(T._ring.slope(q, 0) for q in T._parts.values())
        names = [*self.coordinates[1:]] + [first] * keeps + [*self.constants]

        def f(*x):
            values = _values(T._trees(), ([x[n - 1]] if keeps else [Num(0)]) + list(x[:n - 1])
                             + list(x[n - 1 + keeps:]))
            return [[values.get((i, j), Num(0)) for j in range(1, n)] for i in range(1, n)]
        f._names = names
        return TensorField(f, positions)

    def extrinsic_curvature(self):
        """How the slices of equal time bend in spacetime: -N*christoffel[t, i, j] with the lapse N, as in
        Misner, Thorne and Wheeler. Its trace is below 0 in a universe that expands."""
        n, N, turn = self.dimension, self.lapse(), self.christoffel()

        def f(*x):
            values, size = _values(turn._trees(), x), N(*x)
            return [[-size * values.get((0, i, j), Num(0)) if i and j else Num(0) for j in range(n)]
                    for i in range(n)]
        f._names = list(self.names)
        return self._sliced(TensorField(f, "dd"), "dd")

    # ---- at one point ----

    def orthonormal_frame(self, point, constants=()):
        """Four directions at a point that are at right angles and have the length 1, as the rows of a Matrix.

        The first one is a time. Where it can be, it is that of someone who crosses the slices of equal time
        at a right angle.
        """
        g = self(*self._numbers(point, "the point"), *self._constant_values(constants)).entries
        n = self.dimension
        old = Num.precision
        Num.precision = old + 10
        try:
            up = (Matrix(g)**-1).entries
            if up[0][0] < 0:
                size = 1 / sqrt(-up[0][0])
                frame = _right_angles([[-size * c for c in up[0]]], [
                    [Num(int(i == k)) for i in range(n)] for k in range(1, n)], g)
            else:
                frame = _axes(g)
        finally:
            Num.precision = old
        if frame is None:
            raise ValueError("this metric has no time at this point, or more than one")
        return Matrix([[c + 0 for c in row] for row in frame])

    def _in_frame(self, T, point, constants):
        """The components of a field with all indices down, in the frame at this point."""
        frame = self.orthonormal_frame(point, constants).entries
        T, constants = self._with(T)[1], self._constant_values(constants)
        parts = {i: c for i, c in _values(T._trees(), [Num(c) for c in point] + constants).items() if c}
        for place in range(T.rank):
            new = {}
            for index, c in parts.items():
                for a, e in enumerate(frame):
                    if e[index[place]]:
                        key = index[:place] + (a,) + index[place + 1:]
                        new[key] = new.get(key, Num(0)) + c * e[index[place]]
            parts = new
        return parts

    def energy_conditions(self, point, constants=(), cosmological_constant=0):
        """Is the matter that this spacetime needs at a point like ordinary matter?

        It gives a dict with True or False for each of the energy conditions:

            "null"         no light sees an energy density below 0
            "weak"         nobody sees one
            "strong"       gravity pulls together
            "dominant"     and nobody sees energy that is faster than light

        Wormholes and warp drives break all of them. The cosmological constant must be a number here.
        """
        if isinstance(cosmological_constant, str) and cosmological_constant.isidentifier():
            raise ValueError("the cosmological constant must be a number here")
        n = self.dimension
        T = self._in_frame(self.energy_momentum(cosmological_constant), point, constants)
        T = [[T.get((i, j), Num(0)) for j in range(n)] for i in range(n)]
        signs = [-1] + [1] * (n - 1)
        trace = sum(s * T[i][i] for i, s in enumerate(signs))
        other = [[T[i][j] - (trace * signs[i] / 2 if i == j else 0) for j in range(n)] for i in range(n)]
        flow = [[-sum(s * T[i][k] * T[k][j] for k, s in enumerate(signs)) for j in range(n)] for i in range(n)]
        weak = _never_negative(T, True)
        return {"null": _never_negative(T, False), "weak": weak, "strong": _never_negative(other, True),
                "dominant": weak and _never_negative(flow, True)}

    def petrov_type(self, point, constants=()):
        """The kind of the Weyl tensor at a point: "O", "D", "N", "III", "II" or "I".

        O means that it is 0, D is the kind of single black holes, and N the kind of gravitational waves far from
        where they were made.
        """
        if self.dimension != 4:
            raise ValueError("Petrov types are for 4 dimensions")
        C = self._in_frame(self.weyl(), point, constants)
        size = max((abs(c) for c in C.values()), default=Num(0))
        tiny = Num(10)**(-Num.precision // 2)
        if size <= tiny**2:
            return "O"
        get = lambda *i: C.get(i, Num(0)) / size
        Q = Matrix([[get(0, i, 0, j) + I * (get(0, i, *((j % 3 + 1), (j + 1) % 3 + 1))) for j in (1, 2, 3)]
                    for i in (1, 2, 3)])
        zero = lambda A: all(abs(c) <= tiny for row in A.entries for c in row)
        Q2 = Q * Q
        two, three = Q2.trace(), (Q2 * Q).trace()
        if abs(two) <= tiny and abs(three) <= tiny:
            return "N" if zero(Q2) else "III"
        if abs(two**3 - 6 * three**2) > tiny:
            return "I"
        k = -three / two
        one = Matrix.identity(3)
        return "D" if zero((Q - k * one) * (Q + 2 * k * one)) else "II"


# ---------------------------------------------------------------------------
# Help with formulas
# ---------------------------------------------------------------------------

def _is_sum(text):
    """Is there a + or - in this formula outside all brackets?"""
    depth = 0
    for k, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if c in "+-" and not depth and text[k - 1:k] == " ":
            return True
    return False


def _fewer(r, values):
    """The horizon r, a number or a formula of constants, with these values in it."""
    if not isinstance(r, _Formula):
        return r
    names = [name for name in r.vars if name not in values]

    def f(*x):
        given = {**dict(zip(names, x)), **values}
        return r(*[given[name] for name in r.vars])
    f._names = names
    return formula(f) if names else r(*[values[name] for name in r.vars])


def _repeated(f):
    """A function that gives one number, as a vector with as many parts as TensorField needs."""
    g = lambda *x: [f(*x)]
    g._names = f._names
    return g


def _eighth(names):
    f = lambda *x: 1 / (8 * pi())
    f._names = list(names)
    return f


def _joined_parts(parts, coordinates):
    """These functions of the coordinates as one vector field."""
    n = len(coordinates)
    all_names = [f.vars if isinstance(f, _Formula) else _var_names(f) for f in parts]
    names = list(coordinates)
    for some in all_names:
        if len(some) < n:
            raise ValueError(f"a function here takes only {len(some)} of the {n} coordinates "
                             f"{', '.join(coordinates)}")
        names += [c for c in some[n:] if c not in names]

    def f(*x):
        given = dict(zip(names, x))
        return [g(*x[:n], *[given[c] for c in some[n:]]) for g, some in zip(parts, all_names)]
    f._names = names
    return TensorField(f)


# ---------------------------------------------------------------------------
# Frames, and what holds for everybody
# ---------------------------------------------------------------------------

def _right_angles(frame, more, g):
    """frame with these vectors, made to be at right angles, after it."""
    n = len(g)

    def product(v, w):
        return sum(g[i][j] * v[i] * w[j] for i in range(n) for j in range(n))
    for v in more:
        for k, e in enumerate(frame):
            along = product(v, e) * (-1 if k == 0 else 1)
            v = [a - along * b for a, b in zip(v, e)]
        size = product(v, v)
        if size <= 0:
            return None
        frame.append([c / sqrt(size) for c in v])
    return frame


def _axes(g):
    """A frame from the directions that a symmetric matrix only makes longer, by Jacobi's method."""
    n = len(g)
    A = [list(row) for row in g]
    V = [[Num(int(i == j)) for j in range(n)] for i in range(n)]
    for _ in range(100):
        i, j = max(((i, j) for i in range(n) for j in range(i + 1, n)), key=lambda ij: abs(A[ij[0]][ij[1]]))
        if abs(A[i][j]) <= max(abs(c) for row in g for c in row) * Num(10)**(5 - Num.precision):
            break
        half = (A[j][j] - A[i][i]) / (2 * A[i][j])
        t = (1 if half >= 0 else -1) / (abs(half) + sqrt(half**2 + 1))
        c = 1 / sqrt(t**2 + 1)
        s = t * c
        for B in (A, V):                                   # turn the columns, and V's too
            for row in B:
                row[i], row[j] = c * row[i] - s * row[j], s * row[i] + c * row[j]
        A[i], A[j] = ([c * a - s * b for a, b in zip(A[i], A[j])],
                      [s * a + c * b for a, b in zip(A[i], A[j])])
    order = sorted(range(n), key=lambda k: A[k][k])
    if not A[order[0]][order[0]] < 0 < A[order[1]][order[1]]:
        return None
    return [[V[i][k] / sqrt(abs(A[k][k])) for i in range(n)] for k in order]


def _never_negative(Q, slower):
    """Is Q[i][j]*u[i]*u[j] at least 0 for all light-like u, or also for all that are slower than light?

    That is so if Q + k*eta has no eigenvalue below 0 for some k, which must be 0 or more to include slower
    ones (the S-lemma). The least eigenvalue is a concave function of k, so its top is easy to find."""
    Q = [[float(c) for c in row] for row in Q]
    size = max(abs(c) for row in Q for c in row)
    if not size:
        return True
    Q = [[c / size for c in row] for row in Q]
    n = len(Q)

    def least(k):
        return min(_eigenvalues([[Q[i][j] + (k * (-1 if i == 0 else 1) if i == j else 0) for j in range(n)]
                                 for i in range(n)]))
    low, high = 0.0 if slower else -2.0 * n, 2.0 * n
    for _ in range(80):
        a, b = low + (high - low) * 0.382, low + (high - low) * 0.618
        if least(a) < least(b):
            low = a
        else:
            high = b
    return max(least(low), least(high), least((low + high) / 2)) >= -1e-9


def _eigenvalues(A):
    """The eigenvalues of a symmetric matrix of floats."""
    n = len(A)
    for _ in range(30):
        if sum(A[i][j]**2 for i in range(n) for j in range(i)) < 1e-26:
            break
        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) < 1e-18:
                    continue
                half = (A[j][j] - A[i][i]) / (2 * A[i][j])
                t = (1 if half >= 0 else -1) / (abs(half) + (half * half + 1)**0.5)
                c = 1 / (t * t + 1)**0.5
                s = t * c
                for row in A:
                    row[i], row[j] = c * row[i] - s * row[j], s * row[i] + c * row[j]
                A[i], A[j] = ([c * a - s * b for a, b in zip(A[i], A[j])],
                              [s * a + c * b for a, b in zip(A[i], A[j])])
    return [A[i][i] for i in range(n)]
