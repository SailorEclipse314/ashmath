"""Curves: speed, curvature, torsion and length."""

from ..core.expressions import Expr, _Formula, _K, _s_mul
from ..core.vector import Vector, VectorFunction
from ..calculus.integrals import integral
from ..tensors.fields import _constant_values, _written_out
from ..tensors.quotients import _Ring

__all__ = ["Curve"]


class _VectorFormula:
    """A Vector whose parts are formulas in any number of variables."""

    def __init__(self, formulas):
        self.parts, self.names = tuple(formulas), tuple(formulas[0].vars)

    def __call__(self, *x):
        return Vector([f(*x) for f in self.parts])

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def __iter__(self):
        return iter(self.parts)

    def __repr__(self):
        return f"lambda {', '.join(self.names)}: Vector({', '.join(f.text for f in self.parts)})"

    __str__ = __repr__


def _vector(trees, names):
    """These formulas as the parts of one vector function."""
    formulas = _tidy(trees, names)
    return VectorFunction(*formulas) if len(names) == 1 else _VectorFormula(formulas)


def _tidy(trees, names):
    """These formulas, simplified."""
    ring = _Ring(len(names), trees)
    return [_Formula(ring.formula(ring.quotient(t)), names) for t in trees]


def _points(f, what):
    """(formulas, names) of a function that returns points."""
    if isinstance(f, VectorFunction):
        r = f
        f = lambda t: r(t)
    shape, trees, names = _written_out(f, what)
    if len(shape) != 1:
        raise ValueError("the function must return the coordinates of a point, like [x, y, z]")
    if len(set(names)) != len(names):
        raise ValueError("the variables need different names")
    return trees, names


def _dot(v, w):
    total = v[0] * w[0]
    for a, b in zip(v[1:], w[1:]):
        total = total + a * b
    return total


def _cross(v, w):
    return [v[1] * w[2] - v[2] * w[1], v[2] * w[0] - v[0] * w[2], v[0] * w[1] - v[1] * w[0]]


class Curve:
    """A curve, given by its point at each t.

    Parameters
    ----------
    f : function or VectorFunction
        A function of t that returns the coordinates of a point. Variables after t are
        constants.

    Raises
    ------
    ValueError
        If f doesn't return at least 2 coordinates, or the point doesn't move.

    See Also
    --------
    Surface : A surface.
    VectorFunction : Derivatives and integrals of vector functions.

    Notes
    -----
    The curve can be in the plane, in space, or in more dimensions. ``c(t)`` is the point at t, and
    ``c(t, a, b)`` if there are constants. The curvature, torsion and so on are formulas. The length
    is a number.

    Examples
    --------
    A helix, where a and b are constants:

    >>> helix = Curve(lambda t, a, b: [a*cos(t), a*sin(t), b*t])
    >>> helix.curvature()
    lambda t, a, b: abs(a)/(a**2 + b**2)
    >>> helix.torsion()
    lambda t, a, b: b/(a**2 + b**2)
    >>> helix.length(0, 2*pi(), constants={"a": 3, "b": 4})
    Num('31.4159265358979')

    A circle in the plane:

    >>> Curve(lambda t: [cos(t), sin(t)]).signed_curvature()
    lambda t: 1
    """

    def __init__(self, f):
        trees, names = _points(f, "Curve")
        if len(trees) < 2:
            raise ValueError("a curve needs 2 dimensions or more")
        self._set(trees, names)

    def _set(self, trees, names):
        self.names, self._trees = tuple(names), trees
        self._ring = ring = _Ring(len(names), trees, slopes=max(3, len(trees)) + 1)
        self._slopes = [[ring.quotient(t) for t in trees]]
        self._square = _dot(self._slope(1), self._slope(1))        # the speed, squared
        if not self._square:
            raise ValueError("this isn't a curve: the point doesn't move")

    @property
    def dimension(self):
        """How many coordinates its points have."""
        return len(self._trees)

    @property
    def constants(self):
        """The names of the variables that are constants."""
        return self.names[1:]

    def __call__(self, *x):
        return Vector([_Formula(t, self.names)(*x) for t in self._trees])

    def __repr__(self):
        return repr(_VectorFormula([_Formula(t, self.names) for t in self._trees])) \
            .replace("Vector(", "Curve(", 1)

    __str__ = __repr__

    def _slope(self, n):
        """The derivative of order n."""
        while len(self._slopes) <= n:
            self._slopes.append([self._ring.slope(q, 0) for q in self._slopes[-1]])
        return self._slopes[n]

    def _bend(self):
        """The square of the area between the first two derivatives."""
        a, b = self._slope(1), self._slope(2)
        side = _dot(a, b)
        return self._square * _dot(b, b) - side * side

    def _bent(self, what):
        q = self._bend()
        if not q:
            raise ValueError(f"a straight line has no {what}")
        return q

    def _inward(self):
        """A vector towards the inside of the bend, at right angles to the curve."""
        a, b = self._slope(1), self._slope(2)
        side = _dot(a, b)
        return [self._square * y - side * x for x, y in zip(a, b)]

    def _over_root(self, parts, *squares):
        """The formulas of these quotients divided by the roots of `squares`."""
        root = _K(1)
        for square in squares:
            root = _s_mul(root, self._ring.root(square, positive=True))
        return [Expr("/", self._ring.formula(q), root) if q else _K(0) for q in parts]

    def speed(self):
        """How fast the point moves: the length of the derivative."""
        return _Formula(self._ring.root(self._square, positive=True), self.names)

    def curvature(self):
        """How sharply the curve bends: 1/r for a circle of radius r, and 0 for
        a straight line. It's never negative."""
        q = self._bend() / self._square.power(3)
        return _Formula(self._ring.root(q, positive=True), self.names)

    def signed_curvature(self):
        """For a curve in the plane: the curvature, positive where the curve turns
        left and negative where it turns right."""
        if self.dimension != 2:
            raise ValueError("only curves in the plane turn left or right; use curvature()")
        a, b = self._slope(1), self._slope(2)
        turn = (a[0] * b[1] - a[1] * b[0]) / self._square
        return _tidy(self._over_root([turn], self._square), self.names)[0]

    def torsion(self):
        """How fast a curve in space twists out of its plane. It is 0 when the curve
        stays in a plane, and positive for a right-handed helix."""
        self._in_space("torsion")
        q = self._bent("torsion")
        turn = _dot(_cross(self._slope(1), self._slope(2)), self._slope(3))
        return _Formula(self._ring.formula(turn / q), self.names)

    def _in_space(self, what):
        if self.dimension != 3:
            raise ValueError(f"{what} needs a curve in 3 dimensions, not {self.dimension}")

    def tangent(self):
        """The unit vector along the curve."""
        return _vector(self._over_root(self._slope(1), self._square), self.names)

    def normal(self):
        """The unit vector towards the inside of the bend (the principal normal)."""
        q = self._bent("normal")
        return _vector(self._over_root(self._inward(), q, self._square), self.names)

    def binormal(self):
        """The cross product of tangent() and normal(), for a curve in space."""
        self._in_space("binormal")
        q = self._bent("binormal")
        return _vector(self._over_root(_cross(self._slope(1), self._slope(2)), q), self.names)

    def evolute(self):
        """The Curve that the center of curvature follows: the center of the circle
        that fits the curve best at each point.

            Curve(lambda t: [t, t**2]).evolute()      # lambda t: Curve(-4*t**3, (6*t**2 + 1)/2)
        """
        scale = self._square / self._bent("center of curvature")
        parts = [p + scale * v for p, v in zip(self._slope(0), self._inward())]
        c = object.__new__(Curve)
        c._set([self._ring.formula(q) for q in parts], self.names)
        return c

    def length(self, start, end, constants=(), precision=15):
        """The length of the curve from t = start to t = end.

            Curve(lambda t: [t - sin(t), 1 - cos(t)]).length(0, 2*pi())      # 8

        If the curve has constants, give their values, like constants={"a": 3}.
        """
        constants = _constant_values(self.constants, constants, "curve")
        speed = self.speed()
        size = integral(start, end, lambda t: speed(t, *constants), precision=precision)
        return abs(size)
