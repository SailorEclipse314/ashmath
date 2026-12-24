"""Surfaces in space: their curvature and area."""

from ..core.num import Num
from ..core.expressions import Expr, _Formula, _K
from ..core.precision import _round_to
from ..core.vector import Vector
from ..calculus.integrals import integral
from ..tensors.fields import TensorField, _written_out
from ..tensors.metric import Metric
from ..tensors.quotients import _Ring
from .curves import _cross, _dot, _points, _tidy, _vector, _VectorFormula

__all__ = ["Surface"]


class Surface:
    """A surface in space, given by its point for each u and v.

    Parameters
    ----------
    f : function
        A function of 2 variables that returns 3 coordinates. Variables after those are
        constants.

    Raises
    ------
    ValueError
        If f doesn't take 2 variables and return 3 coordinates, or the points lie on a curve.

    See Also
    --------
    Curve : A curve.
    Metric : Everything you can measure without leaving the surface.

    Notes
    -----
    ``s(u, v)`` is a point. The curvatures are formulas, and area and total_curvature are numbers.
    Surface.graph makes the surface z = f(x, y).

    The mean and principal curvatures are positive where the surface bends towards normal(). So a
    ball whose normal points out has negative ones. If you swap u and v, the normal turns around.

    Examples
    --------
    >>> torus = Surface(lambda u, v, R, r:
    ...                 [(R + r*cos(v))*cos(u), (R + r*cos(v))*sin(u), r*sin(v)])
    >>> torus.gaussian_curvature()
    lambda u, v, R, r: cos(v)/(r*(R + r*cos(v)))
    >>> torus.area([0, 0], [2*pi(), 2*pi()], constants={"R": 2, "r": 1})
    Num('78.9568352087149')
    >>> 8 * pi()**2
    Num('78.956835208714868950675927999009209082509595257926')

    A saddle:

    >>> Surface.graph(lambda x, y: x*y).gaussian_curvature()
    lambda x, y: -1/(x**2 + y**2 + 1)**2
    """

    def __init__(self, f):
        trees, names = _points(f, "Surface")
        if len(trees) != 3:
            raise ValueError(f"a surface needs points in 3 dimensions, not {len(trees)}; "
                             f"Metric.from_map works in any number")
        if len(names) < 2:
            raise ValueError("a surface needs a function of 2 variables")
        self.names, self._trees = tuple(names), trees

        def points(*x):
            return self(*x)
        points._names = list(names)
        try:
            self._metric = Metric.from_map(points, 2)
        except ValueError as problem:
            if "determinant" not in str(problem):
                raise
            raise ValueError("this isn't a surface: its points lie on a curve") from None
        self._ring = ring = self._metric.tensor()._ring
        place = [ring.quotient(t) for t in trees]
        u, v = ([ring.slope(q, k) for q in place] for k in (0, 1))
        self._across = _cross(u, v)                        # at right angles to the surface
        self._square = self._metric._det                   # its length, squared
        self._bends = [_dot(self._across, [ring.slope(q, k) for q in side])
                       for side, k in ((u, 0), (u, 1), (v, 1))]

    @staticmethod
    def graph(f):
        """The surface z = f(x, y).

            Surface.graph(lambda x, y, a: a*x*y)            # a is a constant
        """
        shape, trees, names = _written_out(f, "Surface.graph")
        if shape or len(names) < 2:
            raise ValueError("Surface.graph needs a function of 2 variables that returns a number")

        def points(x, y, *constants):
            return [x, y, f(x, y, *constants)]
        points._names = names
        return Surface(points)

    @property
    def coordinates(self):
        """The names of the two coordinates."""
        return self.names[:2]

    @property
    def constants(self):
        """The names of the variables that are constants."""
        return self.names[2:]

    def __call__(self, *x):
        return Vector([_Formula(t, self.names)(*x) for t in self._trees])

    def __repr__(self):
        return repr(_VectorFormula([_Formula(t, self.names) for t in self._trees])) \
            .replace("Vector(", "Surface(", 1)

    __str__ = __repr__

    def _over_root(self, parts):
        """The formulas of these quotients, divided by the length of the normal."""
        root = self._ring.root(self._square, positive=True, signed=True)
        return [Expr("/", self._ring.formula(q), root) if q else _K(0) for q in parts]

    def metric(self):
        """The Metric of the surface: lengths and angles as measured on it."""
        return self._metric

    def first_form(self):
        """The first fundamental form [[E, F], [F, G]]: the metric, as a TensorField."""
        return self._metric.tensor()

    def second_form(self):
        """The second fundamental form [[L, M], [M, N]], a TensorField: how fast the
        surface bends away from its tangent plane, towards normal()."""
        trees = self._over_root(self._bends)
        ring = _Ring(len(self.names), trees)
        l, m, n = (ring.quotient(t) for t in trees)
        return TensorField._make(2, self.names, "dd", ring,
                                 {(0, 0): l, (0, 1): m, (1, 0): m, (1, 1): n})

    def shape_operator(self):
        """The shape operator (Weingarten map), a TensorField with indices "ud".
        Its eigenvalues are the principal curvatures."""
        return self._metric.raise_index(self.second_form())

    def normal(self):
        """The unit vector at right angles to the surface: the cross product of its
        derivatives by u and by v, scaled to length 1. Where that needs the root of
        something like sin(u)**2 it is taken as sin(u), so that the normal changes smoothly."""
        return _vector(self._over_root(self._across), self.names)

    def _gauss(self):
        l, m, n = self._bends
        return (l * n - m * m) / (self._square * self._square)

    def _mean(self):
        """The mean curvature, times the length of the normal."""
        l, m, n = self._bends
        g, zero = self._metric.tensor()._parts, self._ring.zero
        E, F, G = g.get((0, 0), zero), g.get((0, 1), zero), g.get((1, 1), zero)
        return (E * n + G * l - (F * m).times(2)).times(1, 2) / self._square

    def gaussian_curvature(self):
        """The product of the principal curvatures. It is positive where the surface is
        like a ball, negative where it's like a saddle, and 0 where it can be unrolled."""
        return _Formula(self._ring.formula(self._gauss()), self.names)

    def mean_curvature(self):
        """The average of the principal curvatures."""
        return _tidy(self._over_root([self._mean()]), self.names)[0]

    def principal_curvatures(self):
        """The largest and smallest curvature among all directions, as two formulas.
        Which of them is larger can depend on the point."""
        mean = self._mean()
        gap = self._ring.root(mean * mean - self._gauss() * self._square, positive=True, signed=True)
        size = self._ring.root(self._square, positive=True, signed=True)
        middle = self._ring.formula(mean)
        return tuple(_tidy([Expr("/", Expr(op, middle, gap), size) for op in "+-"], self.names))

    def is_minimal(self):
        """Is the mean curvature 0 everywhere, as in a soap film?"""
        return not self._mean()

    def area(self, lower, upper, constants=(), precision=15):
        """The area for u and v between these limits, written as for integral().

            ball.area([0, 0], [pi(), 2*pi()])         # 4*pi
        """
        return self._metric.volume(lower, upper, constants, precision)

    def total_curvature(self, lower, upper, constants=(), precision=15):
        """The integral of the Gaussian curvature over the surface, for u and v
        between these limits. For a whole closed surface it is 2*pi times the
        Euler characteristic: 4*pi for a ball, and 0 for a torus."""
        constants = self._metric._constant_values(constants)
        K, size = self.gaussian_curvature(), self._metric.volume_element()
        out = integral(lower, upper, lambda u, v: K(u, v, *constants) * size(u, v, *constants),
                       n=2, precision=precision)
        return _round_to(out, max(abs(out), Num(1)), precision)
