"""Ready-made spaces: spheres, hyperbolic space, flat space and products of spaces."""

from ..core.num import Num
from ..core.functions import asinh, atan2, cos, sin, sqrt
from ..tensors.fields import _joined_names, _renumbered, TensorField
from ..tensors.metric import Metric
from ..tensors.quotients import _Ring

__all__ = ["sphere", "hyperbolic_space", "flat_space", "product_space"]


def _dimension(n, least=1):
    if isinstance(n, bool) or not isinstance(n, int) or n < least:
        raise ValueError(f"the dimension must be a whole number, {least} or more")
    return n


def _make(diagonal, names, radius, distance):
    """The Metric with diagonal(x) times radius**2. distance(p, q) is for radius 1."""
    constants = []
    if isinstance(radius, str) and radius.isidentifier():
        constants = [radius]                               # a constant with this name
        if radius in names:
            raise ValueError(f"{radius} is already the name of a coordinate")
    else:
        radius = Num(radius)
        if not radius.is_real() or radius <= 0:
            raise ValueError("the radius must be a positive number, or a name like \"R\"")
    n = len(names)

    def f(*x):
        r = x[n] if constants else radius
        return [c * r**2 for c in diagonal(x[:n])]
    f._names = names + constants
    g = Metric(f)
    g._distance = lambda p, q, values: (values[0] if constants else radius) * distance(p, q)
    return g


def _apart(p, q):
    """The length of the straight line from p to q."""
    return sqrt(sum((a - b)**2 for a, b in zip(p, q)))


def _on_sphere(angles):
    """The point of the unit sphere with these angles."""
    out, rest = [], Num(1)
    for a in angles[:-1]:
        out.append(rest * cos(a))
        rest = rest * sin(a)
    return out + [rest * cos(angles[-1]), rest * sin(angles[-1])]


def sphere(n=2, radius=1):
    """The Metric of the n-dimensional sphere, the surface of a ball in n + 1 dimensions.

        sphere().distance([0, 0], [pi()/2, 1])            # pi/2, from the pole to the equator
        sphere(3).scalar_curvature()                      # 6
        sphere(2, "R")                                    # R is a constant

    The coordinates are angles. The last, phi, goes around, from 0 to 2*pi. The others
    are measured from a pole, from 0 to pi. For n = 2 they are theta and phi.
    """
    n = _dimension(n)
    names = {1: ["phi"], 2: ["theta", "phi"], 3: ["psi", "theta", "phi"]}.get(
        n, [f"theta{k}" for k in range(1, n)] + ["phi"])

    def diagonal(x):
        out = [Num(1)]
        for a in x[:-1]:
            out.append(out[-1] * sin(a)**2)
        return out

    def distance(p, q):
        p, q = _on_sphere(p), _on_sphere(q)
        return 2 * atan2(_apart(p, q), _apart(p, [-c for c in q]))
    return _make(diagonal, names, radius, distance)


def hyperbolic_space(n=2, radius=1, model="half"):
    """The Metric of n-dimensional hyperbolic space, which has the curvature
    -1/radius**2 everywhere.

        hyperbolic_space().distance([0, 1], [0, e()])     # 1
        hyperbolic_space(3, model="ball")
        hyperbolic_space(2, "R")                          # R is a constant

    In the "half" model (Poincare's half-plane) the last coordinate is above 0.
    In the "ball" model (the Poincare disk) the points are inside a ball of radius 1.
    """
    n = _dimension(n, 2)
    if model not in ("half", "ball"):
        raise ValueError('the model must be "half" or "ball"')

    def inside(p):
        size = p[-1] if model == "half" else 1 - sum(c**2 for c in p)
        if size <= 0:
            raise ValueError("the last coordinate must be above 0" if model == "half" else
                             "the points must be inside the ball of radius 1")
        return size

    def diagonal(x):
        return [1 / x[-1]**2 if model == "half" else 4 / (1 - sum(c**2 for c in x))**2] * n

    def distance(p, q):
        size = sqrt(inside(p) * inside(q))
        return 2 * asinh(_apart(p, q) / (2 * size if model == "half" else size))
    return _make(diagonal, _straight_names(n), radius, distance)


def _straight_names(n):
    return ["x", "y", "z"][:n] if n <= 3 else [f"x{k}" for k in range(1, n + 1)]


def flat_space(n=3, time=False):
    """The Metric of ordinary flat space. With time=True it is the space and time of
    special relativity, where t comes first and is an extra coordinate:

        flat_space(3, time=True)              # the diagonal is [-1, 1, 1, 1]
    """
    n = _dimension(n)
    f = lambda *x: [-1] * bool(time) + [1] * n
    f._names = ["t"] * bool(time) + _straight_names(n)
    g = Metric(f)
    if not time:
        g._distance = lambda p, q, values: _apart(p, q)
    return g


def product_space(g, h):
    """The Metric of all pairs of a point of g and a point of h.

        product_space(sphere(), flat_space(1))            # a cylinder over a sphere

    Coordinates of h with the same name as one of g get a 2 after it. Constants with the
    same name are the same constant.
    """
    if not (isinstance(g, Metric) and isinstance(h, Metric)):
        raise TypeError("product_space needs two Metrics")
    m, n = g.dimension, h.dimension
    names, more = list(g.coordinates), []
    for c in h.coordinates:
        while c in names + more:
            c += "2"
        more.append(c)
    names += more
    names = _joined_names(m + n, [names + list(g.constants), names + list(h.constants)])
    trees = {}
    for metric, start in ((g, 0), (h, m)):
        places = [start + k for k in range(metric.dimension)] + [names.index(c) for c in metric.constants]
        memo = {}
        for (i, j), t in metric.tensor()._trees().items():
            trees[start + i, start + j] = _renumbered(t, places, memo)
    ring = _Ring(len(names), list(trees.values()))
    out = Metric(TensorField._make(m + n, names, "dd", ring, {i: ring.quotient(t) for i, t in trees.items()}))
    if g._distance and h._distance:
        def distance(p, q, values):
            values = dict(zip(out.constants, values))
            return sqrt(g._distance(p[:m], q[:m], [values[c] for c in g.constants])**2
                        + h._distance(p[m:], q[m:], [values[c] for c in h.constants])**2)
        out._distance = distance
    return out
