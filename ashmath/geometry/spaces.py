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
    """The metric of a sphere.

    Parameters
    ----------
    n : int, optional
        The dimension. 2 is the surface of a ball.
    radius : number or str, optional
        The radius, or a name to keep it as a constant.

    Returns
    -------
    Metric
        The metric. The coordinates are angles. The last one goes around, from 0 to 2 pi, and
        the others are measured from a pole, from 0 to pi.

    Raises
    ------
    ValueError
        If n or radius can't be used.

    See Also
    --------
    hyperbolic_space, flat_space : Other spaces.
    Metric : What you can do with it.

    Examples
    --------
    From the pole to the equator:

    >>> sphere().distance([0, 0], [pi()/2, 1])
    Num('1.5707963267948966192313216916397514420985846996876')
    >>> sphere(3).scalar_curvature()
    lambda psi, theta, phi: 6
    >>> sphere(2, "R").scalar_curvature()
    lambda theta, phi, R: 2/R**2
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
    """The metric of hyperbolic space, which has the same negative curvature everywhere.

    Parameters
    ----------
    n : int, optional
        The dimension.
    radius : number or str, optional
        The curvature is ``-1/radius**2``. A name keeps it as a constant.
    model : {"half", "ball"}, optional
        Which coordinates: Poincare's half-plane, where the last one is above 0, or the ball of
        radius 1 (the Poincare disk).

    Returns
    -------
    Metric
        The metric.

    Raises
    ------
    ValueError
        If n, radius or model can't be used.

    See Also
    --------
    sphere, flat_space : Other spaces.
    Metric : What you can do with it.

    Examples
    --------
    >>> hyperbolic_space().distance([0, 1], [0, e()])
    Num('1')
    >>> hyperbolic_space(2, model="ball").sectional_curvature()
    lambda x, y: -1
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
    """The metric of ordinary flat space, with or without time.

    Parameters
    ----------
    n : int, optional
        How many dimensions of space.
    time : bool, optional
        If True, there is a first coordinate t for time, as in special relativity. It has the
        sign -1.

    Returns
    -------
    Metric
        The metric.

    Raises
    ------
    ValueError
        If n can't be used.

    See Also
    --------
    sphere, hyperbolic_space : Curved spaces.
    Metric : What you can do with it.

    Examples
    --------
    >>> flat_space(2).distance([0, 0], [3, 4])
    Num('5')
    >>> flat_space(1, time=True)
    lambda t, x: Matrix([[-1, 0], [0, 1]])
    """
    n = _dimension(n)
    f = lambda *x: [-1] * bool(time) + [1] * n
    f._names = ["t"] * bool(time) + _straight_names(n)
    g = Metric(f)
    if not time:
        g._distance = lambda p, q, values: _apart(p, q)
    return g


def product_space(g, h):
    """The metric of all pairs of a point in one space and a point in another.

    Parameters
    ----------
    g, h : Metric
        The two metrics.

    Returns
    -------
    Metric
        The metric of the product. Coordinates of h that have the same name as one of g get a 2
        after it. Constants with the same name are the same constant.

    Raises
    ------
    TypeError
        If g or h isn't a Metric.

    See Also
    --------
    sphere, flat_space : Spaces to start from.

    Examples
    --------
    >>> g = product_space(sphere(), flat_space(1))
    >>> g.coordinates
    ('theta', 'phi', 'x')
    >>> g.scalar_curvature()
    lambda theta, phi, x: 2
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
