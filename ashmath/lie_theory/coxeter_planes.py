"""Pictures of roots and weights: the plane where a root system has its most symmetric shadow."""

from ..abstract_algebra.root_systems import RootSystem
from ..core.functions import cos, pi, sqrt
from ..core.num import Num
from ..linear_algebra.row_reduction import _guarded

__all__ = ["coxeter_plane"]


def coxeter_plane(system, *weight):
    """The roots of a simple Lie algebra, or the weights of a representation, as points in a plane.

    Parameters
    ----------
    system : str or RootSystem
        The root system, like "E8".
    *weight : int, optional
        A highest weight. Then you get the weights of that representation, and without it the roots.

    Returns
    -------
    dict
        {point: how many}, where each point is a pair of numbers (x, y). Several roots or weights can fall on the same point. The points
        are in the order of RootSystem.roots() or RootSystem.weights().

    Raises
    ------
    ValueError
        If there is no such root system, or the weight doesn't fit.

    See Also
    --------
    RootSystem.roots, RootSystem.weights : The same without the plane.

    Notes
    -----
    It is the shadow on the Coxeter plane, seen at right angles. The picture there looks the same after a turn by 360/h degrees, where h
    is RootSystem.coxeter_number(). With rank 2 the plane is everything there is, so nothing is lost. For A1 all points are on a line.
    The longest roots have the length sqrt(2) before the shadow falls.

    Examples
    --------
    >>> hexagon = coxeter_plane("A2")
    >>> len(hexagon)
    6
    >>> {round(x**2 + y**2, 40) for x, y in hexagon}
    {Num('2')}
    >>> len(coxeter_plane("E8")), sum(coxeter_plane("E8").values())
    (240, 240)

    The weights of the representation of A2 of dimension 10:

    >>> sorted(coxeter_plane("A2", 3, 0).values())
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    """
    R = system if isinstance(system, RootSystem) else RootSystem(system)
    if weight:
        weights = R.weights(*weight)
    else:
        weights = {R._as_weight(r): 1 for r in R.roots()}

    @_guarded()
    def work():
        first, second = _directions(R)
        found = {}
        for w, m in weights.items():
            point = tuple(sum((x * c for x, c in zip(w, d)), Num(0)) for d in (first, second))
            key = tuple(int(round(c * 10 ** 30)) for c in point)
            found[key] = (point, found.get(key, (None, 0))[1] + m)
        return list(found.values())
    return {(_clean(x), _clean(y)): m for (x, y), m in work()}


def _clean(x):
    x = x + 0
    return x if abs(x) > Num(10) ** (5 - Num.precision) else Num(0)


def _directions(R):
    """How far along two axes of the plane each fundamental weight goes.

    Color the nodes of the Dynkin diagram black and white, so that neighbors differ. With the unit vectors a_i along the simple roots,
    the matrix 2 - 2 (a_i, a_j) has the eigenvalue 2 cos(pi/h) with an eigenvector c > 0. Take the vectors b_i with (b_i, a_j) = 1 for i = j and
    0 otherwise. The sum of c_i b_i over the black nodes and the one over the white nodes span the plane (Humphreys, Reflection
    Groups and Coxeter Groups, 3.17)."""
    n, A = R.rank, R._cartan
    longest = max(R._lengths)
    lengths = [sqrt(Num(2 * x) / longest) for x in R._lengths]
    if n == 1:
        return [1 / lengths[0]], [Num(0)]
    joined = [[sqrt(Num(A[i][j] * A[j][i])) if i != j else Num(0) for j in range(n)] for i in range(n)]
    color = [0] + [None] * (n - 1)
    pending = [0]
    for i in pending:
        for j in range(n):
            if joined[i][j] and color[j] is None:
                color[j] = 1 - color[i]
                pending.append(j)
    # the eigenvector, one node after the other from an end: h is known, so there is only a linear system
    c = _eigenvector(joined, 2 * cos(pi() / R.coxeter_number()))
    sums = [[c[i] if color[i] == k else Num(0) for i in range(n)] for k in (0, 1)]
    # the products of the b_i with each other are the inverse of those of the a_i
    from ..core.matrix import inverse, Matrix
    B = inverse(Matrix([[Num(1) if i == j else -joined[i][j] / 2 for j in range(n)] for i in range(n)]))

    def dot(u, v):
        return sum((u[i] * B[i, j] * v[j] for i in range(n) for j in range(n)), Num(0))
    first = [x / sqrt(dot(sums[0], sums[0])) for x in sums[0]]
    along = dot(first, sums[1])
    second = [y - along * x for x, y in zip(first, sums[1])]
    size = sqrt(dot(second, second))
    second = [x / size for x in second]
    # the fundamental weight number i is b_i * (length of root i) / 2
    return [[sum((B[i, j] * d[j] for j in range(n)), Num(0)) * lengths[i] / 2 for i in range(n)] for d in (first, second)]


def _eigenvector(joined, value):
    from ..core.matrix import Matrix
    from ..linear_algebra.row_reduction import _null_basis
    n = len(joined)
    M = Matrix([[joined[i][j] - (value if i == j else 0) for j in range(n)] for i in range(n)])
    v = _null_basis(M, Num(10) ** (15 - Num.precision))[0]
    return [x / v[0] for x in v]
