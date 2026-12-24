"""Metric geometry: spaces of finitely many points, balls, and the distance between shapes and spaces."""

from ..core.expressions import Expr
from ..core.functions import atan2, pi, sin, sinh, sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..calculus.series import inf
from .shapes import _number, _point, _positive, _Shape, _zero

__all__ = ["FiniteMetricSpace", "MetricBall", "minkowski_distance", "hausdorff_distance",
           "gromov_hausdorff_distance", "comparison_angle"]


def minkowski_distance(p, q, power=2):
    """The distance between two points in Minkowski's metric.

    Parameters
    ----------
    p, q : Vector, tuple or list
        The points.
    power : number, optional
        2 is the ordinary distance. 1 is the taxicab distance, for ways along the axes only. inf is the
        largest difference of a coordinate, as for the king in chess.

    Returns
    -------
    Num
        ``(|p[0] - q[0]|**power + |p[1] - q[1]|**power + ...)**(1/power)``.

    Raises
    ------
    ValueError
        If power is below 1, because that isn't a metric, or the points have different sizes.

    See Also
    --------
    MetricBall : The ball for a distance.
    FiniteMetricSpace : A set of points with a distance.

    Examples
    --------
    >>> minkowski_distance((0, 0), (3, 4))
    Num('5')
    >>> minkowski_distance((0, 0), (3, 4), 1)
    Num('7')
    >>> minkowski_distance((0, 0), (3, 4), inf)
    Num('4')
    """
    if len(p) != len(q):
        raise ValueError("the points must have the same number of coordinates")
    apart = [abs(a - b) if isinstance(a, Expr) or isinstance(b, Expr) else abs(Num(a) - b) for a, b in zip(p, q)]
    if power is inf or power == float("inf"):
        found = apart[0]
        for d in apart[1:]:                 # the larger one, also in a formula
            found = (found + d + abs(found - d)) / 2 if isinstance(found, Expr) or isinstance(d, Expr) else max(found, d)
        return found
    power = _number(power, "the power")
    if power < 1:
        raise ValueError("the power must be 1 or more, or this isn't a metric")
    if power == 1:
        return sum(apart[1:], apart[0])
    if power == 2:
        return sqrt(sum((d * d for d in apart[1:]), apart[0] * apart[0]))
    return sum((d ** power for d in apart[1:]), apart[0] ** power) ** (1 / power)


class MetricBall(_Shape):
    """All points closer to a center than a radius, for any distance.

    Parameters
    ----------
    center : Vector, tuple or list
        The center.
    radius : number
        The radius.
    distance : function or number, optional
        ``distance(p, q)`` gives the distance of two points. A number is the power for
        minkowski_distance. The ordinary distance if you leave it out.

    Raises
    ------
    ValueError
        If the radius isn't above 0.

    See Also
    --------
    minkowski_distance : Some distances to use.
    Plot.draw : Draws it, in the plane and in space.

    Examples
    --------
    >>> taxi = MetricBall((0, 0), 1, 1)
    >>> taxi.contains((0.5, 0.4)), taxi.contains((0.8, 0.8))
    (True, False)
    >>> MetricBall((0, 0), 1, inf).contains((0.8, 0.8))
    True
    >>> post_office = lambda p, q: abs(p) + abs(q) if p != q else 0      # all ways go through the origin
    >>> MetricBall((3, 0), 4, post_office).contains((0, 0.5))
    True
    """

    def __init__(self, center, radius, distance=2):
        self.center, self.radius = _point(center), _positive(radius, "the radius")
        self._given, self.distance = distance, _function(distance)

    def _inputs(self):
        return self.center, self.radius, self._given

    def contains(self, p):
        """Is the point p in the ball, or on its edge?"""
        d = Num(self.distance(self.center, _point(p, len(self.center))))
        return d <= self.radius or _zero(d - self.radius, self.radius)


def _function(distance):
    """The distance as a function. A number is the power of a Minkowski distance."""
    if distance is None:
        return minkowski_distance
    if distance is not inf and callable(distance):
        return distance
    minkowski_distance((0,), (0,), distance)                   # is it allowed?
    return lambda p, q: minkowski_distance(p, q, distance)


class FiniteMetricSpace:
    """Finitely many points with a distance between any two of them.

    Parameters
    ----------
    points : list
        The points. Anything will do, if distance can work with it.
    distance : function or number, optional
        ``distance(p, q)``, or the power for minkowski_distance. The ordinary distance if you leave it out.

    Raises
    ------
    ValueError
        If the distance isn't a metric. It must be above 0 for different points, the same both ways, and
        never longer than the way over a third point.

    See Also
    --------
    gromov_hausdorff_distance : How different two spaces are.
    MetricBall : A ball in the plane or in space, for any distance.
    Metric : The metric of a curved space.
    Plot.draw : Draws the points as well as the distances allow.

    Notes
    -----
    FiniteMetricSpace.from_matrix takes the distances as rows. FiniteMetricSpace.from_graph takes edges, and
    then the distance is the length of the shortest way along them.

    Examples
    --------
    >>> square = FiniteMetricSpace.from_graph([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")])
    >>> square.distance("a", "c")
    Num('2')
    >>> square.diameter(), square.ball("a", 1)
    (Num('2'), ['a', 'b', 'd'])
    >>> square.euclidean_dimension() is None      # these distances don't fit in any flat space
    True
    >>> square.hyperbolicity()
    Num('1')
    >>> len(square.isometries())
    8
    >>> FiniteMetricSpace([(0, 0), (3, 0), (0, 4)]).euclidean_dimension()
    2
    """

    def __init__(self, points, distance=None):
        self.points, distance = list(points), _function(distance)
        n = len(self.points)
        self._set([[_number(distance(self.points[i], self.points[j]), "a distance") if i != j else Num(0) for j in range(n)]
                   for i in range(n)])

    def _set(self, rows, edges=None):
        self._rows, self._edges = rows, edges
        self._places = {}                                 # for drawing it
        if not rows:
            raise ValueError("a metric space needs a point")
        problem = self._problem()
        if problem:
            raise ValueError(f"this isn't a metric: {problem}")

    @classmethod
    def from_matrix(cls, matrix, names=None):
        """The space whose distances are the rows of a matrix. The points are 0, 1, 2 and so on, or the
        names."""
        rows = [[_number(v, "a distance") for v in row] for row in matrix]
        self = cls.__new__(cls)
        self.points = list(range(len(rows))) if names is None else list(names)
        if any(len(row) != len(rows) for row in rows) or len(self.points) != len(rows):
            raise ValueError("this needs a square matrix, with a name for each row")
        self._set(rows)
        return self

    @classmethod
    def from_graph(cls, edges):
        """The space of the points of a graph. Each edge is (p, q), or (p, q, length)."""
        points, ways = [], {}
        for edge in edges:
            p, q, *more = edge
            for v in (p, q):
                if v not in points:
                    points.append(v)
            i, j, length = points.index(p), points.index(q), _positive(more[0] if more else 1, "a length")
            if i != j:
                ways[i, j] = ways[j, i] = min(length, ways.get((i, j), length))
        n = len(points)
        rows = [[Num(0) if i == j else ways.get((i, j)) for j in range(n)] for i in range(n)]
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    a, b = rows[i][k], rows[k][j]
                    if a is not None and b is not None and (rows[i][j] is None or a + b < rows[i][j]):
                        rows[i][j] = a + b
        if any(v is None for row in rows for v in row):
            raise ValueError("the graph must be in one piece")
        self = cls.__new__(cls)
        self.points = points
        self._set(rows, sorted((i, j) for i, j in ways if i < j))
        return self

    def _problem(self):
        d, n, name = self._rows, len(self._rows), self.points
        for i in range(n):
            if d[i][i] != 0:
                return f"{name[i]} isn't at distance 0 from itself"
            for j in range(i):
                if d[i][j] <= 0:
                    return f"the distance of {name[j]} and {name[i]} isn't above 0"
                if not _zero(d[i][j] - d[j][i], d[i][j]):
                    return f"from {name[i]} to {name[j]} isn't as far as back"
        for i in range(n):
            for j in range(i):
                for k in range(n):
                    way = d[i][k] + d[k][j]
                    if d[i][j] > way and not _zero(d[i][j] - way, way):
                        return f"from {name[i]} to {name[j]} it's shorter over {name[k]}"
        return None

    def _made_by(self):
        if self._edges:
            return "FiniteMetricSpace.from_graph", ([(self.points[i], self.points[j], self._rows[i][j]) for i, j in self._edges],)
        return "FiniteMetricSpace.from_matrix", (self._rows, self.points)

    def __repr__(self):
        n = len(self.points)
        return f"<metric space of {n} point{'' if n == 1 else 's'}>"

    def __len__(self):
        return len(self.points)

    def _place(self, p):
        for k, q in enumerate(self.points):
            if q is p or type(q) is type(p) and q == p:
                return k
        for k, q in enumerate(self.points):
            if q == p:
                return k
        raise ValueError(f"{p!r} isn't a point of this space")

    def distance(self, p, q):
        """The distance between two of its points."""
        return self._rows[self._place(p)][self._place(q)]

    def matrix(self):
        """All distances as a Matrix, in the order of its points."""
        return Matrix(self._rows)

    def ball(self, center, radius):
        """The points at this distance from the center or closer, as a list."""
        row, radius = self._rows[self._place(center)], _number(radius)
        return [p for p, d in zip(self.points, row) if d <= radius]

    def diameter(self):
        """The largest distance."""
        return max(max(row) for row in self._rows)

    def eccentricity(self, p):
        """The distance from p to the point furthest from it."""
        return max(self._rows[self._place(p)])

    def radius(self):
        """The smallest eccentricity."""
        return min(max(row) for row in self._rows)

    def center(self):
        """The points whose eccentricity is the radius, as a list."""
        r = self.radius()
        return [p for p, row in zip(self.points, self._rows) if _zero(max(row) - r, r)]

    def subspace(self, points):
        """The space of only these points, with the same distances."""
        places = [self._place(p) for p in points]
        return FiniteMetricSpace.from_matrix([[self._rows[i][j] for j in places] for i in places], [self.points[i] for i in places])

    def is_ultrametric(self):
        """Are the two longest sides of every triangle equally long? Then the points are like the leaves of a
        tree, all equally far from the root."""
        n, d = len(self), self._rows
        return all(d[i][j] <= max(d[i][k], d[k][j]) or _zero(d[i][j] - max(d[i][k], d[k][j]), d[i][j])
                   for i in range(n) for j in range(i) for k in range(n))

    def gromov_product(self, p, q, base):
        """(p | q) seen from the base: half of d(p, base) + d(q, base) - d(p, q). In a tree that's how long the
        ways from the base to p and to q stay together."""
        i, j, k = self._place(p), self._place(q), self._place(base)
        return (self._rows[i][k] + self._rows[j][k] - self._rows[i][j]) / 2

    def hyperbolicity(self):
        """Gromov's delta: 0 for the points of a tree, and larger the less it looks like one. For any four
        points take the three sums of opposite distances. It's the most that the largest is above the second
        one, divided by 2."""
        n, d, most = len(self), self._rows, Num(0)
        for i in range(n):
            for j in range(i):
                for k in range(j):
                    for m in range(k):
                        _, a, b = sorted((d[i][j] + d[k][m], d[i][k] + d[j][m], d[i][m] + d[j][k]))
                        most = max(most, b - a)
        return most / 2

    def is_tree_like(self):
        """Do the distances fit on a tree?"""
        return _zero(self.hyperbolicity(), self.diameter())

    def isometries(self, other=None):
        """The ways to match its points with those of another space so that all distances stay the same, as
        dicts. Without another space, these are its symmetries."""
        other = self if other is None else other
        n, found = len(self), []
        if len(other) != n:
            return found
        a, b = self._rows, other._rows
        shapes = [[sorted(row) for row in rows] for rows in (a, b)]

        def same(x, y):
            return _zero(x - y, max(x, y))

        def match(places):
            i = len(places)
            if i == n:
                found.append({self.points[k]: other.points[p] for k, p in enumerate(places)})
                return
            for j in range(n):
                if j not in places and all(same(x, y) for x, y in zip(shapes[0][i], shapes[1][j])) and \
                        all(same(a[i][k], b[j][p]) for k, p in enumerate(places)):
                    match(places + [j])
        match([])
        return found

    def is_isometric(self, other):
        """Can its points be matched with those of another space so that all distances are the same?"""
        return bool(self.isometries(other))

    # ---- in a flat space ----

    def _gram(self):
        """The eigenvalues and eigenvectors of the products that its points would have in a flat space,
        counted from their middle. The largest come first."""
        from ..linear_algebra.eigen import eigenvectors
        from ..linear_algebra.orthogonality import gram_schmidt
        n, squares = len(self), [[v * v for v in row] for row in self._rows]
        means = [sum(row, Num(0)) / n for row in squares]
        whole = sum(means, Num(0)) / n
        rows = [[(means[i] + means[j] - squares[i][j] - whole) / 2 for j in range(n)] for i in range(n)]
        found = []
        for value, _, vectors in eigenvectors(Matrix(rows)):
            found += [(value.real, Vector([c.real for c in v]).unit()) for v in gram_schmidt(vectors)]
        return sorted(found, key=lambda f: -f[0])

    def euclidean_dimension(self):
        """The smallest dimension of a flat space that has points with exactly these distances, or None if
        there is none."""
        values = [value for value, _ in self._gram()] if len(self) > 1 else []
        size = max(map(abs, values), default=Num(1))
        # A multiple eigenvalue has fewer digits.
        enough = Num(10) ** -(Num.precision * 2 // 5) * size
        return None if any(v < -enough for v in values) else sum(v > enough for v in values)

    def coordinates(self, dimension=2):
        """A Vector for each point, so that their distances are as close to the right ones as this method can
        get (classical scaling). If euclidean_dimension() is at most this dimension, they are exact."""
        if not isinstance(dimension, int) or dimension < 1:
            raise ValueError("the dimension must be 1 or more")
        axes = [(sqrt(value), v) for value, v in self._gram()[:dimension] if value > 0] if len(self) > 1 else []
        return [Vector([k * v[i] for k, v in axes] + [0] * (dimension - len(axes))) for i in range(len(self))]

    def is_curved_at_least(self, curvature=0):
        """Is the curvature at least this, in the sense of Alexandrov? For any four points, the three angles
        at one of them between the others, in triangles with the same sides in the plane, on a sphere or in the
        hyperbolic plane, must not add up to more than 2*pi."""
        n, d = len(self), self._rows
        for p in range(n):
            others = [k for k in range(n) if k != p]
            for x, a in enumerate(others):
                for y, b in enumerate(others[:x]):
                    for c in others[:y]:
                        total = sum((comparison_angle(d[q][r], d[p][q], d[p][r], curvature)
                                     for q, r in ((a, b), (b, c), (c, a))), Num(0))
                        # An angle close to pi loses half of its digits.
                        if total > 2 * pi() + Num(10) ** -(Num.precision * 2 // 5):
                            return False
        return True


def comparison_angle(opposite, first, second, curvature=0):
    """The angle of a triangle from its three sides, in a space of constant curvature.

    Triangles in any metric space can be compared with these. If theirs are thinner than those for a curvature, the
    space is curved less than that.

    Parameters
    ----------
    opposite : number
        The side opposite the angle.
    first, second : number
        The two sides next to it.
    curvature : number, optional
        0 for the flat plane, above 0 for a sphere, and below 0 for a hyperbolic plane.

    Returns
    -------
    Num
        The angle, from 0 to pi.

    Raises
    ------
    ValueError
        If no triangle with this curvature has these sides.

    See Also
    --------
    FiniteMetricSpace.is_curved_at_least : Uses it for all points of a space.
    HyperbolicPlane.triangle_from_sides : The whole triangle.

    Examples
    --------
    >>> comparison_angle(5, 3, 4) == pi()/2
    True
    >>> comparison_angle(1, 1, 1, curvature=1) > comparison_angle(1, 1, 1) > comparison_angle(1, 1, 1, curvature=-1)
    True
    """
    a, b, c = _positive(opposite, "a side"), _positive(first, "a side"), _positive(second, "a side")
    k = _number(curvature, "the curvature")
    s = (a + b + c) / 2
    if any(s - x < 0 and not _zero(s - x, s) for x in (a, b, c)):
        raise ValueError("one of these sides is longer than the other two together")
    size = sqrt(abs(k))
    if k > 0 and (s * size >= pi()):
        raise ValueError("a triangle with these sides doesn't fit on a sphere of this curvature")

    def f(t):
        t = max(t, Num(0))
        return t if not k else sin(size * t) if k > 0 else sinh(size * t)
    return 2 * atan2(sqrt(f(s - b) * f(s - c)), sqrt(f(s) * f(s - a)))


def hausdorff_distance(first, second, distance=None):
    """The Hausdorff distance of two sets: the furthest that a point of one is from the other set.

    Parameters
    ----------
    first, second : list
        The points of the two sets.
    distance : function or number, optional
        ``distance(p, q)``, or the power for minkowski_distance. The ordinary distance if you leave it out.

    Returns
    -------
    Num
        The distance. It's 0 if both sets have the same points.

    Raises
    ------
    ValueError
        If one of the sets is empty.

    See Also
    --------
    gromov_hausdorff_distance : For spaces that aren't in the same space.

    Examples
    --------
    >>> hausdorff_distance([(0, 0), (1, 0)], [(0, 0), (1, 0), (4, 4)])
    Num('5')
    >>> hausdorff_distance([1, 5], [2, 9], lambda p, q: abs(p - q))
    Num('4')
    """
    first, second, distance = list(first), list(second), _function(distance)
    if not first or not second:
        raise ValueError("both sets need a point")
    rows = [[Num(distance(p, q)) for q in second] for p in first]
    return max(max(min(row) for row in rows), max(min(column) for column in zip(*rows)))


def gromov_hausdorff_distance(first, second):
    """The Gromov-Hausdorff distance: how far two finite metric spaces are from being the same.

    It is the smallest Hausdorff distance that they can have when both are put into one larger space.

    Parameters
    ----------
    first, second : FiniteMetricSpace
        The two spaces.

    Returns
    -------
    Num
        The distance. It's 0 if the spaces are isometric.

    See Also
    --------
    hausdorff_distance : For two sets in the same space.
    FiniteMetricSpace.is_isometric : Is it 0?

    Notes
    -----
    This searches all ways to match the points, which is exact, but gets slow for more than about 8 points.

    Examples
    --------
    >>> triangle = FiniteMetricSpace.from_matrix([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    >>> point = FiniteMetricSpace.from_matrix([[0]])
    >>> gromov_hausdorff_distance(triangle, point)
    Num('0.5')
    >>> path = FiniteMetricSpace.from_graph([(1, 2), (2, 3)])
    >>> gromov_hausdorff_distance(triangle, path)
    Num('0.5')
    """
    a, b = first._rows, second._rows
    n, m = len(a), len(b)
    values = sorted({abs(x - y) for i, p in enumerate(a) for x in p[i:] for j, q in enumerate(b) for y in q[j:]})
    least = abs(first.diameter() - second.diameter())       # no matching can do better
    values = [v for v in values if v >= least] or [least]
    pairs = [(i, j) for i in range(n) for j in range(m)]

    def fits(most):
        """Can all points be matched so that no distance changes by more than this?"""
        good = {p: 0 for p in pairs}                         # those that go together with each, as bits
        for x, p in enumerate(pairs):
            for y, q in enumerate(pairs):
                if abs(a[p[0]][q[0]] - b[p[1]][q[1]]) <= most:
                    good[p] |= 1 << y
        needs = [sum(1 << x for x, p in enumerate(pairs) if p[side] == k) for side, k in
                 [(0, i) for i in range(n)] + [(1, j) for j in range(m)]]

        def match(allowed, open_):
            if not open_:
                return True
            need = min(open_, key=lambda w: bin(w & allowed).count("1"))
            options = need & allowed
            while options:
                x = (options & -options).bit_length() - 1
                options &= options - 1
                if match(allowed & good[pairs[x]], [w for w in open_ if not w >> x & 1]):
                    return True
            return False
        return match((1 << len(pairs)) - 1, needs)
    low, high = 0, len(values) - 1
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if fits(values[middle]) else (middle + 1, high)
    return values[low] / 2
