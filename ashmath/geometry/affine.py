"""Affine geometry: affine maps, affine subspaces, barycentric coordinates and convex hulls."""

from ..core.functions import cos, sin
from ..core.matrix import det, inverse, Matrix
from ..core.num import Num
from ..core.vector import dot, Vector
from .conics import Conic, Quadric
from .euclidean import Circle, Line, Plane, Polygon, Sphere, Triangle
from .shapes import _number, _point, _points, _same, _Shape, _size, _square, _zero

__all__ = ["AffineMap", "AffineSubspace", "affine_combination", "barycentric", "convex_hull"]


class AffineMap(_Shape):
    """An affine map: a linear map and then a shift, ``p -> A p + shift``.

    Affine maps keep straight lines straight, parallel lines parallel, and the middle in the middle.

    Parameters
    ----------
    matrix : Matrix or list of rows
        The square matrix A.
    shift : Vector, tuple or list, optional
        Where the origin goes. 0 if you leave it out.

    Raises
    ------
    ValueError
        If the matrix isn't square, or the shift has another size.

    See Also
    --------
    ProjectiveMap : Maps that keep lines straight, but not parallel.
    LinearMap : Without the shift.
    Plot.draw : Shows what the map does to a grid.

    Notes
    -----
    f(p) is where the point p goes, and f(shape) works for lines, circles, polygons, conics, planes,
    spheres and so on. ``f @ g`` does g first and then f, and ``f.inverse()`` goes back.

    AffineMap.translation, rotation, scaling, shear and reflection make the usual ones, and
    AffineMap.from_points finds the map that takes some points to others.

    Examples
    --------
    >>> f = AffineMap([[2, 0], [0, 1]], (1, 0))
    >>> f((3, 4))
    Vector(7, 4)
    >>> f(Circle((0, 0), 1)).describe()
    'ellipse'
    >>> f.inverse()(f((3, 4)))
    Vector(3, 4)
    >>> g = AffineMap.from_points([(0, 0), (1, 0), (0, 1)], [(1, 1), (1, 2), (0, 1)])
    >>> g.describe(), g.fixed_points()
    ('rotation', <the point Vector(0, 1)>)
    """

    def __init__(self, matrix, shift=None):
        rows = matrix.entries if isinstance(matrix, Matrix) else matrix
        self.matrix = Matrix([[_number(v) for v in row] for row in rows])
        n, columns = self.matrix.shape
        if n != columns:
            raise ValueError("an affine map needs a square matrix")
        self.shift = Vector([0] * n) if shift is None else _point(shift, n)

    def _inputs(self):
        return [list(row) for row in self.matrix.entries], self.shift

    # ---- the usual ones ----

    @classmethod
    def translation(cls, *way):
        """Moves everything by a vector: translation(1, 2) or translation((1, 2))."""
        way = _point(way[0] if len(way) == 1 and isinstance(way[0], (Vector, list, tuple)) else way)
        return cls(Matrix.identity(len(way)), way)

    @classmethod
    def _around(cls, matrix, center):
        center = _point(center)
        return cls(matrix, center - Matrix(matrix) @ center)

    @classmethod
    def rotation(cls, angle, center=(0, 0)):
        """Turns the plane by an angle around a point, to the left if the angle is above 0."""
        angle = _number(angle)
        c, s = cos(angle), sin(angle)
        return cls._around([[c, -s], [s, c]], _point(center, 2))

    @classmethod
    def scaling(cls, *factors, center=None):
        """Makes everything larger or smaller, seen from the center, which is the origin if you leave it out.
        scaling(2) is for the plane. scaling(2, 1) has a factor for each axis."""
        factors = [_number(k) for k in factors]
        if len(factors) == 1:
            factors = factors * (2 if center is None else len(center))
        return cls._around(Matrix.diagonal(factors), [0] * len(factors) if center is None else center)

    @classmethod
    def shear(cls, x=0, y=0):
        """The shear of the plane that takes (x, y) to (x + k*y, y) for shear(k). shear(0, k) goes along
        the y axis."""
        return cls([[1, x], [y, 1]])

    @classmethod
    def reflection(cls, mirror):
        """The reflection in a Line of the plane or a Plane in space. For a point it is the one that
        takes everything to the other side of that point."""
        if isinstance(mirror, Line):
            mirror._flat()
            n, start = Vector(-mirror.direction[1], mirror.direction[0]), mirror.first
        elif isinstance(mirror, Plane):
            n, start = mirror.normal, mirror.point
        else:
            start = _point(mirror)
            return cls._around([[-int(i == j) for j in range(len(start))] for i in range(len(start))], start)
        long, size = _square(n), len(n)
        return cls._around([[int(i == j) - 2 * n[i] * n[j] / long for j in range(size)] for i in range(size)], start)

    @classmethod
    def from_points(cls, points, images):
        """The map that takes these points to these images. In the plane that takes 3 points that
        aren't on one line, and in space 4 that aren't in one plane."""
        points, images = _points(points), _points(images)
        n = len(points[0])
        if len(points) != n + 1 or len(images) != n + 1 or len(images[0]) != n:
            raise ValueError(f"in {n} dimensions this needs {n + 1} points and {n + 1} images")
        ways, goals = [Matrix.from_columns(*[p - group[0] for p in group[1:]]) for group in (points, images)]
        if not AffineSubspace.through(*points).dimension == n:
            raise ValueError("these points don't fix the map, because they are on one line or in one plane")
        matrix = goals @ inverse(ways)
        return cls(matrix, images[0] - matrix @ points[0])

    # ---- using it ----

    def __call__(self, thing):
        if isinstance(thing, (Vector, tuple, list)):
            return self.matrix @ _point(thing, len(self.shift)) + self.shift
        if hasattr(thing, "_mapped"):                  # it's made of points
            return thing._mapped(self)
        scale = self._scale()
        if isinstance(thing, (Circle, Sphere)) and scale is not None:
            if isinstance(thing, Circle) and thing.normal is not None:
                return Circle(self(thing.center), thing.radius * scale, self.matrix @ thing.normal)
            return type(thing)(self(thing.center), thing.radius * scale)
        if isinstance(thing, Circle):
            thing = thing.conic()
        if isinstance(thing, Sphere):
            thing = Quadric(thing.equation())
        if isinstance(thing, (Conic, Quadric, Plane)):
            back = self.inverse()
            m = Matrix([list(row) + [b] for row, b in zip(back.matrix, back.shift)] + [[0] * len(self.shift) + [1]])
            if isinstance(thing, Plane):
                return Plane(self(thing.point), back.matrix.T @ thing.normal)
            moved = m.T @ thing.matrix() @ m
            return Conic.from_matrix(moved) if isinstance(thing, Conic) else Quadric(moved)
        raise TypeError(f"an affine map can't be used on a {type(thing).__name__}")

    def __matmul__(self, other):
        if not isinstance(other, AffineMap):
            return NotImplemented
        if len(self.shift) != len(other.shift):
            raise ValueError("these maps are for spaces of different dimensions")
        return AffineMap(self.matrix @ other.matrix, self.matrix @ other.shift + self.shift)

    def __eq__(self, other):
        if not isinstance(other, AffineMap):
            return NotImplemented
        return len(self.shift) == len(other.shift) and _same(self.shift, other.shift) and \
            all(_same(a, b) for a, b in zip(self.matrix, other.matrix))

    __hash__ = None

    def inverse(self):
        """The map that goes back. If the map makes everything flat, there is none, and that raises a
        ZeroDivisionError."""
        back = inverse(self.matrix)
        return AffineMap(back, -(back @ self.shift))

    def det(self):
        """How many times larger it makes areas, or volumes in space. It's below 0 if left and right are
        swapped."""
        return det(self.matrix)

    def _scale(self):
        """How many times longer it makes everything, or None if that depends on the direction."""
        both = self.matrix.T @ self.matrix
        size = both[0, 0]
        n = len(self.shift)
        if size and all(_zero(both[i, j] - (size if i == j else 0), size) for i in range(n) for j in range(n)):
            return size.sqrt()
        return None

    def is_isometry(self):
        """Does it keep all distances?"""
        scale = self._scale()
        return scale is not None and _zero(scale - 1)

    def is_similarity(self):
        """Does it keep all angles?"""
        return self._scale() is not None

    def fixed_points(self):
        """The points that stay where they are, as an AffineSubspace, or None if there are none."""
        n = len(self.shift)
        rows = [[self.matrix[i, j] - int(i == j) for j in range(n)] for i in range(n)]
        return _solutions(rows, [-c for c in self.shift])

    def describe(self):
        """What it is: "identity", "translation", "scaling", "reflection" and so on. In the plane also
        "rotation", "glide reflection", "spiral similarity" and "shear"."""
        n, scale, size = len(self.shift), self._scale(), _size(*self.matrix)
        first = self.matrix[0, 0]
        if all(_zero(self.matrix[i, j] - (first if i == j else 0), size) for i in range(n) for j in range(n)):
            if _zero(first - 1):
                return "identity" if _zero(abs(self.shift)) else "translation"
            return "scaling" if first else "everything to one point"
        whole = self.det()
        if _zero(whole, size ** n):
            return "projection" if self @ self == self else "flattening map"
        if scale is None:
            if n == 2 and _zero(whole - 1, size) and _zero(self.matrix.trace() - 2, size):
                return "shear" if self.fixed_points() is not None else "shear and translation"
            return "affine map"
        if not _zero(scale - 1):
            return "spiral similarity" if n == 2 and whole > 0 else "similarity"
        fixed = self.fixed_points()
        if n == 2:
            return "rotation" if whole > 0 else "reflection" if fixed is not None else "glide reflection"
        if n == 3 and whole > 0:
            return "rotation" if fixed is not None else "screw motion"
        return "reflection" if fixed is not None and fixed.dimension == n - 1 else "isometry"


def _solutions(rows, right):
    """The AffineSubspace of all x with rows @ x = right, or None."""
    n = len(rows[0])
    rows = [list(row) + [r] for row, r in zip(rows, right)]
    size = _size(*rows)
    places, k = [], 0
    for j in range(n):
        if k == len(rows):
            break
        i = max(range(k, len(rows)), key=lambda i: abs(rows[i][j]))
        if _zero(rows[i][j], size):
            continue
        rows[k], rows[i] = rows[i], rows[k]
        rows[k] = [v / rows[k][j] for v in rows[k]]
        rows = [row if i == k else [v - row[j] * w for v, w in zip(row, rows[k])] for i, row in enumerate(rows)]
        places.append(j)
        k += 1
    if any(not _zero(row[n], size) for row in rows[k:]):
        return None
    start = [Num(0)] * n
    for row, j in zip(rows, places):
        start[j] = row[n]
    ways = []
    for free in range(n):
        if free not in places:
            way = [Num(0)] * n
            way[free] = Num(1)
            for row, j in zip(rows, places):
                way[j] = -row[free]
            ways.append(way)
    return AffineSubspace(start, *ways)


class AffineSubspace(_Shape):
    """A flat space inside a larger one that doesn't have to go through the origin: a point, a line, a
    plane, or the like in more dimensions.

    Parameters
    ----------
    point : Vector, tuple or list
        A point of it.
    *directions : Vector, tuple or list
        The directions in which it goes on. Those that follow from the others are left out.

    Raises
    ------
    ValueError
        If the sizes don't fit together.

    See Also
    --------
    Subspace : One that does go through the origin.
    Line, Plane : With more methods for these.

    Examples
    --------
    >>> a = AffineSubspace.through((1, 0, 0), (0, 1, 0), (0, 0, 1))
    >>> a.dimension
    2
    >>> a.contains((2, -1, 0))
    True
    >>> a.intersection(AffineSubspace((0, 0, 0), (1, 1, 2)))
    <the point Vector(0.25, 0.25, 0.5)>
    >>> AffineSubspace((0, 0, 1), (1, 0, 0)).distance(AffineSubspace((0, 0, 0), (0, 1, 0)))
    Num('1')
    """

    def __init__(self, point, *directions):
        self.point = _point(point)
        self.directions, self._straight = [], []         # _straight: at right angles, of length 1
        for way in _points(directions, len(self.point)):
            size, rest = abs(way), way
            for _ in range(2):                           # the second time removes the rounding of the first
                for u in self._straight:
                    rest = rest - u * dot(rest, u)
            if size and not _zero(abs(rest), size):
                self.directions.append(way)
                self._straight.append(rest.unit())

    def _inputs(self):
        return (self.point, *self.directions)

    def _mapped(self, f):
        start = f(self.point)
        return AffineSubspace(start, *[f(self.point + way) - start for way in self.directions])

    def __repr__(self):
        if not self.directions:
            return f"<the point {self.point}>"
        name = {1: "line", 2: "plane"}.get(self.dimension, f"{self.dimension}-dimensional space")
        return f"<the {name} through {self.point} along {', '.join(map(str, self.directions))}>"

    @classmethod
    def through(cls, *points):
        """The smallest one that holds all these points."""
        points = _points(points)
        if not points:
            raise ValueError("this needs at least one point")
        return cls(points[0], *[p - points[0] for p in points[1:]])

    @property
    def dimension(self):
        """0 for a point, 1 for a line, 2 for a plane, and so on."""
        return len(self.directions)

    def closest(self, p):
        """Its point closest to p."""
        way, found = _point(p, len(self.point)) - self.point, self.point
        for u in self._straight:
            found = found + u * dot(way, u)
        return found

    def contains(self, other):
        """Is a point, or another affine subspace, inside this one?"""
        if isinstance(other, AffineSubspace):
            return self.contains(other.point) and all(self.contains(other.point + way) for way in other.directions)
        p = _point(other, len(self.point))
        return _zero(abs(p - self.closest(p)), _size(p, self.point))

    def __eq__(self, other):
        if not isinstance(other, AffineSubspace):
            return NotImplemented
        return self.dimension == other.dimension and self.contains(other)

    __hash__ = None

    def distance(self, other):
        """The shortest distance to a point or another affine subspace."""
        if isinstance(other, AffineSubspace):
            whole = AffineSubspace(self.point, *self._straight, *other._straight)
            return whole.distance(other.point)
        p = _point(other, len(self.point))
        found = abs(p - self.closest(p))
        return Num(0) if _zero(found, _size(p, self.point)) else found

    def span(self, other):
        """The smallest one that holds both. other can also be a point."""
        if not isinstance(other, AffineSubspace):
            other = AffineSubspace(other)
        return AffineSubspace(self.point, *self.directions, other.point - self.point, *other.directions)

    def intersection(self, other):
        """What both have in common, as an AffineSubspace, or None if that's nothing."""
        if not isinstance(other, AffineSubspace):
            raise TypeError("this needs another AffineSubspace")
        n, ways = _point(other.point, len(self.point)), self.directions + [-w for w in other.directions]
        if not ways:
            return self if self.contains(other.point) else None
        found = _solutions([[w[i] for w in ways] for i in range(len(n))], list(other.point - self.point))
        if found is None:
            return None
        k = self.dimension

        def place(t):
            p = self.point * 0
            for c, w in zip(list(t)[:k], self.directions):
                p = p + w * c
            return p
        return AffineSubspace(self.point + place(found.point), *[place(w) for w in found.directions])

    def is_parallel(self, other):
        """Do all directions of the smaller one belong to the larger one?"""
        small, large = sorted((self, other), key=lambda s: s.dimension)
        large = AffineSubspace(large.point * 0, *large.directions)
        return all(large.contains(w.unit()) for w in small.directions)


def affine_combination(points, weights):
    """The point that is a weighted average of some points.

    Parameters
    ----------
    points : list of Vector, tuple or list
        The points.
    weights : list of number
        A weight for each. Only how they compare counts, because they are divided by their sum.

    Returns
    -------
    Vector
        The sum of weight*point, divided by the sum of the weights.

    Raises
    ------
    ValueError
        If there aren't as many weights as points, or the weights add up to 0.

    See Also
    --------
    barycentric : Goes the other way.
    convex_hull : All those with weights of 0 or more.

    Examples
    --------
    >>> affine_combination([(0, 0), (4, 0), (0, 4)], [2, 1, 1])
    Vector(1, 1)
    >>> affine_combination([(0, 0), (1, 1)], [-1, 2])
    Vector(2, 2)
    """
    points, weights = _points(points), [_number(w, "a weight") for w in weights]
    if len(points) != len(weights) or not points:
        raise ValueError(f"there are {len(points)} points, but {len(weights)} weights")
    whole = sum(weights, Num(0))
    if _zero(whole, _size(weights)):
        raise ValueError("the weights can't add up to 0")
    total = points[0] * 0
    for p, w in zip(points, weights):
        total = total + p * w
    return total / whole


def barycentric(point, corners):
    """The barycentric coordinates of a point: the weights of the corners that give it.

    Parameters
    ----------
    point : Vector, tuple or list
        The point.
    corners : Triangle or list of Vector, tuple or list
        The corners of a triangle, or in space of a tetrahedron. Also the two ends of a segment.

    Returns
    -------
    Vector
        One number for each corner. They add up to 1. If all are above 0, the point is inside.

    Raises
    ------
    ValueError
        If the corners are on one line (or in one plane), or the point isn't in the space that they
        span.

    See Also
    --------
    affine_combination : Goes the other way.

    Examples
    --------
    >>> barycentric((1, 1), [(0, 0), (4, 0), (0, 4)])
    Vector(0.5, 0.25, 0.25)
    >>> barycentric((4, 4), Triangle((0, 0), (4, 0), (0, 4)))
    Vector(-1, 1, 1)
    """
    corners = _points(corners.points if isinstance(corners, Triangle) else corners)
    point = _point(point, len(corners[0]))
    if AffineSubspace.through(*corners).dimension != len(corners) - 1:
        raise ValueError("the corners don't fix these coordinates, because they are on one line or in one plane")
    rows = [[p[i] for p in corners] for i in range(len(point))] + [[Num(1)] * len(corners)]
    found = _solutions(rows, list(point) + [Num(1)])
    if found is None:
        raise ValueError("the point isn't in the space of the corners")
    return found.point


def convex_hull(points):
    """The smallest convex polygon around points in the plane, like a rubber band around nails.

    Parameters
    ----------
    points : list of Vector, tuple or list
        The points.

    Returns
    -------
    Polygon
        Its corners go around to the left. Points on its sides aren't corners.

    Raises
    ------
    ValueError
        If all points are on one line.

    See Also
    --------
    Polygon : What you can do with it.

    Examples
    --------
    >>> convex_hull([(0, 0), (2, 1), (4, 0), (2, 3), (2, 0), (1, 1)])
    Polygon((0, 0), (4, 0), (2, 3))
    """
    found = sorted(_points(points, 2), key=lambda p: (p[0], p[1]))
    points = [p for k, p in enumerate(found) if not k or not _same(p, found[k - 1])]

    def half(points):
        line = []
        for p in points:
            while len(line) > 1:
                u, v = line[-1] - line[-2], p - line[-1]
                turn = u[0] * v[1] - u[1] * v[0]
                if turn > 0 and not _zero(turn, abs(u) * abs(v)):
                    break
                line.pop()
            line.append(p)
        return line[:-1]
    corners = half(points) + half(points[::-1])
    if len(corners) < 3:
        raise ValueError("these points are all on one line")
    return Polygon(*corners)
