"""Projective geometry: points at infinity, cross ratios, projective maps and finite planes."""

from ..calculus.series import inf
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from .affine import AffineMap
from .conics import Conic
from .euclidean import _Straight, Circle, Line, Polygon
from .shapes import _number, _point, _Shape, _zero

__all__ = ["ProjectivePoint", "ProjectiveLine", "ProjectiveMap", "ProjectivePlane", "cross_ratio",
           "harmonic_conjugate", "pascal_line", "desargues"]


# ---------------------------------------------------------------------------
# Three numbers, which are real or from a finite field
# ---------------------------------------------------------------------------

def _is_element(v):
    from ..abstract_algebra.rings import RingElement
    return isinstance(v, RingElement)


def _triple(numbers, what):
    if len(numbers) == 1:
        numbers = numbers[0]
    numbers = list(numbers)
    if len(numbers) != 3:
        raise ValueError(f"a projective {what} needs three coordinates")
    element = next((v for v in numbers if _is_element(v)), None)
    if element is None:
        numbers = [_number(v, "a coordinate") for v in numbers]
    else:
        numbers = [element.ring(v) for v in numbers]
    if all(_none(v) for v in numbers):
        raise ValueError("the three coordinates can't all be 0")
    if element is not None:                      # the same point is always written the same way
        last = next(v for v in reversed(numbers) if v != 0)
        numbers = [v / last for v in numbers]
    return tuple(numbers)


def _none(v, size=1):
    """Is it 0?"""
    return v == 0 if _is_element(v) else _zero(v, size)


def _large(v):
    """The size of the numbers, to compare rounding errors with."""
    return 1 if _is_element(v[0]) else max(map(abs, v))


def _crossed(p, q):
    return (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0])


def _dotted(p, q):
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]


def _through_zero(p, q):
    """Is p*q = 0? For a point and a line: is it on the line?"""
    return _none(_dotted(p, q), _large(p) * _large(q))


class _Projective(_Shape):
    """A point or a line."""

    def __init__(self, *numbers):
        self.numbers = _triple(numbers, self._what)

    def _inputs(self):
        return self.numbers

    def __iter__(self):
        return iter(self.numbers)

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        size = _large(self.numbers) * _large(other.numbers)
        return all(_none(v, size) for v in _crossed(self.numbers, other.numbers))

    __hash__ = None

    def _with(self, other, kind):
        if type(other) is not type(self):
            raise TypeError(f"this needs another {type(self).__name__}")
        found = _crossed(self.numbers, other.numbers)
        size = _large(self.numbers) * _large(other.numbers)
        if all(_none(v, size) for v in found):
            raise ValueError(f"these two {self._what}s are the same")
        return kind(*found)


class ProjectivePoint(_Projective):
    """A point of the projective plane, by three homogeneous coordinates.

    (x, y, z) and (2*x, 2*y, 2*z) are the same point. If z isn't 0, it's the point (x/z, y/z) of the
    ordinary plane. If z is 0, it's the point at infinity in the direction (x, y).

    Parameters
    ----------
    x, y, z : number or element of a finite field
        The coordinates, not all 0. Or one list of them.

    Raises
    ------
    ValueError
        If they are all 0.

    See Also
    --------
    ProjectiveLine : The lines through them.
    ProjectivePlane : All points over a finite field.

    Examples
    --------
    >>> p = ProjectivePoint(2, 4, 2)
    >>> p.affine()
    Vector(1, 2)
    >>> p == ProjectivePoint(1, 2, 1)
    True
    >>> p.join(ProjectivePoint.at((0, 0)))
    ProjectiveLine(4, -2, 0)
    >>> ProjectivePoint(1, 0, 0).is_infinite()
    True
    """

    _what = "point"

    @classmethod
    def at(cls, point):
        """The projective point for an ordinary point (x, y)."""
        x, y = point if len(point) == 2 and any(map(_is_element, point)) else _point(point, 2)
        return cls(x, y, 1)

    def is_infinite(self):
        """Is it at infinity?"""
        return _none(self.numbers[2], _large(self.numbers))

    def affine(self):
        """The ordinary point (x/z, y/z). A point at infinity has none, so that raises a
        ZeroDivisionError."""
        if self.is_infinite():
            raise ZeroDivisionError("this point is at infinity")
        x, y, z = self.numbers
        return (x / z, y / z) if _is_element(z) else Vector(x / z, y / z)

    def join(self, other):
        """The ProjectiveLine through this point and another one."""
        return self._with(other, ProjectiveLine)

    def dual(self):
        """The line with the same three coordinates. Points on a line become lines through a point."""
        return ProjectiveLine(*self.numbers)


class ProjectiveLine(_Projective):
    """A line of the projective plane: the points (x, y, z) where ``a*x + b*y + c*z = 0``.

    Any two of them meet. Parallel lines do so at infinity.

    Parameters
    ----------
    a, b, c : number or element of a finite field
        The coefficients, not all 0. Or one list of them.

    Raises
    ------
    ValueError
        If they are all 0.

    See Also
    --------
    ProjectivePoint : The points on them.
    Line : A line of the ordinary plane.

    Examples
    --------
    >>> l = ProjectiveLine.of(Line((0, 0), (1, 1)))
    >>> m = ProjectiveLine.of(Line((0, 1), (1, 2)))
    >>> l.meet(m).is_infinite()
    True
    >>> l.contains(ProjectivePoint(3, 3, 1))
    True
    >>> ProjectiveLine(0, 0, 1).is_infinite()
    True
    """

    _what = "line"

    @classmethod
    def of(cls, line):
        """The projective line for an ordinary Line."""
        return cls(*line.coefficients())

    def is_infinite(self):
        """Is it the line at infinity, with all the points at infinity?"""
        size = _large(self.numbers)
        return _none(self.numbers[0], size) and _none(self.numbers[1], size)

    def affine(self):
        """The ordinary Line. The line at infinity has none, so that raises a ValueError."""
        if self.is_infinite():
            raise ValueError("this is the line at infinity")
        if _is_element(self.numbers[0]):
            raise ValueError("a line over a finite field can't be a Line")
        return Line.from_equation(*self.numbers)

    def meet(self, other):
        """The ProjectivePoint where this line and another one meet."""
        return self._with(other, ProjectivePoint)

    def contains(self, point):
        """Is a ProjectivePoint on it?"""
        if not isinstance(point, ProjectivePoint):
            point = ProjectivePoint.at(point)
        return _through_zero(self.numbers, point.numbers)

    def dual(self):
        """The point with the same three coordinates. Lines through a point become points on a line."""
        return ProjectivePoint(*self.numbers)


def _as_point(p):
    return p if isinstance(p, ProjectivePoint) else ProjectivePoint.at(p)


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------

def _adjugate(m):
    """The matrix with m @ adjugate = det(m) * identity."""
    columns = _crossed(m[1], m[2]), _crossed(m[2], m[0]), _crossed(m[0], m[1])
    return [[c[i] for c in columns] for i in range(3)]


def _times(m, v):
    return [_dotted(row, v) for row in m]


def _turned_over(m):
    return [list(row) for row in zip(*m)]


class ProjectiveMap(_Shape):
    """A projective map, or homography: a linear map of the three homogeneous coordinates.

    It keeps lines straight, but parallel lines can become lines that meet, as in a photo of a railway.

    Parameters
    ----------
    matrix : Matrix or list of rows
        A 3 by 3 matrix with an inverse. A multiple of it is the same map.

    Raises
    ------
    ValueError
        If the matrix isn't 3 by 3, or has no inverse.

    See Also
    --------
    AffineMap : Keeps parallel lines parallel.
    cross_ratio : What these maps don't change.
    Plot.draw : Shows what the map does to a grid.

    Notes
    -----
    f(p) works for points of the plane, projective points and lines, and for lines, circles, conics,
    segments and polygons. A point (x, y) that goes to infinity gives a ProjectivePoint. ``f @ g`` does g
    first and then f.

    Examples
    --------
    >>> square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    >>> f = ProjectiveMap.from_points(square, [(0, 0), (4, 0), (3, 1), (1, 1)])
    >>> f((0.5, 0.5))
    Vector(2, 0.66666666666666666666666666666666666666666666666667)
    >>> f(Circle((0.5, 0.5), 0.5)).describe()
    'ellipse'
    >>> f.inverse()((3, 1))
    Vector(1, 1)
    """

    def __init__(self, matrix):
        rows = matrix.entries if isinstance(matrix, Matrix) else [list(r) for r in matrix]
        if len(rows) != 3 or any(len(r) != 3 for r in rows):
            raise ValueError("a projective map needs a 3 by 3 matrix")
        element = next((v for r in rows for v in r if _is_element(v)), None)
        self.rows = [[_number(v) if element is None else element.ring(v) for v in r] for r in rows]
        size = max(map(_large, self.rows))
        if _none(_dotted(self.rows[0], _crossed(self.rows[1], self.rows[2])), size ** 3):
            raise ValueError("this matrix has no inverse")

    def _inputs(self):
        return ([list(r) for r in self.rows],)

    @classmethod
    def of(cls, affine):
        """The projective map that does the same as an AffineMap of the plane."""
        if not isinstance(affine, AffineMap) or len(affine.shift) != 2:
            raise ValueError("this needs an AffineMap of the plane")
        return cls([list(row) + [s] for row, s in zip(affine.matrix, affine.shift)] + [[0, 0, 1]])

    @classmethod
    def from_points(cls, points, images):
        """The map that takes four points to four others. No three of them may be on one line, neither of
        the points nor of the images."""
        def frame(points):
            points = [_as_point(p) for p in points]
            if len(points) != 4:
                raise ValueError("a projective map is fixed by four points and their images")
            for k in range(4):
                p, q, r = [o.numbers for j, o in enumerate(points) if j != k]
                if _none(_dotted(p, _crossed(q, r)), _large(p) * _large(q) * _large(r)):
                    raise ValueError("no three of the four points may be on one line")
            columns = _turned_over([p.numbers for p in points[:3]])
            weights = _times(_adjugate(columns), points[3].numbers)
            return [[v * w for v, w in zip(row, weights)] for row in columns]
        start, goal = frame(points), frame(images)
        back = _adjugate(start)
        return cls([_times(_turned_over(back), row) for row in goal])

    def matrix(self):
        """Its rows, as a Matrix for real numbers and else as a list."""
        return [list(r) for r in self.rows] if _is_element(self.rows[0][0]) else Matrix(self.rows)

    def __call__(self, thing):
        if isinstance(thing, ProjectivePoint):
            return ProjectivePoint(*_times(self.rows, thing.numbers))
        if isinstance(thing, ProjectiveLine):
            return ProjectiveLine(*_times(_turned_over(_adjugate(self.rows)), thing.numbers))
        if isinstance(thing, (Vector, tuple, list)):
            found = self(ProjectivePoint.at(thing))
            return found if found.is_infinite() else found.affine()
        if isinstance(thing, Line):
            return self(ProjectiveLine.of(thing)).affine()
        if isinstance(thing, Circle):
            thing = thing.conic()
        if isinstance(thing, Conic):
            back = _adjugate(self.rows)
            size = _large([_large(r) for r in back])
            back = [[v / size for v in r] for r in back]
            m = [list(r) for r in thing.matrix()]
            turned = _turned_over(back)
            return Conic.from_matrix([[_dotted(row, _times(m, column)) for column in turned] for row in turned])
        if isinstance(thing, (_Straight, Polygon)):
            points = thing.points if isinstance(thing, Polygon) else [thing.first, thing.second]
            depths = [_dotted(self.rows[2], (p[0], p[1], Num(1))) for p in points]
            if thing._low is None if isinstance(thing, _Straight) else False:
                raise TypeError("use a Line or a Segment here")
            if isinstance(thing, _Straight) and thing._high is None:
                raise TypeError("a Ray can turn into a segment, so use a Line or a Segment here")
            size = _large(self.rows[2]) * max([Num(1)] + [abs(c) for p in points for c in p])
            if any(_none(d, size) for d in depths) or min(depths) < 0 < max(depths):
                raise ValueError("this map takes a part of it to infinity")
            return thing._mapped(self)
        raise TypeError(f"a projective map can't be used on a {type(thing).__name__}")

    def __matmul__(self, other):
        if not isinstance(other, ProjectiveMap):
            return NotImplemented
        columns = _turned_over(other.rows)
        return ProjectiveMap([[_dotted(row, c) for c in columns] for row in self.rows])

    def __eq__(self, other):
        if not isinstance(other, ProjectiveMap):
            return NotImplemented
        a, b = [v for r in self.rows for v in r], [v for r in other.rows for v in r]
        k = next(k for k, v in enumerate(a) if not _none(v, _large(a)))
        size = _large(a) * _large(b)
        return all(_none(v * b[k] - w * a[k], size) for v, w in zip(a, b))

    __hash__ = None

    def inverse(self):
        """The map that goes back."""
        return ProjectiveMap(_adjugate(self.rows))

    def is_affine(self):
        """Does it keep points at infinity there? Then it's an AffineMap too."""
        size = max(map(_large, self.rows))
        return _none(self.rows[2][0], size) and _none(self.rows[2][1], size)

    def fixed_points(self):
        """Its separate fixed points, as a list of ProjectivePoints. If all points of a line stay where they
        are, the list has two of them. Only for real numbers."""
        from ..linear_algebra.eigen import eigenvectors
        if _is_element(self.rows[0][0]):
            raise ValueError("fixed points are only for real numbers")
        found = []
        for value, _, vectors in eigenvectors(Matrix(self.rows)):
            if _zero(value.imag, abs(value)):
                found += [ProjectivePoint(*[c.real for c in v]) for v in vectors]
        return found


# ---------------------------------------------------------------------------
# Cross ratios and theorems
# ---------------------------------------------------------------------------

def _on_a_line(things):
    """Numbers (s, t) for points on one line (or lines through one point), so that the determinants of
    pairs are in the right proportion."""
    if all(isinstance(t, ProjectiveLine) for t in things):
        things = [t.dual() for t in things]
    points = [_as_point(t).numbers for t in things]
    first = points[0]
    second = next((p for p in points[1:] if ProjectivePoint(*p) != ProjectivePoint(*first)), None)
    if second is None:
        raise ValueError("these points are all the same")
    line = _crossed(first, second)
    if not all(_through_zero(line, p) for p in points):
        raise ValueError("these points aren't on one line, or these lines don't go through one point")
    k = max(range(3), key=lambda k: abs(line[k])) if not _is_element(line[0]) else \
        next(k for k in range(3) if line[k] != 0)
    i, j = [n for n in range(3) if n != k]
    return [(p[i], p[j]) for p in points]


def cross_ratio(a, b, c, d):
    """The cross ratio (a, b; c, d) of four points on a line, or of four lines through a point.

    Parameters
    ----------
    a, b, c, d : number, Vector, tuple, ProjectivePoint or ProjectiveLine
        Four of the same kind. Numbers can be complex, or inf.

    Returns
    -------
    Num
        ``(a - c)*(b - d) / ((b - c)*(a - d))``, or inf. For a finite field an element of it.

    Raises
    ------
    ValueError
        If the points aren't on one line, or three of them are the same.

    See Also
    --------
    harmonic_conjugate : The d that makes it -1.
    ProjectiveMap : Doesn't change it.

    Notes
    -----
    Four complex numbers have a real cross ratio when they are on one circle or line.

    Examples
    --------
    >>> cross_ratio(0, 3, 1, 2)
    Num('0.25')
    >>> cross_ratio((0, 0), (3, 3), (1, 1), (2, 2))
    Num('0.25')
    >>> cross_ratio(0, inf, 5, 1)
    Num('5')
    >>> cross_ratio(1, I, -1, -I)
    Num('2')
    """
    things = [a, b, c, d]
    if any(isinstance(t, (Vector, tuple, list, _Projective)) for t in things):
        places = _on_a_line(things)
    else:
        places = [(1, 0) if t is inf else (t if _is_element(t) else Num(t), 1) for t in things]

    def apart(p, q):
        found = p[0] * q[1] - p[1] * q[0]
        size = 1 if _is_element(found) else abs(p[0] * q[1]) + abs(p[1] * q[0])
        return 0 if _none(found, size) else found
    p, q, r, s = places
    above, below = apart(p, r) * apart(q, s), apart(q, r) * apart(p, s)
    if not below:
        if not above:
            raise ValueError("three of these are the same, so they have no cross ratio")
        return inf
    return above / below if _is_element(above) or _is_element(below) else Num(above) / below


def harmonic_conjugate(a, b, c):
    """The point d on the same line for which the cross ratio (a, b; c, d) is -1.

    Parameters
    ----------
    a, b, c : Vector, tuple, list or ProjectivePoint
        Three different points on a line.

    Returns
    -------
    ProjectivePoint
        The point d. Its affine() is the ordinary point. For the middle of a and b it's at infinity.

    Raises
    ------
    ValueError
        If the points aren't on one line, or c is a or b.

    See Also
    --------
    cross_ratio : Of any four points.

    Examples
    --------
    >>> harmonic_conjugate((0, 0), (6, 0), (2, 0)).affine()
    Vector(-6, 0)
    >>> harmonic_conjugate((0, 0), (6, 0), (3, 0)).is_infinite()
    True
    """
    points = [_as_point(p) for p in (a, b, c)]
    if points[0] == points[1] or points[2] in points[:2]:
        raise ValueError("the three points must be different")
    p, q, r = _on_a_line(points)
    # c = s*a + t*b, and then d = s*a - t*b.
    s, t = r[0] * q[1] - r[1] * q[0], p[0] * r[1] - p[1] * r[0]
    return ProjectivePoint(*[s * v - t * w for v, w in zip(points[0], points[1])])


def pascal_line(a, b, c, d, e, f):
    """The line of Pascal's theorem for six points on a conic.

    The opposite sides of the hexagon a b c d e f meet in three points, and those are on one line. If the
    conic is two lines, with a, c and e on one and b, d and f on the other, that is the theorem of Pappus.

    Parameters
    ----------
    a, b, c, d, e, f : Vector, tuple, list or ProjectivePoint
        The six points, in the order of the hexagon.

    Returns
    -------
    ProjectiveLine
        The line. affine() makes it a Line.

    Raises
    ------
    ValueError
        If the points aren't on a conic, or the hexagon is too special to have one such line.

    See Also
    --------
    desargues : Another theorem about lines and points.

    Examples
    --------
    >>> pascal_line((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (4, 1)).affine().equation()
    lambda x, y: 7*x + 4*y - 8
    """
    points = [_as_point(p) for p in (a, b, c, d, e, f)]
    sides = [points[k].join(points[(k + 1) % 6]) for k in range(6)]
    corners = [sides[k].meet(sides[k + 3]) for k in range(3)]
    second = next((p for p in corners[1:] if p != corners[0]), None)
    if second is None:
        raise ValueError("all opposite sides meet in the same point")
    line = corners[0].join(second)
    if not all(line.contains(p) for p in corners):
        raise ValueError("these six points aren't on one conic")
    return line


def desargues(first, second):
    """The center and the axis of two triangles that are in perspective.

    By the theorem of Desargues, if the lines through the matching corners of two triangles go through one
    point, then the matching sides meet on one line, and the other way around.

    Parameters
    ----------
    first, second : Triangle or list of points
        The two triangles, with their corners in matching order.

    Returns
    -------
    tuple of (ProjectivePoint, ProjectiveLine) or None
        The center and the axis, or None if the triangles aren't in perspective.

    Raises
    ------
    ValueError
        If the triangles share a corner or a side.

    See Also
    --------
    pascal_line : Another theorem about lines and points.

    Examples
    --------
    >>> center, axis = desargues([(1, 0), (0, 1), (1, 1)], [(2, 0), (0, 3), (4, 4)])
    >>> center.affine()
    Vector(0, 0)
    >>> desargues([(1, 0), (0, 1), (1, 1)], [(2, 0), (0, 3), (4, 5)]) is None
    True
    """
    one, two = [[_as_point(p) for p in (t.points if isinstance(t, Polygon) else t)] for t in (first, second)]
    if len(one) != 3 or len(two) != 3:
        raise ValueError("this needs two triangles")
    lines = [p.join(q) for p, q in zip(one, two)]
    center = lines[0].meet(lines[1])
    if not lines[2].contains(center):
        return None
    meets = [one[k].join(one[k - 1]).meet(two[k].join(two[k - 1])) for k in range(3)]
    return center, meets[0].join(meets[1])


# ---------------------------------------------------------------------------
# Finite planes
# ---------------------------------------------------------------------------

class ProjectivePlane:
    """The projective plane over the finite field with q elements.

    It has q**2 + q + 1 points and as many lines. Each line has q + 1 points, and any two lines meet in one
    point. For q = 2 it is the Fano plane, the smallest one there is.

    Parameters
    ----------
    q : int
        A prime number or a power of one.

    Raises
    ------
    ValueError
        If there is no field with q elements.

    See Also
    --------
    GF : The finite fields.
    ProjectivePoint, ProjectiveLine : Its points and lines.
    Plot.draw : Draws it.

    Examples
    --------
    >>> fano = ProjectivePlane(2)
    >>> len(fano.points), len(fano.lines)
    (7, 7)
    >>> fano.points_on(fano.lines[0])
    [ProjectivePoint(0, 1, 0), ProjectivePoint(0, 0, 1), ProjectivePoint(0, 1, 1)]
    >>> ProjectivePlane(3)
    <projective plane of order 3, with 13 points and 13 lines>
    """

    def __init__(self, q):
        from ..abstract_algebra.fields import GF
        self.order, self.field = q, GF(q)
        zero, one, every = self.field(0), self.field(1), list(self.field)
        found = [(one, zero, zero)] + [(x, one, zero) for x in every] + [(x, y, one) for y in every for x in every]
        self.points = [ProjectivePoint(*p) for p in found]
        self.lines = [ProjectiveLine(*p) for p in found]

    def _made_by(self):
        return "ProjectivePlane", (self.order,)

    def __repr__(self):
        n = len(self.points)
        return f"<projective plane of order {self.order}, with {n} points and {n} lines>"

    def points_on(self, line):
        """The points on a line, as a list. The line can also be its place in the list of lines."""
        line = self.lines[line] if isinstance(line, int) else line
        return [p for p in self.points if line.contains(p)]

    def lines_through(self, point):
        """The lines through a point, as a list. The point can also be its place in the list of points."""
        point = self.points[point] if isinstance(point, int) else point
        return [l for l in self.lines if l.contains(point)]

    def incidence_matrix(self):
        """A Matrix with a row for each line and a column for each point: 1 if the point is on the line."""
        return Matrix([[int(l.contains(p)) for p in self.points] for l in self.lines])

    def is_arc(self, points):
        """Are no three of these points on one line? The largest such sets have q + 1 points, or q + 2 if q
        is even."""
        points = list(points)
        return all(sum(l.contains(p) for p in points) <= 2 for l in self.lines)
