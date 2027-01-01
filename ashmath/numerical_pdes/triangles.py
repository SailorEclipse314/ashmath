"""Grids of triangles that fill any shape in the plane."""

from ..core.float_functions import atan2, ceil, cos, degrees, hypot, pi, sin
from ..core.vector import _is_function, Vector
from ..geometry.conics import Conic
from ..geometry.euclidean import Circle, Polygon
from .numbers import _count, _Given, _out, _pair, _positive, _real
from .triangulating import _improve, _Outside, _smooth, _Triangulation, _turn

__all__ = ["TriangleMesh"]


class _Piece:
    """A part of the edge: its names, the most exact one first, and place(t) if it is a curve."""

    def __init__(self, names, place=None):
        self.names, self.place = names, place


def _round(center, radius):
    (x, y), r = center, radius
    return lambda t: (x + r * cos(2 * pi * t), y + r * sin(2 * pi * t))


def _loop(shape, size, names, pieces):
    """(points, sides) once around a shape, to the left. A side is (piece, s, t). It adds to pieces."""
    if isinstance(shape, Circle):
        if len(shape.center) != 2:
            raise ValueError("the shape must be in the plane")
        curve = _round(_pair(shape.center), float(shape.radius))
    elif isinstance(shape, Polygon) or isinstance(shape, (list, tuple, Vector)) and not _is_function(shape):
        corners = [_pair(p) for p in (shape.points if isinstance(shape, Polygon) else shape)]
        n = len(corners)
        if n < 3:
            raise ValueError("a polygon needs at least 3 corners")
        area = sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(corners, corners[1:] + corners[:1]))
        if not area:
            raise ValueError("this polygon has no area, or its sides cross each other")
        points, sides = [], []
        for k in (range(n) if area > 0 else range(n - 1, -1, -1)):         # side k goes from corner k to the next one
            p, q = corners[k], corners[(k + 1) % n]
            if area < 0:
                p, q = q, p
            m = max(1, ceil(hypot(q[0] - p[0], q[1] - p[1]) / (1.001 * size((p[0] + q[0]) / 2, (p[1] + q[1]) / 2))))
            points += [(p[0] + (q[0] - p[0]) * j / m, p[1] + (q[1] - p[1]) * j / m) for j in range(m)]
            sides += [(len(pieces), j / m, (j + 1) / m) for j in range(m)]
            pieces.append(_Piece((*([k] if names[0] == "outer" else []), *names)))
        return points, sides
    elif isinstance(shape, Conic) or not _is_function(shape):
        raise TypeError("a shape is a Polygon, a Circle, a list of corners, or a function of t from 0 to 1 that goes once around it")
    else:
        curve = _Given(shape, ("t",), "the shape", (2,))
        ends = curve(0.0), curve(1.0)
        far = max(abs(c) for p in (ends[0], curve(0.5)) for c in p) or 1.0
        if hypot(ends[0][0] - ends[1][0], ends[0][1] - ends[1][1]) > 1e-9 * far:
            raise ValueError("the curve must end where it starts, so its places at t = 0 and t = 1 must be the same")
    many = 720
    around = [tuple(curve(k / many)) for k in range(many)]
    if sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(around, around[1:] + around[:1])) < 0:
        usual = curve
        curve, around = lambda t: usual(1.0 - t), around[:1] + around[:0:-1]
    place = lambda t: tuple(curve(t))
    # more points where it bends: no side turns by more than 30 degrees
    need, total = [0.0], 0.0
    for k in range(many):
        o, p, q = around[k - 1], around[k], around[(k + 1) % many]
        step = q[0] - p[0], q[1] - p[1]
        before = p[0] - o[0], p[1] - o[1]
        turned = abs(atan2(before[0] * step[1] - before[1] * step[0], before[0] * step[0] + before[1] * step[1]))
        total += max(hypot(*step) / size(*p), min(turned, 0.6) / 0.52)
        need.append(total)
    m = max(3, ceil(total - 0.001))
    places, k = [0.0], 0
    for j in range(1, m):
        while need[k + 1] < total * j / m:
            k += 1
        places.append((k + (total * j / m - need[k]) / (need[k + 1] - need[k])) / many)
    pieces.append(_Piece(names, place))
    return [place(t) for t in places], [(len(pieces) - 1, s, t) for s, t in zip(places, places[1:] + [1.0])]


class TriangleMesh:
    """A grid of triangles in the plane, for finite elements and finite volumes.

    Parameters
    ----------
    points : list
        The points, each with two coordinates.
    triangles : list
        The three corners of each triangle, as numbers of points counted from 0.

    Raises
    ------
    ValueError
        If a triangle is flat, triangles overlap at an edge, or a number is wrong.

    See Also
    --------
    TriangleMesh.of : Fills a shape with triangles.
    FiniteElements : Solves equations on it.
    Mesh : For differential forms, also on surfaces and solids.

    Notes
    -----
    ``mesh.points`` and ``mesh.triangles`` are lists. Everything here uses floats.

    The edge of the shape has names, which you need for boundary conditions: ``"all"``, ``"outer"`` for the outside, ``"holes"`` and ``"hole 1"``, ``"hole 2"`` and so on, and
    for a polygon the numbers of its sides: side 0 goes from corner 0 to corner 1. A rectangle has "left", "right", "bottom" and "top". `TriangleMesh.name` gives more.

    You can draw a mesh with `Plot.draw`.

    Examples
    --------
    >>> square = TriangleMesh([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)])
    >>> square
    <mesh of 2 triangles and 4 points>
    >>> square.refine()
    <mesh of 8 triangles and 9 points>
    >>> ring = TriangleMesh.of(Circle((0, 0), 2), size=0.3, holes=[Circle((0, 0), 1)])
    >>> ring.names
    ['all', 'hole 1', 'holes', 'outer']
    >>> round(ring.smallest_angle()) >= 25
    True
    """

    def __init__(self, points, triangles):
        points = [_pair(p) for p in points]
        some = []
        for t in triangles:
            t = tuple(t)
            if len(t) != 3 or any(isinstance(k, bool) or not isinstance(k, int) or not 0 <= k < len(points) for k in t):
                raise ValueError(f"a triangle needs three numbers of points from 0 to {len(points) - 1}")
            twice = _turn(*[points[k] for k in t])
            if not twice:
                raise ValueError(f"the triangle {t} is flat")
            some.append(t if twice > 0 else (t[0], t[2], t[1]))
        if not some:
            raise ValueError("a mesh needs a triangle")
        if len({k for t in some for k in t}) != len(points):
            raise ValueError("every point must be a corner of a triangle")
        self._set(points, some, None, None)

    def _set(self, points, triangles, sides, pieces):
        """sides is {(a, b): (piece, s, t)}, with the shape to the left of the way from a to b."""
        self.points, self.triangles = points, triangles
        across = {}
        for k, t in enumerate(triangles):
            for i in range(3):
                edge = t[i], t[(i + 1) % 3]
                if edge in across:
                    raise ValueError(f"two triangles lie on the same side of the edge between the points {edge[0]} and {edge[1]}")
                across[edge] = k
        self._across = across
        if sides is None:
            sides, pieces = self._loops()
        self._sides, self._pieces = sides, pieces
        self._bends = self._cells = None

    def _loops(self):
        """The sides of a mesh from outside: the longest way around is "outer", and the others are holes."""
        after = {}
        for a, b in self._across:
            if (b, a) not in self._across:
                after.setdefault(a, []).append(b)
        loops = []
        while after:
            start = a = min(after)
            loop = []
            while True:
                b = after[a].pop()
                if not after[a]:
                    del after[a]
                loop.append((a, b))
                a = b
                if a == start or a not in after:
                    break
            loops.append(loop)
        area = lambda loop: sum(self.points[a][0] * self.points[b][1] - self.points[a][1] * self.points[b][0] for a, b in loop)
        sides, pieces, hole = {}, [], 0
        for loop in sorted(loops, key=lambda loop: -area(loop)):
            if area(loop) > 0:
                pieces.append(_Piece(("outer",)))
            else:
                hole += 1
                pieces.append(_Piece((f"hole {hole}", "holes")))
            sides.update({edge: (len(pieces) - 1, 0.0, 1.0) for edge in loop})
        return sides, pieces

    @classmethod
    def _made(cls, points, triangles, sides, pieces):
        self = object.__new__(cls)
        self._set(points, triangles, sides, pieces)
        return self

    @classmethod
    def of(cls, shape, size=None, holes=(), most=50000):
        """Fill a shape with triangles that have no very small angles.

        Parameters
        ----------
        shape : Polygon, Circle, list or function
            The outside: a polygon, a circle, a list of corners, or a function of t from 0 to 1 that goes once around the shape.
        size : number or function, optional
            About how long the edges are. A function of x and y makes smaller triangles in some places. Without it, there are a few hundred triangles.
        holes : list, optional
            Shapes that are cut out. They must lie inside, and may not touch.
        most : int, optional
            The most points.

        Returns
        -------
        TriangleMesh
            The triangles. New points from later refinements lie on the curves too.

        Raises
        ------
        ValueError
            If the sides cross each other, or it needs too many points.

        Examples
        --------
        >>> TriangleMesh.of([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], size=2).names
        ['all', 0, 1, 2, 3, 4, 5, 'outer']
        >>> fine_at_0 = TriangleMesh.of(Circle((0, 0), 1), size=lambda x, y: 0.05 + 0.3*sqrt(x**2 + y**2))
        >>> abs(fine_at_0.area() - pi()) < 0.1
        True
        """
        most = _count(most, "most", 3)
        holes = [holes] if isinstance(holes, (Circle, Polygon)) or _is_function(holes) and not isinstance(holes, (list, tuple)) else list(holes)
        given = None
        if size is None:
            rough, _ = _loop(shape, lambda x, y: float("inf"), ("outer",), [])
            area = abs(sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(rough, rough[1:] + rough[:1]))) / 2
            given = (area / 200) ** 0.5
        elif not _is_function(size):
            given = _positive(size, "the size")
        if given is None:
            wanted = _Given(size, ("x", "y"), "the size")

            def size(x, y):
                h = wanted(x, y)
                if h <= 0:
                    raise ValueError(f"the size must be above 0, but it is {h:.4} at ({x:.4}, {y:.4})")
                return h
        else:
            def size(x, y):
                return given
        pieces = []
        loops = [_loop(shape, size, ("outer",), pieces)]
        loops += [_loop(h, size, (f"hole {k + 1}", "holes"), pieces) for k, h in enumerate(holes)]
        T = _Triangulation([p for points, _ in loops for p in points])
        numbers = []
        for points, _ in loops:
            numbers.append([T.insert(p) for p in points])
        if len({k for some in numbers for k in some}) != sum(map(len, numbers)):
            raise ValueError("the sides of the shape touch each other in a point")
        for some, (_, sides) in zip(numbers, loops):
            for a, b, what in zip(some, some[1:] + some[:1], sides):
                T.keep(a, b, what)
        T.cut_out()
        if any((b, a) not in T.across for some in numbers[1:] for a, b in zip(some, some[1:] + some[:1])):
            raise ValueError("the holes must lie inside of the shape, and not in each other")
        lengths = [hypot(T.points[a][0] - T.points[b][0], T.points[a][1] - T.points[b][1]) for a, b in T.sides]
        floor = min(lengths) / 6
        if given is not None:
            cls._fill(T, given, most)
        _improve(T, pieces, size, floor, most)
        used = sorted({k for t in T.triangles() for k in t})
        number = {k: i for i, k in enumerate(used)}
        points = [T.points[k] for k in used]
        triangles = [tuple(number[k] for k in t) for t in T.triangles()]
        sides = {}
        for (a, b), (piece, s, t) in T.sides.items():
            if (a, b) in T.across:
                sides[number[a], number[b]] = piece, s, t
            else:
                sides[number[b], number[a]] = piece, t, s
        _smooth(points, triangles, {k for edge in sides for k in edge})
        return cls._made(points, triangles, sides, pieces)

    @staticmethod
    def _fill(T, h, most):
        """Points like in a honeycomb, away from the sides."""
        xs, ys = [p[0] for p in T.points[3:]], [p[1] for p in T.points[3:]]
        low, high = min(xs), max(xs)
        row = h * 0.75 ** 0.5
        rows = int((max(ys) - min(ys)) / row) + 1
        if rows * ((high - low) / h + 1) > 4 * most:
            raise ValueError(f"this needs more than {most} points. Give a larger size")
        cells, near = {}, 0.7 * h
        for p, q in [(T.points[a], T.points[b]) for a, b in T.sides]:
            m = ceil(hypot(p[0] - q[0], p[1] - q[1]) / (h / 2))
            for j in range(m + 1):
                x, y = p[0] + (q[0] - p[0]) * j / m, p[1] + (q[1] - p[1]) * j / m
                cells.setdefault((int(x // h), int(y // h)), []).append((x, y))
        for i in range(rows):
            y = (min(ys) + max(ys)) / 2 + (i - (rows - 1) / 2) * row
            for j in range(int((high - low) / h) + 2):
                x = low + (j + (i % 2) / 2) * h
                a, b = int(x // h), int(y // h)
                if any(hypot(x - u, y - v) < near for s in (-1, 0, 1) for t in (-1, 0, 1) for u, v in cells.get((a + s, b + t), ())):
                    continue
                try:
                    T.find((x, y))
                    T.insert((x, y))
                except _Outside:                               # or a place that it can't see past a hole
                    pass

    @classmethod
    def rectangle(cls, x=(0, 1), y=(0, 1), columns=10, rows=None):
        """A rectangle from even squares, each cut into two triangles. Its sides are "left", "right", "bottom" and "top".

        >>> TriangleMesh.rectangle((0, 2), (0, 1), columns=20).names
        ['all', 'bottom', 'left', 'outer', 'right', 'top']
        """
        (a, b), (c, d) = _pair(x), _pair(y)
        if not (a < b and c < d):
            raise ValueError("x and y must each be a lower and an upper end")
        n = _count(columns, "columns")
        m = max(1, round(n * (d - c) / (b - a))) if rows is None else _count(rows, "rows")
        points = [(a + (b - a) * i / n, c + (d - c) * j / m) for j in range(m + 1) for i in range(n + 1)]
        at = lambda i, j: j * (n + 1) + i
        triangles = []
        for j in range(m):
            for i in range(n):
                p, q, r, s = at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)
                triangles += [(p, q, r), (p, r, s)] if (i + j) % 2 else [(p, q, s), (q, r, s)]
        sides = {(at(i, 0), at(i + 1, 0)): (0, i / n, (i + 1) / n) for i in range(n)}
        sides.update({(at(n, j), at(n, j + 1)): (1, j / m, (j + 1) / m) for j in range(m)})
        sides.update({(at(i + 1, m), at(i, m)): (2, 1 - (i + 1) / n, 1 - i / n) for i in range(n)})
        sides.update({(at(0, j + 1), at(0, j)): (3, 1 - (j + 1) / m, 1 - j / m) for j in range(m)})
        return cls._made(points, triangles, sides, [_Piece((name, "outer")) for name in ("bottom", "right", "top", "left")])

    def __repr__(self):
        return f"<mesh of {len(self.triangles)} triangle{'s' * (len(self.triangles) != 1)} and {len(self.points)} points>"

    # -- the edge --

    @property
    def names(self):
        """The names of all parts of the edge."""
        found = {name for piece, _, _ in self._sides.values() for name in self._pieces[piece].names} - {"all"}
        return ["all"] + sorted((n for n in found if isinstance(n, int))) + sorted(n for n in found if isinstance(n, str))

    def name(self, name, where):
        """The same mesh, with a name for the part of the edge where a condition is true.

        The condition is a function of x and y. An edge of a triangle gets the name if it is true in its middle.

        >>> disk = TriangleMesh.of(Circle((0, 0), 1), size=0.2).name("upper half", lambda x, y: y > 0)
        >>> disk.names
        ['all', 'outer', 'upper half']
        """
        if not isinstance(name, str) or name in ("all", "outer", "holes"):
            raise ValueError("the name must be text, and not one that every mesh has")
        pieces, sides, new, found = list(self._pieces), {}, {}, False
        for (a, b), (piece, s, t) in self._sides.items():
            (x, y), (u, v) = self.points[a], self.points[b]
            if where(_out((x + u) / 2), _out((y + v) / 2)):
                if piece not in new:
                    new[piece] = len(pieces)
                    pieces.append(_Piece((name, *self._pieces[piece].names), self._pieces[piece].place))
                piece, found = new[piece], True
            sides[a, b] = piece, s, t
        if not found:
            raise ValueError("this condition isn't true anywhere on the edge")
        return self._made(self.points, self.triangles, sides, pieces)

    def _named(self, name):
        """The sides with this name."""
        found = [edge for edge, (piece, _, _) in self._sides.items() if name == "all" or name in self._pieces[piece].names]
        if not found:
            raise ValueError(f"the edge has no part {name!r}, only {', '.join(map(repr, self.names))}")
        return found

    # -- sizes --

    def _twice(self, t):
        (a, b), (c, d), (e, f) = [self.points[k] for k in t]
        return (c - a) * (f - b) - (d - b) * (e - a)

    def area(self):
        """The area of all triangles together. For a shape with curves it is a bit off.

        >>> TriangleMesh.of([(0, 0), (4, 0), (0, 3)], size=1).area()
        6
        """
        return _out(sum(map(self._twice, self.triangles)) / 2, 14)

    def _angles(self, t):
        out = []
        for i in range(3):
            p, q, r = [self.points[t[(i + j) % 3]] for j in range(3)]
            out.append(degrees(atan2((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]), (q[0] - p[0]) * (r[0] - p[0]) + (q[1] - p[1]) * (r[1] - p[1]))))
        return out

    def smallest_angle(self):
        """The smallest angle of all triangles, in degrees. If it is only a few degrees, solutions get less exact."""
        return _out(min(min(self._angles(t)) for t in self.triangles), 6)

    def longest_edge(self):
        """The length of the longest edge."""
        return _out(max(self._length(*edge) for edge in self._across))

    def _length(self, a, b):
        (x, y), (u, v) = self.points[a], self.points[b]
        return hypot(u - x, v - y)

    # -- finer grids --

    def _middle(self, a, b):
        """The middle of an edge, or its place on the curve."""
        (x, y), (u, v) = self.points[a], self.points[b]
        straight = (x + u) / 2, (y + v) / 2
        for edge in ((a, b), (b, a)):
            if edge in self._sides:
                piece, s, t = self._sides[edge]
                if self._pieces[piece].place is not None:
                    there = self._pieces[piece].place((s + t) / 2)
                    c = next(k for k in self.triangles[self._across[edge]] if k not in edge)
                    p, q, r = self.points[edge[0]], self.points[edge[1]], self.points[c]
                    # the curve may not leave the triangle on its other sides, or turn it inside out
                    if min(_turn(p, there, r), _turn(there, q, r)) > 0.25 * _turn(p, q, r) and \
                            hypot(there[0] - straight[0], there[1] - straight[1]) < 0.25 * hypot(x - u, y - v):
                        return there
        return straight

    def _bent(self):
        """{triangle: [(i, dx, dy)]}: the edge from corner i to the next one is a curve. The place with weights p, q, r of the corners then moves by 4*p*q*(dx, dy)."""
        if self._bends is None:
            self._bends = {}
            for (a, b), (piece, _, _) in self._sides.items():
                if self._pieces[piece].place is None:
                    continue
                (x, y), (u, v), (m, n) = self.points[a], self.points[b], self._middle(a, b)
                dx, dy = m - (x + u) / 2, n - (y + v) / 2
                if hypot(dx, dy) > 1e-14 * hypot(x - u, y - v):
                    k = self._across[a, b]
                    self._bends.setdefault(k, []).append((self.triangles[k].index(a), dx, dy))
        return self._bends

    def refine(self, where=None):
        """A finer mesh: every triangle is cut into 4, or only those that you choose, and as many neighbors as needed.

        Parameters
        ----------
        where : function or list, optional
            A function of x and y that is true for the middles of triangles to cut, or a list of their numbers.

        Returns
        -------
        TriangleMesh
            The new mesh. The angles stay above half of what they were.

        Examples
        --------
        >>> mesh = TriangleMesh.rectangle(columns=4)
        >>> mesh.refine(), mesh.refine(lambda x, y: x + y < 0.5)
        (<mesh of 128 triangles and 81 points>, <mesh of 44 triangles and 32 points>)
        """
        if where is None:
            chosen = range(len(self.triangles))
        elif _is_function(where):
            chosen = [k for k, t in enumerate(self.triangles)
                      if where(*[_out(sum(self.points[i][j] for i in t) / 3) for j in (0, 1)])]
        else:
            chosen = list(where)
            if any(isinstance(k, bool) or not isinstance(k, int) or not 0 <= k < len(self.triangles) for k in chosen):
                raise ValueError(f"triangles have the numbers from 0 to {len(self.triangles) - 1}")
        return self._refined(chosen)[0]

    def _refined(self, chosen):
        """The new mesh, and for each new point the two old ones that it lies between."""
        cut, first = set(), [max(range(3), key=lambda i: (self._length(t[i], t[(i + 1) % 3]), -min(t[i], t[(i + 1) % 3]), -max(t[i], t[(i + 1) % 3])))
                             for t in self.triangles]
        waiting = []

        def mark(a, b):
            if (min(a, b), max(a, b)) not in cut:
                cut.add((min(a, b), max(a, b)))
                waiting.extend(self._across[e] for e in ((a, b), (b, a)) if e in self._across)
        for k in chosen:
            t = self.triangles[k]
            for i in range(3):
                mark(t[i], t[(i + 1) % 3])
        while waiting:                                         # a triangle with a cut edge also has its longest one cut
            k = waiting.pop()
            t = self.triangles[k]
            mark(t[first[k]], t[(first[k] + 1) % 3])
        points, middle, between = list(self.points), {}, []
        for a, b in sorted(cut):
            middle[a, b] = middle[b, a] = len(points)
            points.append(self._middle(a, b))
            between.append((a, b))
        triangles = []
        for k, t in enumerate(self.triangles):
            a, b, c = [t[(first[k] + i) % 3] for i in range(3)]     # from a to b is the longest edge
            m, p, q = middle.get((a, b)), middle.get((b, c)), middle.get((c, a))
            if m is None:
                triangles.append(t)
            elif p is not None and q is not None:
                triangles += [(a, m, q), (m, b, p), (q, p, c), (m, p, q)]
            else:
                triangles += [(m, b, p), (m, p, c)] if p is not None else [(m, b, c)]
                triangles += [(c, q, m), (q, a, m)] if q is not None else [(c, a, m)]
        sides = {}
        for (a, b), (piece, s, t) in self._sides.items():
            m = middle.get((a, b))
            if m is None:
                sides[a, b] = piece, s, t
            else:
                sides[a, m], sides[m, b] = (piece, s, (s + t) / 2), (piece, (s + t) / 2, t)
        return self._made(points, triangles, sides, self._pieces), between

    # -- where is a point? --

    def _table(self):
        """Squares, each with the triangles that reach into it."""
        if self._cells is None:
            xs, ys = [p[0] for p in self.points], [p[1] for p in self.points]
            step = max((max(xs) - min(xs)) * (max(ys) - min(ys)) / len(self.triangles), 1e-300) ** 0.5
            cells, bends = {}, self._bent()
            for k, t in enumerate(self.triangles):
                x, y = [self.points[i][0] for i in t], [self.points[i][1] for i in t]
                more = 1.1 * max([hypot(dx, dy) for _, dx, dy in bends.get(k, ())], default=0.0) + 1e-9 * step
                for i in range(int((min(x) - more) // step), int((max(x) + more) // step) + 1):
                    for j in range(int((min(y) - more) // step), int((max(y) + more) // step) + 1):
                        cells.setdefault((i, j), []).append(k)
            self._cells = step, cells
        return self._cells

    def _find(self, x, y, bent=False):
        """(triangle, its three weights) for a place, or None outside. With bent=True, curved edges are curves."""
        step, cells = self._table()
        bends, close = self._bent() if bent else {}, None
        for k in cells.get((int(x // step), int(y // step)), ()):
            a, b, c = [self.points[i] for i in self.triangles[k]]
            twice = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

            def weights(x, y):
                q = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / twice
                r = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / twice
                return 1.0 - q - r, q, r
            w = weights(x, y)
            if k in bends:                                     # w moves by a small amount, which is found step by step
                for _ in range(50):
                    u, v = x, y
                    for i, dx, dy in bends[k]:
                        u -= 4 * w[i] * w[(i + 1) % 3] * dx
                        v -= 4 * w[i] * w[(i + 1) % 3] * dy
                    new = weights(u, v)
                    far = max(abs(p - q) for p, q in zip(w, new))
                    w = new
                    if far < 1e-15 or far > 1e3:
                        break
            if min(w) >= -1e-12:
                return k, w
            if k in bends and min(w) > -0.01 and (close is None or min(w) > min(close[1])):
                close = k, w                                   # the curve is only almost a parabola, so the point can still be inside of it
        return close

    def contains(self, x, y):
        """Is this point inside, or on the edge?

        >>> TriangleMesh.rectangle().contains(0.3, 1), TriangleMesh.rectangle().contains(0.3, 1.1)
        (True, False)
        """
        return self._find(_real(x, "x"), _real(y, "y"), True) is not None

    def to_mesh(self):
        """The same triangles as a `Mesh`, for differential forms. That one works with all digits, and is for a few hundred triangles."""
        from ..geometry.meshes import Mesh
        return Mesh([[_out(x), _out(y)] for x, y in self.points], self.triangles)

    def _lines(self):
        """All edges, for a plot."""
        out = []
        for a, b in self._across:
            if a < b or (b, a) not in self._across:
                piece = self._sides.get((a, b))
                if piece is not None and self._pieces[piece[0]].place is not None:
                    place, s, t = self._pieces[piece[0]].place, *piece[1:]
                    out.append([place(s + (t - s) * j / 4) for j in range(5)])
                else:
                    out.append([self.points[a], self.points[b]])
        return out
