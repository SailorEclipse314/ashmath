"""Drawing the objects of geometry: lines, circles, triangles, conics, planes, spheres, affine and projective
maps, what is in the hyperbolic plane, on a sphere or in a finite metric space, Hasse diagrams, graphs, machines with states,
Kripke models and proofs.

Each one is taken apart into lines, filled shapes, dots, words and faces, in ordinary floats.
"""

from array import array
from itertools import combinations

from ..automata_theory.words import _Machine
from ..core.float_functions import asinh, atan2, ceil, cos, cosh, hypot, isfinite, pi, sin, sinh, sqrt
from ..core.num import Num
from ..core.vector import cross, Vector
from ..geometry.affine import AffineMap, AffineSubspace
from ..geometry.conics import Conic, Quadric
from ..geometry.euclidean import _Straight, Circle, Line, Plane, Polygon, Sphere
from ..geometry.geodesics import (
    _CurvedPlane, _Geodesic, GeodesicCircle, GeodesicLine, GeodesicMotion, GeodesicPolygon, GeodesicSegment, HyperbolicPlane)
from ..geometry.metric_spaces import FiniteMetricSpace, MetricBall
from ..geometry.projective import _is_element, ProjectiveLine, ProjectiveMap, ProjectivePlane, ProjectivePoint
from ..geometry.shapes import _Shape
from ..graph_theory.layouts import _drawn_edges
from ..graph_theory.networks import _Network
from ..graph_theory.trees import _Tree
from ..logic.orders import Poset
from ..numerical_pdes.triangles import TriangleMesh
from ..ordinal_theory.hydras import Hydra
from .axes import ORDINARY
from .drawing import _names_of, _tidy
from .layers import _CURVE, _POINTS, Layer
from .levels import _EquationLayer
from .movable import _MovablePoint
from .regions import _RegionLayer

__all__ = []

_NONE = float("nan")
_SHAPE = dict(_CURVE, fill=0, size=7)
_FACES = {"color": None, "opacity": 0.7, "light": True, "mesh": 1, "label": None, "visible": True}
_EVERYTHING = (_Shape, _CurvedPlane, ProjectivePlane, FiniteMetricSpace, Poset, _Network, _Machine, _Tree, TriangleMesh)


def _floats(p):
    return tuple(float(c) for c in p)


def _listed(things):
    """The things in a value, which may be a list of lists. A point is one thing."""
    if things is None:
        return []
    if isinstance(things, Vector):
        return [things]
    if isinstance(things, tuple) and things and all(isinstance(c, (int, float, Num)) for c in things):
        return [Vector(*things)]
    if isinstance(things, (list, tuple)):
        return [t for thing in things for t in _listed(thing)]
    if not isinstance(things, _EVERYTHING) or isinstance(things, GeodesicMotion):
        raise TypeError(f"draw doesn't know how to draw {things!r}")
    return [things]


# ---------------------------------------------------------------------------
# What a thing is made of
# ---------------------------------------------------------------------------

class _Pieces:
    """What to draw. box is what can be seen, a pair for each axis, or None for only what is worth
    seeing: then endless lines are short."""

    def __init__(self, dimensions, box, fine):
        self.dimensions, self.box, self.fine = dimensions, box, fine
        self.lines, self.fills, self.dots, self.words = [], [], [], []      # a third entry 1 in words puts them right there
        self.faces = []            # (points, their normals, triangles, edges)
        self.middle = [0.0] * dimensions if box is None else [(a + b) / 2 for a, b in box]
        self.reach = 1.0 if box is None else hypot(*[b - a for a, b in box])      # across all of it

    def count(self, n):
        return n if self.fine else max(8, n // 3)

    # ---- in the plane and in space ----

    def straight(self, thing):
        p, q = _floats(thing.first), _floats(thing.second)
        low, high = [None if t is None else float(t) for t in (thing._low, thing._high)]
        way = [b - a for a, b in zip(p, q)]
        long = hypot(*way)
        if self.box is None:
            near, far = 0.0, 1.0
        else:                                             # as far as one can see from the closest point
            near = sum((m - a) * w for m, a, w in zip(self.middle, p, way)) / long**2
            near, far = near - self.reach / long, near + self.reach / long
        a, b = near if low is None else low, far if high is None else high
        if a < b:
            self.lines.append([tuple(c + t * w for c, w in zip(p, way)) for t in (a, b)])
        if low is not None:
            self.dots.append(p)
        if high is not None:
            self.dots.append(q)

    def circle(self, thing):
        n = self.count(240)
        center, r = _floats(thing.center), float(thing.radius)
        u, v = map(_floats, thing._directions())
        loop = [tuple(c + r * (cos(a) * x + sin(a) * y) for c, x, y in zip(center, u, v))
                for a in (2 * pi * k / n for k in range(n + 1))]
        self.lines.append(loop)
        self.fills.append(loop)

    def polygon(self, thing):
        points = list(map(_floats, thing.points))
        if self.dimensions == 2:
            self.lines.append(points + points[:1])
            self.fills.append(points)
            return
        normal = thing._turn()
        normal = _floats(normal.unit()) if abs(normal) else (0.0, 0.0, 1.0)
        n = len(points)
        self.faces.append((points, [normal] * n, _triangles(points, normal), [(k, (k + 1) % n) for k in range(n)]))

    def conic(self, thing):
        form = thing._standard()
        if form.kind == "a point":
            self.dots.append(_floats(form.origin))
        for line in thing.lines():
            self.straight(line)
        if form.kind not in ("circle", "ellipse", "parabola", "hyperbola"):
            return
        (x, y), (p, q), (r, s) = map(_floats, (form.origin, form.u, form.v))
        a, b = float(form.a), 0.0 if form.b is None else float(form.b)
        far = self.reach + hypot(self.middle[0] - x, self.middle[1] - y)
        n = self.count(300)
        if form.kind in ("circle", "ellipse"):
            parts = [[(a * cos(t), b * sin(t)) for t in (2 * pi * k / n for k in range(n + 1))]]
        elif form.kind == "parabola":
            most = 2.0 if self.box is None else asinh(sqrt(far / a) + 1)
            parts = [[(2 * a * t, a * t * t) for t in (sinh(most * (2 * k / n - 1)) for k in range(n + 1))]]
        else:
            most = 1.2 if self.box is None else asinh(far / min(a, b)) + 0.1
            parts = [[(side * a * cosh(t), b * sinh(t)) for t in (most * (2 * k / n - 1) for k in range(n + 1))]
                     for side in (1, -1)]
        for part in parts:
            self.lines.append([(x + p * c + r * d, y + q * c + s * d) for c, d in part])
        if form.kind in ("circle", "ellipse"):
            self.fills.append(self.lines[-1])

    def grid_of(self, thing):
        """What a map of the plane does to a grid, and to its first square."""
        projective = isinstance(thing, ProjectiveMap)
        rows = [list(map(float, r)) for r in thing.rows] if projective else \
            [list(map(float, r)) + [float(s)] for r, s in zip(thing.matrix, thing.shift)] + [[0.0, 0.0, 1.0]]
        n = self.count(120) if projective else 1

        def draw(p, q, line):
            last = None
            for k in range(n + 1):
                x, y = [a + (b - a) * k / n for a, b in zip(p, q)]
                u, v, w = [r[0] * x + r[1] * y + r[2] for r in rows]
                if not w or last is not None and (w > 0) != last:       # it goes through infinity
                    line.append((_NONE, _NONE))
                if w:
                    line.append((u / w, v / w))
                    last = w > 0
        for k in range(-5, 6):
            for p, q in (((k, -5), (k, 5)), ((-5, k), (5, k))):
                line = []
                draw(p, q, line)
                self.lines.append(line)
        square = []
        for p, q in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))):
            draw(p, q, square)
        if all(x == x for x, _ in square):
            self.fills.append(square)

    def sheet(self, place, normal, n, m, lines=()):
        """A face from place(u, v) for u and v from 0 to 1, with n by m cells. lines has how many there are
        each way."""
        points, normals, corners, edges = [], [], [], []
        for i in range(n + 1):
            for j in range(m + 1):
                points.append(place(i / n, j / m))
                normals.append(normal(points[-1]))
        at = lambda i, j: i * (m + 1) + j
        for i in range(n):
            for j in range(m):
                corners += [(at(i, j), at(i + 1, j), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i, j + 1))]
        if lines:
            a, b = lines
            edges += [(at(i, j), at(i, j + 1)) for i in range(0, n + 1, max(1, n // a)) for j in range(m)]
            edges += [(at(i, j), at(i + 1, j)) for j in range(0, m + 1, max(1, m // b)) for i in range(n)]
        self.faces.append((points, normals, corners, edges))

    def plane(self, thing):
        n = thing.normal.unit()
        middle = _floats(thing.closest(Vector(self.middle)) if self.box is not None else thing.point)
        k = min(range(3), key=lambda k: abs(n[k]))
        u = cross(n, Vector([int(j == k) for j in range(3)])).unit()
        n, u, v = _floats(n), _floats(u), _floats(cross(n, u))
        size = 2 * self.reach

        def place(s, t):
            return tuple(m + size * ((s - 0.5) * a + (t - 0.5) * b) for m, a, b in zip(middle, u, v))
        self.sheet(place, lambda p: n, 8, 8)

    def ball(self, center, radius):
        def place(s, t):
            a, b = 2 * pi * s, pi * t
            return tuple(c + radius * d for c, d in zip(center, (sin(b) * cos(a), sin(b) * sin(a), cos(b))))
        n = 48 if self.fine else 24
        self.sheet(place, lambda p: tuple((a - c) / radius for a, c in zip(p, center)), n, n // 2, (12, 6))

    def solid_map(self, thing):
        """What a map of space does to the cube between 0 and 1."""
        for k in range(3):
            for end in (0, 1):
                corners = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = [a, b]
                    p.insert(k, end)
                    corners.append(thing(p))
                self.polygon(Polygon(*corners))

    # ---- in the hyperbolic plane and on a sphere ----

    def place(self, plane, p):
        """Where the vector (x, y, w) is in the plot. None is at infinity."""
        x, y, w = p
        if plane._sign > 0:
            r = float(plane.radius) * 1.002               # just above the sphere, so that it can be seen
            return x * r, y * r, w * r
        if plane.model == "hyperboloid":
            return x, y, w * 1.004
        if plane.model == "half":
            below = w - x
            return (-y / below, 1 / below) if below > 1e-12 * w else None
        below = w if plane.model == "klein" else 1 + w
        return x / below, y / below

    def way(self, plane, p, q):
        """Vectors along the shortest way from p to q."""
        d = [a - b for a, b in zip(p, q)]
        if plane._sign > 0:
            far, f = 2 * atan2(hypot(*d), hypot(*[a + b for a, b in zip(p, q)])), sin
        else:
            far, f = 2 * asinh(sqrt(max(d[0]**2 + d[1]**2 - d[2]**2, 0.0)) / 2), sinh
        if far < 1e-9:
            return [p, q]
        n = 1 if plane._sign < 0 and plane.model == "klein" else max(4, min(80, ceil(self.count(30) * far)))
        return [tuple((f((1 - t) * far) * a + f(t * far) * b) / f(far) for a, b in zip(p, q)) for t in (k / n for k in range(n + 1))]

    def geodesic(self, thing):
        plane = thing.plane if isinstance(thing, _Geodesic) else thing
        flat = plane._sign < 0 and plane.model != "hyperboloid"
        if flat != (self.dimensions == 2):
            raise ValueError("this model of the hyperbolic plane is flat, so draw it in a 2D plot" if flat else
                             "this is in space, so draw it in a plot with Plot(dimensions=3)")

        def line(vectors):
            found = [self.place(plane, p) for p in vectors]
            self.lines.append([p or (_NONE,) * self.dimensions for p in found])
        if isinstance(thing, _CurvedPlane):
            self.whole(plane)
        elif isinstance(thing, GeodesicLine):
            p = thing._middle()
            p, u, n = _floats(p), _floats(thing._direction(p)), self.count(200)
            if plane._sign > 0:
                line([tuple(a * cos(t) + b * sin(t) for a, b in zip(p, u)) for t in (2 * pi * k / n for k in range(n + 1))])
                return
            most = 2.0 if plane.model == "hyperboloid" else 9.0 if self.box is not None else 4.0
            found = [tuple(a * cosh(t) + b * sinh(t) for a, b in zip(p, u)) for t in (most * (2 * k / n - 1) for k in range(n + 1))]
            line(found)
            if flat:                                      # up to the edge itself
                shown = self.lines[-1]
                ends = [self.edge(plane, [a + s * b for a, b in zip(p, u)]) for s in (-1, 1)]
                self.lines[-1] = [ends[0] or (_NONE, _NONE)] + shown + [ends[1] or (_NONE, _NONE)]
        elif isinstance(thing, GeodesicSegment):
            line(self.way(plane, _floats(thing._p), _floats(thing._q)))
            self.dots += [self.place(plane, _floats(p)) for p in (thing._p, thing._q)]
        elif isinstance(thing, GeodesicPolygon):
            points, loop = list(map(_floats, thing._points)), []
            for p, q in zip(points, points[1:] + points[:1]):
                loop += self.way(plane, p, q)[:-1]
            self.closed(plane, loop, [sum(c) for c in zip(*points)])
        elif isinstance(thing, GeodesicCircle):
            u = thing.plane._some_way(thing._p)
            v = thing.plane._left(thing._p, u)
            p, u, v, r, n = _floats(thing._p), _floats(u), _floats(v), float(thing._r), self.count(160)
            c, s = (cos(r), sin(r)) if plane._sign > 0 else (cosh(r), sinh(r))
            line([tuple(c * a + s * (cos(t) * b + sin(t) * d) for a, b, d in zip(p, u, v))
                  for t in (2 * pi * k / n for k in range(n + 1))])
            self.fills.append(self.lines[-1])
        else:
            raise TypeError(f"draw doesn't know how to draw {thing!r}")

    @staticmethod
    def edge(plane, e):
        """The place of a point at infinity."""
        x, y, w = e
        if plane.model == "half":
            return (-y / (w - x), 0.0) if w - x > 1e-12 * w else None
        return x / w, y / w

    def closed(self, plane, loop, middle):
        """The shape inside a loop of vectors around the middle."""
        if self.dimensions == 2:
            found = [self.place(plane, p) for p in loop]
            self.fills.append(found)
            self.lines.append(found + found[:1])
            return
        size = sqrt(abs(middle[0]**2 + middle[1]**2 + plane._sign * middle[2]**2)) or 1.0
        middle = tuple(c / size for c in middle)
        steps, rows = 6 if self.fine else 3, [[middle] * len(loop)]
        ways = []
        for p in loop:
            whole = self.way(plane, middle, p)
            ways.append([whole[round(k * (len(whole) - 1) / steps)] for k in range(steps + 1)])
        rows = list(zip(*ways))
        n, points = len(loop), [p for row in rows for p in row]
        corners = []
        for i in range(steps):
            for j in range(n):
                a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
                corners += [(a, b, c), (a, c, d)]
        self.faces.append(([self.place(plane, p) for p in points], [(x, y, plane._sign * w) for x, y, w in points], corners,
                           [(steps * n + j, steps * n + (j + 1) % n) for j in range(n)]))

    def whole(self, plane):
        """The sphere, the sheet of the hyperboloid, or the edge of a flat model."""
        if plane._sign > 0:
            self.ball((0.0, 0.0, 0.0), float(plane.radius))
        elif plane.model == "hyperboloid":
            def place(s, t):
                r = 2.0 * s
                return sinh(r) * cos(2 * pi * t), sinh(r) * sin(2 * pi * t), cosh(r)
            self.sheet(place, lambda p: (p[0], p[1], -p[2]), 48, 120, (6, 12))
        elif plane.model == "half":
            a, b = (-3.0, 3.0) if self.box is None else self.box[0]
            self.lines.append([(a, 0.0), (b, 0.0)])
            if self.box is None:
                self.dots_seen = [(0.0, 4.0)]
        else:
            n = self.count(300)
            self.lines.append([(cos(2 * pi * k / n), sin(2 * pi * k / n)) for k in range(n + 1)])
            self.fills.append(self.lines[-1])

    # ---- projective and metric ----

    def triangles(self, thing):
        if self.dimensions != 2:
            raise ValueError("draw a TriangleMesh in a 2D plot")
        path = []                                         # one line with gaps, since there can be thousands
        for line in thing._lines():
            path += [*line, (_NONE, _NONE)]
        self.lines.append(path[:-1])

    def finite_plane(self, thing):
        if self.dimensions != 2:
            raise ValueError("draw a finite projective plane in a 2D plot")
        q, n = thing.order, len(thing.points)
        names = {id(p): "".join(map(str, p.numbers)) if q < 10 and thing.field.degree == 1 else str(k) for k, p in enumerate(thing.points)}
        if q == 2:                                        # the usual picture, with one line as a circle
            a, b, c = [(cos(t), sin(t)) for t in (pi / 2, pi * 7 / 6, -pi / 6)]
            places = []
            for p in thing.points:
                some = [corner for corner, v in zip((a, b, c), p.numbers) if v != 0]
                places.append(tuple(sum(x) / len(some) for x in zip(*some)))
        else:                                             # around a circle, so that all lines look the same
            order = _around(thing)
            places = [None] * n
            for k, i in enumerate(order):
                t = pi / 2 - 2 * pi * k / n
                places[i] = cos(t), sin(t)
        for line in thing.lines:
            on = [places[k] for k, p in enumerate(thing.points) if line.contains(p)]
            if q > 2:
                on.sort(key=lambda p: atan2(p[1], p[0]))
                self.lines.append(on + on[:1])
                continue
            p, r = max(combinations(on, 2), key=lambda two: hypot(two[0][0] - two[1][0], two[0][1] - two[1][1]))
            if abs((on[1][0] - on[0][0]) * (on[2][1] - on[0][1]) - (on[1][1] - on[0][1]) * (on[2][0] - on[0][0])) > 1e-6:
                m = self.count(180)
                self.lines.append([(cos(2 * pi * k / m) / 2, sin(2 * pi * k / m) / 2) for k in range(m + 1)])
            else:
                self.lines.append([p, r])
        self.dots += places
        if q <= 5:
            self.words += [(place, names[id(p)]) for place, p in zip(places, thing.points)]

    def space(self, thing):
        points = thing.points
        try:                                              # points that have places already stay there
            places = [_floats(p) for p in points]
            if any(len(p) != self.dimensions for p in places):
                raise TypeError
            named = False
        except (TypeError, ValueError):
            if self.dimensions not in thing._places:          # it takes a while, and is the same in every view
                thing._places[self.dimensions] = _spread(thing, self.dimensions)
            places, named = thing._places[self.dimensions], True
        self.dots += places
        edges = thing._edges
        if edges is None:                                 # not those with another point on the way
            d, n = [list(map(float, row)) for row in thing._rows], len(points)
            edges = [(i, j) for i in range(n) for j in range(i) if not any(
                k not in (i, j) and d[i][k] + d[k][j] <= d[i][j] * (1 + 1e-12) for k in range(n))]
        self.lines += [[places[i], places[j]] for i, j in edges]
        if named:
            self.words += [(place, str(p)) for place, p in zip(places, points)]

    def hasse(self, thing):
        if self.dimensions != 2:
            raise ValueError("draw a Poset in a 2D plot")
        places, lines = thing._drawing()

        def name(x):
            return "{" + ", ".join(sorted(map(str, x))) + "}" if isinstance(x, frozenset) else str(x)
        self.dots += places
        room = [(x + a, y + 0.4) for x, y in places for a in (-0.2, 0.4)]      # for the names
        self.dots_seen = getattr(self, "dots_seen", []) + room
        self.lines += lines
        self.words += [(place, name(x)) for place, x in zip(places, thing.items)]

    def graph(self, thing):
        if not len(thing):
            return
        places = thing._positions(self.dimensions)
        self.dots += places
        size = min((hypot(*[a - b for a, b in zip(places[i], places[j])]) for i, j in thing._pairs()), default=1.0)
        weighted = thing._is_weighted()
        for line, w in _drawn_edges(thing, places):
            self.lines.append(line)
            k = len(line) // 2
            if thing._directed:                           # an arrowhead a bit after the middle
                self.arrow(*(line if k == 1 else line[k:k + 2]), 0.08 * size)
            if weighted:
                place = tuple(0.55 * a + 0.45 * b for a, b in zip(*line)) if k == 1 else line[k]
                self.words.append((place, _tidy(str(w), {})))
        self.dots_seen = getattr(self, "dots_seen", []) + [
            (p[0] + a * size,) + (p[1] + b * size,) + p[2:] for p in places for a, b in ((-0.2, -0.2), (0.4, 0.4))]
        self.words += [(place, _vertex(x)) for place, x in zip(places, thing.vertices)]

    def tree(self, thing):
        """A hydra grows up, and the tree of a word hangs down. Several of them in one layer stand next to each other."""
        if self.dimensions != 2:
            raise ValueError("draw a tree in a 2D plot")
        texts, places, edges = thing._drawing()
        up, start = isinstance(thing, Hydra), getattr(self, "trees_end", 0.0)
        places = [(x + start, y if up else -y) for x, y in places]
        self.trees_end = max(x for x, _ in places) + 2.5
        self.dots += places
        self.dots_seen = getattr(self, "dots_seen", []) + [(x + a, y + a) for x, y in places for a in (-0.9, 0.9)]
        self.lines += [[places[i], places[j]] for i, j in edges]
        self.words += [((x, y - 0.5), text, 1) if up else ((x, y), text) for (x, y), text in zip(places, texts) if text]

    def machine(self, thing):
        """States as dots, with what is read at the arrows. A state that accepts has a ring, and an arrow leads to the start."""
        if self.dimensions != 2:
            raise ValueError("draw a machine in a 2D plot")
        graph, texts, starts, ends = thing._diagram()
        places = graph._positions(2)
        size = min((hypot(*[a - b for a, b in zip(places[i], places[j])]) for i, j in graph._pairs()), default=1.0)
        middle = [sum(c) / len(places) for c in zip(*places)]
        drawn = _drawn_edges(graph, places)
        for line, k in drawn:
            self.lines.append(line)
            half = len(line) // 2
            self.arrow(*(line if half == 1 else line[half:half + 2]), 0.08 * size)
            p, q = line[0], line[-1]
            if p == q:                                        # beyond the round end of a loop
                far = line[half]
                away = 1 + 0.12 * size / hypot(far[0] - p[0], far[1] - p[1])
                at = p[0] + (far[0] - p[0]) * away, p[1] + (far[1] - p[1]) * away
            else:                                             # beside the arrow, on the side to which it is bent
                long = hypot(q[0] - p[0], q[1] - p[1])
                aside = (p[1] - q[1]) / long, (q[0] - p[0]) / long
                m = tuple(0.6 * a + 0.4 * b for a, b in zip(p, q)) if half == 1 else line[half - 1]
                side = -1 if (m[0] - p[0]) * aside[0] + (m[1] - p[1]) * aside[1] < -1e-9 else 1
                at = tuple(c + side * 0.08 * size * a for c, a in zip(m, aside))
            self.words.append((at, texts[int(k) - 1], 1))
        for x, p in zip(graph.vertices, places):
            if x in ends:
                r = 0.09 * size
                self.lines.append([(p[0] + r * cos(pi * t / 20), p[1] + r * sin(pi * t / 20)) for t in range(41)])
            if x in starts:                                   # from outside, where no other arrow is close
                near = [line[1] if line[0] == p else line[-2] for line, _ in drawn if p in (line[0], line[-1])]
                near += [line[len(line) // 2] for line, _ in drawn if line[0] == line[-1] == p]
                near = [atan2(q[1] - p[1], q[0] - p[0]) for q in near]
                away = atan2(p[1] - middle[1], p[0] - middle[0]) if hypot(p[0] - middle[0], p[1] - middle[1]) > 1e-9 else pi
                way = max((away + s * pi / 8 for s in range(-8, 8)),
                          key=lambda w: min((abs((w - v + pi) % (2 * pi) - pi) for v in near), default=0) - abs(w - away) / 6)
                far, tip = [(p[0] + r * size * cos(way), p[1] + r * size * sin(way)) for r in (0.45, 0.1)]
                self.lines.append([far, tip])
                back = [(tip[0] + 0.09 * size * cos(way + s), tip[1] + 0.09 * size * sin(way + s)) for s in (0.45, -0.45)]
                self.lines.append([back[0], tip, back[1]])
        self.dots += places
        self.dots_seen = getattr(self, "dots_seen", []) + [
            (p[0] + a * size, p[1] + a * size) for p in places for a in (-0.5, 0.5)]
        self.words += [(place, _vertex(x)) for place, x in zip(places, graph.vertices)]

    def arrow(self, p, q, size):
        long = hypot(*[b - a for a, b in zip(p, q)])
        if not long:
            return
        way = [(b - a) / long for a, b in zip(p, q)]
        aside = [-way[1], way[0]] + [0.0] * (len(p) - 2) if len(p) == 2 or hypot(way[0], way[1]) > 0.01 else [1.0, 0.0, 0.0]
        tip = [a + (b - a) * 0.62 + w * size / 2 for a, b, w in zip(p, q, way)]
        ends = [tuple(t - w * size + s * a * size / 2 for t, w, a in zip(tip, way, aside)) for s in (1, -1)]
        self.lines.append([ends[0], tuple(tip), ends[1]])

    def subspace(self, thing):
        if thing.dimension == 0:
            self.dots.append(_floats(thing.point))
        elif thing.dimension == 1:
            self.straight(Line(thing.point, thing.point + thing.directions[0]))
        elif thing.dimension == 2 and self.dimensions == 3:
            self.plane(Plane(thing.point, cross(*thing.directions)))
        else:
            raise ValueError("this fills the whole plot")

    def add(self, thing):
        need = _dimensions_of(thing)
        if need is not None and need != self.dimensions:
            raise ValueError(f"this is in {'the plane, so draw it in a 2D plot' if need == 2 else 'space, so draw it in a plot with Plot(dimensions=3)' if need == 3 else f'{need} dimensions, which no plot can show'}")
        if isinstance(thing, Vector):
            self.dots.append(_floats(thing))
        elif isinstance(thing, _Straight):
            self.straight(thing)
        elif isinstance(thing, Circle):
            self.circle(thing)
        elif isinstance(thing, Polygon):
            self.polygon(thing)
        elif isinstance(thing, Conic):
            self.conic(thing)
        elif isinstance(thing, Plane):
            self.plane(thing)
        elif isinstance(thing, Sphere):
            self.ball(_floats(thing.center), float(thing.radius))
        elif isinstance(thing, AffineMap):
            (self.grid_of if self.dimensions == 2 else self.solid_map)(thing)
        elif isinstance(thing, ProjectiveMap):
            self.grid_of(thing)
        elif isinstance(thing, AffineSubspace):
            self.subspace(thing)
        elif isinstance(thing, (ProjectivePoint, ProjectiveLine)):
            if _is_element(thing.numbers[0]):
                raise ValueError("this is in a finite plane, so draw the whole ProjectivePlane")
            if self.dimensions == 3:                      # a line or a plane through the origin
                way = Vector(thing.numbers)
                self.add(Line((0, 0, 0), way) if isinstance(thing, ProjectivePoint) else Plane((0, 0, 0), way))
            elif not thing.is_infinite():
                self.add(thing.affine())
        elif isinstance(thing, ProjectivePlane):
            self.finite_plane(thing)
        elif isinstance(thing, FiniteMetricSpace):
            self.space(thing)
        elif isinstance(thing, TriangleMesh):
            self.triangles(thing)
        elif isinstance(thing, Poset):
            self.hasse(thing)
        elif isinstance(thing, _Network):
            self.graph(thing)
        elif isinstance(thing, _Machine):
            self.machine(thing)
        elif isinstance(thing, _Tree):
            self.tree(thing)
        else:
            self.geodesic(thing)


def _vertex(x):
    """A name for a vertex of a graph, which can be a set or a pair."""
    if isinstance(x, frozenset):
        return "{" + ", ".join(sorted(map(_vertex, x))) + "}"
    return f"({', '.join(map(_vertex, x))})" if isinstance(x, tuple) else str(x)


def _dimensions_of(thing):
    """How many dimensions the plot must have, or None if it depends."""
    if isinstance(thing, Vector):
        return len(thing)
    if isinstance(thing, _Straight):
        return len(thing.first)
    if isinstance(thing, Polygon):
        return len(thing.points[0])
    if isinstance(thing, (Circle, MetricBall)):
        return len(thing.center)
    if isinstance(thing, AffineMap):
        return len(thing.shift)
    if isinstance(thing, AffineSubspace):
        return len(thing.point)
    if isinstance(thing, (Conic, ProjectiveMap)):
        return 2
    return 3 if isinstance(thing, (Plane, Sphere, Quadric)) else None


def _triangles(points, normal):
    """The corners of the triangles that a flat polygon falls into. It may have dents."""
    k = max(range(3), key=lambda k: abs(normal[k]))
    i, j = [(1, 2), (2, 0), (0, 1)][k]
    side = 1 if normal[k] > 0 else -1
    turn = lambda a, b, c: side * ((points[b][i] - points[a][i]) * (points[c][j] - points[a][j])
                                   - (points[b][j] - points[a][j]) * (points[c][i] - points[a][i]))
    left, found = list(range(len(points))), []
    while len(left) > 3:
        for n, b in enumerate(left):
            a, c = left[n - 1], left[(n + 1) % len(left)]
            if turn(a, b, c) > 0 and not any(turn(a, b, p) >= 0 and turn(b, c, p) >= 0 and turn(c, a, p) >= 0
                                             for p in left if p not in (a, b, c)):
                break
        found.append((a, b, c))
        left.remove(b)
    return found + [tuple(left)]


def _around(plane):
    """The places of the points in the list of points, in an order in which moving all of them on by one takes
    lines to lines. That is a power of one matrix (a Singer cycle)."""
    field, n = plane.field, len(plane.points)
    zero, one = field(0), field(1)
    for c in field:
        for b in field:
            for a in field:
                if c == 0:
                    continue
                f, p, seen = ProjectiveMap([[zero, zero, c], [one, zero, b], [zero, one, a]]), plane.points[0], []
                while p not in seen:
                    seen.append(p)
                    p = f(p)
                if len(seen) == n:
                    return [next(k for k, q in enumerate(plane.points) if q == p) for p in seen]
    raise ArithmeticError("no such order was found")


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------

def _word(thing):
    """What to call it in the legend."""
    if isinstance(thing, Vector):
        return "point"
    if isinstance(thing, _Geodesic):
        kind = "hyperbolic" if thing.plane._sign < 0 else "elliptic" if thing.plane.elliptic else "spherical"
        name = "triangle" if isinstance(thing, GeodesicPolygon) and len(thing._points) == 3 else thing._how
        return f"{kind} {name}"
    if isinstance(thing, _CurvedPlane):
        return "hyperbolic plane" if isinstance(thing, HyperbolicPlane) else "elliptic plane" if thing.elliptic else "sphere"
    if isinstance(thing, Conic):
        return thing.describe()
    names = {"MetricBall": "metric ball", "AffineMap": "affine map", "AffineSubspace": "affine subspace",
             "ProjectivePoint": "projective point", "ProjectiveLine": "projective line", "ProjectiveMap": "projective map",
             "ProjectivePlane": "projective plane", "FiniteMetricSpace": "metric space",
             "DirectedGraph": "directed graph", "FiniteAutomaton": "finite automaton",
             "PushdownAutomaton": "pushdown automaton", "TuringMachine": "Turing machine",
             "MultitapeTuringMachine": "Turing machine", "OracleTuringMachine": "oracle machine",
             "NondeterministicTuringMachine": "Turing machine", "ProbabilisticTuringMachine": "Turing machine",
             "QuantumTuringMachine": "quantum machine", "ProofTree": "proof", "ParseTree": "parse tree",
             "KripkeModel": "Kripke model", "TriangleMesh": "mesh", "LinearProof": "proof"}
    name = type(thing).__name__
    return names.get(name, name.lower())


class _ShapeLayer(Layer):
    """An object of geometry, or a list of them, or a function that gives one from sliders and points."""

    graph, true_shape = False, True

    def __init__(self, thing, dimensions, plot, changed, style):
        self.dimensions, self.plot = dimensions, plot
        self.f = thing if callable(thing) and not isinstance(thing, _EVERYTHING) else None
        self.fixed, self.inner, self._last = None, None, None
        self.names = []
        if self.f is not None:
            code = getattr(self.f, "__code__", None)
            if code is None:
                raise TypeError("draw needs an object, a list of them, or a function such as lambda A, B: Line(A, B)")
            self.names = _names_of(self.f) if code.co_argcount else []
        things = _listed(thing) if self.f is None else self._work()
        if not things:
            raise ValueError("there is nothing to draw")
        if self.f is None:
            self.fixed = things
        self.inner_kind = next((k for k in (MetricBall, Quadric) if any(isinstance(t, k) for t in things)), None)
        if self.inner_kind and len(things) > 1:
            raise ValueError(f"draw each {'ball' if self.inner_kind is MetricBall else 'quadric'} by itself, and not in a list")
        found = None
        if self.inner_kind:
            self.kind = "region" if self.inner_kind is MetricBall else "equation"
            need = _dimensions_of(things[0])
            if need != dimensions:
                raise ValueError(f"this is in {need} dimensions, and the plot has {dimensions}")
            self._defaults = dict(self._inside(things[0], {})._defaults)
        else:
            found = self._pieces(things, None, True)
            self._choose(things, found)
        super().__init__(changed, style)
        if self.inner_kind is None and self.kind == "shape" and "fill" not in style and any(
                isinstance(t, (Polygon, GeodesicPolygon, AffineMap, ProjectiveMap)) for t in things):
            self._style["fill"] = 0.25
        self._written = self._title(things)

    def _choose(self, things, found):
        """The kind of layer that can hold it."""
        if all(isinstance(t, Vector) for t in things):
            self.kind, self._defaults = "points", _POINTS
        elif self.dimensions == 2:
            self.kind = "shape"
            self._defaults = _SHAPE if found.fills else {k: v for k, v in _SHAPE.items() if k != "fill"}
            if not found.dots:
                self._defaults = {k: v for k, v in self._defaults.items() if k != "size"}
        elif found.faces:
            if any(not self._pieces([t], None, True).faces for t in things):
                raise ValueError("in 3D, draw lines and points apart from surfaces: p.draw(a, b) instead of p.draw([a, b])")
            self.kind, self._defaults = "surface", _FACES
            if any(isinstance(t, _CurvedPlane) for t in things):
                self._defaults = dict(_FACES, opacity=0.35)
        else:
            self.kind, self._defaults = "curve", _CURVE

    def _title(self, things):
        name = _word(things[0])
        if len(things) > 1:
            name = f"{len(things)} {name}s" if len({_word(t) for t in things}) == 1 else f"{len(things)} shapes"
        if self.f is not None:
            return f"{name} of {', '.join(self.names)}" if self.names else name
        if len(things) == 1 and isinstance(things[0], (_Straight, Circle, Polygon, Plane, Sphere, Quadric, Vector)):
            text = _tidy(repr(things[0]), {})
            text = text.replace("Vector", "point ") if isinstance(things[0], Vector) else text
            if len(text) <= 40:
                return text
        return name

    # ---- what it is now ----

    def _given(self, name):
        """The slider or the point with this name, as it is now."""
        plots = self.plot._group.plots
        point = next((l for p in plots for l in p.layers if isinstance(l, _MovablePoint) and l.name == name), None)
        if point is not None:
            return Vector([Num(v) for v in point._now()])
        if name in self.plot.sliders:
            return Num(self.plot.sliders[name].value)
        raise ValueError(f"there is no slider or point called {name}. The inputs of the function that draw gets "
                         "must have the names of sliders and points")

    def _work(self):
        return _listed(self.f(*[self._given(name) for name in self.names]))

    def _things(self):
        """What to draw, and a mark that changes when it does."""
        if self.fixed is not None:
            return self.fixed
        now = [self._given(name) for name in self.names]
        if self._last is None or self._last[0] != now:
            try:
                found = _listed(self.f(*now))
            except (ArithmeticError, ValueError):         # as for a triangle with all corners on one line
                found = []
            self._last, self.inner = (now, found), None
        return self._last[1]

    def _pieces(self, things, box, fine):
        found = _Pieces(self.dimensions, box, fine)
        for thing in things:
            found.add(thing)
        return found

    def _inside(self, thing, style):
        """The layer that does the work for a ball or a quadric."""
        everywhere = [None] * self.dimensions
        if isinstance(thing, Quadric):
            return _EquationLayer(thing.equation(), everywhere, 0, 3, {}, None, style)
        distance, center, radius = thing.distance, thing.center, thing.radius
        if self.dimensions == 2:
            return _RegionLayer(lambda x, y: distance(center, Vector(x, y)) <= radius, everywhere, 2, {}, None, style)
        return _RegionLayer(lambda x, y, z: distance(center, Vector(x, y, z)) <= radius, everywhere, 3, {}, None, style)

    # ---- for the page ----

    def points(self, view, out):
        axes, things = view.get("axes", ORDINARY), self._things()
        if self.inner_kind:
            things = [t for t in things if isinstance(t, self.inner_kind)]
            if not things:
                return self._nothing(view, out)
            if self.inner is None:
                self.inner = self._inside(things[0], {})
            self.inner._style["detail"] = self._style["detail"]
            return self.inner.points(view, out)
        box = []
        for d, (a, b) in enumerate(view["ranges"]):       # with room for moving the view
            room = (b - a) * 0.5
            ends = [axes.number(d, v) for v in (a - room, b + room)] if axes.axes[d] else [a - room, b + room]
            box.append(ends if all(map(isfinite, ends)) else [axes.number(d, a), axes.number(d, b)])
        found = self._pieces(things, box, not view["rough"])
        size = view["size"] if self.dimensions == 2 else [2] * 3
        frame = {"center": [(a + b) / 2 for a, b in view["ranges"]], "scale": [n / (b - a) for n, (a, b) in zip(size, view["ranges"])]}
        bent = any(axes.axes)

        def shown(points):
            columns = [axes.places(d, list(c)) for d, c in enumerate(zip(*points))]
            return list(zip(*[[(v - c) * s for v in column] for column, c, s in zip(columns, frame["center"], frame["scale"])]))

        def joined(lines):
            numbers, gap = array("f"), [_NONE] * self.dimensions
            for line in lines:
                for p in shown(_finer(line) if bent else line):
                    numbers.extend([max(-1e7, min(1e7, v)) if v == v else v for v in p] if all(v == v for v in p) else gap)
                numbers.extend(gap)
            return out.add(numbers.tobytes())
        if self.kind == "points":
            numbers = array("f", [max(-1e7, min(1e7, v)) for p in (shown(found.dots) if found.dots else [[_NONE] * self.dimensions]) for v in p])
            return dict(frame, points=out.add(numbers.tobytes()))
        if self.kind == "surface":
            vertices, corners, edges, start = array("f"), array("I"), array("I"), 0
            for points, normals, some, sides in found.faces:
                for p, n in zip(shown(points), normals):
                    vertices.extend(p)
                    vertices.extend(c / s for c, s in zip(n, frame["scale"]))
                corners.extend(start + k for corner in some for k in corner)
                edges.extend(start + k for side in sides for k in side)
                start += len(points)
            return dict(frame, vertices=out.add(vertices.tobytes()), corners=out.add(corners.tobytes()), lines=out.add(edges.tobytes()))
        frame["points"] = joined(found.lines)
        if self.dimensions == 2:
            if found.fills and "fill" in self._style:
                frame["fill"] = joined([loop + loop[:1] for loop in found.fills])
            if found.dots:
                frame["marks"] = [list(p) for p in shown(found.dots)]
            if found.words:
                frame["words"] = [list(p) + list(word[1:]) for p, word in zip(shown([word[0] for word in found.words]), found.words)]
        return frame

    def _nothing(self, view, out):
        frame = {"center": [(a + b) / 2 for a, b in view["ranges"]], "scale": [1 / (b - a) for a, b in view["ranges"]]}
        empty = out.add(b"")
        return dict(frame, points=empty, pictures=[]) if self.dimensions == 2 else dict(frame, vertices=empty, corners=empty)

    def some_points(self, ranges, axes):
        things = self._things()
        if self.inner_kind:
            thing = things[0] if things else None
            if isinstance(thing, MetricBall):             # in most metrics it isn't much wider than this
                r = 1.2 * float(thing.radius)
                return [list(axes.places(d, [float(c) - r, float(c) + r])) for d, c in enumerate(thing.center)]
            return [[] for _ in ranges] if thing is None else self._inside(thing, {}).some_points(ranges, axes)
        found = self._pieces(things, None, False)
        points = [p for line in found.lines for p in line] + found.dots + [p for face in found.faces for p in face[0]] + \
            getattr(found, "dots_seen", [])
        points = [p for p in points if all(v == v for v in p)]
        return [[v for v in axes.places(d, [p[d] for p in points]) if v == v] for d in range(self.dimensions)]


def _spread(space, dimensions):
    """A place for each point of a metric space. If the distances don't fit exactly, two points can share a
    place in what coordinates() gives, so this moves them closer to the right distances from there."""
    n = len(space)
    start = [_floats(p) for p in space.coordinates(max(dimensions, n - 1))]
    if n < 3 or n > 60 or not any(abs(c) > 1e-9 for p in start for c in p[dimensions:]) and \
            space.euclidean_dimension() is not None:
        return [p[:dimensions] for p in start]
    # The other coordinates tilt it a little, each its own way, so that no two places are the same.
    places = [[c + 0.2 * sum(v * cos(1 + 2.4 * k * (d + 1)) for k, v in enumerate(p[dimensions:])) for d, c in enumerate(p[:dimensions])]
              for p in start]
    right = [list(map(float, row)) for row in space._rows]
    for _ in range(150):                                  # each step makes the errors smaller (SMACOF)
        moved = []
        for i, p in enumerate(places):
            total = [0.0] * dimensions
            for j, q in enumerate(places):
                if i != j:
                    long = hypot(*[a - b for a, b in zip(p, q)])
                    k = right[i][j] / long if long > 1e-12 else 0.0
                    total = [t + b + k * (a - b) for t, a, b in zip(total, p, q)]
            moved.append([t / (n - 1) for t in total])
        middle = [sum(c) / n for c in zip(*moved)]
        places = [[a - b for a, b in zip(p, middle)] for p in moved]
    return [tuple(p) for p in places]


def _finer(line):
    """A line with more points, for axes that bend it."""
    if len(line) > 50:
        return line
    n, found = 200 // len(line) + 1, []
    for p, q in zip(line, line[1:]):
        found += [tuple(a + (b - a) * k / n for a, b in zip(p, q)) for k in range(n)]
    return found + line[-1:]
