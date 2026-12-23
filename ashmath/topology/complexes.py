"""Shapes made of points, edges, triangles and so on, and what doesn't change when they bend."""

from itertools import combinations, permutations as _orders, product as _pairs

from ..core.matrix import Matrix
from ..core.precision import _whole_number
from .fundamental_group import FundamentalGroup
from .homology import _invariants, _with_modulus, HomologyGroup

__all__ = ["SimplicialComplex"]

_KINDS = [("point", "points"), ("edge", "edges"), ("triangle", "triangles"), ("tetrahedron", "tetrahedra")]


def _least(n, least, what):
    n = _whole_number(n, what)
    if n < least:
        raise ValueError(f"{what} must be {least} or more")
    return n


def _in_order(points):
    """Sorted if they can be, otherwise as they came."""
    try:
        return sorted(points)
    except TypeError:
        return list(points)


class SimplicialComplex:
    """A shape made of points, edges, triangles, tetrahedra and so on, that meet along
    whole sides. List the largest pieces by their corners. Their sides come along:

        K = SimplicialComplex([[1, 2, 3], [3, 4]])      # a triangle with an edge at corner 3
        circle = SimplicialComplex(["ab", "bc", "ca"])  # corners can have any names

    Ready-made shapes:

        SimplicialComplex.sphere(n)     SimplicialComplex.ball(n)
        SimplicialComplex.torus()       SimplicialComplex.klein_bottle()
        SimplicialComplex.annulus()     SimplicialComplex.mobius_strip()
        SimplicialComplex.projective_space(n)
        SimplicialComplex.surface(genus, orientable=True)

    What doesn't change when the shape bends or stretches:

        K.euler_characteristic()        # points - edges + triangles - ...
        K.betti_numbers()               # how many pieces, loops, hollows, ...
        K.homology()                    # the homology groups, in each dimension
        K.homology(1), K.homology(1, modulo=2), K.cohomology()
        K.fundamental_group()           # a FundamentalGroup
        K.is_connected(), K.components()

    For surfaces:

        K.describe()                    # 'torus', 'Klein bottle', 'disk', ...
        K.is_surface(), K.is_closed(), K.is_orientable(), K.genus(), K.boundary()

    Its parts are K.points(), K.simplices(k), K.facets(), K.link(s), K.star(s) and
    K.skeleton(k). New shapes come from K.product(L), K.join(L), K.connected_sum(L),
    K.disjoint_union(L), K.cone(), K.suspension() and K.subdivision(). K.face_space() is
    the FiniteSpace of its pieces.
    """

    def __init__(self, pieces):
        if isinstance(pieces, SimplicialComplex):
            pieces = pieces.facets()
        pieces = [tuple(p) for p in pieces]
        for p in pieces:
            if not p:
                raise ValueError("a piece needs at least one corner")
            if len(set(p)) != len(p):
                raise ValueError(f"{p} has the same corner twice")
        self._points = _in_order(dict.fromkeys(x for p in pieces for x in p))
        self._number = {x: i for i, x in enumerate(self._points)}
        levels = [set() for _ in range(max(map(len, pieces), default=0))]
        for p in pieces:
            levels[len(p) - 1].add(tuple(sorted(self._number[x] for x in p)))
        self._facets = []                        # those that are not a side of another
        for k in range(len(levels) - 1, -1, -1):
            sides = {s[:i] + s[i + 1:] for s in levels[k + 1] for i in range(k + 2)} \
                if k + 1 < len(levels) else set()
            self._facets += sorted(levels[k] - sides)
            levels[k] |= sides
        self._levels = [sorted(s) for s in levels]
        self._cache = {}

    # ---- its parts ----

    @property
    def dimension(self):
        """That of its largest piece: 2 for triangles. It is -1 if there are no pieces."""
        return len(self._levels) - 1

    def _named(self, s):
        return tuple(self._points[i] for i in s)

    def _numbers(self, s):
        """The corners of a piece, as numbers. It must be in this shape."""
        s = tuple(s)
        if not s or any(x not in self._number for x in s) or tuple(sorted(self._number[x] for x in s)) \
                not in self._all():
            raise ValueError(f"{s} is not a piece of this shape")
        return frozenset(self._number[x] for x in s)

    def _all(self):
        if "all" not in self._cache:
            self._cache["all"] = {s for level in self._levels for s in level}
        return self._cache["all"]

    def points(self):
        return list(self._points)

    def simplices(self, k=None):
        """The pieces of dimension k: 0 for points, 1 for edges, 2 for triangles.
        Without k, all of them."""
        if k is None:
            return [self._named(s) for level in self._levels for s in level]
        return [self._named(s) for s in self._level(_least(k, 0, "the dimension"))]

    def _level(self, k):
        return self._levels[k] if 0 <= k < len(self._levels) else []

    def facets(self):
        """The pieces that are not a side of another one."""
        return [self._named(s) for s in self._facets]

    def f_vector(self):
        """How many points, edges, triangles, ... there are."""
        return [len(level) for level in self._levels]

    def __contains__(self, s):
        try:
            self._numbers(s)
        except (TypeError, ValueError):
            return False
        return True

    def __eq__(self, other):
        if not isinstance(other, SimplicialComplex):
            return NotImplemented
        return self._sets() == other._sets()

    def __hash__(self):
        return hash(self._sets())

    def _sets(self):
        return frozenset(frozenset(s) for s in self.facets())

    def __repr__(self):
        parts = []
        for k, n in enumerate(self.f_vector()):
            one, more = _KINDS[k] if k < 4 else (f"{k}-simplex", f"{k}-simplices")
            parts.append(f"{n} {one if n == 1 else more}")
        return f"<SimplicialComplex: {', '.join(parts) or 'empty'}>"

    __str__ = __repr__

    def _of(self, pieces):
        """The shape with these pieces, given by numbers, with the names from here."""
        return SimplicialComplex([self._named(s) for s in pieces])

    def link(self, s):
        """The pieces around the piece s that don't touch it, but make a piece with it.
        For a point inside a surface it is a circle."""
        s = self._numbers(s)
        return self._of([set(f) - s for f in self._facets if s < set(f)])

    def star(self, s):
        """The pieces that have s in them, with their sides."""
        s = self._numbers(s)
        return self._of([f for f in self._facets if s <= set(f)])

    def skeleton(self, k):
        """The pieces of dimension up to k."""
        k = _least(k, 0, "the dimension")
        return self._of([s for level in self._levels[:k + 1] for s in level])

    def components(self):
        """The connected parts, each a SimplicialComplex."""
        parent = list(range(len(self._points)))

        def top(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in self._level(1):
            parent[top(b)] = top(a)
        parts = {}
        for f in self._facets:
            parts.setdefault(top(f[0]), []).append(f)
        return [self._of(parts[i]) for i in sorted(parts, key=lambda i: min(map(min, parts[i])))]

    def is_connected(self):
        """Is it in one part? (The empty shape has none, so it is not.)"""
        return len(self.components()) == 1

    # ---- homology ----

    def euler_characteristic(self):
        """points - edges + triangles - ..., which is 2 for a sphere and 0 for a torus."""
        return sum((-1)**k * n for k, n in enumerate(self.f_vector()))

    def _boundary(self, k):
        """The boundary of each piece of dimension k, as {side: 1 or -1}."""
        place = {s: i for i, s in enumerate(self._level(k - 1))}
        return [{place[s[:i] + s[i + 1:]]: (-1)**i for i in range(k + 1)} for s in self._level(k)]

    def boundary_matrix(self, k):
        """The matrix that takes pieces of dimension k (columns) to their sides (rows),
        in the order of simplices(k). The corners of a piece go in the order of points()."""
        k = _whole_number(k, "the dimension")
        if not 1 <= k <= self.dimension:
            raise ValueError(f"the dimension must be from 1 to {self.dimension}")
        columns = self._boundary(k)
        return Matrix([[c.get(i, 0) for c in columns] for i in range(len(self._level(k - 1)))])

    def _homology(self):
        if "homology" not in self._cache:
            top = self.dimension
            ranks = [(0, [])] + [_invariants(self._boundary(k)) for k in range(1, top + 1)] + [(0, [])]
            self._cache["homology"] = [
                HomologyGroup(len(self._levels[k]) - ranks[k][0] - ranks[k + 1][0], ranks[k + 1][1])
                for k in range(top + 1)]
        return [HomologyGroup(g.rank, list(g.torsion)) for g in self._cache["homology"]]

    @staticmethod
    def _pick(groups, k, modulo):
        zero = HomologyGroup(0, [])
        if modulo:
            groups = [_with_modulus(g, b, modulo) for g, b in zip(groups, [zero] + groups)]
        if k is None:
            return groups
        k = _whole_number(k, "the dimension")
        return groups[k] if 0 <= k < len(groups) else zero

    def homology(self, k=None, modulo=0):
        """The k-th homology group, or a list of all of them. Its rank counts the
        k-dimensional holes. Its torsion shows twists, as in a Klein bottle:

            SimplicialComplex.klein_bottle().homology()      # [ZZ, ZZ x C2, 0]
            SimplicialComplex.klein_bottle().homology(1).torsion      # [2]

        The coefficients are whole numbers, or whole numbers modulo n with modulo=n."""
        return self._pick(self._homology(), k, _least(modulo, 0, "modulo"))

    def cohomology(self, k=None, modulo=0):
        """The k-th cohomology group, or a list of all of them."""
        modulo = _least(modulo, 0, "modulo")
        groups = self._homology()
        if modulo:                               # they are the same groups then
            return self._pick(groups, k, modulo)
        below = [[]] + [g.torsion for g in groups]
        return self._pick([HomologyGroup(g.rank, t) for g, t in zip(groups, below)], k, 0)

    def betti_numbers(self):
        """How many holes there are in each dimension: connected parts, loops, hollows, ...

            SimplicialComplex.torus().betti_numbers()        # [1, 2, 1]
        """
        return [g.rank for g in self._homology()]

    def fundamental_group(self):
        """Its FundamentalGroup: the loops, where those that can be moved into each other
        are the same. The shape must be connected."""
        if not self.is_connected():
            raise ValueError("the fundamental group needs a connected shape")
        near = [[] for _ in self._points]
        for a, b in self._level(1):
            near[a].append(b)
            near[b].append(a)
        # the edges of a tree that reaches all points make no loops, and each of the others makes one
        seen, tree, queue = {0}, set(), [0]
        for a in queue:
            for b in near[a]:
                if b not in seen:
                    seen.add(b)
                    tree.add((min(a, b), max(a, b)))
                    queue.append(b)
        loops = {e: i for i, e in enumerate(e for e in self._level(1) if e not in tree)}
        relations = []
        for a, b, c in self._level(2):
            relations.append([2 * loops[e] + back for e, back in (((a, b), 0), ((b, c), 0), ((a, c), 1))
                              if e in loops])
        return FundamentalGroup(len(loops), relations)

    # ---- surfaces and other manifolds ----

    def _sides(self):
        """{side: the largest pieces that have it}."""
        out = {}
        for f in self._level(self.dimension):
            for i in range(len(f)):
                out.setdefault(f[:i] + f[i + 1:], []).append(f)
        return out

    def _is_even(self):
        """Do all facets have the top dimension, with at most 2 of them at each side?"""
        return self.dimension >= 1 and len(self._facets) == len(self._levels[-1]) \
            and all(len(fs) <= 2 for fs in self._sides().values())

    def is_surface(self):
        """Is it flat like a sheet of paper around every point? It can have edges."""
        if self.dimension != 2 or not self._is_even():
            return False
        # around each point, the triangles must make one circle or one path
        return all(self.link([x]).is_connected() for x in self._points)

    def boundary(self):
        """The edge of the shape: the sides that belong to only one of its largest pieces.
        For an annulus it is two circles."""
        if self.dimension < 1:
            return SimplicialComplex([])
        return self._of([s for s, fs in self._sides().items() if len(fs) == 1])

    def is_closed(self):
        """Does it have no edge, like a sphere?"""
        return self.dimension >= 0 and not self.boundary()._points

    def is_orientable(self):
        """Can left and right be told apart on all of it? Not on a Mobius strip. At most two
        of its largest pieces may meet at a side."""
        if self.dimension == 0:
            return True
        if not self._is_even():
            raise ValueError("this needs a shape like a surface, where at most 2 pieces meet at each side")
        across, sign = {}, {}
        for s, fs in self._sides().items():
            if len(fs) == 2:
                f, g = fs
                # the side gets the sign (-1)**i from the piece whose corner i is left out
                i, j = (next((k for k, x in enumerate(s) if x != h[k]), len(s)) for h in fs)
                turn = -(-1)**(i + j)
                across.setdefault(f, []).append((g, turn))
                across.setdefault(g, []).append((f, turn))
        for start in self._facets:
            if start in sign:
                continue
            sign[start], queue = 1, [start]
            for f in queue:
                for g, turn in across.get(f, ()):
                    if g not in sign:
                        sign[g] = sign[f] * turn
                        queue.append(g)
                    elif sign[g] != sign[f] * turn:
                        return False
        return True

    def genus(self):
        """How many handles a connected surface has: 0 for a sphere, 1 for a torus.
        If it is not orientable, how many projective planes it is made of."""
        if not (self.is_surface() and self.is_connected()):
            raise ValueError("the genus needs a connected surface")
        g = 2 - self.euler_characteristic() - len(self.boundary().components())
        return g // 2 if self.is_orientable() else g

    def describe(self):
        """What it is, for any surface: 'torus', 'Klein bottle', 'orientable surface of
        genus 3', 'torus with 2 holes', ... This is the classification of surfaces.
        Separate parts have a + between them. For other shapes it lists the homology."""
        if not self._points:
            return "empty"
        parts = self.components()
        if len(parts) > 1:
            return " + ".join(p.describe() for p in parts)
        if self.dimension == 0:
            return "point"
        if self.dimension == 1 and self._is_even():
            return "circle" if self.is_closed() else "line segment"
        if not self.is_surface():
            return f"shape of dimension {self.dimension} with homology {', '.join(map(str, self.homology()))}"
        g, holes, orientable = self.genus(), len(self.boundary().components()), self.is_orientable()
        special = {(True, 0, 1): "disk", (True, 0, 2): "annulus", (False, 1, 1): "Mobius strip"}
        if (orientable, g, holes) in special:
            return special[orientable, g, holes]
        name = {(True, 0): "sphere", (True, 1): "torus", (False, 1): "projective plane",
                (False, 2): "Klein bottle"}.get(
                    (orientable, g), f"{'' if orientable else 'non-'}orientable surface of genus {g}")
        return name + (f" with {holes} hole{'s' * (holes > 1)}" if holes else "")

    # ---- new shapes ----

    def _shifted(self, by, renamed={}):
        """The facets, with corners numbered from by + 1."""
        return [tuple(renamed.get(i, i + by + 1) for i in f) for f in self._facets]

    def _need(self, other, what):
        if not isinstance(other, SimplicialComplex):
            raise TypeError(f"{what} needs another SimplicialComplex")
        return other

    def disjoint_union(self, other):
        """Both shapes, next to each other. The corners get the numbers 1, 2, 3, ..."""
        self._need(other, "disjoint_union")
        return SimplicialComplex(self._shifted(0) + other._shifted(len(self._points)))

    def join(self, other):
        """Every point of one is connected to every point of the other. The join of two circles
        is a 3-dimensional sphere. The corners get the numbers 1, 2, 3, ..."""
        self._need(other, "join")
        a, b = self._shifted(0), other._shifted(len(self._points))
        return SimplicialComplex([f + g for f in a for g in b] if a and b else a + b)

    def cone(self):
        """Every point is connected to one new point, the last."""
        return self.join(SimplicialComplex([[1]]))

    def suspension(self):
        """Every point is connected to two new points, one above and one below. This turns
        a sphere into the sphere of one dimension more."""
        return self.join(SimplicialComplex([[1], [2]]))

    def product(self, other):
        """All pairs of a point here and a point there. The product of two circles is a
        torus. The corners are pairs."""
        self._need(other, "product")
        pieces = []
        for f, g in _pairs(self._facets, other._facets):
            m, n = len(f) - 1, len(g) - 1
            # every way to walk from the first corners to the last ones, a step at a time
            for steps in combinations(range(m + n), m):
                i = j = 0
                path = [(0, 0)]
                for k in range(m + n):
                    if k in steps:
                        i += 1
                    else:
                        j += 1
                    path.append((i, j))
                pieces.append([(self._points[f[i]], other._points[g[j]]) for i, j in path])
        return SimplicialComplex(pieces)

    def connected_sum(self, other):
        """Cut a triangle out of each surface and glue the two along the cuts. The corners get
        the numbers 1, 2, 3, ..."""
        self._need(other, "connected_sum")
        for K in (self, other):
            if not (K.is_surface() and K.is_connected()):
                raise ValueError("connected_sum needs two connected surfaces")
        cut, hole = self._facets[-1], other._facets[0]
        glued = {j: i + 1 for i, j in zip(cut, hole)}
        free, count = {}, len(self._points)
        for j in range(len(other._points)):
            if j not in glued:
                count += 1
                free[j] = count
        first = self._shifted(0)[:-1]
        return SimplicialComplex(first + other._shifted(0, {**glued, **free})[1:])

    def subdivision(self):
        """The same shape cut finer: a new corner in the middle of every piece. The corners
        are the old pieces (the barycentric subdivision)."""
        pieces = []
        for f in self._facets:
            for order in _orders(f):
                pieces.append([self._named(sorted(order[:k])) for k in range(1, len(f) + 1)])
        return SimplicialComplex(pieces)

    def face_space(self):
        """The FiniteSpace whose points are the pieces, where the open sets are those that hold
        all sides of what is in them. It has the same homology as the shape."""
        from .finite_spaces import FiniteSpace
        pieces = [s for level in self._levels for s in level]
        place = {s: i for i, s in enumerate(pieces)}
        near = [sum(1 << place[t] for k in range(1, len(s) + 1) for t in combinations(s, k)) for s in pieces]
        return FiniteSpace._make([self._named(s) for s in pieces], near)

    # ---- ready-made shapes ----

    @classmethod
    def ball(cls, n=2):
        """A solid ball of dimension n: a disk for 2. It is one piece."""
        return cls([range(1, _least(n, 0, "the dimension") + 2)])

    @classmethod
    def sphere(cls, n=2):
        """The sphere of dimension n: a circle for 1, the surface of a ball for 2."""
        n = _least(n, 0, "the dimension")
        return cls(combinations(range(1, n + 3), n + 1))

    @classmethod
    def torus(cls):
        """The surface of a ring, with the fewest points possible, 7."""
        return cls([[(i + k) % 7 + 1 for k in t] for i in range(7) for t in ((0, 1, 3), (0, 2, 3))])

    @classmethod
    def projective_space(cls, n=2):
        """The sphere of dimension n with opposite points glued together: the projective plane
        for 2. The number of pieces grows very quickly with n."""
        n = _least(n, 1, "the dimension")
        if n == 2:                               # the fewest points possible, 6
            return cls([[1, 2, 3], [1, 2, 4], [1, 3, 5], [1, 4, 6], [1, 5, 6],
                        [2, 3, 6], [2, 4, 5], [2, 5, 6], [3, 4, 5], [3, 4, 6]])
        # a sphere whose corners are 1, -1, 2, -2, ..., cut finer, and then each piece
        # is the same as its opposite
        names, pieces = {}, set()
        for order in _orders(range(1, n + 2)):
            for signs in _pairs((1, -1), repeat=n):
                corners = [order[0]] + [s * x for s, x in zip(signs, order[1:])]
                piece = []
                for k in range(1, n + 2):
                    part = frozenset(corners[:k])
                    part = min(part, frozenset(-x for x in part), key=sorted)
                    piece.append(names.setdefault(part, len(names) + 1))
                pieces.add(tuple(piece))
        return cls(pieces)

    @classmethod
    def klein_bottle(cls):
        """The closed surface with only one side that two Mobius strips make together."""
        return cls.surface(2, orientable=False)

    @classmethod
    def mobius_strip(cls):
        """A strip whose ends are glued together with a half turn."""
        return cls([[(i + k) % 5 + 1 for k in range(3)] for i in range(5)])

    @classmethod
    def annulus(cls):
        """A disk with a hole, or the side of a cylinder."""
        return cls([[1, 2, 4], [2, 4, 5], [2, 3, 5], [3, 5, 6], [3, 1, 6], [1, 6, 4]])

    @classmethod
    def surface(cls, genus, orientable=True):
        """The closed surface with this genus: a sphere with this many handles, or with
        orientable=False this many projective planes put together."""
        genus = _least(genus, 0 if orientable else 1, "the genus")
        if genus == 0:
            return cls.sphere()
        one = cls.torus() if orientable else cls.projective_space()
        out = one
        for _ in range(genus - 1):
            out = out.connected_sum(one)
        return out
