"""Graphs: vertices, and edges that join two of them."""

from collections import namedtuple
from itertools import combinations

from ..core.float_functions import cos, pi, sin
from ..core.randomness import Random
from ..logic.relations import _bits
from ..logic.sets import _whole
from .colorings import _best_colors, _chromatic, _cliques, _edge_colors, _largest_clique, _with_colors
from .flows import _edge_connectivity, _matching, _vertex_connectivity
from .layouts import _circle
from .networks import _Network
from .planarity import _faces, _is_planar, _kuratowski, _turns
from .spectra import _characteristic, _determinant, _roots
from .walks import _blocks, _count, _pieces, _sides

__all__ = ["Graph"]

MaxFlow = namedtuple("MaxFlow", ["value", "flow", "cut"])

_SOLIDS = ("tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron")


def _size(n, what="n", least=0):
    if _whole(n, what) < least:
        raise ValueError(f"{what} must be {least} or more")
    return n


def _touching(edges):
    """The rows of the graph of these edges, where two are joined if they have a vertex in common."""
    at = {}
    for k, edge in enumerate(edges):
        for i in edge:
            at[i] = at.get(i, 0) | 1 << k
    return [(at[i] | at[j]) & ~(1 << k) for k, (i, j) in enumerate(edges)]


class Graph(_Network):
    """A graph: vertices, and edges that join two of them.

    Parameters
    ----------
    edges : iterable of tuples, or a Relation
        The edges (a, b), or (a, b, weight). A vertex can be anything that can be in a set. The weight can
        be a length, a cost, or how much fits through. It is 1 if you leave it out. An edge (a, a) is a
        loop, and an edge that you give twice is there twice.
    on : iterable, optional
        All vertices. It is only needed for those without edges, or to choose their order.
    places : dict, optional
        Where each vertex goes in a picture, as a point (x, y) or (x, y, z). Without it, Plot.draw finds good
        places.

    Raises
    ------
    ValueError
        If an edge has a vertex that isn't in on, or a weight isn't a real number.

    See Also
    --------
    DirectedGraph : A graph whose edges go one way.
    Plot.draw : Draws it, without crossings if that is possible.
    Relation : Any set of pairs.
    FiniteMetricSpace.from_graph : The distances in a graph as a space.
    SimplicialComplex : Shapes from points, edges and triangles.

    Notes
    -----
    A graph never changes: add_edges, remove and so on give a new one. simple() gives the graph without loops
    and double edges.

    A loop counts twice for the degree, because both of its ends are there. Its vertex is next to itself, so
    it can't get a color, and it is in no independent set.

    Ready-made ones, with the vertices 1 to n unless help says something else: Graph.complete(n), cycle(n),
    path(n), star(n), wheel(n), empty(n), complete_multipartite(a, b, ...), grid(a, b), hypercube(n), petersen(),
    kneser(n, k), circulant(n, steps), solid(name), random(n, p) and random_tree(n). Others come from
    Graph.where(vertices, rule), from_matrix, from_degrees and from_prufer_code. Graph.all(n) has every graph
    with n vertices, up to their names.

    No quick method is known for the largest clique, the fewest colors, Hamilton cycles and the shortest
    tour. The answers here are always exact, so for large graphs those can take very long.

    Examples
    --------
    >>> G = Graph([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])
    >>> G.degree("c"), G.is_connected(), G.is_tree()
    (3, True, False)
    >>> G.shortest_path("a", "d")
    ['a', 'c', 'd']
    >>> G.coloring()
    {'a': 2, 'b': 3, 'c': 1, 'd': 2}
    >>> P = Graph.petersen()
    >>> P.chromatic_number(), P.girth(), P.is_planar(), P.hamilton_cycle()
    (3, 5, False, None)
    >>> P.automorphism_group().order()
    120
    >>> roads = Graph([("A", "B", 4), ("A", "C", 1), ("C", "B", 2), ("B", "D", 5)])
    >>> roads.distance("A", "D"), roads.minimum_spanning_tree().edges()
    (8, [('A', 'C'), ('B', 'C'), ('B', 'D')])
    >>> H = Graph([(1, 1), (1, 2), (1, 2)])                 # a loop and a double edge
    >>> H.degree(1), H.count_edges(1, 2), H.euler_path()
    (4, 2, [1, 1, 2, 1])
    """

    __slots__ = ()

    # ----- ways to make one -----

    @classmethod
    def _ready(cls, n, pairs, places=None):
        """Vertices 1 to n, and edges between the places in that list."""
        new = cls._of(range(1, n + 1), [0] * n, places=places)
        for i, j in pairs:
            new._put(i, j)
        return new

    @classmethod
    def empty(cls, n):
        """The vertices 1 to n without any edges."""
        return cls._ready(_size(n), [])

    @classmethod
    def complete(cls, n):
        """The vertices 1 to n, all joined to each other."""
        return cls._ready(_size(n), combinations(range(n), 2), _circle(n))

    @classmethod
    def path(cls, n):
        """The vertices 1 to n in a line, each joined to the next one."""
        return cls._ready(_size(n), [(i, i + 1) for i in range(n - 1)], [(float(i), 0.0) for i in range(n)])

    @classmethod
    def cycle(cls, n):
        """The vertices 1 to n in a circle, each joined to the next one."""
        return cls.circulant(_size(n, least=3), [1])

    @classmethod
    def star(cls, n):
        """The vertices 1 to n, where 1 is joined to all others."""
        _size(n, least=1)
        return cls._ready(n, [(0, i) for i in range(1, n)], cls._around_one(n))

    @classmethod
    def wheel(cls, n):
        """The vertices 1 to n, where 1 is joined to all others, and they are in a circle."""
        _size(n, least=4)
        return cls._ready(n, [(0, i) for i in range(1, n)] + [(i, i % (n - 1) + 1) for i in range(1, n)],
                          cls._around_one(n))

    @staticmethod
    def _around_one(n):
        r = max(1.0, 0.5 / sin(pi / (n - 1))) if n > 2 else 1.0
        return [(0.0, 0.0)] + [(r * sin(2 * pi * k / (n - 1)), r * cos(2 * pi * k / (n - 1))) for k in range(n - 1)]

    @classmethod
    def complete_multipartite(cls, *sizes):
        """Groups of these sizes, where two vertices are joined if they aren't in the same group.
        complete_multipartite(3, 3) is three houses, each joined to water, gas and electricity."""
        group = [k for k, size in enumerate(sizes) for _ in range(_size(size, "a size"))]
        places = _circle(len(group))
        if len(sizes) == 2:
            places = [(i - (size - 1) / 2, 1.5 * (1 - k)) for k, size in enumerate(sizes) for i in range(size)]
        return cls._ready(len(group), [(i, j) for i, j in combinations(range(len(group)), 2) if group[i] != group[j]], places)

    @classmethod
    def grid(cls, a, b):
        """The points (x, y) for x from 1 to a and y from 1 to b, each joined to those next to it."""
        _size(a, "a"), _size(b, "b")
        spots = [(x, y) for x in range(1, a + 1) for y in range(1, b + 1)]
        new = cls._of(spots, [0] * (a * b), places=[(float(x), float(y)) for x, y in spots])
        for k, (x, y) in enumerate(spots):
            if x < a:
                new._put(k, k + b)
            if y < b:
                new._put(k, k + 1)
        return new

    @classmethod
    def hypercube(cls, n):
        """The corners of a cube in n dimensions. They are texts of n digits 0 and 1, and an edge changes one
        digit."""
        _size(n)
        ways = [(1.0, 0.0), (0.0, 1.0)] if n < 3 else [(1.0, 0.0), (0.0, 1.0), (0.45, 0.3)] if n == 3 else \
            [(cos(pi * k / n) * 1.3, sin(pi * k / n) * 1.3) for k in range(n)]
        places = [tuple(sum(w[d] for k, w in enumerate(ways) if i >> k & 1) for d in (0, 1)) for i in range(1 << n)]
        return cls._of([format(i, f"0{n}b") if n else "" for i in range(1 << n)],
                       [sum(1 << (i ^ 1 << k) for k in range(n)) for i in range(1 << n)], places=places)

    @classmethod
    def petersen(cls):
        """The Petersen graph, which has 10 vertices and shows that many things which seem true aren't."""
        places = [(r * sin(2 * pi * k / 5), r * cos(2 * pi * k / 5)) for r in (2.0, 1.0) for k in range(5)]
        return cls._ready(10, [e for k in range(5) for e in ((k, (k + 1) % 5), (k, k + 5), (k + 5, (k + 2) % 5 + 5))], places)

    @classmethod
    def kneser(cls, n, k):
        """The subsets of 1 to n with k things, as frozensets, joined if they have nothing in common."""
        some = [frozenset(s) for s in combinations(range(1, _size(n) + 1), _size(k, "k", 1))]
        return cls.where(some, lambda a, b: not a & b)

    @classmethod
    def circulant(cls, n, steps):
        """The vertices 1 to n in a circle, each joined to those that are this many places on, for each number
        in the list steps."""
        _size(n)
        return cls._ready(n, [(i, (i + _whole(s, "a step")) % n) for i in range(n) for s in steps if s % n], _circle(n))

    @classmethod
    def solid(cls, name):
        """The corners and edges of a "tetrahedron", "cube", "octahedron", "dodecahedron" or "icosahedron"."""
        if name not in _SOLIDS:
            raise ValueError("the solids are " + ", ".join(_SOLIDS))
        if name == "tetrahedron":
            pairs = combinations(range(4), 2)
        elif name == "octahedron":
            pairs = [(i, j) for i, j in combinations(range(6), 2) if i + j != 5]
        elif name == "cube":
            pairs = [(i, i ^ 1 << k) for i in range(8) for k in range(3)]
        elif name == "icosahedron":                        # two points, and two rings of five
            pairs = [e for k in range(5) for e in (
                (0, 1 + k), (1 + k, 1 + (k + 1) % 5), (1 + k, 6 + k), (1 + k, 6 + (k + 1) % 5), (6 + k, 6 + (k + 1) % 5),
                (6 + k, 11))]
        else:                                              # rings of 5, 10 and 5
            pairs = [e for k in range(5) for e in (
                (k, (k + 1) % 5), (k, 5 + 2 * k), (6 + 2 * k, 15 + k), (15 + k, 15 + (k + 1) % 5))]
            pairs += [(5 + k, 5 + (k + 1) % 10) for k in range(10)]
        return cls._ready({"tetrahedron": 4, "cube": 8, "octahedron": 6, "dodecahedron": 20, "icosahedron": 12}[name], pairs)

    @classmethod
    def random(cls, n, p=0.5, seed=None):
        """The vertices 1 to n, where any two are joined with probability p. The same seed gives the same
        graph."""
        if not 0 <= p <= 1:
            raise ValueError("a probability is from 0 to 1")
        random = Random(seed)
        return cls._ready(_size(n), [e for e in combinations(range(n), 2) if random.random() < p])

    @classmethod
    def random_tree(cls, n, seed=None):
        """A tree with the vertices 1 to n. All of the n**(n - 2) trees are equally likely."""
        random = Random(seed)
        if _size(n, least=1) == 1:
            return cls.empty(1)
        return cls.from_prufer_code([random.randint(1, n) for _ in range(n - 2)])

    @classmethod
    def from_prufer_code(cls, code):
        """The tree with this Prüfer code: a list of n - 2 numbers from 1 to n, for a tree with n vertices."""
        code = list(code)
        n = len(code) + 2
        if any(not 1 <= _whole(c, "a number in the code") <= n for c in code):
            raise ValueError(f"a code with {n - 2} numbers has only numbers from 1 to {n}")
        times, pairs = [code.count(i + 1) for i in range(n)], []
        for c in code:
            leaf = times.index(0)
            pairs.append((leaf, c - 1))
            times[leaf] = -1
            times[c - 1] -= 1
        last = [i for i, t in enumerate(times) if t == 0]
        return cls._ready(n, pairs + [tuple(last)])

    @classmethod
    def from_degrees(cls, degrees):
        """A graph where vertex 1 has the first of these degrees, vertex 2 the second, and so on. It raises a
        ValueError if there is none."""
        left = [[_whole(d, "a degree"), i] for i, d in enumerate(degrees)]
        n, pairs = len(left), []
        while left:                                        # Havel and Hakimi
            left.sort(key=lambda v: (-v[0], v[1]))
            d, i = left.pop(0)
            if d < 0 or d > len(left) or any(v[0] < 1 for v in left[:d]):
                raise ValueError("no graph has these degrees")
            for v in left[:d]:
                v[0] -= 1
                pairs.append((i, v[1]))
        return cls._ready(n, pairs)

    @classmethod
    def all(cls, n, connected=False):
        """All graphs with n vertices that differ in more than names, as a list, or only the connected ones.
        There are 1, 2, 4, 11, 34, 156, 1044, ... from n = 1 on. It is for n up to 7."""
        if _size(n) > 7:
            raise ValueError("there are too many graphs with more than 7 vertices")
        found = [cls.empty(0)]
        for m in range(n):
            kinds = {}
            for G in found:
                for new in range(1 << m):                  # the neighbors of one more vertex
                    rows = [row | (new >> i & 1) << m for i, row in enumerate(G._rows)] + [new]
                    degree = [_count(row) for row in rows]
                    if degree[-1] < max(degree):           # it is enough to add a vertex with the most neighbors
                        continue
                    kind = tuple(sorted((d, tuple(sorted(degree[j] for j in _bits(row))),
                                         sum(_count(rows[j] & row) for j in _bits(row))) for d, row in zip(degree, rows)))
                    some = kinds.setdefault(kind, [])
                    H = cls._of(range(1, m + 2), rows)
                    if not any(H.is_isomorphic(K) for K in some):
                        some.append(H)
            found = sorted((G for some in kinds.values() for G in some), key=lambda G: G.count_edges())
        return [G for G in found if G.is_connected()] if connected else found

    # ----- vertices -----

    def neighbors(self, a):
        """All vertices that are joined to a, as a set. With a loop, a is one of them."""
        i = self._at(a)
        return self._named(self._rows[i] | self._loops() & 1 << i)

    def degree(self, a):
        """How many edges a has. A loop counts twice."""
        return self._degrees()[self._at(a)]

    def _degrees(self):
        found = [_count(row) for row in self._rows]
        for (i, j), some in self._many.items():
            found[i] += len(some) - 1 if i != j else 2 * len(some)
        return found

    def degrees(self):
        """The degree of every vertex, as a dict."""
        return dict(zip(self.vertices, self._degrees()))

    def is_regular(self):
        """Do all vertices have the same degree?"""
        return len(set(self._degrees())) < 2

    def is_complete(self):
        """Is every vertex joined to all others?"""
        return all(_count(row) == len(self) - 1 for row in self._rows)

    def count_triangles(self):
        """How many sets of three vertices are all joined to each other."""
        return sum(_count(self._rows[i] & self._rows[j]) for i, j in self._pairs()) // 3

    # ----- in one piece -----

    def is_connected(self):
        """Is there a path between any two vertices? The graph without vertices doesn't count."""
        return len(_pieces(self._rows)) == 1

    def components(self):
        """The connected parts, as a list of sets of vertices."""
        return [self._named(piece) for piece in _pieces(self._rows)]

    def is_forest(self):
        """Does it have no cycles?"""
        return self.count_edges() == len(self) - len(_pieces(self._rows))

    def is_tree(self):
        """Is it connected without any cycles?"""
        return self.is_connected() and self.is_forest()

    def blocks(self):
        """The largest parts that no single vertex takes apart, as a list of sets. They can share a vertex."""
        single = [{x} for x, row in zip(self.vertices, self._rows) if not row]
        return [{self.vertices[i] for edge in block for i in edge} for block in _blocks(self._rows)] + single

    def cut_vertices(self):
        """The vertices without which the graph falls into more parts, as a set."""
        seen, found = set(), set()
        for block in _blocks(self._rows):
            here = {i for edge in block for i in edge}
            found |= seen & here
            seen |= here
        return {self.vertices[i] for i in found}

    def bridges(self):
        """The edges without which the graph falls into more parts, as a list."""
        return [(self.vertices[i], self.vertices[j]) for i, j in sorted(
            tuple(sorted(block[0])) for block in _blocks(self._rows) if len(block) == 1 and block[0] not in self._many)]

    def vertex_connectivity(self):
        """The fewest vertices that must go before the graph falls apart or only one vertex is left."""
        return _vertex_connectivity(self._rows)

    def edge_connectivity(self):
        """The fewest edges that must go before the graph falls apart."""
        return _edge_connectivity(self._rows, lambda i, j: len(self._all_weights(i, j)))

    # ----- distances -----

    def radius(self):
        """The smallest eccentricity, or None if the graph isn't connected."""
        return min((self.eccentricity(x) for x in self.vertices), default=None) if self.is_connected() else None

    def center(self):
        """The vertices with the smallest eccentricity, as a set. It is empty if the graph isn't connected."""
        if not self.is_connected():
            return set()
        far = {x: self.eccentricity(x) for x in self.vertices}
        return {x for x, d in far.items() if d == min(far.values())}

    def metric_space(self):
        """The FiniteMetricSpace of its vertices with these distances. The graph must be connected."""
        from ..geometry.metric_spaces import FiniteMetricSpace
        if len(self) == 1:
            return FiniteMetricSpace.from_matrix([[0]], self.vertices)
        if not self.is_connected():
            raise ValueError("the graph must be in one piece")
        return FiniteMetricSpace.from_graph(self.weighted_edges())

    # ----- trees -----

    def minimum_spanning_tree(self):
        """A tree that joins all vertices with the smallest total weight, as a Graph. If the graph isn't
        connected, it is one tree for each part."""
        part, kept = list(range(len(self))), []

        def top(i):
            while part[i] != i:
                part[i] = i = part[part[i]]
            return i
        for i, j in sorted(self._pairs(), key=lambda e: self._weight(*e)):          # Kruskal
            a, b = top(i), top(j)
            if a != b:
                part[a] = b
                kept.append((i, j))
        return self._only(kept)

    def count_spanning_trees(self):
        """How many trees use some of the edges and join all vertices. The weights don't matter."""
        if not len(self):
            return 0
        n = len(self) - 1                                  # Kirchhoff's theorem
        one = Graph([(a, b) for a, b in self.edges() if a != b], on=self.vertices)      # without weights and loops
        return _determinant([[row.get(j, 0) for j in range(n)] for row in one._laplacian()[:n]])

    def prufer_code(self):
        """The Prüfer code of a tree: take away the first vertex with one edge and write down its neighbor,
        until two vertices are left. "First" is by the order of .vertices."""
        if not self.is_tree() or len(self) < 2:
            raise ValueError("only a tree with at least 2 vertices has a Prüfer code")
        rows, code = list(self._rows), []
        for _ in range(len(self) - 2):
            i = next(i for i, row in enumerate(rows) if _count(row) == 1)
            j = next(_bits(rows[i]))
            rows[i] = 0
            rows[j] ^= 1 << i
            code.append(self.vertices[j])
        return code

    # ----- matchings, cliques and covers -----

    def is_bipartite(self):
        """Can the vertices be split into two sides so that every edge goes from one to the other?"""
        return self.sides() is not None

    def sides(self):
        """The two sides of a bipartite graph, as a pair of sets, or None if it isn't bipartite."""
        side = None if self._loops() else _sides(self._rows)
        return None if side is None else (self._named(side), self._named((1 << len(self)) - 1 & ~side))

    def maximum_matching(self):
        """As many edges as possible without any vertex in common, as a list. The weights don't matter."""
        return [(self.vertices[i], self.vertices[j]) for i, j in enumerate(_matching(self._rows)) if j is not None and i < j]

    def has_perfect_matching(self):
        """Is there a matching with every vertex in it?"""
        return None not in _matching(self._rows)

    def cliques(self):
        """All cliques that can't get another vertex, one at a time as sets. In a clique any two vertices are
        joined."""
        return (self._named(clique) for clique in _cliques(self._rows))

    def largest_clique(self):
        """As many vertices as possible that are all joined to each other, as a set."""
        return self._named(_largest_clique(self._rows))

    def clique_number(self):
        """How many vertices the largest clique has."""
        return _count(_largest_clique(self._rows))

    def _independent(self):
        spots = [i for i in range(len(self)) if (i, i) not in self._many]
        found = _largest_clique([sum(1 << k for k, j in enumerate(spots) if j != i and not self._rows[i] >> j & 1) for i in spots])
        return sum(1 << spots[k] for k in _bits(found))

    def largest_independent_set(self):
        """As many vertices as possible without any edge between them, as a set."""
        return self._named(self._independent())

    def independence_number(self):
        """How many vertices the largest independent set has."""
        return _count(self._independent())

    def smallest_vertex_cover(self):
        """As few vertices as possible such that every edge has at least one of them, as a set."""
        return self._named((1 << len(self)) - 1 & ~self._independent())

    # ----- colors -----

    def coloring(self, colors=None):
        """A color for each vertex such that neighbors have different ones, as a dict. The colors are 1, 2, 3 and
        so on. There are as few as possible, or at most the number you give, and then it is None if that
        isn't enough. It is also None if there is a loop."""
        if self._loops():
            found = None
        elif colors is None:
            found = _best_colors(self._rows)
        else:
            found = _with_colors(self._rows, _size(colors, "colors"))
        return None if found is None else {x: c + 1 for x, c in zip(self.vertices, found)}

    def chromatic_number(self):
        """The fewest colors for the vertices such that neighbors have different ones, or None if there is a
        loop."""
        return None if self._loops() else max(_best_colors(self._rows), default=-1) + 1

    def chromatic_polynomial(self):
        """The Polynomial that says for each number of colors how many colorings there are."""
        from ..core.polynomial import Polynomial
        return Polynomial([0] if self._loops() else _chromatic(self._rows, {}))

    def edge_coloring(self):
        """A color for each edge such that edges with a common vertex have different ones, as a dict, with as
        few colors as possible. The colors are 1, 2, 3 and so on. Where there are several edges between two
        vertices, it is a tuple with a color for each. It is None if there is a loop."""
        if self._loops():
            return None
        found = self._edge_colors()
        return {(self.vertices[i], self.vertices[j]):
                tuple(c + 1 for c in found[i, j]) if (i, j) in self._many else found[i, j][0] + 1 for i, j in self._pairs()}

    def _edge_colors(self):
        """For each pair of vertices the colors from 0 of its edges."""
        if not self._many:
            return {pair: (c,) for pair, c in _edge_colors(self._rows).items()}
        edges, found = [(i, j) for i, j, _ in self._all()], {}
        for edge, c in zip(edges, _best_colors(_touching(edges))):
            found.setdefault(edge, []).append(c)
        return found

    def chromatic_index(self):
        """The fewest colors for the edges, or None if there is a loop. By Vizing's theorem it is the largest
        degree or one more, unless there are several edges between two vertices."""
        if self._loops():
            return None
        return max((c for some in self._edge_colors().values() for c in some), default=-1) + 1

    # ----- without crossings -----

    def is_planar(self):
        """Can it be drawn in the plane without crossings?"""
        return _is_planar(self._rows)

    def embedding(self):
        """The neighbors of each vertex in the order they go around it in a drawing without crossings, as a dict
        of lists. A neighbor is there once for each edge, and for a loop the vertex itself is there twice. It is
        None if the graph isn't planar."""
        rows, ways = self._stretched()
        around = _turns(rows)
        if around is None:
            return None
        end = {}                                           # where the edge goes that starts with (i, j)
        for way in ways:
            end[way[0], way[1]], end[way[-1], way[-2]] = way[-1], way[0]
        return {x: [self.vertices[end[i, j]] for j in around[i]] for i, x in enumerate(self.vertices)}

    def _stretched(self):
        """The rows of the graph with more vertices along the edges, so that it has no loops or double edges, and
        the way along each edge."""
        rows, ways, seen = list(self._rows), [], set()
        for i, j, _ in self._all():
            way = [i, j]
            if i == j or (i, j) in seen:
                n = len(rows)
                way[1:1] = [n, n + 1] if i == j else [n]
                rows += [0] * (len(way) - 2)
                for a, b in zip(way, way[1:]):
                    rows[a] |= 1 << b
                    rows[b] |= 1 << a
            seen.add((i, j))
            ways.append(way)
        return rows, ways

    def faces(self):
        """The faces of a drawing without crossings, as lists of the vertices around them. The outside is one
        of them too. The graph must be connected and planar."""
        if not self.is_connected():
            raise ValueError("the graph must be in one piece")
        faces, _ = self._all_faces()
        return [self._names([i for i in face if i < len(self)]) for face in faces]

    def _all_faces(self):
        """The faces of the stretched graph, and the way along each edge."""
        rows, ways = self._stretched()
        around = _turns(rows)
        if around is None:
            raise ValueError("this graph isn't planar, so it has no faces. kuratowski_subgraph() shows why")
        return _faces(around) or [[0]], ways

    def dual(self):
        """The dual graph: a vertex for each of the faces(), numbered from 1, and an edge across each edge, which
        joins the faces on its two sides. If they are the same face, that is a loop."""
        if not self.is_connected():
            raise ValueError("the graph must be in one piece")
        faces, ways = self._all_faces()
        left = {}                                          # the face on the left of each edge, for both ways
        for k, face in enumerate(faces):
            for a, b in zip(face, face[1:] + face[:1]):
                left[a, b] = k + 1
        return Graph([(left[way[0], way[1]], left[way[1], way[0]]) for way in ways], on=range(1, len(faces) + 1))

    def kuratowski_subgraph(self):
        """Why a graph isn't planar: a part of it that is complete(5) or complete_multipartite(3, 3), maybe with
        more vertices along the edges. It is None if the graph is planar."""
        if _is_planar(self._rows):
            return None
        edges = _kuratowski(self._rows)
        return self._only(edges, sorted({i for edge in edges for i in edge}))

    # ----- matrices -----

    def laplacian_matrix(self):
        """The degrees on the diagonal, minus the adjacency matrix. With weights, a degree is the weights of the
        edges at a vertex together. Loops make no difference."""
        from ..core.matrix import Matrix
        n = len(self)
        if not n:
            raise ValueError("a graph without vertices has no matrix")
        return Matrix([[row.get(j, 0) for j in range(n)] for row in self._laplacian()])

    def _laplacian(self):
        rows = []
        for i, near in enumerate(self._sparse()):
            row = {j: -w for j, w in near.items() if j != i}
            row[i] = -sum(row.values())
            rows.append(row)
        return rows

    def laplacian_spectrum(self):
        """The eigenvalues of the Laplacian matrix, as a list from 0 up. There are as many 0s as components."""
        return _roots(_characteristic(self._laplacian()))

    def incidence_matrix(self):
        """A Matrix with a row for each vertex and a column for each of the edges(), with a 1 where they belong
        together, or a 2 for a loop, and 0 elsewhere."""
        from ..core.matrix import Matrix
        pairs = [(i, j) for i, j, _ in self._all()]
        if not pairs:
            raise ValueError("a graph without edges has no incidence matrix")
        return Matrix([[pair.count(i) for pair in pairs] for i in range(len(self))])

    # ----- new ones and others -----

    def complement(self):
        """The same vertices, joined where they aren't joined here. It has no loops."""
        full = (1 << len(self)) - 1
        return Graph._of(self.vertices, [full & ~row & ~(1 << i) for i, row in enumerate(self._rows)], None, self)

    def line_graph(self):
        """A vertex for each edge, joined if the edges have a vertex in common. If there are several edges from a
        to b, they are (a, b, 1), (a, b, 2) and so on."""
        names, edges = [], [(i, j) for i, j, _ in self._all()]
        for k, (i, j) in enumerate(edges):
            name = self.vertices[i], self.vertices[j]
            names.append(name if edges.count((i, j)) == 1 else name + (edges[:k].count((i, j)) + 1,))
        return Graph._of(names, _touching(edges))

    def join(self, other):
        """Both graphs next to each other, with every vertex of one joined to every vertex of the other. Their
        vertices become (0, x) and (1, x)."""
        new, n = self.disjoint_union(other), len(self)
        for i in range(n):
            for j in range(n, len(new)):
                new._put(i, j)
        return new

    def contract(self, a, b):
        """The graph where a and b become one vertex, a, with the edges of both. If they were joined, that edge is
        gone. If there were several edges between them, one of the smallest weight is gone and the others are
        loops."""
        i, j = self._at(a), self._at(b)
        if i == j:
            raise ValueError("this needs two different vertices")
        rest = self.remove_edges((a, b)) if self.has_edge(a, b) else self
        return Graph([(a if x == b else x, a if y == b else y, w) for x, y, w in rest.weighted_edges()],
                     on=[x for x in self.vertices if x != b])

    def directed(self):
        """The DirectedGraph with every edge both ways. A loop stays one loop."""
        from .directed import DirectedGraph
        return DirectedGraph._of(self.vertices, list(self._rows), dict(self._weights), self, many=dict(self._many))

    def simplicial_complex(self):
        """The SimplicialComplex of its vertices and edges. That can't have loops and double edges, so those get
        new vertices along them, (a, b, 1), (a, b, 2) and so on, which doesn't change the shape."""
        from ..topology.complexes import SimplicialComplex
        rows, ways = self._stretched()
        names = list(self.vertices) + [None] * (len(rows) - len(self))
        for way in ways:
            a, b = self.vertices[way[0]], self.vertices[way[-1]]
            for i in way[1:-1]:
                k = 1
                while (a, b, k) in names:
                    k += 1
                names[i] = a, b, k
        return SimplicialComplex([(x,) for x in names] + [
            (names[i], names[j]) for way in ways for i, j in zip(way, way[1:])])
