"""What graphs with and without directions have in common."""

from collections import Counter

from ..core.num import Num
from ..logic.relations import _bits, Relation
from ..logic.sets import _items, _whole
from .flows import _max_flow
from .layouts import _layout
from .spectra import _characteristic, _roots
from .symmetries import _marked, _match, _symmetries
from .walks import _count, _euler, _hamilton, _shortest, _shortest_cycle, _shortest_tour, _steps, _way

__all__ = []


def _number(w):
    """A weight. Whole numbers stay as they are, so that they are quick."""
    if isinstance(w, int) and not isinstance(w, bool):
        return w
    try:
        w = Num(w)
    except (TypeError, ValueError):
        raise ValueError(f"a weight must be a number, not {w!r}") from None
    if not w.is_real():
        raise ValueError("a weight must be a real number")
    return w


class _Network:
    """Vertices and edges. Row i has a bit for every other vertex that an edge leads to from vertex i.

    _many has the weights of all edges from i to j if there is more than one, and of loops, where j is i. The
    smallest one is in _weights too, so that whatever only needs one edge can leave _many alone."""

    __slots__ = {"vertices": "All vertices, as a tuple.", "_place": "", "_rows": "", "_into": "", "_weights": "", "_many": "",
                 "_given": "", "_source": "", "_found": ""}
    _directed = False

    def __init__(self, edges, on=None, places=None):
        if isinstance(edges, _Network):
            on = edges.vertices if on is None else on
            edges = edges.weighted_edges()
        elif isinstance(edges, Relation):
            on = edges.left if on is None else on
            if not self._directed:                 # (a, b) and (b, a) are one edge
                edges = {frozenset(pair): pair for pair in edges}.values()
        given = []
        for edge in edges:
            edge = tuple(edge)
            if len(edge) not in (2, 3):
                raise ValueError(f"{edge!r} isn't an edge. Give (a, b), or (a, b, weight)")
            given.append(edge)
        self._set(_items([x for edge in given for x in edge[:2]] if on is None else on))
        for a, b, *weight in given:
            i, j = self._place.get(a), self._place.get(b)
            if i is None or j is None:
                raise ValueError(f"{a if i is None else b!r} of the edge {(a, b)!r} isn't one of the vertices")
            self._add(i, j, _number(weight[0]) if weight else 1)
        if places is not None:
            self._given = {x: tuple(float(c) for c in places[x]) for x in self.vertices if x in places}
            if len(self._given) < len(self.vertices) or len({len(p) for p in self._given.values()} | {2}) > 2 or \
                    any(len(p) not in (2, 3) for p in self._given.values()):
                raise ValueError("places must have a point for each vertex, all of them in 2D or all in 3D")

    def _set(self, vertices, rows=None, into=None, weights=None, many=None):
        self.vertices = tuple(vertices)
        self._place = {x: i for i, x in enumerate(self.vertices)}
        self._rows = [0] * len(self.vertices) if rows is None else rows
        if self._directed:
            if into is None:
                into = [0] * len(self.vertices)
                for i, row in enumerate(self._rows):
                    for j in _bits(row):
                        into[j] |= 1 << i
            self._into = into
        else:
            self._into = self._rows
        self._weights = weights or {}              # {(i, j): weight}, only for those that aren't 1
        self._many = many or {}                    # {(i, j): their weights, the smallest first}
        self._given, self._source, self._found = None, None, {}

    @classmethod
    def _of(cls, vertices, rows, weights=None, source=None, places=None, many=None):
        new = object.__new__(cls)
        new._set(vertices, rows, None, weights, many)
        if source is not None:                     # it looks the same in a picture as in this graph
            new._source = source._source or source
        if places is not None:
            new._given = {x: tuple(map(float, p)) for x, p in zip(new.vertices, places)}
        return new

    def _add(self, i, j, weight=1):
        """One more edge from i to j, which can be there already."""
        if i != j and not self._rows[i] >> j & 1:
            return self._put(i, j, weight)
        some = tuple(sorted(self._all_weights(i, j) + (weight,)))
        self._weights.pop((i, j), None)
        self._many[i, j] = some
        if not self._directed:
            self._weights.pop((j, i), None)
            self._many[j, i] = some
        if i != j:
            self._put(i, j, some[0])

    def _all_weights(self, i, j):
        """The weights of all edges from i to j, the smallest first."""
        return self._many.get((i, j)) or ((self._weight(i, j),) if self._rows[i] >> j & 1 else ())

    def _loops(self):
        """The vertices with a loop, as bits."""
        return sum(1 << i for i, j in self._many if i == j)

    def _put(self, i, j, weight=1):
        self._rows[i] |= 1 << j
        self._into[j] |= 1 << i
        if weight != 1:
            self._weights[i, j] = weight
            if not self._directed:
                self._weights[j, i] = weight

    def _weight(self, i, j):
        return self._weights.get((i, j), 1)

    def _pairs(self):
        """The edges as numbers of vertices, without loops, and only one of those between the same vertices."""
        for i, row in enumerate(self._rows):
            for j in _bits(row if self._directed else row >> i << i):
                yield i, j

    def _all(self):
        """All edges as numbers of vertices and a weight."""
        for i, row in enumerate(self._rows):
            row |= ((i, i) in self._many) << i
            for j in _bits(row if self._directed else row >> i << i):
                for w in self._all_weights(i, j):
                    yield i, j, w

    def _at(self, x):
        try:
            return self._place[x]
        except KeyError:
            raise ValueError(f"{x!r} isn't a vertex of this graph") from None

    def _named(self, mask):
        return {self.vertices[i] for i in _bits(mask)}

    def _names(self, path):
        return None if path is None else [self.vertices[i] for i in path]

    @classmethod
    def where(cls, vertices, rule, loops=False):
        """The graph with an edge from a to b if rule(a, b) is true, for any two different vertices. Without
        directions, one of rule(a, b) and rule(b, a) is enough. With loops=True, a and b can be the same."""
        vertices = _items(vertices)
        new = cls._of(vertices, [0] * len(vertices))
        for i, a in enumerate(vertices):
            for j, b in enumerate(vertices):
                if i != j and rule(a, b):
                    new._put(i, j)
            if loops and rule(a, a):
                new._add(i, i)
        return new

    @classmethod
    def from_matrix(cls, matrix, names=None, several=False):
        """The graph whose adjacency_matrix is this one. An entry that isn't 0 is the weight of an edge, or with
        several=True it is how many edges there are. A loop in a graph without directions counts twice. The
        vertices are 1, 2, 3 and so on, or the names."""
        rows = [[_number(v) for v in row] for row in getattr(matrix, "entries", matrix)]
        n = len(rows)
        names = _items(range(1, n + 1) if names is None else names)
        if any(len(row) != n for row in rows) or len(names) != n:
            raise ValueError("this needs a square matrix, with a different name for each row")
        if not cls._directed and any(rows[i][j] != rows[j][i] for i in range(n) for j in range(i)):
            raise ValueError("the matrix must be symmetric. For others there is DirectedGraph.from_matrix")
        new = cls._of(names, [0] * n)
        for i in range(n):
            for j in range(0 if cls._directed else i, n):
                v = rows[i][j]
                if several and (v != int(v) or v < 0):
                    raise ValueError("with several=True, all entries must be whole numbers from 0 up")
                if i == j and not cls._directed:
                    if several and v % 2:
                        raise ValueError("a loop counts twice, so the entries on the diagonal must be even")
                    v = v // 2 if isinstance(v, int) and v % 2 == 0 else Num(v) / 2
                for w in [1] * int(v) if several else [v] if v != 0 else []:
                    new._add(i, j, w)
        return new

    # ----- vertices and edges -----

    def edges(self):
        """All edges, as a list of pairs. A pair is there as often as there are edges between the two."""
        return [(self.vertices[i], self.vertices[j]) for i, j, _ in self._all()]

    def weighted_edges(self):
        """All edges, as a list of (a, b, weight). The weight is 1 if you didn't give one."""
        return [(self.vertices[i], self.vertices[j], w) for i, j, w in self._all()]

    def count_edges(self, a=None, b=None):
        """How many edges there are, or only those from a to b."""
        if a is not None or b is not None:
            return len(self._all_weights(self._at(a), self._at(b)))
        more = sum(len(some) - (i != j) for (i, j), some in self._many.items() if self._directed or i <= j)
        return sum(map(_count, self._rows)) // (1 if self._directed else 2) + more

    def loops(self):
        """The vertices with an edge to themselves, as a set."""
        return self._named(self._loops())

    def is_simple(self):
        """Does it have no loops, and at most one edge from any vertex to another?"""
        return not self._many

    def simple(self):
        """The graph without loops, and with only the edge of the smallest weight where there are several."""
        return self._of(self.vertices, list(self._rows), dict(self._weights), self)

    def has_edge(self, a, b):
        """Is there an edge from a to b?"""
        return bool(self._all_weights(self._at(a), self._at(b)))

    def weight(self, a, b):
        """The weight of the edge from a to b. If there are several, it is the smallest one."""
        return self.weights(a, b)[0]

    def weights(self, a, b):
        """The weights of all edges from a to b, as a list with the smallest first."""
        some = self._all_weights(self._at(a), self._at(b))
        if not some:
            raise ValueError(f"there is no edge from {a!r} to {b!r}")
        return list(some)

    def total_weight(self):
        """The weights of all edges together."""
        return sum(w for _, _, w in self.weighted_edges())

    # ----- distances -----

    def _from(self, i):
        far, before = _shortest(self._rows, self._weight, i) if self._weights else _steps(self._rows, i)
        if any(j == k and some[0] < 0 and far[j] is not None for (j, k), some in self._many.items()):
            raise ValueError("a loop has a weight below 0, so going around it makes a path shorter and shorter")
        return far, before

    def distances(self, a):
        """How far it is from a to every vertex that can be reached, as a dict. The length of an edge is its
        weight."""
        far, _ = self._from(self._at(a))
        return {x: d for x, d in zip(self.vertices, far) if d is not None}

    def distance(self, a, b):
        """The length of the shortest path from a to b, or None if there is no path."""
        b = self._at(b)
        return self._from(self._at(a))[0][b]

    def shortest_path(self, a, b):
        """The vertices on a shortest path from a to b, or None if there is no path."""
        a, b = self._at(a), self._at(b)
        far, before = self._from(a)
        return None if far[b] is None else self._names(_way(before, a, b))

    def path_length(self, path):
        """The weights of the edges along a path, given by its vertices. Where there are several edges, it takes
        the shortest."""
        path = list(path)
        return sum(self.weight(a, b) for a, b in zip(path, path[1:]))

    def eccentricity(self, a):
        """How far the furthest vertex is from a, or None if one can't be reached."""
        far, _ = self._from(self._at(a))
        return None if None in far else max(far)

    def diameter(self):
        """The largest distance, or None if some vertex can't be reached from another one."""
        all_of_them = [self.eccentricity(x) for x in self.vertices]
        return None if None in all_of_them or not all_of_them else max(all_of_them)

    # ----- walks -----

    def count_walks(self, a, b, length):
        """How many ways lead from a to b in this many steps. They can use an edge more than once. Without
        directions, a loop can be used both ways around, so it counts as two ways."""
        if _whole(length, "length") < 0:
            raise ValueError("the length can't be below 0")
        a, b = self._at(a), self._at(b)
        ways = [int(i == a) for i in range(len(self.vertices))]
        for _ in range(length):
            now = [sum(ways[i] for i in _bits(into)) for into in self._into]
            for (i, j), some in self._many.items():
                now[j] += ways[i] * (len(some) - 1 if i != j else len(some) if self._directed else 2 * len(some))
            ways = now
        return ways[b]

    def shortest_cycle(self):
        """A cycle with as few edges as possible, with its first vertex again at the end, or None. A loop is a
        cycle with one edge, and without directions two edges between the same vertices are one with two."""
        return self._names(self._cycle())

    def _cycle(self):
        for i, j in self._many:
            if i == j:
                return [i, i]
        if self._many and not self._directed:
            i, j = min(self._many)
            return [i, j, i]
        return _shortest_cycle(self._rows, self._directed)

    def girth(self):
        """How many edges the shortest cycle has, or None if there is no cycle."""
        cycle = self._cycle()
        return None if cycle is None else len(cycle) - 1

    def euler_path(self):
        """A walk that uses every edge just once, or None if there is none. It ends where it starts if there
        is one like that."""
        return self._names(self._euler())

    def _euler(self):
        return _euler([{j: len(self._all_weights(i, j)) for j in _bits(row | ((i, i) in self._many) << i)}
                       for i, row in enumerate(self._rows)], self._directed)

    def is_eulerian(self):
        """Is there a walk that uses every edge just once and ends where it starts?"""
        walk = self._euler()
        return walk is not None and (not walk or walk[0] == walk[-1])

    def hamilton_cycle(self):
        """A cycle that visits every vertex just once, with its first vertex again at the end, or None if there
        is none."""
        cycle = self._tiny_cycle() or _hamilton(self._rows, self._into, self._directed)
        return None if cycle is None else self._names(cycle + cycle[:1])

    def _tiny_cycle(self):
        """The cycle through all vertices that only a loop or two edges between the same vertices make."""
        n = len(self.vertices)
        if n == 1 and self._many:
            return [0]
        return [0, 1] if n == 2 and not self._directed and (0, 1) in self._many else None

    def hamilton_path(self):
        """A path that visits every vertex just once, or None if there is none."""
        n = len(self.vertices)
        if n < 2:
            return list(self.vertices)
        # With one more vertex that is joined to all others, it is a cycle.
        rows, into = [[row | 1 << n for row in some] + [(1 << n) - 1] for some in (self._rows, self._into)]
        cycle = _hamilton(rows, into, self._directed)
        if cycle is None:
            return None
        k = cycle.index(n)
        return self._names(cycle[k + 1:] + cycle[:k])

    def shortest_tour(self):
        """The cycle that visits every vertex just once and has the smallest total weight, or None if there is
        no such cycle. This is the problem of the travelling salesman. It is for up to 16 vertices."""
        n = len(self.vertices)
        tour = self._tiny_cycle() or (_shortest_tour(self._rows, self._weight) if n > 2 or self._directed else None)
        return None if tour is None else self._names(tour + tour[:1])

    # ----- flows -----

    def max_flow(self, a, b):
        """The largest flow from a to b, where the weight of an edge is how much fits through it.

        It gives a MaxFlow with .value, .flow and .cut. flow is a dict that says how much goes from x to y for
        each edge (x, y) that is used, or in total if there are several from x to y. cut is a list of edges, and
        value is just what fits through them. No flow can be larger, because without those edges b can't be
        reached."""
        from .graphs import MaxFlow
        a, b = self._at(a), self._at(b)
        if a == b:
            raise ValueError("the flow must go from one vertex to another one")
        edges = {(i, j): self._total(i, j) for i, row in enumerate(self._rows) for j in _bits(row)}
        if any(w < 0 for _, _, w in self._all()):
            raise ValueError("a flow needs weights that aren't below 0")
        value, flow, side = _max_flow(edges, len(self.vertices), a, b)
        x = self.vertices
        return MaxFlow(value, {(x[i], x[j]): f for (i, j), f in flow.items()},
                       [(x[i], x[j]) for i, j in edges if i in side and j not in side for _ in self._all_weights(i, j)])

    # ----- matrices -----

    def _total(self, i, j):
        """The weights of all edges from i to j together."""
        some = self._many.get((i, j))
        return self._weight(i, j) if some is None else sum(some)

    def adjacency_matrix(self):
        """A Matrix with the weight of the edge from vertex i to vertex j in row i and column j, or 0 if there
        is no edge. The weights of several edges are added. Without directions, a loop counts twice, as it does
        for the degree. The vertices are in the order of .vertices."""
        from ..core.matrix import Matrix
        n = len(self.vertices)
        if not n:
            raise ValueError("a graph without vertices has no matrix")
        return Matrix([[row.get(j, 0) for j in range(n)] for row in self._sparse()])

    def _sparse(self):
        rows = [{j: self._total(i, j) for j in _bits(row)} for i, row in enumerate(self._rows)]
        for i in _bits(self._loops()):
            rows[i][i] = self._total(i, i) * (1 if self._directed else 2)
        return rows

    def characteristic_polynomial(self):
        """The characteristic polynomial of the adjacency matrix, as an exact Polynomial."""
        return _characteristic(self._sparse())

    def spectrum(self):
        """The eigenvalues of the adjacency matrix, as a list."""
        return _roots(self.characteristic_polynomial())

    # ----- new ones and others -----

    def subgraph(self, vertices):
        """Only these vertices, with all edges between them."""
        places = [self._at(x) for x in _items(vertices)]
        number = {i: k for k, i in enumerate(places)}
        mask = sum(1 << i for i in places)
        rows = [sum(1 << number[j] for j in _bits(self._rows[i] & mask)) for i in places]
        weights, many = [{(number[i], number[j]): w for (i, j), w in some.items() if i in number and j in number}
                         for some in (self._weights, self._many)]
        return self._of([self.vertices[i] for i in places], rows, weights, self, many=many)

    def remove(self, *vertices):
        """The graph without these vertices and their edges."""
        gone = {self._at(x) for x in vertices}
        return self.subgraph([x for i, x in enumerate(self.vertices) if i not in gone])

    def remove_edges(self, *edges):
        """The graph without these edges. All vertices stay. If there are several edges between two vertices,
        each (a, b) takes away the one with the smallest weight, and (a, b, weight) one with that weight."""
        left = {}
        for i, j, w in self._all():
            left.setdefault((i, j), []).append(w)
        for a, b, *weight in edges:
            i, j = self._at(a), self._at(b)
            some = left.get((i, j) if self._directed or i <= j else (j, i))
            if not some or weight and weight[0] not in some:
                raise ValueError(f"there is no edge {(a, b, *weight)!r} to take away")
            some.remove(weight[0] if weight else some[0])
        new = self._of(self.vertices, [0] * len(self.vertices), None, self)
        for (i, j), some in left.items():
            for w in some:
                new._add(i, j, w)
        return new

    def add_edges(self, *edges):
        """The graph with these edges as well, each (a, b) or (a, b, weight). New vertices are added too. If a
        and b are joined already, there is one more edge between them."""
        vertices = _items(list(self.vertices) + [x for edge in edges for x in tuple(edge)[:2]])
        new = type(self)(self.weighted_edges() + [tuple(edge) for edge in edges], on=vertices)
        if len(vertices) == len(self.vertices):
            new._source = self._source or self
        return new

    def _only(self, edges, vertices=None):
        """Some of the edges, given as numbers of vertices."""
        n = len(self.vertices)
        new = self._of(self.vertices, [0] * n, None, self)
        for i, j in edges:
            new._put(i, j, self._weight(i, j))
        return new if vertices is None else new.subgraph([self.vertices[i] for i in vertices])

    def rename(self, names):
        """The same graph with other names, from a dict or a function."""
        f = names if callable(names) else lambda x: names.get(x, x)
        vertices = _items(f(x) for x in self.vertices)
        if len(vertices) < len(self.vertices):
            raise ValueError("two vertices would get the same name")
        new = self._of(vertices, list(self._rows), dict(self._weights), many=dict(self._many))
        if self._given or self._source:
            place = self._positions(2) if (self._source or self)._given else None
            new._given = None if place is None else dict(zip(vertices, place))
        return new

    def disjoint_union(self, other):
        """Both graphs next to each other. Their vertices become (0, x) and (1, x)."""
        self._same_kind(other)
        n = len(self.vertices)
        weights, many = dict(self._weights), dict(self._many)
        weights.update({(i + n, j + n): w for (i, j), w in other._weights.items()})
        many.update({(i + n, j + n): some for (i, j), some in other._many.items()})
        return self._of([(0, x) for x in self.vertices] + [(1, x) for x in other.vertices],
                        self._rows + [row << n for row in other._rows], weights, many=many)

    def product(self, other):
        """The Cartesian product: the vertices are the pairs (a, b), and an edge changes just one of the two."""
        self._same_kind(other)
        n = len(other.vertices)
        new = self._of([(a, b) for a in self.vertices for b in other.vertices], [0] * (len(self.vertices) * n))
        for i, j, w in self._all():
            for k in range(n):
                new._add(i * n + k, j * n + k, w)
        for i, j, w in other._all():
            for k in range(len(self.vertices)):
                new._add(k * n + i, k * n + j, w)
        return new

    def _same_kind(self, other):
        if not isinstance(other, type(self)):
            raise TypeError(f"the other one must be a {type(self).__name__} too")

    def isomorphism(self, other):
        """A dict that takes the vertices of this graph to those of the other one and keeps the edges and their
        weights, or None if there is none."""
        self._same_kind(other)
        n = len(self.vertices)
        if n != len(other.vertices) or self.count_edges() != other.count_edges():
            return None
        to = _match([_marked(self), _marked(other)], [[0] * n, [0] * n])
        return None if to is None else {x: other.vertices[j] for x, j in zip(self.vertices, to)}

    def is_isomorphic(self, other):
        """Do the two differ only in the names of their vertices?"""
        return self.isomorphism(other) is not None

    def automorphism_group(self):
        """The symmetries of the graph, as a PermutationGroup. Its points are 1, 2, 3, ... for the first, second
        and third of .vertices, and so on."""
        from ..abstract_algebra.permutation_groups import PermutationGroup
        from ..abstract_algebra.permutations import Permutation
        return PermutationGroup(*[Permutation([j + 1 for j in to]) for to in _symmetries(_marked(self))])

    def relation(self):
        """The Relation of all pairs (a, b) with an edge from a to b."""
        return Relation._of(self.vertices, self.vertices, [row | ((i, i) in self._many) << i for i, row in enumerate(self._rows)])

    # ----- in a picture -----

    def _positions(self, dimensions):
        """A place for each vertex. Parts of a graph have their vertices where the whole graph has them."""
        whole = self._source or self
        if whole._given and len(next(iter(whole._given.values()))) == dimensions:
            place = whole._given
        else:
            if dimensions not in whole._found:
                both = [a | b for a, b in zip(whole._rows, whole._into)]
                whole._found[dimensions] = {x: tuple(round(c, 6) for c in p)      # a saved plot has all digits
                                            for x, p in zip(whole.vertices, _layout(both, dimensions))}
            place = whole._found[dimensions]
        return [place[x] for x in self.vertices]

    # ----- as a set of vertices -----

    def __len__(self):
        return len(self.vertices)

    def __iter__(self):
        return iter(self.vertices)

    def __contains__(self, x):
        return x in self._place

    def _content(self):
        edges = self.weighted_edges()
        count = Counter(edges if self._directed else [(frozenset(e[:2]), e[2]) for e in edges])
        return frozenset(self.vertices), frozenset(count.items())

    def __eq__(self, other):
        return self._content() == other._content() if type(other) is type(self) else NotImplemented

    def __hash__(self):
        return hash(self._content())

    def _shown(self):
        return self.weighted_edges() if self._is_weighted() else self.edges()

    def _is_weighted(self):
        return bool(self._weights) or any(w != 1 for some in self._many.values() for w in some)

    def __repr__(self):
        edges = self._shown()
        in_pairs = tuple(dict.fromkeys(x for edge in edges for x in edge[:2]))
        return f"{type(self).__name__}({edges}" + (")" if in_pairs == self.vertices else f", on={list(self.vertices)})")

    def _made_by(self):        # for saving plots
        whole = self._source or self
        d = 3 if 3 in whole._found and 2 not in whole._found else 2
        d = len(next(iter(whole._given.values()))) if whole._given else d
        places = dict(zip(self.vertices, self._positions(d)))
        return type(self).__name__, (self._shown(), list(self.vertices), places)

    def __reduce__(self):      # for pickle and copy
        whole = self._source or self
        given = {x: whole._given[x] for x in self.vertices} if whole._given else None
        return type(self), (self.weighted_edges(), self.vertices, given)
