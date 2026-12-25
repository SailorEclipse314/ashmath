"""Directed graphs, whose edges go one way."""

from collections import Counter

from ..logic.orders import Poset
from ..logic.relations import _bits
from .networks import _Network
from .walks import _count, _pieces, _strong_pieces

__all__ = ["DirectedGraph"]


class DirectedGraph(_Network):
    """A directed graph: vertices, and edges that go from one to another.

    Parameters
    ----------
    edges : iterable of tuples, or a Relation
        The edges (a, b) from a to b, or (a, b, weight). A vertex can be anything that can be in a set. The
        weight is 1 if you leave it out. An edge (a, a) is a loop, and an edge that you give twice is there
        twice.
    on : iterable, optional
        All vertices. It is only needed for those without edges, or to choose their order.
    places : dict, optional
        Where each vertex goes in a picture, as a point (x, y) or (x, y, z).

    Raises
    ------
    ValueError
        If an edge has a vertex that isn't in on, or a weight isn't a real number.

    See Also
    --------
    Graph : Edges without a direction.
    Poset : Partial orders.
    Plot.draw : Draws it, with an arrow on each edge.

    Notes
    -----
    There can be an edge from a to b and another one back. DirectedGraph.where(vertices, rule) and
    DirectedGraph.from_matrix(matrix) are other ways to make one, and so is directed() of a Graph.

    Weights can be below 0, as long as no cycle has a total below 0.

    Examples
    --------
    >>> D = DirectedGraph([("shirt", "tie"), ("tie", "jacket"), ("trousers", "shoes"), ("trousers", "jacket")])
    >>> D.topological_order()
    ['shirt', 'trousers', 'tie', 'shoes', 'jacket']
    >>> D.predecessors("jacket") == {"tie", "trousers"}
    True
    >>> pipes = DirectedGraph([("s", "a", 3), ("s", "b", 2), ("a", "b", 1), ("a", "t", 2), ("b", "t", 3)])
    >>> pipes.max_flow("s", "t").value
    5
    >>> DirectedGraph([(1, 2), (2, 3), (3, 1), (3, 4)]).strong_components()
    [{1, 2, 3}, {4}]
    """

    __slots__ = ()
    _directed = True

    # ----- vertices -----

    def successors(self, a):
        """All vertices that an edge from a leads to, as a set."""
        i = self._at(a)
        return self._named(self._rows[i] | self._loops() & 1 << i)

    def predecessors(self, a):
        """All vertices with an edge that leads to a, as a set."""
        i = self._at(a)
        return self._named(self._into[i] | self._loops() & 1 << i)

    def out_degree(self, a):
        """How many edges start at a."""
        i = self._at(a)
        return _count(self._rows[i]) + sum(len(some) - (j != i) for (k, j), some in self._many.items() if k == i)

    def in_degree(self, a):
        """How many edges end at a."""
        i = self._at(a)
        return _count(self._into[i]) + sum(len(some) - (j != i) for (j, k), some in self._many.items() if k == i)

    def sources(self):
        """The vertices that no edge leads to, as a list."""
        return [x for x in self.vertices if not self.predecessors(x)]

    def sinks(self):
        """The vertices that no edge starts from, as a list."""
        return [x for x in self.vertices if not self.successors(x)]

    # ----- in one piece -----

    def components(self):
        """The connected parts if the directions don't matter, as a list of sets of vertices."""
        return [self._named(p) for p in _pieces([a | b for a, b in zip(self._rows, self._into)])]

    def is_connected(self):
        """Is it in one piece if the directions don't matter?"""
        return len(self.components()) == 1

    def strong_components(self):
        """The largest parts where every vertex leads to every other one, as a list of sets."""
        return [self._named(p) for p in _strong_pieces(self._rows, self._into)]

    def is_strongly_connected(self):
        """Does a path lead from every vertex to every other one?"""
        return len(_strong_pieces(self._rows, self._into)) == 1

    def condensation(self):
        """Each of the strong_components as one vertex, a frozenset. What is left has no cycles.
        There is one edge from a part to another if any edge leads there."""
        parts = [frozenset(part) for part in self.strong_components()]
        part_of = {x: part for part in parts for x in part}
        return DirectedGraph([(part_of[a], part_of[b]) for a, b in self.edges() if part_of[a] != part_of[b]], on=parts).simple()

    # ----- without cycles -----

    def _order(self):
        """The vertices with none before one that leads to it, or fewer of them if there are cycles."""
        left = [_count(into) + ((i, i) in self._many) for i, into in enumerate(self._into)]
        todo = [i for i, k in enumerate(left) if not k]
        for i in todo:
            for j in _bits(self._rows[i]):
                left[j] -= 1
                if not left[j]:
                    todo.append(j)
        return todo

    def is_acyclic(self):
        """Does it have no cycles?"""
        return len(self._order()) == len(self)

    def topological_order(self):
        """All vertices in an order where every edge goes forward, as a list. It raises a ValueError if there
        is a cycle."""
        order = self._order()
        if len(order) < len(self):
            raise ValueError(f"there is a cycle: {self.shortest_cycle()}")
        return self._names(order)

    def longest_path(self):
        """The path with the largest total weight, as a list of vertices. If the edges are tasks and the weights
        how long they take, it is the critical path. Where there are several edges, it takes the longest. It
        raises a ValueError if there is a cycle."""
        self.topological_order()
        best, before = [0] * len(self), [None] * len(self)
        for i in self._order():
            for j in _bits(self._rows[i]):
                new = best[i] + self._all_weights(i, j)[-1]
                if new > best[j]:
                    best[j], before[j] = new, i
        if not best:
            return []
        path = [max(range(len(self)), key=lambda i: best[i])]
        while before[path[-1]] is not None:
            path.append(before[path[-1]])
        return self._names(path[::-1])

    # ----- how important each one is -----

    def page_rank(self, damping=0.85):
        """How often a walk visits each vertex, as a dict of numbers that add up to 1. Each step follows an edge
        from where it is, all equally likely, with the probability damping. Otherwise, or if there is no
        edge, it jumps to any vertex. The weights don't matter."""
        from ..core.matrix import Matrix, solve
        from ..core.num import Num
        from ..core.vector import Vector
        damping, n = Num(damping), len(self)
        if not 0 <= damping < 1:
            raise ValueError("damping must be from 0 to below 1")
        if not n:
            return {}
        rows = [[Num(int(i == j)) for j in range(n)] for i in range(n)]
        for j in range(n):
            goes = [i for i in range(n) for _ in self._all_weights(j, i)] or list(range(n))
            for i in goes:
                rows[i][j] -= damping / len(goes)
        found = solve(Matrix(rows), Vector([(1 - damping) / n] * n))
        return dict(zip(self.vertices, found))

    # ----- new ones and others -----

    def reverse(self):
        """Every edge the other way around."""
        weights, many = [{(j, i): w for (i, j), w in some.items()} for some in (self._weights, self._many)]
        return DirectedGraph._of(self.vertices, list(self._into), weights, self, many=many)

    def transitive_closure(self):
        """An edge from a to b wherever a path leads from a to another vertex b. All weights are 1."""
        rows = self.relation().transitive_closure()._rows
        return DirectedGraph._of(self.vertices, [row & ~(1 << i) for i, row in enumerate(rows)], None, self)

    def undirected(self):
        """The Graph with the same edges, but without their directions. An edge from a to b and one back with the
        same weight become one edge."""
        from .graphs import Graph
        new = Graph._of(self.vertices, [0] * len(self), None, self)
        for i in range(len(self)):
            for j in range(i, len(self)):
                there, back = Counter(self._all_weights(i, j)), Counter(self._all_weights(j, i))
                for w in (there | back).elements():
                    new._add(i, j, w)
        return new

    def poset(self):
        """The Poset where a is below b if a path leads from a to b. There must be no cycles."""
        self.topological_order()
        return Poset(self.edges(), on=self.vertices)
