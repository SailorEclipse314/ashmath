Graph theory
============

.. currentmodule:: ashmath

A graph has vertices, and edges that join two of them. Give a `Graph` its edges:

>>> G = Graph([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])
>>> G.vertices, G.count_edges(), G.degree("c")
(('a', 'b', 'c', 'd'), 4, 3)
>>> G.neighbors("a") == {"b", "c"}
True

A vertex can be anything that can be in a set. A graph never changes: add_edges, remove, remove_edges,
subgraph and contract give a new one.

Many graphs are ready-made, and you can make others from a rule:

>>> K = Graph.complete(5)
>>> P = Graph.petersen()
>>> houses = Graph.complete_multipartite(3, 3)
>>> knight = Graph.where(Graph.grid(5, 5), lambda a, b: {abs(a[0] - b[0]), abs(a[1] - b[1])} == {1, 2})
>>> [len(Graph.all(n)) for n in range(1, 7)]              # all graphs, up to their names
[1, 2, 4, 11, 34, 156]

Loops and double edges
----------------------

An edge from a vertex to itself is a loop, and an edge that you give twice is there twice. A loop counts twice for the
degree, because both of its ends are there:

>>> H = Graph([(1, 1), (1, 2), (1, 2), (2, 3)])
>>> H.count_edges(), H.count_edges(1, 2), H.degree(1), H.loops()
(4, 2, 4, {1})
>>> H.girth(), H.count_spanning_trees(), H.faces()
(1, 2, [[1, 2, 1], [1, 2, 3, 2], [1]])

With weights, distances and trees use the smallest one, and flows use all of them together:

>>> T = Graph([("A", "B", 3), ("A", "B", 5)])
>>> T.weights("A", "B"), T.distance("A", "B"), T.max_flow("A", "B").value
([3, 5], 3, 8)

The adjacency matrix adds them up, and ``Graph.from_matrix(M, several=True)`` reads its entries as numbers of edges.
A vertex with a loop is its own neighbor, so then there is no coloring, and the answer is None. simple() gives the graph
without loops and double edges, and is_simple() says if it has none.

Pictures
--------

.. code-block:: python

   p = Plot(axes=False, grid=False)
   p.draw(Graph.solid("dodecahedron"))
   p.show()

If the graph can be drawn without crossings, it is. In a plot with ``dimensions=3`` the vertices spread out in space,
without their names.
Parts of a graph stay where the whole graph has them, so you can draw a path or a tree on top in another color.
There are examples in the :doc:`gallery <../gallery>`. To choose the places yourself, use
``Graph(edges, places={"a": (0, 0), ...})``.

Paths and weights
-----------------

A third number in an edge is its weight. For distances it is a length:

>>> roads = Graph([("A", "B", 4), ("A", "C", 1), ("C", "B", 2), ("B", "D", 5)])
>>> roads.shortest_path("A", "D"), roads.distance("A", "D")
(['A', 'C', 'B', 'D'], 8)
>>> roads.minimum_spanning_tree().total_weight()          # the cheapest way to join all of them
8
>>> Graph.cycle(6).diameter(), Graph.cycle(6).girth()
(3, 6)

Where there is no path or no cycle, the answer is None.

Tours
-----

An Euler path uses every edge once, and a Hamilton path visits every vertex once. In the famous problem of the
bridges of Königsberg you can't do the first. A knight can do the second on a 5 by 5 board, but can't return to
its start:

>>> bridges = Graph([("N", "K"), ("N", "K"), ("S", "K"), ("S", "K"), ("N", "E"), ("S", "E"), ("K", "E")])
>>> print(bridges.euler_path())
None
>>> len(knight.hamilton_path()), knight.hamilton_cycle()
(25, None)

shortest_tour solves the problem of the travelling salesman for up to 16 vertices.

In one piece
------------

>>> G.is_connected(), G.cut_vertices(), G.bridges()       # what holds it together
(True, {'c'}, [('c', 'd')])
>>> P.vertex_connectivity()                               # so many must go before it falls apart
3
>>> K.count_spanning_trees()                              # Cayley: n**(n - 2)
125

Flows and matchings
-------------------

For max_flow a weight is how much fits through an edge. The cut proves that no more is possible, because its edges
are full and nothing gets around them:

>>> pipes = DirectedGraph([("s", "a", 3), ("s", "b", 2), ("a", "b", 1), ("a", "t", 2), ("b", "t", 3)])
>>> best = pipes.max_flow("s", "t")
>>> best.value, best.cut
(5, [('s', 'a'), ('s', 'b')])

A matching is a set of edges without a common vertex, such as people who work in pairs:

>>> len(P.maximum_matching()), P.has_perfect_matching()
(5, True)

Colors and cliques
------------------

Neighbors must have different colors. There are as few colors as possible:

>>> Graph.cycle(5).coloring()
{1: 1, 2: 2, 3: 1, 4: 2, 5: 3}
>>> P.chromatic_number(), P.chromatic_index()             # for the vertices, and for the edges
(3, 4)
>>> Graph.cycle(4).chromatic_polynomial()                 # how many colorings there are with x colors
x**4 - 4*x**3 + 6*x**2 - 3*x
>>> K.clique_number(), P.independence_number()
(5, 4)

No quick method is known for these, for Hamilton cycles and for the shortest tour. The answers are always exact, so
large graphs can take very long.

Planar graphs
-------------

Can three houses all be joined to water, gas and electricity without crossings? No, and every graph where it isn't
possible has this one or complete(5) inside:

>>> houses.is_planar(), len(houses.kuratowski_subgraph())
(False, 6)
>>> cube = Graph.solid("cube")
>>> len(cube) - cube.count_edges() + len(cube.faces())    # Euler's formula
2
>>> cube.dual().is_isomorphic(Graph.solid("octahedron"))
True

Symmetries
----------

>>> P.is_isomorphic(Graph.kneser(5, 2))                   # the same graph with other names
True
>>> cube.automorphism_group().order()
48

The symmetries are a `PermutationGroup`, with everything that groups can do.

Matrices and eigenvalues
------------------------

>>> Graph.path(3).adjacency_matrix()
Matrix([[0, 1, 0],
        [1, 0, 1],
        [0, 1, 0]])
>>> P.spectrum()
[Num('-2'), Num('-2'), Num('-2'), Num('-2'), Num('1'), Num('1'), Num('1'), Num('1'), Num('1'), Num('3')]
>>> G.count_walks("a", "d", 4)                         # ways with 4 steps
4

There are also laplacian_matrix, laplacian_spectrum, incidence_matrix and characteristic_polynomial.

Directions
----------

In a `DirectedGraph` an edge goes one way. If there are no cycles, topological_order puts everything after what it
depends on, and longest_path finds the tasks that decide how long all of it takes:

>>> tasks = DirectedGraph([("walls", "roof", 5), ("walls", "wires", 2), ("roof", "paint", 3), ("wires", "paint", 4)])
>>> tasks.topological_order(), tasks.longest_path()
(['walls', 'roof', 'wires', 'paint'], ['walls', 'roof', 'paint'])
>>> DirectedGraph([(1, 2), (2, 3), (3, 1), (3, 4)]).strong_components()
[{1, 2, 3}, {4}]
>>> links = DirectedGraph([("a", "b"), ("b", "c"), ("c", "b")])
>>> rank = links.page_rank()                              # how important each page is
>>> max(rank, key=rank.get)
'b'

Other forms
-----------

relation gives a `Relation`, and poset turns a directed graph without cycles into a `Poset`. For a Graph,
simplicial_complex gives its shape and metric_space its distances. Graphs with letters at the arrows that read words
are on the page :doc:`automata`.
