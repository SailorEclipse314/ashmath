"""Graphs with and without directions, and their drawings.

Run it with: python tests/test_graph_theory.py
"""

import copy
import itertools
import pickle
import random

from checks import close, raises, run

from ashmath import (DirectedGraph, eigenvalues, FiniteMetricSpace, Graph, golden_ratio, Matrix, Num, Poset, Relation,
                     sqrt)
from ashmath.graph_theory.layouts import _cross, _drawn_edges, _layout


def small(rng, kind, most=6, weights=None):
    """A random graph with names that differ from the places."""
    n = rng.randint(1, most)
    names, p = rng.sample("abcdefgh", n), rng.choice((.2, .4, .6, .9))
    pairs = itertools.permutations(names, 2) if kind is DirectedGraph else itertools.combinations(names, 2)
    return kind([e + ((rng.choice(weights),) if weights else ()) for e in pairs if rng.random() < p], on=names)


def parts(G, edges):
    """How many parts the vertices of G are in with these edges."""
    group = {x: {x} for x in G}
    for a, b in edges:
        if group[a] is not group[b]:
            group[a] |= group[b]
            for x in group[b]:
                group[x] = group[a]
    return len({id(g) for g in group.values()})


def sets(items):
    items = list(items)
    return [set(s) for k in range(len(items) + 1) for s in itertools.combinations(items, k)]


def is_path(G, path):
    return all(G.has_edge(a, b) for a, b in zip(path, path[1:]))


def test_basics():
    G = Graph([("a", "b"), ("b", "c", 2.5)], on="abcd")
    assert len(G) == 4 and "d" in G and G.vertices == tuple("abcd") and G.count_edges() == 2
    assert G.neighbors("b") == {"a", "c"} and G.degrees() == {"a": 1, "b": 2, "c": 1, "d": 0}
    assert G.weight("c", "b") == Num("2.5") and G.weight("a", "b") == 1 and G.total_weight() == 3.5
    assert G == Graph([("c", "b", 2.5), ("b", "a")], on="dcba") != Graph([("a", "b"), ("b", "c")], on="abcd")
    assert G.add_edges(("d", "e")).edges() == [("a", "b"), ("b", "c"), ("d", "e")]
    assert G.remove("b") == Graph.where("acd", lambda a, b: False) and G.remove_edges(("c", "b")).edges() == [("a", "b")]
    assert G.rename({"a": 1}).edges() == [(1, "b"), ("b", "c")] and G.contract("a", "b").weighted_edges() == [("a", "c", 2.5)]
    assert Graph(Relation([(1, 2), (2, 1)])).edges() == [(1, 2)]
    D = DirectedGraph([(1, 2, 3), (2, 1, 4), (2, 3)])
    assert D.successors(2) == {1, 3} and D.predecessors(1) == {2} and D.weight(2, 1) == 4 and D.in_degree(3) == 1
    assert D.reverse().weighted_edges() == [(1, 2, 4), (2, 1, 3), (3, 2, 1)] and D.reverse().reverse() == D
    assert D.remove_edges((1, 2)).weighted_edges() == [(2, 1, 4), (2, 3, 1)] and D.sinks() == [3] and not D.sources()
    assert G.directed().undirected() == G and D != G
    rng = random.Random(1)
    for kind in (Graph, DirectedGraph):
        for _ in range(30):
            G = small(rng, kind, weights=rng.choice((None, [1, 2, Num(1) / 3])))
            assert G == pickle.loads(pickle.dumps(G)) == copy.copy(G)
            G = small(rng, kind, weights=rng.choice((None, [1, 2, Num("0.5")])))       # Python reads 0.5 back exactly, but not 1/3
            assert eval(repr(G)) == G == pickle.loads(pickle.dumps(G)) == copy.copy(G) and eval(repr(G)).vertices == G.vertices
            assert hash(eval(repr(G))) == hash(G) and kind.from_matrix(G.adjacency_matrix(), G.vertices) == G
            assert set(G.relation()) == {(a, b) for a in G for b in G if G.has_edge(a, b)}


def test_errors():
    raises(ValueError, Graph, [(1, 2)], on=[1])
    raises(ValueError, Graph, [(1, 2, 3, 4)])
    raises(ValueError, Graph, [(1, 2, "x")])
    raises(ValueError, Graph, [(1, 2)], places={1: (0, 0)})
    raises(ValueError, Graph.path(3).distance, 1, 9)
    raises(ValueError, Graph.path(3).weight, 1, 3)
    raises(ValueError, Graph([(1, 2, -1)]).distance, 1, 2)
    raises(ValueError, DirectedGraph([(1, 2, 1), (2, 3, -3), (3, 1, 1)]).distance, 1, 2)
    raises(ValueError, DirectedGraph([(1, 2), (2, 1)]).topological_order)
    raises(ValueError, DirectedGraph([(1, 2), (2, 1)]).poset)
    raises(ValueError, Graph.from_degrees, [3, 1, 1])
    raises(ValueError, Graph.from_matrix, [[0, 1], [0, 0]])
    raises(ValueError, Graph.complete(5).faces)
    raises(ValueError, Graph.complete(17).shortest_tour)
    raises(ValueError, Graph.cycle(4).prufer_code)
    raises(ValueError, Graph.cycle, 2)
    raises(TypeError, Graph.complete, 2.5)
    raises(TypeError, Graph.path(2).product, DirectedGraph([(1, 2)]))


def test_random_paths():
    """Distances, tours and connected parts against all paths and orders."""
    rng = random.Random(2)
    for kind in (Graph, DirectedGraph):
        for _ in range(60):
            G = small(rng, kind, 5, rng.choice((None, [1, 2, 5, Num("0.5")])))
            directed = kind is DirectedGraph
            paths = [p for k in range(1, len(G) + 1) for p in itertools.permutations(G, k) if is_path(G, p)]
            for a, b in itertools.product(G, G):
                right = min((G.path_length(p) for p in paths if p[0] == a and p[-1] == b), default=None)
                assert G.distance(a, b) == right == G.distances(a).get(b)
                way = G.shortest_path(a, b)
                assert way is None if right is None else (way[0], way[-1], G.path_length(way)) == (a, b, right)
                assert G.count_walks(a, b, 2) == sum(G.has_edge(a, c) and G.has_edge(c, b) for c in G)
            whole = [p for p in paths if len(p) == len(G)]
            path = G.hamilton_path()
            assert path is None if not whole else tuple(path) in whole
            cycles = [p + p[:1] for p in paths if len(p) > (1 if directed else 2) and G.has_edge(p[-1], p[0])]
            assert G.girth() == min((len(c) - 1 for c in cycles), default=None)
            assert G.girth() is None or tuple(G.shortest_cycle()) in cycles
            tours = [c for c in cycles if len(c) == len(G) + 1]
            assert G.hamilton_cycle() is None if not tours else tuple(G.hamilton_cycle()) in tours
            tour = G.shortest_tour()
            assert tour is None if not tours else tuple(tour) in tours and G.path_length(tour) == min(map(G.path_length, tours))
            m, walk = G.count_edges(), G.euler_path()
            if m <= 7:
                rows = [list(o) for o in itertools.permutations(G.edges())] if m <= 5 else []
                found = m == 0
                closed = m == 0
                for order in rows:
                    for turned in [order] if directed else (
                            [e[::-1] if t else e for e, t in zip(order, turns)] for turns in itertools.product((0, 1), repeat=m)):
                        if m and all(e[1] == f[0] for e, f in zip(turned, turned[1:])):
                            found, closed = True, closed or turned[0][0] == turned[-1][1]
                if rows:
                    assert (walk is not None) == found and G.is_eulerian() == closed
            if walk is not None:
                assert is_path(G, walk) and len(walk) == m + 1
                assert len({frozenset(e) if not directed else e for e in zip(walk, walk[1:])}) == m


def test_random_parts():
    """Blocks, trees, matchings, cliques and colors against the definitions."""
    rng = random.Random(3)
    for _ in range(150):
        G = small(rng, Graph, weights=rng.choice((None, [1, 2, 3])))
        X, E, k = set(G), G.edges(), parts(G, G.edges())
        assert len(G.components()) == k and G.is_connected() == (k == 1)
        assert set(G.bridges()) == {e for e in E if parts(G, set(E) - {e}) > k}
        assert G.cut_vertices() == {x for x in G if len(G) > 1 and len(G.remove(x).components()) > k - (not G.degree(x))}
        assert G.is_forest() == (G.girth() is None)
        cuts = [s for s in sets(X) if len(s) < len(X) and (len(X - s) == 1 or not G.remove(*s).is_connected())]
        assert G.vertex_connectivity() == min(map(len, cuts))
        assert G.edge_connectivity() == (0 if len(G) == 1 else min(
            sum((a in s) != (b in s) for a, b in E) for s in sets(X) if 0 < len(s) < len(X)))
        if len(E) <= 9:
            some = [s for s in itertools.combinations(E, len(G) - k) if parts(G, s) == k]
            tree = G.minimum_spanning_tree()
            assert parts(G, tree.edges()) == k and tree.is_forest()
            assert tree.total_weight() == min(sum(G.weight(*e) for e in s) for s in some)
            assert G.count_spanning_trees() == (len(some) if k == 1 else 0)
        cliques = [s for s in sets(X) if s and all(G.has_edge(a, b) for a, b in itertools.combinations(s, 2))]
        assert G.largest_clique() in cliques and G.clique_number() == max(map(len, cliques))
        found = list(G.cliques())
        assert len(found) == len(set(map(frozenset, found)))
        assert set(map(frozenset, found)) == {frozenset(s) for s in cliques if not any(s < t for t in cliques)}
        free = [s for s in sets(X) if not any(set(e) <= s for e in E)]
        assert G.largest_independent_set() in free and G.independence_number() == max(map(len, free))
        cover = G.smallest_vertex_cover()
        assert all(cover & set(e) for e in E) and len(cover) == len(G) - G.independence_number()
        match = G.maximum_matching()
        size = max(m for m in range(len(G) // 2 + 1) if any(len(set(sum(s, ()))) == 2 * m for s in itertools.combinations(E, m)))
        assert len(match) == size and len(set(sum(match, ()))) == 2 * size and set(match) <= set(E)
        assert G.has_perfect_matching() == (2 * size == len(G))
        p, c = G.chromatic_polynomial(), G.chromatic_number()
        for q in range(4):
            assert p(q) == sum(all(f[i] != f[j] for i, j in G._pairs()) for f in itertools.product(range(q), repeat=len(G)))
        assert p(c) > 0 and (c == 0 or p(c - 1) == 0) and G.is_bipartite() == (c <= 2) and G.coloring(c - 1) is None
        for color in (G.coloring(), G.coloring(c + 1)):
            assert all(color[a] != color[b] for a, b in E)
        if G.is_bipartite():
            left, right = G.sides()
            assert left | right == X and not left & right and all((a in left) != (b in left) for a, b in E)
        paint, d = G.edge_coloring(), max(G.degrees().values())
        assert all(paint[e] != paint[f] for e, f in itertools.combinations(E, 2) if set(e) & set(f)) and set(paint) == set(E)
        lines = G.line_graph().chromatic_number() if E else 0
        assert G.chromatic_index() == lines == len(set(paint.values())) and lines in (d, d + 1)


def test_random_directed():
    rng = random.Random(4)
    for _ in range(150):
        G = small(rng, DirectedGraph, weights=rng.choice((None, [1, 2, 3])))
        to = {a: set(G.distances(a)) for a in G}
        strong = {frozenset(b for b in G if b in to[a] and a in to[b]) for a in G}
        assert set(map(frozenset, G.strong_components())) == strong and G.is_strongly_connected() == (len(strong) == 1)
        assert G.condensation().is_acyclic() and len(G.condensation()) == len(strong)
        assert set(G.transitive_closure().edges()) == {(a, b) for a in G for b in to[a] if a != b}
        assert G.is_acyclic() == (len(strong) == len(G)) == (G.girth() is None)
        if G.is_acyclic():
            order = G.topological_order()
            assert sorted(order) == sorted(G) and all(order.index(a) < order.index(b) for a, b in G.edges())
            paths = [p for k in range(1, len(G) + 1) for p in itertools.permutations(G, k) if is_path(G, p)]
            assert G.path_length(G.longest_path()) == max(map(G.path_length, paths))
            assert all(G.poset().is_below(a, b) == (b in to[a]) for a in G for b in G)
        rank = G.page_rank()
        close(sum(rank.values()), 1)
        for x in G:
            stuck = sum(rank[a] for a in G if not G.out_degree(a))
            close(rank[x], (Num("0.15") + Num("0.85") * stuck) / len(G)
                  + Num("0.85") * sum(rank[a] / G.out_degree(a) for a in G.predecessors(x)))


def test_flows():
    """The largest flow is the smallest cut."""
    rng = random.Random(5)
    for kind in (Graph, DirectedGraph):
        for _ in range(100):
            G = small(rng, kind, weights=[0, 1, 2, 3, Num(1) / 3])
            if len(G) < 2:
                continue
            a, b = rng.sample(G.vertices, 2)
            value, flow, cut = G.max_flow(a, b)
            pairs = [(x, y) for x in G for y in G if G.has_edge(x, y)]
            close(value, min(sum(G.weight(x, y) for x, y in pairs if x in s | {a} and y not in s | {a}) for s in sets(set(G) - {a, b})))
            close(value, sum(G.weight(x, y) for x, y in cut))
            for x in G:
                close(sum(f for e, f in flow.items() if e[0] == x) - sum(f for e, f in flow.items() if e[1] == x),
                      value if x == a else -value if x == b else 0)
            assert all(0 < f <= G.weight(*e) for e, f in flow.items())


def is_minor_free(G):
    """Neither K5 nor K3,3 comes out of it by taking away and contracting edges (Wagner's theorem)."""
    todo, seen = [G], set()
    while todo:
        H = todo.pop()
        rows = frozenset(map(frozenset, H.edges()))
        if rows in seen or H.count_edges() < 9:
            continue
        seen.add(rows)
        if H.clique_number() > 4 or any(
                all(H.has_edge(a, b) for a in s for b in set(t) - set(s))
                for t in itertools.combinations(H, 6) for s in itertools.combinations(t, 3)):
            return False
        todo += [H.contract(a, b).simple() for a, b in H.edges()]
    return True


def test_planar():
    """All graphs with 6 vertices, and some with 7. Drawings have no crossings, and Euler's formula holds."""
    rng = random.Random(6)
    some = Graph.all(6) + rng.sample([G for G in Graph.all(7) if G.count_edges() < 16], 60)
    counts = [sum(G.is_planar() for G in Graph.all(n)) for n in range(1, 7)]
    assert counts == [1, 2, 4, 11, 33, 142]
    for G in some:
        planar = G.is_planar()
        assert planar == is_minor_free(G)
        if not planar:
            K = G.kuratowski_subgraph()
            assert set(K.edges()) <= set(G.edges())
            ends = sorted(d for d in K.degrees().values() if d != 2)
            assert ends in ([4] * 5, [3] * 6) and G.embedding() is None
            assert all(K.remove_edges(e).is_planar() for e in K.edges())
            continue
        assert G.kuratowski_subgraph() is None
        around = G.embedding()
        assert all(sorted(around[x]) == sorted(G.neighbors(x)) for x in G)
        if G.is_connected():
            faces = G.faces()
            assert len(G) - G.count_edges() + len(faces) == 2
            sides = [e for f in faces if len(f) > 1 for e in zip(f, f[1:] + f[:1])]
            assert len(set(sides)) == len(sides) == 2 * G.count_edges()
    big = [Graph.solid(name) for name in ("tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron")]
    big += [Graph.grid(5, 6), Graph.random_tree(40, 1), Graph.wheel(9), Graph.random(30, 0.06, 2)]
    for G in some[::3] + big:
        if G.is_planar():
            places = _layout(G._rows, 2)
            assert len({(round(x, 6), round(y, 6)) for x, y in places}) == len(G)
            for (a, b), (c, d) in itertools.combinations(G._pairs(), 2):
                assert len({a, b, c, d}) < 4 or not _cross(places[a], places[b], places[c], places[d])
    for a, b in (("cube", "octahedron"), ("dodecahedron", "icosahedron"), ("tetrahedron", "tetrahedron")):
        assert Graph.solid(a).dual().is_isomorphic(Graph.solid(b)) and Graph.solid(b).dual().is_isomorphic(Graph.solid(a))


def test_same():
    """Isomorphisms and symmetries against all ways to match the vertices."""
    rng = random.Random(7)
    for kind in (Graph, DirectedGraph):
        for _ in range(80):
            G = small(rng, kind, 5, rng.choice((None, [1, 2])))
            names = dict(zip(G, rng.sample(range(9), len(G))))
            H = G.rename(names)
            f = G.isomorphism(H)
            assert f is not None and G.rename(f) == H
            count = sum(G.rename(dict(zip(G, order))) == G for order in itertools.permutations(G))
            S = G.automorphism_group()
            assert S.order() == count
            for s in S.generators:
                assert G.rename({x: G.vertices[s(i + 1) - 1] for i, x in enumerate(G)}) == G
            K = small(rng, kind, 5)
            right = len(K) == len(G) and any(G.rename(dict(zip(G, order))) == K for order in itertools.permutations(K))
            assert G.is_isomorphic(K) == right
    assert [len(Graph.all(n)) for n in range(7)] == [1, 1, 2, 4, 11, 34, 156] and len(Graph.all(6, connected=True)) == 112
    # Both are regular and strongly regular with the same numbers, but only one is the 4 by 4 rook's graph.
    rook = Graph.complete(4).product(Graph.complete(4))
    steps = {(0, 1), (0, 3), (1, 0), (3, 0), (1, 1), (3, 3)}
    shrikhande = Graph.where(itertools.product(range(4), repeat=2), lambda a, b: ((a[0] - b[0]) % 4, (a[1] - b[1]) % 4) in steps)
    assert not rook.is_isomorphic(shrikhande) and rook.spectrum() == shrikhande.spectrum()
    assert rook.automorphism_group().order() == 1152 and shrikhande.automorphism_group().order() == 192


def test_known():
    P = Graph.petersen()
    assert P.is_isomorphic(Graph.kneser(5, 2)) and P.is_isomorphic(Graph.complete(5).line_graph().complement())
    assert (P.diameter(), P.radius(), P.girth(), P.chromatic_number(), P.chromatic_index()) == (2, 2, 5, 3, 4)
    assert P.count_spanning_trees() == 2000 and P.automorphism_group().order() == 120 and P.vertex_connectivity() == 3
    assert P.hamilton_cycle() is None and P.hamilton_path() is not None and P.independence_number() == 4
    assert P.spectrum() == [-2] * 4 + [1] * 5 + [3] and P.chromatic_polynomial()(3) == 120
    orders = {"tetrahedron": (4, 6, 24), "cube": (8, 12, 48), "octahedron": (6, 12, 48), "dodecahedron": (20, 30, 120),
              "icosahedron": (12, 30, 120)}
    for name, (n, m, order) in orders.items():
        G = Graph.solid(name)
        assert (len(G), G.count_edges(), G.automorphism_group().order()) == (n, m, order) and G.is_regular()
        assert len(G.hamilton_cycle()) == n + 1
    for n in range(2, 9):
        K = Graph.complete(n)
        assert K.count_spanning_trees() == n ** (n - 2) and K.chromatic_number() == n and K.edge_connectivity() == n - 1
        assert K.chromatic_index() == (n - 1 if n % 2 == 0 else n if n > 2 else 1) and K.is_complete()
    assert Graph.hypercube(3).is_isomorphic(Graph.solid("cube")) and Graph.hypercube(4).automorphism_group().order() == 384
    assert Graph.hypercube(3).is_isomorphic(Graph.path(2).product(Graph.path(2)).product(Graph.path(2)))
    assert Graph.kneser(6, 2).chromatic_number() == 4                                     # Lovász: n - 2k + 2
    assert Graph.kneser(7, 3).chromatic_number() == 3
    water = Graph.complete_multipartite(3, 3)
    assert not water.is_planar() and water.is_bipartite() and water.automorphism_group().order() == 72
    assert Graph.wheel(6).chromatic_number() == 4 and Graph.star(5).join(Graph.empty(0)).is_tree()
    assert Graph.empty(1).join(Graph.cycle(5)).is_isomorphic(Graph.wheel(6))
    assert Graph.grid(5, 5).hamilton_cycle() is None and Graph.grid(5, 6).hamilton_cycle() is not None
    assert Graph.grid(4, 4).count_spanning_trees() == 100352 and Graph.complete(6).count_triangles() == 20
    x = Graph.path(4).distances(1)
    assert x == {1: 0, 2: 1, 3: 2, 4: 3} and Graph.path(5).center() == {3} and Graph.path(3).diameter() == 2
    konigsberg = Graph([("N", 1), (1, "K"), ("N", 2), (2, "K"), ("S", 3), (3, "K"), ("S", 4), (4, "K"), ("N", "E"), ("S", "E"), ("K", "E")])
    assert konigsberg.euler_path() is None                                                # the seven bridges
    # Odd cycles make matchings hard to find.
    flower = Graph([(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 6), (6, 4), (6, 7), (1, 8)])
    assert len(flower.maximum_matching()) == 4
    assert Graph.cycle(6).simplicial_complex().betti_numbers()[1] == 1
    assert isinstance(Graph.cycle(5).metric_space(), FiniteMetricSpace) and Graph.cycle(5).metric_space().diameter() == 2
    assert DirectedGraph(Poset.divisors(12).covers()).poset() == Poset.divisors(12)
    D = DirectedGraph([(1, 2, 4), (1, 3, 5), (3, 2, -3), (2, 4, 2)])
    assert D.shortest_path(1, 4) == [1, 3, 2, 4] and D.distance(1, 4) == 4 and D.distance(4, 1) is None


def test_ready_made():
    rng = random.Random(8)
    for _ in range(50):
        n = rng.randint(2, 9)
        code = [rng.randint(1, n) for _ in range(n - 2)]
        T = Graph.from_prufer_code(code)
        assert T.is_tree() and len(T) == n and T.prufer_code() == code
        G = Graph.random(n, 0.5, rng.random())
        degrees = list(G.degrees().values())
        assert list(Graph.from_degrees(degrees).degrees().values()) == degrees
    assert Graph.random(9, 0.5, 3) == Graph.random(9, 0.5, 3) and Graph.random_tree(30, 1).is_tree()
    assert Graph.random_tree(1).is_tree() and Graph.random(5, 1) == Graph.complete(5)
    for G in (Graph.empty(0), Graph([])):
        assert not G.is_connected() and G.chromatic_number() == 0 and G.is_planar() and G.coloring() == {}
        assert G.diameter() is None and not G.maximum_matching() and G.spectrum() == [] and G.automorphism_group().order() == 1
        assert G.euler_path() == [] and G.hamilton_cycle() is None and G.clique_number() == 0 and G.radius() is None
    one = Graph.empty(1)
    assert one.is_tree() and one.faces() == [[1]] and one.spectrum() == [0] and one.vertex_connectivity() == 0
    assert one.metric_space().diameter() == 0 and one.diameter() == 0 and one.count_spanning_trees() == 1


def test_spectra():
    close(Graph.cycle(5).spectrum(), [-golden_ratio()] * 2 + [1 / golden_ratio()] * 2 + [2], 48)
    close(Graph.path(3).spectrum(), [-sqrt(2), 0, sqrt(2)], 48)
    assert Graph.hypercube(4).laplacian_spectrum() == [0] + [2] * 4 + [4] * 6 + [6] * 4 + [8]
    rng = random.Random(9)
    for _ in range(12):
        G = small(rng, Graph, 5, rng.choice((None, [2, Num("0.5")])))
        close(G.spectrum(), eigenvalues(G.adjacency_matrix()), 40)
        close(G.laplacian_spectrum(), eigenvalues(G.laplacian_matrix()), 40)
        if len(G) > 1:
            product = Num(1)
            for v in Graph(G.edges(), on=G).laplacian_spectrum()[1:]:
                product *= v
            close(product, len(G) * G.count_spanning_trees(), 40)                         # Kirchhoff
    three = DirectedGraph([(1, 2), (2, 3), (3, 1)]).spectrum()
    assert three[0] == 1 and all(abs(v**3 - 1) < Num(10)**-45 for v in three)
    G = Graph.path(3)
    assert G.incidence_matrix() == Matrix([[1, 0], [1, 1], [0, 1]])


def several(rng, kind, most=4, weights=None):
    """A random graph that can have loops and several edges between two vertices."""
    names = "abcd"[:rng.randint(1, most)]
    edges = [(rng.choice(names), rng.choice(names)) for _ in range(rng.randint(0, 6))]
    return kind([e + ((rng.choice(weights),) if weights else ()) for e in edges], on=names)


def test_several_edges():
    """Loops and double edges, where every edge is told apart by its number."""
    rng = random.Random(10)
    for turn in range(500):
        directed, weights = turn % 2 == 1, rng.choice((None, [1, 2, Num("0.5")]))
        G = several(rng, DirectedGraph if directed else Graph, weights=weights)
        X, E, W = G.vertices, G.edges(), G.weighted_edges()
        steps = [(k, a, b, w) for k, (a, b, w) in enumerate(W)]
        if not directed:
            steps += [(k, b, a, w) for k, a, b, w in steps]             # also a loop, the other way around
        assert len(E) == G.count_edges() == sum(G.count_edges(a, b) for a in X for b in X if directed or a <= b)
        assert G.loops() == {a for a, b in E if a == b} and G.is_simple() == (
            len({frozenset(e) if not directed else e for e in E}) == len(E) and not G.loops())
        assert eval(repr(G)) == G == pickle.loads(pickle.dumps(G)) and hash(eval(repr(G))) == hash(G)
        assert G.simple().is_simple() and set(G.simple().edges()) == {e for e in E if e[0] != e[1]}
        M = G.adjacency_matrix()
        assert all(M[i, j] == sum(w for _, x, y, w in steps if (x, y) == (a, b)) for i, a in enumerate(X) for j, b in enumerate(X))
        if weights is None:
            assert type(G).from_matrix(M, X, several=True) == G
            power = M * M * M
            assert all(power[i, j] == G.count_walks(a, b, 3) for i, a in enumerate(X) for j, b in enumerate(X))
        # Euler paths, trying all orders of the edges
        whole = []
        todo = [((), a, a) for a in X]
        while todo:
            used, start, now = todo.pop()
            if len(used) == len(E):
                whole.append((start, now))
            todo += [(used + (k,), start, b) for k, a, b, _ in steps if a == now and k not in used]
        walk = G.euler_path()
        assert (walk is None) == (not whole) and G.is_eulerian() == any(a == b for a, b in whole)
        if walk:
            left = sorted(E)
            for a, b in zip(walk, walk[1:]):
                left.remove((a, b) if directed or (a, b) in left else (b, a))
            assert not left
        # cycles, as lists of edges that start and end at one vertex and visit nothing twice
        cycles, todo = [], [((), a, (a,)) for a in X]
        while todo:
            used, now, seen = todo.pop()
            for k, a, b, w in steps:
                if a == now and k not in used:
                    if b == seen[0]:
                        cycles.append((len(used) + 1, sum(W[m][2] for m in used) + w))
                    elif b not in seen:
                        todo.append((used + (k,), b, seen + (b,)))
        assert G.girth() == min((n for n, _ in cycles), default=None)
        tours = [w for n, w in cycles if n == len(X)]
        assert (G.hamilton_cycle() is None) == (G.shortest_tour() is None) == (not tours)
        if tours and len(X) > 2:
            assert G.path_length(G.shortest_tour()) == min(tours)
        if len(X) > 1:
            a, b = rng.sample(X, 2)
            value, _, cut = G.max_flow(a, b)
            assert value == min(sum(w for _, x, y, w in steps if x in s | {a} and y not in s | {a}) for s in sets(set(X) - {a, b}))
            rest = list(E)
            for x, y in cut:
                rest.remove((x, y) if directed or (x, y) in rest else (y, x))
            assert type(G)(rest, on=X).distance(a, b) is None
        if E:
            some = rng.choice(W)
            H = G.remove_edges(some)
            assert H.count_edges() == len(E) - 1 and H.add_edges(some) == G
        names = dict(zip(X, rng.sample(range(9), len(X))))
        assert G.rename(G.isomorphism(G.rename(names))) == G.rename(names)
        same = sum(G.rename(dict(zip(X, order))) == G for order in itertools.permutations(X))
        assert G.automorphism_group().order() == same
        if directed:
            assert G.reverse().reverse() == G and G.is_acyclic() == (not cycles)
            assert all(G.out_degree(x) == sum(a == x for a, _ in E) and G.in_degree(x) == sum(b == x for _, b in E) for x in X)
            assert G.sinks() == [x for x in X if not G.out_degree(x)] and G.sources() == [x for x in X if not G.in_degree(x)]
            close(sum(G.page_rank().values()), 1)
        else:
            check_undirected(rng, G)


def check_undirected(rng, G):
    X, E = G.vertices, G.edges()
    n, m = len(X), len(E)
    assert G.degrees() == {x: sum(e.count(x) for e in E) for x in X} and sum(G.degrees().values()) == 2 * m
    assert G.directed().undirected() == G and G.product(Graph.path(1)).count_edges() == m
    trees = [s for s in itertools.combinations(range(m), n - 1) if parts(G, [E[k] for k in s]) == 1]
    assert G.count_spanning_trees() == len(trees)
    if trees:
        assert G.minimum_spanning_tree().total_weight() == min(sum(G.weighted_edges()[k][2] for k in s) for s in trees)
    assert set(G.bridges()) == {e for k, e in enumerate(E) if parts(G, E[:k] + E[k + 1:]) > parts(G, E)}
    if n > 1:
        assert G.edge_connectivity() == min(sum((a in s) != (b in s) for a, b in E) for s in sets(X) if 0 < len(s) < n)
    links = [e for e in E if e[0] != e[1]]
    if links:                                                    # a tree has the edge or it doesn't
        a, b = rng.choice(links)
        assert G.count_spanning_trees() == G.remove_edges((a, b)).count_spanning_trees() + G.contract(a, b).count_spanning_trees()
    free = [s for s in sets(X) if not any(set(e) <= s for e in E)]
    assert G.largest_independent_set() in free and G.independence_number() == max(map(len, free))
    assert all(G.smallest_vertex_cover() & set(e) for e in E)
    if G.loops():
        assert G.coloring() is G.coloring(3) is G.chromatic_number() is G.edge_coloring() is G.chromatic_index() is None
        assert G.chromatic_polynomial()(5) == 0 and not G.is_bipartite() and G.sides() is None
    else:
        paint = [(set(e), c) for e, cs in G.edge_coloring().items() for c in (cs if isinstance(cs, tuple) else (cs,))]
        assert len(paint) == m and all(c != d for (e, c), (f, d) in itertools.combinations(paint, 2) if e & f)
        k = G.chromatic_index() - 1
        assert k < 0 or not any(all(f[i] != f[j] for i, j in itertools.combinations(range(m), 2) if set(E[i]) & set(E[j]))
                                for f in itertools.product(range(k), repeat=m))
    assert len(G.line_graph()) == m
    plain = Graph([(a, b) for a, b in E], on=X)                 # the Laplacian is the edges times themselves
    if m:
        B = plain.incidence_matrix()
        both = B * B.T
        assert all(both[i, i] == sum(e.count(x) ** 2 for e in E) for i, x in enumerate(X))
    around = G.embedding()
    assert all(len(around[x]) == G.degree(x) for x in X)
    if G.is_connected():
        faces, dual = G.faces(), G.dual()
        assert n - m + len(faces) == 2 and sum(map(len, faces)) == max(2 * m, 1)
        assert dual.count_edges() == m and dual.count_spanning_trees() == G.count_spanning_trees()
        assert sorted(dual.degrees().values()) == sorted(len(f) if m else 0 for f in faces)
        assert dual.dual().count_edges() == m and len(dual.dual()) == n
    shape = G.simplicial_complex()
    assert shape.betti_numbers()[0] == parts(G, E) and sum(shape.betti_numbers()[1:]) == m - n + parts(G, E)
    places = [tuple(p) for p in G._positions(2)]
    lines = [line for line, _ in _drawn_edges(G, places)]
    assert len(lines) == m and all({line[0], line[-1]} <= set(places) for line in lines)
    for one, two in itertools.combinations(lines, 2):
        for p, q in zip(one, one[1:]):
            for r, s in zip(two, two[1:]):
                assert {p, q} & {r, s} or not _cross(p, q, r, s), G


def test_several_known():
    bridges = Graph([("N", "K"), ("N", "K"), ("S", "K"), ("S", "K"), ("N", "E"), ("S", "E"), ("K", "E")])
    assert bridges.euler_path() is None and sorted(bridges.degrees().values()) == [3, 3, 3, 5]
    assert bridges.add_edges(("N", "S")).euler_path() is not None
    fat = Graph([(1, 2), (1, 2), (2, 3), (2, 3), (3, 1), (3, 1)])                     # Shannon's: 3/2 of the degree
    assert fat.chromatic_index() == 6 and fat.edge_connectivity() == 4 and fat.count_spanning_trees() == 12
    D = DirectedGraph([(1, 2, 3), (1, 2, 5), (2, 2, 1), (2, 3, 1)])
    assert D.weights(1, 2) == [3, 5] and D.weight(1, 2) == 3 and D.distance(1, 3) == 4 and D.count_walks(1, 3, 3) == 2
    assert D.remove_edges((1, 2, 5)).weights(1, 2) == [3] and D.relation() == Relation([(1, 2), (2, 2), (2, 3)])
    assert DirectedGraph([(1, 2, 3), (1, 2, 5), (2, 3)]).longest_path() == [1, 2, 3]
    assert Graph(Relation([(1, 2), (2, 1), (1, 1)])).edges() == [(1, 1), (1, 2)]
    assert Graph.where(range(3), lambda a, b: a == b, loops=True).loops() == {0, 1, 2}
    assert len(Graph.path(3).dual()) == 1 and Graph.path(3).dual().loops() == {1}
    assert Graph([(1, 1)]).laplacian_matrix() == Matrix([[0]]) and Graph([(1, 1)]).spectrum() == [2]
    raises(ValueError, DirectedGraph([(1, 1), (1, 2)]).topological_order)
    raises(ValueError, DirectedGraph([(1, 2), (2, 2, -1)]).distance, 1, 2)
    raises(ValueError, Graph([(1, 2)]).remove_edges, (1, 2), (1, 2))
    raises(ValueError, Graph([(1, 2, 3)]).remove_edges, (1, 2, 4))
    raises(ValueError, Graph.from_matrix, [[1]], several=True)


def test_places():
    """Parts of a graph look like the whole one, and places that are given stay."""
    G = Graph([(1, 2, 3), (2, 3), (3, 1), (3, 4)])
    whole = dict(zip(G, G._positions(2)))
    for part in (G.minimum_spanning_tree(), G.subgraph([4, 2]), G.remove(1), G.complement(), G.directed().reverse()):
        assert dict(zip(part, part._positions(2))) == {x: whole[x] for x in part}
    H = Graph([(1, 2)], places={1: (0, 0), 2: (3, 4)})
    assert H._positions(2) == [(0, 0), (3, 4)] == pickle.loads(pickle.dumps(H))._positions(2)
    assert H.rename({1: "a"})._positions(2) == [(0, 0), (3, 4)]
    assert len(H._positions(3)[0]) == 3 and len(_layout([0] * 5, 2)) == 5


if __name__ == "__main__":
    run(globals())
