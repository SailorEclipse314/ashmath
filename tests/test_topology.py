"""Checks shapes, their homology, finite spaces and sets of real numbers against known
answers, and the quick methods against the definitions.

Run: python tests/test_topology.py [names of tests] [--python]
"""

import random
from itertools import combinations, permutations as orders, product

from checks import raises, run

from ashmath import *
from ashmath.topology.homology import _invariants

S = SimplicialComplex
CIRCLE = S(["ab", "bc", "ca"])


def texts(groups):
    return [str(g) for g in groups]


# complexes.py and homology.py

def test_shapes():
    K = S([[1, 2, 3], [3, 4]])
    assert K.f_vector() == [4, 4, 1] and K.dimension == 2
    assert K.points() == [1, 2, 3, 4] and K.simplices(1) == [(1, 2), (1, 3), (2, 3), (3, 4)]
    assert set(K.facets()) == {(1, 2, 3), (3, 4)} and len(K.simplices()) == 9
    assert [2, 1] in K and [4] in K and [1, 4] not in K and [9] not in K and [] not in K
    assert K == S([[4, 3], [3, 2, 1], [1, 2]]) and hash(K) == hash(S([[4, 3], [3, 2, 1]]))
    assert K != CIRCLE and S(K) == K
    assert str(K) == "<SimplicialComplex: 4 points, 4 edges, 1 triangle>"
    assert str(S.ball(4)).endswith("5 tetrahedra, 1 4-simplex>")
    assert K.link([3]) == S([[1, 2], [4]]) and K.star([1]) == S([[1, 2, 3]])
    assert K.skeleton(1) == S([[1, 2], [2, 3], [1, 3], [3, 4]]) and K.skeleton(0).dimension == 0
    assert S([["x", 1], [1, (2, 3)]]).f_vector() == [3, 2]          # corners of any kind
    raises(ValueError, S, [[1, 1, 2]])
    raises(ValueError, S, [[]])
    raises(ValueError, K.link, [1, 4])
    empty = S([])
    assert empty.dimension == -1 and empty.homology() == [] and empty.euler_characteristic() == 0
    assert not empty.is_connected() and empty.describe() == "empty"


def test_homology():
    known = [(S.sphere(), ["ZZ", "0", "ZZ"]), (S.torus(), ["ZZ", "ZZ**2", "ZZ"]),
             (S.klein_bottle(), ["ZZ", "ZZ x C2", "0"]), (S.projective_space(), ["ZZ", "C2", "0"]),
             (S.projective_space(3), ["ZZ", "C2", "0", "ZZ"]), (S.projective_space(1), ["ZZ", "ZZ"]),
             (S.mobius_strip(), ["ZZ", "ZZ", "0"]), (S.annulus(), ["ZZ", "ZZ", "0"]),
             (S.ball(3), ["ZZ", "0", "0", "0"]), (S.sphere(0), ["ZZ**2"]), (S.sphere(4), ["ZZ", "0", "0", "0", "ZZ"]),
             (S.surface(3), ["ZZ", "ZZ**6", "ZZ"]), (S.surface(3, False), ["ZZ", "ZZ**2 x C2", "0"]),
             # Kunneth: the product of two projective planes
             (S.projective_space().product(S.projective_space()), ["ZZ", "C2 x C2", "C2", "C2", "0"])]
    for K, groups in known:
        assert texts(K.homology()) == groups, K
        assert K.betti_numbers() == [g.rank for g in K.homology()]
        assert K.euler_characteristic() == sum((-1)**k * b for k, b in enumerate(K.betti_numbers()))
        if K.is_connected():                     # Hurewicz
            assert K.fundamental_group().abelianization() == K.homology(1)
    klein = S.klein_bottle()
    assert klein.homology(1) == (1, [2]) and klein.homology(1).torsion == [2] and klein.homology(7) == (0, [])
    assert texts(klein.cohomology()) == ["ZZ", "ZZ", "C2"] and str(klein.cohomology(2)) == "C2"
    assert texts(klein.homology(modulo=2)) == ["C2", "C2 x C2", "C2"] == texts(klein.cohomology(modulo=2))
    assert texts(klein.homology(modulo=3)) == ["C3", "C3", "0"]
    assert texts(klein.homology(modulo=4)) == ["C4", "C2 x C4", "C2"]
    raises(ValueError, klein.homology, modulo=-1)


def test_homology_of_random_shapes():
    r = random.Random(1)
    for _ in range(25):
        n = r.randint(4, 8)
        K = S([r.sample(range(n), r.randint(2, 4)) for _ in range(r.randint(3, 14))])
        for k in range(1, K.dimension + 1):
            D = K.boundary_matrix(k)
            if k > 1:                            # a boundary has no boundary
                assert all(x == 0 for row in (K.boundary_matrix(k - 1) * D).entries for x in row)
            normal = smith_normal_form(D)
            diagonal = [int(normal[i, i]) for i in range(min(normal.shape))]
            assert _invariants(K._boundary(k)) == (rank(D), [d for d in diagonal if d > 1])
        assert K.betti_numbers()[0] == len(K.components())
        # the same shape in other ways
        assert K.subdivision().homology() == K.homology() == K.face_space().simplicial_complex().homology()
        assert S(K.suspension()).homology()[2:] == K.homology()[1:]
        assert all(g == (0, []) for g in K.cone().homology()[1:]) and K.cone().is_connected()
    # matrices with larger entries
    for _ in range(40):
        rows = [[r.choice([0, 0, 1, -1, 2, 3, -4, 6]) for _ in range(5)] for _ in range(4)]
        normal = smith_normal_form(rows)
        diagonal = [int(normal[i, i]) for i in range(4)]
        ours = _invariants([{i: rows[i][j] for i in range(4) if rows[i][j]} for j in range(5)])
        assert ours == (sum(d != 0 for d in diagonal), [d for d in diagonal if d > 1])


def test_surfaces():
    for g in range(4):
        K = S.surface(g)
        assert K.is_surface() and K.is_closed() and K.is_orientable() and K.genus() == g
        assert K.euler_characteristic() == 2 - 2 * g
    for g in range(1, 5):
        K = S.surface(g, orientable=False)
        assert K.is_surface() and K.is_closed() and not K.is_orientable() and K.genus() == g
        assert K.euler_characteristic() == 2 - g
    names = {"sphere": S.sphere(), "torus": CIRCLE.product(CIRCLE), "Klein bottle": S.klein_bottle(),
             "projective plane": S.projective_space(), "disk": S.ball(), "annulus": S.annulus(),
             "Mobius strip": S.mobius_strip(), "circle": CIRCLE, "line segment": S(["ab", "bc"]),
             "point": S.ball(0), "orientable surface of genus 2": S.torus().connected_sum(S.torus()),
             # Dyck's theorem
             "non-orientable surface of genus 3": S.torus().connected_sum(S.projective_space()),
             "torus with 1 hole": S(S.torus().facets()[1:]),
             "annulus + circle": S.annulus().disjoint_union(CIRCLE),
             "shape of dimension 3 with homology ZZ, 0, 0, ZZ": S.sphere(3)}
    for name, K in names.items():
        assert K.describe() == name, K.describe()
    assert CIRCLE.product(S.ball(1)).describe() == "annulus"
    assert S.torus().subdivision().describe() == "torus" and S.sphere(1).suspension().describe() == "sphere"
    assert S.annulus().boundary().describe() == "circle + circle"
    assert S.mobius_strip().boundary().describe() == "circle"
    assert not S.ball().is_closed() and S.sphere().boundary() == S([])
    pinched = S([[1, 2, 3], [3, 4, 5]])          # two triangles that meet at a point
    book = S([[1, 2, 3], [1, 2, 4], [1, 2, 5]])
    assert not pinched.is_surface() and not book.is_surface() and not CIRCLE.is_surface()
    raises(ValueError, pinched.genus)
    raises(ValueError, book.is_orientable)
    raises(ValueError, S.torus().connected_sum, CIRCLE)
    raises(ValueError, S.surface, 0, False)
    assert S.projective_space(3).is_orientable() and S.sphere(3).is_orientable()
    assert CIRCLE.join(CIRCLE).homology() == S.sphere(3).homology()


# fundamental_group.py

def test_fundamental_groups():
    names = {"ZZ**2": S.torus(), "ZZ": S.mobius_strip(), "C2": S.projective_space(3),
             "trivial group": S.sphere(), "free group on 3 generators": S.sphere().skeleton(1)}
    for name, K in names.items():
        assert K.fundamental_group().describe() == name
    G = S.projective_space().fundamental_group()
    assert str(G) == "<a | a**2>" and G.group().order() == 2
    a, b = S.klein_bottle().fundamental_group().generators
    assert repr(a * a * b**-1 * b**-1 * a) == "a**2*b**-2*a"
    # surfaces have one relation, with every generator in it twice
    G = S.surface(3).fundamental_group()
    assert len(G.generators) == 6 and [len(r.letters) for r in G.relations] == [12]
    # C2 x C2, and the free product C2 * C2, which is infinite
    plane = S.projective_space()
    G = plane.product(plane).fundamental_group()
    assert G.describe() == "C2 x C2" and G.group().order() == 4
    wedge = S(plane.facets() + [[{1: 1}.get(i, i + 10) for i in f] for f in plane.facets()])
    G = wedge.fundamental_group()
    assert str(G.abelianization()) == "C2 x C2" and G.describe() == str(G) == "<a, b | a**2, b**2>"
    raises(ValueError, S.torus().fundamental_group().group)
    raises(ValueError, S.sphere(0).fundamental_group)


# finite_spaces.py

def subsets(points):
    return [set(c) for k in range(len(points) + 1) for c in combinations(points, k)]


def test_finite_spaces_from_the_definitions():
    for X in [Y for n in range(4) for Y in FiniteSpace.all(n)] + random.Random(2).sample(FiniteSpace.all(4), 40):
        points, opens, closed = X.points, X.open_sets(), X.closed_sets()
        whole = set(points)
        assert is_topology(points, opens) and FiniteSpace(points, opens) == X
        assert FiniteSpace.generated_by(points, opens) == X
        for A in subsets(points):
            assert X.is_open(A) == (A in opens) and X.is_closed(A) == (whole - A in opens) == (A in closed)
            assert X.interior(A) == set().union(*(U for U in opens if U <= A))
            assert X.closure(A) == whole.intersection(*(C for C in closed if A <= C))
            assert X.boundary(A) == X.closure(A) - X.interior(A) and X.exterior(A) == whole - X.closure(A)
            assert X.limit_points(A) == {x for x in points if all(U & A - {x} for U in opens if x in U)}
            assert X.is_dense(A) == all(U & A for U in opens if U)
            assert set(map(frozenset, X.subspace(A).open_sets())) == {frozenset(U & A) for U in opens}

        def apart(A, B):
            return any(A <= U and B <= V and not U & V for U in opens for V in opens)
        pairs = list(combinations(points, 2))
        assert X.is_t0() == all(any((x in U) != (y in U) for U in opens) for x, y in pairs)
        assert X.is_t1() == all(X.is_closed([x]) for x in points)
        assert X.is_hausdorff() == all(apart({x}, {y}) for x, y in pairs)
        assert X.is_regular() == all(apart(C, {x}) for C in closed for x in whole - C)
        assert X.is_normal() == all(apart(C, D) for C in closed for D in closed if not C & D)
        assert X.is_discrete() == (len(opens) == 2**len(points))
        assert X.is_connected() == (bool(points) and not any(U and U != whole for U in opens if U in closed))
        parts = X.components()
        assert set().union(*parts) == whole and sum(map(len, parts)) == len(points)
        assert all(X.subspace(P).is_connected() and P in opens for P in parts)


def test_maps():
    spaces = [X for n in range(1, 4) for X in FiniteSpace.all(n, up_to_homeomorphism=True)]
    for X in spaces:
        for Y in spaces:
            opens = Y.open_sets()
            maps = [dict(zip(X.points, to)) for to in product(Y.points, repeat=len(X))]
            good = [f for f in maps if all(X.is_open([x for x in X if f[x] in V]) for V in opens)]
            assert X.continuous_maps(Y) == good == [f for f in maps if X.is_continuous(f, Y)]
            assert X.is_homeomorphic(Y) == (X is Y)
    X = FiniteSpace.from_order([1, 2, 3, 4, 6, 12], lambda x, y: y % x == 0)
    for order in list(orders(range(6)))[::97]:
        Y = FiniteSpace.generated_by(range(6), [[order[i] for i in range(6) if X.points[i] in U] for U in X.open_sets()])
        f = X.homeomorphism(Y)
        assert X.is_homeomorphism(f, Y) and X.is_continuous(f, Y)
        assert Y.is_continuous({y: x for x, y in f.items()}, X)
    # one to one and continuous, but not a homeomorphism
    two = FiniteSpace.discrete(2)
    assert two.is_continuous(lambda x: x, FiniteSpace.indiscrete(2))
    assert not two.is_homeomorphism(lambda x: x, FiniteSpace.indiscrete(2))
    raises(ValueError, two.is_continuous, {1: 1}, two)
    raises(ValueError, two.is_continuous, lambda x: 7, two)


def test_new_spaces():
    # how many there are: OEIS A000798 and A001930
    assert [len(FiniteSpace.all(n)) for n in range(5)] == [1, 1, 4, 29, 355]
    assert [len(FiniteSpace.all(n, up_to_homeomorphism=True)) for n in range(6)] == [1, 1, 3, 9, 33, 139]
    X, Y = FiniteSpace.sierpinski(), FiniteSpace.generated_by("abc", ["ab", "bc"])
    assert X.is_open([1]) and not X.is_open([0]) and str(X) == \
        "<FiniteSpace with the smallest open sets {0: {0, 1}, 1: {1}}>"
    boxes = [{(x, y) for x in U for y in V} for U in X.open_sets() for V in Y.open_sets()]
    points = [(x, y) for x in X for y in Y]
    assert X.product(Y) == FiniteSpace.generated_by(points, boxes)
    both = X.disjoint_union(Y)
    assert len(both.components()) == 2 and both.subspace([(1, 0), (1, 1)]).is_homeomorphic(X)
    for Z in FiniteSpace.all(4)[::9]:            # a set is open if what goes to it is
        Q = Z.quotient({4: 1})
        assert set(map(frozenset, Q.open_sets())) == {
            frozenset(V) for V in subsets([1, 2, 3]) if Z.is_open([x for x in Z if {4: 1}.get(x, x) in V])}
        assert Z.is_continuous(lambda x: 1 if x == 4 else x, Q) and Z.kolmogorov_quotient().is_t0()
    assert FiniteSpace.indiscrete(3).kolmogorov_quotient().points == [1]
    cover = [[1, 2], [2, 3], [3], [1], [2]]
    few = FiniteSpace.discrete(3).subcover(cover)
    assert len(few) == 2 and set().union(*few) == {1, 2, 3} and FiniteSpace.discrete(3).is_compact()
    raises(ValueError, FiniteSpace.discrete(3).subcover, [[1, 2]])
    raises(ValueError, X.subcover, [[0], [1]])
    assert not is_topology([1, 2, 3], [[], [1], [2], [1, 2, 3]])
    assert not is_topology([1, 2, 3], [[], [1, 2], [2, 3], [1, 2, 3]])
    for wrong in ([[1, 2]], [[], [1]], [[], [3], [1, 2]]):
        raises(ValueError, FiniteSpace, [1, 2], wrong)
    raises(ValueError, FiniteSpace, [1, 1], [[], [1]])
    raises(ValueError, FiniteSpace.from_order, [1, 2, 3], lambda x, y: y - x in (0, 1))
    raises(ValueError, X.closure, [5])


def test_homotopy():
    circle = FiniteSpace.circle()
    assert circle.simplicial_complex().describe() == "circle" and circle.core() == circle
    assert not circle.is_contractible() and circle.is_connected()
    assert FiniteSpace.sierpinski().is_contractible() and FiniteSpace.indiscrete(4).is_contractible()
    assert not FiniteSpace.discrete(2).is_contractible()
    assert circle.product(FiniteSpace.sierpinski()).is_homotopy_equivalent(circle)
    assert circle.product(circle).simplicial_complex().describe() == "torus"
    # squeezing changes no homology
    for X in FiniteSpace.all(5, up_to_homeomorphism=True):
        a, b = X.simplicial_complex().homology(), X.core().simplicial_complex().homology()
        n = max(len(a), len(b))
        assert a + [(0, [])] * (n - len(a)) == b + [(0, [])] * (n - len(b))
        assert len(X.components()) == a[0].rank
    faces = S.projective_space().face_space()
    assert faces.is_t0() and str(faces.simplicial_complex().homology(1)) == "C2"


# real_sets.py

def test_real_sets():
    T = RealSet("[0, 1)", "(1, 2]", 5)
    assert str(T) == "[0, 1) | (1, 2] | {5}" and repr(T) == "RealSet('[0, 1)', '(1, 2]', '{5}')"
    assert RealSet(str(T)) == T == RealSet("{5}", "(1, 2] | [0, 1)") and hash(RealSet(T)) == hash(T)
    assert str(T.interior()) == "(0, 1) | (1, 2)" and str(T.closure()) == "[0, 2] | {5}"
    assert str(T.boundary()) == "{0} | {1} | {2} | {5}" == str((~T).boundary())
    assert str(T.isolated_points()) == "{5}" and str(T.limit_points()) == "[0, 2]"
    assert str(~T) == "(-inf, 0) | {1} | (2, 5) | (5, inf)" and ~~T == T
    assert T.length() == 2 and (T.lower, T.upper) == (0, 5) and len(T.components()) == 3
    assert 0 in T and 1 not in T and "3/2" in T and 5 in T and inf not in T
    assert not T.is_compact() and T.closure().is_compact() and T.is_bounded()
    line, empty = RealSet.interval(-inf, inf), RealSet()
    for A in (line, empty):
        assert A.is_open() and A.is_closed() and not A.boundary()
    assert empty.is_compact() and not line.is_compact() and line.is_connected() and line.length() == inf
    assert ~empty == line and not empty and str(empty) == "{}" and RealSet(str(empty)) == empty
    half = RealSet("[0, inf)")
    assert half.is_closed() and not half.is_compact() and half.upper == inf and str(half.boundary()) == "{0}"
    assert (~RealSet(0, 1)).is_dense() and not half.is_dense()
    assert pi() in RealSet.interval(0, pi(), "(]") and pi() not in RealSet.interval(0, pi())
    assert not RealSet("(1, 1)") and str(RealSet("[1, 1]")) == "{1}" and RealSet("[0, 1/3]").upper == Num(1) / 3
    assert RealSet("[0, 1]", "[1, 2]").is_connected() and not RealSet("[0, 1)", "(1, 2]").is_connected()
    for wrong in ("[0, inf]", "[2, 1]", "[1, 2, 3]", "inf", "hello", I):
        raises(ValueError, RealSet, wrong)
    raises(ValueError, lambda: empty.lower)


def test_random_real_sets():
    r = random.Random(3)

    def some():
        out = []
        for _ in range(r.randint(0, 4)):
            a, b = sorted([r.randint(0, 8), r.randint(0, 8)])
            out.append(RealSet.interval(a, b, r.choice(["()", "[]", "[)", "(]"])))
        return RealSet(*out)
    spots = [Num(k) / 2 for k in range(-1, 18)]          # every end point, and between them
    for _ in range(150):
        A, B = some(), some()
        for x in spots:
            a, b = x in A, x in B
            assert (x in A | B, x in A & B, x in A - B, x in A ^ B, x in ~A) == (a or b, a and b, a and not b, a != b, not a)
            if x.is_integer():
                sides = [x - Num("0.5") in A, x + Num("0.5") in A]
                assert (x in A.interior()) == (a and all(sides)) and (x in A.closure()) == (a or any(sides))
                assert (x in A.limit_points()) == any(sides)
        assert (A <= B) == all(x in B for x in spots if x in A) and (A & B) <= A
        assert A.closure() == ~(~A).interior() and A.interior().is_open() and A.closure().is_closed()
        assert RealSet(*A.components()) == A


if __name__ == "__main__":
    run(globals())
