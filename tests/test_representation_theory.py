"""Checks representations of finite groups, Young diagrams and angular momenta: python tests/test_representation_theory.py

The matrices must have the products of the group and the traces of the character table, which is found in another way."""

import random

from checks import close, method_examples, raises, run
from ashmath import *

rng = random.Random(7)
S4 = symmetric_group(4)
HALF = "1/2"


def rows(M):
    return [[c for c in row] for row in M.rows()]


def times(M, v):
    return [sum((a * b for a, b in zip(row, v)), 0 * v[0]) for row in rows(M)]


def products(V, tries=25):
    """Random products must be right."""
    elements = V.group.elements()
    for _ in range(tries):
        g, h = rng.choice(elements), rng.choice(elements)
        assert V(g) * V(h) == V(g * h)


def test_irreducible():
    for G in (cyclic_group(7), dihedral_group(6), dicyclic_group(3), S4, alternating_group(5), special_linear_group(2, 3),
              heisenberg_group(3), projective_special_linear_group(2, 7), direct_product(symmetric_group(3), cyclic_group(4))):
        found = irreducible_representations(G)
        assert sum(V.dimension ** 2 for V in found) == G.order()
        for V, chi in zip(found, G.character_table()):
            V._check()
            assert V.character() == chi and V.is_irreducible()
    T = S4.character_table()
    V = representation_from_character(T[2] * 2 + T[4])
    assert V.dimension == 7 and V.decompose() == {2: 2, 4: 1}
    raises(ValueError, representation_from_character, T[2] - T[4])
    raises(TypeError, representation_from_character, 3)


def test_making_them():
    G = symmetric_group(3)
    V = GroupRepresentation(G, [[[0, -1], [1, -1]], [[0, 1], [1, 0]]])
    products(V)
    assert V.is_irreducible() and V.is_faithful()
    raises(ValueError, GroupRepresentation, G, [[[0, -1], [1, -1]], [[1, 0], [0, 1]]])
    raises(ValueError, GroupRepresentation, G, [[[1]]])
    raises(ValueError, GroupRepresentation, G, [[[1, 0]], [[1, 0]]])
    raises(TypeError, GroupRepresentation, G, [[[1]], [[1]]], IntegersMod(4))
    signs = GroupRepresentation(G, lambda g: [[g.sign()]])
    assert signs.kernel().order() == 3 and signs.decompose() == {1: 1}
    C = cyclic_group(4)
    turn = GroupRepresentation(C, [[[I]]])                              # a complex number
    assert turn.field == CyclotomicField(4) and (turn * turn).character().values[1] in (-1, 1)
    products(turn)
    M = special_linear_group(2, 3)
    own = GroupRepresentation(M)
    assert own.field == GF(3) and own.is_irreducible() and own.is_faithful()
    products(own)
    raises(ValueError, own.character)
    one = GroupRepresentation.trivial(Group(identity=Permutation()))
    assert one.is_irreducible() and one.decompose() == {0: 1}
    cube = GroupRepresentation.permutation(S4, list(S4.elements()))
    regular = GroupRepresentation.regular(S4)
    assert cube.character() == regular.character() and regular.decompose() == {0: 1, 1: 1, 2: 2, 3: 3, 4: 3}
    assert cube.is_isomorphic(regular)
    raises(ValueError, GroupRepresentation.permutation, S4, [1, 2])


def test_new_from_old():
    R = irreducible_representations(S4)
    for V, W in ((R[2], R[3]), (R[4], R[4])):
        for X, chi in ((V + W, V.character() + W.character()), (V * W, V.character() * W.character()),
                       (V.dual(), V.character().conjugate())):
            products(X, 8)
            assert X.character() == chi
    V = R[3]
    chi = V.character()
    square = V ** 2
    assert (V.symmetric_power(2) + V.exterior_power(2)).character() == square.character() == chi * chi
    products(V.symmetric_power(3), 6)
    products(V.exterior_power(2), 6)
    assert V.symmetric_power(3).dimension == 10 and V.exterior_power(3)(Permutation((1, 2)))[0, 0] == V(Permutation((1, 2))).det()
    assert (V ** 0).decompose() == {0: 1}
    raises(ValueError, lambda: V + GroupRepresentation(symmetric_group(4)))
    A = dicyclic_group(5)
    a, b = irreducible_representations(A)[2], irreducible_representations(A)[4]                # Q(i) and Q(z5)
    assert (a * b).field.degree == 8 and (a * b).character() == a.character() * b.character()


def test_subgroups():
    H = S4.subgroup(Permutation((1, 2, 3)), Permutation((1, 2)))
    T = S4.character_table()
    for V in irreducible_representations(S4):
        small = V.restricted(H)
        products(small, 6)
        assert small.character() == T.restricted(H, V.character())
    for W in irreducible_representations(H):
        big = GroupRepresentation.induced(S4, W)
        products(big, 6)
        assert big.character() == T.induced(H, W.character())


def test_splitting():
    R = irreducible_representations(S4)
    for V in (GroupRepresentation.regular(S4), R[3] * R[4], GroupRepresentation(S4) * R[2]):
        found = V.parts()
        assert sum(len(basis) for _, basis in found) == V.dimension
        MatrixRing(QQ, V.dimension)([v for _, basis in found for v in basis]).inverse()          # together they are a basis
        for i, basis in found:
            for g in S4.generators:
                images = [times(V(g), v) for v in basis]
                W = R[i](g)
                for j, image in enumerate(images):
                    assert image == [sum((W[k, j] * basis[k][at] for k in range(len(basis))), QQ(0)) for at in range(V.dimension)]
    A5 = alternating_group(5)
    V = GroupRepresentation(A5) * GroupRepresentation(A5)
    assert sorted((i, len(b)) for i, b in V.parts()) == [(0, 1), (0, 1), (1, 3), (2, 3), (3, 4), (3, 4), (3, 4), (4, 5)]


def test_maps():
    R = irreducible_representations(S4)
    V, W = GroupRepresentation(S4) + R[2], R[3] + R[4] + R[2]
    found = V.homomorphisms(W)
    assert len(found) == int(V.character().inner(W.character()))
    for T in found:
        for g in S4.generators:
            a, b = rows(V(g)), rows(W(g))
            left = [[sum((x * a[k][j] for k, x in enumerate(row)), QQ(0)) for j in range(V.dimension)] for row in T]
            right = [[sum((b[i][k] * T[k][j] for k in range(W.dimension)), QQ(0)) for j in range(V.dimension)] for i in range(W.dimension)]
            assert left == right
    assert len(R[3].homomorphisms(R[4])) == 0 and len(R[3].homomorphisms(R[3])) == 1
    for v in (V * V).invariants():
        assert all(times((V * V)(g), v) == v for g in S4.generators)
    assert len((V * V).invariants()) == (V * V).decompose()[0]


def test_unitary():
    for V in (irreducible_representations(S4)[4], irreducible_representations(special_linear_group(2, 3))[4]):
        for g in V.group.generators:
            U = V.matrix(g, unitary=True)
            close(U.H @ U, Matrix.identity(V.dimension), 40)
            close(U.trace(), V.character()(g), 40)
            S = V.unitary_basis()
            close(S @ U, V.matrix(g) @ S, 40)
    raises(ValueError, GroupRepresentation(special_linear_group(2, 3)).unitary_basis)


def test_finite_fields():
    G = symmetric_group(5)
    V = GroupRepresentation(G)
    assert [W.dimension for W in V.over(GF(5)).composition_factors()] == [1, 1, 3]
    assert [W.dimension for W in V.over(GF(7)).composition_factors()] == [1, 4]
    assert [W.dimension for W in V.over(GF(2)).composition_factors()] == [1, 4]
    A5 = alternating_group(5)                                             # its sizes in characteristic 2: 1, 2, 2 and 4, where 2 needs GF(4)
    found = GroupRepresentation.regular(A5).over(GF(2)).composition_factors()
    assert {W.dimension for W in found} == {1, 4} and sum(W.dimension for W in found) == 60
    four = next(W for W in found if W.dimension == 4 and len(W.over(GF(4)).composition_factors()) == 2)
    products(four, 5)
    assert [W.dimension for W in four.over(GF(4)).composition_factors()] == [2, 2]
    for W in found[:3] + found[-1:]:
        products(W, 4)
    W = specht_representation((3, 2)).over(GF(3))
    assert W.dimension == 5 and not W.is_irreducible() and [X.dimension for X in W.composition_factors()] == [1, 4]
    C = cyclic_group(3)
    turn = GroupRepresentation(C, [[[0, -1], [1, -1]]])
    assert turn.over(GF(2)).is_irreducible() and not turn.over(GF(7)).is_irreducible() and not turn.is_irreducible()
    assert turn.over(GF(2)).is_isomorphic(turn.dual().over(GF(2)))
    raises(ValueError, V.composition_factors)


def test_invariant_polynomials():
    G = dihedral_group(4)                                                  # those of a square: made of x^2 + y^2 and x^2 y^2
    assert irreducible_representations(G)[4].count_invariants(8) == [1, 0, 1, 0, 2, 0, 2, 0, 3]
    for V in (GroupRepresentation(S4), irreducible_representations(special_linear_group(2, 3))[4]):
        assert V.count_invariants(4) == [V.symmetric_power(k).decompose().get(0, 0) for k in range(5)]


def test_mckay():
    for G, name, n in ((dicyclic_group(3), "D5", 3), (special_linear_group(2, 3), "E6", 3), (special_linear_group(2, 5), "E8", 3)):
        spin = next(V for V in G.character_table() if V.degree == 2 and V.is_real() and V.indicator() == -1 and V.kernel().order() == 1)
        graph = mckay_graph(spin)
        assert graph.is_tree() and len(graph.vertices) == RootSystem(name).rank + 1
        # leaving out the trivial one gives the Dynkin diagram, whose matrix has the same determinant
        rest = [v for v in graph.vertices if v != 0]
        A = Matrix([[2 * int(a == b) - int(graph.has_edge(a, b)) for b in rest] for a in rest])
        assert det(A) == det(RootSystem(name).cartan_matrix())
    raises(TypeError, mckay_graph, 3)


def test_symmetric_groups():
    for n in range(1, 6):
        G = symmetric_group(n)
        for shape in partitions(n):
            V = specht_representation(shape, G)
            if n < 5:
                V._check()
            else:
                products(V, 5)
            for c in G.conjugacy_classes():
                lengths = sorted([len(x) for x in c[0].cycles()], reverse=True)
                kind = lengths + [1] * (n - sum(lengths))
                assert sum((V(c[0])[i, i] for i in range(V.dimension)), QQ(0)) == symmetric_character(shape, kind)
    raises(ValueError, specht_representation, (2, 1), symmetric_group(4))


def test_young_diagrams():
    for a, b in (((2, 1), (2, 1)), ((3, 1), (2, 2)), ((2,), (1, 1, 1)), ((3, 2, 1), (2, 1))):
        found, P = littlewood_richardson(a, b), schur_polynomial(a, 4)
        assert P * schur_polynomial(b, 4) == sum((k * schur_polynomial(s, 4) for s, k in found.items()), 0 * P)
        assert found == littlewood_richardson(b, a)
        assert sum(k * specht_dimension(s) for s, k in found.items()) \
            == binomial(sum(a) + sum(b), sum(a)) * specht_dimension(a) * specht_dimension(b)
    s = schur_polynomial((3, 1), 3)
    assert all(s[m] == kostka_number((3, 1), m) for m in ((3, 1, 0), (2, 1, 1), (0, 2, 2), (4, 0, 0)))
    assert schur_polynomial((1, 1, 1), 2) == 0 and schur_polynomial((3,), 1)(2) == 8 and kostka_number((2, 1), (1, 1)) == 0
    assert littlewood_richardson((2, 1), ()) == {(2, 1): 1}
    raises(ValueError, kostka_number, (1, 2), (1, 2))


def test_adding_spins():
    for j1, j2 in ((1, HALF), ("3/2", 1), (2, "3/2")):
        a, b = [int(Num(2) * (Num(j) if not isinstance(j, str) else Num(j.split("/")[0]) / 2)) for j in (j1, j2)]
        # the total J^2 on all products must have the coefficients as eigenvectors
        J, K = spin_matrices(j1), spin_matrices(j2)
        total = [kron(x, Matrix.identity(b + 1)) + kron(Matrix.identity(a + 1), y) for x, y in zip(J, K)]
        square = total[0] @ total[0] + total[1] @ total[1] + total[2] @ total[2]
        for c in range(abs(a - b), a + b + 1, 2):
            for z in range(-c, c + 1, 2):
                v = Vector([clebsch_gordan(j1, j2, Num(c) / 2, Num(a - 2 * r) / 2, Num(b - 2 * s) / 2, Num(z) / 2)
                            for r in range(a + 1) for s in range(b + 1)])
                close(norm(v), 1)
                close(square @ v, v * (Num(c) / 2 * (Num(c) / 2 + 1)))
                close(total[2] @ v, v * (Num(z) / 2))
                if z < c:                                                  # and the usual signs
                    up = (total[0] + total[1] * I) @ v
                    assert dot(up, Vector([clebsch_gordan(j1, j2, Num(c) / 2, Num(a - 2 * r) / 2, Num(b - 2 * s) / 2, Num(z + 2) / 2)
                                           for r in range(a + 1) for s in range(b + 1)])).real > 0
    assert clebsch_gordan(1, 1, 2, 1, 1, 1) == clebsch_gordan(1, 1, 4, 0, 0, 0) == clebsch_gordan(1, 1, 1, HALF, HALF, 1) == 0
    raises(ValueError, clebsch_gordan, "1/3", 1, 1, 0, 0, 0)
    raises(ValueError, clebsch_gordan, -1, 1, 1, 0, 0, 0)


def test_symbols():
    close(wigner_3j(1, 2, 3, 0, 0, 0), -sqrt(Num(3) / 35))
    close(wigner_3j(2, 1, 1, 0, 1, -1), 1 / sqrt(Num(30)))
    close(wigner_3j(1, 2, 3, 1, 1, -2), wigner_3j(2, 3, 1, 1, -2, 1))
    close(wigner_6j(1, 1, 1, 1, 1, 1), Num(1) / 6)
    def m(j):
        return [Num(j) - k for k in range(int(2 * j) + 1)]
    a, b, c, J = Num(1), Num("0.5"), Num("1.5"), Num(2)                    # three spins, added in two orders
    for g in (Num("0.5"), Num("1.5")):
        for h in (Num(1), Num(2)):
            total = sum((clebsch_gordan(a, b, g, x, y, x + y) * clebsch_gordan(g, c, J, x + y, 1 - x - y, 1)
                         * clebsch_gordan(b, c, h, y, 1 - x - y, 1 - x) * clebsch_gordan(a, h, J, x, 1 - x, 1)
                         for x in m(a) for y in m(b)), Num(0))
            close(total, (-1) ** int(a + b + c + J) * sqrt((2 * g + 1) * (2 * h + 1)) * wigner_6j(a, b, g, c, J, h))
    for a, b, d, e, f in ((1, 1, 1, 1, 1), (1, HALF, 1, HALF, "3/2"), (2, 1, 1, 2, 2)):
        total = sum(((2 * g + 1) * wigner_6j(a, b, g, d, e, f) ** 2 for g in [Num(k) / 2 for k in range(9)]), Num(0))
        f = Num(3) / 2 if f == "3/2" else Num(f)
        close(total, 1 / (2 * f + 1))
    # the 9j symbol with a 0 is a 6j symbol
    a, b, c, d, e, g = 1, 2, 2, 1, 1, 2
    close(wigner_9j(a, b, c, d, e, c, g, g, 0), (-1) ** (b + c + d + g) * wigner_6j(a, b, c, e, d, g) / sqrt(Num((2 * c + 1) * (2 * g + 1))))
    total = sum(((2 * x + 1) * (2 * y + 1) * wigner_9j(1, 1, x, 1, HALF, y, 1, "3/2", "3/2") ** 2
                 for x in range(3) for y in (Num("0.5"), Num("1.5"))), Num(0))
    close(total, Num(1) / 3 / 4)


def test_rotations():
    for j in (HALF, 1, "3/2", 2):
        x, y, z = spin_matrices(j)
        close(x @ y - y @ x, z * I)
        a, b, c = Num("0.3"), Num("1.1"), Num("-0.7")
        D = wigner_d_matrix(j, a, b, c)
        close(D, expm(z * (-I * a)) @ expm(y * (-I * b)) @ expm(z * (-I * c)))
        close(D.H @ D, Matrix.identity(D.shape[0]))
    d = wigner_d_matrix(3, Num("0.4"))
    close(d[3, 3], legendre(3, cos(Num("0.4"))))
    close([2 * M for M in spin_matrices(HALF)], pauli_matrices())


def test_method_examples():
    method_examples(GroupRepresentation)


if __name__ == "__main__":
    run(globals())
