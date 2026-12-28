"""Checks Clifford's theorems for many groups and all their normal subgroups: python tests/test_clifford_theory.py"""

from checks import method_examples, raises, run
from ashmath import *


def groups():
    yield from (symmetric_group(3), symmetric_group(4), dihedral_group(6), quaternion_group(), special_linear_group(2, 3), alternating_group(4),
                heisenberg_group(3), dicyclic_group(5), direct_product(symmetric_group(3), cyclic_group(3)), alternating_group(5))


def pairs():
    for G in groups():
        for N in G.normal_subgroups():
            yield G, N, CliffordTheory(G, N)


def test_orbits():
    for G, N, C in pairs():
        orbits = C.orbits()
        assert sorted(table_place(N, x) for orbit in orbits for x in orbit) == list(range(len(N.character_table())))
        # Brauer: as many orbits of characters as of classes, which are the classes of G inside N
        assert len(orbits) == sum(c[0] in N for c in G.conjugacy_classes())
        for orbit in orbits:
            T = C.inertia_group(orbit[0])
            assert G.index(T) == len(orbit) and T.is_subgroup(N) and C.is_invariant(orbit[0]) == (len(orbit) == 1)
        theta, x, y = N.character_table()[len(N.character_table()) - 1], G.generators[0], G.generators[-1]
        moved = C.conjugate(theta, x)
        assert all(moved(n) == theta(x.inverse() * n * x) for n in N.generators)
        assert C.conjugate(C.conjugate(theta, x), y) == C.conjugate(theta, y * x)


def table_place(G, chi):
    return G.character_table().characters.index(chi)


def test_down():
    for G, N, C in pairs():
        for i, chi in enumerate(G.character_table()):
            s, below = C.split(i), G.character_table().restricted(N, chi)
            total = s.orbit[0]
            for theta in s.orbit[1:]:
                total = total + theta
            assert below == s.multiplicity * total and s.character == chi
            assert s.multiplicity ** 2 <= s.inertia_group.order() // N.order()
            T, psi = s.inertia_group, s.source
            assert T.character_table().restricted(N, psi) == s.multiplicity * s.orbit[0]
            if T is not G:
                assert G.character_table().induced(T, psi) == chi
            if N.is_abelian():                               # Ito
                assert G.index(N) % chi.degree == 0


def test_up():
    for G, N, C in pairs():
        seen = []
        for orbit in C.orbits():
            theta = orbit[0]
            T, pairs_here = C.inertia_group(theta), C.correspondence(theta)
            above = [chi for chi, _ in C.above(theta)]
            seen += above
            assert sorted(table_place(G, chi) for _, chi in pairs_here) == sorted(table_place(G, chi) for chi in above)
            assert sum(m * m for _, m in C.above(theta)) == T.order() // N.order()
            quotient = T.quotient(N)
            if quotient.is_cyclic() or gcd(N.order(), quotient.order()) == 1:
                assert C.extends(theta)
            if C.extends(theta):
                assert len(C.extensions(theta)) == quotient.order() // quotient.derived_subgroup().order()
                found = C.gallagher(theta)
                assert sorted(table_place(G, chi) for _, chi in found) == sorted(table_place(G, chi) for chi in above)
                assert all(G.character_table().restricted(N, chi).inner(theta) == beta.degree for beta, chi in found)
            else:
                raises(ValueError, C.gallagher, theta)
        assert len(seen) == len(set(seen)) == len(G.character_table())


def test_no_extension():
    for G in (quaternion_group(), heisenberg_group(3), dihedral_group(4)):
        C = CliffordTheory(G, G.center())
        assert not C.extends(1) and C.is_invariant(1) and len(C.above(1)) == 1
    G = special_linear_group(2, 3)
    Q = next(N for N in G.normal_subgroups() if N.order() == 8)
    assert [x.degree for x in CliffordTheory(G, Q).extensions(4)] == [2, 2, 2]


def test_spaces():
    G = symmetric_group(4)
    C = CliffordTheory(G, G.normal_subgroups()[1])
    for V in irreducible_representations(G):
        parts, s = C.homogeneous_parts(V), C.split(V.character())
        assert [len(basis) for _, basis in parts] == [s.multiplicity * s.orbit[0].degree] * len(s.orbit)
        assert {theta for theta, _ in parts} == set(s.orbit)
    V = GroupRepresentation(G)
    assert sum(len(basis) for _, basis in C.homogeneous_parts(V)) == 4


def test_sources():
    for G in groups():
        for chi in G.character_table():
            H, psi = primitive_source(chi)
            assert psi.degree * G.index(H) == chi.degree and (H is G or G.character_table().induced(H, psi) == chi)
            found = monomial_source(chi)
            if found:
                H, psi = found
                assert psi.degree == 1 and (H is G or G.character_table().induced(H, psi) == chi)
                assert primitive_source(chi)[1].degree == 1 or not G.is_solvable()
            else:                                            # by trying all subgroups with all characters
                assert not any(G.character_table().induced(H, x) == chi for H in G.subgroups(conjugate=False) if H is not G
                               and G.index(H) == chi.degree for x in H.character_table() if x.degree == 1)
        assert is_monomial_group(G) == all(monomial_source(chi) for chi in G.character_table())


def test_errors():
    G = symmetric_group(3)
    A = G.derived_subgroup()
    C = CliffordTheory(G, A)
    raises(TypeError, CliffordTheory, G, 3)
    raises(ValueError, CliffordTheory, G, G.subgroup(Permutation((1, 2))))
    raises(ValueError, C.orbit, 3)
    raises(ValueError, C.split, A.character_table()[0])
    raises(ValueError, C.split, G.character_table()[0] + G.character_table()[1])
    raises(TypeError, C.split, "X1")
    raises(TypeError, monomial_source, 3)
    raises(ValueError, monomial_source, G.character_table().regular())
    raises(TypeError, is_monomial_group, 3)
    assert repr(C) == "<CliffordTheory of S3 over C3>"
    method_examples(CliffordTheory, CliffordSplit)


if __name__ == "__main__":
    run(globals())
