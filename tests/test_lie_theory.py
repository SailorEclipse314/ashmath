"""Checks Lie theory: python tests/test_lie_theory.py

The matrices of representations are put into the brackets, and their weights are compared with the formulas of Weyl and Freudenthal in RootSystem."""

from checks import close, method_examples, raises, run
from ashmath import *
from ashmath.lie_theory.weight_representations import _bracket_of, _sum


def has_the_brackets(V):
    """With exact fractions, for all pairs of basis elements."""
    L = V.algebra
    return all(_bracket_of(V._basis_matrix(i), V._basis_matrix(j))
               == _sum([(c, V._basis_matrix(k)) for k, c in L._table[i].get(j, {}).items()])
               for i in range(L.dimension) for j in range(i))


def test_irreducible():
    for name, w in [("A1", (3,)), ("A2", (2, 1)), ("A3", (1, 1, 0)), ("B2", (1, 1)), ("B3", (0, 0, 1)), ("C3", (0, 0, 1)), ("D4", (0, 1, 0, 0)),
                    ("G2", (1, 1)), ("F4", (0, 0, 0, 1)), ("A2", (0, 0))]:
        R, V = RootSystem(name), highest_weight_representation(name, *w)
        assert V.dimension == R.representation_dimension(w) and V.weights() == R.weights(w), name
        assert has_the_brackets(V) and V.is_irreducible(), name
        if V.dimension < 30:
            for a, b in V.algebra._generators:
                x, y = V.algebra.basis()[a], V.algebra.basis()[b]
                close(V(x, orthonormal=True), V(y, orthonormal=True).T)
    for name, w in [("E6", (1, 0, 0, 0, 0, 0)), ("E7", (0, 0, 0, 0, 0, 0, 1))]:
        V = highest_weight_representation(name, *w)
        assert V.dimension == {"E6": 27, "E7": 56}[name] and V.weights() == RootSystem(name).weights(w)
    raises(ValueError, highest_weight_representation, "A2", 1)
    raises(ValueError, highest_weight_representation, "A2", 1, -1)
    raises(ValueError, highest_weight_representation, so(3), 1)


def test_operations():
    for L in (sl(3), sp(4), sp(2), sl(2)):
        R = L.root_system
        V, W = LieRepresentation(L), highest_weight_representation(L, *[1] * R.rank)
        first, second = list(V.decompose())[0], (1,) * R.rank
        assert (V * W).decompose() == R.tensor_product(first, second)
        for X in (V * W, V + W, V.dual(), V.symmetric_power(3), V.exterior_power(2), V ** 2, V ** 0, LieRepresentation.adjoint(L)):
            assert has_the_brackets(X)
            found = X.decompose()
            assert sum(m * R.representation_dimension(w) for w, m in found.items()) == X.dimension
            assert len(X.invariants()) == found.get((0,) * R.rank, 0)
            parts = X.parts()
            assert sorted(w for w, _ in parts) == sorted(w for w, m in found.items() for _ in range(m))
            together = Matrix([sum((list(P.entries[i]) for _, P in parts), []) for i in range(X.dimension)])
            assert rank(together) == together.shape[1] == X.dimension
        assert LieRepresentation.adjoint(L).decompose() == {R.adjoint_weight(): 1}
        assert list(V.dual().decompose()) == [R.dual_weight(first)]
    x = sl(3)
    V = LieRepresentation(x)
    g = V(x.basis()[0] + x.basis()[3])
    close(V.exterior_power(2).exp(x.basis()[0]), exterior_power(expm(x.basis()[0].matrix()), 2))
    assert g == (x.basis()[0] + x.basis()[3]).matrix()
    raises(ValueError, lambda: V * LieRepresentation(sl(3)))
    raises(ValueError, LieRepresentation, x, [Matrix.identity(3)] * 8)
    raises(ValueError, LieRepresentation(so(4)).weights)


def test_other_basis():
    """h_i that aren't diagonal."""
    L, S = sl(3), Matrix([[1, 1, 0], [0, 1, 1], [0, 0, 1]])
    V = LieRepresentation(L, [inverse(S) @ L.matrix(x) @ S for x in L.basis()])
    W = LieRepresentation(L)
    assert (V * V).weights() == (W * W).weights() and (V * V).decompose() == {(2, 0): 1, (0, 1): 1}
    for w, v in (V * V).highest_weight_vectors():
        assert all(abs(c) < 1e-40 for x in (L.basis()[a] for a, _ in L._generators) for c in (V * V)(x) @ v)


def test_real_groups():
    V = LieRepresentation(su(2))
    assert (V * V).dimension == 4 and has_the_brackets(V * V)
    raises(ValueError, V.invariants)
    assert len((LieRepresentation(so(3)) ** 3).invariants()) == 1                # the determinant


def test_root_system_numbers():
    for name, w, casimir, index, kind in [
            ("A1", (1,), "3/8", 1, "quaternionic"), ("A1", (2,), "1", 4, "real"), ("A2", (1, 0), "4/9", 1, "complex"), ("A2", (1, 1), "1", 6, "real"),
            ("E8", (0,) * 7 + (1,), "1", 60, "real"), ("E7", (0,) * 6 + (1,), "19/24", 12, "quaternionic"), ("E6", (1,) + (0,) * 5, "13/18", 6, "complex"),
            ("G2", (1, 0), "1/2", 2, "real"), ("C2", (1, 0), "5/12", 1, "quaternionic"), ("D5", (0, 0, 0, 0, 1), "45/64", 4, "complex")]:
        R = RootSystem(name)
        assert (repr(R.casimir(w)), R.dynkin_index(w), R.representation_type(w)) == (casimir, index, kind), name
    L = simple_lie_algebra("A2")
    V = highest_weight_representation(L, 1, 1)
    close(L.casimir([M for M in V.matrices()])[0, 0], 1)
    # a character is a trace on the torus
    G, R = MatrixGroup("SU(3)"), RootSystem("A2")
    t, s = Num("0.4"), Num("1.1")
    close(R.character((1, 0), [t, s]), G.torus(t, s - t).trace())
    close(R.character((1, 1), [0, 0]), 8)


def test_exponentials():
    L = upper_triangular_algebra(4, strict=True)
    b = L.basis()
    x, y = b[0] + 2 * b[3] - b[5] + b[1], b[3] - b[0] + 3 * b[5]
    close(expm(baker_campbell_hausdorff(x, y).matrix()), expm(x.matrix()) @ expm(y.matrix()))
    X, Y = Matrix([[1, 2], [I, -1]]) / 200, Matrix([[0, 1], [3, 1]]) / 200
    exact = logm(expm(X) @ expm(Y))
    off = [norm(baker_campbell_hausdorff(X, Y, n) - exact) for n in range(1, 9)]
    assert all(a > 5 * b for a, b in zip(off, off[1:])) and off[-1] < 1e-15
    raises(ValueError, baker_campbell_hausdorff, X, Y, 0)
    raises(ValueError, baker_campbell_hausdorff, sl(2).basis()[0], sl(2).basis()[1])
    raises(TypeError, baker_campbell_hausdorff, b[0], X)
    A, B, h = Matrix([[1, 2], [3, -1]]), Matrix([[0, 1], [I, 2]]), Num(10) ** -15
    close(expm_derivative(A, B), (expm(A + B * h) - expm(A - B * h)) / (2 * h), 25)
    close(expm_derivative(A, A), expm(A) @ A)


def test_kinds():
    for name, kind in {"SO(3)": "A1", "SO(4)": "A1 + A1", "SO(5)": "B2", "SO(6)": "A3", "SO(7)": "B3", "SU(4)": "A3", "USp(4)": "B2",
                       "SO+(1,3)": "A1 + A1", "SU(2,1)": "A2", "SL(2,C)": "A1 + A1"}.items():
        assert classify_lie_algebra(MatrixGroup(name).lie_algebra()) == kind, name
    for name in ("G2", "B3", "C3", "D4"):
        L = simple_lie_algebra(name)
        L.root_system = None                       # so that it has to look at the roots
        assert classify_lie_algebra(L) == name
    raises(ValueError, classify_lie_algebra, gl(2))
    raises(ValueError, classify_lie_algebra, heisenberg_algebra())


def test_compact_form():
    for name in ("A1", "A2", "B2", "C3", "D4", "G2", "F4"):
        L = compact_form(name)
        assert L.dimension == RootSystem(name).dimension()
        if L.dimension < 30:
            L._jacobi()
            assert (-L.killing_form()).is_positive_definite(), name
    assert classify_lie_algebra(compact_form("G2")) == "G2"


def test_branching():
    for name, w, node, extended, right in [
            ("A4", (1, 0, 0, 0), 3, False, "<A2 x A1 x U(1): (3, 1)[2] + (1, 2)[-3]>"),
            ("E8", (0,) * 7 + (1,), 1, True, "<D8: (128) + (120)>"),
            ("E8", (0,) * 7 + (1,), 2, True, "<A8: (84) + (84*) + (80)>"),
            ("E6", (1, 0, 0, 0, 0, 0), 4, True, None), ("E7", (0,) * 6 + (1,), 7, False, None), ("G2", (1, 0), 1, True, "<A2: (3) + (3*) + (1)>"),
            ("G2", (0, 1), 2, True, None), ("F4", (0, 0, 0, 1), 1, True, None), ("B4", (0, 0, 0, 1), 4, True, None), ("C3", (1, 0, 0), 1, True, None),
            ("A1", (2,), 1, False, "<U(1): [2] + [0] + [-2]>"), ("A2", (3, 1), 2, False, None)]:
        b = branching_rule(name, w, remove=node, extended=extended)
        assert b.dimension() == RootSystem(name).representation_dimension(w), name
        assert right in (None, repr(b)), b
    raises(ValueError, branching_rule, "A2", (1, 0), 3)


def test_coxeter_plane():
    for name in ("A2", "G2", "B3", "F4", "E6", "E8"):
        R = RootSystem(name)
        points = coxeter_plane(name)
        assert sum(points.values()) == len(R.roots())
        h = R.coxeter_number()                     # it stays the same after a turn by 360/h degrees
        c, s = cos(2 * pi() / h), sin(2 * pi() / h)

        def key(x, y):
            return tuple(int(round(z * 10 ** 20)) for z in (x, y))
        assert {key(c * x - s * y, s * x + c * y) for x, y in points} == {key(x, y) for x, y in points}, name
    points = list(coxeter_plane("G2"))             # with rank 2 nothing is lost
    close(sorted({round(x ** 2 + y ** 2, 40) for x, y in points}), [Num(2) / 3, 2], 38)
    assert max(coxeter_plane("A2", 1, 1).values()) == 2


def test_method_examples():
    method_examples(LieRepresentation, Branching, RootSystem)


if __name__ == "__main__":
    run(globals())
