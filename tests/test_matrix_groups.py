"""Checks matrix groups, ways to split matrices, and double covers: python tests/test_matrix_groups.py

Dimensions are compared with those of the Lie algebras, random elements with the rules of their groups, and averages with numbers from character theory."""

from checks import close, method_examples, raises, run
from ashmath import *

NAMES = ("GL(3) GL(2,C) SL(3) SL(2,C) O(3) SO(3) SO(4) O(3,C) SO(3,C) O(1,3) SO(1,3) SO+(1,3) SO+(2,2) U(3) SU(3) U(2,1) SU(2,1) "
         "Sp(4) Sp(2,C) USp(4) E(3) SE(3) SE(2)").split()
TINY = ["O(1)", "SO(1)", "SO(2)", "SU(1)", "SL(1)", "U(1)", "GL(1)", "O(1,1)", "E(1)"]


def test_groups():
    set_seed(5)
    for name in NAMES + TINY:
        G = MatrixGroup(name)
        L = G.lie_algebra()
        assert G.dimension == L.dimension == len(G._algebra_matrices()), name
        A, B = G.random(), G.random()
        assert A in G and A @ B in G and inverse(A) in G and G.identity() in G, name
        if G.dimension:
            close(G.adjoint(A) @ G.adjoint(B), G.adjoint(A @ B), 38)
            X = L.matrix(L.basis()[-1])
            assert G.exp(X * Num("0.3")) in G and G.exp(L.basis()[0]) in G
            x = [Num(k) - 1 for k in range(G.dimension)]
            total = sum((L.matrix(b) * c for b, c in zip(L.basis(), x)), Matrix.zeros(G.n))
            close(G.coordinates(total), x)
        if G.pieces > 1 and G._kind not in ("E",):
            assert all(p * q == r for p, q, r in zip(G.piece(A), G.piece(B), G.piece(A @ B))), name


def test_names():
    for wrong in ("SO", "SU(0)", "Sp(3)", "U(2,C)", "GL(2,1)", "X(3)", "E(2,1)"):
        raises(ValueError, MatrixGroup, wrong)
    assert MatrixGroup(" SO( 3 ) ") == MatrixGroup("SO(3)") == MatrixGroup("SO+(3)") != MatrixGroup("O(3)")
    assert MatrixGroup("SO(3)").problem([[1, 0], [0, 1]]) == "it isn't 3 x 3"
    assert MatrixGroup("SO(2)").problem([[1, I], [0, 1]]) == "it isn't real"
    assert Matrix.diagonal([-1, -1, 1, 1]) in MatrixGroup("SO(1,3)") and Matrix.diagonal([-1, -1, 1, 1]) not in MatrixGroup("SO+(1,3)")
    assert Matrix.zeros(2) not in MatrixGroup("GL(2)")
    assert "text" not in MatrixGroup("GL(2)")


def test_facts():
    facts = {"SO(3)": ("1", "C2", True), "SO(4)": ("C2", "C2", True), "SU(4)": ("C4", "0", True), "SL(2)": ("C2", "ZZ", False),
             "SO+(1,3)": ("1", "C2", False), "SO+(2,4)": ("C2", "ZZ x C2", False), "U(2)": ("U(1)", "ZZ", True), "USp(6)": ("C2", "0", True),
             "Sp(4)": ("C2", "ZZ", False), "SL(3,C)": ("C3", "0", False), "SO(2)": ("SO(2)", "ZZ", True)}
    for name, right in facts.items():
        G = MatrixGroup(name)
        assert (G.center(), G.fundamental_group(), G.is_compact()) == right, name
    for name, root in {"SU(3)": "A2", "SO(7)": "B3", "SO(8)": "D4", "Sp(6)": "C3", "SO+(1,2)": "A1"}.items():
        R = MatrixGroup(name).root_system()
        assert R.name == root and R.rank == MatrixGroup(name).rank and R.dimension() == MatrixGroup(name).dimension
    raises(ValueError, MatrixGroup("SO(4)").root_system)


def test_logarithms():
    set_seed(2)
    for name in ("SO(3)", "SO(5)", "U(3)", "SU(3)", "USp(4)", "SE(3)"):
        G = MatrixGroup(name)
        for _ in range(3):
            A = G.random()
            close(G.exp(G.log(A)), A, 42)
    # eigenvalues -1, where the usual logarithm is not in the group's Lie algebra
    for name, values in {"SO(5)": [-1, -1, 1, -1, -1], "SU(3)": [-1, 1, -1], "SU(2)": [-1, -1], "USp(4)": [-1, -1, -1, -1],
                         "SE(2)": [-1, -1, 1], "U(2)": [-1, -1]}.items():
        G, A = MatrixGroup(name), Matrix.diagonal(values)
        close(G.exp(G.log(A)), A, 42)
        if name != "SE(2)":
            B = G.random()
            A = B @ A @ inverse(B)
            close(G.exp(G.log(A)), A, 40)
    w = exp(2 * pi() * I / 3)
    close(MatrixGroup("SU(3)").exp(MatrixGroup("SU(3)").log(Matrix.identity(3) * w)), Matrix.identity(3) * w)
    raises(ValueError, MatrixGroup("SL(2)").log, [[-1, 1], [0, -1]])
    raises(ValueError, MatrixGroup("O(3)").log, -Matrix.identity(3))
    raises(ValueError, MatrixGroup("SO(3)").log, Matrix.identity(3) * 2)
    raises(ValueError, MatrixGroup("SO(3)").exp, Matrix.identity(3))


def test_averages():
    trace = Matrix.trace
    for name, power, right in [
            ("SU(2)", 4, 2), ("SU(2)", 6, 5), ("SU(3)", 3, 1), ("SO(3)", 2, 1), ("SO(3)", 3, 1), ("SO(3)", 4, 3), ("O(3)", 3, 0), ("O(3)", 4, 3),
            ("SO(4)", 4, 4), ("O(4)", 4, 3), ("SO(2)", 2, 2), ("O(2)", 2, 1), ("USp(4)", 4, 3), ("O(1)", 1, 0), ("SU(1)", 3, 1), ("U(1)", 30, 0)]:
        close(MatrixGroup(name).average(lambda A: trace(A) ** power), right, 40)
    close(MatrixGroup("U(2)").average(lambda A: abs(trace(A)) ** 6), 5, 40)         # permutations of 3 without a longer increasing part than 2
    close(MatrixGroup("SU(2)").average(lambda A: exp(trace(A))), besseli(1, 2), 14)
    R = RootSystem("A1")                                                           # characters are orthonormal
    for m in range(3):
        for n in range(3):
            def both(A):
                t = [acos(max(min(trace(A).real / 2, 1), -1))]
                return R.character((m,), t) * R.character((n,), t)
            close(MatrixGroup("SU(2)").average(both), int(m == n), 14)
    raises(ValueError, MatrixGroup("SL(2)").average, trace)


def test_random_is_even():
    """The average over random elements must come close to the exact one."""
    set_seed(7)
    for name, right in {"SO(3)": 1, "U(2)": 1, "USp(2)": 1, "SU(2)": 1, "O(2)": 1}.items():
        G = MatrixGroup(name)
        found = sum(abs(G.random().trace()) ** 2 for _ in range(300)) / 300
        assert abs(found - right) < 0.35, f"{name}: {found}"


def test_nearest():
    set_seed(3)
    for name in ("O(3)", "SO(3)", "U(3)", "USp(4)"):
        G = MatrixGroup(name)
        A = G.random()
        close(G.nearest(A), A, 40)
        noise = MatrixGroup("GL(3)").random() if G.n == 3 else MatrixGroup("GL(4)").random()
        B = A + noise * Num("0.3")
        best = G.nearest(B)
        assert best in G
        for _ in range(20):
            other = best @ G.exp(sum((X * c for X, c in zip(G._basis(), normal_sample(G.dimension, 0, 0.1))), Matrix.zeros(G.n)))
            assert norm(best - B, "fro") <= norm(other - B, "fro")
    assert MatrixGroup("SO(3)").nearest(Matrix.zeros(3)) in MatrixGroup("SO(3)")
    raises(ValueError, MatrixGroup("SU(3)").nearest, Matrix.identity(3))


def test_own_form():
    G = MatrixGroup.of_form([[2, 1], [1, 3]])
    assert G.dimension == 1 and G.random() in G and not G.random() == G.identity()
    H = MatrixGroup.of_form(Matrix.diagonal([1, 1, -1]), conjugate=True, special=True)
    assert H.dimension == MatrixGroup("SU(2,1)").dimension and MatrixGroup("SU(2,1)").random() in H
    raises(ValueError, MatrixGroup.of_form, [[1, 2]])


def test_splitting():
    set_seed(4)
    for name in ("GL(4)", "GL(3,C)", "SL(3)"):
        G = MatrixGroup(name)
        A = G.random()
        n = G.n
        K, P = polar_decomposition(A)
        close(K @ P, A, 42)
        assert K.is_unitary() and P.is_positive_definite()
        K, D, N = iwasawa_decomposition(A)
        close(K @ D @ N, A, 42)
        assert K.is_unitary() and D.is_diagonal() and N.is_upper_triangular() and all(D[i, i] > 0 and N[i, i] == 1 for i in range(n))
        U, M, V = bruhat_decomposition(A)
        close(U @ M @ V, A, 40)
        assert all(U[i, i] == V[i, i] == 1 for i in range(n)) and U.is_upper_triangular() and V.is_upper_triangular()
        assert all(sum(bool(c) for c in line) == 1 for line in M.entries + M.T.entries)
    W = Matrix([[0, 0, 2], [3, 0, 0], [0, 5, 0]])
    U, M, V = bruhat_decomposition(Matrix([[1, 4, 2], [0, 1, 1], [0, 0, 1]]) @ W @ Matrix([[1, 0, 7], [0, 1, 2], [0, 0, 1]]))
    close(M, W)
    for name in ("SO(3)", "U(2)", "SO+(1,2)", "Sp(2)"):           # inside of the group
        G = MatrixGroup(name)
        X = sum((B / 5 for B in G._basis()), Matrix.zeros(G.n))
        A = cayley_rotation(X)
        assert A in G
        close(cayley_rotation(A), X, 42)
    A = MatrixGroup("SO+(1,3)").random()
    assert all(part in MatrixGroup("SO+(1,3)") for part in polar_decomposition(A))
    for f in (iwasawa_decomposition, bruhat_decomposition):
        raises(ValueError, f, [[1, 2], [2, 4]])
    raises(ValueError, cayley_rotation, -Matrix.identity(2))


def test_double_covers():
    set_seed(6)
    G, H = MatrixGroup("SL(2,C)"), MatrixGroup("SO+(1,3)")
    for _ in range(4):
        A, B = G.random(), G.random()
        L = lorentz_from_sl2(A)
        assert L in H
        close(L @ lorentz_from_sl2(B), lorentz_from_sl2(A @ B), 38)
        back = sl2_from_lorentz(L)
        close(back if abs(back[0, 0] - A[0, 0]) < 1e-30 else -back, A, 38)
        U, V = MatrixGroup("SU(2)").random(), MatrixGroup("SU(2)").random()
        close(rotation_from_su2(U) @ rotation_from_su2(V), rotation_from_su2(U @ V))
    for k in range(3):                                            # half turns, where the trace is 0
        R = Matrix.diagonal([1 if i == k else -1 for i in range(3)])
        assert sl2_from_lorentz(R) in MatrixGroup("SU(2)")
        close(rotation_from_su2(sl2_from_lorentz(R)), R)
    t = Num("0.7")
    for k, S in enumerate(([[0, 1], [1, 0]], [[0, -I], [I, 0]], [[1, 0], [0, -1]])):
        axis = [int(i == k) for i in range(3)]
        close(rotation_from_su2(expm(Matrix(S) * (-I * t / 2))) @ Vector(1, 2, 3), rotation_quaternion(axis, t).rotate([1, 2, 3]))
    raises(ValueError, sl2_from_lorentz, Matrix.diagonal([-1, 1, 1, 1]))
    raises(ValueError, sl2_from_lorentz, -Matrix.identity(3))
    raises(ValueError, lorentz_from_sl2, [[1, 0], [0, 2]])
    raises(ValueError, rotation_from_su2, [[2, 0], [0, "0.5"]])


def test_method_examples():
    method_examples(MatrixGroup)


if __name__ == "__main__":
    run(globals())
