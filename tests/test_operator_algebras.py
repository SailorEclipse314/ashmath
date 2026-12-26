"""Checks Banach algebras and C*-algebras: their relations, and what theorems promise.

Run: python tests/test_operator_algebras.py [names of tests] [--python]
"""

from checks import close, method_examples, raises, run
from ashmath import *


def test_wiener():
    f = WienerFunction({0: 3, 1: 1, -2: I})
    assert (f * f.inverse() - 1).norm() < Num("1e-35")
    assert (f * f).norm() <= f.norm() ** 2
    close(f.function(exp)(I), exp(f(I)), 35)
    close(f.H(I), f(I).conjugate())
    raises(ZeroDivisionError, WienerFunction({0: 1, 1: 1}).inverse)
    assert WienerFunction({1: 2, 0: 1}).winding_number() == 1
    f = WienerFunction({0: 1, 1: 1, 2: -1})                        # Gelfand's formula
    r = f.spectral_radius()
    close(r, sqrt(5), 15)
    assert r < (f**30).norm() ** (Num(1) / 30) < r * Num("1.1")


def test_group_algebras():
    G = symmetric_group(3)
    A = GroupAlgebra(G)
    assert A.blocks() == [1, 1, 2] and not A.is_commutative()
    P = A.central_projections()
    assert sum(P) == 1 and all(p * p == p and p.H == p for p in P) and P[0] * P[2] == 0
    x = A({g: k for k, g in enumerate(G)}) + I
    close((x * x.H).operator_norm(), x.operator_norm() ** 2, 40)
    close(x.matrix() @ x.matrix(), (x * x).matrix())
    assert x.operator_norm() <= x.norm()


def test_matrix_algebras():
    A = MatrixAlgebra(Matrix([[1, 0], [0, 0]]), Matrix([[0, 1], [0, 0]]))
    assert A.dimension == 3 and len(A.radical()) == 1 and Matrix([[0, 0], [1, 0]]) not in A
    raises(ValueError, A.characters)
    X = Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    B = MatrixAlgebra(X)
    w = exp(2 * pi() * I / 3)
    close(sorted(B.gelfand_transform(X), key=lambda v: (round(v.real, 9), v.imag)), [w.conjugate(), w, 1])
    close(B.gelfand_transform(X @ X), [v**2 for v in B.gelfand_transform(X)])
    assert MatrixAlgebra(Matrix([[1, 1], [0, 1]])).commutant().dimension == 2
    close(neumann_series([[0.5, 0.25], [0.1, 0.5]]), inverse(Matrix([[0.5, -0.25], [-0.1, 0.5]])), 44)
    raises(ArithmeticError, neumann_series, [[1, 0], [0, 0]])


def test_cstar_algebras():
    A = CStarAlgebra(Matrix([[0, 1, 0], [0, 0, 0], [0, 0, 5]]))
    assert A.describe() == "M_2(C) + C" and A.bicommutant().dimension == 5 and not A.is_factor()
    X = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    E = A.conditional_expectation(X)
    assert E in A
    close(E, Matrix([[1, 2, 0], [4, 5, 0], [0, 0, 9]]))
    assert A.k_theory() == (2, [2, 1], 0)
    assert A.rank_vector(Matrix([[1, 0, 0], [0, 0, 0], [0, 0, 1]])) == [1, 1]
    twice = CStarAlgebra(kron([[0, 1], [0, 0]], [[1, 0], [0, 1]]))
    assert twice.blocks() == [(2, 2)] and twice.commutant().blocks() == [(2, 2)] and twice.is_factor()
    v = projection_equivalence([[1, 0], [0, 0]], [[0.5, 0.5], [0.5, 0.5]])
    close(v.H @ v, Matrix([[1, 0], [0, 0]]))
    close(v @ v.H, Matrix([[0.5, 0.5], [0.5, 0.5]]))


def test_states():
    rho = State([[0.5, 0.25], [0.25, 0.5]])
    X, Y = Matrix([[1, 2], [3, 4 + I]]), Matrix([[0, 1], [2, 0]])
    r = rho.gns()
    v = r.cyclic_vector
    image = r(X) @ v
    close(sum(a.conjugate() * b for a, b in zip(v, image)), rho(X))
    close(r(X @ Y), r(X) @ r(Y))
    close(r(X.H), r(X).H)
    assert r.dimension == 4 and not r.is_irreducible()
    assert State([1, I]).gns().is_irreducible()
    close(State([[0.5, 0], [0, 0.5]]).relative_entropy(State([[0.25, 0], [0, 0.75]])), ln(4 / sqrt(3)) - ln(2), 40)
    one, two = State([1, 0]), State([1, 1])
    close([one.fidelity(two), one.distance(two)], [1 / sqrt(2), 1 / sqrt(2)], 40)
    raises(ValueError, State, [[1, 0], [0, 1]])
    raises(ValueError, State, [[2, 0], [0, -1]])


def test_temperature():
    H = Matrix([[0, 1], [1, 2]])
    s = gibbs_state(H, 0.7)
    A, B = Matrix([[1, 2], [3, 4]]), Matrix([[0, I], [1, 5]])
    U = expm(H * Num("-0.7"))
    close(s(A @ B), s(B @ U @ A @ inverse(U)), 40)                 # Kubo, Martin and Schwinger
    close(s(s.modular_flow(A, 2)), s(A), 40)


def test_positive_maps():
    f = amplitude_damping_map(0.3)
    assert f.is_trace_preserving() and not f.is_unital() and f.H.is_unital()
    X = Matrix([[1, 2 + I], [3, 4]])
    g = CompletelyPositiveMap.from_choi(f.choi(), 2)
    close(g(X), f(X))
    V = f.stinespring()
    close(V.H @ V, Matrix.identity(2))
    close(partial_trace(V @ X @ V.H, [2, 2], 1), f(X))
    h = depolarizing_map(0.5) @ f
    close(h(X), depolarizing_map(0.5)(f(X)))
    s = h.invariant_state()
    close(h(s).density, s.density, 40)
    raises(ValueError, CompletelyPositiveMap.from_function, lambda X: X.T, 2)
    bell = State([1, 0, 0, 1])
    close(bell.reduced([2, 2], 0).entropy(), ln(2), 40)


def test_cuntz():
    A = CuntzAlgebra(3)
    S = A.generators()
    for i in range(3):
        for j in range(3):
            assert S[i].H * S[j] == int(i == j)
    assert sum(s * s.H for s in S) == 1
    x = S[0] * S[1].H + 2 * S[2] - I
    assert (x * x.H).H == x * x.H and (x * x) * x == x * (x * x)
    close((S[0] * S[0].H).state(), Num(1) / 3)
    assert x.core_part() == S[0] * S[1].H - I
    raises(ValueError, lambda: S[0] + CuntzAlgebra(2).generators()[0])


def test_rotations():
    A = RotationAlgebra("2/5")
    U, V = A.generators()
    x, y = U + 2 * V.H * U + I, V**2 - U
    close((x * y).matrix(1, 2), x.matrix(1, 2) @ y.matrix(1, 2))
    close(x.H.matrix(1, 2), x.matrix(1, 2).H)
    close((x * y).trace(), (y * x).trace())
    assert (x * y).derivative(1) == x.derivative(1) * y + x * y.derivative(1)
    bands = A.bands()
    assert len(bands) == 5
    for s, t in ((0, 0), (1, 2), ("0.3", 5)):
        for v in eigenvalues(A.harper().matrix(s, t)):
            assert any(a - TEN <= v.real <= b + TEN for a, b in bands)
    close(RotationAlgebra("1/2").harper().norm(), 2 * sqrt(2), 11)
    irrational = RotationAlgebra(golden_ratio() - 1)
    U, V = irrational.generators()
    assert U * V != V * U and (U * V) * (U * V).H == 1


TEN = Num(10) ** -40


def test_limits():
    F = BratteliDiagram([[1, 1], [1, 0]])
    close(F.growth(), golden_ratio())
    for n in (0, 1, 4):
        close(sum(a * b for a, b in zip(F.trace(n), F.sizes(n))), 1)
        small, large, step = F.trace(n), F.trace(n + 1), F.step(n)
        close(small, [sum(step[i][j] * large[i] for i in range(2)) for j in range(2)])       # it fits the arrows
    assert car_algebra(3).sizes(3) == [27] and not BratteliDiagram([[1, 0], [1, 1]]).is_simple()


def test_examples_of_methods():
    method_examples(WienerFunction, GroupAlgebra, CStarAlgebra, State, CompletelyPositiveMap, RotationAlgebra, BratteliDiagram)


if __name__ == "__main__":
    run(globals())
