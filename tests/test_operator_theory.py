"""Checks operator theory: norms, spectra and determinants that are known exactly, and what theorems promise.

Run: python tests/test_operator_theory.py [names of tests] [--python]
"""

from checks import close, method_examples, raises, run
from ashmath import *

A = Matrix([[1, 2 + I, 0], [3, -1, 1], [0, 2, I]])


def test_norms():
    s = singular_values(A)
    close(sum(x**2 for x in s), schatten_norm(A, 2) ** 2)
    close(operator_norm(A), s[0])
    close(schatten_norm(A, 1), sum(s))
    close(operator_norm(A, 1), max(sum(abs(A[i, j]) for i in range(3)) for j in range(3)))
    close(operator_norm([[3, 0], [0, 4]], 3), 4, 30)
    close(operator_norm([[1, 0], [0, 1]], inf, 2), sqrt(2))
    raises(ValueError, operator_norm, A, 0.5)
    assert singular_values([[1, 1], [1, 1]])[1] == 0
    close(sum(singular_values([[1, 2, 3], [4, 5, 6]])[k] ** 2 for k in range(2)), 91)


def test_numerical_range():
    W = numerical_range(A)
    assert all(v in W for v in eigenvalues(A))
    assert operator_norm(A) / 2 <= W.radius() <= operator_norm(A)
    close(numerical_range([[0, 2], [0, 0]]).radius(), 1, 15)
    # an ellipse with the eigenvalues as foci
    z = numerical_range([[1, 1], [0, -1]]).boundary(4)
    close(z, [sqrt(5) / 2, I / 2, -sqrt(5) / 2, -I / 2], 40)


def test_parts_of_matrices():
    U, P = polar_decomposition(A)
    close(U @ P, A)
    assert U.is_unitary() and "positive" in operator_properties(P)
    U, P = polar_decomposition([[0, 2], [0, 0]])
    close(U, Matrix([[0, 1], [0, 0]]))
    close(P, Matrix([[0, 0], [0, 2]]))
    T = A * (1 / (operator_norm(A) + 1))
    V = unitary_dilation(T, 3)
    assert V.is_unitary()
    close(Matrix([[(V**3)[i, j] for j in range(3)] for i in range(3)]), T**3, 44)
    raises(ValueError, unitary_dilation, A)
    H = A + A.H
    assert cayley_transform(H).is_unitary()
    X = Matrix([[1, 1, 0], [0, 0, 1], [0, 0, 0]])
    D = drazin_inverse(X)
    close(D @ X, X @ D)
    close(D @ X @ D, D)
    close(X @ X @ X @ D, X @ X)
    X = solve_sylvester(A, [[5, 1], [0, 6]], [[1, 2], [3, 4], [5, 6]])
    close(A @ X - X @ Matrix([[5, 1], [0, 6]]), Matrix([[1, 2], [3, 4], [5, 6]]), 43)
    raises(ZeroDivisionError, solve_sylvester, [[1]], [[1]], [[1]])
    B, C = Matrix([[2, 1], [1, 2]]), Matrix([[1, 0], [0, 5]])
    G = geometric_mean(B, C)
    close(G, geometric_mean(C, B), 40)
    close(G @ inverse(B) @ G, C, 40)                   # Riccati's equation


def test_commutant():
    assert len(commutant(Matrix([[1, 1], [0, 1]]))) == 2
    for X in commutant(A):
        close(A @ X, X @ A)
    assert len(commutant(Matrix.identity(2))) == 4


def test_deficiency_indices():
    assert deficiency_indices([0, 1]) == (0, 0)
    assert deficiency_indices([0, 1], "(0, inf)") == (1, 0)
    assert deficiency_indices([0, 1], "(-inf, 0)") == (0, 1)
    assert deficiency_indices([1, 0, 1], "(0, inf)") == (1, 1)
    assert deficiency_indices([0, 0, 0, 1], "(0, inf)") in ((1, 2), (2, 1))
    raises(ValueError, deficiency_indices, [3])


def test_sequences():
    S, a = shift_operator(), annihilation_operator()
    assert (S.H * S).agrees_with(1) and not (S * S.H).agrees_with(1)
    assert commutator(a, a.H).agrees_with(1)
    T = 2 * S - S.H / 3 + I
    M = T.matrix(6)
    close(T.H.matrix(6), M.H)
    close(T([1, 2, 3])[:3], list(M @ Vector(1, 2, 3, 0, 0, 0))[:3])
    close(T(lambda n: Num(1) / (n + 1))(4), sum(M[4, j] / (j + 1) for j in range(6)))
    assert 1.9 < SequenceOperator({0: 1, 1: 1}).norm(20) < 2
    U = shift_operator(two_sided=True)
    assert (U * U.H).agrees_with(1)
    close(weighted_shift(lambda n: 1 / (n + 1)).hilbert_schmidt_norm() ** 2, pi() ** 2 / 6, 40)
    raises(ValueError, lambda: S + SequenceOperator({0: lambda n: n}, two_sided=True))


def test_toeplitz():
    T = toeplitz_operator({-1: 1, 0: "-2.5", 1: 1})
    assert T.index() == 0 and T.is_invertible() and not T.in_spectrum(0) and T.in_spectrum(-3)
    assert toeplitz_operator({2: 1, 0: "0.1"}).index() == -2 == fredholm_index(shift_operator() ** 2)
    raises(ValueError, toeplitz_operator({1: 1, 0: 1}).index)
    G, E = T.szego_limit()
    close(T.determinant(60) / (E * G**60), 1, 30)
    close(toeplitz_operator({1: 1, -1: 2}).norm(), 3, 20)
    # products: only sometimes a Toeplitz operator again
    a, b = toeplitz_operator({1: 1}), toeplitz_operator({-1: 1})
    assert isinstance(b * a, ToeplitzOperator) and not isinstance(a * b, ToeplitzOperator)
    close(hankel_matrix([1, 2, 3])[1, 1], 3)


def test_functions():
    x, D, p = position_operator(), derivative_operator(), momentum_operator()
    assert commutator(D, x).agrees_with(1) and commutator(x, p).agrees_with(I)
    f = UnknownFunction("f")
    assert commutator(D, x)(f).text == "f(x)"
    energy = p**2 / 2 + x**2 / 2
    close(energy.eigenvalue_of(lambda x: exp(-x**2 / 2)), 0.5, 12)
    assert energy.eigenvalue_of(cos) is None
    assert (translation_operator(2).H * translation_operator(2)).agrees_with(1)
    assert (dilation_operator(3).H * dilation_operator(3)).agrees_with(1)
    close((D * volterra_operator())(cos)(1), cos(1), 13)
    # D on the first three normed Legendre polynomials
    basis = [lambda x: 1 / sqrt(2), lambda x: sqrt(Num(3) / 2) * x]
    close(D.matrix_in(basis, LebesgueSpace(2, "[-1, 1]")), Matrix([[0, sqrt(3)], [0, 0]]), 12)
    raises(ValueError, lambda: composition_operator(sin).H)


def test_integral_operators():
    K = IntegralOperator(lambda s, t: min(s, t))
    close(K.eigenvalues(3), [4 / ((2 * k + 1) * pi()) ** 2 for k in range(3)], 14)
    close(K.determinant(-1), cosh(1), 10)
    v, f = K.eigenfunctions(1)[0]
    close(f(0.4), sqrt(2) * sin(pi() * Num("0.2")), 13)
    V = IntegralOperator(lambda s, t: 1, volterra=True)
    close(V.norm(), 2 / pi(), 14)
    assert V.eigenvalues() == [] and V.determinant(5) == 1
    close(V.solve(lambda s: 1)(0.5), exp(0.5), 13)


def test_integral_equations():
    K = IntegralOperator(lambda s, t: s * t)
    close(K.solve(lambda s: s)(0.5), 0.75, 14)
    raises(ZeroDivisionError, K.solve, lambda s: s, 3)          # 1/3 is an eigenvalue
    close(IntegralOperator(lambda s, t: exp(s - t)).eigenvalues(2), [1, 0], 14)
    close(IntegralOperator(lambda s, t: s - 2 * t).trace(), Num(-1) / 2, 14)
    close(K(lambda t: t)(0.5), Num(1) / 6, 14)
    raises(ValueError, IntegralOperator(lambda s, t: exp(-s - t), "(0, inf)").eigenvalues)


def test_sturm_liouville():
    close(SturmLiouvilleOperator(on=(0, pi())).eigenvalues(3), [1, 4, 9], 14)
    bessel = SturmLiouvilleOperator(lambda x: x, 0, lambda x: x, left="neumann")
    close(sqrt(bessel.eigenvalues(1)[0]), "2.404825557695773", 14)
    robin = SturmLiouvilleOperator(on="[0, 1]", right=(1, 1))
    k = sqrt(robin.eigenvalues(1)[0])
    close(tan(k), -k, 13)
    u, G = robin.solve(lambda x: x), robin.green_function()
    parts = [integral(a, b, lambda t: G(0.4, t) * t, precision=10) for a, b in ((0, 0.4), (0.4, 1))]
    close(u(0.4), sum(parts), 9)
    close(robin(lambda x: x**3)(2), -12)
    raises(ZeroDivisionError, SturmLiouvilleOperator(on=(0, pi())).solve, sin, 1)
    close(SturmLiouvilleOperator(on=(0, pi()), periodic="anti").eigenvalues(2), [1, 1], 13)


def test_schrodinger():
    H = SchrodingerOperator(lambda x: x**4)
    close(H.eigenvalues(1), ["1.0603620904842"], 11)
    raises(ValueError, SchrodingerOperator(lambda x: -x**2).eigenvalues, 1)


def test_schrodinger_wells():
    well = SchrodingerOperator(lambda x: -2 / cosh(x) ** 2)
    close(well.eigenvalues(4), [-1], 11)                          # one, as it lets all waves through


def test_hydrogen():
    atom = SchrodingerOperator(lambda r: -1 / r, "(0, inf)", kinetic="0.5")
    close(atom.eigenvalues(2), [Num(-1) / 2, Num(-1) / 8], 11)
    close(atom.eigenfunctions(1)[0][1](1), 2 * exp(-1), 11)


def test_examples_of_methods():
    method_examples(NumericalRange, SequenceOperator, ToeplitzOperator, LaurentOperator, FunctionOperator, IntegralOperator)


if __name__ == "__main__":
    run(globals())
