"""Checks spectral theory: spectra that are known exactly, and what theorems promise.

Run: python tests/test_spectral_theory.py [names of tests] [--python]
"""

from checks import close, method_examples, raises, run
from ashmath import *

H = Matrix([[2, 1 - I, 0], [1 + I, -1, 3], [0, 3, 1]])


def test_spectral_theorem():
    D = spectral_decomposition(H)
    one, total = Matrix.zeros(3), Matrix.zeros(3)
    for v, P in zip(D.values, D.projections):
        close(P @ P, P)
        one, total = one + P, total + P * v
    close(one, Matrix.identity(3))
    close(total, H)
    close(D.function(exp), expm(H), 42)
    x = [1, 2, 0]
    mu = D.measure(x)
    close([mu.total(), mu.integral(lambda t: t)], [5, rayleigh_quotient(H, x) * 5], 14)
    assert D.is_cyclic([1, 2, 0]) and spectral_decomposition(Matrix.identity(3)).multiplicities == [3]
    raises(ValueError, spectral_decomposition, [[1, 1], [0, 1]])
    turn = spectral_decomposition([[0, -1], [1, 0]])
    close(turn.values, [I, -I])


def test_functions_of_matrices():
    for A in ([[2, 1, 0], [0, 2, 1], [0, 0, 2]], [[1, 2], [3, 4]], [[1, 1, 0], [0, 1, 0], [0, 0, 5]]):
        close(functional_calculus(A, exp), expm(A), 38)
    R = functional_calculus([[1, 2], [3, 4]], sqrt)
    close(R @ R, Matrix([[1, 2], [3, 4]]), 44)


def test_resolvents():
    z, w = 2 + I, Num(1) / 2
    A = Matrix([[1, 5], [0, 3]])
    close(resolvent(A, z) - resolvent(A, w), resolvent(A, z) @ resolvent(A, w) * (z - w))
    close(resolvent_norm(A, z), operator_norm(resolvent(A, z)), 40)
    assert resolvent_norm(A, 3) == inf
    P = riesz_projection([[1, 1, 0], [0, 1, 0], [0, 1, 5]], 1)
    close(P @ P, P)
    assert P.rank() == 2
    raises(ValueError, riesz_projection, A, 0, 1)
    S = pseudospectrum([[-1, 100], [0, -2]], 0.1)
    a = S.abscissa()
    assert a + Num("1e-6") not in S and a - Num("1e-6") in S       # the farthest point is on the real line here
    close(pseudospectrum([[1, 0], [0, 2 * I]], 0.5).abscissa(), 1.5, 7)


def test_where_eigenvalues_are():
    A = Matrix([[10, 1, 0], [1, 5, 0.5], [0, 0.5, 1]])
    disks = gershgorin_disks(A)
    for v in eigenvalues(A):
        assert any(abs(v - c) <= r for c, r in disks)
    B = A + H
    assert spectral_distance(A, B) <= operator_norm(H)
    t = Num("0.001")
    series = perturbation_series(A, H, 6)
    exact = sorted((v.real for v in eigenvalues(A + H * t)), reverse=True)
    close([sum(c * t**k for k, c in enumerate(s)) for s in series], exact, 17)
    a, b, Q = lanczos(H, [1, 0, 0])
    T = Q.H @ H @ Q
    close([T[k, k] for k in range(3)], a)
    close([abs(T[k, k + 1]) for k in range(2)], b)
    X, Y = Matrix([[0, 1], [1, 0]]), Matrix([[2, 3], [3, 2]])
    close([list(p) for p in joint_spectrum(X, Y)], [[1, 5], [-1, -1]])
    raises(ValueError, joint_spectrum, X, Matrix([[1, 0], [0, 2]]))


def test_jacobi():
    J = JacobiOperator(1)
    close(J.density(0.5), sqrt(4 - 0.25) / (2 * pi()), 40)
    close(J.moments(8)[::2], [1, 1, 2, 5, 14])
    close(J.m_function(I), (sqrt(I - 2) * sqrt(I + 2) - I) / 2, 14)
    # one other number: an eigenvalue at c + 1/c with the weight 1 - 1/c**2
    K = JacobiOperator(1, [3, 0])
    close(K.bound_states(), [Num(10) / 3], 13)
    points, weights = K.gauss_rule(40)
    close(max(zip(points, weights))[1], Num(8) / 9, 15)
    legendre_numbers = JacobiOperator(lambda n: (n + 1) / sqrt(4 * (n + 1) ** 2 - 1))
    close(legendre_numbers.density(0.3), 0.5, 5)
    x, w = legendre_numbers.gauss_rule(5)
    close(sorted(x), sorted(gauss_rule("legendre", 5)[0]), 40)
    close(J.lyapunov_exponent(3), acosh(1.5), 3)


def test_orthogonal_polynomials():
    P = orthogonal_polynomials(gaussian_measure(), 5)
    assert P[4].text == "x**4 - 6*x**2 + 3"
    K = JacobiOperator.from_measure(lebesgue_measure("[-1, 1]"), 4)
    close(K.entry(0, 1), 1 / sqrt(3), 13)
    raises(ValueError, orthogonal_polynomials, Measure(atoms={0: 1, 1: 1}), 3)


def test_inversion():
    F = lebesgue_measure("[0, 1]").stieltjes_transform
    close(stieltjes_inversion(lambda z: ln((z - 1) / z), 0.5), 1, 12)
    close(F(0.5 + I), ln((0.5 + I - 1) / (0.5 + I)), 13)
    raises(ArithmeticError, stieltjes_inversion, lambda z: -1 / z, 0)


def test_bands():
    close([list(p) for p in band_spectrum([1.5, -1.5])], [[-2.5, -1.5], [1.5, 2.5]])
    bands = band_spectrum([0, 0, 0])                              # no gaps: just the free chain
    close([bands[0][0], bands[0][1], bands[2][1]], [-2, bands[1][0], 2], 43)
    close(functional_determinant(4), sinh(2) / 2, 13)
    close(hill_discriminant(lambda x: 0, pi(), 1), -2, 12)


def test_hill():
    q = lambda x: 2 * cos(2 * x)                                                    # noqa: E731
    (a, b), = hill_bands(q, pi(), 1)
    close([hill_discriminant(q, pi(), a), hill_discriminant(q, pi(), b)], [2, -2], 11)


def test_heat():
    close(heat_trace(SturmLiouvilleOperator(on=(0, pi())), 2), (jtheta(3, 0, exp(-2)) - 1) / 2, 12)
    close(heat_trace(H, 0.5), sum(exp(-v / 2) for v in eigenvalues(H)), 40)


def test_examples_of_methods():
    method_examples(SpectralDecomposition, JacobiOperator, Pseudospectrum)


if __name__ == "__main__":
    run(globals())
