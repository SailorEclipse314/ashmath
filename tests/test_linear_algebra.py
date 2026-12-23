"""Checks linear algebra by what each answer has to satisfy.

Run: python tests/test_linear_algebra.py [names of tests] [--python]
"""

import random

from checks import close, raises, run

from ashmath import *


def matrices(count=30):
    """Random matrices of small whole numbers, some of too low a rank."""
    rng = random.Random(1)
    for _ in range(count):
        rows, columns = rng.randint(1, 5), rng.randint(1, 5)
        A = [[rng.randint(-4, 4) for _ in range(columns)] for _ in range(rows)]
        if rng.random() < 0.4:
            A[-1] = [2 * c for c in A[0]]
        yield Matrix(A)


def squares(count=30):
    rng = random.Random(2)
    for _ in range(count):
        n = rng.randint(2, 4)
        yield Matrix([[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)])


# row_reduction.py

def test_row_reduction():
    R, pivots = rref(Matrix([[1, 2, 3], [2, 4, 7]]))
    assert R == Matrix([[1, 2, 0], [0, 0, 1]]) and tuple(pivots) == (0, 2)
    A = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert rank(A) == A.rank() == 2 and nullity(A) == 1 and Vector(1, -2, 1) in null_space(A)


def test_four_subspaces():
    for A in matrices():
        (rows, columns), r = A.shape, rank(A)
        assert column_space(A).dim == row_space(A).dim == r == rank(A.T)
        assert null_space(A).dim == nullity(A) == columns - r and left_null_space(A).dim == rows - r
        for x in null_space(A).basis:
            close(A @ x, [0] * rows)
            assert all(abs(dot(x, y)) < Num(10) ** -45 for y in row_space(A).basis)
        for y in left_null_space(A).basis:
            close(A.T @ y, [0] * columns)


# subspaces.py

def test_subspaces():
    S, T = span(Vector(1, 0, 1), Vector(0, 1, 1), Vector(1, 1, 2)), span(Vector(1, 0, 0), Vector(0, 1, 0))
    assert isinstance(S, Subspace) and S.dim == 2 and len(S.basis) == 2
    assert Vector(2, 3, 5) in S and Vector(2, 3, 4) not in S
    assert (S + T).dim == 3 and S & T == span(Vector(1, -1, 0)) and S != T
    assert S == span(Vector(1, 1, 2), Vector(1, -1, 0))
    v = Vector(1, 2, 7)
    close(S.project(v) + S.complement().project(v), v)
    c = S.coordinates(Vector(2, 3, 5))
    close(c[0] * S.basis[0] + c[1] * S.basis[1], Vector(2, 3, 5))
    assert is_orthonormal_set(*S.orthonormal_basis())
    assert dimension(Vector(1, 2), Vector(2, 4)) == 1 and len(basis(Vector(1, 2), Vector(2, 4))) == 1
    assert is_independent(Vector(1, 2), Vector(2, 1)) and not is_independent(Vector(1, 2), Vector(2, 4))


def test_coordinates():
    close(linear_combination(Vector(3, 5), [Vector(1, 1), Vector(1, 2)]), [1, 2])
    assert linear_combination(Vector(1, 2), [Vector(1, 1)]) is None
    old, new = [Vector(1, 2), Vector(3, 4)], [Vector(1, 1), Vector(1, -1)]
    v = Vector(7, -2)
    close(change_of_basis(old, new) @ coordinates(v, old), coordinates(v, new))
    raises(ValueError, coordinates, Vector(1, 2, 3), [Vector(1, 0, 0)])


# linear_maps.py

def test_linear_maps():
    T = LinearMap(Matrix([[1, 2], [3, 4]]))
    R = LinearMap(lambda v: Vector(-v[1], v[0]), 2)          # a quarter turn
    v = Vector(2, 5)
    assert R.matrix == Matrix([[0, -1], [1, 0]]) and T(v) == Vector(12, 26)
    assert (T @ R)(v) == T(R(v)) and (T + R)(v) == T(v) + R(v) and (2 * T)(v) == 2 * T(v)
    close(T.inverse()(T(v)), v)
    assert T.is_bijective() and det(T) == -2 and R(R(v)) == -v
    P = LinearMap(lambda v: Vector(v[0], v[1]), 3)
    assert P.shape == (2, 3) and P.rank == 2 and P.nullity == 1
    assert P.is_surjective() and not P.is_injective()
    assert P.kernel() == span(Vector(0, 0, 1)) and P.image().dim == 2
    # reflection in the line x = y, in the basis along and across it
    S = LinearMap(lambda v: Vector(v[1], v[0]), 2)
    close(S.in_basis([Vector(1, 1), Vector(1, -1)]), Matrix([[1, 0], [0, -1]]))


# eigen.py

def test_eigenvalues():
    for A in squares():
        n = A.shape[0]
        values = eigenvalues(A)
        assert len(values) == n
        close(sum(values, Num(0)), A.trace(), 40)
        p = characteristic_polynomial(A)
        for x in (Num(3), Num("0.7")):
            close(p(x), det(x * Matrix.identity(n) - A), 44)
        for value, multiplicity, vectors in eigenvectors(A):
            assert 1 <= len(vectors) <= multiplicity
            for v in vectors:
                close(A @ v, value * v, 40)
        P, J = jordan_form(A)
        close(P @ J @ inverse(P), A, 35)
        if is_diagonalizable(A):
            P, D = diagonalize(A)
            assert D.is_diagonal()
            close(P @ D @ inverse(P), A, 35)
    assert str(characteristic_polynomial(Matrix([[2, 1], [1, 2]]))) == "lambda x: x**2 - 4*x + 3"


def test_jordan_form():
    J = Matrix([[2, 1, 0], [0, 2, 0], [0, 0, 3]])
    P = Matrix([[1, 1, 0], [0, 1, 1], [1, 0, 1]])
    A = P @ J @ inverse(P)
    ours = jordan_form(A)[1]
    close(sorted((ours[i, i] for i in range(3)), key=float), [2, 2, 3], 40)
    close(ours[0, 1] + ours[1, 2], 1, 40)                     # one block of size 2
    assert not is_diagonalizable(A)
    raises(ValueError, diagonalize, A)


# orthogonality.py

def test_lengths_and_angles():
    v = Vector(3, -4)
    assert (norm(v), norm(v, 1), norm(v, "inf")) == (5, 7, 4)
    A = Matrix([[1, 2], [3, 4]])
    assert (norm(A, 1), norm(A, "inf")) == (6, 7)
    close([norm(A, "fro"), norm(A, 2)], [sqrt(30), sqrt(15 + sqrt(221))])
    assert inner(Vector(I, 1), Vector(I, 1)) == 2 and inner(Vector(I, 0), Vector(1, 0)) == -I
    assert inner(Vector(1, 2), Vector(3, 4), Matrix([[2, 0], [0, 1]])) == 14
    close([angle(Vector(1, 0), Vector(1, 1)), angle(Vector(1, 0), Vector(-2, 0))], [pi() / 4, pi()])


def test_projections():
    assert project(Vector(1, 2, 3), Vector(0, 0, 2)) == Vector(0, 0, 3)
    close(project(Vector(1, 2, 3), [Vector(1, 1, 0), Vector(0, 1, 0)]), Vector(1, 2, 0))
    vectors = [Vector(1, 1, 0), Vector(1, 0, 1), Vector(2, 1, 1), Vector(0, 1, 5)]
    assert is_orthonormal_set(*gram_schmidt(*vectors)) and len(gram_schmidt(*vectors)) == 3
    plain = gram_schmidt(*vectors, normalize=False)
    assert plain[0] == vectors[0] and is_orthogonal_set(*plain) and not is_orthonormal_set(*plain)
    assert orthogonal_complement(Vector(1, 1, 1)) == span(Vector(1, -1, 0), Vector(0, 1, -1))


# decompositions.py

def test_decompositions():
    for A in squares():
        P, L, U = lu(A)
        close(P @ A, L @ U)
        assert L.is_lower_triangular() and U.is_upper_triangular() and abs(det(P)) == 1
        G = A @ A.T + Matrix.identity(A.shape[0])
        L = cholesky(G)
        assert L.is_lower_triangular()
        close(L @ L.H, G)
    for A in matrices():
        Q, R = qr(A)
        close(Q @ R, A)
        assert Q.is_unitary() and R.is_upper_triangular()
        U, s, V = svd(A)
        close(U @ Matrix.diagonal(s, *A.shape) @ V.H, A, 40)
        assert U.is_unitary() and V.is_unitary() and s == sorted(s, key=float, reverse=True)
        B = pinv(A)                                     # the four Penrose rules
        close([A @ B @ A, B @ A @ B, (A @ B).H, (B @ A).H], [A, B, A @ B, B @ A], 40)
    raises(ValueError, cholesky, Matrix([[1, 2], [2, 1]]))


def test_complex_decompositions():
    A = Matrix([[1, I, 2], [Num(2, -1), 3, 0], [I, 1, Num(1, 1)]])
    Q, R = qr(A)
    close(Q @ R, A)
    U, s, V = svd(A)
    close(U @ Matrix.diagonal(s, 3, 3) @ V.H, A, 40)
    G = A @ A.H
    close(cholesky(G) @ cholesky(G).H, G)


def test_least_squares():
    close(least_squares(Matrix([[1, 1], [1, 2], [1, 3]]), Vector(1, 2, 2)), Vector(Num(2) / 3, "0.5"))
    assert cond(Matrix([[1, 0], [0, 4]])) == 4
    raises(ZeroDivisionError, cond, Matrix([[1, 2], [2, 4]]))


def test_matrix_exponential():
    t = Num("0.7")
    close(expm(Matrix([[0, -t], [t, 0]])), Matrix([[cos(t), -sin(t)], [sin(t), cos(t)]]))
    close(expm(Matrix([[2, 1], [0, 2]])), exp(2) * Matrix([[1, 1], [0, 1]]))
    close(expm(Matrix([[-30, 0], [0, 5]])), Matrix([[exp(-30), 0], [0, exp(5)]]))


# schur.py

def is_schur_form(A, real=None):
    Q, T = schur(A)
    close(Q @ T @ Q.H, A, 44)
    assert Q.is_unitary() and T.is_upper_triangular()
    if real is not None:
        assert all(c.is_real() for M in (Q, T) for r in M.entries for c in r) == real
    return [T[i, i] for i in range(A.shape[0])]


def test_schur():
    for A in squares():
        values = is_schur_form(A)
        for v in eigenvalues(A):
            assert min(abs(v - w) for w in values) < Num(10) ** -44
    is_schur_form(Matrix([[1, I, 2], [Num(2, -1), 3, 0], [I, 1, Num(1, 1)]]))
    is_schur_form(Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]]), real=False)
    assert is_schur_form(Matrix([[4, 1], [-1, 2]]), real=True) == [3, 3]
    assert is_schur_form(Matrix.zeros(3), real=True) == [0, 0, 0] and is_schur_form(Matrix([[7]])) == [7]
    # eigenvalues that are there more than once, with and without enough eigenvectors
    P = Matrix([[1, 2, 3, 0], [0, 1, 4, 1], [5, 6, 0, 1], [1, 0, 1, 1]])
    for J in ([[2, 1, 0, 0], [0, 2, 1, 0], [0, 0, 2, 0], [0, 0, 0, 5]],
              [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 5]],
              [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]):
        values = is_schur_form(P @ Matrix(J) @ adjugate(P), real=True)      # exact
        close(sorted(values), sorted(-27 * J[i][i] for i in range(4)))
    values = is_schur_form(P @ Matrix.diagonal([2, 2, 2, 5]) @ inverse(P), real=True)
    close(sorted(values), [2, 2, 2, 5])
    raises(ValueError, schur, Matrix([[1, 2]]))


# matrix_functions.py

def test_matrix_roots():
    assert sqrtm(Matrix([[5, 4], [4, 5]])) == Matrix([[2, 1], [1, 2]])
    assert Matrix([[5, 4], [4, 5]]) ** (Num(3) / 2) == Matrix([[14, 13], [13, 14]])
    assert powm(Matrix([[1, 2], [3, 4]]), 2) == Matrix([[7, 10], [15, 22]])
    for A in squares():
        try:
            R = sqrtm(A)
        except ValueError:                              # 0 has too few eigenvectors
            assert rank(A) > rank(A @ A)
            continue
        assert rank(A) == rank(A @ A)
        close(R @ R, A, 42)
        assert all(v.real > -Num(10) ** -40 for v in eigenvalues(R))
        close((A ** (Num(1) / 3)) ** 3, A, 42)
        if rank(A) == A.shape[0]:
            close(powm(A, "-0.5") @ R, Matrix.identity(A.shape[0]), 42)
    B = Matrix([[1, 2], [3, 4]]) @ Matrix([[1, 1], [0, 1]])
    close(B ** I @ B ** -I, Matrix.identity(2), 42)


def test_matrix_logarithm():
    assert logm(Matrix([[1, 1], [0, 1]])) == Matrix([[0, 1], [0, 0]])
    assert logm(Matrix.identity(3)) == Matrix.zeros(3)
    t = Num("0.7")
    close(logm(Matrix([[cos(t), -sin(t)], [sin(t), cos(t)]])), Matrix([[0, -t], [t, 0]]))
    for A in squares():
        if rank(A) < A.shape[0]:
            raises(ValueError, logm, A)
            continue
        L = logm(A)
        close(expm(L), A, 42)
        assert all(abs(v.imag) < pi() + Num(10) ** -40 for v in eigenvalues(L))


def test_hard_matrix_functions():
    # negative numbers get the root +i, also when they are there more than once
    close(sqrtm(-Matrix.identity(2)), I * Matrix.identity(2))
    close(logm(Matrix([[-1, 1], [0, -1]])), Matrix([[I * pi(), -1], [0, I * pi()]]))
    P = Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
    A = P @ Matrix([[-2, 1, 0], [0, -2, 1], [0, 0, -2]]) @ inverse(P)
    s = sqrt(2) * I
    root = Matrix([[s, 1 / (2 * s), -1 / (8 * s**3)], [0, s, 1 / (2 * s)], [0, 0, s]])
    close(sqrtm(A), P @ root @ inverse(P), 44)
    # singular ones, exact and rounded
    S = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    for A in (S, S / 7):
        close(sqrtm(A) @ sqrtm(A), A)
        close(powm(A, "0.2") ** 5, A)
        raises(ValueError, logm, A)
        raises(ZeroDivisionError, powm, A, "-0.5")
    assert sqrtm(Matrix.zeros(2)) == Matrix.zeros(2)
    for A in (Matrix([[0, 1], [0, 0]]), P @ Matrix([[0, 1, 0], [0, 0, 0], [0, 0, 3]]) @ inverse(P) / 7):
        raises(ValueError, sqrtm, A)
    # small numbers are not zero
    assert sqrtm(Matrix([[1, 0], [0, "1e-60"]])) == Matrix([[1, 0], [0, "1e-30"]])
    close(logm(Matrix([[exp(-200), 0], [0, 1]])), Matrix([[-200, 0], [0, 0]]))
    H = Matrix([[Num(1) / (i + j + 1) for j in range(6)] for i in range(6)])
    close(sqrtm(H) @ sqrtm(H), H)
    fast = Matrix([[5, 4], [4, 5]], fast=True) ** 0.5
    assert fast.is_fast and fast == Matrix([[2, 1], [1, 2]])
    raises(ValueError, sqrtm, Matrix([[1, 2]]))


def test_cofactors():
    A = Matrix([[2, 0, 1], [1, 3, -1], [4, 1, 5]])
    assert minor(A, 0, 1) == 9 and cofactor(A, 0, 1) == -9
    close(sum((A[0, j] * cofactor(A, 0, j) for j in range(3)), Num(0)), det(A))
    close(A @ adjugate(A), det(A) * Matrix.identity(3))
    assert adjugate(Matrix([[1, 2], [2, 4]])) == Matrix([[4, -2], [-2, 1]])
    assert kron(Matrix([[1, 2]]), Matrix([[0, 1], [3, 0]])) == Matrix([[0, 1, 0, 2], [3, 0, 6, 0]])


if __name__ == "__main__":
    run(globals())
