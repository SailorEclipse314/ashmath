"""Checks sparse matrices, step by step methods, eigenvalues of large matrices and error bounds: python tests/test_numerical_algebra.py

The answers come from the methods for full matrices, and from equations put back into themselves."""

import random

from checks import close, method_examples, raises, run
from ashmath import *


def some_matrix(n, fast=False, complex_ones=False, hermitian=False, diagonal=0, seed=1, columns=None):
    """A random sparse matrix with whole numbers."""
    rng, entries = random.Random(seed), {}
    for i in range(n):
        for _ in range(3):
            j = rng.randrange(columns or n)
            v = Num(rng.randint(-9, 9), rng.randint(-9, 9) if complex_ones else 0)
            entries[i, j] = v
            if hermitian:
                entries[i, j], entries[j, i] = (v, v.conjugate()) if i != j else (v.real, v.real)
        if diagonal:
            entries[i, i] = diagonal
    return SparseMatrix(entries, (n, columns or n), fast=fast)


def full(A):
    return Matrix(A.to_matrix(), fast=False)


def some_vector(n, complex_ones=False, seed=2):
    rng = random.Random(seed)
    return [Num(rng.randint(-9, 9), rng.randint(-5, 5) if complex_ones else 0) for _ in range(n)]


def rest(A, x, b):
    """How large A x - b is, next to b."""
    return norm(Vector(list(A @ x)) - Vector(b)) / norm(Vector(b))


KINDS = [(fast, complex_ones) for fast in (False, True) for complex_ones in (False, True)]


def test_arithmetic():
    A, B = some_matrix(9), some_matrix(9, seed=5, complex_ones=True)
    for ours, right in ((A + B, full(A) + full(B)), (A - B, full(A) - full(B)), (A @ B, full(A) @ full(B)), (A * 3, full(A) * 3),
                        (A**3, full(A) @ full(A) @ full(A)), (B.H, full(B).H), (A.T, full(A).T)):
        assert isinstance(ours, SparseMatrix)
        close(full(ours), right)
    v = some_vector(9)
    close(A @ Vector(v), full(A) @ Vector(v))
    assert (A - A).count == 0 and A == A.T.T and A != B
    close(A.trace(), sum(A[i, i] for i in range(9)))
    close(A.norm()**2, sum(abs(v)**2 for row in full(A).entries for v in row))
    close(A.norm(1), max(sum(abs(A[i, j]) for i in range(9)) for j in range(9)))
    close(A.norm("inf"), A.T.norm(1))
    T = SparseMatrix.diagonals({-1: 1, 0: -2, 1: 1}, 5)
    assert T == SparseMatrix.grid_laplacian(5) * -1 and T.count == 13 and T.bandwidth == 1 and T.is_hermitian()
    raises(ValueError, lambda: A @ [1, 2])
    raises(ValueError, lambda: A**-1)
    raises(IndexError, lambda: A[9, 0])
    raises(ValueError, SparseMatrix, {(3, 0): 1}, (2, 2))


def test_grid():
    """The eigenvalues of the grid are known: 4 sin(pi k/(2(n + 1)))**2, added up over the directions."""
    G = SparseMatrix.grid_laplacian(3, 4)
    right = sorted(4 * sin(pi() * j / 8)**2 + 4 * sin(pi() * k / 10)**2 for j in range(1, 4) for k in range(1, 5))
    close(sorted(v.real for v in eigenvalues(full(G))), right, 40)
    close([v for v in sorted(sparse_eigenvalues(G, 3, near=0), key=abs)], right[:3], 14)
    close(sorted(sparse_eigenvalues(G, 2, precision=30)), right[-2:], 28)


def test_elimination():
    for fast, complex_ones in KINDS:
        A, b = some_matrix(25, fast, complex_ones, diagonal=13), some_vector(25, complex_ones)
        digits = 12 if fast else 45
        F = A.lu()
        close(rest(A, F.solve(b), b), 0, digits)
        close(A.det() / det(full(A)), 1, digits)
    close(some_matrix(6, seed=3, diagonal=5).det(), det(full(some_matrix(6, seed=3, diagonal=5))))
    raises(ZeroDivisionError, SparseMatrix({(0, 0): 1, (1, 0): 1}, 2).solve, [1, 1])
    raises(ValueError, SparseMatrix({(0, 0): 1}, (1, 2)).lu)


def test_order():
    A = SparseMatrix.grid_laplacian(60)
    order = list(range(60))
    random.Random(4).shuffle(order)
    mixed = A.permuted(order)
    assert mixed.bandwidth > 30 and mixed.permuted(mixed.narrow_order()).bandwidth == 1
    assert sorted(mixed.narrow_order()) == list(range(60))
    raises(ValueError, A.permuted, [0] * 60)


def test_step_by_step():
    n = 20
    for fast, complex_ones in KINDS:
        b = some_vector(n, complex_ones)
        A = some_matrix(n, fast, complex_ones, diagonal=13)
        S = some_matrix(n, fast, complex_ones, True) + SparseMatrix.identity(n, fast)
        P = S @ S.H + SparseMatrix.identity(n, fast)
        for method, M in ((conjugate_gradient, P), (minimal_residual, S), (gmres, A), (gmres, S), (bicgstab, A), (gauss_seidel, P)):
            found = method(M, b, precision=10, **({"steps": 5000} if method is gauss_seidel else {}))
            assert found.converged, (method.__name__, fast, complex_ones)
            close(rest(M, found.x, b), 0, 9)
        for kind in ("diagonal", "ssor", "incomplete"):
            for method, M in ((conjugate_gradient, P), (gmres, A), (bicgstab, A)):
                found = method(M, b, precondition=preconditioner(M, kind), precision=10)
                assert found.converged, (method.__name__, kind)
                close(rest(M, found.x, b), 0, 9)
    found = conjugate_gradient(some_matrix(9, hermitian=True, diagonal=40), [1] * 9, precision=40)
    assert found.converged and found.steps <= 12


def test_step_counts():
    G, b = SparseMatrix.grid_laplacian(20, 20, fast=True), some_vector(400)
    plain = conjugate_gradient(G, b, precision=10)
    helped = conjugate_gradient(G, b, precondition=preconditioner(G), precision=10)
    assert helped.steps < plain.steps / 2
    assert gauss_seidel(G, b, omega="1.7", precision=6).steps < gauss_seidel(G, b, precision=6).steps / 3
    short = conjugate_gradient(G, b, steps=5)
    assert not short.converged and short.steps == 5
    assert conjugate_gradient(G, b, start=plain.x, precision=9).steps <= 2
    raises(ValueError, conjugate_gradient, [[1, 0], [0, -1]], [1, 1])
    raises(ValueError, gmres, [[1, 0]], [1])
    raises(ValueError, gauss_seidel, [[1]], [1], 2)


def test_functions():
    """The matrix can be a function that multiplies by it."""
    A, b = some_matrix(12, diagonal=11), some_vector(12)
    close(gmres(lambda v: A @ v, b, precision=30).x, A.solve(b), 28)


def test_least_squares():
    for complex_ones in (False, True):
        A, b = some_matrix(12, complex_ones=complex_ones, columns=5), some_vector(12, complex_ones)
        x = sparse_least_squares(A, b, precision=30).x
        close(A.H @ (A @ x - Vector(b)), [0] * 5, 25)


def test_eigenvalues():
    for fast, complex_ones in KINDS:
        for hermitian in (True, False):
            A = some_matrix(16, fast, complex_ones, hermitian, seed=7)
            right = sorted(eigenvalues(full(A)), key=lambda v: -abs(v))
            for near, order in ((None, right), (1, sorted(right, key=lambda v: abs(v - 1)))):
                for v, x in sparse_eigenvalues(A, 2, near=near, vectors=True, precision=10):
                    close(norm(Vector(list(A @ x)) - v * x) / norm(x), 0, 7)
                    assert min(abs(v - w) for w in order[:3]) < Num("1e-7")
    assert sparse_eigenvalues([[0, 1], [0, 0]], 1) == [0]
    raises(ValueError, sparse_eigenvalues, [[1, 2]])
    raises(ValueError, sparse_eigenvalues, [[1]], 2)


def test_arnoldi():
    A = some_matrix(8, complex_ones=True)
    H, Q = arnoldi(A, [1, I] + [0] * 6, 4)
    close(Q.H @ Q, Matrix.identity(4), 40)
    close(Q.H @ full(A) @ Q, H, 40)
    assert all(H[i, j] == 0 for i in range(4) for j in range(i - 1))


def test_errors():
    A = some_matrix(15, diagonal=9)
    right = norm(full(A), 1) * norm(inverse(full(A)), 1)
    assert right / 3 <= condition_estimate(A) <= right * (1 + Num(10)**-40)
    b, x = some_vector(15), A.solve(some_vector(15))
    wrong = Vector([v * (1 + Num("1e-8") * (-1)**i) for i, v in enumerate(x)])
    close(refined_solve(A, b), x)
    for v, interval in zip(x, proven_solve(A, b)):
        assert v in interval and interval.width < Num("1e-40")
    S = some_matrix(10, hermitian=True)
    for v, interval in zip(sorted(v.real for v in eigenvalues(full(S))), proven_eigenvalues(S)):
        assert v in interval and interval.width < Num("1e-35")
    told = solution_errors(A, b, wrong)
    real = max(abs(v - w) for v, w in zip(x, wrong)) / max(abs(v) for v in x)
    assert any(isinstance(v, Num) and v >= real / 100 for v in vars(told).values())
    raises(ArithmeticError, proven_solve, [[1, 2], [2, 4]], [1, 1])


def test_method_examples():
    method_examples(SparseMatrix, SparseLU, IterativeSolution, Preconditioner, SolutionErrors)


if __name__ == "__main__":
    run(globals())
