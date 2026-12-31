"""Checks multigrid, fast multipoles, low rank, tensor trains and Toeplitz matrices against the slow way: python tests/test_fast_algorithms.py"""

import math
import random

from checks import close, method_examples, raises, run
from ashmath import *
from itertools import product                       # ashmath has a product too


def _some(n, seed=1):
    chance = random.Random(seed)
    return [Num(chance.randint(-999, 999))/100 for _ in range(n)]


def _off(a, b):
    """The largest difference of two lists."""
    return max(abs(Num(x) - Num(y)) for x, y in zip(a, b))


def _size(A):
    """The root of the sum of the squares."""
    return sqrt(sum(abs(v)**2 for r in A.entries for v in r))


def test_examples():
    method_examples(Multigrid, LowRankMatrix, HierarchicalMatrix, TensorTrain, ToeplitzMatrix, CirculantMatrix)


def test_multigrid():
    A = SparseMatrix.grid_laplacian(30, 30, fast=True)
    b = _some(900)
    for M in (Multigrid(A), Multigrid(A, cycle="W"), Multigrid(A, sweeps=2)):
        for s in (M.solve(b, precision=9), M.solve(b, precision=9, alone=True)):
            assert s.converged and s.steps < 20 and s.residual < 1e-8, s
    x = A.solve(b)
    assert _off(x, M.solve(b, precision=11).x) < 1e-7
    # the steps hardly grow with the grid
    steps = [Multigrid(SparseMatrix.grid_laplacian(n, n, fast=True)).solve([1]*n**2, precision=8).steps for n in (15, 45)]
    assert steps[1] <= steps[0] + 5
    assert M.complexity < 3 and M.matrices[0] is A and M.matrices[-1].shape[0] <= 20
    # as a preconditioner by hand, and for Nums
    A = SparseMatrix.grid_laplacian(7, 9)
    M = Multigrid(A, smallest=6)
    s = conjugate_gradient(A, _some(63), precondition=M, precision=40)
    assert s.converged and _off(A @ s.x, _some(63)) < Num("1e-36")
    # one cycle is linear, and symmetric for a symmetric matrix
    u, v = Vector(_some(63, 2)), Vector(_some(63, 3))
    close(M(u).dot(v), u.dot(M(v)))
    close(M(u + 2*v), M(u) + 2*M(v))
    # not symmetric: heat that is also blown to the side
    B = SparseMatrix.diagonals({-1: "-1.3", 0: 2, 1: "-0.7"}, 200, fast=True)
    s = Multigrid(B).solve([1]*200, precision=9)
    assert s.converged and s.residual < 1e-8
    # parts that have nothing to do with each other, and rows with only a diagonal
    B = SparseMatrix.diagonals({0: 3}, 50)
    close(Multigrid(B).solve([6]*50, precision=20).x, Vector([2]*50), 20)
    assert len(Multigrid(SparseMatrix.grid_laplacian(4)).matrices) == 1
    raises(ZeroDivisionError, Multigrid, SparseMatrix.diagonals({1: 1, -1: 1}, 30))
    raises(ValueError, Multigrid, SparseMatrix({(0, 1): 1}, (2, 3)))
    raises(ValueError, Multigrid, A, cycle="X")
    raises(ValueError, conjugate_gradient, SparseMatrix.grid_laplacian(5), [1]*5, precondition=M)


def _slow_sums(points, charges, targets, kind, own):
    out = []
    for i, z in enumerate(targets):
        total = 0
        for j, (p, q) in enumerate(zip(points, charges)):
            if not own or i != j:
                total += q*math.log(abs(z - p)) if kind == "log" else q/(z - p)
        out.append(total)
    return out


def test_multipole():
    chance = random.Random(5)
    # a tight group, a line, and points all over
    points = ([complex(chance.gauss(0, 1e-4), chance.gauss(3, 1e-4)) for _ in range(150)] + [complex(k/7, 0) for k in range(150)]
              + [complex(chance.uniform(-20, 20), chance.uniform(-20, 20)) for _ in range(300)])
    charges = [chance.uniform(-1, 2) for _ in points]
    others = [complex(chance.uniform(-30, 30), chance.uniform(-30, 30)) for _ in range(100)]
    size = sum(map(abs, charges))
    for kind in ("log", "field"):
        for precision in (5, 11):
            goal = 10.0**-precision * size
            assert _off(fast_multipole(points, charges, kind=kind, precision=precision), _slow_sums(points, charges, points, kind, True)) < goal * (1 if kind == "log" else 100)
            assert _off(fast_multipole(points, charges, others, kind, precision), _slow_sums(points, charges, others, kind, False)) < goal
    # all digits, against sums of Nums
    exact = [Num(p) for p in points[250:350]]
    q = [Num(c) for c in charges[250:350]]
    z = Num(5, Num("0.25"))
    found = fast_multipole(exact, q, [z], precision=40)[0]
    close(found, sum(c*ln(abs(z - p)) for c, p in zip(q, exact)), 38)
    found = fast_multipole(exact, [c*I for c in q], [z], "field", 40)[0]
    close(found, sum(I*c/(z - p) for c, p in zip(q, exact)), 38)
    p = exact[3]                                    # the field is the slope of the potential
    close(derivative(lambda x: ln(sqrt((x - p.real)**2 + p.imag**2)))(40), fast_multipole([p], [1], [(40, 0)], "field", 40)[0].real, 38)
    assert fast_multipole([(0, 0)], [3]) == [0]
    raises(ZeroDivisionError, fast_multipole, [(0, 0), (0, 0)], [1, 1])
    raises(ZeroDivisionError, fast_multipole, [(0, 0), (1, 0)], [1, 1], [(1, 0)])
    raises(ZeroDivisionError, fast_multipole, [1]*60, [1]*60)
    raises(ValueError, fast_multipole, [(0, 0)], [1, 2])
    raises(ValueError, fast_multipole, [(0, 0), (1, 1)], [I, 2])
    raises(ValueError, fast_multipole, [], [])
    raises(ValueError, fast_multipole, [1], [1], kind="heat")


def test_low_rank():
    A = Matrix([[1/Num(i + j + 1) for j in range(9)] for i in range(14)])
    s = svd(A)[1]
    s = [s[k, k] for k in range(9)] if isinstance(s, Matrix) else list(s)
    for rank in (1, 3, 5):
        L = LowRankMatrix.from_matrix(A, rank=rank)
        assert L.rank == rank
        close(_size(L.to_matrix() - A), sqrt(sum(v**2 for v in s[rank:])), 30)          # Eckart and Young
    for precision in (3, 8, 30):
        L = LowRankMatrix.from_matrix(A, precision)
        assert _size(L.to_matrix() - A) <= _size(A)*Num(10)**-precision
    U, V = Matrix([[1, 2], [0, 1], [I, 3]]), Matrix([[1, 0, 2], [0, 5, 1]])
    L, M = LowRankMatrix(U, V), LowRankMatrix(Matrix([[1], [2], [2]]), Matrix([[3, 1, 1]]))
    D, E = U @ V, M.to_matrix()
    x = Vector(1, 2, 3)
    assert L.to_matrix() == D and L @ x == D @ x and (L + M).to_matrix() == D + E and (L - 2*M).to_matrix() == D - 2*E
    close((L @ M).to_matrix(), D @ E)
    close((L @ E).to_matrix(), D @ E)
    close(L.H.to_matrix(), D.H)
    assert L.T.to_matrix() == D.T and L[2, 1] == D[2, 1] and L.trace() == D[0, 0] + D[1, 1] + D[2, 2]
    close(L.norm(), _size(D))
    S = (L + M - M).shortened()
    assert S.rank == 2
    close(S.to_matrix(), D, 40)
    assert (L - L).shortened().rank == 0 and (L - L).shortened().to_matrix() == 0*D and (L/2).to_matrix() == D/2
    F = LowRankMatrix(Matrix(U.T.T, fast=True), V)
    assert F.is_fast and (F + L).is_fast and _off(F @ x, D @ x) < 1e-12
    raises(ValueError, LowRankMatrix, U, U)
    raises(ValueError, lambda: L @ Vector(1, 2))
    raises(IndexError, lambda: L[3, 0])


def test_cross_approximation():
    f = lambda i, j: exp(-(Num(i) - j)**2/900)
    for precision, fast in ((8, None), (25, None)):
        L = cross_approximation(f, 60, 45, precision)
        assert L.is_fast == (precision == 8) and L.rank < 25
        assert max(abs(L[i, j] - f(i, j)) for i in range(0, 60, 7) for j in range(0, 45, 4)) < 45*Num(10)**-precision
    assert cross_approximation(lambda i, j: 0, 5, 5).rank == 0
    L = cross_approximation(lambda i, j: (i + 1)*(j + 2) + I*i, 20, 20, precision=30)
    assert L.rank == 2
    close(L[3, 4], 24 + 3*I, 28)
    assert cross_approximation(f, 60, 45, rank=3).rank == 3
    seen = set()
    cross_approximation(lambda i, j: seen.add((i, j)) or 1/(1 + i + j), 500, 500, precision=6)
    assert len(seen) < 500*500/10
    raises(ValueError, cross_approximation, f, 0, 4)


def test_solve_with_low_rank():
    A = SparseMatrix.grid_laplacian(12) + SparseMatrix.identity(12)
    L = LowRankMatrix(Matrix([[Num(i == 0), i] for i in range(12)]), Matrix([[1]*12, [Num(j == 3) for j in range(12)]]))
    b = _some(12)
    x = solve(A.to_matrix() + L.to_matrix(), b)
    for easy in (A, A.lu(), A.to_matrix(), lambda v: A.solve(v)):
        close(solve_with_low_rank(easy, L, b), x, 42)
    raises(ValueError, solve_with_low_rank, A, L, [1, 2])
    minus = LowRankMatrix(Matrix([[1], [0]]), Matrix([[-1, 0]]))
    raises(ZeroDivisionError, solve_with_low_rank, Matrix.identity(2), minus, [1, 1])


def test_hierarchical():
    chance = random.Random(2)
    line = [chance.uniform(0, 5) for _ in range(260)]
    plane = [(chance.random(), chance.random()) for _ in range(220)]
    for points, kernel in ((line, lambda x, y: 1/(0.1 + abs(x - y))), (plane, lambda x, y: math.exp(-math.dist(x, y)))):
        for others in (None, points[:90]):
            A = HierarchicalMatrix(kernel, points, others, precision=7, leaf=16)
            D = Matrix([[kernel(x, y) for y in others or points] for x in points], fast=True)
            x = _some(A.shape[1])
            assert sum(n*m for _, _, n, m, _ in A.blocks) == A.shape[0]*A.shape[1]
            assert A.shape == D.shape and A.count <= D.shape[0]*D.shape[1]
            assert _size(A.to_matrix() - D) < 3e-7*_size(D) and _off(A @ x, D @ Vector(x)) < 1e-4
            for i, j in ((0, 0), (5, 77), (-1, 3)):
                assert abs(A[i, j] - D[i, j]) < 1e-6
    # few numbers for many points
    share = [HierarchicalMatrix(lambda x, y: 1/(1 + abs(x - y)), [k/n for k in range(n)], precision=5, leaf=16).count/n**2 for n in (200, 800)]
    assert share[1] < share[0]/2
    A = HierarchicalMatrix(lambda x, y: exp(-abs(x - y)) + (x == y), [Num(k)/5 for k in range(40)], precision=30, leaf=5)
    assert not A.is_fast
    b = _some(40)
    for positive in (True, False):
        s = A.solve(b, positive=positive)
        assert s.converged and _off(A @ s.x, b) < Num("1e-27")
    close(s.x, solve(Matrix([[exp(-abs(Num(i - j)/5)) + (i == j) for j in range(40)] for i in range(40)]), b), 25)
    same = HierarchicalMatrix(lambda x, y: x*y, [2]*50)
    assert (same @ ([1]*50))[0] == 200
    raises(ValueError, HierarchicalMatrix, lambda x, y: 1, [])
    raises(ValueError, HierarchicalMatrix, lambda x, y: 1, [(1, 2), (1, 2, 3)])
    raises(ValueError, HierarchicalMatrix(lambda x, y: 1, [1, 2], [1, 2, 3]).solve, [1, 2])


def test_tensor_trains():
    chance = random.Random(4)
    for f, shape in ((lambda *i: 1/(1 + sum(i)), (6,)*5), (lambda *i: math.sin(0.3*sum(i)) + math.cos(0.1*i[0]*i[-1]), (6,)*5), (lambda *i: float(max(i)), (5,)*5),
                     (lambda *i: float(i == (1, 2, 3, 1)), (4,)*4), (lambda i, j: i + 1j*j, (4, 7)), (lambda i: i*i, (9,)), (lambda *i: float(sum(i) == 3), (3, 4, 2, 5))):
        T = TensorTrain.from_function(f, shape)
        assert T.shape == shape and T.is_fast
        places = list(product(*map(range, shape)))
        assert all(abs(T[p] - f(*p)) < 1e-7 for p in chance.sample(places, min(300, len(places)))), T
        assert abs(T.sum() - sum(f(*p) for p in places)) < 1e-6*len(places)**0.5*(1 + abs(T.sum()))
    f, g = lambda i, j, k: Num(i + 2*j)/(k + 1), lambda i, j, k: i*j - I*k
    S, T = (TensorTrain.from_function(h, (3, 4, 5), precision=40) for h in (f, g))
    places = list(product(range(3), range(4), range(5)))
    for p in places[::7]:
        close(S[p], f(*p), 36)
        close((S + 3*T)[p], f(*p) + 3*g(*p), 36)
        close((S*T - S/2)[p], f(*p)*g(*p) - f(*p)/2, 36)
        close((S*T + S - S).rounded(35)[p], f(*p)*g(*p), 33)
    close(T.dot(S), sum(g(*p).conjugate()*f(*p) for p in places), 36)
    close(T.norm(), sqrt(sum(abs(g(*p))**2 for p in places)), 36)
    assert max((S + S + S).rounded(30).ranks) == max(S.ranks) == 2
    assert (S - S).rounded(30).norm() < Num("1e-30") and (S + T).rounded(rank=1).ranks == [1, 1, 1, 1]
    # a table in full, and back
    table = [[[_some(1, 100*i + 10*j + k)[0] for k in range(4)] for j in range(3)] for i in range(2)]
    T = TensorTrain.from_table(table, precision=40)
    assert T.ranks == [1, 2, 4, 1] and _off([v for a in T.to_table() for b in a for v in b], [v for a in table for b in a for v in b]) < Num("1e-38")
    low = TensorTrain.from_table(table, rank=1)
    assert low.ranks == [1, 1, 1, 1] and (low - T).norm() < T.norm()
    assert TensorTrain([[[[1], [2]]]]).sum() == 3 and TensorTrain([[[[1], [2]]]])[1] == 2
    raises(ValueError, TensorTrain, [[[[1, 2]]], [[[1]]]])
    raises(ValueError, lambda: S + low)
    raises(IndexError, lambda: S[0, 0])
    assert TensorTrain.from_function(lambda *i: 0, (3,)*4).norm() == 0
    raises(ValueError, S.weighted_sum, [[1, 1, 1]])


def test_tensor_train_integral():
    # sum over k of (-1)**k (n choose k) (a + k)**n ln(a + k), from integrating 1/(a + x1 + .. + xn) one variable after the other
    n = 6
    exact = sum((-1)**(n - k)*binomial(n, k)*Num(1 + k)**(n - 1)*ln(Num(1 + k)) for k in range(n + 1))/factorial(n - 1)
    assert abs(tensor_train_integral(lambda *x: 1/(1 + sum(x)), *[(0, 1)]*n, precision=9) - exact) < 1e-9
    close(tensor_train_integral(lambda x, y, z: exp(x*y*z), (0, 1), (0, 1), (0, 1), precision=20), sum(1/(factorial(k)*Num(k + 1)**3) for k in range(40)), 20)
    assert abs(tensor_train_integral(lambda x, y: x*y**2, (0, 2), (3, 0)) + 18) < 1e-7
    raises(ValueError, tensor_train_integral, lambda x: x, (0, inf))
    raises(ValueError, tensor_train_integral, lambda: 1)


def test_toeplitz():
    for n, m in ((5, 8), (90, 60), (70, 70)):
        A = ToeplitzMatrix(_some(n, 1), _some(m, 2))
        D, x = A.to_matrix(), _some(m, 3)
        assert D == Matrix([[A[i, j] for j in range(m)] for i in range(n)]) and D[0, 0] == _some(1, 1)[0]
        close(A @ x, D @ Vector(x), 47)
        close(A.T.to_matrix(), D.T)
        close(A.H @ _some(n, 3), D.H @ Vector(_some(n, 3)), 47)
        assert (A + 2*A).to_matrix() == 3*D and (A - A).to_matrix() == 0*D
        fast = ToeplitzMatrix(_some(n, 1), _some(m, 2), fast=True)
        assert _off(fast @ x, D @ Vector(x)) < 1e-9
    b = _some(70, 4)
    close(A.solve(b), solve(D, b), 40)
    close(A.det(), det(D), 40)
    close(A.shape, (70, 70))
    # a corner without an inverse, and complex numbers
    A = ToeplitzMatrix([0, 1, 2], [0, 5, 1])
    close(A @ A.solve([1, 2, 3]), Vector(1, 2, 3))
    close(A.det(), det(A.to_matrix()))
    A = ToeplitzMatrix([4, I, 2 + I])
    assert A.to_matrix() == A.to_matrix().H
    close(A @ A.solve([1, 2, I]), Vector(1, 2, I))
    raises(ZeroDivisionError, ToeplitzMatrix([1, 1, 1]).solve, [1, 2, 3])
    # through the solvers, with a circulant matrix that is close to it
    column = [Num(1)/(1 + k)**2 for k in range(200)]
    A = ToeplitzMatrix(column, fast=True)
    near = CirculantMatrix([column[min(k, 200 - k)] for k in range(200)], fast=True)
    plain, eased = (conjugate_gradient(A, [1]*200, precondition=p, precision=9) for p in (None, near.solve))
    assert eased.converged and eased.steps < plain.steps and _off(eased.x, A.solve([1]*200)) < 1e-6
    raises(ValueError, ToeplitzMatrix([1, 2], [1, 2, 3]).solve, [1, 2])
    raises(ValueError, ToeplitzMatrix, [])


def test_circulant():
    for n in (1, 2, 7, 12, 53, 59):
        C = CirculantMatrix(_some(n, 6))
        D, b = C.to_matrix(), _some(n, 7)
        assert all(C[i, j] == C[(i + 1) % n, (j + 1) % n] for i in range(n) for j in range(n))
        close(C @ C.solve(b), Vector(b), 45)
        close(C.det(), det(D), 44)
        close((C @ C.inverse()).to_matrix(), Matrix.identity(n), 45)
        close((C @ C).to_matrix(), D @ D, 45)
        assert C.T.to_matrix() == D.T and isinstance(C + C, CirculantMatrix) and (3*C).to_matrix() == 3*D
        close(sum(C.eigenvalues()), n*C[0, 0], 44)
        fast = CirculantMatrix(_some(n, 6), fast=True)
        assert _off(fast.solve(b), C.solve(b)) < 1e-9
    raises(ZeroDivisionError, CirculantMatrix([1, -1]).solve, [1, 1])


def test_uneven_fourier():
    chance = random.Random(8)
    points = [chance.uniform(-10, 10) for _ in range(120)]
    values = [complex(chance.random(), chance.random()) for _ in points]
    size = sum(map(abs, values))
    for n in (9, 60):
        for precision in (5, 12, 25):
            X = nonuniform_fft(values, points, n, precision)
            goal = size*Num(10)**-precision
            for k in (0, 4, n - 1):
                assert abs(X[k] - sum(Num(v)*exp(-I*k*Num(x)) for v, x in zip(values, points))) < goal
            c = values[:n]
            found = nonuniform_fourier_sum(c, points, precision)
            for j in (0, 50, 119):
                assert abs(found[j] - sum(Num(v)*exp(I*k*Num(points[j])) for k, v in enumerate(c))) < goal
    # at even distances it is the ordinary one
    x = _some(24)
    assert _off(nonuniform_fft(x, [2*pi()*k/24 for k in range(24)], 24, precision=30), fft(x)) < Num("1e-27")
    raises(ValueError, nonuniform_fft, [1, 2], [0], 5)
    raises(ValueError, nonuniform_fft, [1], [0], 0)
    raises(ValueError, nonuniform_fourier_sum, [], [0])


if __name__ == "__main__":
    run(globals())
