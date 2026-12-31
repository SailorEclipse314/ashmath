"""Checks matrices: exact ones against the Python version, and fast ones
against exact ones.

Run: python tests/test_matrix.py [number of random cases] [names of tests]
"""

import random
import sys

from test_number import BUILT, compiled, in_python, number, plain, python, set_precision

a, Num, Matrix, Vector = compiled, compiled.Num, compiled.Matrix, compiled.Vector
CASES = 300


def flat(result):
    """A result as something the two versions can be compared by."""
    if type(result).__name__ == "Matrix":
        return [[plain(c) for c in r] for r in result.entries]
    if type(result).__name__ == "Vector":
        return [plain(c) for c in result]
    if isinstance(result, (tuple, list)):
        return [flat(x) for x in result]
    return plain(result)


def outcome(f, *args):
    try:
        return flat(f(*args))
    except (ArithmeticError, ValueError) as error:
        return type(error).__name__, str(error)


def same(f, *tables):
    """f(ashmath, *matrices) must do the same in both versions."""
    def run(ashmath):
        return outcome(f, ashmath, *[ashmath.Matrix([[ashmath.Num._make(c) for c in r] for r in t])
                                     for t in tables])
    ours, right = run(compiled), in_python(run, python)
    assert ours == right, f"{tables}: C++ gives {ours}, Python gives {right}"


def table(rng, rows, columns):
    """Random numbers, often whole, sometimes complex, with some 0s or equal rows."""
    style = rng.random()
    zero = (0, 0)

    def one():
        if rng.random() < 0.15:
            return zero, zero
        if style < 0.5:
            return python.core.arithmetic._norm(rng.randint(-9, 9), 0), zero
        x, y = number(rng, 60)
        return x, (y if style > 0.8 else zero)
    t = [[one() for _ in range(columns)] for _ in range(rows)]
    if rng.random() < 0.2:
        t[-1] = t[0]
    return t


def test_exact(cases=CASES):
    rng = random.Random(1)
    for _ in range(cases):
        set_precision(rng.choice((5, 15, 28, 50, 100)))
        n, m, k = rng.randint(1, 7), rng.randint(1, 7), rng.randint(1, 4)
        A, B, C, D = table(rng, n, n), table(rng, n, m), table(rng, m, k), table(rng, n, 1)
        same(lambda a, B, C: B @ C, B, C)
        same(lambda a, A, D: A @ D.column(0), A, D)
        same(lambda a, A: a.det(A), A)
        same(lambda a, A: a.inverse(A), A)
        same(lambda a, A, B: a.solve(A, B), A, B)
        same(lambda a, A, D: a.solve(A, D.column(0)), A, D)
        same(lambda a, A: a.core.matrix._lu([list(r) for r in A.entries]), A)
        same(lambda a, B: a.rref(B), B)
        same(lambda a, B: a.null_space(B).basis, B)
    set_precision(50)


def test_large_exact():
    """Large enough to be shared between cores."""
    rng = random.Random(2)
    A = [[(python.core.arithmetic._norm(rng.randint(-999, 999), -2), (0, 0)) for _ in range(35)]
         for _ in range(35)]
    same(lambda a, A: A @ A, A)
    same(lambda a, A: a.inverse(A), A)
    same(lambda a, A: a.rref(A), A[:20])


def test_far_apart(cases=CASES):
    """Numbers of such different sizes that sums of products are rounded step by step."""
    rng = random.Random(8)
    for _ in range(cases // 6):
        set_precision(rng.choice((15, 50)))
        far = rng.choice((29_990, 40_000, 10 ** 17, 10 ** 30))
        n = rng.randint(1, 5)
        A, B = table(rng, n, n), table(rng, n, rng.randint(1, 4))
        for T in (A, B):
            i, j = rng.randrange(n), rng.randrange(len(T[0]))
            T[i][j] = tuple((m, e + rng.choice((-far, far)) if m else 0) for m, e in T[i][j])
        same(lambda a, A, B: A @ B, A, B)
        same(lambda a, A: a.core.matrix._lu([list(r) for r in A.entries]), A)
        same(lambda a, B: a.core.matrix._lu_solve_rows([list(r) for r in (B @ B.T + B.identity(len(B.entries))).entries],
                                                       list(range(len(B.entries))), B.entries), B)
        same(lambda a, B: a.linear_algebra.row_reduction._rref_raw([list(r) for r in B.entries], a.Num("1e-30")), B)
    set_precision(50)


def test_qr(cases=CASES):
    rng = random.Random(9)
    native, module = a._native, a.linear_algebra.decompositions
    for i in range(cases // 6):
        n, m = rng.randint(1, 7), rng.randint(1, 7)
        if i % 2:
            A = Matrix([[Num._make(c) for c in r] for r in table(rng, n, m)])
        else:
            A = Matrix([[Num(rng.randint(-9, 9), rng.randint(-9, 9) * (i % 4 // 2)) for _ in range(m)] for _ in range(n)])
        Q, R = a.qr(A)
        assert close(Q.H @ Q, Matrix.identity(n), 45), A
        assert all(not R[i, j] for i in range(n) for j in range(min(i, m)))
        QR = Q @ R
        size = max([abs(c) for r in A.entries for c in r])
        assert all(abs(x - y) <= size * Num("1e-45") for r, s in zip(QR.entries, A.entries) for x, y in zip(r, s)), A
        if i % 2 == 0 and a.rank(A) == min(n, m):
            try:
                module._native = None
                P, S = a.qr(A)
            finally:
                module._native = native
            assert close(Q, P, 42) and close(R, S, 42), A


def test_roots(cases=CASES):
    """The roots that C++ finds are the ones that Python finds."""
    rng = random.Random(10)
    roots, native = a.calculus.roots, a._native
    for i in range(cases // 6):
        n = rng.randint(2, 9)
        if i % 3:
            c = [Num(rng.randint(-9, 9), rng.randint(-9, 9) if i % 3 == 1 else 0) for _ in range(n)] + [Num(1)]
        else:                                     # sizes from 1e-15 to 1e15
            c = [Num(rng.randint(1, 99)) * Num(10) ** rng.randint(-15, 15) for _ in range(n + 1)]
        found = a.polyroots(c)
        try:
            roots._native = None
            right = a.polyroots(c)
        finally:
            roots._native = native
        assert len(found) == len(right)
        assert all(abs(x - y) <= abs(y) * Num("1e-48") for x, y in zip(found, right)), c
    assert native.separate_roots([Num(1), Num(-2), Num(1)]) is None          # twice the same
    assert a.eigenvalues(Matrix([[i + 2 * j if i <= j else 0 for j in range(30)] for i in range(30)])) == \
        [Num(3 * i) for i in range(30)]


def test_symbols():
    """Matrices of formulas and mixed ones still go through Python."""
    x = a.core.expressions.Expr("x", 0)
    A, B = Matrix([[x, 1], [0, x]]), Matrix([[1, 2], [3, 4]])
    for product in (A @ A, A @ B, B @ A):
        assert product.shape == (2, 2) and not isinstance(product[0, 0], Num)


def floats(rng, n, m, is_complex):
    def one():
        return rng.uniform(-9, 9) if rng.random() < 0.6 else rng.randint(-9, 9)
    return [[complex(one(), one()) if is_complex else one() for _ in range(m)] for _ in range(n)]


def close(x, y, digits=11):
    x = [list(r) for r in x.entries] if isinstance(x, Matrix) else [list(x)]
    y = [list(r) for r in y.entries] if isinstance(y, Matrix) else [list(y)]
    size = max([abs(c) for r in y for c in r] + [Num(1)])
    return len(x) == len(y) and all(
        len(r) == len(s) and all(abs(u - v) <= size * Num(10) ** -digits for u, v in zip(r, s))
        for r, s in zip(x, y))


def check_fast(rng, cases):
    for _ in range(cases):
        n, m, k = rng.randint(1, 8), rng.randint(1, 8), rng.randint(1, 4)
        A, B = floats(rng, n, n, rng.random() < 0.3), floats(rng, n, m, rng.random() < 0.3)
        C = floats(rng, m, k, rng.random() < 0.3)
        S, T, U = Matrix(A), Matrix(B), Matrix(C)
        F, G, H = (Matrix(M, fast=True) for M in (A, B, C))
        assert F.is_fast and not S.is_fast and F.shape == S.shape and G.shape == T.shape
        for x, y in [(F, S), (G @ H, T @ U), (G @ U, T @ U), (T @ H, T @ U), (F + S, 2 * S),
                     (F - F * 3, -2 * S), (F / 4, S / 4), (G.T, T.T), (G.H, T.H), (-G, -T),
                     (F * Num(1, 2), S * Num(1, 2)), (F**3, S**3), (F**0, S**0)]:
            assert x.is_fast and close(x, y), (A, B, C)
        assert close(F @ Vector(*range(n)), S @ Vector(*range(n))) if n > 1 else True
        assert F[0, -1] == F.entries[0][-1] and close([F.trace()], [S.trace()])
        assert close([a.det(F)], [a.det(S)]), A
        if a.det(S) and a.cond(S) < 1e4:
            assert close(a.solve(F, G), a.solve(S, T), 8) and close(F**-1, S**-1, 8)
            assert close(a.solve(F, T.column(0)), a.solve(S, T.column(0)), 8)
        assert a.rank(F) == a.rank(S)
        assert not Matrix(F, fast=False).is_fast and Matrix(F).is_fast


def test_fast(cases=CASES):
    check_fast(random.Random(3), cases // 3)


def test_fast_in_python(cases=CASES):
    matrix, PythonFloats = a.core.matrix, a.core.floats.PythonFloats
    saved, matrix.Floats = matrix.Floats, PythonFloats
    try:
        check_fast(random.Random(4), cases // 6)
        assert a.det(Matrix([[1e200, 0], [0, 1e200]], fast=True)) == Num("1e400")
    finally:
        matrix.Floats = saved


def test_fast_eigenvalues():
    rng = random.Random(5)
    for i in range(40):
        n = rng.randint(1, 6)
        A = floats(rng, n, n, i % 3 == 0)
        if i % 4 == 1:                                # symmetric
            A = [[A[max(j, k)][min(j, k)] for k in range(n)] for j in range(n)]
        ours, right = a.eigenvalues(Matrix(A, fast=True)), a.eigenvalues(Matrix(A))
        for x in right:
            assert min(abs(x - y) for y in ours) < 1e-6, (A, ours, right)
        assert len(ours) == n and close([sum(ours, Num(0))], [Matrix(A).trace()])
    n = 80
    A = Matrix([[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)], fast=True)
    values = a.eigenvalues(A)
    assert close([sum(values, Num(0))], [A.trace()])
    assert abs(sum((x * x for x in values), Num(0)) - (A @ A).trace()) < 1e-9
    for rows, wanted in [([[0, 1], [-1, 0]], ["-i", "i"]), ([[0, 0], [0, 0]], [0, 0]),
                         ([[2, 1], [0, 2]], [2, 2]), ([[1e200, 0], [0, 1]], [1, 1e200]),
                         ([[0, 1, 0], [0, 0, 1], [1, 0, 0]], None)]:
        values = a.eigenvalues(Matrix(rows, fast=True))
        assert wanted is None or values == [Num(x) for x in wanted], values


def test_fast_eigenvalues_of_different_sizes():
    """Small eigenvalues next to large ones used to become 0."""
    for rows, wanted in [([[1, 0], [0, 1e16]], [1, 1e16]), ([[1, 5], [0, 1e16]], [1, 1e16]), ([[1, 1], [1, 1e30]], [1, 1e30]),
                         ([[1e-9, 0], [0, 1e9]], [1e-9, 1e9]), ([[1e16, 1e16, 1], [1e16, 1e16, 1], [1, 1, 1]], [0, 1, 2e16]),
                         ([[0, 1e-9], [-1e-9, 0]], ["-1e-9i", "1e-9i"])]:
        assert a.eigenvalues(Matrix(rows, fast=True)) == [Num(x) for x in wanted], rows
    rng = random.Random(6)
    for i in range(30):
        n, top = rng.randint(2, 6), rng.choice([4, 8, 16])
        A = [[rng.gauss(0, 1) * 10 ** rng.uniform(0, top) for _ in range(n)] for _ in range(n)]
        if i % 3 == 0:                                # symmetric
            A = [[A[max(j, k)][min(j, k)] for k in range(n)] for j in range(n)]
        if i % 5 == 0:                                # in blocks, in a mixed order
            order = rng.sample(range(n), n)
            A = [[A[j][k] if order[j] // 2 <= order[k] // 2 else 0.0 for k in range(n)] for j in range(n)]
        ours = a.eigenvalues(Matrix(A, fast=True))
        assert len(ours) == n
        for x in a.eigenvalues(Matrix(A)):
            assert min(abs(x - y) for y in ours) <= 1e-7 * abs(x), (A, ours, x)
    n = 40                                            # too large for more digits: right next to the largest
    A = [[rng.gauss(0, 1) * 10 ** rng.uniform(0, 12) for _ in range(n)] for _ in range(n)]
    values = a.eigenvalues(Matrix(A, fast=True))
    assert abs(sum(values, Num(0)) - Matrix(A).trace()) < 1e-13 * max(abs(v) for v in values) * n


def test_fast_limits():
    singular = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]], fast=True)
    assert a.det(singular) == 0 and a.rank(singular) == 2
    huge = Matrix([[1e200, 0], [0, 1e200]], fast=True)
    assert a.det(huge) == Num("1e400")
    assert a.det(Matrix([[1e-200, 0], [0, 1e-200]], fast=True)) == Num("1e-400")
    assert a.inverse(Matrix([[1, 0], [0, 1e-20]], fast=True))[1, 1] == Num("1e20")
    assert Matrix([["0.5", Num(1) / 3]], fast=True)[0, 1] == Num("0.333333333333333")
    for error, f in [(ZeroDivisionError, lambda: a.inverse(singular)),
                     (OverflowError, lambda: (huge @ huge)[0, 0]),
                     (OverflowError, lambda: Matrix([["1e400"]], fast=True)),
                     (OverflowError, lambda: Matrix([[float("inf")]], fast=True)),
                     (IndexError, lambda: huge[2, 0]), (ValueError, lambda: huge @ singular),
                     (ValueError, lambda: huge + singular),
                     (TypeError, lambda: Matrix([[a.core.expressions.Expr("x", 0)]], fast=True))]:
        try:
            f()
        except error:
            continue
        raise AssertionError(f"no {error.__name__}")


def test_bad_arguments():
    native, one, half = compiled._native, Num(1), Num(1) / 2
    for f in [lambda: native.matrix_multiply([[one]], [[one], [one]]),
              lambda: native.matrix_multiply([[1]], [[one]]), lambda: native.matrix_multiply(5, 5),
              lambda: native.matrix_factor([[one, one]], one),
              lambda: native.matrix_factor([[one], [one, one]], one),
              lambda: native.matrix_solve([[one]], [1], [[one]]),
              lambda: native.matrix_solve([[one]], [0, 0], [[one]]),
              lambda: native.matrix_solve([[one]], [-1], [[one]]),
              lambda: native.matrix_solve_surely([[one, one]], None, False), lambda: native.matrix_qr([]),
              lambda: native.matrix_solve_surely([[one]], [[one], [one]], False),
              lambda: native.matrix_is_singular([[one, one]]), lambda: native.separate_roots([one]),
              lambda: native.separate_roots([Num(0), one]), lambda: native.separate_roots(3),
              lambda: native.matrix_reduce([[one]], 0), lambda: native.Floats([[1.0], []]),
              lambda: native.Floats([["x"]]), lambda: native.Floats([[1.0]]).add(one),
              lambda: native.Floats([[1.0, 2.0]]).det(), lambda: native.Floats([[1.0, 2.0]]).eigenvalues(),
              lambda: native.Floats([[1.0, 2.0]]).multiply(native.Floats([[1.0, 2.0]]))]:
        try:
            f()
        except (TypeError, ValueError, OverflowError):
            continue
        raise AssertionError("bad arguments went through")
    assert native.matrix_multiply([], []) == [] and native.matrix_factor([[half]], Num(0))[2] == 1


if __name__ == "__main__":
    if not BUILT:
        sys.exit("The C++ core is not built. Run: pip install -e .")
    wanted = [arg for arg in sys.argv[1:] if not arg.isdigit()]
    for arg in sys.argv[1:]:
        if arg.isdigit():
            CASES = int(arg)
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not wanted or name in wanted):
            test(CASES) if test.__defaults__ else test()
            print("ok", name, flush=True)
