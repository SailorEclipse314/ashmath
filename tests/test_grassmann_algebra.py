"""Checks Grassmann numbers: python tests/test_grassmann_algebra.py

Random numbers are put into the laws, and Pfaffians, determinants and averages are compared with integrals."""

import random

from checks import close, method_examples, raises, run
from ashmath import *

G = GrassmannAlgebra(5)
rng = random.Random(2)


def number(odd=None):
    x = sum((rng.randint(-3, 3) * b for b in G.basis()), G(0))
    return x if odd is None else x.odd if odd else x.even


def near(x, y=0, digits=42):
    assert all(abs(c) < Num(10) ** -digits for c in (x - y)._parts.values()), f"{x} is not {y}"


def test_laws():
    for _ in range(15):
        x, y, z = number(), number(), number()
        assert x * (y * z) == (x * y) * z and (x + y) * z == x * z + y * z and x - x == 0
        a, b, even = number(True), number(True), number(False)
        assert a * b == -(b * a) and a * a == 0 and even * x == x * even
        assert x.even + x.odd == x and x.body + x.soul == x and sum((x.grade(k) for k in range(6)), G(0)) == x
        assert (x * y).reverse() == y.reverse() * x.reverse()
        u = x - x.body + 2
        assert u * u.inverse() == 1 and u ** 3 == u * u * u and u ** -2 * u ** 2 == 1 and u ** 0 == 1
    raises(ZeroDivisionError, lambda: 1 / G.generators()[0])
    raises(ValueError, lambda: G.generators()[0] + GrassmannAlgebra("a").generators()[0])
    raises(ValueError, GrassmannAlgebra, "a a")
    raises(ValueError, GrassmannAlgebra, "")
    a, b = GrassmannAlgebra("a b").generators()
    assert repr((1 + I) * a - b / 4 + 1) == "1 + (1 + i)*a - 0.25*b"
    assert (a * b)[a, b] == 1 and (a * b)["b", "a"] == -1 and (a * b)[a, a] == 0


def test_functions():
    x = number(False)
    x = x - x.body + 2
    near(x.ln().exp(), x)
    near(x.sqrt() ** 2, x)
    near(x.sin() ** 2 + x.cos() ** 2, 1)
    near(x ** Num("1.5"), x * x.sqrt())
    near(x.apply(exp), x.exp())
    a, b = G.generators()[:2]
    near((3 + a * b).apply(gamma), 2 + 2 * digamma(3) * a * b)
    y = number(False)
    near((x + y).exp(), x.exp() * y.exp(), 35)
    raises(ValueError, (a * b).sqrt)


def test_calculus():
    e = G.generators()
    for _ in range(10):
        x, y = number(), number()
        for k in (0, 2, 4):
            turned = x.even - x.odd
            assert (x * y).derivative(e[k]) == x.derivative(e[k]) * y + turned * y.derivative(e[k])
        assert x.derivative(e[1], e[3]) == -x.derivative(e[3], e[1]) == x.derivative(e[3]).derivative(e[1])
        assert x.even.derivative(e[0], right=True) == -x.even.derivative(e[0]) and x.odd.derivative(e[0], right=True) == x.odd.derivative(e[0])
        shift = e[1] - 2 * e[3]
        assert x.replace(e1=e[0] + shift).integral(e[0]) == x.integral(e[0])                      # a shift changes nothing
        assert x.replace(e1=2 * e[0]).integral(e[0]) == 2 * x.integral(e[0])
        assert berezin_integral(x) == x.integral(*reversed(e)).body
    raises(ValueError, e[0].replace, e1=1)
    raises(ValueError, e[0].derivative, "x")
    raises(TypeError, berezin_integral, 3)


def test_pfaffians():
    for n in (2, 4, 6, 7):
        M = [[Num(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i):
                M[i][j] = Num(rng.randint(-5, 5), rng.randint(-2, 2))
                M[j][i] = -M[i][j]
        H = GrassmannAlgebra(n)
        e = H.generators()
        weight = sum((M[i][j] * e[i] * e[j] for i in range(n) for j in range(i + 1, n)), H(0)).exp()
        close(berezin_integral(weight), pfaffian(M), 40)
        close(pfaffian(M) ** 2, det(M), 38)
        if n in (4, 6):
            for places in ((0, 1), (2, 0), (3, 1, 0, 2), ()):
                product = H(1)
                for i in places:
                    product = product * e[i]
                close(wick_average(M, *places), berezin_integral(product * weight) / berezin_integral(weight), 40)
            assert wick_average(M, 1) == wick_average(M, 1, 1) == 0
    assert pfaffian([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]]) == -1
    raises(ValueError, pfaffian, [[0, 1], [1, 0]])
    raises(ValueError, wick_average, Matrix.zeros(2), 0, 1)


def test_geometry():
    E = GrassmannAlgebra("x y z w")
    v = E.vector
    a, b, c, d = v(1, 2, 0, 1), v(0, 1, 3, 1), v(4, 0, 1, 1), v(2, 2, 2, 1)
    close(berezin_integral(a * b * c * d), det([list(x.vector()) for x in (a, b, c, d)]))
    assert (a * b).meet(a * c * d) == (a * b).meet(a * c * d)
    point = (a * b).meet(a * c * d).vector()                                 # that is a, up to its size
    close(point / point[3], a.vector())
    for x in (a, a * b, a * b * c, a * b * c * d):
        found = E(1)
        for u in x.factors():
            found = found * v(u)
        near(found, x)
    assert not (a * b + v(0, 0, 0, 1) * v(1, 5, 5, 0)).is_blade() and (a + a * b).factors() is None and E(3).is_blade()
    assert a.contract(b) == dot(a.vector(), b.vector())
    for s in E.basis():
        assert s * s.dual() == E.volume()
    volume = differentials("x y z")
    w = wedge(*volume[:2])
    assert w.degree == 2 and (volume[0] * volume[0]).is_zero()                 # the same rules as for forms


def test_over_a_ring():
    P = PolynomialRing(QQ, "p", "q")
    p, q = P.variables
    H = GrassmannAlgebra("a b", over=P)
    a, b = H.generators()
    assert (p + q * a) * (1 + b) == p + q * a + p * b + q * a * b
    assert berezin_integral((p * a * b).exp()) == p
    assert (p * a + q * b).factors() == [[p, q]]
    raises(ValueError, (p * a * b).factors)
    c, d = GrassmannAlgebra("c d", over=GF(7)).generators()
    assert ((c + 3 * d) * (2 * c + d)).is_blade()
    raises(TypeError, (1 + a * b).ln)


def test_operators():
    n = 3
    ops = fermion_operators(n)
    one, zero = Matrix.identity(8), Matrix.zeros(8)
    H = GrassmannAlgebra(n)
    basis = H.basis()
    for j, a in enumerate(ops):
        for k, b in enumerate(ops):
            assert a @ b + b @ a == zero and a @ b.T + b.T @ a == (one if j == k else zero)
        for column, x in enumerate(basis):                                   # the same as the derivative
            image = x.derivative(H.generators()[j])
            assert image == sum((a[row, column] * y for row, y in enumerate(basis)), H(0))
    raises(ValueError, fermion_operators, 0)


def test_supermatrices():
    def block(m, n, odd):
        return [[number(odd) + (6 if i == j and not odd else 0) for j in range(n)] for i in range(m)]

    def matrix(p, q):
        return Supermatrix(block(p, p, False), block(p, q, True), block(q, p, True), block(q, q, False))
    for p, q in ((1, 1), (2, 1), (2, 2)):
        M, N = matrix(p, q), matrix(p, q)
        assert (M @ N).supertrace() == (N @ M).supertrace() and M + N - N == M
        near((M @ N).berezinian(), M.berezinian() * N.berezinian(), 25)
        one = M @ M.inverse()
        for i in range(p + q):
            for j in range(p + q):
                near(one[i, j], int(i == j), 35)
    a, b = G.generators()[:2]
    raises(ValueError, Supermatrix, [[a]], [[a]], [[b]], [[1]])
    raises(ValueError, Supermatrix, [[1]], [[0]], [[0]], [[1]])
    raises(ZeroDivisionError, Supermatrix([[1]], [[a]], [[b]], [[a * b]]).berezinian)
    raises(ZeroDivisionError, Supermatrix([[a * b]], [[a]], [[b]], [[1]]).inverse)


def test_method_examples():
    method_examples(GrassmannAlgebra, GrassmannNumber, Supermatrix)


if __name__ == "__main__":
    run(globals())
