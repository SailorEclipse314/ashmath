"""Quick checks with known answers. Run: python tests/test_ashmath.py"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import ashmath
from ashmath import *


def close(a, b, digits=48):
    a, b = Num(a), Num(b)
    assert abs(a - b) <= Num(10) ** -digits * max(abs(b), Num(1)), f"{a} is not {b}"


def test_core():
    assert Num("0.1") + Num("0.2") == Num("0.3")
    assert str(Num("3+4i") * Num("3-4i")) == "25"
    close(exp(I * pi()), -1)
    assert dot(Vector(1, 2, 3), Vector(4, 5, 6)) == 32
    assert det(Matrix([[1, 2], [3, 4]])) == -2
    assert str(legendre(4)) == "(35*x**4 - 30*x**2 + 3)/8"


def test_linear_algebra():
    A = Matrix([[2, 1], [1, 2]])
    assert [Num(v) for v in eigenvalues(A)] == [1, 3]
    assert rank(Matrix([[1, 2], [2, 4]])) == 1
    q, r = qr(A)
    assert dimension(Vector(1, 0, 0), Vector(0, 1, 0), Vector(1, 1, 0)) == 2
    close((q @ r)[0][0] if hasattr(q, "__matmul__") else (q * r)[0][0], 2, 45)


def test_calculus():
    assert str(derivative(lambda x: x**2 * sin(x))) == "lambda x: x**2*cos(x) + 2*x*sin(x)"
    assert str(partial(lambda x, y: x**2 * y, "x")) == "lambda x, y: 2*x*y"
    close(integral(0, pi(), sin), 2, 14)
    close(find_root(lambda x: x**2 - 2, 1), sqrt(2))
    close(contour_integral(lambda z: 1/z, circle(0, 1)), 2 * pi() * I, 13)
    close(nsum(lambda n: 1/n**2, 1, inf), pi()**2 / 6)
    close(nprod(lambda n: 4*n**2 / (4*n**2 - 1), 1, inf), pi() / 2)
    close(limit(lambda n: (1 + 1/n)**n, inf), e())
    close(gauss_quadrature(lambda x: x**4, 5, "hermite"), 3 * sqrt(pi()) / 4)


def test_differential_equations():
    close(solve_ode(lambda t, y, dy: -y, 0, [1, 0])(2), cos(2), 14)
    close(solve_bvp(lambda t, y, dy: -y, 0, pi()/2, left=[0, None], right=[1, None])(1), sin(1), 13)
    u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1), boundary={"all": 0},
                  initial=lambda x: sin(pi() * x))
    close(u(Num("0.1"), Num("0.5")), exp(-pi()**2 / 10), 9)


def test_number_theory():
    assert isprime(2**61 - 1) and primepi(10**6) == 78498
    assert factorint(360) == {2: 3, 3: 2, 5: 1}
    assert totient(36) == 12 and bernfrac(10) == (5, 66)
    assert ramanujan_tau(12) == -370944


def test_special():
    close(gamma(Num("0.5")), sqrt(pi()))
    close(zeta(2), pi()**2 / 6)
    close(polylog(2, 1), pi()**2 / 6)
    close(hyper([1, 1], [2], Num("0.5")), 2 * ln(2))
    close(erf(1) + erfc(1), 1)
    close(lambertw(1) * exp(lambertw(1)), 1)
    close(besselj(Num("0.5"), 1), sqrt(2 / pi()) * sin(1))
    close(ellipfun("sn", 1, 0), sin(1))
    close(jinvariant(I), 1728, 44)


def test_every_name_is_there():
    for name in ashmath.__all__:
        assert hasattr(ashmath, name), name


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
