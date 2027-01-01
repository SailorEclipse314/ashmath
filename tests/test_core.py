"""Checks numbers, vectors, matrices and polynomials against known answers.

Run: python tests/test_core.py [names of tests] [--python]
"""

from checks import TINY, close, raises, run

import ashmath
from ashmath import *
from ashmath.core import arithmetic, compiled, constants, expressions, integers, precision, state

THIRD = Num(1) / 3
SOME = [Num("0.3"), Num("-0.7"), Num("2.4"), Num("0.4", "1.1"), Num("-1.6", "-0.8")]


# num.py, number.py, arithmetic.py, text.py

def test_reading_and_printing():
    for written, printed in [("0.10", "0.1"), ("-5", "-5"), ("1e3", "1000"), ("3+4i", "3 + 4i"),
                             ("-i", "-i"), ("2.5e-3", "0.0025"), (0.1, "0.1"), (7, "7")]:
        assert str(Num(written)) == printed, written
    assert str(Num(1, -2)) == "1 - 2i" and repr(Num(2)) == "2" and repr([Num("0.5"), Num(1, 2)]) == "[0.5, 1 + 2i]"
    assert f"{Num('3.14159'):.2f}" == "3.14"
    for bad in ("", "abc", "1/3", "1..2"):
        raises(ValueError, Num, bad)


def test_arithmetic():
    assert Num("0.1") + Num("0.2") == Num("0.3") and Num(2) ** 200 == 2**200
    assert Num("3+4i") / Num("1-2i") == Num("-1+2i")
    assert (Num(-5) // 2, Num(-5) % 3, Num(2) ** -1) == (-3, 1, Num("0.5"))
    assert int(Num("-2.7")) == -2 and float(Num("0.1")) == 0.1 and complex(Num(1, 2)) == 1 + 2j
    assert round(Num("2.567"), 2) == Num("2.57") and hash(Num(3)) == hash(3)
    assert abs(Num(3, 4)) == 5 and I * I == -1 and Num(2) < Num("2.5") and not Num(0)
    raises(ZeroDivisionError, lambda: Num(1) / 0)
    raises(ZeroDivisionError, lambda: Num(0) ** -1)
    raises(TypeError, lambda: I < 1)


def test_precision():
    try:
        for digits in (5, 20, 120):
            Num.precision = digits
            assert str(Num(1) / 3) == "0." + "3" * digits
        assert str(pi()).startswith("3.14159265358979323846264338327950288419716939937510582097494459")
        assert str(e()).startswith("2.71828182845904523536028747135266249775724709369995957496696762")
    finally:
        Num.precision = 50


# functions.py, constants.py

def test_elementary_functions():
    """Each function against others, so that a mistake in one shows."""
    for z in SOME:
        close(exp(z), cosh(z) + sinh(z))
        close(exp(I * z), cos(z) + I * sin(z))
        close(sin(z) ** 2 + cos(z) ** 2, 1)
        close(cosh(z) ** 2 - sinh(z) ** 2, 1)
        close([tan(z), cot(z), sec(z), csc(z), tanh(z)],
              [sin(z) / cos(z), cos(z) / sin(z), 1 / cos(z), 1 / sin(z), sinh(z) / cosh(z)])
        close([exp(ln(z)), sin(asin(z)), cos(acos(z)), tan(atan(z))], [z] * 4)
        close([sinh(asinh(z)), cosh(acosh(z)), tanh(atanh(z))], [z] * 3)
        close([sqrt(z) ** 2, root(z, 5) ** 5, 3 ** log(z, 3)], [z] * 3)
        close(asin(z) + acos(z), pi() / 2)
        assert z.sin() == sin(z) and z.root(3) == root(z, 3) and z.ln() == ln(z)
    close([sin(pi() / 6), cos(pi() / 3), tan(pi() / 4), atan(1) * 4], ["0.5", "0.5", 1, pi()])
    close([ln(2), exp(1)], ["0.693147180559945309417232121458176568075500134360255", e()])
    assert log(1000) == 3 and log(8, 2) == 3 and root(8, 3) == 2 and sqrt(-4) == 2 * I
    assert log(Num("0.001")) == -3
    raises(ValueError, ln, 0)


def test_reciprocal_functions():
    for z in SOME:
        close([sech(z), csch(z), coth(z)], [1 / cosh(z), 1 / sinh(z), cosh(z) / sinh(z)])
        close([sec(asec(z)), csc(acsc(z)), cot(acot(z))], [z] * 3)
    close([asec(2), asec(-2), acsc(-2), acot(1), acot(-1), acot(0)],
          [pi() / 3, 2 * pi() / 3, -pi() / 6, pi() / 4, -pi() / 4, pi() / 2])
    raises(ZeroDivisionError, coth, 0)
    tiny = Num(10) ** -40                                  # sec(y) is about 1 + y**2/2
    close(asec(1 + tiny) / sqrt(2 * tiny), 1 - 5 * tiny / 12, 48)
    close(asec(1 + tiny) + acsc(1 + tiny), pi() / 2, 49)
    for f in (sech, csch, coth, asec, acsc, acot):
        for x in ("1.5", "-2.5"):
            h, x = Num(10) ** -20, Num(x)
            close(derivative(f)(x), (f(x + h) - f(x - h)) / (2 * h), 28)
            box = f(Interval(x, x + Num("0.1")))
            assert all(f(x + Num(k) / 100) in box for k in range(1, 10))
    assert derivative(acot)(0) == -1 and str(derivative(sech)) == "lambda x: -sinh(x)/cosh(x)**2"


def test_atan2():
    for k in range(-7, 9):
        t = k * pi() / 8
        close(atan2(3 * sin(t), 3 * cos(t)), t)
    assert atan2(0, 1) == atan2(0, 0) == 0 and atan2(0, -1) == pi()
    raises(ValueError, atan2, 1, I)
    f = lambda t: atan2(t**2, 1 - t)
    close(derivative(f)(3), (6 * (1 - 3) + 9) / Num(4 + 81))
    for y, x in ((1, 2), (1, -2), (-1, 2), (-1, -2), (2, 0), (-2, 0)):
        box = atan2(Interval(y, y + Num("0.5")), Interval(x, x + Num("0.5")))
        assert box.width < 1
        for i in range(1, 5):
            for j in range(1, 5):
                assert atan2(y + Num(i) / 10, x + Num(j) / 10) in box
    raises(ValueError, atan2, Interval(-1, 1), Interval(-2, -1))
    raises(ValueError, atan2, Interval(-1, 1), Interval(-1, 1))
    f = lambda t: atan2(1, t)
    close(proven_integral(-1, 1, f).midpoint, pi(), 14)


def test_steps():
    for x, low, high in [("2.7", 2, 3), ("-2.7", -3, -2), (4, 4, 4), (0, 0, 0), ("-0.5", -1, 0),
                         ("1e-200000", 0, 1), ("-1e-200000", -1, 0), ("1e200000", Num("1e200000"), Num("1e200000"))]:
        assert (floor(x), ceil(x)) == (low, high), x
    assert [sign(x) for x in (7, "-0.1", 0, Num(3, 4))] == [1, -1, 0, Num("0.6+0.8i")]
    raises(ValueError, floor, I)
    assert floor(Interval("1.5", "3.2")) == Interval(1, 3) and ceil(Interval(1, "1.5")) == Interval(1, 2)
    assert sign(Interval(-1, 2)) == Interval(-1, 1)
    assert derivative(lambda x: floor(x) * x)("2.5") == 2 and derivative(sign)(3) == 0
    raises(ValueError, antiderivative, floor)              # floor's slope is 0, but it isn't constant
    assert 3 in proven_integral(0, 3, floor)


def test_parts_of_numbers():
    z = Num("3-4i")
    assert (real(z), imag(z), conjugate(z)) == (3, -4, Num("3+4i"))
    assert is_real(5) and not is_real(z) and is_integer("3.0") and not is_integer("3.5")
    close([arg(I), arg(-1), arg(Num(1, -1))], [pi() / 2, pi(), -pi() / 4])


# integers.py, arithmetic.py, constants.py, precision.py, state.py

def test_helpers():
    assert integers._gcd(84, 36) == 12 and integers._binomial(10, 3) == 120
    assert arithmetic._norm(1200, 0) == (12, 2)
    assert Num._make((constants._ln((2, 0), 50), (0, 0))) == ln(2)
    assert precision._fraction_near(Num(22) / 7, 40) == (22, 7)
    assert precision._fraction_near(pi(), 40) is None
    assert precision._whole_number(Num(3), "this") == 3
    raises(ValueError, precision._whole_number, Num("3.5"), "this")
    assert state.LIBRARY["sin"] is sin and state.LIBRARY["zeta"] is zeta


# dual.py, expressions.py, compiled.py

def test_formulas():
    for f, printed in [(lambda x: x * x, "x**2"), (lambda x: 2 * x + 3 * x, "5*x"),
                       (lambda x: sin(x) / x, "sin(x)/x"), (lambda x: 0 * x + 1, "1")]:
        assert str(formula(f)) == "lambda x: " + printed
    assert str(formula(lambda x, y: x + y * y)) == "lambda x, y: y**2 + x"
    x = expressions.Expr("x", 0)
    assert str(x + x) == "2*x"
    f = compiled._compiled(lambda x: exp(x) * x + 1, 1)
    close(f(Num(2)), 2 * exp(2) + 1)


# vector.py

def test_vectors():
    v, w = Vector(1, 2, 3), Vector([4, 5, 6])
    assert v + w == Vector(5, 7, 9) and v - w == Vector(-3, -3, -3) and -v == Vector(-1, -2, -3)
    assert 2 * v == v * 2 == Vector(2, 4, 6) and v / 2 == Vector("0.5", 1, "1.5")
    assert dot(v, w) == v.dot(w) == 32 and cross(v, w) == v.cross(w) == Vector(-3, 6, -3)
    assert abs(Vector(3, 4)) == 5 and Vector(3, 4).unit() == Vector("0.6", "0.8")
    assert v[0] == 1 and len(v) == 3 and list(v) == [1, 2, 3]
    a, b = Vector(1, 2, 3, 4, 5, 6, 7), Vector(3, -1, 4, 1, -5, 9, 2)
    c = cross(a, b)                                  # perpendicular, and of the right length
    assert dot(a, c) == dot(b, c) == 0 and dot(c, c) == dot(a, a) * dot(b, b) - dot(a, b) ** 2
    raises(ValueError, lambda: v + Vector(1, 2))
    raises(ValueError, cross, Vector(1, 2), Vector(3, 4))
    raises(ZeroDivisionError, Vector(0, 0).unit)


def test_vector_functions():
    r = Vector(cos, sin, lambda t: t)
    assert isinstance(r, VectorFunction) and r(0) == Vector(1, 0, 0)
    assert str(derivative(r)) == "lambda t: Vector(-sin(t), cos(t), 1)"
    close(integral(0, pi(), r), Vector(0, 2, pi() ** 2 / 2), 14)
    t = Num("0.7")
    close(dot(r, derivative(r))(t), t)
    close(cross(r, derivative(r))(t), cross(r(t), derivative(r)(t)))


# matrix.py, floats.py

def test_matrices():
    A, B = Matrix([[1, 2], [3, 4]]), Matrix([[0, 1], [1, 0]])
    assert A + B == Matrix([[1, 3], [4, 4]]) and A - B == Matrix([[1, 1], [2, 4]])
    assert A @ B == A * B == Matrix([[2, 1], [4, 3]]) and A @ Vector(1, 1) == Vector(3, 7)
    assert A**3 == A @ A @ A and A**0 == Matrix.identity(2) and A**-1 == inverse(A)
    assert det(A) == -2 and inverse(A) == Matrix([[-2, 1], ["1.5", "-0.5"]])
    close(solve(A, Vector(5, 6)), Vector(-4, "4.5"))
    close(A @ solve(A, B), B)
    assert A.trace() == 5 and A.T == Matrix([[1, 3], [2, 4]]) and A.shape == (2, 2)
    assert Matrix([[I, 1]]).H == Matrix([[-I], [1]])
    assert A[0, 1] == 2 and A[0] == Vector(1, 2) and A.column(1) == Vector(2, 4)
    assert Matrix.from_columns([Vector(1, 3), Vector(2, 4)]) == A
    assert Matrix.zeros(2, 3).shape == (2, 3)
    assert Matrix.diagonal([1, 2]) == Matrix([[1, 0], [0, 2]])
    raises(ValueError, det, Matrix([[1, 2]]))
    raises(ZeroDivisionError, inverse, Matrix([[1, 2], [2, 4]]))
    fast = Matrix([[1, 2], [3, 4]], fast=True)
    assert fast.is_fast and (fast @ fast)[1, 1] == 22 and det(fast) == -2


def test_singular_matrices():
    """Rounding must not hide that a matrix is singular, or invent it."""
    magic = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    shared = Matrix([[1, 0, -2, 2], [-2, -2, -1, 1], [-2, -2, 0, 0], [-1, -2, 0, 0]])
    decimals = Matrix([[1, "0.1", "0.3"], ["0.2", "0.02", "0.06"], [5, 7, "1.1"]])
    unreal = Matrix([[1, I, 2], [I, -1, 3], [3, 3 * I, 7]])
    for A in (magic, shared, decimals, unreal):
        n = A.shape[0]
        assert det(A) == 0 and not A.is_invertible()
        raises(ZeroDivisionError, inverse, A)
        raises(ZeroDivisionError, lambda: A**-1)
        raises(ZeroDivisionError, solve, A, Vector([1] * n))
        raises(ZeroDivisionError, solve, A, Matrix.identity(n))
    # almost singular, but not quite
    big = 10**70
    A = Matrix([[big, big + 1], [big - 1, big]])
    assert det(A) == 1 and inverse(A) == Matrix([[big, -big - 1], [1 - big, big]])
    A = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9 + Num("1e-45")]])
    close(det(A) * 10**45, -3)
    close(solve(A, A @ Vector(3, -1, 2)), Vector(3, -1, 2))
    assert det(Matrix([[1, 0], [0, "1e-80"]])) == Num("1e-80")


def test_kinds_of_matrix():
    rotation = Matrix([["0.6", "-0.8"], ["0.8", "0.6"]])
    hermitian = Matrix([[2, I], [-I, 2]])
    assert rotation.is_orthogonal() and rotation.is_unitary() and not rotation.is_symmetric()
    assert hermitian.is_hermitian() and not hermitian.is_symmetric()
    assert hermitian.is_positive_definite() and not Matrix([[1, 2], [2, 1]]).is_positive_definite()
    upper = Matrix([[1, 2], [0, 3]])
    assert upper.is_upper_triangular() and upper.T.is_lower_triangular() and not upper.is_diagonal()
    assert upper.is_invertible() and not Matrix([[1, 2], [2, 4]]).is_invertible()
    assert upper.is_square() and not Matrix([[1, 2]]).is_square()


# polynomial.py

def test_polynomials():
    p, q = Polynomial([1, 0, -2]), Polynomial([1, 1])
    assert str(p) == "-2*x**2 + 1" and str(Polynomial(["0.5", "0.25"])) == "(x + 2)/4"
    assert p.degree == 2 and p.coefficients == [1, 0, -2] and p(3) == -17
    assert p * q == Polynomial([1, 1, -2, -2]) and p + q == Polynomial([2, 1, -2])
    assert p - p == Polynomial([0]) and 3 - q == Polynomial([2, -1])
    assert p.derivative() == Polynomial([0, -4])
    third = Polynomial([1, 0, 1]).antiderivative()
    assert third.exact == [(0, 1), (1, 1), (0, 1), (1, 3)]
    assert third.denominator == 3 and third.numerators == [0, 3, 0, 1]
    close(p.roots(), [-sqrt(Num("0.5")), sqrt(Num("0.5"))])
    close([derivative(p)(3), integral(0, 1, p)], [-12, THIRD], 14)
    # (x - 1)**20 near 1, where the terms cancel almost completely
    q = Polynomial([1])
    for _ in range(20):
        q = q * Polynomial([-1, 1])
    assert abs(q(Num("1.01")) / Num("1e-40") - 1) < TINY


def test_dividing_polynomials():
    p, q = Polynomial([1, -4, 0, 7, 2, "0.5"]), Polynomial([3, 0, -2])
    for a, b in ((p, q), (q, p), (p, Polynomial([5])), (Polynomial([0]), q), (p * q, q)):
        quotient, rest = divmod(a, b)
        assert quotient * b + rest == a and (rest.degree < b.degree or rest == 0)
        assert a // b == quotient and a % b == rest
    assert p * q / q == p and p / 2 == p * Num("0.5") and 6 / Polynomial([2]) == Polynomial([3])
    assert Polynomial([-1, 0, 0, 1]) / Polynomial([-1, 1]) == Polynomial([1, 1, 1])
    raises(ValueError, lambda: p / q)
    raises(ZeroDivisionError, lambda: p / Polynomial([0]))
    raises(ZeroDivisionError, lambda: p % 0)


def test_every_folder_exports_its_names():
    for folder in ("core", "number_theory", "linear_algebra", "calculus", "special",
                   "differential_equations"):
        module = getattr(ashmath, folder)
        for name in module.__all__:
            found = getattr(ashmath, name)          # perhaps with a layer over it, for use_floats()
            assert getattr(module, name) in (found, getattr(found, "__wrapped__", None)), name
            assert name in ashmath.__all__, name


if __name__ == "__main__":
    run(globals())
