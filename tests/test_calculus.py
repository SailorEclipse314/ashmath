"""Checks derivatives, integrals, roots, sums and limits against known answers.

Run: python tests/test_calculus.py [names of tests] [--python]
"""

from checks import close, raises, run

from ashmath import *

HALF = Num("0.5")


# derivatives.py

def test_derivatives():
    assert str(derivative(lambda x: x**2 * sin(x))) == "lambda x: x**2*cos(x) + 2*x*sin(x)"
    x = Num("0.6")
    for f, df in [(exp, exp), (ln, lambda x: 1 / x), (sin, cos), (tan, lambda x: sec(x) ** 2),
                  (asin, lambda x: 1 / sqrt(1 - x * x)), (atan, lambda x: 1 / (1 + x * x)),
                  (sinh, cosh), (tanh, lambda x: 1 - tanh(x) ** 2), (atanh, lambda x: 1 / (1 - x * x)),
                  (sqrt, lambda x: 1 / (2 * sqrt(x))), (lambda x: x**x, lambda x: x**x * (ln(x) + 1)),
                  (lambda x: 1 / x**3, lambda x: -3 / x**4)]:
        close(derivative(f)(x), df(x))
    close(derivative(lambda x: exp(x * x), 5)(1), 312 * e(), 44)
    close(derivative(lambda z: z**3)(I), -3)
    assert derivative(lambda x: x**3 if x > 0 else -x)(2) == 12          # with an if


def test_partial_derivatives():
    f = lambda x, y: x**2 * y + sin(x * y)
    close(partial(f, "x")(1, 2), 4 + 2 * cos(2))
    close(partial(f, 1)(1, 2), 1 + cos(2))
    close(partial(f, "x", "y")(1, 2), 2 + cos(2) - 2 * sin(2))
    assert str(partial(f, "x")) == "lambda x, y: 2*x*y + y*cos(x*y)"
    J = jacobian(Vector(lambda x, y: x * y, lambda x, y: x + y**2))
    assert str(J) == "lambda x, y: Matrix([[y, x], [1, 2*y]])"
    assert J(1, 2) == Matrix([[2, 1], [1, 4]])
    assert str(formula(lambda x: x * x)) == "lambda x: x**2"


# integrals.py

def test_integrals():
    close(integral(0, 1, lambda x: exp(-x**2), precision=40), sqrt(pi()) / 2 * erf(1), 39)
    close(integral(0, 1, ln), -1, 14)                                    # blows up at 0
    close(integral(0, 4, sqrt), Num(16) / 3, 14)                          # steep at 0
    close(integral(0, 1 + I, lambda z: z**2), (1 + I) ** 3 / 3, 14)
    close(integral(2, 0, lambda x: x), -2, 14)
    close(integral([0, 0], [1, lambda x: x], lambda x, y: x * y, n=2), "0.125", 14)
    close(integral(0, 1, lambda x, y, z: x * y * z, n=3, precision=8), "0.125", 7)
    raises(ArithmeticError, integral, 0, 1, lambda x: 1 / x)


# roots.py

def test_find_root():
    close(find_root(cos, 1), pi() / 2)
    close(find_root(lambda x: x**2 + 1, 1 + I), I)
    r = find_root(lambda x: x**3 - x - 1, (1, 2))
    close(r**3 - r, 1, 47)
    close(find_root(lambda x: exp(x) - 5, 1, precision=80), ln(5), 48)
    raises(ValueError, find_root, lambda x: x - 1, (2, 3))
    raises(ArithmeticError, find_root, exp, 0)


def test_polynomial_roots():
    close(polyroots([1, -6, 11, -6]), [1, 2, 3])
    close(polyroots([1, -3, 3, -1]), [1, 1, 1])
    close(polyroots([1, 0, 1]), [-I, I])
    assert polyroots([2, 4]) == [-2] and polyroots([5]) == []
    wilkinson = Polynomial([1])
    for k in range(1, 16):                              # tiny errors would move these a lot
        wilkinson = wilkinson * Polynomial([-k, 1])
    close(wilkinson.roots(), list(range(1, 16)))


# optimization.py

def test_minimum_of_one_variable():
    x, value = minimize(lambda x: x**2 - 4 * x, 1)
    assert (x, value) == (2, -4)
    close(list(maximize(sin, 1)), [pi() / 2, 1], 49)
    close(list(minimize(lambda x: x * ln(x), 1)), [exp(-1), -exp(-1)], 49)
    close(minimize(gamma, 1).x, "1.4616321449683623412626595423257213284681962040064", 48)
    close(find_root(digamma, 1), minimize(gamma, 1).x, 48)
    assert minimize(lambda x: (x - 1)**4 + 1, 3) == (1, 1)               # very flat
    assert minimize(lambda x: x**4, 1) == (0, 0)
    close(minimize(cos, 0).x, pi())                                      # starts on a hilltop
    third = lambda x: (x - Num(1) / 3)**2 + 2
    close(minimize(third, 5, precision=80).x * 3, 1, 49)
    assert len(str(minimize(third, 5, precision=80).x)) == 82
    assert str(minimize(third, 5, precision=5).x) == "0.33333"


def test_minimum_at_a_corner():
    assert minimize(abs, 3) == (0, 0)
    close(minimize(lambda x: abs(x - sqrt(2)) + 1, 5).x, sqrt(2), 49)
    assert minimize(lambda x: (x - 1)**2 if x > 0 else 1 - x, 3) == (1, 0)
    assert minimize(sqrt, 1) == (0, 0)                                   # the edge of where f is real
    assert minimize(lambda x: abs(x - 1) + abs(x + 1), 5).value == 2     # level from -1 to 1


def test_minimum_in_an_interval():
    f = lambda x: x**3 - x
    close(minimize(f, (-1, 3)).x, 1 / sqrt(3), 49)
    assert minimize(f, (-3, 3)) == (-3, -24)                             # at an end
    assert maximize(f, (3, -3)) == (3, 24)
    x, value = maximize(lambda x: x * (10 - 2 * x)**2, (0, 5))
    close([x, value], [Num(5) / 3, Num(2000) / 27])
    bumpy = lambda x: sin(x) + sin(10 * x / 3)                           # the lowest of three dips
    close(list(minimize(bumpy, ("2.7", "7.5"))), ["5.14573529025612", "-1.89959934915211"], 13)
    close(maximize(sin, (0, 100)).x, pi() / 2)                           # the first of many
    assert minimize(lambda x: exp(x * x), (-25, 24)) == (0, 1)


def test_minimum_of_several_variables():
    assert minimize(lambda x, y: (1 - x)**2 + 100 * (y - x * x)**2, ["-1.2", 1]) == (Vector(1, 1), 0)
    assert maximize(lambda x, y: x * y * (3 - x - y), ["0.5", "0.5"]) == (Vector(1, 1), 1)
    x, value = minimize(lambda x, y: x * ln(x) + (y - x)**2, Vector(1, 3))
    close(x, Vector(exp(-1), exp(-1)), 48)
    close(value, -exp(-1), 48)
    powell = lambda a, b, c, d: (a + 10 * b)**2 + 5 * (c - d)**2 + (b - 2 * c)**4 + 10 * (a - d)**4
    assert minimize(powell, [3, -1, 0, 1]) == (Vector(0, 0, 0, 0), 0)
    well = lambda x, y: x**4 / 4 - x**2 / 2 + y**2                       # starts on a saddle
    x, value = minimize(well, [0, 0])
    assert abs(x[0]) == 1 and x[1] == 0 and value == Num("-0.25")
    assert minimize(lambda *x: sum((c - i)**2 for i, c in enumerate(x)), [5, 5, 5]).x == Vector(0, 1, 2)
    close(minimize(lambda x, y: gamma(x) + (y - x)**2, [1, 1], precision=20).x,
          Vector(*["1.46163214496836234126"] * 2), 19)
    assert minimize(lambda x, y: 4, [5, 3]) == (Vector(5, 3), 4)


def test_no_minimum():
    for f in (lambda x: x, lambda x: x**3, lambda x: exp(-x), zeta, ln, tan):
        raises(ArithmeticError, minimize, f, 2)
    raises(ArithmeticError, minimize, ln, (0, 1))
    raises(ArithmeticError, maximize, lambda x: sin(x) / x, (0, 1))      # 0 itself is missing
    for f in (lambda x, y: x + y, lambda x, y: x**2 - y**2, lambda x, y: x**3 + y**2,
              lambda x, y: exp(-x) + y**2, lambda x, y: abs(x) + abs(y)):
        raises(ArithmeticError, minimize, f, [0, 0])
        raises(ArithmeticError, minimize, f, [1, 2])
    # integral gives 15 digits, which isn't enough for 50 here
    raises(ArithmeticError, minimize, lambda x, y: integral(0, x, lambda t: exp(t) - 2) + y**2, [1, 1])
    # but its slope is exact, and that is enough with one variable
    assert minimize(lambda x: integral(0, x, lambda t: t - 1), "0.5") == (1, -Num("0.5"))
    raises(ValueError, minimize, sqrt, -2)
    raises(ValueError, minimize, sin, (0, inf))
    raises(ValueError, minimize, sin, I)
    raises(ValueError, minimize, sin, (1, 2, 3))
    raises(ValueError, minimize, lambda x, y: x * y, 1)
    raises(TypeError, minimize, 5, 1)


# constraints.py

def test_minimum_with_constraints():
    assert minimize(lambda x, y: x**2 + y**2, [1, 1], zero=lambda x, y: x + y - 1) == (Vector(0.5, 0.5), 0.5)
    assert minimize(lambda x, y: y - x, [0, 0], nonnegative=lambda x, y: [3 - x, y - 1]) == (Vector(3, 1), -2)
    assert maximize(lambda x, y, z: x * y * z, [1, 1, 2],
                    zero=lambda x, y, z: x * y + y * z + x * z - 3) == (Vector(1, 1, 1), 1)
    # one variable: a rule that matters, one that doesn't, and one right at the lowest point
    for rule, x in ((lambda x: x - 1, 1), (lambda x: x + 1, 0), (lambda x: x, 0)):
        assert minimize(lambda x: x**2, 3, nonnegative=rule) == (x, x)
    # linear, with more rules at the corner than it takes to hold it
    rules = lambda x, y: [1 - x, 1 - y, 2 - x - y, x, y]
    assert maximize(lambda x, y: x + y, [0, 0], nonnegative=rules) == (Vector(1, 1), 2)
    # start is not allowed, and is a saddle of f
    x, value = minimize(lambda x, y: x * y, [0, 0], zero=lambda x, y: x**2 + y**2 - 1)
    assert value == -0.5
    close(abs(x[0]), 1 / sqrt(Num(2)))
    # both kinds at once: problem 71 of Hock and Schittkowski
    x, value = minimize(lambda x, y, z, w: x * w * (x + y + z) + z, [1, 5, 5, 1],
                        zero=lambda x, y, z, w: x**2 + y**2 + z**2 + w**2 - 40,
                        nonnegative=[lambda x, y, z, w: x * y * z * w - 25,
                                     lambda *x: [c - 1 for c in x], lambda *x: [5 - c for c in x]])
    close(value, "17.0140172891563015510151914270838", 30)
    close([x[0], x[1] * x[2] * x[3]], [1, 25])
    close(minimize(lambda x, y: gamma(x) + y**2, [2, 1], zero=lambda x, y: x - y - 1, precision=20).value,
          "0.95540173851391901981", 19)


def test_impossible_constraints():
    f = lambda x, y: x**2 + y**2
    raises(ArithmeticError, minimize, f, [1, 1], zero=[lambda x, y: x - 1, lambda x, y: x - 2])
    raises(ArithmeticError, minimize, lambda x, y: x + y, [1, 1], nonnegative=lambda x, y: x)
    raises(ArithmeticError, minimize, lambda x, y: abs(x) + y, [1, 1], nonnegative=lambda x, y: y)
    raises(ValueError, minimize, sin, (1, 2), zero=cos)
    raises(ValueError, minimize, f, [1, 1], zero=lambda x: x)
    raises(TypeError, minimize, f, [1, 1], zero=3)


# systems.py

def test_systems_of_equations():
    assert find_root(lambda x, y: [x + y - 3, x * y - 2], [0, 5]) == Vector(1, 2)
    assert find_root([lambda x, y: x**2 + y - 11, lambda x, y: x + y**2 - 7], [1, 1]) == Vector(3, 2)
    assert find_root(VectorField(lambda x, y: x - y, lambda x, y: x + y - 2), [5, 1]) == Vector(1, 1)
    half = sqrt(Num("0.5"))
    circle_and_line = lambda x, y: Vector(x**2 + y**2 - 1, x - y)
    close(find_root(circle_and_line, [1, 1]), Vector(half, half))
    close(find_root(lambda x, y: [x**2 + y**2 + 1, x - y], [I, 1]), Vector(half * I, half * I))
    assert find_root(lambda x, y: [(x - 1)**2, y - x], [3, 1]) == Vector(1, 1)      # a double root
    # sizes very far apart: each part has all its digits
    x, y = find_root(lambda x, y: [10**4 * x * y - 1, exp(-x) + exp(-y) - Num("1.0001")], [0, 1])
    close(x * 10**5, 10 / y)
    close(exp(-x) + exp(-y), "1.0001", 48)
    assert find_root(lambda x, y: [x - Num("1e-70"), y * x], [1, 2]) == Vector("1e-70", 0)
    assert find_root(lambda x, y: [gamma(x) - 2, y - x], [2.5, 1]) == Vector(3, 3)
    assert find_root(lambda x, y: [(x if x > 0 else -x) - 2, y - x], [1, 2]) == Vector(2, 2)
    assert find_root(lambda x, k=2: x**k - 4, (1, 3)) == 2      # still one unknown
    raises(ArithmeticError, find_root, lambda x, y: [x**2 + y**2 + 1, x - y], [1, 1])
    raises(ArithmeticError, find_root, lambda x, y: [x - 1, x - 2], [0, 0])
    raises(ValueError, find_root, lambda x, y: x + y, [0, 0])
    raises(ValueError, find_root, lambda x, y: [x, y], [0, 0, 0])


# taylor_series.py

def test_taylor():
    assert str(taylor(sin)) == "lambda x: x - x**3/6 + x**5/120"
    assert str(taylor(ln, 1, 3)) == "lambda x: (x - 1) - (x - 1)**2/2 + (x - 1)**3/3"
    assert str(taylor(lambda x: sin(x) / x)) == "lambda x: 1 - x**2/6 + x**4/120"
    assert str(taylor(lambda x: 0 * x + 7)) == "lambda x: 7"
    assert taylor(abs, -2, 1).coefficients == [2, -1]           # no complex numbers allowed
    t = taylor(exp, 0, 45)
    close(t(1), e())
    close(t[3], Num(1) / 6)
    close(taylor(exp, I, 2).coefficients, [exp(I), exp(I), exp(I) / 2])
    close(taylor(gamma, 1, 1)[1], -euler_gamma())
    close(taylor(normal_cdf, 0, 3).coefficients, [Num("0.5"), normal_pdf(0), 0, -normal_pdf(0) / 6], 40)
    close(derivative(taylor(sin))(0), 1)
    for f in (sqrt, ln, abs, lambda x: 1 / x, lambda x: x ** Num("3.5")):
        raises(ValueError, taylor, f, 0, 4)
    raises(ValueError, taylor, sin, 0, -1)
    raises(TypeError, taylor, 5)


def test_hessian():
    H = hessian(lambda x, y: x**2 * y + y**3)
    assert str(H) == "lambda x, y: Matrix([[2*y, 2*x], [2*x, 6*y]])"
    assert H(1, 2) == Matrix([[4, 2], [2, 12]]) and H(1, 2).is_positive_definite()
    assert hessian(lambda x, y: x * y if x > 0 else 0)(1, 2) == Matrix([[0, 1], [1, 0]])
    raises(TypeError, hessian, 3)


# contours.py

def test_contour_integrals():
    one_over = lambda z: 1 / z
    square = [1 + I, -1 + I, -1 - I, 1 - I, 1 + I]
    ellipse = curve(lambda t: 2 * cos(t) + I * sin(t), 0, 2 * pi())
    for path in (square, ellipse, circle(HALF, 2)):
        close(contour_integral(one_over, path), 2 * pi() * I, 14)
    close(contour_integral(lambda z: exp(z) / z**3, -circle(0, 1)), -pi() * I, 14)
    close(contour_integral(one_over, circle(3, 1)), 0, 14)
    close(contour_integral(exp, line(0, I)), exp(I) - 1, 14)
    close(contour_integral(lambda z: z**2, arc(0, 1, 0, pi())), Num(-2) / 3, 14)
    path = line(0, 1) + line(1, 1 + I)
    assert isinstance(path, Path)
    close(contour_integral(lambda z: z, path), I, 14)
    raises(ArithmeticError, contour_integral, lambda z: 1 / (z - 1), circle(0, 1))


# vector_calculus.py

def test_vector_calculus():
    f = lambda x, y, z: x**2 * y * sin(z)
    F = VectorField(lambda x, y, z: x * y, lambda x, y, z: y * z, lambda x, y, z: z * x)
    close(gradient(f)(1, 2, 3), Vector(4 * sin(3), sin(3), 2 * cos(3)))
    assert str(gradient(lambda x, y: x**2 * y)) == "lambda x, y: Vector(2*x*y, x**2)"
    assert divergence(F)(1, 2, 3) == 6 and curl(F)(1, 2, 3) == Vector(-2, -3, -1)
    close(curl(gradient(f))(1, 2, 3), Vector(0, 0, 0))
    close(divergence(curl(F))(1, 2, 3), 0)
    close(laplacian(f)(1, 2, 3), 4 * sin(3) - 2 * sin(3))
    close(laplacian(lambda x, y, z: 1 / sqrt(x**2 + y**2 + z**2))(1, 2, 3), 0)
    g = lambda x, y: x**2 * y
    close(directional_derivative(g, Vector(3, 4))(1, 2), "3.2")
    close(directional_derivative(g, Vector(3, 4), normalize=False)(1, 2), 16)


def test_vector_fields():
    F = VectorField(lambda x, y: -y, lambda x, y: x)
    G = Vector(lambda x, y: x, lambda x, y: x * y)
    assert isinstance(G, VectorField) and F(1, 2) == F(Vector(1, 2)) == Vector(-2, 1)
    assert (F + G)(2, 3) == Vector(-1, 8) and (F - G)(2, 3) == Vector(-5, -4)
    assert (2 * F)(1, 2) == Vector(-4, 2) and dot(F, G)(2, 3) == 6


def test_line_integrals():
    circle_path = Vector(cos, sin)
    F = VectorField(lambda x, y: -y, lambda x, y: x)
    close(line_integral(F, circle_path, 0, 2 * pi()), 2 * pi(), 14)
    close(line_integral(F, [(0, 0), (1, 0), (1, 1)]), 1, 14)
    close(line_integral(lambda x, y: x * y, circle_path, 0, pi() / 2), HALF, 14)
    f = lambda x, y: x**2 * y                            # a gradient: only the ends matter
    close(line_integral(gradient(f), Vector(lambda t: t, exp), 0, 1), e(), 14)


# series.py

def test_sums():
    close(nsum(lambda n: (-1) ** n / (2 * n + 1), 0, inf), pi() / 4)
    close(nsum(lambda n: 1 / (n**2 + 1), -inf, inf), pi() / tanh(pi()))
    close(nsum(lambda n: HALF**n, 0, inf), 2)
    assert nsum(lambda n: n**2, 1, 100) == 338350
    close(nprod(lambda n: 1 - 1 / n**2, 2, inf), HALF)
    close(nprod(lambda n: n, 1, 10), 3628800)
    raises(ArithmeticError, nsum, lambda n: 1 / n, 1, inf)
    raises(ArithmeticError, nprod, lambda n: 1 + 1 / n, 1, inf)


def test_acceleration():
    def totals(f, count=40):
        found, total = [], Num(0)
        for k in range(1, count + 1):
            total += f(Num(k))
            found.append(total)
        return found
    alternating = totals(lambda k: (-1) ** (k + 1) / k)
    squares = totals(lambda k: 1 / k**2)
    close(shanks(alternating), ln(2), 25)
    close(levin(alternating), ln(2), 25)
    close(richardson(squares), pi() ** 2 / 6, 25)


# limits.py

def test_limits():
    close(limit(lambda x: sin(x) / x, 0), 1)
    close(limit(lambda x: (1 - cos(x)) / x**2, 0), HALF)
    close(limit(lambda x: (x**2 - 4) / (x - 2), 2), 4)
    close(limit(lambda x: x * ln(x), 0, direction=1), 0)
    close(limit(lambda n: (3 * n + 1) / (n - 7), -inf), 3)
    step = lambda x: abs(x) / x
    assert limit(step, 0, direction=1) == 1 and limit(step, 0, direction=-1) == -1
    raises(ArithmeticError, limit, step, 0)


# quadrature.py

def test_gauss_rules():
    """An n-point rule must be exact up to degree 2n - 1."""
    n, a, b = 5, Num("0.5"), Num("1.5")
    even = lambda k, value: value if k % 2 == 0 else Num(0)
    for kind, options, moment in [
            ("legendre", (), lambda k: even(k, Num(2) / (k + 1))),
            ("chebyshev1", (), lambda k: even(k, beta(HALF, Num(k + 1) / 2))),
            ("chebyshev2", (), lambda k: even(k, beta("1.5", Num(k + 1) / 2))),
            ("hermite", (), lambda k: even(k, gamma(Num(k + 1) / 2))),
            ("laguerre", (a,), lambda k: gamma(k + a + 1)),
            ("gegenbauer", (b,), lambda k: even(k, beta(b + HALF, Num(k + 1) / 2)))]:
        nodes, weights = gauss_rule(kind, n, *options)
        assert len(nodes) == len(weights) == n
        for k in range(2 * n):
            total = sum((w * x**k for x, w in zip(nodes, weights)), Num(0))
            close(total, moment(k), 42)
    nodes, weights = gauss_rule("jacobi", n, a, b)       # moments of 1 + x
    for k in range(2 * n):
        total = sum((w * (1 + x) ** k for x, w in zip(nodes, weights)), Num(0))
        close(total, 2 ** (a + b + k + 1) * beta(a + 1, b + k + 1), 42)


def test_gauss_quadrature():
    close(gauss_quadrature(exp, 20, lower=0, upper=1), e() - 1)
    close(gauss_quadrature(lambda x: x**3, 4, "laguerre"), 6)
    close(gauss_quadrature(cos, 25, "hermite"), sqrt(pi()) * exp(Num("-0.25")), 30)


# antiderivatives.py

def shows(F, text):
    assert F.text == text, F.text


def right(f, a=Num("0.3"), b=Num("0.9")):
    """F(b) - F(a) must be the integral, and the printed formula must give F."""
    F = antiderivative(f)
    close(F(b) - F(a), integral(a, b, f), 13)
    close(eval(repr(F))(a), F(a))


def test_antiderivative():
    shows(antiderivative(lambda x: x**2), "x**3/3")
    shows(antiderivative(lambda x: 1 / x), "ln(x)")
    shows(antiderivative(sin), "-cos(x)")
    shows(antiderivative(lambda x: x**2 * exp(x)), "exp(x)*(x**2 - 2*x + 2)")
    shows(antiderivative(lambda x: x * cos(x)), "x*sin(x) + cos(x)")
    shows(antiderivative(lambda x: 1 / (x**2 + 1)), "atan(x)")
    shows(antiderivative(lambda x: 1 / (x**2 + 2 * x + 5)), "atan((x + 1)/2)/2")
    shows(antiderivative(lambda x: 1 / sqrt(1 - x**2)), "asin(x)")
    shows(antiderivative(ln), "x*ln(x) - x")
    shows(antiderivative(tan), "-ln(cos(x))")
    shows(antiderivative(lambda x: x * (x**2 + 1)**7), "(x**2 + 1)**8/16")
    shows(antiderivative(lambda x: 2**x), "2**x/ln(2)")
    shows(antiderivative(lambda x: Num(1) / 3 * x), "x**2/6")
    shows(antiderivative(lambda x: exp(I * x)), "-I*exp(I*x)")
    assert repr(integral(lambda t: t * exp(t**2))) == "lambda t: exp(t**2)/2"      # without limits
    assert repr(derivative(antiderivative(lambda x: x * ln(x)))) == "lambda x: x*ln(x)"
    assert repr(antiderivative(Vector(cos, lambda t: t))) == "lambda t: Vector(sin(t), t**2/2)"


def test_antiderivative_special():
    shows(antiderivative(lambda x: exp(-x**2)), "sqrt(pi())*erf(x)/2")
    shows(antiderivative(lambda x: exp(-x**2 / 2) / sqrt(2 * pi())), "erf(x*sqrt(2)/2)/2")
    shows(antiderivative(lambda x: exp(x) / x), "ei(x)")
    shows(antiderivative(lambda x: sin(x) / x), "si(x)")
    shows(antiderivative(lambda x: 1 / ln(x)), "li(x)")
    shows(antiderivative(digamma), "loggamma(x)")
    shows(antiderivative(erf), "x*erf(x) + exp(-x**2)/sqrt(pi())")
    shows(derivative(erf), "2*exp(-x**2)/sqrt(pi())")
    for f in (lambda x: sin(x**2), lambda x: x**2 * cos(x**2 + x), lambda x: x * erf(x), lambda x: exp(x) / (x + 1),
              lambda x: x**2 * si(x), lambda x: exp(-x) / sqrt(x), lambda x: cos(2 * x + 1) / x**3):
        right(f)


def test_antiderivative_values():
    for f in (lambda x: (x**3 + 2) / (x**2 + 3 * x + 2), lambda x: 1 / (x**4 + 1), lambda x: 1 / (x**5 + 1),
              lambda x: x**5 / (x**2 + x + 1)**3, lambda x: 1 / (x**2 - 2)**2, lambda x: 1 / (x**2 + pi()**2),
              lambda x: 1 / (2 + cos(x)), lambda x: sec(x)**3, lambda x: tan(x / 2)**2, lambda x: sin(x)**4 * cos(x)**3,
              lambda x: 1 / (exp(x) + 1), lambda x: tanh(x)**3, lambda x: exp(-x) * sin(3 * x) * x**2,
              lambda x: sqrt(x**2 + 4), lambda x: x**2 * sqrt(1 - x**2), lambda x: 1 / (x**2 * sqrt(x**2 + x + 1)),
              lambda x: x * sqrt(x + 1), lambda x: exp(sqrt(x)), lambda x: root(x, 3) / (1 + x),
              lambda x: x**2 * ln(x)**3, lambda x: sin(ln(x)), lambda x: x * atan(x), lambda x: x**2 * acos(x),
              lambda x: abs(x - 1), lambda x: cos(x) * exp(sin(x)), lambda x: x * sec(x)**2):
        right(f)


def test_antiderivative_not_found():
    for f in (lambda x: x**x, lambda x: exp(x**3), lambda x: 1 if x > 0 else 0):
        raises(ValueError, antiderivative, f)
    raises(TypeError, antiderivative, 3)
    raises(TypeError, antiderivative, lambda x, y: x * y)


if __name__ == "__main__":
    run(globals())
