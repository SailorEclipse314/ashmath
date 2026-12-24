"""Finite differences, falling powers and sums as formulas.

Run it with: python tests/test_differences.py
"""

from fractions import Fraction

from checks import close, raises, run

from ashmath import (
    I, Num, UnknownFunction, antidifference, binomial, cos, cosh, difference, difference_weights, digamma,
    euler_gamma, exact_sum, exp, factorial, falling_factorial, falling_powers, formula, from_falling_powers, gamma,
    harmonic, inf, legendre, ln, loggamma, nsum, pi, rising_factorial, sin, sqrt, stirling2, tanh, zeta)


def shows(f, text):
    """f prints as this, and Python reads it back as the same function."""
    assert repr(f) == text, repr(f)
    again = eval(text)
    for x in (3, 6):
        close(Num(again(Num(x))), f(x))


def test_difference():
    shows(difference(lambda x: x**2), "lambda x: 2*x + 1")
    shows(difference(lambda x: x**3, 3), "lambda x: 6")
    shows(difference(lambda x: x * 2**x), "lambda x: (x + 2)*2**x")
    shows(difference(lambda x: 1/x), "lambda x: -1/(x*(x + 1))")
    shows(difference(digamma), "lambda x: 1/x")
    shows(difference(factorial), "lambda x: x*gamma(x + 1)")
    shows(difference(lambda x: x**2, kind="backward"), "lambda x: 2*x - 1")
    shows(difference(lambda x: x**2, kind="central"), "lambda x: 2*x")
    shows(difference(lambda x: x**2, step=1/Num(3)), "lambda x: (6*x + 1)/9")
    shows(difference(tanh), "lambda x: tanh(x + 1) - tanh(x)")
    a = UnknownFunction("a")
    assert repr(difference(lambda t: a(t), 2, kind="central")) == "lambda t: a(t - 1) - 2*a(t) + a(t + 1)"
    f = lambda x: x**2 if x > 0 else -x                              # no single formula
    assert difference(f)(2) == 5 and difference(f, 2, kind="central")(0) == 2
    assert difference(f, 0) is f
    x = Num("0.3")                                                   # (-1)**(2*x) isn't 1 here
    close(difference(lambda x: (-1)**(2*x), step=Num("0.25"))(x), Num(-1)**(2*x + Num("0.5")) - Num(-1)**(2*x))


def test_difference_values():
    for f in (lambda x: x**4/3 - x, lambda x: (x + 1)/(x**2 + 1), lambda x: 3**x*sin(x), lambda x: ln(x)*x,
              lambda x: gamma(2*x), lambda x: exp(-x)*sqrt(x), lambda x: cos(x)**2):
        for n in (1, 2, 3):
            for h in (Num(1), Num("0.5"), pi()):
                for kind, back in (("forward", 0), ("backward", n), ("central", Num(n)/2)):
                    x = Num("9.7")
                    right = sum((-1)**(n - i) * binomial(n, i) * f(x + (i - back)*h) for i in range(n + 1))
                    close(difference(f, n, h, kind)(x) / f(x), right / f(x), 40)


def test_difference_of_a_list():
    assert difference([1, 4, 9, 16]) == [3, 5, 7]
    assert difference([1, 4, 9, 16], 3) == [0]
    assert difference([1, 2], 2) == []
    assert difference((Num("0.5"), 1.75, "2")) == [Num("1.25"), Num("0.25")]
    raises(ValueError, difference, [1, 2], 1, 2)
    raises(ValueError, difference, sin, -1)
    raises(ValueError, difference, sin, 1, 0)
    raises(ValueError, difference, sin, 1, 1, "sideways")
    raises(TypeError, difference, 5)
    raises(TypeError, difference, lambda x, y: x*y)


def test_falling_and_rising():
    assert falling_factorial(5, 5) == 120 and falling_factorial(3, 5) == 0 and falling_factorial(-2, 3) == -24
    assert falling_factorial(9, 0) == rising_factorial(9, 0) == 1
    assert falling_factorial(10, 3, step=2) == 10*8*6 and rising_factorial(10, 3, 2) == 10*12*14
    close(falling_factorial(3, -2, 2), 1/Num(35))
    close(rising_factorial(5, -2), 1/Num(12))
    close(falling_factorial(4, Num("1.5")), gamma(5)/gamma(Num("3.5")))
    close(rising_factorial(3, Num("1.5"), 2), 2**Num("1.5") * gamma(3)/gamma(Num("1.5")))
    close(falling_factorial(0, Num("0.5")), 1/sqrt(pi()))
    assert falling_factorial(Num("0.5"), Num("1.5")) == 0            # 1/gamma(0)
    assert falling_factorial(I, 2) == I*(I - 1)
    raises(ZeroDivisionError, rising_factorial, 1, -1)
    raises(ValueError, falling_factorial, -1, Num("0.5"))
    for n in range(-3, 6):                                           # like the derivative of x**n
        f = difference(lambda x: falling_factorial(x, n))
        close(f(Num("7.3")), n * falling_factorial(Num("7.3"), n - 1))


def test_falling_powers():
    for n in range(8):
        assert falling_powers(lambda x: x**n) == [stirling2(n, k) for k in range(n + 1)]
    f = lambda x: (x - 3)*(x**2/4 + 1)
    for h in (1, Num("0.5"), -2):
        c = falling_powers(f, h)
        close(sum(v * falling_factorial(Num("1.7"), k, h) for k, v in enumerate(c)), f(Num("1.7")))
        assert from_falling_powers(c, h).coefficients == [-3, 1, Num("-0.75"), Num("0.25")]
    assert falling_powers(legendre(2)) == [Num("-0.5"), Num("1.5"), Num("1.5")]
    assert falling_powers(lambda x: 0) == [0]
    raises(ValueError, falling_powers, sin)
    raises(ValueError, falling_powers, lambda x: 1/x)
    raises(ValueError, falling_powers, lambda x: x, 0)


def test_weights():
    assert difference_weights([0, 1]) == [-1, 1]
    close(difference_weights([-2, -1, 0, 1, 2], 2), [Num(v)/12 for v in (-1, 16, -30, 16, -1)])
    points = [0, Num("0.3"), 1, 5]                                   # exact for x**3
    close(sum(w * p**3 for w, p in zip(difference_weights(points, 1, at=2), points)), 12)
    assert difference_weights([0, 1, 2], 0, at=1) == [0, 1, 0]
    raises(ValueError, difference_weights, [1, 2], 2)
    raises(ValueError, difference_weights, [1, 1, 2])


def test_known_sums():
    shows(exact_sum(lambda k: k), "lambda n: n*(n + 1)/2")
    shows(exact_sum(lambda k: k**3), "lambda n: n**2*(n + 1)**2/4")
    shows(exact_sum(lambda k: 2*k - 1), "lambda n: n**2")
    shows(exact_sum(lambda k: k * 2**k), "lambda n: (n - 1)*2**(n + 1) + 2")
    shows(exact_sum(lambda k: 1/2**k), "lambda n: 1 - 1/2**n")
    shows(exact_sum(lambda k: 1/(4*k**2 - 1)), "lambda n: n/(2*n + 1)")
    shows(exact_sum(lambda k: k * factorial(k)), "lambda n: gamma(n + 2) - 1")
    shows(exact_sum(lambda k: k / factorial(k + 1)), "lambda n: 1 - 1/gamma(n + 2)")
    shows(exact_sum(harmonic), "lambda n: (n + 1)*digamma(n + 1) - n + euler_gamma()*(n + 1)")
    shows(exact_sum(ln), "lambda n: loggamma(n + 1)")
    shows(exact_sum(sin), "lambda n: cos(Num(1)/2)/(2*sin(Num(1)/2)) - cos(n + Num(1)/2)/(2*sin(Num(1)/2))")
    shows(exact_sum(lambda k: k * sin(pi()*k/2), 0),
          "lambda n: -(n + 1)*cos(pi()*(n + 1)/2)/2 - n*sin(pi()*(n + 1)/2)/2")
    shows(antidifference(lambda k: k**2), "lambda k: k*(k - 1)*(2*k - 1)/6")


SUMS = [
    lambda k: k**7 - k**2/3 + 5, lambda k: 0*k, lambda k: pi()*k + sqrt(2), lambda k: k**2/3**k, lambda k: (-2)**k*k,
    lambda k: 1/((k + 2)*(k + 5)), lambda k: 1/(2*k + 1), lambda k: k/(k**4 + k**2 + 1), lambda k: (k**3 + 1)/(k*(k + 1)),
    lambda k: (2*k + 1)/(k**2*(k + 1)**2), lambda k: factorial(2*k)/factorial(k)**2/4**k, lambda k: 2**k*(k - 1)/(k*(k + 1)),
    lambda k: (k*k + k - 1)/factorial(k + 2), lambda k: binomial(k, 3), lambda k: gamma(k + Num("0.5"))/factorial(k),
    lambda k: (-1)**k/factorial(k)/factorial(40 - k), lambda k: k*harmonic(k), lambda k: digamma(k + 4) - digamma(k + 1),
    lambda k: ln(3*k + 2), lambda k: k*cos(k), lambda k: k**2*sin(k)/2**k, lambda k: 2**k*cos(pi()*k/6 + 1), lambda k: cos(k)*exp(-k),
    lambda k: sin(k)**2*cos(3*k), lambda k: k*exp(-k/2), lambda k: cosh(k), lambda k: 2**(k/2), lambda k: pi()**k*k,
    lambda k: exp(I*k), lambda k: (1 + sqrt(2))**k, lambda k: k*cos(pi()*k), lambda k: 2**(3*k + 1)/5**k]


def test_sums_by_adding():
    for i, f in enumerate(SUMS):
        F = antidifference(f)
        for lower in (1, 3):
            s, total = exact_sum(f, lower), Num(0)
            for n in range(lower, 30):
                total += f(Num(n))
                close(s(n), total, 38)
                if n % 9 == 0:
                    close(exact_sum(f, lower, n), total, 38)
                    close((F(n + 1) - F(lower)), total, 38)


def test_exact():
    assert exact_sum(lambda k: k**9, 1, 1000) == sum(k**9 for k in range(1, 1001))
    big = 10**30
    assert exact_sum(lambda k: k**5, 1, big) == big**2 * (big + 1)**2 * (2*big**2 + 2*big - 1) // 12
    assert exact_sum(lambda k: 3**k, 0, 300) == (3**301 - 1)//2
    assert exact_sum(lambda k: k*factorial(k), 1, 60) == factorial(61) - 1
    right = sum(Fraction(1, k*(k + 3)) for k in range(1, 100))
    close(exact_sum(lambda k: 1/(k*(k + 3)), 1, 99), Num(right.numerator)/right.denominator, 49)
    assert exact_sum(lambda k: k, 5, 4) == 0 and exact_sum(lambda k: k, -3, 3) == 0
    old = Num.precision
    try:
        Num.precision = 100
        close(exact_sum(lambda k: 1/k, 1, 1000), harmonic(1000), 98)
    finally:
        Num.precision = old


def test_no_formula():
    for f in (lambda k: 1/k**2, lambda k: 2**k/k, factorial, sqrt, lambda k: 1/(k**2 + 1), zeta, lambda k: 1/factorial(k)):
        raises(ValueError, exact_sum, f)
        raises(ValueError, antidifference, f)
    raises(ValueError, exact_sum, lambda k: 1/(k - 3))               # infinite at 3
    assert exact_sum(lambda k: 1/((k - 3)*(k - 4)), 5)(9) == nsum(lambda k: 1/((k - 3)*(k - 4)), 5, 9)
    raises(ValueError, exact_sum, lambda k: 1/k, 0)
    raises(ValueError, exact_sum, lambda k: k, 1, inf)
    raises(ValueError, exact_sum, lambda k: k, Num("0.5"))
    raises(ValueError, exact_sum, UnknownFunction("a"))
    raises(ValueError, exact_sum, lambda k: k if k > 3 else 0)
    raises(TypeError, exact_sum, 3)
    raises(TypeError, exact_sum, lambda k, r: r**k)


def test_formulas_keep_their_value():
    """sin(u)**2 + cos(u)**2 = 1 was used wrongly in these."""
    x = Num("0.7")
    for f in (lambda x: 2*(cos(x)/sin(x) + sin(x) + x)*cos(x)*sin(x),
              lambda x: cos(x)*sin(x)**2 + cos(x)**2,
              lambda x: (sin(x)*cos(x) - sin(x)*(cos(x) - 1) - sin(x)*cos(x)**2 - sin(x)**3)/(1 - cos(x)),
              lambda x: -sin(x)*(cos(x) - 1)/(1 - cos(x)) - sin(x)*cos(x)**2/(1 - cos(x))
              - sin(x)**3/(1 - cos(x)) + sin(x)*cos(x)/(1 - cos(x))):
        close(formula(f)(x), f(x))


if __name__ == "__main__":
    run(globals())
