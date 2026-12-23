"""Exact power series.

Run it with: python tests/test_power_series.py
"""

from fractions import Fraction

from checks import close, raises, run

from ashmath import (
    I, Num, Polynomial, PowerSeries, QQ, asin, atan, atanh, bell, bernfrac, cos, cosh, cot, csc, erf, exp, factorial,
    fibonacci, ln, partition, pi, power_series, root, sec, sin, sinh, sqrt, tan, tanh)

x = PowerSeries([0, 1])


def shows(f, text):
    s = power_series(f)
    assert repr(s) == text, repr(s)


def test_formulas():
    shows(exp, "1 + x + x**2/2 + x**3/6 + x**4/24 + x**5/120 + ...")
    shows(lambda t: t / (exp(t) - 1), "1 - t/2 + t**2/12 - t**4/720 + t**6/30240 - t**8/1209600 + ...")
    shows(lambda q: 1 / ((1 - q) * (1 - q**2)), "1 + q + 2*q**2 + 2*q**3 + 3*q**4 + 3*q**5 + ...")
    shows(lambda x: sqrt(4 + x), "2 + x/4 - x**2/64 + x**3/512 - 5*x**4/16384 + 7*x**5/131072 + ...")
    shows(lambda x: 1 / sin(x),
          "1/x + x/6 + 7*x**3/360 + 31*x**5/15120 + 127*x**7/604800 + 73*x**9/3421440 + ...")
    shows(lambda x: (1 + x)**3 - Num(1) / 3, "2/3 + 3*x + 3*x**2 + x**3")
    shows(lambda x: sin(x)**2 + cos(x)**2 - 1, "0 + ... (no terms below x**60)")


def test_known_numbers():
    s = power_series(lambda x: x / (exp(x) - 1))
    for k in (0, 1, 2, 10, 50):
        top, bottom = bernfrac(k)
        assert s[k] * factorial(k) == QQ(int(top)) / int(bottom)
    assert power_series(lambda x: 1 / (1 - x - x**2))[300] == int(fibonacci(301))
    assert power_series(lambda x: exp(exp(x) - 1))[40] * factorial(40) == int(bell(40))
    trees = power_series(lambda x: x * exp(-x)).reverse()          # Cayley: k**(k - 1) trees
    assert trees[30] * factorial(30) == 30**29
    product = PowerSeries([1])
    for k in range(1, 41):
        product *= 1 - x**k
    assert (1 / product).coefficients(41) == [int(partition(k)) for k in range(41)]


def test_functions():
    """Against the rules that the functions obey, and their values."""
    X = Num("0.1")
    for f in (exp, sin, cos, tan, sec, csc, cot, asin, atan, sinh, cosh, tanh, atanh,
              lambda x: ln(1 + x), lambda x: root(8 + x, 3), lambda x: (1 + x)**x, lambda x: (1 - x)**-3):
        close(power_series(f)(X), f(X), 47)
    close(power_series(exp)(I), exp(I), 47)
    assert power_series(tan).reverse().agrees(power_series(atan), 40)
    assert power_series(sin).reverse().agrees(power_series(asin), 40)
    assert power_series(tanh).reverse().agrees(power_series(atanh), 40)
    assert power_series(cos).antiderivative().agrees(power_series(sin))
    assert power_series(sin).derivative(2).agrees(-power_series(sin))


def test_arithmetic():
    s, t = PowerSeries([1, 2, 3]), power_series(exp)
    assert repr(s) == "1 + 2*x + 3*x**2" and repr(s * 0) == "0" and s(2) == 17
    assert repr(s(1 + x)) == "6 + 8*x + 3*x**2"
    assert ((s + t) * t - s * t).agrees(t * t) and (s / t * t).agrees(s) and (1 / t).agrees(power_series(lambda x: exp(-x)))
    assert (t**5).agrees(power_series(lambda x: exp(5 * x))) and (t**"1/2" * t**(1, 2)).agrees(t)
    assert (s**-2 * s * s).agrees(PowerSeries([1])) and (s**(-2, 3))[1] == QQ(-4) / 3
    assert (x**2 * t)(x**3).agrees(x**6 * t(x**3))
    assert (1 / x + t)(2 * x + x**2).agrees(1 / (2 * x + x**2) + t(2 * x + x**2))
    assert (Num("0.5") + s)[0] == QQ(3) / 2 and (2 - s)[1] == -2 and (s - Polynomial([1, 2]))[2] == 3
    assert (1 / x**2).start == -2 and (x * x / x).start == 1 and (s - s).start is None
    assert repr(t.polynomial(2)) == "(x**2 + 2*x + 2)/2"
    assert (1 / x + s).coefficients(3) == [1, 1, 2]


def test_coefficients():
    third = QQ(1) / 3
    for one in ("1/3", (1, 3), Fraction(1, 3), Num(1) / 3, third):
        assert PowerSeries([one])[0] == third
    assert PowerSeries(lambda k: (1, k + 1)).agrees(power_series(lambda x: -ln(1 - x) / x))
    assert repr(PowerSeries(lambda k: k, start=-2, var="q")) == "-2/q**2 - 1/q + q + 2*q**2 + 3*q**3 + 4*q**4 + ..."
    # digits must not run into each other, whatever the signs and sizes
    a = [(-1)**(k * k // 3) * (k * 7919 % 1009) ** (k % 9) for k in range(60)]
    b = [(-1)**k * 10 ** (k % 25) for k in range(60)]
    product = PowerSeries(a) * PowerSeries(b)
    assert all(product[n] == sum(a[k] * b[n - k] for k in range(60) if 0 <= n - k < 60) for n in range(119))


def test_errors():
    for f in (lambda x: exp(1 + x), lambda x: cos(pi() * x), lambda x: sqrt(2 + x), sqrt, ln, erf, abs,
              lambda x: 1 if x > 0 else 0):
        raises(ValueError, power_series, f)
    raises(ValueError, PowerSeries, exp)
    raises(ValueError, lambda: (1 / x).antiderivative())
    raises(ValueError, lambda: power_series(cos).reverse())
    raises(ValueError, lambda: power_series(exp)(1 + x))
    raises(ZeroDivisionError, lambda: 1 / (x - x))
    raises(ArithmeticError, power_series(lambda x: 1 / (1 - x)), 2)
    raises(TypeError, lambda: x == x)
    raises(TypeError, list, x)


if __name__ == "__main__":
    run(globals())
