"""Checks interpolation, splines, curve fitting and Pade approximants.

Run: python tests/test_fitting.py [--python] [names of tests]
"""

from checks import close, raises, run
from ashmath import *


def test_interpolate():
    assert str(interpolate([0, 1, 2], [1, 3, 7])) == "x**2 + x + 1"
    assert interpolate([2, 0, 1], [7, 1, 3]) == interpolate([0, 1, 2], [1, 3, 7])
    assert interpolate([4], [5]) == Polynomial([5])
    xs = [Num(k) / 7 for k in range(25)]
    ys = [sin(x) for x in xs]
    p = interpolate(xs, ys)
    assert [p(x) for x in xs] == ys
    close(p(1), sin(1), 25)
    raises(ValueError, interpolate, [1, 1], [2, 3])
    raises(ValueError, interpolate, [1, 2], [2])
    raises(ValueError, interpolate, [], [])
    raises(ValueError, interpolate, [1, 2], [2, I])


def cubic(x):
    return x ** 3 - 2 * x ** 2 + 3


def test_spline_is_exact_for_cubics():
    xs = [0, 1, "2.5", 3, 5]
    ys = [cubic(Num(x)) for x in xs]
    for s in (spline(xs, ys), spline(xs, ys, (0, 55))):
        for x in (0, "0.3", "2.7", 5):
            close(s(x), cubic(Num(x)))
            close(s.derivative()(x), 3 * Num(x) ** 2 - 4 * Num(x))
            close(s.derivative(2)(x), 6 * Num(x) - 4)
        close(s.integral(1, 4), Num(255) / 4 - 42 + 9)
        close(derivative(s)(2), 4)
    close(spline([0, 1, 3], [0, 1, 9])(2), 4)               # a parabola
    close(spline([0, 2], [1, 5])("0.5"), 2)                 # a line


def test_spline_ends():
    xs, ys = [0, 1, 2, 4, 5], [0, 2, 1, 3, 0]
    for ends in ("not-a-knot", "natural", "periodic", (1, -1)):
        s = spline(xs, ys, ends)
        close([s(x) for x in xs], ys)
        for n in (1, 2):                                    # joined up smoothly
            d = s.derivative(n)
            for x in (1, 2, 4):
                close(d(x - Num("1e-50")), d(x), 44)
    s = spline(xs, ys, "natural").derivative(2)
    close([s(0), s(5)], [0, 0])
    s = spline(xs, ys, (1, -1)).derivative()
    close([s(0), s(5)], [1, -1])
    s = spline(xs, ys, "periodic")
    for n in (0, 1, 2):
        d = s.derivative(n)
        close(d(5 - Num("1e-50")), d(0), 44)
        close(d("11.3"), d("1.3"))
        close(d("-3.7"), d("1.3"))
    close(s.integral(1, 11), 2 * s.integral())
    close(s.integral(-1, 0), s.integral(4, 5))
    for n in (1, 2):                                        # the smallest periodic ones
        s = spline(range(n + 1), [1, 2][:n] + [1], "periodic")
        close(s(n + Num("0.25")), s("0.25"))
    # by hand: natural through (0, 0), (1, 1), (2, 0) has M = 0, -3, 0
    close(spline([0, 1, 2], [0, 1, 0], "natural")("0.5"), "0.6875")


def test_spline_errors():
    s = spline([0, 1, 2], [0, 1, 0])
    raises(ValueError, s, 3)
    raises(ValueError, s, I)
    raises(ValueError, s.integral, 0, 3)
    raises(ValueError, spline, [1], [1])
    raises(ValueError, spline, [0, 1], [1, 2], "periodic")
    raises(ValueError, spline, [0, 1], [1, 2], "clamped")
    raises(ValueError, spline, [0, 1], [1, 2], (1, 2, 3))


def test_polyfit():
    assert str(polyfit([0, 1, 2, 3], [1, 2, 4, 9], 2)) == "(10*x**2 - 4*x + 11)/10"
    line = linear_regression([1, 2, 3, 4], [2, 4, 5, 9])
    assert polyfit([1, 2, 3, 4], [2, 4, 5, 9], 1).coefficients == line.coefficients
    assert polyfit([1, 2, 6], [1, 2, 6], 0) == Polynomial([3])
    xs = [Num(k) / 3 for k in range(12)]
    assert polyfit(xs, [cubic(x) for x in range(12)], 11) == \
        interpolate(xs, [cubic(x) for x in range(12)])
    raises(ValueError, polyfit, [1, 1, 2], [1, 2, 3], 2)
    raises(ValueError, polyfit, [1, 2], [1, 2], -1)


def growth(x, a, b):
    return a * exp(b * x)


def test_curve_fit():
    xs = range(6)
    fit = curve_fit(growth, xs, [3 * exp(Num(x) / 2) for x in xs], [1, "0.1"])
    close(fit.parameters, [3, "0.5"])
    # The slopes of the sum of squares are 0 at the best fit.
    ys = [2, 3, 5, 7, 13]
    fit = curve_fit(growth, range(5), ys, [1, 1])
    a, b = fit.parameters
    close(sum(r * exp(b * x) for x, r in enumerate(fit.residuals)), 0)
    close(sum(r * x * exp(b * x) for x, r in enumerate(fit.residuals)), 0)
    close(fit(2), growth(2, a, b))
    # A line is the same as linear regression, in every respect.
    line = linear_regression([1, 2, 3, 4], [2, 4, 5, 9])
    fit = curve_fit(lambda x, a, b: a + b * x, [1, 2, 3, 4], [2, 4, 5, 9], [0, 0])
    close(fit.parameters, line.coefficients)
    close(fit.standard_errors, line.standard_errors)
    close(fit.r_squared, line.r_squared)
    close(fit.residuals, line.residuals)
    assert fit.df == 2


def test_curve_fit_hard_ones():
    xs = [Num(k) / 4 for k in range(17)]
    ys = [10 ** 6 / (1 + exp(-2 * (x - 3))) for x in xs]    # sizes very far apart
    fit = curve_fit(lambda x, top, k, m: top / (1 + exp(-k * (x - m))), xs, ys, [5 * 10 ** 5, 1, 2])
    close(fit.parameters, [10 ** 6, 2, 3], 44)
    fit = curve_fit(lambda x, a: a * erf(x), [1, 2], [2 * erf(1), 2 * erf(2)], 1)
    close(fit.parameters, [2])
    # with an if statement on x
    fit = curve_fit(lambda x, a, b: a * x if x < 2 else b * x, [1, 3], [5, 6], [1, 1])
    close(fit.parameters, [5, 2])
    fit = curve_fit(growth, range(4), [2, 3, 5, 7], [1, 1], precision=80)
    try:
        Num.precision = 80
        a, b = fit.parameters
        close(sum((y - a * exp(b * x)) * exp(b * x) for x, y in enumerate([2, 3, 5, 7])), 0, 75)
    finally:
        Num.precision = 50


def test_curve_fit_errors():
    raises(ArithmeticError, curve_fit, lambda x, a, b: a * b * x, [1, 2, 3], [2, 3, 6], [1, 1])
    raises(ArithmeticError, curve_fit, lambda x, a: exp(-a * x), [1, 2], [0, 0], 1)
    raises(ValueError, curve_fit, lambda x, a: ln(a * x), [1, 2], [1, 2], -1)
    raises(ValueError, curve_fit, growth, [1, 2], [1, 2], 1)
    raises(ValueError, curve_fit, growth, [1], [1], [1, 1])
    raises(TypeError, curve_fit, 3, [1], [1], [1])
    fit = curve_fit(growth, [0, 1], [1, 2], [1, 1])
    raises(ValueError, lambda: fit.standard_errors)


def test_pade():
    assert str(pade(exp, 2, 2)) == "lambda x: (x**2 + 6*x + 12)/(x**2 - 6*x + 12)"
    assert str(pade([1, 1, "0.5"], 1, 1)) == "lambda x: (-x - 2)/(x - 2)"
    assert str(pade(ln, 1, 1, at=1)) == "lambda x: (2*x - 2)/(x + 1)"
    assert str(pade(lambda x: 1 / (1 + x ** 2), 3, 3)) == "lambda x: 1/(x**2 + 1)"
    assert str(pade(sin, 3, 0)) == "lambda x: (-x**3 + 6*x)/6"
    assert pade(lambda x: 0 * x, 2, 2)(5) == 0
    r = pade(exp, 12, 12)
    assert r.numerator.degree == r.denominator.degree == 12
    close(r(1), exp(1), 30)
    x = Num("0.001")
    for f, at in ((gamma, 2), (lambda x: sqrt(2) * cos(x), 0), (lambda x: besselj(0, x), 0)):
        close(pade(f, 4, 4, at)(at + x), f(at + x), 25)
    close(derivative(pade(exp, 2, 2))(0), 1)
    raises(ValueError, pade, cos, 1, 1)                     # there is none
    raises(ValueError, pade, abs, 1, 1)
    raises(ValueError, pade, ln, 1, 1)
    raises(ValueError, pade, [1, 2], 1, 1)


if __name__ == "__main__":
    run(globals())
