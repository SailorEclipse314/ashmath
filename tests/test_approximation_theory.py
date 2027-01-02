"""Checks best polynomials and fractions, Chebyshev series, least squares, splines and error bounds: python tests/test_approximation_theory.py

Against known errors and formulas, and with proven bounds."""

import random

from checks import CORE, close, digits, method_examples, raises, run
from ashmath import *

rng = random.Random(4)


def some(a, b):
    return a + (b - a) * Num(str(round(rng.random(), 12)))


def check_best(best, f, count):
    """The error must have the largest size at enough places, with changing signs. That proves that it is the best."""
    errors = [(f(x) - best(x)) * (best.weight(x) if best.weight else 1) for x in best.points]
    assert len(errors) >= count
    assert all(a * b < 0 for a, b in zip(errors, errors[1:]))
    close([abs(e) / best.error for e in errors], [1] * len(errors), 9)
    for _ in range(40):
        x = some(best.lower, best.upper)
        assert abs(f(x) - best(x)) * (best.weight(x) if best.weight else 1) <= best.error * (1 + Num("1e-9"))


def test_best_polynomials():
    for f, n, a, b in ((exp, 5, -1, 1), (sin, 6, 0, 3), (lambda x: 1/(x + 2), 8, -1, 1), (sqrt, 6, 0, 1), (atan, 7, -2, 2)):
        check_best(best_polynomial(f, n, a, b), f, n + 2)
    # x^(n+1) without its best polynomial is a Chebyshev polynomial, with the size 2^-n
    for n in range(1, 8):
        assert best_polynomial(lambda x: x**(n + 1), n).error == Num(2)**-n
    close(best_polynomial(abs, 10).error, Num("0.0278451"), 6)
    assert best_polynomial(lambda x: x**3 - x, 3).error == 0
    weighted = best_polynomial(sin, 7, "0.1", 1, weight=lambda x: 1/sin(x))
    check_best(weighted, sin, 9)
    close(best_polynomial(exp, 3, precision=30).error, best_polynomial(exp, 3).error, 14)


def test_best_fractions():
    for f, m, n, a, b in ((exp, 2, 2, -1, 1), (exp, 4, 1, 0, 2), (gamma, 3, 2, 1, 2), (sqrt, 4, 4, 0, 1)):
        check_best(best_rational(f, m, n, a, b), f, m + n + 2)
    close(best_rational(abs, 4, 4).error, Num("0.0085014846"), 8)       # Varga, Ruttan and Carpenter
    close(best_rational(sqrt, 4, 4, 0, 1).error, best_rational(abs, 8, 8).error, 12)
    assert best_rational(tan, 4, 4).error == best_rational(tan, 3, 4).error
    assert best_rational(lambda x: 1/(x - 3), 2, 2).error == 0


def test_proven_errors():
    for best in (best_polynomial(exp, 4), best_rational(exp, 2, 2), best_polynomial(sin, 5, 0, 2)):
        proven = best.proven_error(8)
        assert proven.lower <= best.error * (1 + Num("1e-7")) and proven.upper >= best.error * (1 - Num("1e-7"))


def test_chebyshev_series():
    s = ChebyshevSeries(exp)
    for k in range(6):                                 # the coefficients are Bessel functions
        close(s.coefficients[k], (2 if k else 1) * besseli(k, 1))
    x = Num("0.4")
    close([s(x), s.derivative()(x), (s * s)(x), (s + 1)(x), (2 - s)(x)], [exp(x), exp(x), exp(2*x), exp(x) + 1, 2 - exp(x)])
    close([s.integral(), s.antiderivative()(1)], [exp(1) - exp(-1)] * 2)
    assert abs(s(x) - s.truncated(4)(x)) <= s.tail(4)
    speed, count = (20, 19) if CORE else (5, 5)
    wave = ChebyshevSeries(lambda x: cos(speed*x), 0, 3, 20)
    close(wave.roots(), [pi() * (2*k + 1) / (2*speed) for k in range(count)], 18)
    peak = ChebyshevSeries(lambda x: x*exp(-x), 0, 5, 30).maximum()
    close(list(peak), [1, exp(-1)], 14)
    assert ChebyshevSeries(lambda x: 3).roots() == [] and ChebyshevSeries(lambda x: x).roots() == [0]
    big = ChebyshevSeries(lambda x: 1/(1 + 25*x**2), precision=25)      # with the fast transform
    close(big.integral(), 2*atan(5)/5, 24)
    raises(ArithmeticError, ChebyshevSeries, abs, precision=20)
    raises(ValueError, s, 2)


def test_least_squares():
    with digits(50 if CORE else 20):
        close_one = least_squares_approximation(exp, 1)
        close(close_one.coefficients, [sinh(1), 3*exp(-1)], 40 if CORE else 18)
        # Another choice is never better
        best = least_squares_approximation(sin, [lambda x: x, lambda x: x**3], 0, 2)
        for _ in range(4):
            a, b = [c + some(-1, 1) / 100 for c in best.coefficients]
            assert sqrt(integral(0, 2, lambda x: (sin(x) - a*x - b*x**3)**2)) > best.error
        # With this weight it is the Chebyshev series, cut off
        cut = least_squares_approximation(exp, 3, weight=lambda x: 1/sqrt(1 - x*x))
        close(cut("0.3"), ChebyshevSeries(exp).truncated(3)("0.3"), 12)
        assert least_squares_approximation(lambda x: x**5, 5).error == 0
        raises(ValueError, least_squares_approximation, exp, [lambda x: x, lambda x: 2*x])


def test_rational_approximation():
    for f, a, b in ((abs, -1, 1), (lambda x: exp(x)/(x*x + Num("0.01")), -1, 1), (lambda x: ln(x + Num("0.01")), 0, 1)):
        r = rational_approximation(f, a, b, precision=7)
        size = max(abs(f(Num(x))) for x in (a, b, Num(a + b)/2))
        for _ in range(60):
            x = some(Num(a), Num(b))
            assert abs(r(x) - f(x)) <= size * Num("2e-7")
    r = rational_approximation(gamma, points=[Num(k)/10 - 3 for k in range(1, 60) if k % 10])
    poles = [p for p in r.poles() if abs(p + 1) < Num("2.1")]
    close(poles, [-3, -2, -1, 0], 7)
    close(r.residues()[r.poles().index(poles[2])], -1, 6)
    zeros = rational_approximation(sin, -4, 4).zeros()
    close([z for z in zeros if z.is_real() and abs(z) < 4], [-pi(), 0, pi()], 10)
    assert rational_approximation(lambda x: Num(5), 0, 1).degree == 0


def test_bounds():
    for n in (3, 8, 15):                               # a formula for these places
        close(lebesgue_constant(interpolation_points(n), -1, 1), sum(1/tan((2*k - 1)*pi()/(4*n)) for k in range(1, n + 1))/n, 13)
    for f in (exp, sin, lambda x: 1/(1 + x*x)):
        for n in (3, 6):
            places = interpolation_points(n)
            through, bound = interpolate(places, [f(x) for x in places]), interpolation_error_bound(f, places, -1, 1)
            assert max(abs(f(Num(k)/50) - through(Num(k)/50)) for k in range(-50, 51)) <= bound
            for k in range(3):
                assert best_polynomial(f, n, precision=6).error <= jackson_bound(f, n, derivatives=k)
    close(modulus_of_continuity(lambda x: x*x, "0.5"), Num("0.75"), 14)
    close(modulus_of_continuity(sin, 1, -4, 4), 2*sin(Num("0.5")), 14)
    assert modulus_of_continuity(abs, 3) == 1 and modulus_of_continuity(exp, 0) == 0
    raises(ArithmeticError, interpolation_error_bound, lambda x: 1/x, [-1, 1, 2])


def test_bernstein():
    x = Num("0.3")
    for n in (1, 2, 7):
        p = bernstein_polynomial(exp, n)
        close(p(x), sum(exp(Num(k)/n) * binomial(n, k) * x**k * (1 - x)**(n - k) for k in range(n + 1)), 45)
    assert bernstein_polynomial(lambda x: 3*x + 1, 5) == Polynomial([1, 3])
    assert bernstein_polynomial(lambda x: x, 4, -2, 5) == Polynomial([0, 1])


def test_splines():
    # Cubic polynomials between the knots, with two derivatives that don't jump
    s = BSpline([0, 0, 0, 0, 1, 2, 4, 5, 5, 5, 5], [1, -2, 3, 0, 4, 1, 2])
    for k in range(3):
        d = s.derivative(k)
        for knot in (1, 2, 4):
            close(d(knot + Num("1e-30")), d(knot - Num("1e-30")), 28)
    x, h = Num("2.7"), Num("1e-15")
    close((s(x + h) - s(x - h))/(2*h), s.derivative()(x), 25)
    close(s.integral(), sum(integral(a, b, s) for a, b in ((0, 1), (1, 2), (2, 4), (4, 5))), 13)
    more = s.with_knot("2.5").with_knot(2)
    close([more(k)*1 for k in range(6)], [s(k)*1 for k in range(6)])
    assert len(more.coefficients) == 9 and s(0) == 1 and s(5) == 2
    # All bumps together are 1
    close(BSpline([0, 0, 0, 1, 3, 3, 4, 4, 4], [1] * 6, 2)("1.7"), 1)
    # A cubic comes back from its values
    xs = [Num(k)/4 for k in range(17)]
    fit = BSpline.fit(xs, [x**3 - x for x in xs], 3)
    close(fit("1.3"), Num("1.3")**3 - Num("1.3"), 40)
    curve = BSpline.bezier([(0, 0), (1, 2), (3, 2), (4, 0)])
    close(curve("0.25"), Vector("0.90625", "1.125"))
    raises(ValueError, BSpline, [0, 1, 2], [1], 3)
    raises(ValueError, BSpline.fit, [0, 1], [0, 1], 5)


def test_hermite():
    p = hermite_interpolate([0, 1, 2], [[1, 2, 3], [4], [5, 6]])
    d = p.derivative()
    assert [p(0), d(0), d.derivative()(0), p(1), p(2), d(2)] == [1, 2, 3, 4, 5, 6] and p.degree == 5
    assert hermite_interpolate([1, 2, 4], [[1], [2], [0]]) == interpolate([1, 2, 4], [1, 2, 0])
    raises(ValueError, hermite_interpolate, [0, 0], [[1], [2]])


def test_method_examples():
    method_examples(ChebyshevSeries, BestApproximation, RationalApproximation, LeastSquaresApproximation, BSpline)


if __name__ == "__main__":
    run(globals())
