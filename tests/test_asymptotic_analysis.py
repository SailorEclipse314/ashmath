"""Checks asymptotic series, integrals, WKB and perturbation methods: python tests/test_asymptotic_analysis.py

The series are compared with the functions themselves, with formulas from books, and with solutions worked out step by step."""

from checks import close, method_examples, raises, run
from ashmath import *


def goes_down(f, x, terms, at=None, side=1):
    """The error of a series must be about as large as the first term that is left out."""
    a, b = asymptotic_series(f, at, terms, side), asymptotic_series(f, at, terms + 1, side)
    for v in x:
        true, left = Num(f(v)), abs(a(v) - b(v))
        assert abs(true - a(v)) < 3 * left and abs(true - b(v)) < left / 2, f"{a} at {v}: {true}"


def test_texts():
    x = asymptotic_series
    for f, options, text in [
        (lambda x: sqrt(x**2 + x), {"terms": 4}, "x + 1/2 - 1/(8*x) + 1/(16*x**2) + O(1/x**3)"),
        (lambda x: (1 + 1/x)**x, {"terms": 3}, "e() - e()/(2*x) + 11*e()/(24*x**2) + O(1/x**3)"),
        (lambda x: 1/x + sin(x), {"at": 0, "terms": 3}, "1/x + x - x**3/6 + O(x**5)"),
        (lambda x: x - x, {}, "0"),
        (lambda x: cos(x)**2 + sin(x)**2, {}, "1"),
    ]:
        assert str(x(f, **options)) == text, text
    assert x(lambda x: x**2 + 1).is_exact and not x(erfc).is_exact


def test_against_functions():
    far = [Num(30), Num(60)]
    for f in (lambda x: sqrt(x**2 + x), lambda x: gamma(x + 1), erfc, lambda x: atan(1/x), digamma, loggamma, lambda x: root(x**3 + x, 3),
              lambda x: gamma(x + 0.5)/gamma(x), lambda x: (1 + 1/x)**x, ei, lambda x: exp(sqrt(x**2 + x)), dawson, lambda x: exp(-x)*ln(1 + 1/x)):
        goes_down(f, far, 4)
    close0 = [Num("0.001"), Num("0.0004")]
    for f in (gamma, lambda x: x**x, lambda x: 1/sin(x), e1, lambda x: exp(-1/x)*sqrt(1 + x), lambda x: ln(sin(x))):
        goes_down(f, close0, 3, at=0)
    goes_down(acos, [Num("0.999")], 3, 1, -1)
    goes_down(zeta, [Num("1.001")], 3, 1)
    for f in (atan, asinh, erf):                              # odd functions, on the other side
        a, b = asymptotic_series(f), asymptotic_series(f, at=-inf)
        close(a(20), -b(-20), 40)


def test_working_with_series():
    s, t = asymptotic_series(lambda x: sqrt(x**2 + x)), asymptotic_series(lambda x: 1/(x + 1))
    for x in (Num(1000),):
        close((s + t)(x), sqrt(x**2 + x) + 1/(x + 1), 13)
        close((s * t)(x), sqrt(x**2 + x)/(x + 1), 13)
        close((s / t)(x), sqrt(x**2 + x)*(x + 1), 7)
        close((s - 2*t)(x), sqrt(x**2 + x) - 2/(x + 1), 13)
        close((s**2)(x), x**2 + x, 9)
        close(s.derivative()(x), (2*x + 1)/(2*sqrt(x**2 + x)), 14)
    value, error = asymptotic_series(erfc).best(5)
    assert abs(value - erfc(5)) <= error < erfc(5) * Num("1e-9")
    value, error = asymptotic_series(gamma).best(20)
    assert abs(value/gamma(20) - 1) < Num("1e-12")
    assert len(s.more(8).terms) == 8


def test_growth():
    for f, g in ((exp, lambda x: x**100), (lambda x: x*ln(x), lambda x: x), (gamma, lambda x: 9**x), (lambda x: exp(exp(x)), lambda x: gamma(x)**x)):
        assert (compare_growth(f, g), compare_growth(g, f)) == ("larger", "smaller")
    assert compare_growth(sin, lambda x: 3*x, at=0) == "same order"
    raises(ValueError, compare_growth, sin, cos)


def test_series_errors():
    raises(ValueError, asymptotic_series, lambda x: exp(sin(x)))
    raises(ValueError, asymptotic_series, lambda x: exp(exp(x)))
    raises(ValueError, asymptotic_series, exp, terms=0)


def test_laplace_method():
    x = Num(60)
    for s, true in [
        (laplace_method(lambda t: ln(t) - t, lower=0, terms=6), gamma(x + 1)/x**(x + 1)),
        (laplace_method(cos, lower=0, upper=pi(), terms=6), pi()*besseli(0, x)),
        (laplace_method(lambda t: -t, lambda t: 1/(1 + t), lower=0, terms=8), exp(x)*e1(x)),
        (laplace_method(lambda t: -t**2, terms=2), sqrt(pi()/x)),
        (laplace_method(lambda t: t - exp(t), terms=6), gamma(x)/x**x),
        (laplace_method(lambda t: -t, lambda t: ln(t), lower=0, terms=2), -(euler_gamma() + ln(x))/x),
    ]:
        assert abs(s(x)/true - 1) < Num("1e-9"), f"{s} is not {true}"
    f = laplace_method(lambda t: t*(1 - t)*exp(t), lower=0, upper=1, terms=4)
    assert abs(f(200)/integral(0, 1, lambda t: exp(200*t*(1 - t)*exp(t))) - 1) < Num("1e-5")
    raises(ValueError, laplace_method, lambda t: t)


def test_stationary_phase():
    x = Num(100)
    s = stationary_phase(sin, lower=0, upper=pi(), terms=4)
    assert abs(s.real(x) - pi()*besselj(0, x)) < Num("1e-5")
    s = stationary_phase(lambda t: t**3/3 + t, lower=0, terms=2)
    close(s.imag(1000), 1/Num(1000), 5)
    s = stationary_phase(lambda t: t, lambda t: 1/(1 + t), lower=0, upper=1, terms=6)
    close(s(x), integral(0, 1, lambda t: exp(I*x*t)/(1 + t)), 9)


def test_saddle_points():
    close(saddle_points(lambda z: z**3/3 + z), [-I, I], 40)
    found = saddle_points(lambda z: exp(z) - 2*z, near=(-1 - 7*I, 1 + 7*I))
    close(found, [ln(2) - 2*pi()*I, ln(2), ln(2) + 2*pi()*I], 40)
    s = saddle_point_method(lambda z: z**3/3 - z, 1, terms=8, direction=I) / (2*pi()*I)
    close(s(30)*root(30, 3)/airyai(root(900, 3)), 1, 8)
    s = saddle_point_method(lambda z: z - ln(z), 1, terms=6, direction=I) / (2*pi()*I)      # 1/gamma(x) = the integral of exp(z)*z**-x
    close(s(50)*Num(50)**-49*gamma(50), 1, 10)


def test_sums():
    n = 300
    for f, first, digits in ((lambda k: 1/k, 1, 14), (ln, 1, 12), (lambda k: 1/k**2, 1, 14), (lambda k: k*ln(k), 1, 9), (sqrt, 1, 12),
                             (lambda k: 1/(k**2 + 1), 0, 14), (lambda k: atan(1/k), 1, 13), (lambda k: 1/(k*ln(k)), 2, 9)):
        s = asymptotic_sum(f, first=first, terms=8)
        close(s(n), sum((Num(f(Num(k))) for k in range(first, n + 1)), Num(0)), digits)
    assert str(asymptotic_sum(lambda k: k**3)) == "n**4/4 + n**3/2 + n**2/4"
    raises(ValueError, asymptotic_sum, lambda k: 2**k)


def test_wkb():
    s = wkb(lambda x: x)
    for x in (Num(1), Num(-2), Num("0.000001"), Num(0)):       # for this one the uniform version is exact
        close(s.uniform(x)[0], airyai(x), 13)
        close(s.uniform(x)[1], airybi(x), 13)

    def fitted(w, y, slope, x):
        """The mix of both solutions with these values at 0, at x."""
        h = Num("1e-12")
        a, b = w(Num(0))
        c, d = [(u - v)/h for u, v in zip(w(h), w(Num(0)))]
        p, q = solve(Matrix([[a, b], [c, d]]), Vector(y, slope))
        return p*w(x)[0] + q*w(x)[1]
    y, errors = solve_ode(lambda x, y, v: -400*(1 + x**2)**2*y, 0, [1, 0]), []
    for order in (1, 2):
        w = wkb(lambda x: -(1 + x**2)**2, eps=0.05, order=order)
        errors.append(max(abs(fitted(w, 1, 0, Num(x)) - y(x)) for x in (0.4, 0.6, 0.8, 1)))
    assert errors[1] < errors[0]/5 < Num("0.02"), errors
    raises(ValueError, wkb, lambda x: x, eps=-1)


def test_energy_levels_and_tunneling():
    close(bohr_sommerfeld(lambda x: x**2/2, 3), Num("3.5"), 12)
    true = SchrodingerOperator(lambda x: x**4).eigenvalues(5)
    assert abs(bohr_sommerfeld(lambda x: x**4, 4, mass=0.5)/true[4] - 1) < Num("0.002")
    close(bohr_sommerfeld(lambda x: 0*x, 2, walls=(0, 1)), 9*pi()**2/2, 10)
    close(tunneling_probability(lambda x: 5 - x**2/2, 3, (-5, 5)), 1/(1 + exp(4*pi())), 12)       # exact for a parabola


def test_boundary_layers():
    for a, b, f, left, right, eps, end in [
        (lambda x: 1 + x, lambda x: Num(1), lambda x: Num(0), 1, 1, Num("0.02"), "left"),
        (lambda x: -exp(x), cos, lambda x: x, 1, 2, Num("0.02"), "right"),
    ]:
        y = solve_bvp(lambda x, y, v: (f(x) - a(x)*v - b(x)*y)/eps, 0, 1, left=left, right=right)
        errors = []
        for order in (0, 2, 4):
            s = boundary_layer_solution(a, b, f, left, right, eps, order=order)
            assert s.sides == [end]
            close([s(0), s(1)], [left, right], 13)
            close(s(0.5), s.outer(0.5) + s.layer(0.5), 13)
            errors.append(max(abs(s(x) - y(x)) for x in (0.03, 0.5, 0.97)))
        assert errors[0] > 20*errors[1] > 200*errors[2], errors
    s = boundary_layer_solution(0, lambda x: -1 - x, 1, 1, 2, 0.001)
    y = solve_bvp(lambda x, y, v: 1000*(1 + (1 + x)*y), 0, 1, left=1, right=2)
    assert len(s.sides) == 2 and max(abs(s(x) - y(x)) for x in (0.03, 0.5, 0.97)) < Num("0.0005")
    raises(ValueError, boundary_layer_solution, lambda x: x - 0.5, 1, 0, 1, 1, 0.01)
    raises(ValueError, boundary_layer_solution, 0, 1, 0, 1, 1, 0.01)
    raises(ValueError, boundary_layer_solution, 1, 1, 0, 1, 1, -0.01)
    raises(ValueError, boundary_layer_solution(1, 1, 0, 1, 1, 0.01), 2)


def test_perturbed_roots():
    e = Num("0.00001")
    for f, count in [(lambda x, eps: x**2 + eps*x - 1, 2), (lambda x, eps: eps*x**2 + x - 1, 2), (lambda x, eps: (x - 1)**2 - eps*x, 2),
                     (lambda x, eps: x**3 - x**2 + eps, 3), (lambda x, eps: eps**2*x**4 - x + 1, 4), (lambda x, eps: (x - sqrt(2))**2*(x - 1) - sin(eps)*x, 3)]:
        roots = perturbed_roots(f, terms=8)
        assert len(roots) == count
        for r in roots:
            x, h = Num(r(e)), Num("1e-20")
            assert abs(f(x, e)*2*h/(f(x + h, e) - f(x - h, e))) < Num("1e-10")*abs(x), r          # a step of Newton's method


def test_perturbed_equations():
    e = Num("0.01")
    for f, start, g in [
        (lambda t, y, eps: -y + eps*y**2, 1, lambda t, y: -y + e*y**2),
        (lambda t, y, v, eps: -1 - eps*v, [0, 1], lambda t, y, v: -1 - e*v),
        (lambda t, y, v, eps: -y - eps*y**3, [1, 0], lambda t, y, v: -y - e*y**3),
        (lambda t, y, eps: sin(y + eps*t), 1, lambda t, y: sin(y + e*t)),
    ]:
        true, s = solve_ode(g, 0, start)(1), perturbed_ode(f, 0, start, order=2)
        assert abs(Num(s(1, e)) - (true[0] if isinstance(true, (Vector, tuple, list)) else true)) < Num("3e-6")


def test_vibrations():
    s = lindstedt_series(lambda x: x**3, order=3)
    a, e = Num("0.7"), Num("0.02")
    close(s.frequency(a, e), 1 + 3*a**2*e/8 - 21*a**4*e**2/256 + 81*a**6*e**3/2048, 30)
    for f, w in ((lambda x: x**2, 1), (lambda x: x**3, 2)):
        s = lindstedt_series(f, omega=w, order=2)
        assert abs(s(3, 1, 0.01) - solve_ode(lambda t, x, v: -w*w*x - f(x)/100, 0, [1, 0])(3)) < Num("1e-4")
    van_der_pol = multiple_scales(lambda x, dx: (x**2 - 1)*dx)
    (size, stable), = van_der_pol.limit_cycles()
    close(size, 2, 12)
    assert stable
    assert abs(van_der_pol.solution(1, 0, 0.05)(20) - solve_ode(lambda t, x, v: -x + 0.05*(1 - x**2)*v, 0, [1, 0])(20)) < Num("0.05")
    close(multiple_scales(lambda x, dx: dx*abs(dx)).amplitude_rate(1), -4/(3*pi()), 12)


def test_methods():
    method_examples(AsymptoticSeries, BoundaryLayerSolution, LindstedtSeries, PerturbedSolution, SlowVibration, WKBSolution)


if __name__ == "__main__":
    run(globals())
