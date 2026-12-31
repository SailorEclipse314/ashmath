"""Checks measurements against the usual rules, exact covariances and random numbers: python tests/test_error_propagation.py"""

import math

from checks import close, method_examples, raises, run
from ashmath import *


def off(m, value, uncertainty, digits=40):
    close([m.value, m.uncertainty], [value, uncertainty], digits)


def test_examples():
    method_examples(Measurement, WeightedMean, RandomPropagation)


def test_reading():
    for text, value, gap, unit in [
            ("9.81 +- 0.02 m/s^2", "9.81", "0.02", "m/s^2"), ("9.81(2)", "9.81", "0.02", ""), ("9.81(12) kg", "9.81", "0.12", "kg"), ("1.2(0.5)e3 m", 1200, 500, "m"),
            ("(9.1 ± 0.2)e-31 kg", "9.1e-31", "0.2e-31", "kg"), ("(4 +/- 1) x 10^3 s", 4000, 1000, "s"), ("-5±1", -5, 1, ""), ("50 +- 2% V", 50, 1, "V"), ("1200(30)", 1200, 30, ""),
            ("5 m", 5, 0, "m"), ("7", 7, 0, ""), ("1.5e3 +- 2e1 1/s", 1500, 20, "1/s"), ("8 +- 1 min", 8, 1, "min")]:
        m = Measurement(text)
        off(m, Num(value), Num(gap))
        assert m.unit == unit, (text, m.unit)
        # what it prints is read back as the same, up to the rounding
        for style in ("+-", "±", "()"):
            again = Measurement(m.report(style))
            assert again.unit == unit and abs(again.value - m.value) <= m.uncertainty/20 and abs(again.uncertainty - m.uncertainty) <= m.uncertainty/20, m.report(style)
    off(Measurement(5, "10%"), 5, "0.5")
    off(Measurement(5, Quantity("20 cm"), "m"), 5, "0.2")
    off(Measurement(Quantity("5 m"), 1, "cm"), 500, 100)
    for wrong in (("abc",), ("5 +- x",), (5, -1), ("5 +- 1", 2), ("5 m", "1 s"), ("5 +- 1 m", None, "s"), (I,), (5, I)):
        raises(ValueError, Measurement, *wrong)
    raises(TypeError, Measurement, Quantity([1, 2], "m"))


def test_rounding():
    for value, gap, digits, right in [
            ("1.2345", "0.0996", 1, "1.2 +- 0.1"), ("1.2345", "0.0996", 2, "1.23 +- 0.10"), ("12345", "1234", 2, "12300 +- 1200"), ("0.000012", "0.0000034", 2, "(1.20 +- 0.34)e-5"),
            ("123456789", "1000", 2, "(1.234568 +- 0.000010)e8"), ("0", "0.05", 1, "0.00 +- 0.05"), ("5", "20", 1, "0 +- 20"), ("1", "0.0123", "pdg", "1.000 +- 0.012"),
            ("1", "0.0354", "pdg", "1.000 +- 0.035"), ("1", "0.0356", "pdg", "1.00 +- 0.04"), ("1", "0.0951", "pdg", "1.00 +- 0.10")]:
        assert Measurement(value, gap).report(digits=digits) == right, (value, gap, digits, Measurement(value, gap).report(digits=digits))
    assert Measurement("20.0 +- 0.5 degC").report("latex") == r"(20.00 \pm 0.50)\,^{\circ}\mathrm{C}"
    assert Measurement("1.5e-9 +- 1e-10 m").report("latex") == r"(1.50 \pm 0.10) \times 10^{-9}\,\mathrm{m}"
    raises(ValueError, Measurement(1, 1).report, "??")
    raises(ValueError, Measurement(1, 1).report, digits=0)
    raises(ValueError, format, Measurement(1, 1), ".3f")


def test_rules():
    x, y = Measurement("3 +- 0.3 m"), Measurement("4 +- 0.4 m")
    off(x + y, 7, "0.5")
    off(x - y, -1, "0.5")
    off(x*y, 12, sqrt(2)*Num("1.2"))
    off(x/y, "0.75", sqrt(2)*Num("0.075"))
    off(2/x, Num(2)/3, Num(2)/30)
    off(x**2, 9, "1.8")
    off(x*x, 9, "1.8")                              # not 1.27: both are the same x
    off(x + x, 6, "0.6")
    off((x*y/x).to("m"), 4, "0.4")
    off(sqrt(x*x), 3, "0.3")
    off(root(x**3, 3), 3, "0.3")
    off(abs(-x), 3, "0.3")
    assert (x*x).unit == "m^2" and (x/y).unit == "" and sqrt(x).unit == "m^(1/2)"
    assert x - x == 0*Quantity("1 m") and x/x == 1 and x == x and x != y and Measurement("3 +- 0.3 m") != x
    assert x < y and x < Quantity("350 cm") and max(x, y) is y
    off(x + Quantity("50 cm"), "3.5", "0.3")
    off(Quantity("50 cm") + x, 350, 30)
    off(sum([x, x, y]), 10, sqrt(Num("0.52")))
    raises(ValueError, lambda: x + Measurement("1 +- 1 s"))
    raises(TypeError, lambda: exp(x))
    raises(ValueError, lambda: sqrt(Measurement("-1 +- 1")))
    z = Measurement("0.5 +- 0.01")
    for f, slope in [(sin, cos), (exp, exp), (ln, lambda v: 1/v), (atan, lambda v: 1/(1 + v*v)), (tanh, lambda v: sech(v)**2), (sec, lambda v: sec(v)*tan(v)), (log, lambda v: 1/(v*ln(10))),
                     (gamma, derivative(gamma)), (erf, derivative(erf)), (lambda v: 2**v, lambda v: 2**v*ln(2)), (lambda v: v**v, lambda v: v**v*(ln(v) + 1)),
                     (lambda v: besselj(0, v), lambda v: -besselj(1, v)), (lambda v: v**(Num(1)/3), lambda v: v**(Num(-2)/3)/3)]:
        off(f(z), f(Num("0.5")), abs(slope(Num("0.5")))/100, 35)
    off(sin(Measurement("30 +- 1 deg")), "0.5", cos(pi()/6)*pi()/180)
    off(gamma(z)*gamma(1 - z), pi(), 0, 30)         # flat at 1/2: the slopes cancel, because it is the same z
    off(atan2(z, 1), atan(Num("0.5")), "0.008")
    off(Measurement("0 +- 1")**2, 0, 0)
    raises(ZeroDivisionError, lambda: Measurement("0 +- 1")**Num("0.5"))


def test_temperatures_and_constants():
    t = Measurement("20 +- 0.5 degC")
    off(t.to("degF"), 68, "0.9")
    off(t*Quantity("1 J/K"), "293.15", "0.5")
    off(Measurement("30 +- 1 degC") - t, 10, sqrt(Num("1.25")))
    assert (Measurement("30 +- 1 degC") - t).unit == "K"
    m = Measurement(electron_mass)
    assert (m/electron_mass) == 1 and (electron_mass/m) == 1 and (m - electron_mass).uncertainty == 0
    x = Measurement("2 +- 0 kg")
    assert (x*gravitational_constant).relative == Measurement(gravitational_constant).relative > 0
    assert (gravitational_constant*x) == x*gravitational_constant
    assert Measurement(speed_of_light).uncertainty == 0
    assert isinstance(electron_mass*2, Quantity)      # without a Measurement nothing changes
    off(Measurement(4*monte_carlo_integral(lambda x: x, (0, 1), seed=1)), 2, 0, 3)


def test_sources():
    a = Measurement.from_readings([1, 2, 3, 4], name="a")
    off(a, "2.5", sqrt(Num(5)/12))
    assert a.degrees_of_freedom == 3 and (a + 1).degrees_of_freedom == 3
    b = Measurement.from_readings([1, 2, 3, 4], name="b")
    close((a + b).degrees_of_freedom, 6)              # Welch and Satterthwaite
    assert (a + Measurement("1 +- 1")).degrees_of_freedom > 3 and Measurement("1 +- 1").degrees_of_freedom == inf
    low, high = a.interval("0.95")
    close(high - low, 2*t_quantile("0.975", 3)*a.uncertainty)
    off(Measurement.between(0, 6), 3, sqrt(3))
    off(Measurement.between(0, 6, "triangular"), 3, sqrt(Num(3)/2))
    off(Measurement.between("0 m", "600 cm", "arcsine"), 3, 3/sqrt(2))
    raises(ValueError, Measurement.between, 2, 1)
    raises(ValueError, Measurement.from_readings, [1])
    budget = (3*a - b).budget()
    assert [name for name, _, _ in budget] == ["a", "b"]
    close([part[2] for part in budget], [90, 10])
    c = (a + b).named("c")
    assert measurement_correlation(c, a) == 0 and c.uncertainty == (a + b).uncertainty and [p[0] for p in c.budget()] == ["c"]


def test_together():
    C = Matrix([[4, 1, 0], [1, 9, -2], [0, -2, 1]])
    ms = correlated_measurements([1, 2, 3], covariance=C)
    close(measurement_covariance(*ms), C)
    v = Vector(1, -2, 5)
    close((ms[0] - 2*ms[1] + 5*ms[2]).uncertainty**2, v.dot(C @ v))
    a, b = correlated_measurements([1, 2], ["10%", "0.1"], 1)
    off(a - b, -1, 0, 30)
    a, b = correlated_measurements([1, 2], [1, 1], -1, units=["m", "s"])
    assert a.unit == "m" and measurement_correlation(a, b) == -1
    raises(ValueError, correlated_measurements, [1, 2], [1, 1], 2)
    raises(ValueError, correlated_measurements, [1, 2, 3], covariance=[[1, 0], [0, 1]])
    raises(ValueError, correlated_measurements, [1, 2], covariance=[[1, 0], [1, 1]])
    raises(ValueError, correlated_measurements, [1, 2], [1, 1])
    raises(ValueError, measurement_correlation, a, 5)
    w = weighted_mean([Measurement(1, 1), Measurement(4, 2)])
    off(w.mean, "1.6", 2/sqrt(5))
    close([w.chi_square, w.p_value], [Num(9)/5, chi_square_cdf(Num(9)/5, 1, upper=True)])
    off(w.scaled, "1.6", 2/sqrt(5)*sqrt(Num(9)/5))
    # correlated: the uncertainty is 1/(1^T C^-1 1), and no other weights do better
    ms = correlated_measurements([10, 11, 12], covariance=[[1, "0.5", 0], ["0.5", 1, 0], [0, 0, 4]])
    w = weighted_mean(ms)
    upside_down = inverse(Matrix([[1, "0.5", 0], ["0.5", 1, 0], [0, 0, 4]]))
    close(w.mean.uncertainty**2, 1/sum(sum(row) for row in upside_down.entries))
    close(sum((k*m for k, m in zip(w.weights, ms)), 0).value, w.mean.value)
    raises(ValueError, weighted_mean, [Measurement(1, 1), Measurement(2)])
    raises(ValueError, weighted_mean, [ms[0], ms[0]])


def test_propagate_errors():
    x, y = Measurement("3 +- 0.1 m"), Measurement("2 +- 0.05 s")
    direct = x/y**2
    found = propagate_errors(lambda x, y: x/y**2, x, y)
    off(found, direct.value, direct.uncertainty)
    assert found.unit == direct.unit and abs(found - direct).uncertainty < 1e-40        # also the same sources
    off(propagate_errors(lambda a: sin(a), Measurement("30 +- 1 deg")), "0.5", cos(pi()/6)*pi()/180)
    off(propagate_errors(lambda t: t*Quantity("2 J/K"), Measurement("0 +- 2 degC")), "546.3", 4)
    # through solvers
    a = Measurement("2 +- 0.1")
    off(propagate_errors(lambda a: find_root(lambda x: x*x - a, 1), a), sqrt(2), Num("0.1")/(2*sqrt(2)), 30)
    off(propagate_errors(lambda a: integral(0, 1, lambda x: x**a), a), Num(1)/3, Num("0.1")/9, 12)
    # Python's own math, by differences
    found = propagate_errors(lambda a: math.sin(a), a)
    assert abs(found.value - math.sin(2)) < 1e-12 and abs(found.uncertainty - abs(math.cos(2))/10) < 1e-3
    found = propagate_errors(lambda a, b: Quantity(math.sqrt(a.to("cm").value), "cm") if a > b else 0, x, "1 m")
    assert abs(found.value - math.sqrt(300)) < 1e-9 and abs(found.uncertainty - math.sqrt(300)/60) < 1e-3
    # several answers
    total, gap = propagate_errors(lambda x, y: [x + y, x - y], "5 +- 1", "2 +- 1")
    assert abs(measurement_correlation(total, gap)) < 1e-40
    rows = propagate_errors(lambda a: inverse(Matrix([[1, a], [a, 0]])), a)
    off(rows[1][1], "-0.25", "0.025")
    s, c = propagate_errors(lambda t: Vector(sin(t), cos(t)), a)
    assert (s*s + c*c).uncertainty < 1e-40
    raises(TypeError, propagate_errors, 5, a)
    raises(ValueError, propagate_errors, sin)


def test_propagate_randomly():
    x, y = Measurement("3 +- 0.1 m"), Measurement("2 +- 0.05 s")
    spread, direct = propagate_randomly(lambda x, y: x/y, x, y, seed=1, count=4000), x/y
    assert spread.unit == "m/s" and abs(spread.mean - direct.value) < 0.005 and abs(spread.uncertainty/direct.uncertainty - 1) < 0.05
    assert propagate_randomly(lambda x, y: x/y, x, y, seed=1, count=50).values == propagate_randomly(lambda x, y: x/y, x, y, seed=1, count=50).values
    a, b = correlated_measurements([0, 0], [1, 1], "0.6")
    assert abs(propagate_randomly(lambda a, b: a*b, a, b, seed=2, count=20000).mean - Num("0.6")) < 0.04
    assert propagate_randomly(lambda a, b: a - b, a, a, seed=2, count=100).uncertainty == 0
    u = propagate_randomly(lambda x: x, Measurement.between(0, 1), seed=3)
    assert 0 <= u.values[0] < 0.01 and 0.99 < u.values[-1] <= 1
    for shape in ("triangular", "arcsine"):
        m = Measurement.between(-1, 1, shape)
        u = propagate_randomly(lambda x: x, m, seed=3)
        assert u.values[0] >= -1 and abs(u.uncertainty/m.uncertainty - 1) < 0.03
    # few readings: Student's t
    m = Measurement.from_readings([1, 2, 3])
    low, high = propagate_randomly(lambda x: x, m, seed=4, count=20000).interval(0.95)
    right = m.interval(0.95)
    assert abs((high - low)/(right[1] - right[0]) - 1) < 0.08
    raises(ValueError, propagate_randomly, sqrt, "0 +- 1", seed=1)
    raises(ValueError, propagate_randomly, sin, "0 +- 1", count=1)


if __name__ == "__main__":
    run(globals())
