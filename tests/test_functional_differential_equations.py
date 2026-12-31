"""Checks equations that use the whole past or the future: python tests/test_functional_differential_equations.py

Against the same equations with delays or without an integral, exact solutions, and the series of the pantograph equation."""

from checks import close, method_examples, raises, run
from ashmath import *


def test_integrals():
    # y' = -(integral of y over the last unit of time) has the derivative y'' = y(t - 1) - y, and y'(0) = -1
    y = solve_functional(lambda t, y: -y.integral(t - 1, t), 0, 1)
    z = solve_dde(lambda t, y, v, y1, v1: y1 - y, 1, 0, lambda t: [1, 0], start=[1, -1])
    close([y(t) for t in (1, 2.5, 4)], [z(t) for t in (1, 2.5, 4)], 14)
    # with a g of two inputs, and the ends the other way round
    y = solve_functional(lambda t, y: y.integral(t, t - 1, lambda s, v: s*v**2) - y(t), 0, 1)
    assert abs(y.residual(2.3)) < Num("1e-13")
    close(y.slope(2.3), -integral("1.3", 2, lambda s: s*y(s)**2, precision=12) - integral(2, "2.3", lambda s: s*y(s)**2, precision=12) - y(2.3), 12)


def test_whole_past():
    # z = integral of exp(s - t)*y(s) has z' = y - z. Before 0, y is cos, which gives z(0) = 1/2
    y = solve_functional(lambda t, y: -y.integral(-inf, t, lambda s: exp(s - t)), 0, cos, precision=12)
    z = solve_ode(lambda t, y, z: Vector(-z, y - z), 0, [1, "0.5"])
    close([y(1), y(3)], [z(1)[0], z(3)[0]], 11)


def test_neutral():
    # y = exp(c*t) again
    c = Num("0.4")
    y = solve_functional(lambda t, y: y.slope(t - 1)/2 + (c - c*exp(-c)/2)*y(t), 0, lambda t: exp(c*t))
    close(y(4), exp(4*c), 13)
    # y' = y'(t - 1): the slope repeats, so the corners never get weaker
    y = solve_functional(lambda t, y: y.slope(t - 1), 0, lambda t: (t + 1)**2)
    close([y("0.5"), y("2.5")], [1 + Num("0.25"), 3 + Num("0.25")], 14)
    assert y.corners(3) == [(0, 1), (1, 1), (2, 1), (3, 1)]


def test_second_order():
    y = solve_functional(lambda t, y: -y(t) - y.slope(t - 1)/3, 0, [1, 0], order=2)
    z = solve_dde(lambda t, y, v, y1, v1: -y - v1/3, 1, 0, [1, 0])
    close([y(4), y.slope(4), y.slope(4, 2)], [z(4), z.slope(4), z.slope(4, 2)], 13)


def test_pantograph():
    for a, b, q in ((0, -1, "0.5"), (-1, "0.5", "0.8"), ("0.3", -1, "0.25")):
        y = solve_functional(lambda t, y: Num(a)*y(t) + Num(b)*y(Num(q)*t), 0, 1)
        close([y(t) for t in (1, 8)], [pantograph(a, b, q, t) for t in (1, 8)], 13)
        h = Num("1e-15")
        close((pantograph(a, b, q, 3 + h) - pantograph(a, b, q, 3 - h))/(2*h), Num(a)*pantograph(a, b, q, 3) + Num(b)*pantograph(a, b, q, 3*Num(q)), 28)
    close(pantograph(-2, 1, 1, 30), exp(-30), 45)
    assert abs(pantograph(-2, 1, 1, 30)/exp(-30) - 1) < Num("1e-45")            # the terms are much larger than the answer
    raises(ValueError, pantograph, 1, 1, 2, 1)


def test_backwards():
    y, z = solve_functional(lambda t, y: -y(t + 1), 0, future=1), solve_dde(lambda t, y, late: late, 1, 0, 1)
    close([y(-1.5), y(-3), y.slope(-1.5), y(2)], [z(1.5), z(3), -z.slope(1.5), 1], 14)
    # the same with an integral up to infinity, and with y''
    y = solve_functional(lambda t, y: y.integral(t, inf, lambda s: exp(t - s)), 0, future=1, precision=12)
    z = solve_functional(lambda t, y: -y.integral(-inf, t, lambda s: exp(s - t)), 0, 1, precision=12)
    close(y(-2), z(2), 11)
    y = solve_functional(lambda t, y: y(t + 1) + y.slope(t + 1), 0, future=lambda t: [sin(t), cos(t)], order=2)
    z = solve_functional(lambda t, y: y(t - 1) - y.slope(t - 1), 0, lambda t: [-sin(t), -cos(t)], order=2)
    close([y(-2), y.slope(-2)], [z(2), -z.slope(2)], 13)
    assert abs(y.residual(-1.3)) < Num("1e-13")


def test_both_ways():
    c = Num("0.7")
    k = c - exp(-c) - 2*exp(c)
    y = solve_functional(lambda t, y: y(t - 1) + 2*y(t + 1) + k*y(t), 0, history=lambda t: exp(c*t), future=lambda t: exp(c*t), end=2, precision=12)
    close([y("0.5"), y(2), y(3)], [exp(c/2), exp(2*c), exp(3*c)], 11)
    # not linear, and with a jump at the end
    y = solve_functional(lambda t, y: y(t - 1)*y(t + 1)/3 - y(t)**2/2, 0, history=1, future=1, end=2, precision=8)
    assert y.corners() == [(0, 1), (1, 1), (2, 0)] and y(2) != 1 == y(2.5)
    close(derivative(y)(1.4), y(0.4)*y(2.4)/3 - y(1.4)**2/2, 7)
    # y' = (integral of y from 0 to 1), y(0) = 0: every c*t is a solution if the number is 2
    raises(ZeroDivisionError, solve_functional, lambda t, y: 2*y.integral(0, 1), 0, 0, 1, 1)


def test_bad_arguments():
    raises(TypeError, solve_functional, lambda t: t, 0, 1)
    raises(ValueError, solve_functional, lambda t, y: y(t), 0)
    raises(ValueError, solve_functional, lambda t, y: y(t), 0, 1, 1)
    raises(ValueError, solve_functional, lambda t, y: y(t), 0, 1, order=2)
    raises(ValueError, solve_functional(lambda t, y: y(t + 1), 0, 1), 1)
    raises(ValueError, solve_functional(lambda t, y: y.slope(t), 0, 1), 1)
    raises(ValueError, solve_functional(lambda t, y: -y(t - 1), 0, 1).corners)


def test_method_examples():
    method_examples(FunctionalSolution)


if __name__ == "__main__":
    run(globals())
