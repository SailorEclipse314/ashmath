"""Checks equations with derivatives and integrals: python tests/test_integro_differential_equations.py

Against the same equations written as systems without an integral, known solutions, and by putting the answers back."""

from checks import close, method_examples, raises, run
from ashmath import *


def test_formulas():
    for f, kernel, start, right in (
            (lambda t, y, z: 1 - z, 1, 0, sin), (lambda t, y, z: -2*y - z, 1, 1, lambda t: (1 - t)*exp(-t)),
            (lambda t, y, z: z, lambda t, s: 1, 1, cosh), (lambda t, y, z: 1 + z, lambda t, s: t - s, 0, None),
            (lambda t, y, z: -z, lambda t, s: exp(s - t), 1, None), (lambda t, y, z: sin(t) - 3*z, lambda t, s: cos(t - s), 2, None)):
        y = solve_ide(f, kernel, 0, start)
        assert y.formula is not None and y.rates is not None
        for t in ("0.5", 2, 7):
            assert abs(y.residual(t)) < Num("1e-9") * max(1, abs(y(t)))
            if right is not None:
                close(y(t), right(Num(t)), 13)
        close(y(0), start)


def test_second_order_and_later_start():
    # y'' = -y + z with the kernel 1, so y''' = -y' + y
    y = solve_ide(lambda t, y, dy, z: -y + z, 1, 1, [1, 2])
    check = solve_ode(lambda t, y, dy, ddy: -dy + y, 1, [1, 2, -1])
    for t in (1, 2, 4):
        close(y(t), check(t), 13)
        close(y.state(t), check.state(t)[:2], 12)
    forced = solve_ide(lambda t, y, dy, z: -y + z + t, lambda t, s: sin(t - s), 1, [1, 0])
    assert forced.formula is not None and abs(forced.residual(3)) < Num("1e-9")


def test_numbers_and_formulas_agree():
    """A kernel written so that nobody sees that it depends only on t - s."""
    exact = solve_ide(lambda t, y, z: -y - 2*z, lambda t, s: exp(s - t), 0, 1)
    hidden = solve_ide(lambda t, y, z: -y - 2*z, lambda t, s, y: exp(s - t)*y, 0, 1)
    assert exact.formula is not None and hidden.formula is None
    for t in ("0.3", 1, 5, 12):
        close(hidden(t), exact(t), 13)
    assert exact.rates and all(r.real < 0 for r in exact.rates)


def test_steps():
    # y' = y*(1 - y - z) with z' = y
    y = solve_ide(lambda t, y, z: y*(1 - y - z), 1, 0, "0.1")
    check = solve_ode(lambda t, y, z: Vector(y*(1 - y - z), y), 0, [Num("0.1"), 0])
    for t in (1, 5, 12):
        close(y(t), check(t)[0], 13)
    close(y(0), Num("0.1"))
    # a kernel with t and s apart: z = t*w, w' = s**2*y**3
    y = solve_ide(lambda t, y, z: -y + z, lambda t, s, y: t*s**2*y**3, 0, 1)
    check = solve_ode(lambda t, y, w: Vector(-y + t*w, t**2*y**3), 0, [1, 0])
    for t in (1, 2):
        close(y(t), check(t)[0], 12)
        assert abs(y.residual(t)) < Num("1e-10")
    raises(ArithmeticError, solve_ide(lambda t, y, z: y**2 + z, 1, 0, 1), 3)              # it blows up
    raises(ValueError, y, -1)


def test_systems():
    f = lambda t, x, y, u, v: Vector(y - u, -x + v)
    s = solve_ide(f, [lambda t, s, x, y: x*y, lambda t, s, x, y: exp(s - t)*y], 0, [1, 0])
    check = solve_ode(lambda t, x, y, u, v: Vector(y - u, -x + v, x*y, y - v), 0, [1, 0, 0, 0])
    for t in (1, 3):
        close(s(t), Vector(check(t)[0], check(t)[1]), 12)


def test_fixed_ends():
    # y' = 1 - t*c with c = the integral of s*y, so y = t - c*t**2/2 and c = 1/3 - c/8
    y = solve_ide(lambda t, y, z: 1 - z, lambda t, s: t*s, 0, 0, on=(0, 1))
    c = Num(8) / 27
    for t in (0, "0.3", 1):
        close(y(t), Num(t) - c*Num(t)**2/2, 13)
    # not linear: y' = -y + (integral of y**2)
    y = solve_ide(lambda t, y, z: -y + z, lambda t, s, y: y**2/4, 0, 1, on=(0, 1))
    z = integral(0, 1, lambda s: y(s)**2/4)
    close(y("0.7"), z + (1 - z)*exp(-Num("0.7")), 11)
    # a corner at s = t, and conditions at both ends
    y = solve_ide(lambda t, y, dy, z: -y + z, lambda t, s: exp(-abs(t - s)), 0, [0, 0], on=(0, 1), conditions=lambda a, b: [a[0], b[0] - 1])
    close([y(0), y(1)], [0, 1], 13)
    assert abs(y.residual("0.4")) < Num("1e-9")
    raises(ZeroDivisionError, solve_ide, lambda t, y, z: z, lambda t, s: 2, 0, 0, (0, 1))          # y = c*t for every c
    raises(ValueError, y, 2)


def test_bad_arguments():
    raises(ValueError, solve_ide, lambda t, y: y, 1, 0, 1)
    raises(ValueError, solve_ide, lambda t, y, z: y, lambda t: t, 0, 1)
    raises(ValueError, solve_ide, lambda t, y, z: y, 1, 0, 1, None, lambda a, b: [a[0]])
    raises(ValueError, solve_ide, lambda t, y, z: y, 1, 0, 1, (1, 2))
    raises(TypeError, solve_ide, 3, 1, 0, 1)


def test_method_examples():
    method_examples(IntegroDifferentialSolution)


if __name__ == "__main__":
    run(globals())
