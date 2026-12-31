"""Checks equations with delays: python tests/test_delay_differential_equations.py

Against formulas, ordinary equations solved one delay after the other, and rates from Lambert's W."""

from checks import close, method_examples, raises, run
from ashmath import *


def by_steps(f, history, count):
    """The same for the delay 1 as ordinary equations: the pieces on [0, 1], [1, 2] and so on are unknown functions of the time since each began."""
    size, starts, out = len(history(0)), list(history(Num(0))), None
    for n in range(1, count + 1):
        def slopes(t, x):
            values = [history(t - 1)] + [x[k:k + size] for k in range(0, n*size, size)]
            return Vector([v for k in range(n) for v in f(t + k, values[k + 1], values[k])])
        names = ", ".join(f"x{i}" for i in range(n*size))
        out = solve_ode(eval(f"lambda t, {names}: g(t, [{names}])", {"g": slopes}), 0, starts, precision=17)
        end = out(1) if n*size > 1 else [out(1)]
        starts = starts + list(end)[-size:]

    def piece(k):
        return lambda s: Vector([Num(v) for v in (out(s) if count*size > 1 else [out(s)])][k*size:(k + 1)*size])
    return [piece(k) for k in range(count)]


def test_formulas():
    y = solve_dde(lambda t, y, late: -late, 1, 0, 1)
    pieces = delay_formulas(lambda t, y, late: -late, 1, 0, 1, count=8)
    for k, p in enumerate(pieces):
        close(y(k + Num("0.6")), p(k + Num("0.6")), 14)
        t = k + Num("0.3")
        close(derivative(p)(t), -(pieces[k - 1](t - 1) if k else 1), 45)
    # sum of (-1)**k * (t - k + 1)**k / k!
    close(y(7.5), sum(((-1)**k * (Num("8.5") - k)**k / factorial(k) for k in range(9)), Num(0)), 14)
    for f, delay, history in ((lambda t, y, late: late - 2*y, 1, cos), (lambda t, y, late: -y - late + t, 2, lambda t: t), (lambda t, y, late: late**2, "0.5", 1)):
        pieces, y = delay_formulas(f, delay, 0, history), solve_dde(f, delay, 0, history)
        close([p((k + Num("0.4"))*Num(delay)) for k, p in enumerate(pieces)], [y((k + Num("0.4"))*Num(delay)) for k in range(3)], 13)
    raises(ValueError, delay_formulas, lambda t, y, late: y*late, 1, 0, 1)
    raises(ValueError, delay_formulas, lambda t, y, late: y, -1, 0, 1)


def test_against_steps():
    y = solve_dde(lambda t, y, late: y*(1 - late), 1, 0, lambda t: exp(t)/2)
    right = by_steps(lambda t, x, z: [x[0]*(1 - z[0])], lambda t: [exp(t)/2], 2)
    close([y("0.5"), y("1.8")], [right[0](Num("0.5"))[0], right[1](Num("0.8"))[0]], 13)
    z = solve_dde(lambda t, x, y, x1, y1: Vector(-y1, x1), 1, 0, lambda t: [cos(t), sin(t)])
    right = by_steps(lambda t, x, z: [-z[1], z[0]], lambda t: [cos(t), sin(t)], 2)
    close(z("1.7"), right[1](Num("0.7")), 13)
    swing = solve_dde(lambda t, x, v, x1, v1: -x - x1/2, 1, 0, [1, 0])
    right = by_steps(lambda t, x, z: [x[1], -x[0] - z[0]/2], lambda t: [Num(1), Num(0)], 3)
    close([swing(3), swing.slope(3)], right[2](Num(1)), 13)


def test_exact_solutions():
    # y = exp(c*t) for any c, if the number in front of y fits
    c = Num("-0.3")
    for delays, late in ((1, lambda t: 1), (lambda t: 1 + sin(t)/2, lambda t: 1 + sin(t)/2), (lambda t, y: 1/(1 + y*y), lambda t: 1/(1 + exp(2*c*t)))):
        y = solve_dde(lambda t, y, z: c*y + (z - y*exp(-c*late(t)))/2, delays, 0, lambda t: exp(c*t))
        close([y(t) for t in (1, 5)], [exp(c), exp(5*c)], 14)
    # y'(t) = y(y(t))/t has the solution t while ln(y) goes back to the start or later
    y = solve_dde(lambda t, y, late: y*late/t, lambda t, y: t - ln(y), 1, 1)
    close([y(2), y("2.7")], [2, Num("2.7")], 13)
    corners = y.corners(3)                                     # it looks at t = 1 where ln(y) = 1
    close(corners[1][0], exp(1), 13)
    assert [k for _, k in corners] == [1, 2]


def test_digits():
    f = lambda t, y, late: -y - late + sin(t)*y*late
    a, b = solve_dde(f, "0.7", 0, lambda t: cos(3*t)), solve_dde(f, "0.7", 0, lambda t: cos(3*t), precision=22)
    for t in (1, 3, 10):
        close(a(t), b(t), 14)
        assert abs(a.residual(t)) < Num("1e-13")


def test_stiff():
    # y = exp(-t) again, but a small error dies out like exp(-10000*t)
    y = solve_dde(lambda t, y, late: -10000*(y - late*exp(-1)) - late*exp(-1), 1, 0, lambda t: exp(-t))
    close(y(3), exp(-3), 13)
    y = solve_dde(lambda t, y, late: -2000*(y - late) + 1, 1, 0, 1)
    assert y._solver.stiff is False
    y(3)
    assert y._solver.stiff
    # after the start, y is late + 1/2000 but for what dies out
    close(y(3), 1 + 3*Num(1)/2000, 12)


def test_corners():
    y = solve_dde(lambda t, y, a, b: a - b, [1, Num("1.5")], 0, 1, start=0)
    assert y(0) == 0 and y(-1) == 1
    assert y.corners(2) == [(0, 0), (1, 1), (Num("1.5"), 1), (2, 2)]
    y = solve_dde(lambda t, y, late: late, 1, 0, lambda t: 0 if t < Num("-0.5") else 1, corners=["-0.5"], start=0)
    close([y("0.5"), y(1), y("1.5"), y(2)], [0, "0.5", "0.5", "0.625"], 14)
    assert y.slope(3, 2) == solve_dde(lambda t, y, late: late, 1, 0, lambda t: 0 if t < Num("-0.5") else 1, corners=["-0.5"], start=0).slope(2)
    close(derivative(y)("0.75"), 1, 14)


def test_rates():
    S = DelaySystem("-0.5", {2: "-0.8"})
    found = S.rates(5)
    # s = a + W(b*d*exp(-a*d))/d for every branch of W
    right = sorted((Num("-0.5") + lambertw(Num("-1.6")*exp(1), k)/2 for k in range(-6, 6)), key=lambda v: -v.real)
    close([v.real for v in found], [v.real for v in right[:len(found)]], 17)
    assert all(abs(S.characteristic(v)) < Num("1e-16") for v in found)
    assert DelaySystem(0, {1: -exp(-1)}).rates(2) == [-1, -1]                  # a double one
    assert S.is_stable() and S.stable_delays()[0][0] == 0
    # cos(w*d) = a/b and so on: the only crossing
    w = sqrt(Num("0.64") - Num("0.25"))
    close(S.stable_delays()[0][1], acos(Num("-0.5")/Num("0.8"))/w, 17)
    assert not DelaySystem(1, {1: 0}).is_stable() and not DelaySystem(0, {1: 0}).is_stable()
    assert DelaySystem(-2, {1: 1}).stable_delays() == [(0, inf)]
    raises(ValueError, DelaySystem(-1, {1: -2}, {1: 1}).is_stable)
    raises(ValueError, DelaySystem, 1, {0: 1})


def test_neutral_rates():
    S = DelaySystem(-1, {1: -2}, {1: "0.3"})
    s = S.rates(1)[0]
    close(s*(1 - Num("0.3")*exp(-s)), -1 - 2*exp(-s), 16)


def test_which_delays():
    # Stable, then not, then stable again: x'' + 0.1*x' + 4*x = 0.5*x(t - d)
    A, B = [[0, 1], [-4, "-0.1"]], [[0, 0], ["0.5", 0]]
    parts = DelaySystem(A, {1: B}).stable_delays()
    assert len(parts) > 1 and parts[0][0] == 0
    for (a, b), (c, _) in zip(parts, parts[1:]):
        for d, stable in ((b - Num("0.01"), True), (b + Num("0.01"), False), (c - Num("0.01"), False), (c + Num("0.01"), True)):
            assert DelaySystem(A, {d: B}).is_stable() == stable, d
    assert not DelaySystem(A, {parts[-1][1] + Num("0.01"): B}).is_stable()


def test_near_a_point():
    f = lambda t, y, late: 2*y*(1 - late)
    S = DelaySystem.near(f, 1, 1)
    close(S.rates(1)[0], lambertw(-2), 17)
    assert not S.is_stable() and DelaySystem.near(lambda t, y, late: y*(1 - late), 1, 1).is_stable()
    raises(ValueError, DelaySystem.near, f, 1, "0.5")
    # A second derivative, and a small change that really grows like that
    S = DelaySystem.near(lambda t, x, v, x1, v1: -sin(x1) - v/2, "0.9", [0, 0])
    y = solve_dde(lambda t, x, v, x1, v1: -sin(x1) - v/2, "0.9", 0, [Num("1e-6"), 0], precision=12)
    rate, (a, b) = S.rates(1)[0], (y(30), y(30 + 2*pi()/S.rates(1)[0].imag))
    close(ln(b/a)/(2*pi()/rate.imag), rate.real, 5)


def test_bad_arguments():
    raises(ValueError, solve_dde, lambda t, y: y, 1, 0, 1)
    raises(ValueError, solve_dde, lambda t, y, late: y, -1, 0, 1)
    raises(ValueError, solve_dde, lambda t, y, late: y, [], 0, 1)
    raises(TypeError, solve_dde, 3, 1, 0, 1)
    raises(ValueError, solve_dde(lambda t, y, late: late, lambda t: 1 - t, 0, 1), 2)
    raises(ArithmeticError, solve_dde(lambda t, y, late: y*y + late, 1, 0, 1), 3)
    raises(ValueError, solve_dde(lambda t, y, late: late, 1, 0, 1).slope, 1, -1)


def test_method_examples():
    method_examples(DDESolution, DelaySystem)


if __name__ == "__main__":
    run(globals())
