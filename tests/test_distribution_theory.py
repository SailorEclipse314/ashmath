"""Checks distributions, test functions and fundamental solutions: python tests/test_distribution_theory.py

The answers come from integrals by hand, and from the definitions: what a derivative, product or convolution does to test functions."""

from checks import CORE, close, digits, method_examples, raises, run
from ashmath import *
from ashmath.core.compiled import Formula

D, E = Distribution, fundamental_solution
half = Num("0.5")


def bell(x):
    return exp(-(x - half)**2)


def hills(n):
    """A smooth function of n variables that isn't a product of functions of one."""
    return TestFunction([lambda x, y: exp(-x**2 - 2*(y - half)**2 - x*y), lambda x, y, z: exp(-x**2 - 2*(y - half)**2 - x*y - z**2),
                         lambda x, y, z, w: exp(-x**2 - 2*(y - half)**2 - x*y - z**2 - w**2)][n - 2])


def test_test_functions():
    b = bump(1, 2)
    assert b(3) == 0 == b(-1) and b.support == [(-1, 3)]
    close(b(1), exp(-1))
    close(bump().integral(), Num("0.44399381616807943782304892117055266"), 34)
    close(b.derivative()(2), derivative(lambda x: exp(-1/(1 - ((x - 1)/2)**2)))(2), 40)
    close((b * b)(0), b(0)**2)
    close(TestFunction(lambda x, y: exp(-x**2 - y**2)).integral(), pi(), 48)
    raises(ValueError, TestFunction, abs)
    raises(ValueError, TestFunction, lambda x: 1/x)
    raises(ValueError, bump, 0, 0)


def test_derivatives():
    assert D(abs).derivative(2) == D.delta(0) * 2
    assert D.step(1).derivative() == D.delta(1)
    assert D(lambda x: x**2, on=(0, 1)).derivative() == D(lambda x: 2*x, on=(0, 1)) - D.delta(1)
    assert D(lambda x: abs(x - 1)*abs(x + 1)).derivative(2).spikes() == [(-1, 0, 4), (1, 0, 4)]
    assert D(principal_value()) == D(lambda x: ln(abs(x))).derivative()
    square = D(1, on=[(0, 1), (0, 2)])
    assert square.derivative(1, 1) == D.delta(0, 0) - D.delta(1, 0) - D.delta(0, 2) + D.delta(1, 2)
    for T in (D(lambda x: sqrt(abs(x))), D(lambda x: ln(abs(x))), D.power(-2), D(lambda x: abs(sin(x)), on=(-4, 5)), D.delta(half, orders=1)):
        for k in (1, 2) if CORE else (1,):        # T'(phi) = -T(phi')
            close(T.derivative(k).pair(bump(0, 2)), (-1)**k * T.pair(bump(0, 2).derivative(k)), 11)


def test_finite_parts():
    with digits(50 if CORE else 25):
        close(D(principal_value()).pair(bell), integral(0, inf, lambda x: (bell(x) - bell(-x))/x, precision=20), 13)
        # what is left of the integral of exp(-x)/x**3 from e to inf without the terms that blow up
        close(D.power(-3).pair(lambda x: exp(-x)), (Num(3)/2 - euler_gamma())/2, 13)
        close(D.power("-1.5").pair(lambda x: exp(-x)), gamma(-half), 13)
        assert D(lambda x: x) * D(principal_value()) == D(1)
        assert D(lambda x: x**2) * D.power(-3) == D.power(-1)
        assert D(principal_value(0, 2)).to_generalized() == principal_value(0, 2)


def test_products():
    assert D(exp) * D.delta(0, orders=2) == D.delta(0, orders=2) - 2*D.delta(0, orders=1) + D.delta(0)
    assert D(lambda x: x) * D.delta(0) == D(0) and D.step(0) * D.step(1) == D.step(1)
    T = D(lambda x: ln(abs(x))).derivative(2)
    close((T * D(sin)).pair(bump(0, 2)), T.pair(bump(0, 2) * sin), 12)
    for one, other in ((D.delta(0), D.delta(0)), (D.delta(0), D.step(0)), (D(principal_value()), D(abs))):
        raises(ValueError, lambda: one * other)
    raises(ValueError, D, lambda x: 1/x)
    raises(ValueError, D, isprime)


def test_moves():
    T = D(lambda x: x, on=(0, 2)) + D.delta(1, orders=1)
    phi = TestFunction(bell)
    for c in (2, -half):
        close(T.scale(c).pair(bell), T.pair(lambda x: bell(x/c)) / abs(c), 13)
    close(T.shift(3).pair(bell), T.pair(lambda x: bell(x + 3)), 13)
    both = T.tensor(D(abs, on=(-1, 1)))
    close(both.pair(lambda x, y: bell(x)*bell(2*y)), T.pair(phi) * D(abs, on=(-1, 1)).pair(lambda y: bell(2*y)), 12)


def test_convolutions():
    """(S * T)(phi) is S(x) T(y) at the function phi(x + y)."""
    ramp = D(lambda x: x*exp(-x), on=(0, None))
    for S, T in ((D(1, on=(0, 1)), D(1, on=(0, 2))), (D(lambda x: x**2, on=(-1, 1)), D(cos)), (ramp, D(sin, on=(1, None))),
                 (D(lambda x: exp(-abs(x))), D(lambda x: exp(-2*abs(x - 1)))),
                 (D(lambda x: exp(-x), on=(0, None)), D(lambda x: exp(x), on=(None, 2))),
                 (D(exp, on=(None, 1)), D(lambda x: x, on=(None, 0)))):
        out = S.convolve(T)
        assert out == T.convolve(S)
        close(out.pair(bell), S.tensor(T).pair(lambda x, y: exp(-(x + y - half)**2)), 7)
    assert D.delta(1, orders=1).convolve(D.delta(2)) == D.delta(3, orders=1)
    assert D(principal_value()).convolve(D.delta(2)) == D(lambda x: ln(abs(x - 2))).derivative()
    square = D(1, on=[(0, 1), (0, 1)])
    assert square.convolve(square) == D(1, on=(0, 1)).convolve(D(1, on=(0, 1))).tensor(D(1, on=(0, 1)).convolve(D(1, on=(0, 1))))
    raises(ValueError, D(1).convolve, D(1))
    raises(ValueError, D.step(0).convolve, D(1, on=(None, 0)))


def test_smoothing():
    f = D.step(0).smoothed(half)
    assert f(-1) == 0
    close([f(0), f(1)], [half, 1], 13 if Formula else 10)
    assert D(1, on=(0, 1)).convolve(bump())("1.9999") < Num("1e-2000")
    close(f.derivative()(0), D.delta(0).smoothed(half)(0), 13 if Formula else 9)


def test_fourier():
    with digits(50 if CORE else 25):
        assert D(1).fourier_transform() == D.delta(0) * 2*pi()
        T = D(1, on=(-1, 1)).fourier_transform()
        close(T.pair(bump(0, 2)), integral(-2, 2, lambda w: (2*sin(w)/w if w else Num(2)) * bump(0, 2)(w), precision=15), 12 if Formula else 9)
        # the transform goes over to the test function
        phi = TestFunction(lambda x: exp(-x**2/2))
        for T in (D(lambda x: abs(x)), D.step(1), D(principal_value()), D.delta(1, orders=2)):
            close(T.fourier_transform().pair(phi), T.pair(TestFunction(lambda x: sqrt(2*pi())*exp(-x**2/2))), 12)
        raises(ValueError, D(lambda x: exp(-x**2)).fourier_transform)


def test_one_variable():
    for P in (lambda D: D + 2, lambda D: D**2 + 1, lambda D: D**3 - D, lambda D: (D - 1)**2, lambda D: D**2 + 2*D + 5, lambda D: 2*D**4 + D,
              lambda D: D**3 + D + 1, lambda D: D**2, lambda D: D + I):
        close(E(P).apply(P).pair(bell), bell(0), 13)
    f = E(lambda D: D**2 + 1).convolve(D(lambda x: x, on=(0, None)))
    assert f == D(lambda x: x - sin(x), on=(0, None))


def at_best(digits, n):
    """Only the C++ core gets more digits than these for functions of several variables that don't separate."""
    return digits if Formula is not None else min(digits, 8 if n == 2 else 5)


def solves(P, n, digits):
    """The fundamental solution gives phi(0) at any test function, to all of these digits."""
    phi, digits = hills(n), at_best(digits, n)
    v = E(P).apply(P).pair(phi, digits)
    close(v / phi(*[0] * n), 1, digits - 1)
    assert len(str(v).replace("0.", "")) <= digits


def test_plane():
    solves(lambda x, y: x**2 + y**2, 2, 40)
    solves(lambda x, y: x**2 + y**2, 2, 9)        # this is a faster way, with floats
    solves(lambda x, y: x + I*y, 2, 20)
    solves(lambda t, x: t - 3*x**2, 2, 50)
    solves(lambda t, x: 2*t**2 - 8*x**2, 2, 50)
    solves(lambda t, x: 2*t**2 - 8*x**2, 2, 9)
    T = E(lambda t, x: t - x**2)
    phi, digits = bump([Num("0.2"), Num("0.1")], 1), at_best(25, 2)
    close(T.apply(lambda t, x: t - x**2).pair(phi, digits), phi(0, 0), digits - 1)


def test_space():
    solves(lambda x, y, z: x**2 + y**2 + z**2, 3, 30)
    solves(lambda x, y, z: x**2 + y**2 + z**2, 3, 6)
    solves(lambda x, y, z: x**2 + y**2 + z**2 - 1, 3, 10)
    solves(lambda x, y, z: x**2 + y**2 + z**2 + 1, 3, 6)


def test_time():
    solves(lambda t, x, y: t - x**2 - y**2, 3, 30)
    solves(lambda t, x, y: t - x**2 - y**2, 3, 6)
    solves(lambda t, x, y: t**2 - 3*x**2 - 3*y**2, 3, 6)
    solves(lambda t, x, y, z: 3*t**2 - 12*(x**2 + y**2 + z**2), 4, 8)
    solves(lambda t, x, y, z: 3*t**2 - 12*(x**2 + y**2 + z**2), 4, 6)
    raises(ValueError, E, lambda t, x: t + x**2)
    raises(ValueError, E, lambda t, x: t*x + 1)


def test_layers():
    sphere = D.layer(lambda u, v: [sin(u)*cos(v), sin(u)*sin(v), cos(u)], [0, 0], [pi(), 2*pi()])
    close(sphere.pair(lambda x, y, z: exp(-x**2 - y**2 - z**2)), 4*pi()*exp(-1), 7)
    circle = D.layer(lambda t: [cos(t), sin(t)], 0, 2*pi())
    close(circle.derivative(1, 0).pair(lambda x, y: x*exp(-x**2 - y**2)), -circle.pair(lambda x, y: (1 - 2*x**2)*exp(-x**2 - y**2)), 12)
    # delta(x**2 - 4) is made of two spikes
    assert D.delta_of(lambda x: x**2 - 4) == (D.delta(2) + D.delta(-2)) / 4


def test_many_variables():
    flat, round_one = (lambda x, y: exp(-x**2 - y**2)), (lambda x, y, z: exp(-x**2 - y**2 - z**2))
    two, three = at_best(50, 2), at_best(50, 3)
    close(D(lambda x, y: ln(x**2 + y**2)).pair(flat, two), -pi()*euler_gamma(), two - 1)
    close(D(lambda x, y: 1/sqrt(x**2 + y**2)).pair(flat, two), pi()**(Num(3)/2), two - 1)
    close(D(lambda x, y: abs(x - y)).pair(flat, two), sqrt(2*pi()), 49 if Formula else 2)           # a corner
    close(D(lambda x, y, z: 1/sqrt(x**2 + y**2 + z**2)).pair(round_one, three), 2*pi(), three - 1)
    # a circle where the formula has a corner, and a place where it blows up that isn't 0
    once, more = [D(lambda x, y: sqrt(abs(x**2 + y**2 - 1))).pair(lambda x, y: exp(-x**2 - 2*(y - half)**2 - x*y), digits) for digits in (9, at_best(20, 2))]
    close(once, more, 8 if Formula else 2)
    close(more, Num("2.1416678559045669400281"), 19 if Formula else 2)
    close(D(lambda x, y: ln((x - 1)**2 + (y - 2)**2)).pair(lambda x, y: flat(x - 1, y - 2), two), -pi()*euler_gamma(), two - 1)
    raises(ValueError, D.delta(0, 0).pair, lambda x: exp(-x**2))


def test_only_digits_that_are_right():
    """Where the steps settle slowly, as on a corner, it must not show more digits than are right. This is the way with floats."""
    from ashmath.distribution_theory.boxes import _box_integral
    from ashmath.core.expressions import Expr
    x, y = Expr("x", 0), Expr("x", 1)
    gauss = Expr("f", "exp", -(x**2 + y**2))
    found, slip = _box_integral(Expr("f", "abs", x - y) * gauss, [[(None, None)], [(None, None)]], 9)
    assert abs(found - sqrt(2*pi())) < slip * 2 and slip < Num("0.01")
    found, slip = _box_integral(gauss, [[(None, None)], [(None, None)]], 9)
    assert abs(found - pi()) < slip * 2 and slip < Num("1e-8")


def test_method_examples():
    method_examples(Distribution, TestFunction)


if __name__ == "__main__":
    run(globals())
