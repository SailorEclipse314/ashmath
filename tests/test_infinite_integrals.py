"""Integrals to inf and -inf, and up and down to I*inf and -I*inf.

Run it with: python tests/test_infinite_integrals.py
"""

from checks import close, raises, run

from ashmath import (
    I, Num, UnknownFunction, Vector, besselj, cos, euler_gamma, exp, inf, integral, ln, nsum, pi, si, sin, sqrt)


def right(value, *integral_of, **options):
    close(integral(*integral_of, **options), value, 13)


def test_whole_line():
    right(sqrt(pi()), -inf, inf, lambda x: exp(-x**2))
    right(-sqrt(pi()), inf, -inf, lambda x: exp(-x**2))
    right(sqrt(pi()), float("-inf"), float("inf"), lambda x: exp(-x**2))
    right(pi(), -inf, inf, lambda x: 1 / (1 + x**2))
    right(1, -inf, inf, lambda x: exp(-x**2 / 2) / sqrt(2 * pi()))
    assert integral(-inf, inf, lambda x: x * exp(-x**2)) == 0
    assert integral(inf, inf, exp) == 0


def test_half_line():
    right(1, 1, inf, lambda x: 1 / x**2)
    right(2 - exp(-5), -5, inf, lambda x: exp(-abs(x)))
    right(sqrt(pi()), 0, inf, lambda x: exp(-x) / sqrt(x))
    right(pi()**4 / 15, 0, inf, lambda x: x**3 / (exp(x) - 1))
    right(-euler_gamma(), 0, inf, lambda x: ln(x) * exp(-x))
    right(exp(3), -inf, 3, exp)
    close(integral(0, inf, lambda x: exp(-x**2), precision=60), sqrt(pi()) / 2, 48)
    close(integral(0, inf, lambda t: Vector(exp(-t), exp(-2 * t))), Vector(1, Num("0.5")), 13)


def test_swings():
    right(pi() / 2, 0, inf, lambda x: sin(x) / x)
    right(pi() / 2 - si(1), 1, inf, lambda x: sin(x) / x)
    right(sqrt(pi() / 8), 0, inf, lambda x: sin(x**2))            # doesn't get lower, only narrower
    right(1, 0, inf, lambda x: besselj(0, x))


def test_lost_digits():
    """Nearly everything cancels, and all digits have to be right."""
    ours, value = integral(-inf, inf, lambda x: exp(-x**2) * cos(10 * x)), sqrt(pi()) * exp(-25)
    assert abs(ours / value - 1) < Num("1e-13")


def test_far_peaks():
    right(sqrt(pi()), -inf, inf, lambda x: exp(-(x - 1000)**2))
    right(sqrt(pi()), -inf, inf, lambda x: exp(-(x + 100)**2))
    right(2 * sqrt(pi()), -inf, inf, lambda x: exp(-x**2) + exp(-(x - 77)**2))


def test_imaginary():
    right(I * sqrt(pi()), -I * inf, I * inf, lambda z: exp(z**2))
    right(I, 0, I * inf, lambda z: exp(I * z))
    right(-I, I * inf, 0, lambda z: exp(I * z))
    right(I * exp(I), 1, I * inf, lambda z: exp(I * z))           # straight up from 1
    right(I, 0, -I * inf, lambda z: -exp(-I * z))
    right(2 * pi() * I, 2 - I * inf, 2 + I * inf, lambda s: exp(s) / s**2)
    right(0, -1 - I * inf, -1 + I * inf, lambda s: exp(s) / s**2)  # the other side of the pole
    right(sqrt(pi()), -inf + I, inf + I, lambda z: exp(-z**2))


def test_several():
    right(1, [0, 0], [inf, lambda x: x], lambda x, y: exp(-x), n=2)
    right(1 - exp(-1), [0, lambda x: x], [1, inf], lambda x, y: exp(-y), n=2)
    close(integral(0, inf, lambda x, y: exp(-x - 2 * y), n=2, precision=8), Num("0.5"), 7)


def test_no_value():
    for lower, f in ((1, lambda x: 1 / x), (0, sin), (-inf, sin), (-inf, lambda x: x), (0, exp),
                     (-inf, lambda x: x / (1 + x**2)), (0, lambda x: 1), (0, lambda x: 1 / x**2),
                     (-1, lambda x: 1 / x**2), (0, lambda x: x * cos(x)), (0, lambda x: 1 / (x**2 - 2)),
                     (0, lambda x: sqrt(x) * sin(x)), (0, lambda x: sin(ln(x)))):
        raises(ArithmeticError, integral, lower, inf, f)
    raises(ValueError, integral, 2 - I * inf, 3 + I * inf, exp)
    raises(ValueError, integral, 2, 3 + I * inf, exp)
    try:
        integral(0, inf, UnknownFunction("a"))
    except TypeError as problem:
        assert "unknown function" in str(problem)
    else:
        raise AssertionError


def test_infinity():
    assert repr([inf * 2, -inf * I, I * inf / 2, inf + 5, 2 - I * inf, inf - 3 * I]) == \
        "[inf, -I*inf, I*inf, inf, 2 - I*inf, inf - 3*I]"
    assert -I * inf == I * -inf and I * inf != inf and I * I * inf == -inf and inf == inf + 1
    assert 2 + I * inf != I * inf and len({inf, inf + 1, I * inf}) == 2
    raises(ValueError, lambda: inf - inf)
    raises(ValueError, lambda: inf * 0)
    raises(ValueError, lambda: inf * (1 + I))
    raises(ValueError, nsum, lambda n: 1 / n**2, 1, I * inf)


if __name__ == "__main__":
    run(globals())
