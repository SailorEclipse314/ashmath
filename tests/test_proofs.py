"""Checks for ashmath/calculus/proofs.py and ashmath/core/taylor.py.

Run: python tests/test_proofs.py [--python] [names of tests]
"""

import math
import random

from checks import raises, run

from ashmath import (
    Interval, Num, acos, acosh, asin, asinh, atan, atanh, cos, cosh, cot, csc, derivative, e, exp,
    integral, lambertw, ln, log, pi, proven_integral, proven_maximum, proven_minimum, proven_roots,
    root, sec, sin, sinh, sqrt, tan, tanh)
from ashmath.calculus.proofs import _series


def at_precision(p, f, *args):
    Num.precision, old = p, Num.precision
    try:
        return f(*args)
    finally:
        Num.precision = old


def near(x, value, digits):
    """Does the interval hold this value (rounded to 80 digits), and is it narrow?"""
    x = Interval(x)
    wider = at_precision(90, lambda: x + Interval("-1e-70", "1e-70"))
    assert value in wider, f"{value} is not in {x}"
    assert x.width <= Num(10) ** -digits * max(abs(value), 1), f"{x} is wide"


def test_series():
    """The coefficients must hold f, f', f''/2, ... at every point."""
    rng = random.Random(1)
    functions = {                                # and numbers to try it near
        sqrt: 2, exp: 1, ln: 2, sin: 1, cos: 1, tan: 1, sec: 1, csc: 1, cot: 1, asin: 0.4,
        acos: 0.4, atan: 1, sinh: 1, cosh: 1, tanh: 1, asinh: 1, acosh: 2, atanh: 0.4, log: 2,
        (lambda x: root(x, 3)): 2, (lambda x: x**7): -1, (lambda x: x**-3): 1.5,
        (lambda x: x**0.3): 1.5, (lambda x: x**x): 1, (lambda x: 2**x): 1,
        (lambda x: log(5, x)): 3, (lambda x: (x**2 - 2*x + 3)**5): 0.5, (lambda x: x * x - x): 1,
        (lambda x: (1 + x) / (2 - x)): 0.5, (lambda x: 3 - 1 / x): 1, (lambda x: abs(x)**3): -2,
        (lambda x: sin(x)**2 * exp(-x)): 1, (lambda x: (x - x) + (sin(x) - 2)**3): 1}
    for f, center in functions.items():
        for width in (0, 0.001, 0.1):
            low = Num(round(center + rng.uniform(-0.1, 0.1), 4))
            x = Interval(low, low + width)
            c = _series(f, x, 5)
            for point in (x.lower, x.midpoint, x.upper):
                for k in range(6):
                    value = at_precision(80, lambda: derivative(f, k)(point) / math.factorial(k))
                    wider = at_precision(90, lambda: c[k] + Interval("-1e-60", "1e-60"))
                    assert value in wider, (
                        f"{f.__name__} near {center}, coefficient {k}: {value} is not in {c[k]}")
                    assert width or c[k].width < Num("1e-40"), f"{f.__name__}: {c[k]} is wide"


def test_roots():
    r = proven_roots(lambda x: x**2 - 2, -5, 5)
    assert not r.possible and len(r.proven) == 2
    near(r.proven[1], at_precision(80, sqrt, 2), 49)
    assert proven_roots(lambda x: x**2 - 4, -5, 5) == ([Interval(-2), Interval(2)], [])
    assert proven_roots(lambda x: x**2 + 1, -9, 9) == ([], [])
    assert proven_roots(lambda x: x - 3, 3, 5) == ([Interval(3)], [])
    assert proven_roots(lambda x: x, 0, 0) == ([Interval(0)], [])
    assert proven_roots(lambda x: abs(x) - 1, -2, 3) == ([Interval(-1), Interval(1)], [])
    assert proven_roots(lambda x: 7, 0, 1) == ([], [])
    r = proven_roots(sin, 0, 100)
    assert len(r.proven) == 32 and not r.possible
    for k, x in enumerate(r.proven):
        near(x, at_precision(80, lambda: k * pi()), 48)
    r = proven_roots(lambda x: exp(x) - 3*x, 0, 2, precision=20)
    assert len(r.proven) == 2 and str(r.proven[0].lower) == "0.61906128673594511215"
    # pi() is the true pi in there, not a rounded one
    assert len(proven_roots(lambda x: sin(pi() * x) + 0 * e(), "0.5", "2.5").proven) == 2


def test_polynomials():
    """Every root must be found, for polynomials made from known roots."""
    rng = random.Random(2)
    for _ in range(60):
        roots = sorted({Num(rng.randint(-60, 60)) / 8 for _ in range(rng.randint(1, 6))})

        def f(x):
            y = 3
            for r in roots:
                y = y * (x - r)
            return y
        inside = [r for r in roots if -5 <= r <= 5]
        r = proven_roots(f, -5, 5)
        assert r.proven == [Interval(x) for x in inside] and not r.possible, f"{roots}: {r}"


def test_doubtful_roots():
    r = proven_roots(lambda x: (x - 1)**2 * (x - 2), 0, 3)
    assert r.proven == [2] and len(r.possible) == 1
    assert 1 in r.possible[0] and r.possible[0].width < Num("1e-10")
    r = proven_roots(tan, 1, 4)                       # it has no root at pi/2
    assert len(r.proven) == 1 and len(r.possible) == 1 and pi() / 2 in r.possible[0]
    r = proven_roots(lambda x: sin(1 / x), 0, 1)      # it has infinitely many near 0
    for k in range(1, 30):
        x = at_precision(80, lambda: 1 / (k * pi()))
        assert any(abs(y.midpoint - x) < Num("1e-45") for y in r.proven)
    assert any(0 in y for y in r.possible)
    r = proven_roots(lambda x: x - 5 if x > 1 else x + 5, -9, 9)
    assert r.proven == [-5, 5] and len(r.possible) == 1 and 1 in r.possible[0]


def test_integrals():
    def exact(f):
        return at_precision(80, f)
    near(proven_integral(0, 1, exp), exact(lambda: exp(1) - 1), 14)
    near(proven_integral(0, 1, exp, 45), exact(lambda: exp(1) - 1), 44)
    near(proven_integral(0, 1, exp, 65), exact(lambda: exp(1) - 1), 64)
    near(proven_integral(0, Interval.pi(), sin), Num(2), 14)
    near(proven_integral(Interval.pi(), 0, sin), Num(-2), 14)
    near(proven_integral(0, 1, sqrt), exact(lambda: Num(2) / 3), 14)
    near(proven_integral(-1, 2, abs), Num("2.5"), 14)
    near(proven_integral(1, 0, lambda x: 4 / (1 + x**2)), exact(lambda: -pi()), 14)
    near(proven_integral(1, 5, lambda x: 1 / x), exact(lambda: ln(5)), 14)
    near(proven_integral(-2, 3, lambda x: 7), Num(35), 14)
    near(proven_integral(0, 10, lambda x: sin(x**2)),
         at_precision(80, lambda: integral(0, 10, lambda x: sin(x**2), precision=75)), 14)
    assert proven_integral(2, 2, exp) == 0 and 0 in proven_integral(-1, 1, sin)
    for f in (lambda x: 1 / x, lambda x: 1 / sqrt(abs(x)), lambda x: 1 if x > 0.1 else 0, ln):
        raises(ValueError, proven_integral, -1, 1, f)


def test_lowest_and_highest():
    x, value = proven_minimum(lambda x: x**4 - 3*x**2 + x, -2, 2)
    assert len(x) == 1 and str(value)[:22] == "[-3.513905038934789021"
    assert all(_series(lambda x: 4*x**3 - 6*x + 1, y, 0)[0].lower <= 0 for y in x)
    x, value = proven_maximum(lambda x: x * (10 - 2*x)**2, 0, 5)
    near(x[0], at_precision(80, lambda: Num(5) / 3), 48)
    near(value, at_precision(80, lambda: Num(2000) / 27), 48)
    x, value = proven_minimum(cos, 0, 20)
    assert len(x) == 3 and -1 in value
    for k, y in enumerate(x):
        near(y, at_precision(80, lambda: (2*k + 1) * pi()), 47)
    assert proven_minimum(lambda x: (x**2 - 1)**2, -3, 2) == ([Interval(-1), Interval(1)], 0)
    assert proven_minimum(lambda x: 5, -3, 2) == ([Interval(-3, 2)], 5)
    assert proven_minimum(exp, 0, 3) == ([Interval(0)], 1)
    assert proven_maximum(lambda x: x, 0, 3) == ([Interval(3)], 3)
    assert proven_minimum(sqrt, 0, 2).value == 0
    assert proven_minimum(lambda x: x, 4, 4) == ([Interval(4)], 4)
    for f in (abs, lambda x: x**4, lambda x: abs(x) + x**2):
        x, value = proven_minimum(f, -1, 2)
        assert len(x) == 1 and 0 in x[0] and 0 in value and value.width < Num("1e-45")
    raises(ValueError, proven_minimum, lambda x: 1 / x, -3, 2)


def test_lowest_of_many():
    """Against 2000 samples, for wavy functions with many dips."""
    rng = random.Random(3)
    for _ in range(12):
        a, b, c = (Num(round(rng.uniform(1, 9), 3)) for _ in range(3))

        def f(x):
            return sin(a * x) + cos(b * x + c) + x**2 / 20
        x, value = proven_minimum(f, -5, 5, precision=20)
        samples = [(f(p), p) for p in (Num(k) / 200 - 5 for k in range(2001))]
        lowest, place = min(samples)
        assert value.lower <= lowest <= value.upper + Num("0.01") and value.width < Num("1e-17")
        assert len(x) == 1 and value.lower <= f(x[0].midpoint) <= value.upper + Num("1e-17")


def test_misuse():
    raises(TypeError, proven_roots, 5, 0, 1)
    raises(TypeError, proven_roots, lambertw, 1, 2)
    raises(TypeError, proven_roots, derivative(sin), 1, 2)
    raises(TypeError, proven_integral, 0, 1, lambda x: math.sin(x))
    raises(TypeError, proven_minimum, lambda x: x * 1j, 0, 1)
    raises(ValueError, proven_roots, sin, 2, 1)
    raises(ValueError, proven_roots, sin, 1, 2, 0)
    assert sqrt(2) == Num(2).sqrt() and pi() == Num.pi()     # back to normal numbers


if __name__ == "__main__":
    run(globals())
