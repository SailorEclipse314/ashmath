"""Checks for ashmath/calculus/complex_analysis.py: the answers must be right and narrow.

Run: python tests/test_complex_analysis.py [names of tests]. This needs the C++ core.
"""

import math
import random

from checks import raises, run

import ashmath
from ashmath import (
    ComplexInterval, I, Interval, Num, acosh, arc, asin, atan, circle, contour_integral, cos, cosh,
    count_poles, count_zeros, curve, derivative, exp, line, ln, log, pi, polyroots,
    proven_contour_integral, proven_laurent, proven_poles, proven_residue, proven_taylor,
    proven_zeros, root, sin, sqrt, tan, tanh)
from ashmath.calculus.complex_analysis import _box, _ends, _read

SQUARE = ComplexInterval(Interval(-5, 5), Interval(-5, 5))


def rectangle(a, b, c, d):
    return ComplexInterval(Interval(a, b), Interval(c, d))


def at_precision(p, f):
    old = Num.precision
    Num.precision = p
    try:
        return f()
    finally:
        Num.precision = old


def holds(box, value, digits=45):
    """Does the box hold this value (rounded to 80 digits), and is it narrow?"""
    value = Num(value)
    slack = Interval("-1e-70", "1e-70") * max(abs(value), 1)
    wider = at_precision(90, lambda: box + ComplexInterval(slack, slack))
    assert value in wider, f"{value} is not in {box}"
    assert box.width <= Num(10) ** -digits * max(abs(value), 1), f"{box} is wide"


def check(found, expected):
    """Exactly these points, given as {point: order}, and nothing left open."""
    assert not found.possible, found
    assert len(found.proven) == len(expected), found
    for z, order in expected.items():
        near = [p for p in found.proven if abs(p.where.midpoint - z) < Num("1e-9")]
        assert len(near) == 1 and near[0].order == order, f"{z}: {found}"
        holds(near[0].where, z)


def test_series():
    """The coefficients must hold those of f at every point of a box."""
    rng = random.Random(1)
    functions = [
        exp, sin, cos, tan, sqrt, ln, asin, atan, acosh, tanh, cosh, log, ashmath.acos,
        ashmath.asinh, ashmath.atanh, ashmath.sinh, ashmath.sec, ashmath.csc, ashmath.cot,
        lambda z: root(z, 3), lambda z: z**7, lambda z: z**-3, lambda z: z**z,
        lambda z: 2**z, lambda z: (-2)**z, lambda z: z**Num("0.3+0.2i"), lambda z: log(z, 2),
        lambda z: (z**2 - 2*z + 3*I)**5, lambda z: sin(z)**2 * exp(-z) / (z + 7),
        lambda z: 3 - pi()/z, lambda z: exp(sin(z)) + sqrt(2)*z, lambda z: ln(z)**-2]
    for f in functions:
        steps, _ = _read(f, 50)
        for width in ("0", "0.001", "0.05"):
            x, y = Num(round(rng.uniform(1.3, 2.5), 4)), Num(round(rng.uniform(0.3, 2), 4))
            z = rectangle(x, x + Num(width), y, y + Num(width))
            c = [_box(ends) for ends in steps.series(_ends(z), 4, 60)]
            for point in (Num(x, y), z.midpoint, Num(z.real.upper, z.imag.lower)):
                for k in range(5):
                    value = at_precision(
                        80, lambda: (derivative(f, k) if k else f)(point) / math.factorial(k))
                    slack = Interval("-1e-60", "1e-60") * max(abs(value), 1)
                    wider = at_precision(90, lambda: c[k] + ComplexInterval(slack, slack))
                    assert value in wider, f"{f.__name__} at {point}, {k}: {value} not in {c[k]}"
                    assert width != "0" or c[k].width < Num("1e-48") * max(abs(value), 1)


def test_zeros():
    w = (-1 + I*sqrt(3)) / 2
    check(proven_zeros(lambda z: z**3 - 1, SQUARE), {Num(1): 1, w: 1, w.conjugate(): 1})
    check(proven_zeros(sin, rectangle(-7, 7, -1, 1)), {k * pi(): 1 for k in range(-2, 3)})
    check(proven_zeros(cosh, rectangle(-1, 1, 0, 5)), {I*pi()/2: 1, 3*I*pi()/2: 1})
    check(proven_zeros(lambda z: (z - 1)**2 * (z + I)**3, SQUARE), {Num(1): 2, -I: 3})
    check(proven_zeros(lambda z: 1 - cos(z), rectangle(-1, 7, -1, 1)), {Num(0): 2, 2*pi(): 2})
    check(proven_zeros(lambda z: z**2 - 2*z + 1, SQUARE), {Num(1): 2})
    check(proven_zeros(lambda z: ln(z) - 1 - I, rectangle("0.1", 5, -5, 5)), {exp(1 + I): 1})
    check(proven_zeros(lambda z: sqrt(z) - 2, rectangle(1, 5, -5, 5)), {Num(4): 1})
    check(proven_zeros(lambda z: 3, SQUARE), {})
    # exactly known points are single points, and zeros of real functions are real
    assert proven_zeros(lambda z: z**2 + 1, SQUARE).proven[0].where == -I
    assert all(z.where.is_real() for z in proven_zeros(sin, SQUARE).proven)
    # other precisions
    for p in (5, 120):
        z = proven_zeros(lambda z: z**2 - 2, circle(0, 2), p).proven[1].where
        holds(at_precision(p + 10, lambda: z + 0), at_precision(150, lambda: sqrt(2)), p - 2)


def test_random_polynomials():
    rng = random.Random(2)
    for _ in range(12):
        roots = {}
        for _ in range(rng.randint(1, 6)):
            z = Num(rng.randint(-40, 40), rng.randint(-40, 40)) / 10
            roots[z] = rng.choice((1, 1, 1, 2, 3))

        def f(z):
            result = 1
            for a, order in roots.items():
                result = result * (z - a)**order
            return result
        check(proven_zeros(f, SQUARE), roots)
        check(proven_poles(lambda z: exp(z) / f(z), SQUARE), roots)
        coefficients = [rng.randint(-9, 9) for _ in range(8)] + [1]
        right = polyroots(coefficients[::-1])
        found = proven_zeros(lambda z: sum(c * z**k for k, c in enumerate(coefficients)),
                             circle(0, 12))
        assert not found.possible and sum(z.order for z in found.proven) == 8
        for z in found.proven:
            assert min(abs(z.where.midpoint - a) for a in right) < Num("1e-20")


def test_poles():
    check(proven_poles(lambda z: 1/(z**2 + 1), circle(0, 2)), {I: 1, -I: 1})
    check(proven_poles(tan, rectangle(0, 5, -1, 1)), {pi()/2: 1, 3*pi()/2: 1})
    check(proven_poles(lambda z: 1/sin(z)**2 + 1/z, rectangle(-1, 4, -1, 1)), {Num(0): 2, pi(): 2})
    # what cancels is neither a zero nor a pole
    check(proven_zeros(lambda z: sin(z)/z, circle(0, 4)), {pi(): 1, -pi(): 1})
    check(proven_poles(lambda z: sin(z)/z, circle(0, 4)), {})
    check(proven_poles(lambda z: tan(z)/sin(z), rectangle(1, 4, -1, 1)), {pi()/2: 1})
    check(proven_poles(lambda z: 1/(z - 1) - z/(z - 1), SQUARE), {})
    check(proven_poles(lambda z: (z**2 - 1)/(z - 1)**3, SQUARE), {Num(1): 2})


def test_what_cannot_be_proven():
    r = proven_zeros(lambda z: (z**2 - 2)/(z - sqrt(2)), SQUARE)
    assert len(r.proven) == 1 and len(r.possible) == 1 and sqrt(2) in r.possible[0]
    r = proven_poles(lambda z: exp(1/z), SQUARE)        # an essential singularity
    assert not r.proven and any(0 in z for z in r.possible)
    r = proven_zeros(lambda z: sqrt(z) - 2, SQUARE)     # a branch cut in the region
    assert [z.where for z in r.proven] == [4] and any(-3 in z for z in r.possible)
    r = proven_zeros(lambda z: 1 - cos(z), rectangle(5, 7, 0, 1))            # on the edge
    assert not r.proven and len(r.possible) == 1
    close = Num(1) + Num("1e-30")
    r = proven_zeros(lambda z: z**2 - (1 + close)*z + close, SQUARE)
    assert sum(z.order for z in r.proven) == 2 and not r.possible


def test_counts():
    assert count_zeros(lambda z: z**5 - z + 1, circle(0, 2)) == 5
    assert count_zeros(lambda z: z**5 - z + 1, circle(0, 1)) == 2
    assert count_zeros(lambda z: z**2 - 1, circle(0, 1)) == 2          # on the edge
    assert count_poles(tan, circle(0, 10)) == 6
    assert count_zeros(lambda z: exp(z) - z, SQUARE) == 2
    assert count_zeros(lambda z: z**20, circle(0, 1)) == 20
    assert count_zeros(lambda z: z**2 + 1, 5) == 0
    # the argument principle: zeros - poles is the integral of f'/f over 2 pi i
    def f(z):
        return (z**4 + 2*z - 3) / sin(z)
    slope = derivative(f)
    total = contour_integral(lambda z: slope(z)/f(z), circle(Num("0.3"), 4))
    region = circle(Num("0.3"), 4)
    assert round((total / (2*pi()*I)).real) == count_zeros(f, region) - count_poles(f, region)
    raises(ValueError, count_zeros, lambda z: 1 - cos(z), rectangle(5, 7, 0, 1))
    raises(ValueError, count_poles, ln, SQUARE)


def test_residues():
    holds(proven_residue(lambda z: 1/(z**2 + 1), I), -I/2)
    holds(proven_residue(lambda z: 1/sin(z), pi()), -1)
    holds(proven_residue(lambda z: z/sin(z)**2, pi()), 1)
    holds(proven_residue(lambda z: 1/(z*(z - 1)), 0), -1)
    holds(proven_residue(lambda z: exp(z)/z**4, 0), Num(1)/6, 44)
    holds(proven_residue(lambda z: z/(1 - cos(z)), 2*pi()), 2)
    holds(proven_residue(lambda z: 1/(z**2 - 2), ComplexInterval(Interval(1, 2))), 1/sqrt(8))
    assert proven_residue(exp, 1) == 0
    # two poles that are close together give the sum
    tiny = Num("1e-20")
    holds(proven_residue(lambda z: exp(z)/(z*(z - tiny)), rectangle(-tiny, 2*tiny, -tiny, tiny)),
          at_precision(130, lambda: (exp(tiny) - 1)/tiny), 25)
    raises(ValueError, proven_residue, sqrt, 0)


def test_taylor_and_laurent():
    for k, c in enumerate(proven_taylor(exp, 0, 20)):
        holds(c, at_precision(80, lambda: Num(1) / math.factorial(k)))
    c = proven_taylor(lambda z: sin(z)/z, 0)
    assert c[0] == 1 and c[1] == 0 and len(c) == 6
    holds(c[2], at_precision(80, lambda: Num(-1)/6))
    assert proven_taylor(lambda z: z**9, 0, 3) == [0] * 4
    c = proven_taylor(ln, ComplexInterval(Interval(1, 2)), 1)
    assert ln(Num("1.5")) in c[0] and Num("0.7") in c[1]
    raises(ValueError, proven_taylor, lambda z: 1/z, 0)
    raises(ValueError, proven_taylor, ln, 0)

    s = proven_laurent(lambda z: 1/(z**2 * (z - 1)), 0)
    assert (s.first, s.last) == (-2, 5) and all(s[k] == -1 for k in range(-2, 6))
    assert s[-3] == 0 and s.residue == -1
    raises(IndexError, lambda: s[6])
    s = proven_laurent(lambda z: 1/sin(z), pi(), 3)
    assert s.first == -1 and pi() in s.center
    for k, value in ((-1, "-1"), (0, "0"), (1, Num(-1)/6), (3, Num(-7)/360)):
        assert abs(s[k].midpoint - Num(value)) < Num("1e-48")
    assert proven_laurent(lambda z: z, 0, -3)[-3] == 0

    s = proven_laurent(lambda z: exp(1/z), 0, 1, radius=1)
    for k in range(-5, 2):
        holds(s[k], at_precision(80, lambda: Num(1) / math.factorial(-k)) if k < 1 else 0)
    s = proven_laurent(lambda z: 1/(z*(z - 1)), 0, 3, radius=2, first=-4)
    for k in range(-4, 4):
        holds(s[k], 1 if k <= -2 else 0)
    raises(ValueError, proven_laurent, lambda z: 1/(z - 1), 0, radius=1)
    raises(ValueError, proven_laurent, sqrt, 0, radius=1)


def test_contour_integrals():
    def value(f, path, right, digits=14):
        holds(proven_contour_integral(f, path), right, digits)
    turn = at_precision(80, lambda: 2 * pi() * I)
    value(lambda z: 1/z, circle(0, 1), turn)
    value(lambda z: 1/z, -circle(0, 1), -turn)
    value(lambda z: 1/z, circle(0, 1) + circle(0, 2), 2 * turn, 13)
    value(lambda z: 1/z, [1+I, -1+I, -1-I, 1-I, 1+I], turn)
    value(lambda z: 1/z, curve(lambda t: 2*cos(t) + I*sin(t), 0, 2*Interval.pi()), turn)
    value(exp, line(0, 1 + I), at_precision(80, lambda: exp(1 + I) - 1))
    value(exp, circle(0, 1), 0)
    value(ln, arc(0, 1, 0, Interval.pi()/2), at_precision(80, lambda: 1 - I - pi()/2))
    value(sqrt, line(1, 4), at_precision(80, lambda: Num(14)/3))
    half = arc(0, 9, 0, Interval.pi()) + line(-9, 9)
    value(lambda z: exp(I*z)/(z**2 + 1), half, at_precision(80, lambda: pi()/exp(1)))
    holds(proven_contour_integral(lambda z: exp(z)/z, circle(0, 1), 60),
          at_precision(80, lambda: 2 * pi() * I), 58)
    for f in (tan, lambda z: 1/(z**3 - z + 5), lambda z: exp(sin(z))):
        path = line(-1, 1 + I) + arc(1, 1, pi()/2, 0)
        right = contour_integral(f, path, 30)
        assert abs(proven_contour_integral(f, path).midpoint - right) < Num("1e-14")
    raises(ValueError, proven_contour_integral, lambda z: 1/(z - 1), circle(0, 1))
    raises(ValueError, proven_contour_integral, sqrt, circle(0, 1))


def test_errors():
    for f in (abs, ashmath.lambertw, lambda z: z if z == 0 else 1, lambda z: "a", ashmath.conjugate):
        raises(TypeError, proven_zeros, f, SQUARE)
    raises(TypeError, proven_zeros, 5, SQUARE)
    raises(ValueError, proven_zeros, lambda z: z - z, SQUARE)
    raises(ValueError, proven_zeros, sin, line(0, 1))
    raises(ValueError, proven_zeros, sin, SQUARE, 0)
    raises(ZeroDivisionError, proven_zeros, lambda z: z / 0, SQUARE)


if __name__ == "__main__":
    run(globals())
