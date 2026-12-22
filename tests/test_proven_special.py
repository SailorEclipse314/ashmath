"""Checks for ashmath/special/proven.py: special functions inside proofs and with intervals.

Run: python tests/test_proven_special.py [names of tests]. This needs the C++ core.
"""

import random

from checks import raises, run

from ashmath import (
    ComplexInterval, I, Interval, Num, airyai, airybi, besseli, besselj, besselk, bessely, beta,
    chebyt, chebyu, chi, ci, circle, cos, dawson, derivative, digamma, dirichlet_beta,
    dirichlet_eta, dirichlet_l, e1, ei, ellipe, ellipk, erf, erfc, erfi, euler_gamma, exp, fresnelc, fresnels,
    gamma, gegenbauer, hermite, hurwitz_zeta, hyp0f1, hyp1f1, hyp2f1, hyper, incomplete_beta,
    integral, jacobi, laguerre, lambertw, legendre, li, ln, loggamma, lower_gamma, pi, polygamma,
    polylog, proven_contour_integral, proven_integral, proven_laurent, proven_minimum,
    proven_poles, proven_residue, proven_roots, proven_taylor, proven_zeros, shi, si, siegeltheta,
    siegelz, sin, sqrt, upper_gamma, xi, zeta)
from ashmath.calculus.proofs import _series

HALF, THIRD = Num(1) / 2, Num(1) / 3

# name: the function, places for real x, and places for complex z (None: only real)
FUNCTIONS = {
    "gamma": (gamma, (-3.6, 4.5), 5),
    "loggamma": (loggamma, (0.2, 20), None),
    "digamma": (digamma, (0.2, 9), 4),
    "polygamma": (lambda z: polygamma(3, z), (0.3, 6), None),
    "beta": (lambda z: beta(z, Num("2.5")), (0.2, 6), None),
    "beta both": (lambda z: beta(z, z + 1), (0.2, 6), None),
    "lower_gamma": (lambda z: lower_gamma(Num("2.5"), z), (0.1, 8), None),
    "upper_gamma": (lambda z: upper_gamma(THIRD, z), (0.1, 8), None),
    "regularized": (lambda z: lower_gamma(3, z, True), (0.1, 8), None),
    "incomplete_beta": (lambda z: incomplete_beta(z, HALF, 3, True), (0.05, 0.9), None),
    "zeta": (zeta, (-5, 0.8), 12),
    "zeta right": (zeta, (1.2, 9), None),
    "hurwitz_zeta": (lambda s: hurwitz_zeta(s, Num("0.3")), (1.2, 6), None),
    "dirichlet_eta": (dirichlet_eta, (0.2, 6), None),
    "dirichlet_beta": (dirichlet_beta, (0.2, 6), None),
    "dirichlet_l": (lambda s: dirichlet_l(s, [0, 1, -1]), (-3, 6), 6),
    "dirichlet_l with a pole": (lambda s: dirichlet_l(s, [0, 1, 0, 1]), (1.2, 6), 6),
    "xi": (xi, (0.2, 6), 6),
    "siegeltheta": (siegeltheta, (0.5, 30), None),
    "siegelz": (siegelz, (0.5, 30), None),
    "polylog": (lambda z: polylog(3, z), (-0.85, 0.85), None),
    "hyper": (lambda z: hyper([1, HALF], [THIRD, 2, 3], z), (-9, 9), 5),
    "hyp0f1": (lambda z: hyp0f1(THIRD, z), (-9, 9), 5),
    "hyp1f1": (lambda z: hyp1f1(THIRD, 2, z), (-9, 9), 5),
    "hyp2f1": (lambda z: hyp2f1(THIRD, 2, HALF, z), (-0.8, 0.8), 0.6),
    "besselj": (lambda z: besselj(2, z), (-9, 9), 5),
    "besselj half": (lambda z: besselj(THIRD, z), (0.3, 9), None),
    "besselj below": (lambda z: besselj(-3, z), (-9, 9), None),
    "besseli": (lambda z: besseli(1, z), (-9, 9), 5),
    "bessely": (lambda z: bessely(THIRD, z), (0.3, 9), None),
    "besselk": (lambda z: besselk(HALF, z), (0.3, 5), None),
    "airyai": (airyai, (-7, 4), 3),
    "airybi": (airybi, (-7, 4), 3),
    "ellipk": (ellipk, (-0.8, 0.8), 0.6),
    "ellipe": (ellipe, (-0.8, 0.8), 0.6),
    "erf": (erf, (-3, 3), 2),
    "erfc": (erfc, (-3, 3), 2),
    "erfi": (erfi, (-3, 3), 2),
    "dawson": (dawson, (-3, 3), 2),
    "fresnels": (fresnels, (-3, 3), 2),
    "fresnelc": (fresnelc, (-3, 3), 2),
    "ei": (ei, (0.2, 9), None),
    "ei below": (ei, (-9, -0.2), None),
    "e1": (e1, (0.2, 9), None),
    "li": (li, (1.3, 30), None),
    "li below": (li, (0.1, 0.8), None),
    "si": (si, (-9, 9), 4),
    "shi": (shi, (-9, 9), 4),
    "ci": (ci, (0.2, 9), None),
    "chi": (chi, (0.2, 9), None),
    "legendre": (lambda z: legendre(6, z), (-2, 2), 2),
    "chebyt": (lambda z: chebyt(5, z), (-2, 2), 2),
    "chebyu": (lambda z: chebyu(5, z), (-2, 2), None),
    "hermite": (lambda z: hermite(5, z), (-2, 2), None),
    "laguerre": (lambda z: laguerre(4, 2, z), (-2, 2), None),
    "jacobi": (lambda z: jacobi(4, 1, 2, z), (-2, 2), None),
    "gegenbauer": (lambda z: gegenbauer(4, 2, z), (-2, 2), None),
}


def at_precision(p, f):
    old = Num.precision
    Num.precision = p
    try:
        return f()
    finally:
        Num.precision = old


def holds(box, value, digits=40, slack="1e-55"):
    """Does the box hold this value, which may be off a bit, and is it narrow?"""
    size = max(abs(value), 1)
    near = Interval(-Num(slack), Num(slack)) * size
    assert Num(value) in at_precision(90, lambda: ComplexInterval(box) + ComplexInterval(near, near)), (
        f"{value} is not in {box}")
    assert ComplexInterval(box).width <= Num(10) ** -digits * size, f"{box} is wide"


def places(name, count):
    """Real and complex places where this function can be tested."""
    rng = random.Random(name)
    f, (low, high), far = FUNCTIONS[name]
    for _ in range(count):
        yield f, Num(str(round(rng.uniform(low, high), 3)))
        if far is not None:
            x, y = (Num(str(round(rng.uniform(-far, far), 3))) for _ in range(2))
            yield f, x + y * I


def test_values():
    """At points, against the same function of an ordinary number."""
    for name in FUNCTIONS:
        for f, z in places(name, 3):
            right = at_precision(65, lambda: f(z))
            box = f(ComplexInterval(z) if isinstance(z, complex) or Num(z).imag else Interval(z))
            holds(box, right)


def test_wide():
    """A wide interval must hold the values everywhere in it."""
    for name in FUNCTIONS:
        rng = random.Random(name)
        f, (low, high), far = FUNCTIONS[name]
        for size in ("0.1", "1e-6", "1e-20"):
            size = Num(size)
            a = Num(str(round(rng.uniform(low, high - 0.1), 3)))
            try:
                box = f(Interval(a, a + size))
            except (ValueError, ArithmeticError):
                assert name in ("gamma",) and size == Num("0.1"), name       # there may be a pole
                continue
            assert ComplexInterval(box).width <= 3000 * size * max(abs(box).upper, 1), (
                f"{name}: {box} is wide")
            for k in range(5):
                x = a + size * k / 4
                assert at_precision(60, lambda: f(x)) in ComplexInterval(box) + Interval("-1e-48", "1e-48"), name
        if far is not None:
            a, b = (Num(str(round(rng.uniform(-far / 2, far / 2), 3))) for _ in range(2))
            box = f(ComplexInterval(Interval(a, a + size), Interval(b, b + size)))
            holds(box, f(a + size / 3 + (b + size / 2) * I), 15, "1e-45")


def test_slopes():
    """The slope and the second derivative that the real proofs use."""
    for name in FUNCTIONS:
        for f, x in places(name, 1):
            if not isinstance(x, Num) or x.imag:
                continue
            c = at_precision(60, lambda: _series(lambda t: f(t * 1), Interval(x), 2))
            holds(c[0], at_precision(65, lambda: f(x)))
            for n in (1, 2):
                holds(c[n], derivative(f, n)(x) / n, 20, "1e-25")


def rectangle(a, b, c, d):
    return ComplexInterval(Interval(a, b), Interval(c, d))


def check(found, expected):
    """Exactly these points, given as {point: order}, and nothing left open."""
    assert not found.possible, found
    assert len(found.proven) == len(expected), found
    for z, order in expected.items():
        near = [p for p in found.proven if abs(p.where.midpoint - z) < Num("1e-9")]
        assert len(near) == 1 and near[0].order == order, f"{z}: {found}"


def test_zeta():
    heights = [Num(x) for x in ("14.134725141734693790", "21.022039638771554993",
                                "25.010857580145688763")]
    check(proven_zeros(zeta, rectangle(0, 1, 1, 30), 15), {HALF + y * I: 1 for y in heights})
    check(proven_zeros(zeta, rectangle(-7, "0.9", -3, 3)), {-6: 1, -4: 1, -2: 1})
    check(proven_poles(zeta, rectangle(-2, 3, -3, 3)), {1: 1})
    found = proven_roots(siegelz, 10, 26, 15)
    assert not found.possible and len(found.proven) == 3
    for x, right in zip(found.proven, heights):
        holds(x, right, 12, "1e-17")
    laurent = proven_laurent(zeta, 1, 1, 20)
    assert laurent.first == -1
    holds(laurent.coefficients[1], euler_gamma(), 18)
    holds(proven_residue(lambda s: gamma(s) * zeta(s) * 2 ** -s, 1), HALF)
    holds(proven_contour_integral(zeta, circle(1, 2)), 2 * pi() * I, 12)
    y = proven_zeros(dirichlet_eta, rectangle(0, 2, -10, 10), 20).proven[0].where
    holds(y, 1 - 2 * pi() / ln(2) * I, 18)
    holds(dirichlet_beta(Interval(1)), pi() / 4)
    holds(dirichlet_eta(Interval(1)), ln(2))


def test_gamma():
    check(proven_poles(gamma, rectangle("-4.5", 3, -2, 2)), {-k: 1 for k in range(5)})
    check(proven_zeros(gamma, rectangle("-4.5", 3, -2, 2)), {})
    check(proven_poles(lambda z: gamma(z) ** 2 * z, rectangle("-2.5", 3, -1, 1), 20),
          {0: 1, -1: 2, -2: 2})
    holds(proven_residue(gamma, -3), -Num(1) / 6)
    holds(proven_contour_integral(gamma, circle(0, HALF), 25), 2 * pi() * I, 22)
    lowest = Num("1.46163214496836234126265954232572132846819620400644")
    check(proven_zeros(digamma, rectangle(1, 2, -1, 1)), {lowest: 1})
    found = proven_minimum(gamma, HALF, 4, 20)
    holds(found.x[0], lowest, 15)
    holds(found.value, gamma(lowest), 18)
    found = proven_roots(lambda x: gamma(x) - 2, "0.1", 5, 30)
    assert not found.possible and len(found.proven) == 2 and 3 in found.proven[1]
    holds(proven_integral(1, 2, lambda x: loggamma(x), 20), ln(2 * pi()) / 2 - 1, 17)
    holds(proven_taylor(loggamma, 1, 2)[2], pi() ** 2 / 12)


def test_others():
    zeros = [Num("2.404825557695772768621631879"), Num("5.520078110286310649596604113")]
    found = proven_roots(lambda x: besselj(0, x), 0, 6)
    assert not found.possible and len(found.proven) == 2
    for x, right in zip(found.proven, zeros):
        holds(x, right, 45, "1e-26")
    check(proven_zeros(lambda z: besselj(0, z), rectangle(-3, 6, -1, 1), 20),
          {-zeros[0]: 1, zeros[0]: 1, zeros[1]: 1})
    check(proven_zeros(airyai, rectangle(-5, 1, -1, 1), 15),
          {Num("-2.3381074104597670385"): 1, Num("-4.0879494441309706166"): 1})
    x, y = Num("1.4506161632436756"), Num("1.8809430001533158")
    check(proven_zeros(erf, rectangle(-1, 2, -1, 2), 15), {0: 1, x + y * I: 1})
    holds(proven_integral(0, 1, erf), erf(1) - (1 - exp(-1)) / sqrt(pi()), 16)
    holds(proven_integral(0, 1, lambda x: ellipk(x / 2), 20), integral(
        0, 1, lambda x: ellipk(x / 2)), 18, "1e-14")
    found = proven_roots(li, "1.1", 3)
    holds(found.proven[0], Num("1.45136923488338105028396848589"), 45, "1e-28")
    found = proven_roots(lambda x: legendre(5, x), -1, 1)
    assert not found.possible and len(found.proven) == 5 and found.proven[2] == 0
    check(proven_zeros(lambda z: legendre(3, z), rectangle(-1, 1, -1, 1), 20),
          {0: 1, -sqrt(Num(3) / 5): 1, sqrt(Num(3) / 5): 1})


def test_combined():
    """Functions of functions, and special functions of constants."""
    f = lambda z: zeta(z ** 2 + 2) * exp(z) + gamma(3) * besselj(1, sin(z)) - euler_gamma()
    z = Num("0.3") + Num("0.2") * I
    series = proven_taylor(f, z, 3, 30)
    holds(series[0], f(z), 28)
    h = Num("1e-12")
    holds(series[1], (f(z + h) - f(z - h)) / (2 * h), 18, "1e-20")
    f = lambda x: erf(x ** 2) - airyai(x) * zeta(3)
    x = proven_roots(f, 0, 2, 20).proven[0].midpoint
    assert abs(f(x)) < Num("1e-18")
    holds(besselj(Interval("0.5"), Num(2)), besselj(HALF, 2))
    holds(besselj(nu=1, z=Interval(2)), besselj(1, 2))
    assert legendre(3) == legendre(3)                    # still a polynomial


def test_errors():
    for f in (lambertw, lambda x: bessely(0, x), lambda x: polylog(HALF, x),
              lambda x: besselj(x, 2)):
        raises(TypeError, proven_zeros, f, rectangle(1, 2, 0, 1))
    raises(TypeError, proven_roots, lambertw, 1, 2)
    raises(TypeError, proven_roots, lambda x: bessely(0, x), 1, 2)
    raises((ValueError, ArithmeticError), gamma, Interval(-1, 1))
    raises((ValueError, ArithmeticError), zeta, Interval(1))
    raises((ValueError, ArithmeticError), ellipk, Interval(2))
    raises(TypeError, hurwitz_zeta, Interval(2), -1)


if __name__ == "__main__":
    run(globals())
