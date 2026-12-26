"""Checks derivative() and find_root() on the special functions.

Run: python tests/test_slopes.py
The long numbers are from mpmath. The other answers are exact formulas.
Without the C++ core this takes several minutes, nearly all in test_roots.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ashmath import *

DIGITS = 30
HALF, X = Num("0.5"), Num("1.5")


def close(name, a, b):
    """a must be b to DIGITS significant digits (give or take 1 in the last)."""
    a, b = Num(a), Num(b)
    assert abs(a - b) <= Num(10) ** (1 - DIGITS) * abs(b), f"{name}: {a} is not {b}"


def slope(f, x, n=1):
    return derivative(f, n)(x)


def test_first_derivatives():
    front = 2 / sqrt(pi())
    for f, x, right in [
            (erf, HALF, front * exp(-HALF**2)),
            (erfc, HALF, -front * exp(-HALF**2)),
            (erfi, HALF, front * exp(HALF**2)),
            (erfinv, HALF, exp(erfinv(HALF)**2) / front),
            (dawson, HALF, 1 - 2 * HALF * dawson(HALF)),
            (fresnels, HALF, sin(pi() / 8)),
            (fresnelc, HALF, cos(pi() / 8)),
            (ei, X, exp(X) / X), (e1, X, -exp(-X) / X), (li, X, 1 / ln(X)),
            (si, X, sin(X) / X), (ci, X, cos(X) / X), (shi, X, sinh(X) / X), (chi, X, cosh(X) / X),
            (gamma, X, gamma(X) * digamma(X)), (loggamma, X, digamma(X)),
            (digamma, X, polygamma(1, X)),
            (airyai, X, airyai(X, 1)), (airybi, X, airybi(X, 1)),
            (lambertw, X, lambertw(X) / (X * (1 + lambertw(X)))),
            (ellipk, HALF, (ellipe(HALF) - HALF * ellipk(HALF)) / (2 * HALF * HALF)),
            (ellipe, HALF, (ellipe(HALF) - ellipk(HALF)) / (2 * HALF)),
            (zeta, 0, -ln(2 * pi()) / 2),
            (zeta, 2, "-0.9375482543158437537025740945678649778979"),
            (dirichlet_eta, 3, "0.05970590616019535836342926628792567831693"),
            (siegelz, 30, "-1.473951945488925116861676651886782392964"),
            (lambda x: besselj(0, x), X, -besselj(1, X)),
            (lambda x: bessely(0, x), X, -bessely(1, X)),
            (lambda x: besseli(0, x), X, besseli(1, X)),
            (lambda x: besselk(0, x), X, -besselk(1, X)),
            (lambda x: hyp2f1(1, 2, 3, x), HALF, hyp2f1(2, 3, 4, HALF) * 2 / 3),
            (lambda x: polylog(2, x), HALF, -ln(1 - HALF) / HALF),
            (lambda x: legendre(3, x), HALF, (15 * HALF**2 - 3) / 2),
            (legendre(3), HALF, (15 * HALF**2 - 3) / 2),
            (lambda x: hermite(4, x), HALF, 8 * hermite(3, HALF))]:
        close(f"the derivative of {f} at {x}", slope(f, x), right)


def test_higher_and_mixed():
    assert derivative(lambertw).text == "exp(-lambertw(x))/(1 + lambertw(x))"
    close("zeta''", slope(zeta, Num("2.5"), 2), "0.5819689270420681801408013706771554386437")
    close("erf''''", slope(erf, 1, 4), 8 / (e() * sqrt(pi())))
    assert slope(erf, 0, 2) == 0
    # erf inside another function, and the slope at a complex number
    close("chain rule", slope(lambda x: x * gamma(x**2), X),
          gamma(X**2) * (1 + 2 * X**2 * digamma(X**2)))
    z = 1 + 2 * I
    close("complex", slope(erf, z), 2 / sqrt(pi()) * exp(-z * z))
    # by the order of a Bessel function, also at a whole order
    close("dJ/dn", partial(lambda n, x: besselj(n, x), "n")(1, 2),
          "-0.05618076074181310120179095313035409934998")
    close("dY/dn", partial(lambda n, x: bessely(n, x), "n")(1, 2),
          "-0.65072937327111705797925040843717387525")
    # d/dn of dJ/dx is d/dn of (J(n-1, x) - J(n+1, x)) / 2
    order = partial(lambda n, x: besselj(n, x), "n")
    close("mixed", partial(lambda n, x: besselj(n, x), "n", "x")(X, 2),
          (order(X - 1, 2) - order(X + 1, 2)) / 2)


def test_hard_points():
    # slopes far smaller than the function itself
    close("zeta'(100)", slope(zeta, 100), "-5.467967123079105754606507995858133502581e-31")
    close("erf'(20)", slope(erf, 20), 2 / sqrt(pi()) * exp(-400))
    # right next to a pole
    x = Num(10) ** -20
    close("gamma'", slope(gamma, x), gamma(x) * digamma(x))


def test_roots():
    for f, start, right in [
            (siegelz, 14, "14.13472514173469379045725198356247027078"),
            (siegelz, (20, 22), "21.02203963877155499262847959389690277733"),
            (zeta, HALF + 14 * I, HALF + I * Num("14.13472514173469379045725198356247027078")),
            (zeta, Num("-2.2"), -2),
            (lambda x: besselj(0, x), 2, "2.404825557695772768621631879326454643124"),
            (lambda x: bessely(1, x), 2, "2.197141326031017035149033562698966273053"),
            (airyai, -2, "-2.338107410459767038489197252446735440639"),
            (airybi, -1, "-1.173713222709127924919979962473902104544"),
            (digamma, X, "1.461632144968362341262659542325721328468"),
            (lambda x: gamma(x) - 6, Num("3.8"), 4),
            (erf, Num("0.3"), 0),
            (lambda x: erf(x) - HALF, Num("0.3"), "0.476936276204469873381418353643130559809"),
            (lambda x: (erf(x) - HALF)**2, Num("0.3"), "0.476936276204469873381418353643130559809"),
            (ci, Num("0.6"), "0.6165054856207162337971104041001727475395"),
            (ei, Num("0.4"), "0.3725074107813666344619918665801191335357"),
            (li, Num("1.4"), "1.451369234883381050283968485892027449493"),
            (lambda x: lambertw(x) - 1, 2, e()),
            (lambda x: legendre(3, x), Num("0.7"), sqrt(Num("0.6")))]:
        close(f"the root of {f} from {start}", find_root(f, start), right)


def test_bessel_near_whole_orders():
    # bessely gave an error next to its own zeros, and lost digits next to whole orders
    root = Num("2.19714132603101703514903356269896627305301831513")
    assert abs(bessely(1, root)) < Num(10) ** -40
    close("Y", bessely(1 + Num(10) ** -25, 2), "-0.1070324315409375468883708373504139637992")


if __name__ == "__main__":
    Num.precision = DIGITS
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
