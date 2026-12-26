"""Fractional calculus: the Mittag-Leffler function, integrals and derivatives of any order, and
fractional differential equations.

Run it with: python tests/test_fractional.py
With --python, two tests that would take minutes are left out.
"""

import sys

from checks import close, raises, run

from ashmath import (
    I, Num, Vector, cos, cosh, derivative, erfc, exp, find_root, formula, fractional_derivative,
    fractional_integral, gamma, inf, ln, mittag_leffler, pi, sin, sinh, solve_fde, solve_ode, sqrt)

HALF = Num("0.5")
D, J = fractional_derivative, fractional_integral


# ---- the Mittag-Leffler function ----

def test_special_cases():
    for z in [Num("0.3"), Num(-2), Num(-7), Num(9), Num(-60), Num(-200), Num("1.5+2i"), Num("-30+4i")]:
        close(mittag_leffler(z, 1) / exp(z), 1)
        close(mittag_leffler(z, 1, 2) * z / (exp(z) - 1), 1)
        close(mittag_leffler(z**2, 2) / cosh(z), 1)
        close(mittag_leffler(z**2, 2, 2) * z / sinh(z), 1)
        close(mittag_leffler(-z, HALF) / (exp(z**2) * erfc(z)), 1)
    close(mittag_leffler(-Num(30)**2, 2), cos(30))
    assert mittag_leffler(0, HALF, -1) == 0
    close(mittag_leffler(0, HALF, 3), HALF)


def test_mpmath_values():
    """The power series, summed by mpmath with many digits."""
    for z, a, b, c, right in VALUES:
        close(mittag_leffler(Num(z), Num(a), Num(b), c) / Num(right), 1)


VALUES = [
    ("-3", "0.7", "1", 1,
     "0.13789710966502707183403932319574106521508747683448"),
    ("-40", "0.7", "1", 1,
     "0.0085261702309107430991173135869310859435770393939028"),
    ("5000", "1.5", "0.5", 1,
     "1.1101345310000177415801516326974512683232581931551e+128"),
    ("-5000", "1.5", "0.5", 1,
     "0.000000042314072149743791628852638413823196121355160112408"),
    ("-3", "0.25", "-0.3", 2,
     "-0.017111201733109709615498557591997234596960970048985"),
    ("-3.4", "0.25", "1", 1,
     "0.19792339486793622748591724192058406658934004882636"),
    ("2+3i", "0.9", "1.7", 3,
     "0.60947509272483479148445672995395843247339448254903-39.919159048867235125009114999895831779325670716174i"),
    ("-300+100i", "1.2", "2", 2,
     "-0.0000021644702324937603981645219245188583916160663060409-0.0000016343698642148543745796077354829834133545242899995i"),
    ("0.9", "0.1", "1", 1,
     "9.2121605914378727531296167604561986143726403096169")]


def test_mittag_leffler_rules():
    for z in [Num(-3), Num("0.4+1i"), Num(-900)]:        # the last one uses the other expansion
        for a, b in [(HALF, Num(1)), (Num("1.3"), Num("0.6"))]:
            E = mittag_leffler
            close(E(z, a, b) - z * E(z, a, a + b), 1 / gamma(b))
            close(a * z * E(z, a, a + b, 2) - E(z, a, b - 1) + (b - 1) * E(z, a, b), 0, 40)
    raises(ValueError, mittag_leffler, 1, 0)
    raises(ValueError, mittag_leffler, 1, -1)
    raises(ValueError, mittag_leffler, 1, I)
    raises(ValueError, mittag_leffler, 1, 1, 1, 0)
    raises(ValueError, mittag_leffler, 1, 1, 1, "1.5")


def test_mittag_leffler_in_formulas():
    f = derivative(lambda x: mittag_leffler(-2*x, 0.5, 0.7), 2)
    assert str(f) == "lambda x: 8*mittag_leffler(-2*x, 0.5, 1.7, 3)"
    assert str(formula(lambda t: mittag_leffler(-t, 2, b=1))) == "lambda t: mittag_leffler(-t, 2)"

    def hidden(x):                                       # no formula, so the slope comes from differences
        return mittag_leffler(-2*x, 0.5, 0.7) if x < 100 else 0
    close(derivative(hidden, 2)(1.5), f(1.5), 40)


# ---- integrals and derivatives ----

def test_power_rule():
    for p in ["0", "1", "2.5", "-0.3"]:
        for q in ["0.5", "1.3"]:
            p, q, x = Num(p), Num(q), Num("1.7")
            close(J(lambda x: x**p, q)(x), gamma(p + 1) / gamma(p + q + 1) * x**(p + q))
            close(D(lambda x: x**p, q)(x), gamma(p + 1) / gamma(p - q + 1) * x**(p - q))
    assert str(D(D(lambda x: x**2, 0.5), 0.5)) == "lambda x: 2*x"
    assert str(D(sqrt, 0.5)) == "lambda x: sqrt(pi())/2"
    assert str(D(lambda x: 7, 0.5, kind="caputo")) == "lambda x: 0"
    assert str(D(lambda x: x**3, 2)) == "lambda x: 6*x"
    close(D(lambda x: (x - 1)**2, 0.5, lower=1)(3), 8 * 2 * sqrt(2) / (3 * sqrt(pi())))


def test_formulas_and_numbers():
    """The formulas and the integrals don't use each other."""
    functions = [lambda x: x**2 - 3*x + 2, lambda x: exp(-x), sin, lambda x: cos(2*x + 1), lambda x: x**2.5]
    for kind in ("riemann-liouville", "caputo"):
        for q in ("0.3", "1.5"):
            for f in functions:
                check(D(f, q, kind=kind), 2)
    for f in functions:
        check(J(f, "0.7"), 2)
    for f in functions[:4]:
        check(D(f, "0.7", lower="0.5"), 2)
    for f in [lambda x: ln(x)**2, lambda x: x**2]:
        check(D(f, "0.6", kind="hadamard"), 2)
        check(J(f, "0.6", kind="hadamard"), 2)
    check(D(lambda x: exp(2*x), 0.5, lower=-inf), 1)


def check(f, x):
    right = f(x)
    assert f.tree is not None
    f.tree = None
    close(f(x) / right, 1, 13)


def test_whole_line():
    assert str(D(sin, 0.5, lower=-inf)) == "lambda x: sin(x + pi()/4)"
    for x in [Num(-1), Num(2)]:
        close(D(D(lambda x: cos(3*x), "0.4", lower=-inf), "0.6", lower=-inf)(x), -3 * sin(3 * x))
        close(D(lambda x: sin(-2*x), "1", lower=-inf)(x), -2 * cos(2 * x))
        close(D(lambda x: sin(-2*x), HALF, lower=-inf)(x), -sqrt(2) * sin(2 * x + pi() / 4))


def test_together():
    """Orders add up, and a derivative undoes an integral."""
    def f(x):
        return 1 / (1 + x**2)
    close(D(J(f, 0.5), 1)(1), D(f, 0.5)(1), 12)
    assert "because it has no formula itself" in str(derivative(J(f, 0.5)))
    close(J(f, 1)(1), pi() / 4, 14)
    close(D(f, -0.5)(1), J(f, 0.5)(1), 14)
    close(D(f, 0)(1), HALF)
    # Caputo's differs from Riemann and Liouville's by the starting values
    close(D(f, 0.5)(2) - D(f, 0.5, kind="caputo")(2), 1 / sqrt(2 * pi()), 13)
    assert str(D(ln, 1, kind="hadamard")) == "lambda x: 1"


def test_wrong_use():
    raises(TypeError, D, 3, 0.5)
    raises(TypeError, D, lambda x, y: x, 0.5)
    raises(ValueError, D, sin, I)
    raises(ValueError, D, sin, 0.5, 0, "other")
    raises(ValueError, D, sin, 0.5, inf)
    raises(ValueError, D, sin, 0.5, 0, "hadamard")
    raises(ValueError, J, sin, 0.5, 0, "caputo")
    raises(ValueError, J(sin, 0.5), -1)
    raises(ValueError, lambda: J(lambda x: 1/(1 + x**2), 0.5).text)


# ---- differential equations ----

def test_linear():
    for q, k, start in [("0.5", -2, [1]), ("1.6", -1, [1, 0]), ("0.6", I, [1])]:
        sol = solve_fde(lambda t, y: k*y, q, 0, start)
        for t in ["0.001", "1", "6"]:
            close(sol(t), mittag_leffler(k * Num(t)**Num(q), q), 14)
        assert sol.formula is not None
    sol = solve_fde(lambda t, y: t - y, 0.5, 1, 1)       # it starts at 1
    close(sol.formula(3), sol(3), 13)
    assert str(solve_fde(lambda t, y: 3, 0.5, 0, 1).formula) == "lambda t: 6*sqrt(t)/sqrt(pi()) + 1"


def test_chosen_solutions():
    """Equations made so that the solution is known."""
    a, b, g = Num("2.5"), Num("0.3"), gamma
    sol = solve_fde(lambda t, y: g(a + 1)/g(3)*t**2 + t**5 - y**2, 0.5, 0, 0)
    close(sol(2) / Num(2)**a, 1, 14)
    sol = solve_fde(lambda t, y: g(3)/g(3 - b)*t**(2 - b) + t**2 - y, b, 0, 0)
    close(sol(1), 1, 14)
    sol = solve_fde(lambda t, y, d: 1 + t - d - y, 2, 0, [1, 1], also=1.5)
    close(sol(5), 6, 13)
    assert sol(0) == 1


def test_whole_orders():
    """There solve_ode must give the same."""
    right = solve_ode(lambda t, y: sin(t) - y**2, 0, 1)
    close(solve_fde(lambda t, y: sin(t) - y**2, 1, 0, 1)(2), right(2), 14)
    right = solve_ode(lambda t, y, d: -sin(y) - d/5, 0, [1, 0])
    close(solve_fde(lambda t, y, d: -sin(y) - d/5, 2, 0, [1, 0], also=1)(3), right(3), 14)
    x, y = solve_fde(lambda t, x, y: Vector(-y, x), 1, 0, [1, 0])(2)
    close([x, y], [cos(2), sin(2)], 14)


def test_fits_the_equation():
    """Integrating the equation gives the solution back."""
    if "--python" in sys.argv:
        return
    sol = solve_fde(lambda t, x, y: Vector(-y, x*(1 - y)), ["0.9", "0.8"], 0, [1, 0])
    x, y = sol(2)
    close(x, 1 - J(lambda t: sol(t)[1], "0.9", precision=8)(2), 7)


def test_not_a_formula():
    def f(t, y):
        return -y if t >= 0 else y
    sol = solve_fde(f, "0.7", 0, 1)
    close(sol(2), mittag_leffler(-Num(2)**Num("0.7"), "0.7"), 14)
    assert sol.formula is None


def test_using_a_solution():
    sol = solve_fde(lambda t, y: -y, "1.6", 0, [1, 0])

    def f(t):
        return mittag_leffler(-t**Num("1.6"), "1.6")
    close(derivative(sol)(2), derivative(f)(2), 15)
    if "--python" in sys.argv:
        return
    close(find_root(sol, (1, 3), precision=10), find_root(f, (1, 3)), 9)


def test_blows_up():
    sol = solve_fde(lambda t, y: y**2, 0.5, 0, 1)
    assert sol("0.1") > 1
    raises(ArithmeticError, sol, 1)


def test_wrong_equations():
    def f(t, y):
        return -y
    raises(TypeError, solve_fde, 3, 0.5, 0, 1)
    raises(ValueError, solve_fde, f, -1, 0, 1)
    raises(ValueError, solve_fde, f, 1.5, 0, 1)
    raises(ValueError, solve_fde, f, 0.5, 0, [1, 2])
    raises(ValueError, solve_fde, f, 0.5, 0, 1, 0.7)
    raises(ValueError, solve_fde, f, [0.5, 0.6], 0, [1])
    raises(ValueError, solve_fde(f, 0.5, 0, 1), -1)


if __name__ == "__main__":
    run(globals())
