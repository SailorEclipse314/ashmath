"""Checks sums of divergent series, and methods as matrices: python tests/test_summability_theory.py

Against the zeta function, integrals, and the known relations between the methods."""

from checks import close, method_examples, raises, run
from ashmath import *


def signs(n):
    return -1 if int(n) % 2 else 1


def test_powers_with_signs():
    """1 - 2**p + 3**p - ... is (1 - 2**(p + 1))*zeta(-p)."""
    for p in (0, 1, 2, 3, 5, Num("0.5"), Num("1.5"), Num("-0.5")):
        right = (1 - Num(2)**(p + 1)) * zeta(-Num(p))
        f = lambda n: signs(n - 1) * Num(n)**p
        close([abel_sum(f, 1), cesaro_sum(f, 1), euler_sum(f, 1), borel_sum(f, 1)], [right] * 4, 13)
    close(abel_sum(lambda n: signs(n - 1) * n, 1, precision=30), Num("0.25"), 29)


def test_waves():
    for a in ("0.5", 1, 2, 3):                         # the sum of cos(a*n) is 1/2, and that of sin(a*n) is cot(a/2)/2
        a = Num(a)
        close(abel_sum(lambda n: cos(a * n)), Num("0.5"), 13)
        close(abel_sum(lambda n: sin(a * n)), cos(a / 2) / sin(a / 2) / 2, 13)
    close(abel_sum(lambda n: [1, 0, -1, 0][int(n) % 4]), Num("0.5"), 13)
    close(abel_sum(lambda n: [1, -1, 0][int(n) % 3]), Num(1) / 3, 13)


def test_ordinary_sums_stay():
    for f, right in ((lambda n: 1/(n + 1)**2, pi()**2 / 6), (lambda n: signs(n) / (n + 1), ln(2)), (lambda n: Num("0.5")**n, 2),
                     (lambda n: 1/(n + 1)**Num("1.5"), zeta(Num("1.5"))), (lambda n: 0, 0), (lambda n: 1 if n == 3 else 0, 1)):
        close([abel_sum(f), cesaro_sum(f)], [right] * 2, 13)
    close(abel_sum(lambda n: signs(n) + 1/(n + 1)**2), pi()**2 / 6 + Num("0.5"), 13)
    close(borel_sum(lambda n: Num("0.6")**n), Num("2.5"), 13)


def test_no_sum():
    for f in (lambda n: 1, lambda n: n, lambda n: n**8, lambda n: 1/(n + 1), lambda n: 1/sqrt(n + 1), lambda n: signs(n) + 1, lambda n: Num(-2)**n, factorial):
        raises(ArithmeticError, abel_sum, f)
        raises(ArithmeticError, cesaro_sum, f)
    raises(ArithmeticError, euler_sum, lambda n: Num(-5)**n)
    close(euler_sum(lambda n: Num(-5)**n, q=4), Num(1) / 6, 14)
    for f in (lambda n: 2**n, factorial, lambda n: 1, lambda n: 1/(n + 1), lambda n: signs(n) * factorial(n) + 1):
        raises(ArithmeticError, borel_sum, f)
    raises(ValueError, euler_sum, signs, 0, 0)
    raises(ValueError, borel_sum, signs, 0, 7)
    raises(ValueError, cesaro_sum, signs, 0, -1)
    raises(TypeError, abel_sum, 3)


def test_cesaro_order():
    for p, least in ((0, 1), (1, 2), (2, 3), (Num("0.5"), 1), (Num("1.5"), 2)):
        f = lambda n: signs(n) * Num(n + 1)**p
        cesaro_sum(f, order=least)
        raises(ArithmeticError, cesaro_sum, f, 0, least - 1)
        assert summability(f).order == least
        # the averages themselves
        means = SummationMethod.cesaro(least + 1).series_means(f, 400)
        assert abs(means[-1] - cesaro_sum(f)) < Num("0.05")


def test_borel():
    f = lambda n: signs(n) * factorial(n)
    right = integral(0, inf, lambda t: exp(-t) / (1 + t), precision=30)
    close(borel_sum(f, precision=30), right, 29)
    close(borel_sum(lambda n: signs(n) * factorial(2 * n), order=2), integral(0, inf, lambda t: exp(-t) / (1 + t**2)), 13)
    raises(ArithmeticError, borel_sum, lambda n: signs(n) * factorial(2 * n))
    close(borel_sum(lambda n: signs(n) * gamma(n + Num("0.5"))), integral(0, inf, lambda t: 2 * exp(-t * t) / (1 + t * t)), 13)
    for x in ("0.2", "0.5", 2):                        # the sum of n!*(-x)**n is exp(1/x)*E1(1/x)/x
        x = Num(x)
        close(borel_sum(lambda n: signs(n) * factorial(n) * x**int(n)), integral(0, inf, lambda t: exp(-t) / (1 + x * t)), 13)
    above, below = borel_sum(factorial, side=1), borel_sum(factorial, side=-1)
    close(above, conjugate(below), 13)
    close(above - below, 2 * pi() * I / exp(1), 13)
    close(borel_sum(lambda n: (2 * I)**int(n)), 1 / (1 - 2 * I), 13)


def test_ramanujan():
    for p in (0, 1, 2, 3, 5, Num("0.5")):
        close(ramanujan_sum(lambda n: n**p), zeta(-Num(p)), 14)
    close(ramanujan_sum(ln), ln(2 * pi()) / 2, 14)
    close(ramanujan_sum(lambda n: 1/n, a=1), Num("0.57721566490153286"), 14)
    close(ramanujan_sum(lambda n: n, precision=30), Num(-1) / 12, 29)
    raises(ArithmeticError, ramanujan_sum, lambda n: 1/n)


def test_methods():
    M = SummationMethod
    regular = [M.cesaro(1), M.cesaro(2), M.cesaro("0.5"), M.holder(2), M.euler(1), M.euler(0), M.riesz(lambda k: 1/(k + Num(1))), M.norlund(lambda k: 1/(k + Num(1))),
               M.hausdorff(lambda n: 1/(n + 1)), M.cesaro(1) @ M.euler(1)]
    for m in regular:
        assert m.is_regular(), (m, m.why_not_regular())
        means = m.means([1 + Num("0.5")**k for k in range(60)])
        assert abs(means[-1] - 1) < Num("0.7")
    for m in (M.cesaro("-0.5"), M.riesz(lambda k: Num("0.5")**k), M.norlund(lambda k: Num(2)**k), M(lambda n, k: 1 if k == 0 else 0)):
        assert not m.is_regular(), m
    # the same matrices in different ways
    for a, b in ((M.holder(2), M.cesaro(1) @ M.cesaro(1)), (M.holder(2), M.hausdorff(lambda n: 1/(n + 1)**2)), (M.euler(2), M.hausdorff(lambda n: Num(3)**-n)),
                 (M.cesaro(1), M.riesz(lambda k: 1)), (M.cesaro(3), M.norlund(lambda k: binomial(k + 2, 2))), (M.cesaro(3), M.hausdorff(lambda n: Num(1)/binomial(int(n) + 3, 3)))):
        close(a.matrix(12), b.matrix(12), 40)
    close(M.cesaro(1).matrix(9) @ M.euler(1).matrix(9), M.euler(1).matrix(9) @ M.cesaro(1).matrix(9), 40)
    assert M.cesaro(2).includes(M.cesaro(1)) and not M.cesaro(1).includes(M.cesaro(2))
    assert M.cesaro(2).includes(M.holder(2)) and M.holder(2).includes(M.cesaro(2))          # Knopp and Schnee
    assert not M.euler(1).includes(M.cesaro(1)) and not M.cesaro(1).includes(M.euler(1))
    assert M.riesz(lambda k: 1/(k + Num(1))).includes(M.cesaro(1))
    raises(ValueError, M.cesaro, -1)
    raises(ZeroDivisionError, M.riesz(lambda k: k).means, [1, 2])


def test_reports():
    s = summability(lambda n: signs(n) * factorial(n))
    assert not s.converges and s.order is None and list(s.methods) == ["Borel"] and set(s.problems) == {"ordinary", "Cesaro", "Abel", "Euler"}
    assert summability(lambda n: 1/(n + 1)**2).converges
    assert summability(lambda n: 1/(n + 1)).value is None


def test_method_examples():
    method_examples(SummationMethod, Summability)


if __name__ == "__main__":
    run(globals())
