"""q-series: q-Pochhammer symbols, q-binomials, basic hypergeometric series, products and identities.

Run it with: python tests/test_q_series.py
"""

from checks import close, raises, run

from ashmath import (
    I, Num, Polynomial, PowerSeries, QProduct, binomial, dedekind_eta, derivative, divisor_sigma, eisenstein,
    eisenstein_series, eta_quotient, exp, factorial, find_congruences, find_series_relations, gamma, inf, jtheta,
    lambert_series, ln, multinomial, partition, partition_series, pi, power_series, q_binomial, q_factorial, q_gamma,
    q_hyper, q_multinomial, q_number, q_pochhammer, q_series, q_sum, ramanujan_tau, ramanujan_theta)

q = q_series()
HALF = Num("0.5")


def slow_product(a, base, n):
    """(a; q)_n, one factor at a time."""
    out = Num(1) if isinstance(base, Num) else PowerSeries([1], var="q")
    for k in range(n):
        out = out * (1 - a * base**k)
    return out


def test_pochhammer_numbers():
    for a, b in ((Num("0.3"), HALF), (Num(-7), Num("-0.9")), (3 + 2*I, Num("0.4") - I/3), (Num(2), Num(3))):
        for n in (0, 1, 7):
            close(q_pochhammer(a, b, n), slow_product(a, b, n))
            if n:
                close(q_pochhammer(a, b, -n) * slow_product(a * b**-n, b, n), 1)
        if abs(b) < 1:
            close(q_pochhammer(a, b), slow_product(a, b, 1200))
            close(q_pochhammer(a, b, inf), q_pochhammer(a, b))
    x = Num("2.5")                                    # between whole numbers
    close(q_pochhammer(0.3, 0.5, x + 1), q_pochhammer(0.3, 0.5, x) * (1 - Num("0.3") * HALF**x))
    assert q_pochhammer(4, 0.5) == 0 and q_pochhammer(0, 0.5) == 1 and q_pochhammer(0.25, 0) == 0.75
    raises(ValueError, q_pochhammer, 0.5, 1)
    raises(ValueError, q_pochhammer, 0.5, 2, 0.5)
    raises(ZeroDivisionError, q_pochhammer, 0.5, 0.5, -1)
    raises(ArithmeticError, q_pochhammer, 1 - Num(10)**-12, 1 - Num(10)**-12)


def test_near_one():
    """All digits, also where the product is tiny, by the modular transformation of eta."""
    for near in ("0.99", "0.9999"):
        Num.precision = 70
        t = -ln(Num(near)) / (2*pi())
        right = exp(pi()*t/12) * dedekind_eta(I*t)
        Num.precision = 50
        close(q_pochhammer(Num(near), Num(near)) / right, 1, 48)


def test_pochhammer_series():
    assert q_pochhammer(q, q, 3).coefficients(8) == [1, -1, -1, 0, 1, 1, -1, 0]
    for a, b in ((q, q), (-q, q**2), (q**3/2, q), (q**-2/3, q**2), (-q**-3, q), (q, -q), (2*q, -q/3), (PowerSeries([5]), q)):
        for n in (0, 1, 4, 9):
            assert q_pochhammer(a, b, n).agrees(slow_product(a, b, n)), (a, b, n)
        assert q_pochhammer(a, b).agrees(slow_product(a, b, 60), 40), (a, b)
        assert (q_pochhammer(a, b, 6) * q_pochhammer(a*b**6, b, -6)).agrees(1)
    assert q_pochhammer(q**-4, q**2).start is None    # a factor is 0
    assert (1/q_pochhammer(q, q))[2000] == partition(2000)
    assert q_pochhammer(-q, q).agrees(partition_series(distinct=True), 500)
    assert q_pochhammer(1, q).start is None
    close(q_pochhammer(q, q)(Num("0.1")), q_pochhammer(0.1, 0.1))
    raises(ValueError, q_pochhammer, 1 + q, q)
    raises(ValueError, q_pochhammer, q, 1/q)
    raises(ValueError, q_pochhammer, pi(), q)
    raises(TypeError, q_pochhammer, q, 0.5)
    raises(ZeroDivisionError, q_pochhammer, q**2, q, -3)


def test_q_binomial():
    for n in range(9):
        for k in range(-1, n + 2):
            p = q_binomial(n, k)
            assert p(1) == binomial(n, k) == q_binomial(n, k, 1)
            assert q_binomial(n, k, 3) == p(3) and q_binomial(n, k, -1) == p(-1) and q_binomial(n, k, 0) == p(0)
            close(q_binomial(n, k, 0.3), p(Num("0.3")))
            close(q_binomial(n, k, I), p(I))          # 0/0 in the formula
            if 0 < k <= n:
                assert p == q_binomial(n - 1, k - 1) + q_binomial(n - 1, k) * Polynomial([0]*k + [1], "q")
    # coefficient m: partitions of m with at most 3 parts, all at most 4
    count = [sum(partition(m, length=i, max_part=4) for i in range(4)) for m in range(13)]
    assert q_series(lambda q: q_binomial(7, 3, q)).coefficients(13) == count
    assert q_binomial(4, 2, -q**2).agrees(1 - q**2 + 2*q**4 - q**6 + q**8)
    assert isinstance(q_binomial(4, 2, 2), int)
    close(q_binomial(400, 200, 0.5) * q_factorial(200, 0.5)**2, q_factorial(400, 0.5), 44)
    raises(ValueError, q_binomial, -1, 0)


def test_q_factorial():
    for n in range(8):
        assert q_factorial(n)(1) == factorial(n) == q_factorial(n, 1)
        assert q_factorial(n, 2) == q_factorial(n)(2)
        close(q_factorial(n, 0.7), q_gamma(n + 1, 0.7))
        close(q_factorial(n, 1.7), q_gamma(n + 1, 1.7))
        assert q_factorial(n, q).agrees(q_pochhammer(q, q, n) / (1 - q)**n)
    assert q_number(5, 1) == 5 and q_number(3, q/2).coefficients(3) == (1 + q/2 + q**2/4).coefficients(3)
    close(q_number(-2, 0.5), -6)
    assert q_multinomial([2, 1, 3]) == q_binomial(3, 1) * q_binomial(6, 3)
    assert q_multinomial([2, 1, 3], 1) == multinomial(2, 1, 3) and q_multinomial([], 5) == 1
    close(q_multinomial([2, 1, 3], 0.3), q_multinomial([2, 1, 3])(Num("0.3")))


def test_q_gamma():
    x = Num("0.3")
    for b in ("0.2", "0.95", "3"):
        close(q_gamma(x + 1, Num(b)), q_gamma(x, Num(b)) * q_number(x, Num(b)))
    assert q_gamma(x, 1) == gamma(x)
    assert abs(q_gamma(x, 0.9999) - gamma(x)) < 0.001
    raises(ValueError, q_gamma, -2, 0.5)
    raises(ValueError, q_gamma, 1, -0.5)


def test_hyper_numbers():
    a, b, c, z, h = Num("0.3"), Num("0.45"), Num("0.2"), Num("0.6"), HALF
    # Heine's transformation, and his sum
    close(q_hyper([a, b], [c], h, z),
          q_pochhammer(b, h) * q_pochhammer(a*z, h) / (q_pochhammer(c, h) * q_pochhammer(z, h))
          * q_hyper([c/b, z], [a*z], h, b))
    c = Num("0.05")
    close(q_hyper([a, b], [c], h, c/(a*b)),
          q_pochhammer(c/a, h) * q_pochhammer(c/b, h) / (q_pochhammer(c, h) * q_pochhammer(c/(a*b), h)))
    close(q_hyper([], [], h, -7), q_pochhammer(-7, h))          # Euler
    assert q_hyper([], [], h, 2) == 0                           # everything cancels
    close(q_hyper([0], [], h, z), 1 / q_pochhammer(z, h))
    # an end by itself: q-Chu-Vandermonde, also for |q| > 1 and a rounded q**-3
    for h in (HALF, Num("0.3"), Num(3)):
        close(q_hyper([h**-3, b], [c], h, h), q_pochhammer(c/b, h, 3) / q_pochhammer(c, h, 3) * b**3, 43)
    raises(ValueError, q_hyper, [0.1], [], 0.5, 2)
    raises(ValueError, q_hyper, [0.1, 0.2], [], 0.5, 0.5)
    raises(ValueError, q_hyper, [0.1], [], 2, 0.5)
    raises(ZeroDivisionError, q_hyper, [0.1], [4], 0.5, 0.5)


def test_hyper_series():
    def by_terms(a, b, z, base=q):
        w = 1 + len(b) - len(a)

        def term(n):
            out = z**n * ((-1)**n * base**(n*(n - 1)//2))**w / q_pochhammer(base, base, n)
            for x in a:
                out = out * q_pochhammer(x, base, n)
            for x in b:
                out = out / q_pochhammer(x, base, n)
            return out
        return q_sum(term)
    for a, b, z in (([q/2, -q], [q**2], q), ([], [0], q), ([], [-q], q**-2), ([-1, 3], [q**3/5], -q**2/3), ([q**-2/2], [], q**3)):
        assert q_hyper(a, b, q, z).agrees(by_terms(a, b, z), 40), (a, b, z)
    assert q_hyper([-q], [q**4], q**2, q).agrees(by_terms([-q], [q**4], q, q**2), 40)
    for n in (1, 4):                                            # q-Chu-Vandermonde
        for z, right in ((q, q**(2*n)), (q**(3 + n), 1)):
            assert q_hyper([q**-n, q**2], [q**5], q, z).agrees(
                q_pochhammer(q**3, q, n) / q_pochhammer(q**5, q, n) * right, 60)
    s = q_hyper([q**-3, -q], [2*q], q, q**-2)
    close(s(Num("0.1")), q_hyper([1000, -0.1], [0.2], 0.1, 100), 40)
    raises(ValueError, q_hyper, [q], [], q, 1)
    raises(ValueError, q_hyper, [q, q], [], q, q)
    raises(ZeroDivisionError, q_hyper, [q], [1/q], q, q)


def test_q_sum():
    # Rogers and Ramanujan, with more terms than the 300 zeros where a series is taken for 0
    s = q_sum(lambda n: q**(n**2)/q_pochhammer(q, q, n))
    assert s.agrees(partition_series(gap=2), 700)
    assert s.agrees(q_hyper([], [0], q, q), 700)
    assert q_sum(lambda n: q**(n**2), -inf).agrees(ramanujan_theta(q, q), 500)
    assert q_sum(lambda n: q**(n - 3), 0, 3).coefficients(4) == [1, 1, 1, 1]
    assert q_sum(lambda n: q**-n, -inf, 2).agrees(q**-2/(1 - q))
    assert q_sum(lambda n: q, 3, 1).start is None
    # the mock theta function f(q): A000025
    f = q_sum(lambda n: q**(n**2)/q_pochhammer(-q, q, n)**2)
    assert f.coefficients(12) == [1, 1, -2, 3, -3, 3, -5, 7, -6, 6, -10, 12]
    raises(ValueError, q_sum, lambda n: 1/(1 - q))
    raises(TypeError, q_sum, lambda n: "q")


def test_theta():
    for a, b in ((q, q), (-q, -q**2), (q**5/2, q**-2), (-q**-3, 3*q**4)):
        assert ramanujan_theta(a, b).agrees(
            q_pochhammer(-a, a*b) * q_pochhammer(-b, a*b) * q_pochhammer(a*b, a*b), 60)
    for z in (Num("0.7"), 1 + I):
        w = exp(2*I*z)
        close(ramanujan_theta(w*0.3, 0.3/w), jtheta(3, z, 0.3))
    close(ramanujan_theta(-0.98, -0.98) / jtheta(4, 0, 0.98), 1)
    raises(ValueError, ramanujan_theta, 2, 0.5)
    raises(ValueError, ramanujan_theta, q, 1/q)


def test_modular():
    assert eta_quotient({1: 24}).coefficients(60) == [0] + [ramanujan_tau(n) for n in range(1, 60)]
    assert eta_quotient({2: -3, 6: 1, 1: 2}, leading=False).agrees(
        q_pochhammer(q**6, q**6) * q_pochhammer(q, q)**2 / q_pochhammer(q**2, q**2)**3, 300)
    raises(ValueError, eta_quotient, {1: 1})
    raises(ValueError, eta_quotient, {0: 1})
    E4, E6 = eisenstein_series(4), eisenstein_series(6)
    assert E6.coefficients(5) == [1] + [-504 * divisor_sigma(n, 5) for n in range(1, 5)]
    assert (E4**3 - E6**2).agrees(1728 * eta_quotient({1: 24}), 300)
    close(E4(exp(-2*pi())), eisenstein(4, I))
    assert lambert_series([1, 2]).coefficients(5) == [0, 1, 3, 1, 3]


def test_products():
    texts = {
        "1/(q_pochhammer(q**2, q**5)*q_pochhammer(q**3, q**5))": q_sum(lambda n: q**(n*(n + 1))/q_pochhammer(q, q, n)),
        "q_pochhammer(q**2, q**2)/q_pochhammer(q, q)": q_pochhammer(-q, q),
        "-3*q_pochhammer(q, q)/(7*q**2)": -3 * q_pochhammer(q, q) / 7 / q**2,
        "2*q**3": 2*q**3,
        "(1 - q**4)/(1 - q**2)": 1 + q**2}
    for text, s in texts.items():
        P = QProduct(s)
        assert repr(P) == text, (repr(P), text)
        assert (eval(text) - s).start is None and P.series().agrees(s, 300)
    P = QProduct(ramanujan_theta(q, q)**"1/3")
    assert P.period == 4 and P.eta is None and P.series().agrees(ramanujan_theta(q, q)**"1/3")
    planes = q_series(lambda q: 1)                               # MacMahon: plane partitions
    for n in range(1, 40):
        planes = planes / (1 - q**n)**n
    P = QProduct(planes, 30)
    assert P.exponents(39) == [-n for n in range(1, 40)] and P.period is None and "without" in repr(P)
    raises(ValueError, P.series)
    P = QProduct(5 * q**2 * q_pochhammer(q, q))
    assert P.front == 5 and P.start == 2 and P.eta == {1: 1} and P[1000] == 1
    raises(ZeroDivisionError, QProduct, q - q)
    raises(TypeError, QProduct, 5)


def test_relations():
    E = [eisenstein_series(k) for k in (2, 4, 6)]
    f = E[0].derivative() * q                                    # Ramanujan's differential equations
    assert [str(r) for r in find_series_relations(E[:2] + [f], 2, ["P", "Q", "D"])] == ["P**2 - Q - 12*D"]
    assert find_series_relations(E, 3) == []
    a, b = find_series_relations([E[1], E[1]/3, 1 - E[1]])
    values = [E[1], E[1]/3, 1 - E[1]]
    assert all(r(*values).start is None for r in (a, b))
    j = E[1]**3 / eta_quotient({1: 24})                         # negative powers
    assert [str(r) for r in find_series_relations([j, 1/j], 2)] == ["a*b - 1"]
    third = Num(10)**60 + 7                                      # long numbers
    assert str(find_series_relations([third * E[1], E[1]])[0]) == f"a - {int(third)}*b"
    raises(ValueError, find_series_relations, E, 2, ["a"])
    raises(ValueError, find_series_relations, E, 30)
    raises(TypeError, find_series_relations, [1, 2])


def test_congruences():
    assert find_congruences(partition_series(), 25, 1000) == [(5, 4, 5), (7, 5, 7), (11, 6, 11), (25, 24, 25)]
    assert find_congruences(3*q**2/(1 - q**2)) == [(1, 0, 3), (2, 1, 0)]
    raises(ValueError, find_congruences, power_series(exp))


def test_power_series():
    """What was added to PowerSeries for this."""
    assert partition_series().sift(5, 4).coefficients(4) == [5, 30, 135, 490]
    s = q**-3 + 5 + q**4
    assert str(s.sift(3, -2)) == "q**2" and str(s.sift(3)) == "1/q + 5" and str(s.sift(3, 6)) == "1/q**3 + 5/q**2"
    raises(ValueError, s.sift, 0)
    assert str((2*q)**-3) == "1/(8*q**3)" and str(1/PowerSeries([1], 1)) == "1/x"
    assert (q**1000).start == 1000 and (q**1000/(1 - q))[1500] == 1


def test_slopes():
    f = derivative(lambda x: q_pochhammer(x, HALF))
    h = Num(10)**-20
    close(f(0.2), (q_pochhammer(0.2 + h, HALF) - q_pochhammer(0.2 - h, HALF)) / (2*h), 25)


if __name__ == "__main__":
    run(globals())
