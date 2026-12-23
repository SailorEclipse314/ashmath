"""Continued fractions that repeat, best approximations, Pell's equation and functions.

Run it with: python tests/test_continued_fractions.py
"""

from fractions import Fraction

from checks import close, raises, run

from ashmath import (
    I, Num, PowerSeries, QQ, atan, best_approximation, best_approximations, continued_fraction, cot, e,
    e1, exp, factorial, from_continued_fraction, generalized_continued_fraction, golden_ratio,
    integer_root, ln, pade, pell, periodic_continued_fraction, pi, sin, sqrt, tan)


def is_square(n):
    return integer_root(n) ** 2 == n


def test_repeating():
    assert periodic_continued_fraction(7) == ([2], [1, 1, 1, 4])
    assert periodic_continued_fraction(5, 1, 2) == ([], [1])
    for d in range(2, 30):
        if is_square(d):
            continue
        for p in range(-5, 6):
            for q in (-6, -3, -1, 1, 2, 5):
                start, repeat = periodic_continued_fraction(d, p, q)
                x = (p + sqrt(d)) / q
                assert continued_fraction(x, 20) == (start + 20 * repeat)[:20]
                close(from_continued_fraction(start, repeat), x)
                exact = from_continued_fraction(start, repeat, exact=True)
                close((exact[1] + sqrt(exact[0])) / exact[2], x)
                assert periodic_continued_fraction(*exact) == (start, repeat)
    raises(ValueError, periodic_continued_fraction, 9)
    raises(ZeroDivisionError, periodic_continued_fraction, 2, 1, 0)


def test_back_from_terms():
    assert from_continued_fraction([3, 7, 15, 1], exact=True) == (355, 113)
    close(from_continued_fraction([3, 7, 15, 1]), Num(355) / 113)
    assert from_continued_fraction([0], [3, 1], exact=True) == (21, -3, 6)
    assert from_continued_fraction([2], [1, 1, 1, 4], exact=True) == (7, 0, 1)
    close(from_continued_fraction([], [1]), golden_ratio())
    close(from_continued_fraction([-10**60], [2]) + 10**60 + 1, sqrt(2), 0)
    raises(ValueError, from_continued_fraction, [])
    raises(ValueError, from_continued_fraction, [1, 0, 2])
    raises(ValueError, from_continued_fraction, [1], [2, -1])


def test_best_approximations():
    assert best_approximation(pi(), 100) == (311, 99) and best_approximation(pi(), 1000) == (355, 113)
    assert best_approximations(pi(), 60) == [(3, 1), (13, 4), (16, 5), (19, 6), (22, 7), (179, 57)]
    for q in (1, 7, 12, 23):                            # against trying every fraction
        for p in range(-25, 50):
            x, records, best = Fraction(p, q), [], None
            for b in range(1, 26):
                off, a = min((abs(Fraction(a, b) - x), a) for a in (p * b // q, p * b // q + 1))
                if best is None or off < best:
                    best = off
                    records.append((a, b))
                a, c = best_approximation((p, q), b)
                assert abs(Fraction(a, c) - x) == best and c <= b
            assert best_approximations((p, q), 25) == records
    assert best_approximation(Num(1) / 3, 10**60) == (1, 3)
    raises(ValueError, best_approximation, pi(), 10**40)        # needs more than 50 digits
    raises(ValueError, best_approximation, pi(), 0)
    raises(ValueError, best_approximation, I, 10)
    raises(ValueError, best_approximations, Num(10) ** -20, 10**20)


def test_pell():
    assert pell(61) == (1766319049, 226153980) and pell(7, -3) == (2, 1) and pell(3, -1) is None
    assert pell(2, count=3) == [(3, 2), (17, 12), (99, 70)] and pell(3, -1, count=3) == []
    for d in range(2, 40):                              # against trying every y up to 200
        if is_square(d):
            continue
        found = {}
        for y in range(1, 200):
            middle = d * y * y
            for x in range(max(1, integer_root(max(middle - 80, 0))), integer_root(middle + 80) + 1):
                found.setdefault(x * x - middle, []).append((x, y))
        for n in range(-80, 81):
            if n:
                assert [s for s in pell(d, n, count=10) if s[1] < 200] == found.get(n, [])[:10], (d, n)
    x, y = pell(10**8 + 7)
    assert x * x - (10**8 + 7) * y * y == 1
    raises(ValueError, pell, 4)
    raises(ValueError, pell, -2)
    raises(ValueError, pell, 2, 0)


def test_functions():
    def shows(f, text):
        assert repr(continued_fraction(f)) == text, repr(continued_fraction(f))
    shows(tan, "x/(1 - x**2/(3 - x**2/(5 - x**2/(7 - x**2/(9 + ...)))))")
    shows(exp, "1 + x/(1 - x/(2 + x/(3 - x/(2 + x/(5 + ...)))))")
    shows(atan, "x/(1 + x**2/(3 + 4*x**2/(5 + 9*x**2/(7 + 16*x**2/(9 + ...)))))")
    shows(lambda t: 1 / (2 + t), "1/2 - t/(4 + 2*t)")
    shows(lambda x: (1 + x) / (1 - 3*x + x**2), "1 + 4*x/(1 - 11*x/(4 + 5*x/(11 - 4*x)))")
    shows(lambda x: 0*x + 3, "3")
    shows(lambda x: -x, "-x")
    F = continued_fraction(tan)
    assert F.terms(3) == [(1, 1, 1), (-1, 2, 3), (-1, 2, 5)] and F.start == QQ(0)
    assert repr(F.convergent(3)) == "lambda x: (x**3 - 15*x)/(6*x**2 - 15)"
    assert repr(continued_fraction(lambda x: Num(1)/2 + x/3).convergent(1)) == "lambda x: (2*x + 3)/6"
    F = continued_fraction(exp)
    for n in range(5):
        assert repr(F.convergent(2 * n)) == repr(pade(exp, n, n))
    raises(ValueError, continued_fraction, cot)
    raises(TypeError, continued_fraction, tan, 5)


def test_values_of_functions():
    for x in (0, 1, Num("-2.5"), Num(1, 2)):
        close(continued_fraction(tan)(x), tan(x))
        close(continued_fraction(exp)(x), exp(x))
        close(continued_fraction(sin)(x), sin(x))
    logs = continued_fraction(lambda x: ln(1 + x))
    close(logs(5), ln(6))                               # the power series has no value there
    raises(ArithmeticError, logs, -3)
    # 1 - x + 2*x**2 - 6*x**3 + ... has none anywhere
    euler = continued_fraction(PowerSeries(lambda k: (-1) ** k * int(factorial(k))))
    close(euler(Num("0.1")), 10 * exp(10) * e1(10))


def test_generalized():
    close(generalized_continued_fraction(1, 2), 1 + sqrt(2))
    close(4 / generalized_continued_fraction(lambda k: k**2, lambda k: 2*k + 1), pi())
    close(generalized_continued_fraction(lambda k: k, lambda k: k), 1 / (e() - 1))
    close(generalized_continued_fraction(lambda k: 3 - k, 1), 2)       # it ends: 1 + 2/(1 + 1/1)
    raises(ArithmeticError, generalized_continued_fraction, -1, 1)
    raises(ArithmeticError, generalized_continued_fraction,
           lambda k: (2*k - 1)**2, lambda k: 2 if k else 1)                     # 4/pi, far too slowly


if __name__ == "__main__":
    run(globals())
