"""Checks primes, arithmetic functions and number sequences.

Run: python tests/test_number_theory.py [names of tests] [--python]
"""

import itertools
from random import Random

from checks import close, raises, run

from ashmath import *


def by_trial(n):
    """The prime factors of n, repeated, found the slow and simple way."""
    found, p = [], 2
    while n > 1:
        while n % p == 0:
            found.append(p)
            n //= p
        p += 1
    return found


# primes.py

def test_primes():
    primes = [n for n in range(2, 500) if by_trial(n) == [n]]
    assert sieve(499) == primes and [n for n in range(500) if isprime(n)] == primes
    assert primepi(499) == len(primes) and primepi(1) == 0
    for p, q in zip(primes, primes[1:]):
        assert nextprime(p) == q and prevprime(q) == p
        assert nextprime(q - 1) == q and prevprime(p + 1) == p
    assert nextprime(10**20) == 10**20 + 39 and prevprime(10**20) == 10**20 - 11
    assert isprime(2**89 - 1) and not isprime(2**83 - 1)
    assert factorint(2**67 - 1) == {193707721: 1, 761838257287: 1}
    assert factorint(-12) == {-1: 1, 2: 2, 3: 1} and factorint(1) == {}
    raises(ValueError, prevprime, 2)


def test_nthprime():
    assert [nthprime(n) for n in range(1, 2000)] == sieve(nthprime(1999))
    for n in (10**5, 10**5 + 1, 123456, 10**6):
        p = nthprime(n)
        assert isprime(p) and primepi(p) == n
    raises(ValueError, nthprime, 0)


# arithmetic_functions.py

def test_against_definitions():
    for n in range(1, 300):
        factors, ours = by_trial(n), [d for d in range(1, n + 1) if n % d == 0]
        distinct = set(factors)
        coprime = [a for a in range(1, n + 1) if gcd(a, n) == 1]
        assert divisors(n) == ours
        assert [divisor_sigma(n, k) for k in (0, 1, 3)] == [sum(d**k for d in ours) for k in (0, 1, 3)]
        assert totient(n) == len(coprime)
        assert primeomega(n) == len(factors) and primenu(n) == len(distinct)
        assert liouville(n) == (-1) ** len(factors)
        assert mobius(n) == (0 if len(distinct) < len(factors) else (-1) ** len(factors))
        product = 1
        for p in distinct:
            product *= p
        assert radical(n) == product
        if len(distinct) == 1:
            close(mangoldt(n), ln(factors[0]))
        else:
            assert mangoldt(n) == 0
        if n < 80:
            m = next(m for m in range(1, n + 1) if all(pow(a, m, n) == 1 % n for a in coprime))
            assert carmichael(n) == m


def test_gcd_and_lcm():
    assert gcd(12, 18) == 6 and gcd([12, 18, 27]) == 3 and gcd(0, 0) == 0 and gcd(-4, 6) == 2
    assert lcm(4, 6) == 12 and lcm(2, 3, 5, 7) == 210 and lcm(4, 0) == 0


def test_chebyshev_functions():
    close(chebyshev_theta(10), ln(2 * 3 * 5 * 7))
    close(chebyshev_psi(10), ln(2520))                   # lcm(1, ..., 10)
    close(chebyshev_psi(100), sum((mangoldt(n) for n in range(1, 101)), Num(0)))
    assert chebyshev_theta(1) == chebyshev_psi(1) == 0


def test_partitions():
    assert [partition(n) for n in range(11)] == [1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42]
    assert partition(100) == 190569292 and partition(1000) == 24061467864032622473692149727991
    assert partition(-1) == 0


# sequences.py

def test_bernoulli_and_euler():
    assert [bernfrac(n) for n in (0, 1, 2, 4, 6, 12, 13)] == [
        (1, 1), (-1, 2), (1, 6), (-1, 30), (1, 42), (-691, 2730), (0, 1)]
    close(bernoulli(12), Num(-691) / 2730)
    assert [eulernum(n) for n in (0, 1, 2, 4, 6, 8, 10)] == [1, 0, -1, 5, -61, 1385, -50521]
    raises(ValueError, eulernum, -2)
    assert str(bernpoly(3)) == "(2*x**3 - 3*x**2 + x)/2" and str(eulerpoly(2)) == "x**2 - x"
    x = Num("0.3")
    for n in range(1, 12):                               # what defines them
        close(bernpoly(n, x + 1) - bernpoly(n, x), n * x ** (n - 1))
        close(eulerpoly(n, x + 1) + eulerpoly(n, x), 2 * x**n)
        close(bernpoly(n)(x), bernpoly(n, x))


def test_stirling_numbers():
    assert [stirling1(5, k) for k in range(7)] == [0, 24, -50, 35, -10, 1, 0]
    assert [stirling2(5, k) for k in range(7)] == [0, 1, 15, 25, 10, 1, 0]
    assert stirling1(0, 0) == stirling2(0, 0) == 1
    for n in range(12):                                  # they undo each other
        for m in range(12):
            assert sum(stirling1(n, k) * stirling2(k, m) for k in range(12)) == (n == m)


def test_ramanujan_tau():
    assert [ramanujan_tau(n) for n in range(1, 8)] == [1, -24, 252, -1472, 4830, -6048, -16744]
    assert ramanujan_tau(7 * 11) == ramanujan_tau(7) * ramanujan_tau(11)
    assert ramanujan_tau(100) == 37534859200
    for n in range(1, 60):
        assert (ramanujan_tau(n) - divisor_sigma(n, 11)) % 691 == 0


# combinatorics.py

def test_ways_to_count():
    """Against lists of all the ways."""
    for n in range(7):
        orders = list(itertools.permutations(range(n)))
        assert derangements(n) == sum(all(k != x for k, x in enumerate(order)) for order in orders)
        assert bell(n) == sum(stirling2(n, k) for k in range(n + 1))
    assert bell(20) == 51724158235372 and derangements(20) == 895014631192902121
    assert multinomial(1, 4, 4, 2) == 34650 and multinomial([2, 3]) == binomial(5, 2) and multinomial() == 1
    assert multinomial(2, 2, 1) == len(set(itertools.permutations("aabbc")))
    assert [double_factorial(n) for n in range(-1, 9)] == [1, 1, 1, 2, 3, 8, 15, 48, 105, 384]
    for f in (derangements, bell, lucas, lambda n: multinomial(3, n), lambda n: double_factorial(n - 1)):
        raises(ValueError, f, -1)
        raises(ValueError, f, Num("2.5"))


def test_lucas_and_harmonic():
    assert [lucas(n) for n in range(8)] == [2, 1, 3, 4, 7, 11, 18, 29]
    assert all(fibonacci(2 * n) == fibonacci(n) * lucas(n) for n in range(100))
    assert harmonic(4, exact=True) == (25, 12) and harmonic(0) == 0 and harmonic(0, exact=True) == (0, 1)
    close(harmonic(1001) - harmonic(1000), Num(1) / 1001)       # two different ways
    close(harmonic(0.5), 2 - 2 * ln(2))
    close(derivative(harmonic)(0), pi() ** 2 / 6)
    raises(ValueError, harmonic, -2)


def test_binomial_and_factorial_of_any_number():
    for n in range(-6, 7):                               # Pascal's rule, for whole numbers and others
        for k in range(-3, 8):
            assert binomial(n, k) == binomial(n - 1, k) + binomial(n - 1, k - 1)
    x = Num("0.2")
    for n in (-3, Num("0.5"), Num("-1.7"), Num(1, 2)):         # the series of (1 + x)**n
        close(sum(binomial(n, k) * x**k for k in range(90)), (1 + x) ** n)
    n, k = Num("4.3"), Num("1.6")
    close(binomial(n, k), binomial(n - 1, k) + binomial(n - 1, k - 1))
    close(binomial(n, 1001), binomial(n, 1000) * (n - 1000) / 1001 + 0, 60)
    assert binomial(Num("0.5"), Num("1.5")) == 0
    raises(ValueError, binomial, -1, Num("0.5"))
    assert str(derivative(lambda x: binomial(x, 2))) == "lambda x: x - Num(1)/2"
    assert binomial(Interval(1, 3), 2).lower <= 0 and 3 in binomial(Interval(1, 3), 2)
    close(factorial(Num("3.5")), Num("3.5") * factorial(Num("2.5")))
    close(derivative(factorial)(0), -euler_gamma())
    raises(ValueError, factorial, -3)


# roots_and_fractions.py

def test_integer_root():
    for k in range(1, 6):
        for n in list(range(100)) + [10**60 - 1, 10**60, 10**60 + 1, 2**64, 7**100]:
            r = integer_root(n, k)
            assert r**k <= n < (r + 1) ** k
            if k % 2:
                r = integer_root(-n, k)
                assert r**k <= -n < (r + 1) ** k
    assert integer_root(17) == 4 and integer_root(5, 1000) == 1
    raises(ValueError, integer_root, -4)
    raises(ValueError, integer_root, 4, 0)


def test_continued_fractions():
    assert continued_fraction(pi(), 5) == [3, 7, 15, 1, 292]
    assert convergents([3, 7, 15, 1]) == [(3, 1), (22, 7), (333, 106), (355, 113)]
    for p in range(-20, 21):
        for q in range(1, 15):
            for terms in (continued_fraction((p, q)), continued_fraction(Num(p) / q)):
                top, bottom = convergents(terms)[-1]
                assert top * q == p * bottom and all(a > 0 for a in terms[1:])
    assert continued_fraction((3, -2)) == [-2, 2] == continued_fraction(-1.5)
    terms = continued_fraction(sqrt(2))                  # it stops while they are still right
    assert len(terms) > 50 and terms == [1] + [2] * (len(terms) - 1)
    raises(ValueError, continued_fraction, sqrt(2), 200)
    terms = continued_fraction(e())
    assert len(terms) > 30 and terms[:8] == [2, 1, 2, 1, 1, 4, 1, 1]
    assert all(a == (2 * (k + 1) // 3 if k % 3 == 2 else 1) for k, a in enumerate(terms) if k)
    x = Num(10) ** -30 / 7
    assert continued_fraction(x) == [0, 7 * 10**30]
    raises(ValueError, continued_fraction, I)
    raises(ZeroDivisionError, continued_fraction, (1, 0))


# sequences.py

def test_gregory():
    assert [gregory(n, exact=True) for n in range(8)] == [
        (1, 1), (1, 2), (-1, 12), (1, 24), (-19, 720), (3, 160), (-863, 60480), (275, 24192)]
    for x in (Num("0.1"), Num("-0.05")):
        close(sum(gregory(n) * x**n for n in range(60)), x / ln(1 + x), 40)
    close(sum(abs(gregory(n)) / n for n in range(1, 400)), euler_gamma(), 3)
    raises(ValueError, gregory, -1)


def test_roots_of_unity():
    assert roots_of_unity(1) == [1] and roots_of_unity(2) == [1, -1] and roots_of_unity(4) == [1, I, -1, -I]
    for n in range(1, 40):
        roots, some = roots_of_unity(n), roots_of_unity(n, primitive=True)
        assert len(roots) == n and len(some) == totient(n)
        for k, z in enumerate(roots):
            close(z, exp(2 * pi() * I * k / n))
            close(z**n, 1)
            assert (z in some) == (gcd(k, n) == 1)
        close(sum(some), mobius(n))
    raises(ValueError, roots_of_unity, 0)



# bases.py

def test_whole_bases():
    chance = Random(2)
    for b, digits in [(2, None), (10, None), (36, None), (60, None), (-2, None), (-10, None),
                      (-60, None), (3, {"T": -1, "0": 0, "1": 1}), (3, {"-": -1, "0": 0, "+": 1}),
                      (5, range(-2, 3)), (10, range(-3, 7)), (-3, range(-1, 2)), (3, "abc")]:
        B = Base(b, digits)
        for n in range(-130, 130):
            assert B.read(B.write(n)) == n
        for _ in range(60):
            x = QQ(chance.randrange(-5000, 5000), chance.randrange(1, 60))
            assert B.read(B.write(x)) == x, (B, x)
            assert abs(QQ(B.read(B.write(x, places=4))) - x) * 2 <= QQ(1, b**4), (B, x)
    for n in range(200):
        assert Base(2).write(n) == format(n, "b") and Base(16).write(-n) == format(-n, "x")
    assert Base(7).read(Base(7).write(3**5000)) == 3**5000
    assert Base(3, range(-1, 2)).write(-5) == "-1:1:1" and Base(-2).digits(-3) == [1, 1, 0, 1]
    assert Base(16).read("-FF.8") == QQ(-511, 2) and Base(10).write(Num("0.1")) == "0.1"


def test_digits_with_gaps():
    B = Base(26, dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", range(1, 27))))
    assert [B.write(n) for n in (1, 26, 27, 702, 703)] == ["A", "Z", "AA", "ZZ", "AAA"]
    raises(ValueError, B.write, 0)
    raises(ValueError, B.write, QQ(1, 2))
    B = Base(3, [0, 1, -7])
    assert all(B.read(B.write(n)) == n for n in range(-60, 60))
    raises(ValueError, Base(3, [0, 1, 5]).write, 2)            # it would go in circles


def test_unusual_bases():
    for b in (-1 + I, -2 - I):
        B = Base(b)
        numbers = [x + y * I for x in range(-6, 7) for y in range(-6, 7)]
        assert all(B.read(B.write(z)) == z for z in numbers)
        assert len({B.write(z) for z in numbers}) == len(numbers)
    raises(ValueError, Base(1 + I).write, -1)
    G = Base(golden_ratio())
    assert [G.write(n) for n in range(6)] == ["0", "1", "10.01", "100.01", "101.01", "1000.1001"]
    close(G.read(G.write(7)), 7)
    close(G.read(G.write(pi(), places=100)), pi(), 20)
    raises(ValueError, G.write, pi())
    raises(ValueError, G.write, pi(), places=400)
    F, clock = Base(lambda place: place + 2), Base([24, 60, 60])
    for n in range(-750, 750):
        assert F.read(F.write(n)) == n and clock.read(clock.write(997 * n)) == 997 * n
    assert F.from_digits([5, 4, 3, 2, 1]) == factorial(6) - 1
    raises(ValueError, clock.read, "1:61")


def test_pi_in_bases():
    # The hexadecimal digits of pi, as published with the Blowfish cipher
    assert Base(16).write(pi(), places=16) == "3.243f6a8885a308d3"
    assert Base(10).write(pi(), places=6) == "3.141593"
    raises(ValueError, Base(16).write, pi())
    raises(ValueError, Base(16).write, pi(), places=60)


def test_bad_bases():
    for bad in [(1,), (0,), (-1,), (2 * I,), (Num("0.5"),), (3, "01"), (3, [0, 1, 3]), (2, "00"),
                (2, "0-"), ([24, 1],), ([],), ([2], "01")]:
        raises(ValueError, Base, *bad)
    for text in ("", "-", "12", "1-0", "1.0.1", "0.()", "0.(1", "0.1)"):
        raises(ValueError, Base(2).read, text)


if __name__ == "__main__":
    run(globals())
