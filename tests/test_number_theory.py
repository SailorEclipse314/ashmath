"""Checks primes, arithmetic functions and number sequences.

Run: python tests/test_number_theory.py [names of tests] [--python]
"""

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


if __name__ == "__main__":
    run(globals())
