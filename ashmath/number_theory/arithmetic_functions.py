"""Divisors, totient, Moebius and the other number theory functions."""

from ..core.integers import _gcd, _product
from ..core.arithmetic import _to_int
from ..core.num import Num
from ..core.functions import ln
from ..core.precision import _whole_number
from .primes import factorint, sieve

__all__ = ["gcd", "lcm", "divisors", "divisor_sigma", "totient", "carmichael", "mobius",
           "primeomega", "primenu", "liouville", "radical", "mangoldt", "chebyshev_theta",
           "chebyshev_psi", "partition"]


def _positive(n, what):
    n = _whole_number(n, what)
    if n < 1:
        raise ValueError(f"{what} needs a positive whole number, not {n}")
    return n


def gcd(*numbers):
    """The greatest common divisor: gcd(12, 18) is 6. Takes any number of
    whole numbers (or a list); gcd(0, 0) is 0."""
    if len(numbers) == 1 and isinstance(numbers[0], (list, tuple)):
        numbers = numbers[0]
    g = 0
    for n in numbers:
        g = _gcd(g, _whole_number(n, "gcd"))
    return g


def lcm(*numbers):
    """The least common multiple: lcm(4, 6) is 12. lcm with 0 is 0."""
    if len(numbers) == 1 and isinstance(numbers[0], (list, tuple)):
        numbers = numbers[0]
    result = 1
    for n in numbers:
        n = abs(_whole_number(n, "lcm"))
        if n == 0:
            return 0
        result = result // _gcd(result, n) * n
    return result


def divisors(n):
    """All the positive divisors of n, smallest first."""
    n = abs(_whole_number(n, "divisors"))
    if n == 0:
        raise ValueError("every number divides 0")
    out = [1]
    for p, e in factorint(n).items():
        out = [d * p ** k for d in out for k in range(e + 1)]
    return sorted(out)


def divisor_sigma(n, k=1):
    """sigma_k(n): the sum of the k-th powers of the divisors of n.
    k = 0 counts the divisors, k = 1 adds them up.

        divisor_sigma(12)       # 1 + 2 + 3 + 4 + 6 + 12 = 28
        divisor_sigma(12, 0)    # 6 divisors
        divisor_sigma(12, 2)    # 210
    """
    n = _positive(n, "divisor_sigma")
    if isinstance(k, int) and not isinstance(k, bool) and k >= 0:
        total = 1
        for p, e in factorint(n).items():
            if k == 0:
                total *= e + 1
            else:
                total *= (p ** (k * (e + 1)) - 1) // (p ** k - 1)
        return total
    k = Num(k)
    return sum((Num(d) ** k for d in divisors(n)), Num(0))


def totient(n):
    """Euler's totient phi(n): how many of 1..n share no factor with n."""
    n = _positive(n, "totient")
    result = n
    for p in factorint(n):
        result = result // p * (p - 1)
    return result


def carmichael(n):
    """The Carmichael function lambda(n): the smallest m > 0 with
    a**m = 1 (mod n) for every a sharing no factor with n."""
    n = _positive(n, "carmichael")
    parts = []
    for p, e in factorint(n).items():
        if p == 2 and e >= 3:
            parts.append(2 ** (e - 2))
        else:
            parts.append(p ** (e - 1) * (p - 1))
    return lcm(parts) if parts else 1


def mobius(n):
    """The Mobius function mu(n): 0 if a square divides n, otherwise
    (-1)**(number of prime factors)."""
    n = _positive(n, "mobius")
    f = factorint(n)
    if any(e > 1 for e in f.values()):
        return 0
    return -1 if len(f) % 2 else 1


def primeomega(n):
    """Big omega, Omega(n): the number of prime factors, counted with
    multiplicity (Omega(12) = 3, from 2 * 2 * 3)."""
    return sum(factorint(_positive(n, "primeomega")).values())


def primenu(n):
    """Little omega, omega(n): the number of distinct prime factors
    (omega(12) = 2, from 2 and 3)."""
    return len(factorint(_positive(n, "primenu")))


def liouville(n):
    """The Liouville function lambda(n) = (-1)**Omega(n)."""
    return -1 if primeomega(n) % 2 else 1


def radical(n):
    """rad(n): the product of the distinct primes dividing n (rad(12) = 6)."""
    result = 1
    for p in factorint(_positive(n, "radical")):
        result *= p
    return result


def mangoldt(n):
    """The von Mangoldt function: ln(p) if n is a power of a prime p, else 0."""
    f = factorint(_positive(n, "mangoldt"))
    if len(f) == 1:
        return ln(Num(next(iter(f))))
    return Num(0)


def chebyshev_theta(x):
    """The first Chebyshev function: theta(x), the sum of ln(p) over the
    primes p <= x (worked out as the log of their product)."""
    x = Num(x)
    if not x.is_real():
        raise ValueError("needs a real number")
    if x < 2:
        return Num(0)
    old = Num.precision
    Num.precision = old + 10
    try:
        result = ln(Num(_product(sieve(_to_int(x._re)))))
    finally:
        Num.precision = old
    return result + 0


def chebyshev_psi(x):
    """The second Chebyshev function: psi(x), the sum of the von Mangoldt
    function up to x, which is ln(lcm(1, 2, ..., x))."""
    x = Num(x)
    if not x.is_real():
        raise ValueError("needs a real number")
    if x < 2:
        return Num(0)
    n = _to_int(x._re)
    powers = []
    for p in sieve(n):
        q = p
        while q * p <= n:
            q *= p
        powers.append(q)
    old = Num.precision
    Num.precision = old + 10
    try:
        result = ln(Num(_product(powers)))
    finally:
        Num.precision = old
    return result + 0


_partitions = [1]


def partition(n):
    """The partition function p(n): the number of ways to write n as a sum
    of positive whole numbers, ignoring order (p(4) = 5: 4, 3+1, 2+2,
    2+1+1, 1+1+1+1). Uses Euler's pentagonal number recurrence; fast up to
    n of about 10**5."""
    n = _whole_number(n, "partition")
    if n < 0:
        return 0
    p = _partitions
    while len(p) <= n:
        m = len(p)
        total, k = 0, 1
        while True:
            g1 = k * (3 * k - 1) // 2          # generalized pentagonal numbers
            if g1 > m:
                break
            sign = 1 if k % 2 else -1
            total += sign * p[m - g1]
            g2 = k * (3 * k + 1) // 2
            if g2 <= m:
                total += sign * p[m - g2]
            k += 1
        p.append(total)
    return p[n]
