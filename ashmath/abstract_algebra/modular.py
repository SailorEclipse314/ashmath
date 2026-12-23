"""Whole numbers modulo n: remainders, orders, roots and logarithms."""

from ..core.integers import _isqrt
from ..core.precision import _whole_number
from ..number_theory.arithmetic_functions import carmichael, gcd
from ..number_theory.primes import _jacobi, factorint, isprime

__all__ = ["xgcd", "chinese_remainder", "multiplicative_order", "primitive_root",
           "discrete_log", "legendre_symbol", "jacobi_symbol", "sqrt_mod"]


def _xgcd(a, b):
    s, t, u, v = 1, 0, 0, 1
    while b:
        q = a // b
        a, b = b, a - q * b
        s, t = t, s - q * t
        u, v = v, u - q * v
    return (a, s, u) if a >= 0 else (-a, -s, -u)


def _inverse_mod(a, n):
    g, s, _ = _xgcd(a % n, n)
    if g != 1:
        raise ZeroDivisionError(f"{a} has no inverse modulo {n}")
    return s % n


def xgcd(a, b):
    """(g, s, t) with g = gcd(a, b) = s*a + t*b, for whole numbers or elements
    of a Euclidean ring, such as polynomials over a field.

        xgcd(240, 46)      # (2, -9, 47)
    """
    if hasattr(a, "ring") or hasattr(b, "ring"):
        return (a if hasattr(a, "ring") else b.ring(a)).xgcd(b)
    return _xgcd(_whole_number(a, "xgcd"), _whole_number(b, "xgcd"))


def chinese_remainder(remainders, moduli):
    """(x, n): the numbers with these remainders are x, x + n, x - n, ...
    The moduli may share factors; if no number fits, it raises a ValueError.

        chinese_remainder([2, 3, 2], [3, 5, 7])      # (23, 105)
    """
    if len(remainders) != len(moduli):
        raise ValueError("give as many remainders as moduli")
    x, n = 0, 1
    for r, m in zip(remainders, moduli):
        r, m = _whole_number(r, "chinese_remainder"), abs(_whole_number(m, "chinese_remainder"))
        if m == 0:
            raise ValueError("a modulus can't be 0")
        g, s, _ = _xgcd(n, m)
        if (r - x) % g:
            raise ValueError("no number has these remainders")
        x += n * ((r - x) // g * s % (m // g))
        n = n // g * m
        x %= n
    return x, n


def _order_from(is_one, multiple):
    """The smallest n with is_one(n), when multiple is known to be one."""
    for p, e in factorint(multiple).items():
        for _ in range(e):
            if not is_one(multiple // p):
                break
            multiple //= p
    return multiple


def _modulus(n, what):
    n = _whole_number(n, what)
    if n < 1:
        raise ValueError(f"{what} needs a modulus from 1 up, not {n}")
    return n


def multiplicative_order(a, n):
    """The smallest k > 0 with a**k = 1 modulo n: multiplicative_order(2, 7) is 3."""
    a, n = _whole_number(a, "multiplicative_order"), _modulus(n, "multiplicative_order")
    if gcd(a, n) != 1:
        raise ValueError(f"no power of {a} is 1 modulo {n}")
    return _order_from(lambda k: pow(a, k, n) == 1 % n, carmichael(n))


def primitive_root(n):
    """The smallest g whose powers are all the numbers modulo n that have an
    inverse. There is one if n is 1, 2, 4, p**k or 2*p**k for an odd prime p."""
    n = _modulus(n, "primitive_root")
    if n <= 4:
        return n - 1 if n > 1 else 0
    odd = n // 2 if n % 2 == 0 else n
    if odd % 2 == 0 or len(factorint(odd)) != 1:
        raise ValueError(f"there is no primitive root modulo {n}")
    p, = factorint(odd)
    size = odd // p * (p - 1)
    primes = list(factorint(size))
    g = 2
    while gcd(g, n) != 1 or any(pow(g, size // q, n) == 1 for q in primes):
        g += 1
    return g


def _log(g, h, order, one, times, power):
    """k with g**k = h, or None, where g has this order (Pohlig-Hellman, with
    baby steps and giant steps for each prime)."""
    remainders, moduli = [], []
    for p, e in factorint(order).items():
        small = power(g, order // p)                     # of order p
        m = _isqrt(p - 1) + 1
        steps, x = {}, one
        for i in range(m):
            steps.setdefault(x, i)
            x = times(x, small)
        giant = power(small, p - m % p)
        k, whole = 0, p ** e
        for i in range(e):
            rest = times(h, power(g, (order - k) % order))
            y = power(rest, order // p ** (i + 1))
            for j in range(m + 1):
                if y in steps:
                    k += (j * m + steps[y]) % p * p ** i
                    break
                y = times(y, giant)
            else:
                return None
        remainders.append(k % whole)
        moduli.append(whole)
    k = chinese_remainder(remainders, moduli)[0] if moduli else 0
    return k if power(g, k) == h else None


def discrete_log(h, g, n):
    """The smallest k >= 0 with g**k = h modulo n. It is quick when the order
    of g has no prime factor above about 10**12.

        discrete_log(13, 3, 17)      # 4
    """
    h, g = _whole_number(h, "discrete_log"), _whole_number(g, "discrete_log")
    n = _modulus(n, "discrete_log")
    order = multiplicative_order(g, n)
    k = _log(g % n, h % n, order, 1 % n, lambda a, b: a * b % n, lambda a, e: pow(a, e, n))
    if k is None:
        raise ValueError(f"no power of {g} is {h} modulo {n}")
    return k


def jacobi_symbol(a, n):
    """The Jacobi symbol (a/n) for odd n > 0: the product of the Legendre
    symbols of the prime factors of n."""
    a, n = _whole_number(a, "jacobi_symbol"), _whole_number(n, "jacobi_symbol")
    if n < 1 or n % 2 == 0:
        raise ValueError("jacobi_symbol needs an odd n > 0")
    return _jacobi(a, n)


def legendre_symbol(a, p):
    """The Legendre symbol (a/p) for an odd prime p: 1 if a is a square modulo
    p, -1 if not, and 0 if p divides a."""
    if not isprime(p) or p == 2:
        raise ValueError("legendre_symbol needs an odd prime")
    return jacobi_symbol(a, p)


def sqrt_mod(a, p):
    """The smaller x with x**2 = a modulo a prime p (Tonelli-Shanks)."""
    a, p = _whole_number(a, "sqrt_mod"), _whole_number(p, "sqrt_mod")
    if not isprime(p):
        raise ValueError("sqrt_mod needs a prime")
    a %= p
    if p == 2 or a == 0:
        return a
    if _jacobi(a, p) != 1:
        raise ValueError(f"{a} is not a square modulo {p}")
    odd, twos = p - 1, 0
    while odd % 2 == 0:
        odd, twos = odd // 2, twos + 1
    z = 2
    while _jacobi(z, p) != -1:
        z += 1
    c, x, t = pow(z, odd, p), pow(a, (odd + 1) // 2, p), pow(a, odd, p)
    while t != 1:
        i, s = 0, t
        while s != 1:
            s, i = s * s % p, i + 1
        b = pow(c, 1 << (twos - i - 1), p)
        x, c, twos = x * b % p, b * b % p, i
        t = t * c % p
    return min(x, p - x)
