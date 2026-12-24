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
    """The greatest common divisor, and how to make it out of the two numbers.

    Parameters
    ----------
    a, b : int or RingElement
        Whole numbers, or elements of a ring with division with remainder, such as polynomials
        over a field.

    Returns
    -------
    (g, s, t)
        g is the greatest common divisor, and g = s a + t b.

    See Also
    --------
    gcd : Only the divisor.

    Notes
    -----
    This is the extended Euclidean algorithm.

    Examples
    --------
    >>> xgcd(240, 46)
    (2, -9, 47)
    >>> -9 * 240 + 47 * 46
    2
    """
    if hasattr(a, "ring") or hasattr(b, "ring"):
        return (a if hasattr(a, "ring") else b.ring(a)).xgcd(b)
    return _xgcd(_whole_number(a, "xgcd"), _whole_number(b, "xgcd"))


def chinese_remainder(remainders, moduli):
    """Find a number from its remainders.

    Parameters
    ----------
    remainders : list of int
        The remainders.
    moduli : list of int
        What you divide by to get each of them. They may share factors.

    Returns
    -------
    (int, int)
        (x, n): the numbers with these remainders are x, x + n, x - n, ... x is from 0 to n - 1.

    Raises
    ------
    ValueError
        If no number has these remainders, the lists differ in length, or a modulus is 0.

    See Also
    --------
    xgcd : How it is worked out.

    Examples
    --------
    Which numbers leave 2 when divided by 3, 3 when divided by 5, and 2 when divided by 7?

    >>> chinese_remainder([2, 3, 2], [3, 5, 7])
    (23, 105)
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
    """The order of a number modulo n.

    Parameters
    ----------
    a : int
        The number.
    n : int
        The modulus, 1 or more.

    Returns
    -------
    int
        The smallest k above 0 for which ``a**k`` leaves remainder 1 when divided by n.

    Raises
    ------
    ValueError
        If a and n share a factor, so that there is none, or n is below 1.

    See Also
    --------
    totient : Always a multiple of the order.
    primitive_root : A number with the largest order.

    Examples
    --------
    >>> multiplicative_order(2, 7)
    3
    >>> [2**k % 7 for k in range(1, 4)]
    [2, 4, 1]
    """
    a, n = _whole_number(a, "multiplicative_order"), _modulus(n, "multiplicative_order")
    if gcd(a, n) != 1:
        raise ValueError(f"no power of {a} is 1 modulo {n}")
    return _order_from(lambda k: pow(a, k, n) == 1 % n, carmichael(n))


def primitive_root(n):
    """The smallest primitive root modulo n.

    Parameters
    ----------
    n : int
        The modulus, 1 or more.

    Returns
    -------
    int
        A number g whose powers are all the numbers modulo n that share no factor with n.

    Raises
    ------
    ValueError
        If there is none, or n is below 1.

    See Also
    --------
    discrete_log : Which power of g a number is.
    multiplicative_order : The order of a number.

    Notes
    -----
    There is one if n is 1, 2, 4, ``p**k`` or ``2*p**k`` for an odd prime p.

    Examples
    --------
    >>> primitive_root(7)
    3
    >>> [3**k % 7 for k in range(6)]
    [1, 3, 2, 6, 4, 5]
    """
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
    """The discrete logarithm: which power of g is h modulo n.

    Parameters
    ----------
    h : int
        The number to reach.
    g : int
        The base.
    n : int
        The modulus, 1 or more.

    Returns
    -------
    int
        The smallest k of 0 or more for which ``g**k`` and h have the same remainder.

    Raises
    ------
    ValueError
        If no power of g is h, or n is below 1.

    See Also
    --------
    primitive_root : A base for which there is always an answer.

    Notes
    -----
    It is quick when the order of g has no prime factor above about 10**12. Without that it is a
    hard problem, which some codes are based on.

    Examples
    --------
    >>> discrete_log(13, 3, 17)
    4
    >>> 3**4 % 17
    13
    """
    h, g = _whole_number(h, "discrete_log"), _whole_number(g, "discrete_log")
    n = _modulus(n, "discrete_log")
    order = multiplicative_order(g, n)
    k = _log(g % n, h % n, order, 1 % n, lambda a, b: a * b % n, lambda a, e: pow(a, e, n))
    if k is None:
        raise ValueError(f"no power of {g} is {h} modulo {n}")
    return k


def jacobi_symbol(a, n):
    """The Jacobi symbol: Legendre symbols multiplied together.

    Parameters
    ----------
    a : int
        The number.
    n : int
        An odd number above 0.

    Returns
    -------
    int
        The product of legendre_symbol(a, p) for the prime factors p of n, with repeats.

    Raises
    ------
    ValueError
        If n is even, or isn't above 0.

    See Also
    --------
    legendre_symbol : For a prime.

    Notes
    -----
    If it is -1, a isn't a square modulo n. If it is 1 and n isn't a prime, a may still not be one.

    Examples
    --------
    >>> jacobi_symbol(5, 21)
    1
    """
    a, n = _whole_number(a, "jacobi_symbol"), _whole_number(n, "jacobi_symbol")
    if n < 1 or n % 2 == 0:
        raise ValueError("jacobi_symbol needs an odd n > 0")
    return _jacobi(a, n)


def legendre_symbol(a, p):
    """The Legendre symbol: whether a is a square modulo a prime.

    Parameters
    ----------
    a : int
        The number.
    p : int
        An odd prime.

    Returns
    -------
    int
        1 if a is a square modulo p, -1 if it isn't, and 0 if p divides a.

    Raises
    ------
    ValueError
        If p isn't an odd prime.

    See Also
    --------
    jacobi_symbol : For any odd number.
    sqrt_mod : The square root.

    Examples
    --------
    >>> legendre_symbol(2, 7)
    1
    >>> legendre_symbol(3, 7)
    -1
    """
    if not isprime(p) or p == 2:
        raise ValueError("legendre_symbol needs an odd prime")
    return jacobi_symbol(a, p)


def sqrt_mod(a, p):
    """A square root modulo a prime.

    Parameters
    ----------
    a : int
        The number.
    p : int
        A prime.

    Returns
    -------
    int
        The smaller of the two x for which ``x**2`` and a have the same remainder.

    Raises
    ------
    ValueError
        If a isn't a square modulo p, or p isn't a prime.

    See Also
    --------
    legendre_symbol : Whether there is one.

    Notes
    -----
    It uses the method of Tonelli and Shanks.

    Examples
    --------
    >>> sqrt_mod(2, 7)
    3
    >>> 3**2 % 7
    2
    """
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
