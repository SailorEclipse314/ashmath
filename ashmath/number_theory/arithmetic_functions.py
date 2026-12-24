"""Divisors, totient, Moebius and the other number theory functions."""

from ..core.integers import _gcd, _product
from ..core.arithmetic import _to_int
from ..core.num import Num
from ..core.functions import ln
from ..core.precision import _whole_number
from .primes import factorint, sieve

__all__ = ["gcd", "lcm", "divisors", "divisor_sigma", "totient", "carmichael", "mobius",
           "primeomega", "primenu", "liouville", "radical", "mangoldt", "chebyshev_theta",
           "chebyshev_psi"]


def _positive(n, what):
    n = _whole_number(n, what)
    if n < 1:
        raise ValueError(f"{what} needs a positive whole number, not {n}")
    return n


def gcd(*numbers):
    """The greatest common divisor of whole numbers.

    Parameters
    ----------
    *numbers : int
        The numbers, one by one or in a list.

    Returns
    -------
    int
        The largest number that divides all of them. It is 0 if they are all 0.

    Raises
    ------
    ValueError
        If one isn't a whole number.

    See Also
    --------
    lcm : The least common multiple.

    Examples
    --------
    >>> gcd(12, 18)
    6
    >>> gcd([60, 90, 105])
    15
    """
    if len(numbers) == 1 and isinstance(numbers[0], (list, tuple)):
        numbers = numbers[0]
    g = 0
    for n in numbers:
        g = _gcd(g, _whole_number(n, "gcd"))
    return g


def lcm(*numbers):
    """The least common multiple of whole numbers.

    Parameters
    ----------
    *numbers : int
        The numbers, one by one or in a list.

    Returns
    -------
    int
        The smallest positive number that all of them divide. It is 0 if one of them is 0.

    Raises
    ------
    ValueError
        If one isn't a whole number.

    See Also
    --------
    gcd : The greatest common divisor.

    Examples
    --------
    >>> lcm(4, 6)
    12
    >>> lcm(1, 2, 3, 4, 5, 6)
    60
    """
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
    """All the positive divisors of a whole number.

    Parameters
    ----------
    n : int
        The number. Its sign makes no difference.

    Returns
    -------
    list of int
        The divisors, from small to large.

    Raises
    ------
    ValueError
        If n is 0 or isn't a whole number.

    See Also
    --------
    divisor_sigma : How many there are, or their sum.
    factorint : The prime factorization.

    Examples
    --------
    >>> divisors(28)
    [1, 2, 4, 7, 14, 28]
    """
    n = abs(_whole_number(n, "divisors"))
    if n == 0:
        raise ValueError("every number divides 0")
    out = [1]
    for p, e in factorint(n).items():
        out = [d * p ** k for d in out for k in range(e + 1)]
    return sorted(out)


def divisor_sigma(n, k=1):
    """The sum of the k-th powers of the divisors of n.

    Parameters
    ----------
    n : int
        A positive whole number.
    k : number, optional
        The power. 0 counts the divisors and 1 adds them up. It can be any number, also complex.

    Returns
    -------
    int or Num
        The sum. It is an int if k is a whole number of 0 or more.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    divisors : The list.
    eisenstein : Series with these numbers as coefficients.

    Examples
    --------
    >>> divisor_sigma(12)
    28
    >>> divisor_sigma(12, 0)
    6
    >>> divisor_sigma(12, 2)
    210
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
    """Euler's totient function phi(n).

    Parameters
    ----------
    n : int
        A positive whole number.

    Returns
    -------
    int
        How many of the numbers 1, 2, ..., n share no factor with n.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    carmichael : The smallest power that always gives 1.

    Notes
    -----
    If a shares no factor with n, then ``a**phi(n)`` leaves remainder 1 when divided by n.

    Examples
    --------
    >>> totient(12)
    4
    >>> pow(5, totient(12), 12)
    1
    """
    n = _positive(n, "totient")
    result = n
    for p in factorint(n):
        result = result // p * (p - 1)
    return result


def carmichael(n):
    """The Carmichael function lambda(n).

    Parameters
    ----------
    n : int
        A positive whole number.

    Returns
    -------
    int
        The smallest m above 0 for which ``a**m`` leaves remainder 1 when divided by n, for
        every a that shares no factor with n.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    totient : Always a multiple of it.

    Examples
    --------
    >>> carmichael(8)
    2
    >>> totient(8)
    4
    """
    n = _positive(n, "carmichael")
    parts = []
    for p, e in factorint(n).items():
        if p == 2 and e >= 3:
            parts.append(2 ** (e - 2))
        else:
            parts.append(p ** (e - 1) * (p - 1))
    return lcm(parts) if parts else 1


def mobius(n):
    """The Mobius function mu(n).

    Parameters
    ----------
    n : int
        A positive whole number.

    Returns
    -------
    int
        0 if a square above 1 divides n. Otherwise 1 if n has an even number of prime factors
        and -1 if it has an odd number.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    liouville : Also counts primes that divide n more than once.

    Examples
    --------
    >>> [mobius(n) for n in range(1, 11)]
    [1, -1, -1, 0, -1, 1, -1, 0, 0, 1]
    """
    n = _positive(n, "mobius")
    f = factorint(n)
    if any(e > 1 for e in f.values()):
        return 0
    return -1 if len(f) % 2 else 1


def primeomega(n):
    """Omega(n): how many prime factors n has, counting repeats.

    Parameters
    ----------
    n : int
        A positive whole number.

    Returns
    -------
    int
        The number of prime factors.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    primenu : Without repeats.

    Examples
    --------
    >>> primeomega(12)
    3
    """
    return sum(factorint(_positive(n, "primeomega")).values())


def primenu(n):
    """omega(n): how many different primes divide n.

    Parameters
    ----------
    n : int
        A positive whole number.

    Returns
    -------
    int
        The number of different primes.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    primeomega : With repeats.

    Examples
    --------
    >>> primenu(12)
    2
    """
    return len(factorint(_positive(n, "primenu")))


def liouville(n):
    """The Liouville function lambda(n).

    Parameters
    ----------
    n : int
        A positive whole number.

    Returns
    -------
    int
        1 if n has an even number of prime factors, counting repeats, and -1 if it has an odd
        number.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    primeomega : The number of prime factors.
    mobius : Is 0 if a prime repeats.

    Examples
    --------
    >>> [liouville(n) for n in range(1, 11)]
    [1, -1, -1, 1, -1, 1, -1, -1, 1, 1]
    """
    return -1 if primeomega(n) % 2 else 1


def radical(n):
    """The product of the different primes that divide n.

    Parameters
    ----------
    n : int
        A positive whole number.

    Returns
    -------
    int
        The product, which is 1 for n = 1.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    factorint : The primes themselves.

    Examples
    --------
    >>> radical(12)
    6
    """
    result = 1
    for p in factorint(_positive(n, "radical")):
        result *= p
    return result


def mangoldt(n):
    """The von Mangoldt function Lambda(n).

    Parameters
    ----------
    n : int
        A positive whole number.

    Returns
    -------
    Num
        ln(p) if n is a power of a prime p, and 0 otherwise.

    Raises
    ------
    ValueError
        If n isn't a positive whole number.

    See Also
    --------
    chebyshev_psi : The sum of these.

    Examples
    --------
    >>> mangoldt(8)
    Num('0.69314718055994530941723212145817656807550013436026')
    >>> mangoldt(6)
    Num('0')
    """
    f = factorint(_positive(n, "mangoldt"))
    if len(f) == 1:
        return ln(Num(next(iter(f))))
    return Num(0)


def chebyshev_theta(x):
    """The first Chebyshev function theta(x).

    Parameters
    ----------
    x : number
        A real number.

    Returns
    -------
    Num
        The sum of ln(p) for all primes p up to x.

    Raises
    ------
    ValueError
        If x isn't real.

    See Also
    --------
    chebyshev_psi : Counts powers of primes too.
    siegeltheta : Another function that is called theta.

    Notes
    -----
    theta(x) / x goes to 1 as x grows. That is the prime number theorem.

    Examples
    --------
    >>> chebyshev_theta(10)
    Num('5.3471075307174686805185894350500696418856767760334')
    >>> ln(2 * 3 * 5 * 7)
    Num('5.3471075307174686805185894350500696418856767760334')
    """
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
    """The second Chebyshev function psi(x).

    Parameters
    ----------
    x : number
        A real number.

    Returns
    -------
    Num
        The sum of mangoldt(n) for n up to x.

    Raises
    ------
    ValueError
        If x isn't real.

    See Also
    --------
    chebyshev_theta : Only counts the primes.
    digamma : Another function that is called psi.

    Notes
    -----
    It is also the logarithm of the least common multiple of 1, 2, ..., x.

    Examples
    --------
    >>> chebyshev_psi(10)
    Num('7.8320141805054689907482989148889484826841676025766')
    >>> ln(lcm(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
    Num('7.8320141805054689907482989148889484826841676025766')
    """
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
