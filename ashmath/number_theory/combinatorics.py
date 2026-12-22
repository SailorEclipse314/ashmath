"""Counting: factorials, binomials, permutations, Fibonacci and Catalan numbers."""

from ..core.integers import _binomial, _product
from ..core.precision import _whole_number

__all__ = ["factorial", "binomial", "permutations", "fibonacci", "catalan"]


def factorial(n):
    """n! = 1 * 2 * ... * n, exactly: the number of ways to put n things in
    order. factorial(5) = 120 and factorial(0) = 1. For other numbers, use
    gamma(x + 1)."""
    n = _whole_number(n, "factorial")
    if n < 0:
        raise ValueError("factorial needs n >= 0")
    return _product(range(2, n + 1))


def binomial(n, k):
    """The binomial coefficient C(n, k) = n! / (k! (n-k)!), exactly: the
    number of ways to choose k things out of n when their order doesn't
    matter. binomial(5, 2) = 10, and it is 0 when k > n."""
    n = _whole_number(n, "binomial")
    k = _whole_number(k, "binomial")
    if n < 0 or k < 0:
        raise ValueError("binomial needs n, k >= 0")
    if k > n:
        return 0
    return _binomial(n, min(k, n - k))              # C(n, k) = C(n, n - k)


def permutations(n, k=None):
    """n! / (n-k)!, exactly: the number of ways to pick k things out of n
    when their order matters. permutations(5, 2) = 20, and it is 0 when
    k > n. permutations(n) uses all n things, so it is n!."""
    n = _whole_number(n, "permutations")
    k = n if k is None else _whole_number(k, "permutations")
    if n < 0 or k < 0:
        raise ValueError("permutations needs n, k >= 0")
    if k > n:
        return 0
    return _product(range(n - k + 1, n + 1))


def fibonacci(n):
    """The Fibonacci number F_n, exactly: F_0 = 0, F_1 = 1, and each one
    after that is the sum of the two before it. fibonacci(10) = 55."""
    n = _whole_number(n, "fibonacci")
    if n < 0:
        raise ValueError("fibonacci needs n >= 0")
    # Go through the binary digits of n, doubling m each time:
    # F_2m = F_m (2 F_m+1 - F_m) and F_2m+1 = F_m**2 + F_m+1**2
    a, b = 0, 1                                     # F_m and F_m+1, from m = 0
    for digit in bin(n)[2:]:
        a, b = a * (2 * b - a), a * a + b * b
        if digit == "1":
            a, b = b, a + b
    return a


def catalan(n):
    """The Catalan number C_n = C(2n, n) / (n + 1), exactly: the number of
    ways to match up n pairs of brackets. catalan(0), catalan(1), ... are
    1, 1, 2, 5, 14, 42. (Catalan's constant is dirichlet_beta(2).)"""
    n = _whole_number(n, "catalan")
    if n < 0:
        raise ValueError("catalan needs n >= 0")
    return _binomial(2 * n, n) // (n + 1)
