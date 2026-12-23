"""Counting: factorials, binomials, permutations, and numbers such as Fibonacci's and Bell's."""

from ..core.arithmetic import _top
from ..core.integers import _binomial, _gcd, _product
from ..core.num import Num
from ..core.interval import Interval
from ..core.dual import _Dual
from ..core.expressions import Expr
from ..core.precision import _special, _whole_number
from ..core.taylor import _Taylor

__all__ = ["factorial", "double_factorial", "binomial", "multinomial", "permutations",
           "derangements", "fibonacci", "lucas", "catalan", "bell", "harmonic"]


def _is_whole(n):
    return isinstance(n, (int, float, Num)) and Num(n).is_integer()


def _from_0(n, what):
    n = _whole_number(n, what)
    if n < 0:
        raise ValueError(f"{what} needs n >= 0")
    return n


def factorial(n):
    """n! = 1 * 2 * ... * n, exactly: the number of ways to put n things in
    order. factorial(5) = 120 and factorial(0) = 1. For any other number it
    is gamma(n + 1), so factorial(0.5) = sqrt(pi)/2. For negative whole
    numbers that is infinite, which raises a ValueError."""
    if not _is_whole(n):
        from ..special.gamma_family import gamma
        return gamma((Num(n) if isinstance(n, (float, str)) else n) + 1)
    n = _whole_number(n, "factorial")
    if n < 0:
        raise ValueError("factorial is infinite at negative whole numbers")
    return _product(range(2, n + 1))


def double_factorial(n):
    """n!! = n * (n-2) * (n-4) * ..., down to 1 or 2, exactly.
    double_factorial(7) = 7 * 5 * 3 * 1 = 105. For n = 0 and -1 it is 1."""
    n = _whole_number(n, "double_factorial")
    if n < -1:
        raise ValueError("double_factorial needs n >= -1")
    return _product(range(2 - n % 2, n + 1, 2))


def binomial(n, k):
    """The binomial coefficient C(n, k) = n! / (k! (n-k)!), exactly: the
    number of ways to choose k things out of n when their order doesn't
    matter. binomial(5, 2) = 10, and it is 0 when k > n.

    n can be any number. Then it is n (n-1) ... (n-k+1) / k!, the coefficient
    of x**k in (1 + x)**n:

        binomial(-2, 3)           # -4
        binomial(Num("0.5"), 2)   # -0.125

    For a negative whole number k it is 0. For other k it uses gamma.
    """
    if _is_whole(k):
        k = _whole_number(k, "binomial")
        if k < 0:
            return 0
        if _is_whole(n):
            n = _whole_number(n, "binomial")
            if n < 0:
                return (-1) ** k * binomial(k - n - 1, k)
            return _binomial(n, min(k, n - k)) if k <= n else 0      # C(n, k) = C(n, n - k)
        if isinstance(n, (Expr, _Dual, Interval, _Taylor)):
            return _falling_over_factorial(n, k)
    return _binomial_of_any(n, k)


def _falling_over_factorial(n, k):
    top = 1
    for j in range(k):
        top = top * (n - j)
    return Num(top) / factorial(k) if isinstance(top, int) else top / factorial(k)


def _binomial_of_any(n, k):
    from ..special.gamma_family import gamma
    n, k = Num(n), Num(k)
    if k.is_integer() and k <= 1000:
        return _falling_over_factorial(n, int(k))
    if n.is_integer() and n < 0:
        raise ValueError("this binomial is infinite: n is a negative whole number, and k isn't whole")
    rest = n - k
    if rest.is_integer() and rest < 0:
        return Num(0)
    return gamma(n + 1) / (gamma(k + 1) * gamma(rest + 1))


_binomial_of_any.__name__ = "binomial"            # for its error messages
_binomial_of_any = _special(_binomial_of_any)


def multinomial(*counts):
    """(a + b + c + ...)! / (a! b! c! ...), exactly: the number of ways to put
    things in order when a of them are the same, b others are the same, and so
    on. multinomial(1, 4, 4, 2) = 34650 is for the letters of MISSISSIPPI.
    Takes numbers or a list."""
    if len(counts) == 1 and isinstance(counts[0], (list, tuple)):
        counts = counts[0]
    total, out = 0, 1
    for n in counts:
        n = _from_0(n, "multinomial")
        total += n
        out *= _binomial(total, min(n, total - n))
    return out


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


def derangements(n):
    """The number of ways to put n things in order with none in its own
    place, exactly. derangements(4) = 9. Also written !n."""
    n = _from_0(n, "derangements")
    out = 1
    for k in range(1, n + 1):
        out = out * k + (-1) ** k
    return out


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


def lucas(n):
    """The Lucas number L_n, exactly: like Fibonacci's, each is the sum of the
    two before it, but they start with L_0 = 2, L_1 = 1. lucas(10) = 123."""
    n = _from_0(n, "lucas")
    return 2 * fibonacci(n + 1) - fibonacci(n)


def catalan(n):
    """The Catalan number C_n = C(2n, n) / (n + 1), exactly: the number of
    ways to match up n pairs of brackets. catalan(0), catalan(1), ... are
    1, 1, 2, 5, 14, 42. (Catalan's constant is dirichlet_beta(2).)"""
    n = _whole_number(n, "catalan")
    if n < 0:
        raise ValueError("catalan needs n >= 0")
    return _binomial(2 * n, n) // (n + 1)


def bell(n):
    """The Bell number B_n, exactly: the number of ways to split n things into
    groups. bell(0), bell(1), ... are 1, 1, 2, 5, 15, 52."""
    n = _from_0(n, "bell")
    row = [1]                                       # the Bell triangle
    for _ in range(n):
        new = [row[-1]]                             # each row starts with the last one's end
        for x in row:
            new.append(new[-1] + x)
        row = new
    return row[0]


def harmonic(n, exact=False):
    """The harmonic number H_n = 1 + 1/2 + 1/3 + ... + 1/n.

        harmonic(4)                # 2.08333...
        harmonic(4, exact=True)    # (25, 12), which means 25/12
        harmonic(Num("0.5"))       # 2 - 2 ln(2): digamma(n + 1) + euler_gamma()
    """
    if exact or _is_whole(n) and 0 <= n <= 1000:
        n = _from_0(n, "harmonic")
        p, q = _harmonic_sum(1, n + 1)
        g = _gcd(p, q)
        return (p // g, q // g) if exact else Num(p) / q
    if _is_whole(n) and n < 0:
        raise ValueError("harmonic is infinite at negative whole numbers")
    from ..special.gamma_family import digamma, euler_gamma
    if isinstance(n, (float, str)):
        n = Num(n)
    if not isinstance(n, (int, Num)):               # in a formula, a derivative or a proof
        return digamma(n + 1) + euler_gamma()
    old = Num.precision
    Num.precision = old + 10 + max(0, -_top(Num(abs(n))._re) if n else 0)
    try:
        result = digamma(n + 1) + euler_gamma()
    finally:
        Num.precision = old
    return result + 0


def _harmonic_sum(a, b):
    """1/a + ... + 1/(b-1) as (top, bottom)."""
    if b - a < 2:
        return (1, a) if b > a else (0, 1)
    middle = (a + b) // 2
    (p, q), (r, s) = _harmonic_sum(a, middle), _harmonic_sum(middle, b)
    return p * s + r * q, q * s
