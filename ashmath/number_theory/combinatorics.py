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
    """The factorial n! = 1 * 2 * ... * n.

    Parameters
    ----------
    n : number or LargeNumber
        Usually a whole number of 0 or more, but any other number works too.

    Returns
    -------
    int, Num or LargeNumber
        n!, exactly if n is a whole number. For other numbers it is gamma(n + 1). For a whole number above a
        million it is a LargeNumber, and for a LargeNumber too if it has more than 100,000 digits.

    Raises
    ------
    ValueError
        If n is a negative whole number, because it is infinite there.

    See Also
    --------
    gamma : The function behind it.
    binomial, permutations : Count choices.
    double_factorial : Takes steps of 2.
    LargeNumber : Reads "(10^^10)!" too, and compares such numbers.

    Notes
    -----
    It is the number of ways to put n things in order.

    Examples
    --------
    >>> factorial(5)
    120
    >>> factorial(0)
    1
    >>> factorial(0.5)
    Num('0.88622692545275801364908374167057259139877472806119')
    >>> factorial(10**30)
    LargeNumber('1000000000000000000000000000000!')
    >>> factorial(LargeNumber("10^^10"))
    LargeNumber('(10^^10)!')
    >>> factorial(LargeNumber("10^^10")).convert("arrows")
    <about 10^^11>
    """
    from ..large_numbers.large_number import factorial_of, LargeNumber
    if isinstance(n, LargeNumber):
        found = factorial_of(n)
        return found if found.value is None else found.value
    if not _is_whole(n):
        from ..special.gamma_family import gamma
        return gamma((Num(n) if isinstance(n, (float, str)) else n) + 1)
    n = _whole_number(n, "factorial")
    if n < 0:
        raise ValueError("factorial is infinite at negative whole numbers")
    if n > 10 ** 6:
        return factorial_of(n)
    return _product(range(2, n + 1))


def double_factorial(n):
    """The double factorial n!! = n (n - 2) (n - 4) ...

    Parameters
    ----------
    n : int
        A whole number of -1 or more.

    Returns
    -------
    int
        The product, down to 1 or 2. It is 1 for n = 0 and n = -1.

    Raises
    ------
    ValueError
        If n isn't a whole number of -1 or more.

    See Also
    --------
    factorial : Takes steps of 1.

    Examples
    --------
    >>> double_factorial(7)
    105
    >>> double_factorial(8)
    384
    """
    n = _whole_number(n, "double_factorial")
    if n < -1:
        raise ValueError("double_factorial needs n >= -1")
    return _product(range(2 - n % 2, n + 1, 2))


def binomial(n, k):
    """The binomial coefficient C(n, k), "n choose k".

    Parameters
    ----------
    n : number
        How many things there are. It can be any number, also complex.
    k : number
        How many to choose.

    Returns
    -------
    int or Num
        C(n, k), exactly if n and k are whole numbers. It is 0 if k is a negative whole number.

    Raises
    ------
    ValueError
        If n is a negative whole number and k isn't whole, because it is infinite there.

    See Also
    --------
    permutations : When the order matters.
    multinomial : More than two groups.
    binomial_pmf : The probability distribution.

    Notes
    -----
    It is the number of ways to choose k things out of n when the order doesn't matter, and 0 if k
    is larger than n.

    If n isn't a whole number of 0 or more, it is the coefficient of ``x**k`` in ``(1 + x)**n``,
    which is n (n - 1) ... (n - k + 1) / k!. For a k that isn't whole it uses gamma.

    Examples
    --------
    >>> binomial(5, 2)
    10
    >>> binomial(-2, 3)
    -4
    >>> binomial(Num("0.5"), 2)
    Num('-0.125')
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
    """In how many ways you can put things in order when some are the same.

    Parameters
    ----------
    *counts : int
        How many there are of each kind, one by one or in a list.

    Returns
    -------
    int
        (a + b + c + ...)! / (a! b! c! ...), exactly.

    Raises
    ------
    ValueError
        If a count isn't a whole number of 0 or more.

    See Also
    --------
    binomial : The same with two kinds.

    Examples
    --------
    MISSISSIPPI has one M, four I's, four S's and two P's:

    >>> multinomial(1, 4, 4, 2)
    34650
    """
    if len(counts) == 1 and isinstance(counts[0], (list, tuple)):
        counts = counts[0]
    total, out = 0, 1
    for n in counts:
        n = _from_0(n, "multinomial")
        total += n
        out *= _binomial(total, min(n, total - n))
    return out


def permutations(n, k=None):
    """The number of ways to pick k things out of n when the order matters.

    Parameters
    ----------
    n : int
        How many things there are.
    k : int, optional
        How many to pick. All of them if you leave it out.

    Returns
    -------
    int
        n! / (n - k)!, exactly. It is 0 if k is larger than n.

    Raises
    ------
    ValueError
        If n or k isn't a whole number of 0 or more.

    See Also
    --------
    binomial : When the order doesn't matter.
    factorial : The same as permutations(n).
    falling_factorial : The same product for any number n.

    Examples
    --------
    >>> permutations(5, 2)
    20
    >>> permutations(5)
    120
    """
    n = _whole_number(n, "permutations")
    k = n if k is None else _whole_number(k, "permutations")
    if n < 0 or k < 0:
        raise ValueError("permutations needs n, k >= 0")
    if k > n:
        return 0
    return _product(range(n - k + 1, n + 1))


def derangements(n):
    """In how many ways you can put n things in order with none in its own place.

    Parameters
    ----------
    n : int
        How many things, 0 or more.

    Returns
    -------
    int
        The number of ways, exactly. It is also written !n.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    factorial : All orders. About 1 in e of them is a derangement.

    Examples
    --------
    >>> derangements(4)
    9
    >>> [derangements(n) for n in range(7)]
    [1, 0, 1, 2, 9, 44, 265]
    """
    n = _from_0(n, "derangements")
    out = 1
    for k in range(1, n + 1):
        out = out * k + (-1) ** k
    return out


def fibonacci(n):
    """The Fibonacci number F_n.

    Parameters
    ----------
    n : int
        Which one, 0 or more.

    Returns
    -------
    int
        F_n, exactly.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    lucas : The same rule with another start.
    golden_ratio : What F_(n+1) / F_n goes to.

    Notes
    -----
    F_0 = 0, F_1 = 1, and each one after that is the sum of the two before it.

    Examples
    --------
    >>> [fibonacci(n) for n in range(11)]
    [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
    >>> fibonacci(100)
    354224848179261915075
    """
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
    """The Lucas number L_n.

    Parameters
    ----------
    n : int
        Which one, 0 or more.

    Returns
    -------
    int
        L_n, exactly.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    fibonacci : The same rule with another start.

    Notes
    -----
    L_0 = 2, L_1 = 1, and each one after that is the sum of the two before it.

    Examples
    --------
    >>> [lucas(n) for n in range(11)]
    [2, 1, 3, 4, 7, 11, 18, 29, 47, 76, 123]
    """
    n = _from_0(n, "lucas")
    return 2 * fibonacci(n + 1) - fibonacci(n)


def catalan(n):
    """The Catalan number C_n.

    Parameters
    ----------
    n : int
        Which one, 0 or more.

    Returns
    -------
    int
        C(2n, n) / (n + 1), exactly.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    catalan_constant : Another thing with this name.
    binomial : C(2n, n).

    Notes
    -----
    It is the number of ways to match up n pairs of brackets, and it counts many other things.

    Examples
    --------
    >>> [catalan(n) for n in range(8)]
    [1, 1, 2, 5, 14, 42, 132, 429]
    """
    n = _whole_number(n, "catalan")
    if n < 0:
        raise ValueError("catalan needs n >= 0")
    return _binomial(2 * n, n) // (n + 1)


def bell(n):
    """The Bell number B_n.

    Parameters
    ----------
    n : int
        How many things, 0 or more.

    Returns
    -------
    int
        In how many ways you can split n things into groups, exactly.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    stirling2 : With a fixed number of groups.

    Examples
    --------
    >>> [bell(n) for n in range(8)]
    [1, 1, 2, 5, 15, 52, 203, 877]
    """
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

    Parameters
    ----------
    n : number
        Usually a whole number of 0 or more, but any other number works too.
    exact : bool, optional
        If True, you get a fraction. Then n must be a whole number.

    Returns
    -------
    Num or (int, int)
        H_n, or its numerator and denominator if exact is True.

    Raises
    ------
    ValueError
        If n is a negative whole number, where it is infinite, or exact is True and n isn't
        whole.

    See Also
    --------
    digamma : H_n is digamma(n + 1) + euler_gamma(), also if n isn't whole.

    Examples
    --------
    >>> harmonic(4)
    Num('2.0833333333333333333333333333333333333333333333333')
    >>> harmonic(4, exact=True)
    (25, 12)
    >>> harmonic(0.5)
    Num('0.61370563888010938116553575708364686384899973127949')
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
