"""Bernoulli, Euler and Stirling numbers, Gregory coefficients, roots of unity and Ramanujan's tau."""

from ..core.integers import _binomial, _gcd, _isqrt
from ..core.functions import cos, sin
from ..core.num import I, Num
from ..core.precision import _whole_number
from ..core.polynomial import Polynomial, _Q

__all__ = ["bernoulli", "ramanujan_tau", "bernfrac", "bernpoly", "eulernum", "eulerpoly",
           "stirling1", "stirling2", "gregory", "roots_of_unity"]


try:
    from .. import _native
    _native.tangent_numbers
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None


def _tangent_numbers(n):
    """T_1 ... T_n from tan x = T_1 x + T_2 x**3 / 3! + T_3 x**5 / 5! + ..."""
    if _native:
        return _native.tangent_numbers(n)
    T = [0, 1]
    for k in range(2, n + 1):
        T.append((k - 1) * T[-1])
    for k in range(2, n + 1):
        for j in range(k, n + 1):
            T[j] = (j - k) * T[j - 1] + (j - k + 2) * T[j]
    return T[1:]


_bernoulli_cache = [(1, 1), (-1, 2)]     # B_0, B_1, B_2, ... as (numerator, denominator)


def _bernoulli_fraction(n):
    """B_n exactly, as (numerator, denominator), with B_1 = -1/2."""
    cache = _bernoulli_cache
    if len(cache) <= n:
        # From the tangent numbers T: B_2k = +-2k T_k / (4**k (4**k - 1))
        # (R. Brent and D. Harvey, 2011).
        count = max(n // 2 + 1, len(cache) * 3 // 4, 20)
        new = cache[:2]
        for k, T in enumerate(_tangent_numbers(count), 1):
            den = 1                       # by the von Staudt-Clausen theorem
            for d in range(1, 2 * k + 1):
                if 2 * k % d == 0 and all((d + 1) % p for p in range(2, _isqrt(d + 1) + 1)):
                    den *= d + 1
            num = (2 * k if k % 2 else -2 * k) * T * den // (4 ** k * (4 ** k - 1))
            new += [(num, den), (0, 1)]
        cache[:] = new
    return cache[n]


def bernoulli(n):
    """The Bernoulli number B_n, as a decimal number.

    Parameters
    ----------
    n : int
        Which one, 0 or more.

    Returns
    -------
    Num
        B_n, with B_1 = -1/2.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    bernfrac : As an exact fraction.
    bernpoly : The Bernoulli polynomials.

    Examples
    --------
    >>> bernoulli(1)
    Num('-0.5')
    >>> bernoulli(10)
    Num('0.075757575757575757575757575757575757575757575757576')
    """
    n = _whole_number(n, "bernoulli")
    if n < 0:
        raise ValueError("bernoulli needs n >= 0")
    a, b = _bernoulli_fraction(n)
    return Num(a) / b


def ramanujan_tau(n):
    """Ramanujan's tau function.

    Parameters
    ----------
    n : int
        Which one, 1 or more.

    Returns
    -------
    int
        The coefficient of ``q**n`` in ``q (1 - q)**24 (1 - q**2)**24 (1 - q**3)**24 ...``,
        exactly.

    Raises
    ------
    ValueError
        If n is less than 1.

    See Also
    --------
    modular_discriminant : The function with these coefficients.

    Examples
    --------
    >>> [ramanujan_tau(n) for n in range(1, 7)]
    [1, -24, 252, -1472, 4830, -6048]

    It is multiplicative:

    >>> ramanujan_tau(2) * ramanujan_tau(3)
    -6048
    """
    n = int(n)
    if n < 1:
        raise ValueError("n should be 1 or more")
    N = n                               # need the coefficient of q^(n-1) in prod (1-q^k)^24
    # prod (1 - q^k) by Euler's pentagonal theorem, then raise to the 24th power
    base = [0] * N
    k = 0
    while True:
        for e, s in ((k * (3 * k - 1) // 2, (-1) ** k), (k * (3 * k + 1) // 2, (-1) ** k)):
            if e < N:
                base[e] = s
        if k * (3 * k - 1) // 2 >= N:
            break
        k += 1

    def mul(a, b):
        out = [0] * N
        for i, x in enumerate(a):
            if x:
                for j in range(N - i):
                    if b[j]:
                        out[i + j] += x * b[j]
        return out
    result = [1] + [0] * (N - 1)
    power, e = base, 24
    while e:
        if e & 1:
            result = mul(result, power)
        e >>= 1
        if e:
            power = mul(power, power)
    return result[n - 1]


# ---------------------------------------------------------------------------
# Bernoulli, Euler and Stirling numbers, their polynomials, and the
# Stieltjes constants
# ---------------------------------------------------------------------------

def bernfrac(n):
    """The Bernoulli number B_n, as an exact fraction.

    Parameters
    ----------
    n : int
        Which one, 0 or more.

    Returns
    -------
    (int, int)
        The numerator and the denominator. B_1 is -1/2.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    bernoulli : As a decimal number.

    Examples
    --------
    >>> bernfrac(10)
    (5, 66)
    >>> bernfrac(30)
    (8615841276005, 14322)
    """
    n = _whole_number(n, "bernfrac")
    if n < 0:
        raise ValueError("bernfrac needs n >= 0")
    return _bernoulli_fraction(n)


def bernpoly(n, x=None):
    """The Bernoulli polynomial B_n.

    Parameters
    ----------
    n : int
        Which one, 0 or more.
    x : number, optional
        Where to work it out, real or complex.

    Returns
    -------
    Polynomial or Num
        The polynomial with exact coefficients, or its value if you give x.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    bernoulli : B_n(0) is the Bernoulli number.
    eulerpoly : The Euler polynomials.

    Notes
    -----
    ``B_n(x + 1) - B_n(x)`` is ``n * x**(n - 1)``, which makes them good for adding up powers.

    Examples
    --------
    >>> bernpoly(3)
    (2*x**3 - 3*x**2 + x)/2
    >>> bernpoly(2, 3)
    Num('6.1666666666666666666666666666666666666666666666667')
    """
    n = _whole_number(n, "bernpoly")
    if n < 0:
        raise ValueError("bernpoly needs n >= 0")
    coeffs = [_Q(0)] * (n + 1)
    for k in range(n + 1):
        p, q = _bernoulli_fraction(k)
        if p:
            coeffs[n - k] = _Q(_binomial(n, k) * p, q)
    poly = Polynomial(coeffs)
    if x is None:
        return poly
    return poly(x)


_euler_cache = [1]


def eulernum(n):
    """The Euler number E_n.

    Parameters
    ----------
    n : int
        Which one, 0 or more.

    Returns
    -------
    int
        E_n, exactly. It is 0 for odd n.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    eulerpoly : The Euler polynomials.

    Notes
    -----
    1/cosh(x) is the sum of ``E_n * x**n / n!``.

    Examples
    --------
    >>> [eulernum(n) for n in range(0, 9, 2)]
    [1, -1, 5, -61, 1385]
    """
    n = _whole_number(n, "eulernum")
    if n < 0:
        raise ValueError("eulernum needs n >= 0")
    if n % 2:
        return 0
    cache = _euler_cache
    if len(cache) <= n // 2:
        # Seidel's boustrophedon triangle gives the zigzag numbers;
        # |E_2k| is the 2k-th one
        row = [1]
        zig = [1]
        for m in range(1, n + 1):
            new = [0]
            for v in reversed(row):
                new.append(new[-1] + v)
            row = new
            zig.append(row[-1])
        cache[:] = [(-1) ** k * zig[2 * k] for k in range(n // 2 + 1)]
    return cache[n // 2]


def eulerpoly(n, x=None):
    """The Euler polynomial E_n.

    Parameters
    ----------
    n : int
        Which one, 0 or more.
    x : number, optional
        Where to work it out, real or complex.

    Returns
    -------
    Polynomial or Num
        The polynomial with exact coefficients, or its value if you give x.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    bernpoly : The Bernoulli polynomials.
    eulernum : ``2**n * E_n(1/2)`` is the Euler number.

    Notes
    -----
    ``E_n(x + 1) + E_n(x)`` is ``2 * x**n``.

    Examples
    --------
    >>> eulerpoly(3)
    (4*x**3 - 6*x**2 + 1)/4
    >>> eulerpoly(3, 1)
    Num('-0.25')
    """
    n = _whole_number(n, "eulerpoly")
    if n < 0:
        raise ValueError("eulerpoly needs n >= 0")
    shift = Polynomial([_Q(-1, 2), _Q(1)])          # x - 1/2
    poly = Polynomial([0])
    power = Polynomial([1])
    terms = []
    for j in range(n + 1):                          # power = (x - 1/2)^j
        terms.append(power)
        power = power * shift
    for k in range(0, n + 1, 2):
        e = eulernum(k)
        if e:
            poly = poly + terms[n - k] * Polynomial([_Q(_binomial(n, k) * e, 2 ** k)])
    if x is None:
        return poly
    return poly(x)


_stirling1_rows = [[1]]


def stirling1(n, k):
    """The Stirling number of the first kind s(n, k), with its sign.

    Parameters
    ----------
    n, k : int
        Whole numbers of 0 or more.

    Returns
    -------
    int
        The coefficient of ``x**k`` in x (x - 1) (x - 2) ... (x - n + 1).

    Raises
    ------
    ValueError
        If n or k isn't a whole number of 0 or more.

    See Also
    --------
    stirling2 : The second kind.

    Notes
    -----
    Without the sign it is how many permutations of n things have k cycles.

    Examples
    --------
    >>> stirling1(5, 2)
    -50
    """
    n = _whole_number(n, "stirling1")
    k = _whole_number(k, "stirling1")
    if n < 0 or k < 0:
        raise ValueError("stirling1 needs n, k >= 0")
    if k > n:
        return 0
    rows = _stirling1_rows
    while len(rows) <= n:
        m = len(rows) - 1                           # build row m + 1 from row m
        prev = rows[-1]
        new = [0] * (m + 2)
        for j in range(m + 2):
            a = prev[j - 1] if j >= 1 else 0
            b = prev[j] if j <= m else 0
            new[j] = a - m * b                      # s(m+1, j) = s(m, j-1) - m s(m, j)
        rows.append(new)
    return rows[n][k]


def stirling2(n, k):
    """The Stirling number of the second kind S(n, k).

    Parameters
    ----------
    n, k : int
        Whole numbers of 0 or more.

    Returns
    -------
    int
        How many ways there are to split n things into k groups, with no group empty.

    Raises
    ------
    ValueError
        If n or k isn't a whole number of 0 or more.

    See Also
    --------
    bell : The sum over all k.
    stirling1 : The first kind.

    Examples
    --------
    >>> stirling2(5, 2)
    15
    """
    n = _whole_number(n, "stirling2")
    k = _whole_number(k, "stirling2")
    if n < 0 or k < 0:
        raise ValueError("stirling2 needs n, k >= 0")
    if k > n:
        return 0
    if n == 0:
        return 1
    if k == 0:
        return 0
    # S(n, k) = (1/k!) sum (-1)^(k-j) C(k, j) j^n
    total = 0
    c = 1
    for j in range(k + 1):
        if j:
            c = c * (k - j + 1) // j
        term = c * j ** n
        total += -term if (k - j) % 2 else term
    fact = 1
    for j in range(2, k + 1):
        fact *= j
    return total // fact


def gregory(n, exact=False):
    """The Gregory coefficient G_n.

    Parameters
    ----------
    n : int
        Which one, 0 or more.
    exact : bool, optional
        If True, you get a fraction.

    Returns
    -------
    Num or (int, int)
        G_n, or its numerator and denominator if exact is True.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    bernoulli : Numbers from a similar series.

    Notes
    -----
    x / ln(1 + x) is ``1 + G_1 x + G_2 x**2 + ...``

    Examples
    --------
    >>> gregory(4)
    Num('-0.026388888888888888888888888888888888888888888888889')
    >>> gregory(4, exact=True)
    (-19, 720)
    """
    n = _whole_number(n, "gregory")
    if n < 0:
        raise ValueError("gregory needs n >= 0")
    # n! G_n is the integral of x(x - 1)...(x - n + 1) from 0 to 1
    row = [1]                                       # its coefficients, from x**0
    for m in range(n):
        row = [a - m * b for a, b in zip([0] + row, row + [0])]
    whole = 1
    for k in range(2, n + 1):
        whole *= k
    # top/((n + 1)! n!): 1/(k + 1) is a whole number over (n + 1)!
    top, bottom = sum(a * (whole * (n + 1) // (k + 1)) for k, a in enumerate(row)), whole * whole * (n + 1)
    g = _gcd(abs(top), bottom)
    return (top // g, bottom // g) if exact else Num(top) / bottom


def roots_of_unity(n, primitive=False):
    """The complex numbers z with ``z**n = 1``.

    Parameters
    ----------
    n : int
        Which power, 1 or more.
    primitive : bool, optional
        If True, only those that aren't a root of unity for a smaller n.

    Returns
    -------
    list of Num
        The numbers, counterclockwise from 1.

    Raises
    ------
    ValueError
        If n isn't a whole number of 1 or more.

    See Also
    --------
    totient : How many of them are primitive.
    polyroots : The roots of any polynomial.

    Examples
    --------
    >>> roots_of_unity(4)
    [Num('1'), Num('i'), Num('-1'), Num('-i')]
    >>> roots_of_unity(6, primitive=True)
    [Num('0.5 + 0.86602540378443864676372317075293618347140262690519i'), Num('0.5 - 0.86602540378443864676372317075293618347140262690519i')]
    """
    n = _whole_number(n, "roots_of_unity")
    if n < 1:
        raise ValueError("roots_of_unity needs n >= 1")
    old = Num.precision
    Num.precision = old + 10
    try:
        roots = []
        for k in range(n // 2 + 1):                 # the upper half
            if primitive and _gcd(k, n) != 1:
                continue
            angle = 2 * k * Num.pi() / n
            real = Num(0) if 4 * k == n else cos(angle)
            imag = Num(0) if 2 * k == n else sin(angle)
            roots.append((k, real, imag))
    finally:
        Num.precision = old
    upper = [(real + 0) + I * (imag + 0) for k, real, imag in roots]
    lower = [z.conjugate() for z, (k, _, _) in zip(upper, roots) if 0 < 2 * k < n]
    return upper + lower[::-1]
