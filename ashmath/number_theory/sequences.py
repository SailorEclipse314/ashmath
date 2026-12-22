"""Bernoulli, Euler and Stirling numbers, and Ramanujan's tau."""

from ..core.integers import _binomial, _isqrt
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.polynomial import Polynomial, _Q

__all__ = ["bernoulli", "ramanujan_tau", "bernfrac", "bernpoly", "eulernum", "eulerpoly",
           "stirling1", "stirling2"]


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
    """The Bernoulli number B_n (with B_1 = -1/2)."""
    n = _whole_number(n, "bernoulli")
    if n < 0:
        raise ValueError("bernoulli needs n >= 0")
    a, b = _bernoulli_fraction(n)
    return Num(a) / b


def ramanujan_tau(n):
    """Ramanujan's tau function: the coefficients of q prod (1 - q**k)**24,
    exactly (tau(1) = 1, tau(2) = -24, tau(3) = 252, ...)."""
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
    """The Bernoulli number B_n as an exact fraction (numerator, denominator):
    bernfrac(10) = (5, 66). B_1 = -1/2."""
    n = _whole_number(n, "bernfrac")
    if n < 0:
        raise ValueError("bernfrac needs n >= 0")
    return _bernoulli_fraction(n)


def bernpoly(n, x=None):
    """The Bernoulli polynomial B_n(x) = sum C(n,k) B_k x**(n-k).
    bernpoly(n) gives the polynomial (exact coefficients); bernpoly(n, x)
    a number."""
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
    """The Euler number E_n (the secant numbers with signs):
    E_0 = 1, E_2 = -1, E_4 = 5, E_6 = -61, and E_n = 0 for odd n.
    Exact whole numbers."""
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
    """The Euler polynomial E_n(x) = sum C(n,k) E_k/2**k (x - 1/2)**(n-k).
    eulerpoly(n) gives the polynomial; eulerpoly(n, x) a number."""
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
    """The (signed) Stirling number of the first kind s(n, k): the
    coefficient of x**k in x(x-1)(x-2)...(x-n+1). stirling1(5, 2) = -50.
    abs(s(n, k)) counts permutations of n things with k cycles."""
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
    """The Stirling number of the second kind S(n, k): the number of ways
    to split n things into k non-empty groups. stirling2(5, 2) = 15."""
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
