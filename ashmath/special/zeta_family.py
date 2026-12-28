"""Riemann and Hurwitz zeta, Dirichlet series, polylogarithm, Lerch, Stieltjes."""

from ..core.integers import _binomial, _digits, _gcd
from ..core.arithmetic import _to_int, _top
from ..core.num import I, Num
from ..core.functions import cos, exp, ln
from ..core.precision import _is_pole, _log10_size, _special_guard, _whole_number
from ..number_theory.sequences import _bernoulli_fraction
from .gamma_family import digamma, gamma, loggamma, _rgamma, _sinpi
from .splitting import _catalan, _zeta3

try:
    from .. import _native
    _native.hypergeometric
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["zeta", "xi", "siegeltheta", "siegelz", "hurwitz_zeta", "dirichlet_eta",
           "dirichlet_beta", "dirichlet_l", "polylog", "lerchphi", "stieltjes"]


# ---------------------------------------------------------------------------
# The Riemann zeta function and friends
# ---------------------------------------------------------------------------

def _zeta_euler_maclaurin(s):
    """zeta(s) by Euler-Maclaurin summation; returns (value, size of the
    terms that were added up)."""
    if _native:
        return _native.zeta(s, Num(1))
    d = Num.precision
    t = abs(s.imag)
    N = _to_int((Num(d) * Num("0.4") + t / (2 * Num.pi()))._re) + 10
    tiny = Num(10) ** -(d + 3)
    fact = [1]
    while True:
        total, size = Num(0), Num(0)
        for n in range(1, N):
            term = exp(-s * ln(Num(n)))
            total += term
            size += abs(term)
        Ns = exp(-s * ln(Num(N)))
        total += N * Ns / (s - 1) + Ns / 2
        # the Bernoulli correction terms
        rising = s                                   # s (s+1) ... (s+2k-2)
        power = Ns / N                               # N**(-s-1)
        ok, previous = False, None
        k = 1
        while k < 4 * d + 200:
            while len(fact) <= 2 * k:
                fact.append(fact[-1] * len(fact))
            a, b = _bernoulli_fraction(2 * k)
            term = Num(a) / (b * fact[2 * k]) * rising * power
            total += term
            size_t = abs(term)
            if size_t <= tiny * (abs(total) + tiny):
                ok = True
                break
            if previous is not None and size_t > previous:
                break                                # the series turned: need a bigger N
            previous = size_t
            rising = rising * (s + 2 * k - 1) * (s + 2 * k)
            power = power / (N * N)
            k += 1
        if ok:
            return total, max(size, Num(1))
        N = N * 3 // 2 + 10


def _zeta_value(s):
    """zeta(s) at the current precision, with extra digits when it is
    small next to the terms (near a zero)."""
    old = Num.precision
    try:
        for _ in range(6):
            value, size = _zeta_euler_maclaurin(s)
            if not value:
                return value
            lost = _digits(_to_int((size / abs(value))._re) + 1)
            if lost <= 2:
                return value
            Num.precision += lost + 5
            s = s + 0
        return value
    finally:
        Num.precision = old


@_special_guard
def zeta(s):
    """The Riemann zeta function.

    Parameters
    ----------
    s : number
        A real or complex number, not 1.

    Returns
    -------
    Num
        zeta(s).

    Raises
    ------
    ValueError
        If s is 1, where it is infinite.

    See Also
    --------
    hurwitz_zeta : A more general function.
    find_zeta_zeros : Where it is 0.
    siegelz : Better for the critical line.

    Notes
    -----
    For a real part above 1, it is ``1 + 1/2**s + 1/3**s + ...`` For all other s it is continued.

    Examples
    --------
    >>> zeta(2)
    Num('1.6449340668482264364724151666460251892189499012068')
    >>> pi()**2 / 6
    Num('1.6449340668482264364724151666460251892189499012068')
    >>> zeta(-1)
    Num('-0.083333333333333333333333333333333333333333333333333')
    """
    s = Num(s)
    if s == 1:
        raise ValueError("zeta has a pole at s = 1")
    if s.is_real() and s.is_integer():
        n = int(s)
        if n == 0:
            return Num(-1) / 2
        if n == 3:
            return _zeta3()
        if n < 0:
            if n % 2 == 0:
                return Num(0)                        # the trivial zeros
            a, b = _bernoulli_fraction(1 - n)
            return -Num(a) / (b * (1 - n))
        if n % 2 == 0 and n <= 4 * Num.precision + 100:
            a, b = _bernoulli_fraction(n)
            fact = 1
            for k in range(2, n + 1):
                fact *= k
            return (-1) ** (n // 2 + 1) * Num(a) * (2 * Num.pi()) ** n / (b * 2 * fact)
    if s.real < 0:
        # functional equation: zeta(s) = 2^s pi^(s-1) sin(pi s/2) Gamma(1-s) zeta(1-s)
        Num.precision += _digits(_to_int(abs(s)._re) + 1) * 2
        return (exp(s * ln(Num(2))) * exp((s - 1) * ln(Num.pi())) * _sinpi(s / 2)
                * gamma(1 - s) * _zeta_value(1 - s))
    Num.precision += _digits(_to_int(abs(s.imag)._re) + 1)
    return _zeta_value(s)


@_special_guard
def xi(s):
    """The Riemann xi function.

    Parameters
    ----------
    s : number
        A real or complex number.

    Returns
    -------
    Num
        ``s (s - 1) pi**(-s/2) Gamma(s/2) zeta(s) / 2``.

    See Also
    --------
    zeta : The zeta function.

    Notes
    -----
    It is finite for every s, xi(s) = xi(1 - s), and it is 0 exactly at the zeros of zeta that
    aren't real.

    Examples
    --------
    >>> xi(3)
    Num('0.5739398940467555133752297103612992055389755928257')
    >>> xi(-2)
    Num('0.5739398940467555133752297103612992055389755928257')
    """
    s = Num(s)
    if s == 0 or s == 1:
        return Num(1) / 2
    if s.real < Num("0.5"):
        s = 1 - s                                   # xi(s) = xi(1 - s)
    Num.precision += _digits(_to_int(abs(s)._re) + 1)
    value = s * (s - 1) / 2 * exp(-s / 2 * ln(Num.pi())) * gamma(s / 2) * zeta(s)
    if s.real == Num("0.5") or s.is_real():
        value = value.real
    return value


@_special_guard
def siegeltheta(t):
    """The Riemann-Siegel theta function.

    Parameters
    ----------
    t : number
        A real number, or a complex one with an imaginary part between -1/2 and 1/2.

    Returns
    -------
    Num
        The imaginary part of log(Gamma(1/4 + i t/2)), minus t/2 ln(pi). It has no jumps.

    Raises
    ------
    ValueError
        If the imaginary part of t is too large.

    See Also
    --------
    siegelz : Uses it.
    gram_point : Where it is a multiple of pi.
    theta_prime : Its derivative.

    Examples
    --------
    >>> siegeltheta(100)
    Num('87.972165231787219625483129113748690868566519706706')
    """
    t = Num(t)
    if abs(t.imag) >= Num("0.5"):
        raise ValueError("siegeltheta needs |Im t| < 1/2")
    Num.precision += 2 * _digits(_to_int(abs(t)._re) + 2)
    a = loggamma(Num(1) / 4 + I * t / 2)
    if t.is_real():
        return a.imag - t / 2 * ln(Num.pi())
    b = loggamma(Num(1) / 4 - I * t / 2)
    return -I / 2 * (a - b) - t / 2 * ln(Num.pi())


@_special_guard
def siegelz(t):
    """The Riemann-Siegel Z function: zeta on the critical line, made real.

    Parameters
    ----------
    t : number
        A real number, or a complex one with an imaginary part between -1/2 and 1/2.

    Returns
    -------
    Num
        ``e**(i theta(t)) zeta(1/2 + i t)``, with theta from siegeltheta.

    Raises
    ------
    ValueError
        If the imaginary part of t is too large.

    See Also
    --------
    siegelz_rs : The same function, much faster for large t.
    find_zeta_zeros : Where it is 0.

    Notes
    -----
    It is real for real t, and as large as zeta(1/2 + i t). Where it changes sign, zeta has a zero.

    Examples
    --------
    >>> siegelz(14)
    Num('-0.10562626777988261013891075576194791686188797004733')
    >>> siegelz(15)
    Num('0.71994239134213713351661016594703005117787734307689')
    """
    t = Num(t)
    Num.precision += 2 * _digits(_to_int(abs(t)._re) + 2)
    value = exp(I * siegeltheta(t)) * zeta(Num(1) / 2 + I * t)
    return value.real if t.is_real() else value


# ---------------------------------------------------------------------------
# Hurwitz zeta, Dirichlet eta/beta/L, polylogarithm, Lerch transcendent
# ---------------------------------------------------------------------------

def _bernoulli_poly(m, a):
    """The Bernoulli polynomial B_m(a)."""
    total = Num(0)
    for j in range(m + 1):
        num, den = _bernoulli_fraction(j)
        if num:
            total += _binomial(m, j) * Num(num) / den * a ** (m - j)
    return total


_em_cache = [None]     # (s0, a, dict) while lerchphi needs zeta(s0 - k, a) for many k


def _em_power(s, a, w, n):
    """w**-s with w = a + n, reusing w**-s0 when s = s0 - k (k a whole number)."""
    cache = _em_cache[0]
    if cache is not None and cache[1] == a:
        k = cache[0] - s
        if k.is_real() and k.is_integer() and 0 <= k:
            k = int(k)
            key = (n, Num.precision)
            entry = cache[2].get(key)
            if entry is None or entry[0] > k:
                entry = [0, exp(-cache[0] * ln(w))]
                cache[2][key] = entry
            if entry[0] < k:
                entry[1] = entry[1] * w ** (k - entry[0])
                entry[0] = k
            return entry[1]
    return exp(-s * ln(w))


def _hurwitz_em(s, a):
    """zeta(s, a) by Euler-Maclaurin; returns (value, size of the terms)."""
    if _native and not (_em_cache[0] and _em_cache[0][1] == a):
        return _native.zeta(s, a)
    d = Num.precision
    target = Num(d) * Num("0.4") + abs(s.imag) / (2 * Num.pi()) + abs(s) / 4 + 10
    N = max(0, _to_int((target - a.real)._re) + 1)
    tiny = Num(10) ** -(d + 3)
    fact = [1]
    while True:
        total, size = Num(0), Num(0)
        for n in range(N):
            w = a + n
            if not w:
                raise ValueError("the Hurwitz zeta function has a pole here (a + n = 0)")
            term = _em_power(s, a, w, n)
            total += term
            size += abs(term)
        w = a + N
        ws = _em_power(s, a, w, N)
        total += w * ws / (s - 1) + ws / 2
        size = max(size, abs(w * ws / (s - 1)), abs(ws))
        rising, power = s, ws / w
        ok, previous, k = False, None, 1
        while k < 4 * d + 200:
            while len(fact) <= 2 * k:
                fact.append(fact[-1] * len(fact))
            num, den = _bernoulli_fraction(2 * k)
            term = Num(num) / (den * fact[2 * k]) * rising * power
            total += term
            t = abs(term)
            if t <= tiny * (size + tiny):
                ok = True
                break
            if previous is not None and t > previous:
                break
            previous = t
            rising = rising * (s + 2 * k - 1) * (s + 2 * k)
            power = power / (w * w)
            k += 1
        if ok:
            return total, size
        N = N * 3 // 2 + 10


def _hurwitz(s, a):
    if s == 1:
        raise ValueError("the Hurwitz zeta function has a pole at s = 1")
    if s.is_real() and s.is_integer() and s <= 0:
        m = 1 - int(s)                                # zeta(-n, a) = -B_{n+1}(a)/(n+1)
        return -_bernoulli_poly(m, a) / m
    if a.is_real() and s.real < -(Num(Num.precision) * Num("0.3") + 5):
        return _hurwitz_fourier(s, a)
    old = Num.precision
    cache = _em_cache[0]
    added = cache[3] if cache is not None and cache[1] == a else 0
    Num.precision = old + added
    try:
        for _ in range(4):
            value, size = _hurwitz_em(s, a)
            if not value:
                return value
            lost = _digits(_to_int((size / abs(value))._re) + 1)
            if lost <= added + 2:
                return value
            added = lost + 5
            if cache is not None and cache[1] == a:
                cache[3] = added
            Num.precision = old + added
        return value
    finally:
        Num.precision = old


def _hurwitz_fourier(s, a):
    """zeta(s, a) for real a and Re s very negative, by Hurwitz's formula
    zeta(1 - x, a) = 2 Gamma(x) / (2 pi)^x * sum cos(pi x/2 - 2 pi n a) / n^x,
    after moving a into (0, 1]."""
    extra = Num(0)
    m = 0
    while a > 1:                                  # zeta(s, a) = zeta(s, a-1) - (a-1)^-s
        a -= 1
        extra -= exp(-s * ln(a))
    while a <= 0:                                 # zeta(s, a) = zeta(s, a+1) + a^-s
        extra += exp(-s * ln(a))
        a += 1
    x = 1 - s
    two_pi = 2 * Num.pi()
    total = Num(0)
    tiny = Num(10) ** -(Num.precision + 3)
    n = 1
    while True:
        term = cos(Num.pi() * x / 2 - two_pi * n * a) * exp(-x * ln(Num(n)))
        total += term
        if abs(exp(-x * ln(Num(n)))) <= tiny * (abs(total) + tiny) and n > 1:
            break
        n += 1
    return 2 * gamma(x) * exp(-x * ln(two_pi)) * total + extra


@_special_guard
def hurwitz_zeta(s, a=1):
    """The Hurwitz zeta function zeta(s, a).

    Parameters
    ----------
    s : number
        A real or complex number, not 1.
    a : number, optional
        The shift, real or complex. 1 gives the Riemann zeta function.

    Returns
    -------
    Num
        The sum of ``(n + a)**(-s)`` for n = 0, 1, 2, ..., continued to all other s.

    Raises
    ------
    ValueError
        If s is 1, or a is 0 or a negative whole number.

    See Also
    --------
    zeta : The usual case.
    lerchphi : A more general function.

    Examples
    --------
    >>> hurwitz_zeta(2, 0.5)
    Num('4.9348022005446793094172454999380755676568497036204')
    """
    s, a = Num(s), Num(a)
    if _is_pole(a):
        raise ValueError("the Hurwitz zeta function isn't defined for a = 0, -1, -2, ...")
    Num.precision += _digits(_to_int(abs(s)._re) + 1)
    return _hurwitz(s, a)


def _cancel_guard(s, centre=1):
    """Extra digits for formulas that cancel near s = centre."""
    gap = abs(s - centre)
    if not gap:
        return 0
    return max(0, -_top(gap._re if gap.is_real() else gap._re)) + 5


@_special_guard
def dirichlet_eta(s):
    """The Dirichlet eta function: zeta with alternating signs.

    Parameters
    ----------
    s : number
        A real or complex number.

    Returns
    -------
    Num
        ``1 - 1/2**s + 1/3**s - 1/4**s + ...``, continued to all s.

    See Also
    --------
    zeta : Without the signs.

    Examples
    --------
    >>> dirichlet_eta(1)
    Num('0.69314718055994530941723212145817656807550013436026')
    >>> ln(2)
    Num('0.69314718055994530941723212145817656807550013436026')
    """
    s = Num(s)
    if s == 1:
        return ln(Num(2))
    Num.precision += _cancel_guard(s)
    return (1 - exp((1 - s) * ln(Num(2)))) * zeta(s)


@_special_guard
def dirichlet_beta(s):
    """The Dirichlet beta function.

    Parameters
    ----------
    s : number
        A real or complex number.

    Returns
    -------
    Num
        ``1 - 1/3**s + 1/5**s - 1/7**s + ...``, continued to all s.

    See Also
    --------
    dirichlet_l : Other patterns of signs.
    catalan_constant : dirichlet_beta(2).

    Examples
    --------
    >>> dirichlet_beta(1)
    Num('0.78539816339744830961566084581987572104929234984378')
    >>> pi() / 4
    Num('0.78539816339744830961566084581987572104929234984378')
    """
    s = Num(s)
    if s == 1:
        return Num.pi() / 4
    if s == 2:
        return _catalan()
    Num.precision += _cancel_guard(s)
    return exp(-s * ln(Num(4))) * (_hurwitz(s, Num(1) / 4) - _hurwitz(s, Num(3) / 4))


@_special_guard
def dirichlet_l(s, chi):
    """The L-function of numbers that repeat, such as a Dirichlet character.

    Parameters
    ----------
    s : number
        A real or complex number.
    chi : list of number
        One period: ``[chi(0), chi(1), ..., chi(k - 1)]``.

    Returns
    -------
    Num
        The sum of ``chi(n) / n**s`` for n = 1, 2, 3, ..., continued to all other s.

    Raises
    ------
    ValueError
        If chi is empty, or s is 1 and the numbers in chi don't add up to 0.

    See Also
    --------
    dirichlet_beta : The same as chi = [0, 1, 0, -1].

    Examples
    --------
    >>> dirichlet_l(1, [0, 1, -1])
    Num('0.60459978807807261686469275254738524409468874936425')
    >>> pi() / (3 * sqrt(3))
    Num('0.60459978807807261686469275254738524409468874936424')
    """
    s = Num(s)
    chi = [Num(c) for c in chi]
    k = len(chi)
    if not k:
        raise ValueError("chi needs at least one value")
    total_chi = sum(chi, Num(0))
    if s == 1:
        if total_chi:
            raise ValueError("L(s, chi) has a pole at s = 1 (the values of chi don't add to 0)")
        return -sum((chi[j % k] * digamma(Num(j) / k) for j in range(1, k + 1) if chi[j % k]),
                    Num(0)) / k
    if s.is_real() and s.is_integer() and s <= 0:
        # L(-n, chi) = -k^n/(n+1) sum chi(j) B_{n+1}(j/k), done in exact fractions
        m = 1 - int(s)
        den_all = 1
        parts = []
        for i in range(m + 1):
            bn, bd = _bernoulli_fraction(i)
            parts.append((_binomial(m, i) * bn, bd))
            den_all = den_all * bd // _gcd(den_all, bd)
        total = Num(0)
        for j in range(1, k + 1):
            c = chi[j % k]
            if c:
                # B_m(j/k) * k^m * den_all as an exact integer
                whole = sum(p * (den_all // d) * j ** (m - i) * k ** i for i, (p, d) in enumerate(parts))
                total += c * whole
        return -total * Num(k) ** (m - 1) / (Num(k) ** m * den_all * m)
    Num.precision += _cancel_guard(s) + _digits(_to_int(abs(s)._re) + 1)
    total = Num(0)
    for j in range(1, k + 1):
        c = chi[j % k]
        if c:
            total += c * _hurwitz(s, Num(j) / k)
    if s.is_real() and s.is_integer() and s <= 0:
        return Num(k) ** (-int(s)) * total          # exact rational values
    return exp(-s * ln(Num(k))) * total


def _eulerian_polylog(n, z):
    """Li_{-n}(z) exactly, a rational function of z."""
    w = z / (1 - z)
    # Stirling numbers of the second kind S(n+1, j)
    S = [[1]]
    for i in range(1, n + 2):
        row = [0] * (i + 1)
        for j in range(1, i + 1):
            row[j] = (S[i - 1][j - 1] if j - 1 < len(S[i - 1]) else 0) + \
                     j * (S[i - 1][j] if j < len(S[i - 1]) else 0)
        S.append(row)
    total, fact = Num(0), 1
    for k in range(n + 1):
        if k:
            fact *= k
        total += fact * S[n + 1][k + 1] * w ** (k + 1)
    return total


def _polylog_series(s, z):
    if _native:
        return z * _native.lerch(z, s, Num(1))[0]
    total, power = Num(0), z
    tiny = Num(10) ** -(Num.precision + 2)
    k = 1
    while True:
        term = power * exp(-s * ln(Num(k)))
        total += term
        if abs(term) <= tiny * (abs(total) + tiny) and k > 3:
            return total
        k += 1
        power *= z
        if k > 200000:
            raise ArithmeticError("the polylog series converges too slowly")


def _polylog_log_series(s, z):
    """Li_s(e^mu) = Gamma(1-s)(-mu)^(s-1) + sum zeta(s-k) mu^k/k!  (|mu| < 2 pi)."""
    mu = ln(z)
    tiny = Num(10) ** -(Num.precision + 2)
    integer = s.is_real() and s.is_integer()
    n = int(s) if integer else None
    if integer:
        H = sum((Num(1) / j for j in range(1, n)), Num(0))
        fact = 1
        for j in range(2, n):
            fact *= j
        total = mu ** (n - 1) / fact * (H - ln(-mu))
    else:
        total = gamma(1 - s) * exp((s - 1) * ln(-mu))
    term_power, kfact = Num(1), 1
    k = 0
    quiet = 0
    while True:
        if not (integer and k == n - 1):
            term = zeta(s - k) * term_power / kfact
            total += term
            if abs(term) <= tiny * (abs(total) + tiny):
                quiet += 1
                if quiet >= 3 and (not integer or k > n):
                    return total
            else:
                quiet = 0
        k += 1
        kfact *= k
        term_power *= mu
        if k > 5000:
            raise ArithmeticError("the polylog expansion converges too slowly")


@_special_guard
def polylog(s, z):
    """The polylogarithm Li_s(z).

    Parameters
    ----------
    s : number
        The order, real or complex.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        ``z + z**2/2**s + z**3/3**s + ...``, continued outside ``|z| < 1``. The cut runs along
        real z above 1.

    Raises
    ------
    ValueError
        If it is infinite, for example at s = 1 and z = 1.

    See Also
    --------
    lerchphi : A more general function.
    zeta : polylog(s, 1).

    Notes
    -----
    Li_1(z) is -ln(1 - z), and Li_2 is called the dilogarithm.

    Examples
    --------
    >>> polylog(2, 0.5)
    Num('0.58224052646501250590265632015968010874419847480613')
    >>> polylog(2, 1)
    Num('1.6449340668482264364724151666460251892189499012068')
    >>> polylog(-1, 0.5)
    Num('2')
    """
    s, z = Num(s), Num(z)
    if not z:
        return Num(0)
    if s.is_real() and s.is_integer() and s <= 0:
        if z == 1:
            raise ValueError(f"Li_{int(s)}(z) has a pole at z = 1")
        return _eulerian_polylog(-int(s), z)
    if z == 1:
        if s == 1:
            raise ValueError("Li_1(z) = -ln(1 - z) has a pole at z = 1")
        return zeta(s)
    if s == 1:
        return -ln(1 - z)
    size = abs(z)
    if size <= Num("0.75"):
        return _polylog_series(s, z)
    if size >= Num("1.4"):
        # inversion: Li_s(z) + e^(i pi s) Li_s(1/z) = (2 pi i)^s / Gamma(s) zeta(1-s, 1/2 + ln(-z)/(2 pi i))
        sign = 1 if z.imag > 0 or (z.is_real() and z < 0) else -1
        two_pi_i = 2 * Num.pi() * I * sign
        b = Num(1) / 2 + ln(-z) / two_pi_i
        right = exp(s * ln(two_pi_i)) * _rgamma(s) * _hurwitz(1 - s, b)
        value = right - exp(I * Num.pi() * s * sign) * _polylog_series(s, 1 / z)
        if s.is_real() and z.is_real() and z < 0:
            value = value.real                     # real there; drop rounding noise
        return value
    return _polylog_log_series(s, z)


@_special_guard
def lerchphi(z, s, a):
    """The Lerch transcendent Phi(z, s, a).

    Parameters
    ----------
    z : number
        A real or complex number with ``|z| < 1`` or ``|ln(z)| < 2 pi``.
    s : number
        A real or complex number.
    a : number
        The shift, real or complex.

    Returns
    -------
    Num
        The sum of ``z**n / (n + a)**s`` for n = 0, 1, 2, ..., or its continuation.

    Raises
    ------
    ValueError
        If z is too large, or a is 0 or a negative whole number.
    ArithmeticError
        If it converges too slowly.

    See Also
    --------
    hurwitz_zeta : The same with z = 1.
    polylog : z times the same with a = 1.

    Examples
    --------
    >>> lerchphi(0.5, 2, 1)
    Num('1.1644810529300250118053126403193602174883969496123')
    >>> 2 * polylog(2, 0.5)
    Num('1.1644810529300250118053126403193602174883969496123')
    """
    z, s, a = Num(z), Num(s), Num(a)
    if _is_pole(a):
        raise ValueError("Phi isn't defined for a = 0, -1, -2, ...")
    if z == 1:
        return _hurwitz(s, a)
    if not z:
        return exp(-s * ln(a))
    if abs(z) <= Num("0.85"):
        old = Num.precision
        added = 0
        try:
            for _ in range(4):
                total, size, power = Num(0), Num(0), Num(1)
                tiny = Num(10) ** -(Num.precision + 2)
                n = 0
                if _native:
                    total, size = _native.lerch(z, s, a)
                while not _native:
                    term = power * exp(-s * ln(a + n))
                    total += term
                    size = max(size, abs(term))
                    if abs(term) <= tiny * (abs(total) + tiny) and n > 3 and abs(a + n) > abs(s):
                        break
                    n += 1
                    power *= z
                    if n > 200000:
                        raise ArithmeticError("the Lerch series converges too slowly")
                lost = _digits(_to_int((size / max(abs(total), tiny))._re) + 1)
                if lost <= added + 2:
                    return total
                added = lost + 5
                Num.precision = old + added
        finally:
            Num.precision = old
        return total
    mu = ln(z)
    if abs(mu) >= 2 * Num.pi() * Num("0.95"):
        raise ValueError("lerchphi here is for |z| < 1 or |ln z| < 2 pi")

    integer = s.is_real() and s.is_integer() and s >= 1

    def formula(s_):
        tiny = Num(10) ** -(Num.precision + 2)
        if integer:
            # at s = n the two singular pieces combine into a digamma term
            n = int(s_)
            fact = 1
            for j in range(2, n):
                fact *= j
            total = (digamma(Num(n)) - digamma(a) - ln(-mu)) * mu ** (n - 1) / fact
        else:
            total = gamma(1 - s_) * exp((s_ - 1) * ln(-mu))
        power, kfact, k, quiet = Num(1), 1, 0, 0
        while True:
            if integer and k == int(s_) - 1:
                k += 1
                kfact *= k
                power *= mu
                continue
            term = _hurwitz(s_ - k, a) * power / kfact
            total += term
            if abs(term) <= tiny * (abs(total) + tiny):
                quiet += 1
                if quiet >= 3:
                    break
            else:
                quiet = 0
            k += 1
            kfact *= k
            power *= mu
            if k > 5000:
                raise ArithmeticError("the Lerch expansion converges too slowly")
        return exp(-a * mu) * total
    _em_cache[0] = [s, a, {}, 0]
    try:
        value = formula(s)
    finally:
        _em_cache[0] = None
    if z.is_real() and s.is_real() and a.is_real() and z < 1 and a > 0:
        value = value.real                         # real there; drop rounding noise
    return value


# ---- Stieltjes constants ----
def _log_derivatives(n):
    """The derivatives of f(y) = ln(y)^n / y, one after another: the m-th
    is sum_i c[i] ln(y)^i / y^(m+1), with whole-number c[i]."""
    cur = [0] * n + [1]                    # ln^n y / y
    m = 0
    while True:
        yield cur
        m += 1
        new = [0] * (n + 1)
        for i, c in enumerate(cur):
            if c:
                # d/dy ln^i y / y^m = (i ln^(i-1) y - m ln^i y) / y^(m+1)
                if i:
                    new[i - 1] += c * i
                new[i] -= c * m
        cur = new


def _stieltjes(n, a):
    """gamma_n(a) by Euler-Maclaurin; returns (value, size of the parts)."""
    N = _to_int((Num(Num.precision) * Num("0.4") + 3 * n + 10)._re) + max(0, -_to_int(a.real._re))
    for _ in range(12):
        result = _stieltjes_at(n, a, N)
        if result is not None:
            return result
        N = N * 2
    raise ArithmeticError("stieltjes didn't converge")


def _stieltjes_at(n, a, N):
    d = Num.precision
    tiny = Num(10) ** -(d + 3)
    total, size = Num(0), Num(0)
    for k in range(N):
        y = a + k
        if not y:
            raise ValueError("the Stieltjes constants aren't defined for a = 0, -1, -2, ...")
        L = ln(y)
        term = L ** n / y
        total += term
        size = max(size, abs(total))
    y = a + N
    L = ln(y)
    tail = -L ** (n + 1) / (n + 1) + L ** n / (2 * y)
    total += tail
    size = max(size, abs(tail))
    # - sum_j B_2j/(2j)! f^(2j-1)(N)
    maxj = 4 * d + 100
    derivs = _log_derivatives(n)
    next(derivs)                                  # the 0th: f itself
    powers_L = [Num(1)]
    for i in range(n):
        powers_L.append(powers_L[-1] * L)
    fact = 1
    previous = None
    for j in range(1, maxj):
        m = 2 * j - 1
        fact = fact * (2 * j - 1) * (2 * j) if j > 1 else 2
        num, den = _bernoulli_fraction(2 * j)
        if j > 1:
            next(derivs)                          # skip the even one
        c = next(derivs)                          # the (2j-1)-th
        val = sum((ci * powers_L[i] for i, ci in enumerate(c) if ci), Num(0)) / y ** (m + 1)
        term = Num(num) / (den * fact) * val
        total -= term
        t = abs(term)
        if t <= tiny * (abs(total) + tiny):
            return total, size
        if previous is not None and t > previous and j > 3:
            return None                          # start further out
        previous = t
    return None


@_special_guard
def stieltjes(n, a=1):
    """The Stieltjes constant gamma_n(a).

    Parameters
    ----------
    n : int
        Which one, 0 or more.
    a : number, optional
        The shift, real or complex, as in hurwitz_zeta.

    Returns
    -------
    Num
        The constant.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more, or a is 0 or a negative whole number.

    See Also
    --------
    euler_gamma : The first one.
    hurwitz_zeta : The function they belong to.

    Notes
    -----
    They are what zeta looks like close to s = 1: zeta(s, a) is 1/(s - 1) plus the sum of ``(-1)**n
    gamma_n(a) / n! (s - 1)**n``.

    Examples
    --------
    >>> stieltjes(0)
    Num('0.57721566490153286060651209008240243104215933593992')
    >>> stieltjes(1)
    Num('-0.072815845483676724860586375874901319137736338334338')
    """
    n = _whole_number(n, "stieltjes")
    if n < 0:
        raise ValueError("stieltjes needs n >= 0")
    a = Num(a)
    if _is_pole(a):
        raise ValueError("the Stieltjes constants aren't defined for a = 0, -1, -2, ...")
    old = Num.precision
    added = 0
    try:
        for _ in range(4):
            value, size = _stieltjes(n, a)
            if not value:
                return value
            lost = _log10_size(size) - _log10_size(value)
            if lost <= added + 2:
                return value
            added = lost + 5
            Num.precision = old + added
            a = a + 0
        return value
    finally:
        Num.precision = old
