"""Gamma, beta, polygamma, incomplete gamma and beta, Barnes G and K."""

from ..core.integers import _digits
from ..core.arithmetic import _to_int
from ..core.state import _naming, _proving, _tracing
from ..core.num import Num
from ..core.functions import cos, exp, ln, sin
from ..core.expressions import Expr, _as_expr, _call
from ..core.precision import _is_pole, _log10_size, _special, _whole_number
from ..number_theory.sequences import _bernoulli_fraction
from .splitting import _euler

try:
    from .. import _native
    _native.polygamma
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["gamma", "loggamma", "beta", "polygamma", "digamma", "euler_gamma", "lower_gamma",
           "upper_gamma", "incomplete_beta", "barnes_g", "k_function"]


# ---------------------------------------------------------------------------
# Gamma and related functions
#
# The workhorse is Stirling's series for log Gamma(w), which is very
# accurate once |w| is large: the argument is shifted up with Gamma(z+1) =
# z Gamma(z) until it is, and the series uses exact Bernoulli numbers.
# ---------------------------------------------------------------------------

def _sinpi(z):
    """sin(pi z), accurate even right next to a whole number."""
    n = _to_int((z.real + Num("0.5"))._re) if z.real >= 0 else -_to_int((Num("0.5") - z.real)._re)
    value = sin(Num.pi() * (z - n))
    return -value if n % 2 else value


def _cotpi(z):
    """cot(pi z), accurate right next to a whole number."""
    n = _to_int((z.real + Num("0.5"))._re) if z.real >= 0 else -_to_int((Num("0.5") - z.real)._re)
    w = Num.pi() * (z - n)
    return cos(w) / sin(w)


def _shift_for(z, extra=0):
    """How far to shift z up so that Stirling-type series are accurate."""
    r = Num(Num.precision) * Num("0.4") + 10 + extra
    return max(0, _to_int((r - z.real)._re) + 1)


def _stirling(w):
    """log Gamma(w) for Re w large, by Stirling's series."""
    total = (w - Num("0.5")) * ln(w) - w + ln(2 * Num.pi()) / 2
    tiny = Num(10) ** -(Num.precision + 2) * (abs(total) + 1)
    w2 = w * w
    power = w
    k = 1
    while True:
        a, b = _bernoulli_fraction(2 * k)
        term = Num(a) / (b * 2 * k * (2 * k - 1)) / power
        total += term
        if abs(term) <= tiny:
            return total
        power *= w2
        k += 1
        if k > 4 * Num.precision + 50:
            return total


def _loggamma_right(z):
    """log Gamma(z) for Re z > 0, with the branch that is continuous there."""
    if _native:
        return _native.log_gamma(z)
    N = _shift_for(z, 2 * _digits(_to_int(abs(z)._re) + 1))
    total = _stirling(z + N)
    for k in range(N):
        total -= ln(z + k)
    return total


def _gamma_right(z):
    """Gamma(z) for Re z > 0."""
    return _native.gamma(z) if _native else exp(_loggamma_right(z))


@_special
def loggamma(z):
    """The logarithm of the gamma function.

    Parameters
    ----------
    z : number
        A number with a positive real part.

    Returns
    -------
    Num
        log(Gamma(z)), without jumps. For real z it is the ordinary logarithm.

    Raises
    ------
    ValueError
        If the real part of z isn't positive.

    See Also
    --------
    gamma : The gamma function itself.

    Notes
    -----
    For complex z it can differ from ln(gamma(z)) by a multiple of 2 pi i, because it doesn't jump.

    Examples
    --------
    >>> loggamma(100)
    359.13420536957539877604401046028690961262171808563
    >>> loggamma(10**6)
    12815504.569147611659976971785017113153687975196215
    """
    z = Num(z)
    if _is_pole(z):
        raise ValueError(f"Gamma has a pole at {z}")
    if z.real <= 0:
        raise ValueError("loggamma here is for Re z > 0; use ln(gamma(z)) otherwise")
    if z == 1 or z == 2:
        return Num(0)
    Num.precision += _digits(_to_int(abs(z)._re) + 1)
    return _loggamma_right(z)


@_special
def gamma(z):
    """The gamma function, which extends the factorial to all numbers.

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        Gamma(z).

    Raises
    ------
    ValueError
        If z is 0 or a negative whole number, where it is infinite.

    See Also
    --------
    factorial : factorial(n) is gamma(n + 1).
    loggamma : The logarithm, for large z.
    digamma : The derivative of the logarithm.

    Notes
    -----
    Gamma(n) is (n - 1)! for whole n, and Gamma(z + 1) = z Gamma(z) for all z. For a positive real
    part, it is the integral of ``t**(z - 1) e**(-t)`` over t from 0 to infinity.

    Examples
    --------
    >>> gamma(5)
    24
    >>> gamma(0.5)
    1.7724538509055160272981674833411451827975494561224
    >>> gamma(1 + I)
    0.49801566811835604271369111746219809195296296758765 - 0.15494982830181068512495513048388660519587965207932i
    """
    z = Num(z)
    if _is_pole(z):
        raise ValueError(f"Gamma has a pole at {z}")
    if z.is_real() and z.is_integer() and z <= 3000:
        result = 1
        for k in range(2, int(z)):
            result *= k
        return Num(result)
    if z.real < Num("0.5"):                    # reflection
        return Num.pi() / (_sinpi(z) * gamma(1 - z))
    big = abs(z) * ln(abs(z) + 2)
    Num.precision += _digits(_to_int(big._re) + 1)
    return _gamma_right(z)


@_special
def beta(a, b):
    """The beta function B(a, b).

    Parameters
    ----------
    a, b : number
        Real or complex numbers.

    Returns
    -------
    Num
        Gamma(a) Gamma(b) / Gamma(a + b).

    Raises
    ------
    ValueError
        If a or b is 0 or a negative whole number.

    See Also
    --------
    incomplete_beta : The integral up to x.
    beta_pdf : The probability distribution.

    Notes
    -----
    If a and b have positive real parts, it is the integral of ``t**(a - 1) (1 - t)**(b - 1)`` over
    t from 0 to 1.

    Examples
    --------
    >>> beta(2, 3)
    0.083333333333333333333333333333333333333333333333333
    >>> beta(0.5, 0.5)
    3.1415926535897932384626433832795028841971693993751
    """
    a, b = Num(a), Num(b)
    if _is_pole(a + b) and not (_is_pole(a) or _is_pole(b)):
        return Num(0)
    return gamma(a) * gamma(b) / gamma(a + b)


@_special
def polygamma(m, z):
    """The polygamma function: a derivative of log(Gamma).

    Parameters
    ----------
    m : int
        Which one, 0 or more.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The (m + 1)-th derivative of log(Gamma(z)).

    Raises
    ------
    ValueError
        If m isn't a whole number of 0 or more, or z is 0 or a negative whole number.

    See Also
    --------
    digamma : The same as m = 0.
    hurwitz_zeta : Gives the same numbers for m of 1 or more, up to a factor.

    Examples
    --------
    >>> polygamma(1, 1)
    1.6449340668482264364724151666460251892189499012068
    >>> pi()**2 / 6
    1.6449340668482264364724151666460251892189499012068
    """
    m = _whole_number(m, "polygamma")
    if m < 0:
        raise ValueError("polygamma needs m >= 0")
    z = Num(z)
    if _is_pole(z):
        raise ValueError(f"polygamma has a pole at {z}")
    if m == 0 and z.real < Num("0.5"):         # reflection for digamma
        return polygamma(0, 1 - z) - Num.pi() * _cotpi(z)
    if _native and z.is_real() and z > 0 and m <= 20:
        return _native.polygamma(m, z)
    N = _shift_for(z, m)
    w = z + N
    fact = [1]
    for k in range(1, 2 * m + 4 * Num.precision + 200):
        fact.append(fact[-1] * k)
    sign = -1 if m % 2 == 0 else 1             # (-1)**(m+1)
    if m == 0:
        total = ln(w) - 1 / (2 * w)
    else:
        total = sign * (Num(fact[m - 1]) / w ** m + Num(fact[m]) / (2 * w ** (m + 1)))
    tiny = Num(10) ** -(Num.precision + 2) * (abs(total) + Num(10) ** -Num.precision)
    w2 = w * w
    power = w ** (m + 2)
    k = 1
    while k < 4 * Num.precision + 100:
        a, b = _bernoulli_fraction(2 * k)
        if m == 0:
            term = -Num(a) / (b * 2 * k) / w ** (2 * k)
        else:
            term = sign * Num(a) * fact[2 * k + m - 1] / (b * fact[2 * k]) / power
        total += term
        if abs(term) <= tiny:
            break
        power *= w2
        k += 1
    # back down: psi^(m)(z) = psi^(m)(z + 1) - (-1)**m m! / z**(m+1)
    step = Num(fact[m]) * (1 if m % 2 == 0 else -1)
    for j in range(N):
        total -= step / (z + j) ** (m + 1)
    return total


def digamma(z):
    """The digamma function psi(z), which is Gamma'(z) / Gamma(z).

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        psi(z).

    Raises
    ------
    ValueError
        If z is 0 or a negative whole number.

    See Also
    --------
    polygamma : Its derivatives.
    harmonic : Harmonic numbers are digamma(n + 1) + euler_gamma().

    Examples
    --------
    >>> digamma(1)
    -0.57721566490153286060651209008240243104215933593992
    >>> digamma(5)
    1.5061176684318004727268212432509309022911739973934
    """
    if _naming[0] and _tracing[0] and _as_expr(z) is not None:
        return _call("digamma", _as_expr(z))
    return polygamma(0, z)


def euler_gamma():
    """Euler's constant, 0.5772156649...

    Returns
    -------
    Num
        The constant.

    See Also
    --------
    harmonic : 1 + 1/2 + ... + 1/n is about ln(n) plus this.
    stieltjes : Constants that come after this one.

    Examples
    --------
    >>> euler_gamma()
    0.57721566490153286060651209008240243104215933593992
    """
    if _naming[0] and _tracing[0]:
        return Expr("euler_gamma")
    return -polygamma(0, 1) if _proving[0] else _euler()


# ---- incomplete gamma ----
def _lower_series(s, x):
    """gamma(s, x) by its power series."""
    if _native:
        total, _ = _native.hypergeometric([Num(1)], [s + 1], x, 100000)
        return exp(s * ln(x) - x) * total / s
    total, term, k = Num(0), 1 / s, 0
    tiny = Num(10) ** -(Num.precision + 2)
    while True:
        total += term
        k += 1
        term = term * x / (s + k)
        if abs(term) <= tiny * abs(total):
            break
        if k > 100000:
            raise ArithmeticError("the incomplete gamma series isn't converging")
    return exp(s * ln(x) - x) * total


def _above_small(s, x):
    """Can the series below x give what is above it, with a few more digits? For real numbers that is faster than the fraction."""
    return _native and s.is_real() and x.is_real() and s > Num("0.01") and 0 < x < 2 * Num.precision and x < 50 * s + 200


def _above_by_series(s, x):
    """Gamma(s, x) for positive numbers, as Gamma(s) minus the series."""
    old = Num.precision
    try:
        Num.precision += _to_int((x * Num("0.45") + 10)._re)
        while True:
            whole = gamma(s)
            rest = whole - _lower_series(s, x)
            if rest > 0 and _log10_size(whole) - _log10_size(rest) + 3 <= Num.precision - old:
                return rest
            Num.precision += old + 20
    finally:
        Num.precision = old


def _upper_fraction(s, x):
    """Gamma(s, x) by its continued fraction (modified Lentz)."""
    if _above_small(s, x):
        return _above_by_series(s, x)
    if _native:
        return exp(s * ln(x) - x) / _native.gamma_fraction(s, x)
    tiny = Num(10) ** -(2 * Num.precision)
    eps = Num(10) ** -(Num.precision + 2)
    b = x + 1 - s
    f = b if b else tiny
    C, D = f, Num(0)
    i = 1
    while True:
        a = -i * (i - s)
        b = b + 2
        D = b + a * D
        D = 1 / (D if D else tiny)
        C = b + a / (C if C else tiny)
        delta = C * D
        f *= delta
        if abs(delta - 1) <= eps:
            break
        i += 1
        if i > 100000:
            raise ArithmeticError("the incomplete gamma fraction isn't converging")
    return exp(s * ln(x) - x) / f


def _use_fraction(s, x):
    return x.is_real() and x > 0 and x > s.real + 1 or (not x.is_real() and abs(x) > abs(s) + 5)


@_special
def lower_gamma(s, x, regularized=False):
    """The lower incomplete gamma function.

    Parameters
    ----------
    s : number
        A real or complex number.
    x : number
        Where the integral stops, real or complex.
    regularized : bool, optional
        If True, it is divided by Gamma(s). That is often written P(s, x).

    Returns
    -------
    Num
        The integral of ``t**(s - 1) e**(-t)`` over t from 0 to x.

    Raises
    ------
    ValueError
        If s is 0 or a negative whole number.

    See Also
    --------
    upper_gamma : The rest of the integral.
    gamma : The whole integral.

    Examples
    --------
    >>> lower_gamma(2, 3)
    0.80085172652854422808263033739975289347320163124631
    >>> lower_gamma(2, 3, regularized=True) + upper_gamma(2, 3, regularized=True)
    1
    """
    s, x = Num(s), Num(x)
    if _is_pole(s):
        raise ValueError("the lower incomplete gamma function is infinite when s is 0, -1, -2, ...")
    if not x:
        return Num(0)
    if _use_fraction(s, x):
        result = gamma(s) - _upper_fraction(s, x)
    else:
        result = _lower_series(s, x)
    return result / gamma(s) if regularized else result


@_special
def upper_gamma(s, x, regularized=False):
    """The upper incomplete gamma function.

    Parameters
    ----------
    s : number
        A real or complex number.
    x : number
        Where the integral starts, real or complex.
    regularized : bool, optional
        If True, it is divided by Gamma(s). That is often written Q(s, x).

    Returns
    -------
    Num
        The integral of ``t**(s - 1) e**(-t)`` over t from x to infinity.

    Raises
    ------
    ValueError
        If x is 0 and the real part of s is 0 or less.

    See Also
    --------
    lower_gamma : The other part of the integral.
    e1 : The same as upper_gamma(0, x).

    Examples
    --------
    >>> upper_gamma(2, 3)
    0.19914827347145577191736966260024710652679836875369
    >>> upper_gamma(0, 1)
    0.21938393439552027367716377546012164903104729340691
    """
    s, x = Num(s), Num(x)
    if not x:
        if s.real <= 0:
            raise ValueError("the upper incomplete gamma function is infinite at x = 0 when Re s <= 0")
        return Num(1) if regularized else gamma(s)
    if _is_pole(s):
        # recurrence down from Gamma(0, x) = E1(x)
        if regularized:
            return Num(0)
        if _use_fraction(Num(0), x):
            value = _upper_fraction(Num(0), x)
        else:
            value, term, k = -euler_gamma() - ln(x), Num(1), 1
            tiny = Num(10) ** -(Num.precision + 2)
            while True:
                term = term * -x / k
                piece = term / k
                value -= piece
                if abs(piece) <= tiny * (abs(value) + 1):
                    break
                k += 1
        for k in range(0, _to_int(s._re), -1):       # s = 0 -> -1 -> ...
            q = Num(k - 1)
            value = (value - exp(q * ln(x) - x)) / q
        return value
    if _use_fraction(s, x):
        result = _upper_fraction(s, x)
    else:
        result = gamma(s) - _lower_series(s, x)
    return result / gamma(s) if regularized else result


# ---- incomplete beta ----
def _beta_fraction(a, b, x):
    if (a + b) * x <= (a + 1) * Num(10) ** -10:
        # For a tiny x the fraction can hover around its value without settling.
        # It equals 2F1(a + b, 1; a + 1; x), whose series is then very quick.
        total, term, k = Num(1), Num(1), 0
        while term > Num(10) ** -(Num.precision + 2):
            term = term * (a + b + k) * x / (a + 1 + k)
            total += term
            k += 1
        return total
    if _native:
        if a > 0 and b > 0 and x < Num("0.7"):      # 2F1(a + b, 1; a + 1; x), where nothing cancels
            return _native.hypergeometric([a + b, Num(1)], [a + 1], x, 10**6)[0]
        return _native.beta_fraction(a, b, x)
    tiny = Num(10) ** -(2 * Num.precision)
    eps = Num(10) ** -(Num.precision + 2)
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = Num(1), 1 - qab * x / qap
    d = 1 / (d if d else tiny)
    h = d
    m = 1
    while True:
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if d else tiny)
        c = 1 + aa / (c if c else tiny)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if d else tiny)
        c = 1 + aa / (c if c else tiny)
        delta = d * c
        h *= delta
        if abs(delta - 1) <= eps:
            return h
        m += 1
        if m > 100000:
            raise ArithmeticError("the incomplete beta fraction isn't converging")


@_special
def incomplete_beta(x, a, b, regularized=False):
    """The incomplete beta function.

    Parameters
    ----------
    x : number
        Where the integral stops, from 0 to 1.
    a, b : number
        Positive real numbers.
    regularized : bool, optional
        If True, it is divided by beta(a, b). That is often written I_x(a, b).

    Returns
    -------
    Num
        The integral of ``t**(a - 1) (1 - t)**(b - 1)`` over t from 0 to x.

    Raises
    ------
    ValueError
        If x isn't from 0 to 1, or a or b isn't positive.

    See Also
    --------
    beta : The whole integral.

    Examples
    --------
    >>> incomplete_beta(0.5, 2, 3)
    0.057291666666666666666666666666666666666666666666667
    >>> incomplete_beta(0.5, 2, 3, regularized=True)
    0.6875
    """
    x, a, b = Num(x), Num(a), Num(b)
    if not (x.is_real() and a.is_real() and b.is_real()):
        raise ValueError("incomplete_beta needs real x, a, b")
    if not (0 <= x <= 1):
        raise ValueError("x must be between 0 and 1")
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    B = beta(a, b)
    if x == 0:
        return Num(0)
    if x == 1:
        return Num(1) if regularized else B
    front = exp(a * ln(x) + b * ln(1 - x)) / B
    if x < (a + 1) / (a + b + 2):
        I_ = front * _beta_fraction(a, b, x) / a
    else:
        I_ = 1 - front * _beta_fraction(b, a, 1 - x) / b
    return I_ if regularized else I_ * B


# ---- Barnes G and the K function ----
_glaisher_cache = {}


def _log_glaisher():
    """ln A, the Glaisher-Kinkelin constant, from the expansion of
    ln(1**1 2**2 ... n**n) for a large n."""
    key = Num.precision
    if key in _glaisher_cache:
        return _glaisher_cache[key]
    n = _to_int((Num(Num.precision) * Num("0.4") + 10)._re) + 1
    N = Num(n)
    log_h = sum((k * ln(Num(k)) for k in range(2, n + 1)), Num(0))
    value = log_h - ((N * N / 2 + N / 2 + Num(1) / 12) * ln(N) - N * N / 4)
    tiny = Num(10) ** -(Num.precision + 2)
    power = N * N
    k = 2
    while True:
        a, b = _bernoulli_fraction(2 * k)
        term = Num(a) / (b * (2 * k) * (2 * k - 1) * (2 * k - 2)) / power
        value += term
        if abs(term) <= tiny:
            break
        power *= N * N
        k += 1
    _glaisher_cache[key] = value
    return value


def _log_barnes_asymptotic(w):
    """ln G(w + 1) for Re w large."""
    lw = ln(w)
    total = ((w * w / 2 - Num(1) / 12) * lw - 3 * w * w / 4 + w / 2 * ln(2 * Num.pi())
             + Num(1) / 12 - _log_glaisher())
    tiny = Num(10) ** -(Num.precision + 2) * (abs(total) + 1)
    w2 = w * w
    power = w2
    k = 1
    while True:
        a, b = _bernoulli_fraction(2 * k + 2)
        term = Num(a) / (b * 4 * k * (k + 1)) / power
        total += term
        if abs(term) <= tiny:
            return total
        power *= w2
        k += 1


@_special
def barnes_g(z):
    """The Barnes G function: a product of gamma functions.

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        G(z).

    See Also
    --------
    k_function : A related product.
    glaisher_constant : A constant that appears in it.

    Notes
    -----
    G(1) = 1 and G(z + 1) = Gamma(z) G(z). So for whole n, G(n) is 0! 1! 2! ... (n - 2)!. It is 0 at
    0, -1, -2, ...

    Examples
    --------
    >>> barnes_g(6)
    288
    >>> 1 * 1 * 2 * 6 * 24
    288
    >>> barnes_g(0.5)
    0.60324428120944620619142922453470207988300342038946
    """
    z = Num(z)
    if _is_pole(z):
        return Num(0)
    if z.is_real() and z.is_integer() and z <= 500:
        result, fact = 1, 1
        for k in range(1, int(z) - 1):
            fact *= k
            result *= fact
        return Num(result)
    Num.precision += 2 * _digits(_to_int(abs(z)._re) + 1)
    N = _shift_for(z)
    # G(z) = G(z + N) / (Gamma(z)**N * prod_{j=0}^{N-2} (z + j)**(N-1-j))
    big = exp(_log_barnes_asymptotic(z + N - 1))
    bottom = gamma(z) ** N
    for j in range(N - 1):
        bottom *= (z + j) ** (N - 1 - j)
    return big / bottom


@_special
def k_function(z):
    """The K function, or hyperfactorial.

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        K(z).

    See Also
    --------
    barnes_g : A related product.
    hyperfactorial : The same, one step on, and exact for whole numbers.

    Notes
    -----
    K(1) = 1 and ``K(z + 1) = z**z K(z)``. So for whole n, K(n + 1) is ``1**1 2**2 3**3 ... n**n``.

    Examples
    --------
    >>> k_function(4)
    108
    >>> 1**1 * 2**2 * 3**3
    108
    """
    z = Num(z)
    if z.is_real() and z.is_integer() and 1 <= z <= 500:
        result = 1
        for k in range(1, int(z)):
            result *= k ** k
        return Num(result)
    Num.precision += 2 * _digits(_to_int(abs(z)._re) + 1)
    if z.real < 1:                             # K(z) = K(z + 1) / z**z
        if not z:
            return Num(1)
        return k_function(z + 1) / exp(z * ln(z))
    return exp((z - 1) * _loggamma_right(z)) / barnes_g(z)


def _rgamma(z):
    """1 / Gamma(z), which is 0 at the poles of Gamma."""
    return Num(0) if _is_pole(z) else 1 / gamma(z)
