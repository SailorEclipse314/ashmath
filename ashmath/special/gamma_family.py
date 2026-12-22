"""Gamma, beta, polygamma, incomplete gamma and beta, Barnes G and K."""

from ..core.integers import _digits
from ..core.arithmetic import _to_int
from ..core.state import _naming, _tracing
from ..core.num import Num
from ..core.functions import cos, exp, ln, sin
from ..core.expressions import Expr, _as_expr, _call
from ..core.precision import _is_pole, _special, _whole_number
from ..number_theory.sequences import _bernoulli_fraction

try:
    from .. import _native
    _native.hypergeometric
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
    """log Gamma(z) (for Re z > 0, the branch continuous there; for
    positive real z, the ordinary real logarithm)."""
    z = Num(z)
    if _is_pole(z):
        raise ValueError(f"Gamma has a pole at {z}")
    if z.real <= 0:
        raise ValueError("loggamma here is for Re z > 0; use ln(gamma(z)) otherwise")
    Num.precision += _digits(_to_int(abs(z)._re) + 1)
    return _loggamma_right(z)


@_special
def gamma(z):
    """The gamma function Gamma(z) (real or complex z): Gamma(n) = (n-1)!.

        gamma(5)        # 24
        gamma(0.5)      # sqrt(pi)
        gamma(1 + I)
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
    """The beta function B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b)."""
    a, b = Num(a), Num(b)
    if _is_pole(a + b) and not (_is_pole(a) or _is_pole(b)):
        return Num(0)
    return gamma(a) * gamma(b) / gamma(a + b)


@_special
def polygamma(m, z):
    """The polygamma function psi^(m)(z), the (m+1)-th derivative of
    log Gamma. m = 0 is the digamma function.

        polygamma(0, 1)      # -0.5772156649... (minus Euler's constant)
        polygamma(1, 1)      # pi**2 / 6
    """
    m = _whole_number(m, "polygamma")
    if m < 0:
        raise ValueError("polygamma needs m >= 0")
    z = Num(z)
    if _is_pole(z):
        raise ValueError(f"polygamma has a pole at {z}")
    if m == 0 and z.real < Num("0.5"):         # reflection for digamma
        return polygamma(0, 1 - z) - Num.pi() * _cotpi(z)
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
    """The digamma function psi(z) = Gamma'(z) / Gamma(z)."""
    if _naming[0] and _tracing[0] and _as_expr(z) is not None:
        return _call("digamma", _as_expr(z))
    return polygamma(0, z)


def euler_gamma():
    """Euler's constant gamma = 0.5772156649..."""
    if _naming[0] and _tracing[0]:
        return Expr("euler_gamma")
    return -polygamma(0, 1)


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


def _upper_fraction(s, x):
    """Gamma(s, x) by its continued fraction (modified Lentz)."""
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
    """The lower incomplete gamma function: the integral of t**(s-1) e**(-t)
    from 0 to x. regularized=True divides by Gamma(s) (giving P(s, x))."""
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
    """The upper incomplete gamma function: the integral of t**(s-1) e**(-t)
    from x to infinity. regularized=True divides by Gamma(s) (giving Q(s, x))."""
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
    """The incomplete beta function: the integral of t**(a-1) (1-t)**(b-1)
    from 0 to x, for 0 <= x <= 1 and real a, b > 0. regularized=True
    divides by B(a, b) (giving I_x(a, b))."""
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
    """The Barnes G function: G(1) = 1 and G(z + 1) = Gamma(z) G(z), so
    G(n) = 0! 1! 2! ... (n-2)! for whole n. It is 0 at 0, -1, -2, ..."""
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
    """The K function (hyperfactorial): K(n + 1) = 1**1 2**2 ... n**n, and
    K(z + 1) = z**z K(z) in general."""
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
