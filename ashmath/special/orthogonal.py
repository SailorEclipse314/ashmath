"""Orthogonal polynomials, associated Legendre functions, spherical harmonics."""

from ..core.integers import _digits
from ..core.num import I, Num
from ..core.functions import cos, exp, ln, sin, sqrt
from ..core.precision import (
    _asym_series, _big_cutoff, _is_pole, _limit_in_order, _special_guard, _with_digits)
from ..core.slopes import _slopes_too
from ..core.polynomial import Polynomial, _Q
from .gamma_family import gamma, _rgamma, _sinpi
from .hypergeometric import hyp1f1, hyp2f1

__all__ = ["legendre", "chebyt", "chebyu", "hermite", "laguerre", "jacobi", "gegenbauer",
           "legenp", "legenq", "spherharm"]


# ---------------------------------------------------------------------------
# Orthogonal polynomials, associated Legendre functions, spherical harmonics
# and Gaussian quadrature rules
# ---------------------------------------------------------------------------

def _poly_from_recurrence(first, second, step, n, var="x"):
    """Exact coefficient lists by a three-term recurrence:
    P_{k+1} = (A_k x + B_k) P_k - C_k P_(k-1), step(k) gives (A_k, B_k, C_k)."""
    if n == 0:
        return first
    prev, cur = first, second
    for k in range(1, n):
        A, B, C = step(k)
        new = [_Q(0)] * (len(cur) + 1)
        for i, a in enumerate(cur):
            new[i + 1] = new[i + 1] + A * a
            new[i] = new[i] + B * a
        for i, a in enumerate(prev):
            new[i] = new[i] - C * a
        prev, cur = cur, new
    return cur


def _recurrence_value(x, p0, p1, step, n):
    """Evaluate the same recurrence numerically, with guard digits."""
    if n == 0:
        return p0
    prev, cur = p0, p1
    for k in range(1, n):
        A, B, C = step(k)
        prev, cur = cur, (A * x + B) * cur - C * prev
    return cur


def _whole_n(n):
    n = Num(n)
    return n.is_real() and n.is_integer()


def _check_degree(n):
    if not _whole_n(n) or Num(n) < 0:
        raise ValueError("without x, n must be a whole number 0, 1, 2, ... (giving the polynomial)")
    return int(Num(n))


def _numeric(fn):
    """Guard digits for the numeric orthogonal-polynomial evaluations."""
    def inner(*args):
        old = Num.precision
        Num.precision = old + 15
        try:
            result = fn(*args)
        finally:
            Num.precision = old
        return result + 0
    return inner


def _poly_guard(n):
    return _digits(abs(int(n)) + 1) + 5


def _hyp2f1_reg(a, b, c, w):
    """2F1(a, b; c; w) / Gamma(c), also when c = 0, -1, -2, ..."""
    if _is_pole(c):
        m = 1 - int(c)
        front = Num(1)
        for j in range(m):
            front *= (a + j) * (b + j)
        fact = 1
        for j in range(2, m + 1):
            fact *= j
        if not front:
            return Num(0)
        return front * w ** m / fact * hyp2f1(a + m, b + m, m + 1, w)
    return hyp2f1(a, b, c, w) * _rgamma(c)


# ---- Legendre ----
def _legendre_step(k):
    return _Q(2 * k + 1, k + 1), _Q(0), _Q(k, k + 1)


@_numeric
def _legendre_value(n, x):
    if _whole_n(n):
        n = int(n)
        if n < 0:
            n = -n - 1
        Num.precision += _poly_guard(n)
        step = lambda k: (Num(2 * k + 1) / (k + 1), 0, Num(k) / (k + 1))
        return _recurrence_value(x, Num(1), x, step, n)
    return hyp2f1(-n, n + 1, 1, (1 - x) / 2)


@_slopes_too
def legendre(n, x=None):
    """The Legendre polynomial P_n.

    Parameters
    ----------
    n : number
        The degree. With x it can be any real or complex number, and without it a whole number
        of 0 or more.
    x : number, optional
        Where to work it out, real or complex.

    Returns
    -------
    Polynomial or Num
        The polynomial, or its value if you give x.

    Raises
    ------
    ValueError
        If you don't give x and n isn't a whole number of 0 or more.

    See Also
    --------
    legenp : The associated functions.
    jacobi : A more general family.

    Notes
    -----
    They are orthogonal on -1 to 1: the integral of P_m P_n is 0 if m and n differ. P_n(1) is 1.

    Examples
    --------
    >>> legendre(3)
    (5*x**3 - 3*x)/2
    >>> legendre(3, 0.5)
    Num('-0.4375')
    """
    if x is None:
        n = _check_degree(n)
        c = _poly_from_recurrence([_Q(1)], [_Q(0), _Q(1)], _legendre_step, n)
        return Polynomial(c, _evaluate=lambda x: legendre(n, x))
    return _legendre_value(Num(n), Num(x))


# ---- Chebyshev ----
@_numeric
def _cheby_value(n, x, kind):
    if _whole_n(n):
        n = int(n)
        if kind == 1 and n < 0:
            n = -n
        if kind == 2 and n < 0:
            if n == -1:
                return Num(0)
            return -_cheby_value(Num(-n - 2), x, 2)
        Num.precision += _poly_guard(n)
        step = lambda k: (2, 0, 1)
        return _recurrence_value(x, Num(1), x if kind == 1 else 2 * x, step, n)
    if kind == 1:
        return hyp2f1(-n, n, Num(1) / 2, (1 - x) / 2)
    return (n + 1) * hyp2f1(-n, n + 2, Num(3) / 2, (1 - x) / 2)


@_slopes_too
def chebyt(n, x=None):
    """The Chebyshev polynomial of the first kind T_n.

    Parameters
    ----------
    n : number
        The degree. With x it can be any real or complex number, and without it a whole number
        of 0 or more.
    x : number, optional
        Where to work it out, real or complex.

    Returns
    -------
    Polynomial or Num
        The polynomial, or its value if you give x.

    Raises
    ------
    ValueError
        If you don't give x and n isn't a whole number of 0 or more.

    See Also
    --------
    chebyu : The second kind.

    Notes
    -----
    T_n(cos(t)) = cos(n t).

    Examples
    --------
    >>> chebyt(3)
    4*x**3 - 3*x
    >>> chebyt(3, 0.5)
    Num('-1')
    """
    if x is None:
        n = _check_degree(n)
        c = _poly_from_recurrence([_Q(1)], [_Q(0), _Q(1)], lambda k: (_Q(2), _Q(0), _Q(1)), n)
        return Polynomial(c, _evaluate=lambda x: chebyt(n, x))
    return _cheby_value(Num(n), Num(x), 1)


@_slopes_too
def chebyu(n, x=None):
    """The Chebyshev polynomial of the second kind U_n.

    Parameters
    ----------
    n : number
        The degree. With x it can be any real or complex number, and without it a whole number
        of 0 or more.
    x : number, optional
        Where to work it out, real or complex.

    Returns
    -------
    Polynomial or Num
        The polynomial, or its value if you give x.

    Raises
    ------
    ValueError
        If you don't give x and n isn't a whole number of 0 or more.

    See Also
    --------
    chebyt : The first kind.

    Notes
    -----
    U_n(cos(t)) = sin((n + 1) t) / sin(t).

    Examples
    --------
    >>> chebyu(3)
    8*x**3 - 4*x
    """
    if x is None:
        n = _check_degree(n)
        c = _poly_from_recurrence([_Q(1)], [_Q(0), _Q(2)], lambda k: (_Q(2), _Q(0), _Q(1)), n)
        return Polynomial(c, _evaluate=lambda x: chebyu(n, x))
    return _cheby_value(Num(n), Num(x), 2)


# ---- Hermite ----
@_numeric
def _hermite_value(n, z):
    if _whole_n(n) and n >= 0:
        n = int(n)
        Num.precision += _poly_guard(n)
        step = lambda k: (2, 0, 2 * k)
        return _recurrence_value(z, Num(1), 2 * z, step, n)
    # general n: H_n(z) = 2^n sqrt(pi) [1F1(-n/2; 1/2; z^2)/Gamma((1-n)/2)
    #                                   - 2z 1F1((1-n)/2; 3/2; z^2)/Gamma(-n/2)]
    z2 = z * z
    if z.real > 0 and abs(z2) > _big_cutoff() and abs(z.imag) < z.real:
        # H_n(z) = (2z)^n 2F0(-n/2, (1-n)/2;; -1/z^2), an asymptotic series
        w = -1 / z2
        total = _asym_series(lambda k: (-n / 2 + k - 1) * ((1 - n) / 2 + k - 1) / k * w)
        if total is not None:
            return exp(n * ln(2 * z)) * total
    extra = abs(z2) * Num("0.87") + 5

    def work(n, z):
        z2 = z * z
        a = hyp1f1(-n / 2, Num(1) / 2, z2) * _rgamma((1 - n) / 2)
        b = 2 * z * hyp1f1((1 - n) / 2, Num(3) / 2, z2) * _rgamma(-n / 2)
        return exp(n * ln(Num(2))) * sqrt(Num.pi()) * (a - b)
    return _with_digits(extra, work, n, z)


@_slopes_too
def hermite(n, x=None):
    """The Hermite polynomial H_n, as used in physics.

    Parameters
    ----------
    n : number
        The degree. With x it can be any real or complex number, and without it a whole number
        of 0 or more.
    x : number, optional
        Where to work it out, real or complex.

    Returns
    -------
    Polynomial or Num
        The polynomial, or its value if you give x.

    Raises
    ------
    ValueError
        If you don't give x and n isn't a whole number of 0 or more.

    See Also
    --------
    laguerre : Another family.

    Notes
    -----
    They are orthogonal with weight ``e**(-x**2)`` on the whole line, and describe a quantum
    harmonic oscillator. In statistics another version is used, where the first coefficient is 1.

    Examples
    --------
    >>> hermite(3)
    8*x**3 - 12*x
    >>> hermite(3, 2)
    Num('40')
    """
    if x is None:
        n = _check_degree(n)
        c = _poly_from_recurrence([_Q(1)], [_Q(0), _Q(2)], lambda k: (_Q(2), _Q(0), _Q(2 * k)), n)
        return Polynomial(c, _evaluate=lambda x: hermite(n, x))
    return _hermite_value(Num(n), Num(x))


# ---- Laguerre ----
@_numeric
def _laguerre_value(n, a, x):
    if _whole_n(n) and n >= 0:
        n = int(n)
        Num.precision += _poly_guard(n)
        step = lambda k: (Num(-1) / (k + 1), (2 * k + 1 + a) / (k + 1), (k + a) / (k + 1))
        return _recurrence_value(x, Num(1), 1 + a - x, step, n)
    # binomial(n + a, n) 1F1(-n; a + 1; x)
    front = gamma(n + a + 1) * _rgamma(n + 1)
    if _is_pole(a + 1):                          # the series starts at x**k
        k = -int(a)
        for j in range(k):
            front *= (j - n) * x / (j + 1)
        return front * hyp1f1(k - n, k + 1, x)
    return front * _rgamma(a + 1) * hyp1f1(-n, a + 1, x)


@_slopes_too
def laguerre(n, a=0, x=None):
    """The Laguerre polynomial L_n, or the generalized one with a.

    Parameters
    ----------
    n : number
        The degree. With x it can be any real or complex number, and without it a whole number
        of 0 or more.
    a : number, optional
        The parameter. 0 gives the ordinary Laguerre polynomial.
    x : number, optional
        Where to work it out, real or complex. It comes after a: laguerre(2, 0, 1).

    Returns
    -------
    Polynomial or Num
        The polynomial, or its value if you give x.

    Raises
    ------
    ValueError
        If you don't give x and n isn't a whole number of 0 or more.

    See Also
    --------
    hermite : Another family.

    Notes
    -----
    They are orthogonal with weight ``x**a e**(-x)`` from 0 to infinity, and describe the hydrogen
    atom.

    Examples
    --------
    >>> laguerre(2)
    (x**2 - 4*x + 2)/2
    >>> laguerre(2, 1)
    (x**2 - 6*x + 6)/2
    >>> laguerre(2, 0, 1)
    Num('-0.5')
    """
    if x is None:
        n = _check_degree(n)
        A = _Q.of(a)
        step = lambda k: (_Q(-1, k + 1), (A + 2 * k + 1) / (k + 1), (A + k) / (k + 1))
        c = _poly_from_recurrence([_Q(1)], [A + 1, _Q(-1)], step, n)
        return Polynomial(c, _evaluate=lambda x: laguerre(n, a, x))
    return _laguerre_value(Num(n), Num(a), Num(x))


# ---- Jacobi ----
def _jacobi_sum_coeffs(n, a, b):
    """P_n^(a,b) = sum_k c_k ((1-x)/2)^k with
    c_k = (-n)_k (1+a+b+n)_k (a+k+1)_(n-k) / (n! k!)  (never 0/0)."""
    fact_n = 1
    for j in range(2, n + 1):
        fact_n *= j
    coeffs = []
    for k in range(n + 1):
        t = 1
        for j in range(k):
            t = t * (-n + j) * (1 + a + b + n + j)
        for j in range(n - k):
            t = t * (a + k + 1 + j)
        fk = 1
        for j in range(2, k + 1):
            fk *= j
        coeffs.append(t / (fact_n * fk))
    return coeffs


@_numeric
def _jacobi_value(n, a, b, x):
    if _whole_n(n) and n >= 0:
        n = int(n)
        degenerate = any(not (2 * k + a + b) or not (k + a + b + 1) for k in range(1, n + 1)) \
            or not (a + b + 2)
        if not degenerate:
            Num.precision += _poly_guard(n)

            def step(k):
                s = 2 * k + a + b
                den = 2 * (k + 1) * (k + a + b + 1) * s
                A = (s + 1) * (s + 2) * s / den
                B = (s + 1) * (a * a - b * b) / den
                C = 2 * (k + a) * (k + b) * (s + 2) / den
                return A, B, C
            p1 = (a + 1) + (a + b + 2) * (x - 1) / 2
            return _recurrence_value(x, Num(1), p1, step, n)
        w = (1 - x) / 2
        extra = n * Num("0.7") + 5

        def work(a, b, w):
            total, power = Num(0), Num(1)
            for c in _jacobi_sum_coeffs(n, a, b):
                total += c * power
                power *= w
            return total
        return _with_digits(extra, work, a, b, w)
    if _is_pole(a) and not _whole_n(b):
        # mpmath's form for a = 0, -1, -2, ...: Gamma(-b)/(n! Gamma(-b-n)) 2F1(-n, a+b+n+1; b+1; (1+x)/2)
        return gamma(-b) * _rgamma(n + 1) * _rgamma(-b - n) * hyp2f1(-n, a + b + n + 1, b + 1, (1 + x) / 2)
    front = gamma(n + a + 1) * _rgamma(n + 1) * _rgamma(a + 1)
    return front * hyp2f1(-n, 1 + a + b + n, a + 1, (1 - x) / 2)


@_slopes_too
def jacobi(n, a, b, x=None):
    """The Jacobi polynomial P_n with parameters a and b.

    Parameters
    ----------
    n : number
        The degree. With x it can be any real or complex number, and without it a whole number
        of 0 or more.
    a, b : number
        The parameters.
    x : number, optional
        Where to work it out, real or complex.

    Returns
    -------
    Polynomial or Num
        The polynomial, or its value if you give x.

    Raises
    ------
    ValueError
        If you don't give x and n isn't a whole number of 0 or more.

    See Also
    --------
    legendre : a = b = 0.
    gegenbauer : a = b, with another factor.

    Notes
    -----
    They are orthogonal with weight ``(1 - x)**a (1 + x)**b`` on -1 to 1.

    Examples
    --------
    >>> jacobi(2, 1, 1)
    (15*x**2 - 3)/4
    >>> jacobi(2, 1, 1, 0.5)
    Num('0.1875')
    """
    if x is None:
        n = _check_degree(n)
        A, B = _Q.of(a), _Q.of(b)
        coeffs = _jacobi_sum_coeffs(n, A, B)
        poly = Polynomial([0])
        w = Polynomial([_Q(1, 2), _Q(-1, 2)])          # (1 - x)/2
        power = Polynomial([1])
        for c in coeffs:
            poly = poly + power * Polynomial([c])
            power = power * w
        return Polynomial(poly._c, _evaluate=lambda x: jacobi(n, a, b, x))
    return _jacobi_value(Num(n), Num(a), Num(b), Num(x))


# ---- Gegenbauer ----
@_numeric
def _gegenbauer_value(n, a, x):
    if _is_pole(a):
        return Num(0)                      # mpmath's convention for a = 0, -1, -2, ...
    if _whole_n(n) and n >= 0:
        n = int(n)
        Num.precision += _poly_guard(n)
        step = lambda k: (2 * (k + a) / (k + 1), 0, (k + 2 * a - 1) / (k + 1))
        return _recurrence_value(x, Num(1), 2 * a * x, step, n)
    # binomial(n + 2a - 1, n) 2F1(-n, n + 2a; a + 1/2; (1 - x)/2), with
    # Gamma(a + 1/2)/Gamma(2a) = sqrt(pi)/(2^(2a-1) Gamma(a)) so a + 1/2 = 0, -1, ... works too
    front = gamma(n + 2 * a) * _rgamma(n + 1) * sqrt(Num.pi()) * _rgamma(a) / exp((2 * a - 1) * ln(Num(2)))
    return front * _hyp2f1_reg(-n, n + 2 * a, a + Num(1) / 2, (1 - x) / 2)


@_slopes_too
def gegenbauer(n, a, x=None):
    """The Gegenbauer polynomial C_n with parameter a.

    Parameters
    ----------
    n : number
        The degree. With x it can be any real or complex number, and without it a whole number
        of 0 or more.
    a : number
        The parameter.
    x : number, optional
        Where to work it out, real or complex.

    Returns
    -------
    Polynomial or Num
        The polynomial, or its value if you give x.

    Raises
    ------
    ValueError
        If you don't give x and n isn't a whole number of 0 or more.

    See Also
    --------
    legendre : a = 1/2.
    chebyu : a = 1.

    Notes
    -----
    They are orthogonal with weight ``(1 - x**2)**(a - 1/2)`` on -1 to 1.

    Examples
    --------
    >>> gegenbauer(3, 1)
    8*x**3 - 4*x
    >>> gegenbauer(3, 1, 0.5)
    Num('-1')
    """
    if x is None:
        n = _check_degree(n)
        if _is_pole(Num(a)):
            return Polynomial([0], _evaluate=lambda x: Num(0))
        A = _Q.of(a)
        step = lambda k: (2 * (A + k) / (k + 1), _Q(0), (A * 2 + k - 1) / (k + 1))
        c = _poly_from_recurrence([_Q(1)], [_Q(0), 2 * A], step, n)
        return Polynomial(c, _evaluate=lambda x: gegenbauer(n, a, x))
    return _gegenbauer_value(Num(n), Num(a), Num(x))


# ---- associated Legendre functions and spherical harmonics ----
def _legenp_at_end(n, m, z):
    """P_n^m(z) at z = 1 or -1, where it's 0 or infinite (for m != 0)."""
    if z == 1:                                   # like (1 - z)**(-m/2) / Gamma(1 - m)
        zero = m.real < 0 or _is_pole(1 - m)
    elif m.real > 0:                             # like (1 + z)**(-m/2) / (Gamma(-n) Gamma(n + 1))
        zero = _whole_n(n)
    else:                                        # like (1 + z)**(m/2) / (Gamma(n - m + 1) Gamma(-m - n))
        zero = m.real < 0 and (_is_pole(n - m + 1) or _is_pole(-m - n))
    if zero:
        return Num(0)
    raise ValueError(f"P has no finite value at z = {z} for this n and m")


@_special_guard
def legenp(n, m, z, type=2):
    """The associated Legendre function of the first kind P_n^m(z).

    Parameters
    ----------
    n, m : number
        The degree and the order, real or complex.
    z : number
        A real or complex number.
    type : 2 or 3, optional
        2 is the usual function, for z between -1 and 1. 3 is the one for other z, with a cut
        from -infinity to 1.

    Returns
    -------
    Num
        The value.

    Raises
    ------
    ValueError
        If type isn't 2 or 3, or it has no finite value there.

    See Also
    --------
    legenq : The second kind.
    spherharm : Made from these.

    Notes
    -----
    It has the factor ``(-1)**m`` (the Condon-Shortley phase), like in mpmath. Some books leave it
    out.

    Examples
    --------
    >>> legenp(2, 1, 0.5)
    Num('-1.2990381056766579701455847561294042752071039403578')
    >>> legenp(2, 1, 2, type=3)
    Num('10.392304845413263761164678049035234201656831522862')
    """
    n, m, z = Num(n), Num(m), Num(z)
    if not m:
        return _legendre_value(n, z)
    if type in (2, 3) and z in (1, -1):
        return _legenp_at_end(n, m, z)
    g = m / 2
    w = (1 - z) / 2
    if type == 2:
        front = exp(g * ln(1 + z) - g * ln(1 - z))
    elif type == 3:
        front = exp(g * ln(z + 1) - g * ln(z - 1))
    else:
        raise ValueError("type should be 2 or 3")
    return front * _hyp2f1_reg(-n, n + 1, 1 - m, w)


@_special_guard
def legenq(n, m, z, type=2):
    """The associated Legendre function of the second kind Q_n^m(z).

    Parameters
    ----------
    n, m : number
        The degree and the order, real or complex.
    z : number
        A real or complex number.
    type : 2 or 3, optional
        2 is the usual function, for z between -1 and 1. 3 is the one for other z, with a cut
        from -infinity to 1.

    Returns
    -------
    Num
        The value, with the same signs as mpmath.

    Raises
    ------
    ValueError
        If type isn't 2 or 3, or z is 1 or -1.
    ArithmeticError
        If it has no finite value, for example at n = -1 and m = 0.

    See Also
    --------
    legenp : The first kind.

    Examples
    --------
    >>> legenq(0, 0, 0.5)
    Num('0.54930614433405484569762261846126285232374527891137')
    >>> atanh(0.5)
    Num('0.54930614433405484569762261846126285232374527891137')
    """
    n, m, z = Num(n), Num(m), Num(z)
    if type == 2 and _whole_n(m) and not _whole_n(n + m):
        # DLMF 14.9.10: P(-x) = cos((n+m) pi) P(x) - (2/pi) sin((n+m) pi) Q(x); no limit needed
        g = m / 2

        def P(z):
            front = exp(g * ln(1 + z) - g * ln(1 - z))
            return front * _hyp2f1_reg(-n, n + 1, 1 - m, (1 - z) / 2)
        t = n + m
        return Num.pi() / 2 * (cos(Num.pi() * t) * P(z) - P(-z)) / _sinpi(t)

    if type == 2:
        def formula(m):
            s = 2 * _sinpi(m) / Num.pi()
            c = cos(Num.pi() * m)
            u = m / 2
            w = (1 - z) / 2
            a, b = 1 + z, 1 - z
            t1 = c / s * exp(u * ln(a) - u * ln(b)) * _hyp2f1_reg(-n, n + 1, 1 - m, w)
            t2 = -exp(-u * ln(a) + u * ln(b)) / s * gamma(n + m + 1) * _rgamma(n - m + 1) \
                * _hyp2f1_reg(-n, n + 1, m + 1, w)
            return t1 + t2
    elif type == 3:
        if abs(z) > 1:
            def formula(m):
                front = exp(I * Num.pi() * m) * sqrt(Num.pi()) * exp(-(n + 1) * ln(Num(2)))
                front *= exp(-(n + m + 1) * ln(z) + m / 2 * ln(z - 1) + m / 2 * ln(z + 1))
                return front * gamma(n + m + 1) * _hyp2f1_reg((2 + n + m) / 2, (1 + n + m) / 2,
                                                             n + Num(3) / 2, 1 / (z * z))
            return formula(m)
        else:
            def formula(m):
                s = 2 * _sinpi(m) / Num.pi()
                c = exp(I * Num.pi() * m)
                u = m / 2
                w = (1 - z) / 2
                a, b = 1 + z, z - 1
                t1 = c / s * exp(u * ln(a) - u * ln(b)) * _hyp2f1_reg(-n, n + 1, 1 - m, w)
                t2 = -c / s * exp(-u * ln(a) + u * ln(b)) * gamma(n + m + 1) * _rgamma(n - m + 1) \
                    * _hyp2f1_reg(-n, n + 1, m + 1, w)
                return t1 + t2
    else:
        raise ValueError("type should be 2 or 3")
    return _limit_in_order(m, formula)


@_special_guard
def spherharm(l, m, theta, phi):
    """The spherical harmonic Y_l^m(theta, phi).

    Parameters
    ----------
    l, m : number
        The degree and the order. Usually l is 0, 1, 2, ... and m is a whole number from -l to
        l.
    theta : number
        The angle from the z axis.
    phi : number
        The angle around the z axis.

    Returns
    -------
    Num
        The value, usually complex.

    See Also
    --------
    legenp : The part that depends on theta.

    Notes
    -----
    It is sqrt((2l + 1)/(4 pi) (l - m)!/(l + m)!) times P_l^m(cos(theta)) times ``e**(i m phi)``.
    The integral of ``|Y|**2`` over the sphere is 1. It has the factor ``(-1)**m`` (the
    Condon-Shortley phase).

    scipy and some books swap the names theta and phi.

    Examples
    --------
    >>> spherharm(1, 0, 0, 0)
    Num('0.48860251190291992158638462283834700457588560819423')
    >>> spherharm(2, 1, pi()/4, 0)
    Num('-0.38627420202318958034219273531148891308609946418771')
    """
    l, m, theta, phi = Num(l), Num(m), Num(theta), Num(phi)
    if _whole_n(l) and l < 0 and _whole_n(m):
        l = -l - 1
    if _whole_n(l) and _whole_n(m):
        L, M = int(l), int(m)
        if abs(M) > L:
            return Num(0)
        A = abs(M)
        # exact factorial ratio and an exact recurrence-friendly form:
        # P_l^|m|(cos t) = (-1)^m (2m-1)!! sin^m t * (polynomial in cos t)
        ratio = 1
        for j in range(L - A + 1, L + A + 1):
            ratio *= j                              # (l+|m|)!/(l-|m|)!
        c, s = cos(theta), sin(theta)
        # P_l^A(c) by the stable recurrence in l
        # P_A^A = (-1)^A (2A-1)!! (sin^2 t)^(A/2)
        pmm = Num(1)
        for j in range(1, A + 1):
            pmm = pmm * -(2 * j - 1)
        if A:
            s2 = s * s
            pmm = pmm * exp(A * ln(s2) / 2) if s2 else Num(0)
        if L == A:
            plm = pmm
        else:
            prev, cur = pmm, c * (2 * A + 1) * pmm
            for ll in range(A + 1, L):
                prev, cur = cur, ((2 * ll + 1) * c * cur - (ll + A) * prev) / (ll - A + 1)
            plm = cur
        # Y_l^(-m) uses P_l^(-m) = (-1)^m (l-m)!/(l+m)! P_l^m
        sign = (-1) ** A if M < 0 else 1
        return sign * sqrt((2 * L + 1) / (4 * Num.pi() * ratio)) * plm * exp(I * M * phi)
    # general l, m
    for bad in (l - m + 1, l + m + 1, 1 - m):
        if _is_pole(bad):
            return Num(0)
    c, s = cos(theta / 2), sin(theta / 2)
    front = exp(I * m * phi) / 2 * sqrt((2 * l + 1) / Num.pi()) * sqrt(gamma(l - m + 1)) / sqrt(gamma(l + m + 1))
    front *= exp(m / 2 * ln(c * c) - m / 2 * ln(s * s))
    return front * _hyp2f1_reg(-l, l + 1, 1 - m, s * s)
