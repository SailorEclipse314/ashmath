"""Exponential, logarithmic, sine and cosine integrals."""

from ..core.num import I, Num
from ..core.functions import exp, ln
from ..core.precision import (
    _asym_series, _big_cutoff, _real_part_if, _special_guard, _with_digits)
from .gamma_family import euler_gamma, upper_gamma, _upper_fraction

__all__ = ["ei", "e1", "expint", "li", "si", "ci", "shi", "chi"]


# ---- exponential integrals ----
def _e1_series(z):
    """E1(z) = -gamma - ln z - sum (-z)^k/(k k!)."""
    tiny = Num(10) ** -(Num.precision + 3)
    total, term, k = Num(0), Num(1), 1
    while True:
        term = term * -z / k
        piece = term / k
        total += piece
        if abs(piece) <= tiny * (abs(total) + 1):
            break
        k += 1
    return -euler_gamma() - ln(z) - total


def _e1(z):
    if not z:
        raise ValueError("E1 is infinite at z = 0")
    size = abs(z)
    if size > _big_cutoff():
        total = _asym_series(lambda k: -k / z)
        if total is not None:
            return exp(-z) / z * total
    if size >= 3 and z.real > 0:
        return _upper_fraction(Num(0), z)
    extra = (size + z.real) * Num("0.4343") + 5
    return _with_digits(extra, _e1_series, z)


def _ei_real(x):
    """Ei(x) for real x != 0."""
    if x < 0:
        return -_e1(-x).real
    if x > _big_cutoff():
        total = _asym_series(lambda k: k / x)
        if total is not None:
            return exp(x) / x * total
    tiny = Num(10) ** -(Num.precision + 3)
    total, term, k = Num(0), Num(1), 1
    while True:
        term = term * x / k
        piece = term / k
        total += piece
        if piece <= tiny * total:
            break
        k += 1
    return euler_gamma() + ln(x) + total


def _ei(z):
    if not z:
        raise ValueError("Ei is infinite at z = 0")
    if z.is_real():
        return _ei_real(z)
    sign = 1 if z.imag > 0 else -1
    return -_e1(-z) + sign * I * Num.pi()


@_special_guard
def e1(z):
    """The exponential integral E1(z).

    Parameters
    ----------
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        The integral of ``e**(-t) / t`` over t from z to infinity. The cut runs along the
        negative real numbers.

    Raises
    ------
    ValueError
        If z is 0.

    See Also
    --------
    expint : E_n(z) for other n.
    ei : The other exponential integral.

    Examples
    --------
    >>> e1(1)
    Num('0.21938393439552027367716377546012164903104729340691')
    """
    z = Num(z)
    value = _e1(z)
    return value.real if z.is_real() and z > 0 else value


@_special_guard
def ei(z):
    """The exponential integral Ei(z).

    Parameters
    ----------
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        For real z, the integral of ``e**t / t`` over t from -infinity to z (the principal value
        if z is positive).

    Raises
    ------
    ValueError
        If z is 0.

    See Also
    --------
    e1 : For real z above 0, e1(z) is -ei(-z).
    li : ei(ln(z)).

    Examples
    --------
    >>> ei(1)
    Num('1.8951178163559367554665209343316342690170605817327')
    """
    return _ei(Num(z))


def _expint_whole(n, z):
    """E_n(z) for a whole number n >= 2 (series near 0, else the fraction)."""
    size = abs(z)
    if size >= 3 and z.real > 0:
        return _upper_fraction(Num(1 - n), z) * z ** (n - 1)

    def series(z):
        tiny = Num(10) ** -(Num.precision + 3)
        # E_n(z) = (-z)^(n-1)/(n-1)! (psi(n) - ln z) - sum_{k != n-1} (-z)^k / ((k - n + 1) k!)
        psi = -euler_gamma() + sum((Num(1) / j for j in range(1, n)), Num(0))
        fact = 1
        for j in range(2, n):
            fact *= j
        value = (-z) ** (n - 1) / fact * (psi - ln(z))
        total, term, k = Num(0), Num(1), 0
        while True:
            if k != n - 1:
                piece = term / (k - n + 1)
                total += piece
                if k > n and abs(piece) <= tiny * (abs(total) + abs(value) + tiny):
                    break
            k += 1
            term = term * -z / k
        return value - total
    extra = (size + z.real) * Num("0.4343") + 5
    return _with_digits(extra, series, z)


@_special_guard
def expint(n, z):
    """The generalized exponential integral E_n(z).

    Parameters
    ----------
    n : number
        The order, real or complex.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The integral of ``e**(-z t) / t**n`` over t from 1 to infinity.

    Raises
    ------
    ValueError
        If z is 0 and the real part of n is 1 or less.

    See Also
    --------
    e1 : n = 1.
    upper_gamma : E_n(z) is ``z**(n - 1) Gamma(1 - n, z)``.

    Examples
    --------
    >>> expint(2, 1)
    Num('0.14849550677592204791835999470133921841476383762486')
    >>> expint(2, 0)
    Num('1')
    """
    n, z = Num(n), Num(z)
    real_answer = z.is_real() and z > 0 and n.is_real()
    if not z:
        if n.real > 1:
            return 1 / (n - 1)
        raise ValueError("E_n(0) is infinite when Re n <= 1")
    if abs(z) > _big_cutoff() + abs(n):
        total = _asym_series(lambda k: -(n + k - 1) / z)
        if total is not None:
            return _real_part_if(real_answer, exp(-z) / z * total)
    if n.is_real() and n.is_integer():
        m = int(n)
        if m == 0:
            value = exp(-z) / z
        elif m == 1:
            value = _e1(z)
        elif m > 1:
            value = _expint_whole(m, z)
        else:
            value = _expint_general(n, z)
    else:
        value = _expint_general(n, z)
    return _real_part_if(real_answer, value)


def _expint_general(n, z):
    # the power series inside upper_gamma cancels by about (|z| - Re z)/ln 10 digits
    extra = (abs(z) - z.real) * Num("0.4343") + 5
    return _with_digits(extra, lambda n, z: exp((n - 1) * ln(z)) * upper_gamma(1 - n, z), n, z)


@_special_guard
def li(z, offset=False):
    """The logarithmic integral li(z).

    Parameters
    ----------
    z : number
        A real or complex number, not 1.
    offset : bool, optional
        If True, the integral starts at 2. That is often written Li(z).

    Returns
    -------
    Num
        The integral of 1/ln(t) over t from 0 to z.

    Raises
    ------
    ValueError
        If z is 1, where it is infinite.

    See Also
    --------
    primepi : How many primes there are up to z, which is close to li(z).
    soldner_constant : Where li is 0.

    Examples
    --------
    >>> li(1000)
    Num('177.60965799015222668764062394869931797855770256455')
    >>> primepi(1000)
    168
    """
    z = Num(z)
    if z == 1:
        raise ValueError("li is infinite at z = 1")
    value = Num(0) if not z else _ei(ln(z))
    if offset:
        value -= _ei(ln(Num(2)))
    return value.real if z.is_real() and z >= 0 else value


# ---- sine and cosine integrals ----
_TRIG_SERIES_LIMIT = 4


def _odd_series(z, sign):
    """sum sign^k z^(2k+1)/((2k+1)(2k+1)!)  (Si for sign -1, Shi for +1)."""
    tiny = Num(10) ** -(Num.precision + 3)
    z2 = sign * z * z
    total, term, k = Num(0), z, 0
    while True:
        piece = term / (2 * k + 1)
        total += piece
        if abs(piece) <= tiny * abs(total):
            return total
        k += 1
        term = term * z2 / ((2 * k) * (2 * k + 1))


def _even_series(z, sign):
    """sum_{k>=1} sign^k z^(2k)/(2k (2k)!)  (Ci for sign -1, Chi for +1)."""
    tiny = Num(10) ** -(Num.precision + 3)
    z2 = sign * z * z
    total, term, k = Num(0), Num(1), 0
    while True:
        k += 1
        term = term * z2 / ((2 * k - 1) * (2 * k))
        piece = term / (2 * k)
        total += piece
        if abs(piece) <= tiny * (abs(total) + 1):
            return total


def _series_guard(z):
    return abs(z) * Num("0.4343") + 5


def _shi_real(x):
    if abs(x) <= _TRIG_SERIES_LIMIT:
        return _with_digits(_series_guard(x), _odd_series, x, 1)
    a = abs(x)
    value = (_ei_real(a) + _e1(a).real) / 2
    return value if x > 0 else -value


def _chi_positive(x):
    if x <= _TRIG_SERIES_LIMIT:
        return euler_gamma() + ln(x) + _with_digits(_series_guard(x), _even_series, x, 1)
    return (_ei_real(x) - _e1(x).real) / 2


def _si(z):
    if not z:
        return Num(0)
    if z.real < 0:
        return -_si(-z)
    if not z.real:                                     # Si(iy) = i Shi(y)
        return I * _shi_real(z.imag)
    if abs(z) <= _TRIG_SERIES_LIMIT:
        return _with_digits(_series_guard(z), _odd_series, z, -1)
    return Num.pi() / 2 + (_e1(I * z) - _e1(-I * z)) / (2 * I)


def _ci(z):
    if not z:
        raise ValueError("Ci is infinite at z = 0")
    if z.real < 0:
        return _ci(-z) + ln(z) - ln(-z)
    if not z.real:                                     # Ci(iy) = Chi(|y|) + i pi/2 sign(y)
        y = z.imag
        return _chi_positive(abs(y)) + (1 if y > 0 else -1) * I * Num.pi() / 2
    if abs(z) <= _TRIG_SERIES_LIMIT:
        return euler_gamma() + ln(z) + _with_digits(_series_guard(z), _even_series, z, -1)
    return -(_e1(I * z) + _e1(-I * z)) / 2


@_special_guard
def si(z):
    """The sine integral Si(z).

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The integral of sin(t)/t over t from 0 to z.

    See Also
    --------
    ci : The cosine integral.

    Examples
    --------
    >>> si(1)
    Num('0.94608307036718301494135331382317965781233795473811')
    >>> si(pi())
    Num('1.8519370519824661703610533701579913633458097289812')
    """
    z = Num(z)
    value = _si(z)
    return value.real if z.is_real() else value


@_special_guard
def ci(z):
    """The cosine integral Ci(z).

    Parameters
    ----------
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        euler_gamma() + ln(z) plus the integral of (cos(t) - 1)/t over t from 0 to z. For
        positive z that is minus the integral of cos(t)/t from z to infinity.

    Raises
    ------
    ValueError
        If z is 0.

    See Also
    --------
    si : The sine integral.

    Examples
    --------
    >>> ci(1)
    Num('0.33740392290096813466264620388915076999757803258573')
    """
    z = Num(z)
    value = _ci(z)
    return value.real if z.is_real() and z > 0 else value


@_special_guard
def shi(z):
    """The hyperbolic sine integral Shi(z).

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The integral of sinh(t)/t over t from 0 to z.

    See Also
    --------
    chi : The hyperbolic cosine integral.

    Examples
    --------
    >>> shi(1)
    Num('1.0572508753757285145718423548958779590240539375698')
    """
    z = Num(z)
    if z.is_real():
        return _shi_real(z)
    return -I * _si(I * z)


@_special_guard
def chi(z):
    """The hyperbolic cosine integral Chi(z).

    Parameters
    ----------
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        euler_gamma() + ln(z) plus the integral of (cosh(t) - 1)/t over t from 0 to z.

    Raises
    ------
    ValueError
        If z is 0.

    See Also
    --------
    shi : The hyperbolic sine integral.

    Examples
    --------
    >>> chi(1)
    Num('0.8378669409802082408946785794357563099930066441629')
    """
    z = Num(z)
    if not z:
        raise ValueError("Chi is infinite at z = 0")
    if z.is_real():
        if z > 0:
            return _chi_positive(z)
        return _chi_positive(-z) + I * Num.pi()
    return _ci(I * z) - ln(I * z) + ln(z)
