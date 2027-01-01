"""erf and its relatives, Dawson's function and the Fresnel integrals."""

from ..core.num import I, Num
from ..core.functions import exp, ln, sqrt
from ..core.precision import _asym_series, _big_cutoff, _special_guard, _with_digits
from .hypergeometric import _hyper_series, _native, _series_with_guard

__all__ = ["erf", "erfc", "erfi", "erfinv", "dawson", "fresnels", "fresnelc"]


# ---- error functions ----
def _erf_series(z):
    """erf(z) = 2z/sqrt(pi) 1F1(1/2; 3/2; -z**2)."""
    if z.is_real():                      # times e^(z^2), where nothing cancels
        w = z * z
        return 2 * z / sqrt(Num.pi()) * exp(-w) * _hyper_series([Num(1)], [Num(3) / 2], w)[0]
    return 2 * z / sqrt(Num.pi()) * _series_with_guard([Num(1) / 2], [Num(3) / 2], -z * z)


def _erfc_fraction(z):
    """erfc(z) for Re z > 0 by Laplace's continued fraction
    erfc(z) = e^(-z^2)/sqrt(pi) / (z + (1/2)/(z + 1/(z + (3/2)/(z + ...))))."""
    tiny = Num(10) ** -(2 * Num.precision)
    eps = Num(10) ** -(Num.precision + 2)
    f = z
    C, D = f, Num(0)
    k = 1
    while True:
        a = Num(k) / 2
        D = z + a * D
        D = 1 / (D if D else tiny)
        C = z + a / (C if C else tiny)
        delta = C * D
        f *= delta
        if abs(delta - 1) <= eps:
            break
        k += 1
        if k > 200000:
            raise ArithmeticError("the erfc continued fraction isn't converging")
    return exp(-z * z) / (sqrt(Num.pi()) * f)


def _erfc_asymptotic(z):
    """erfc(z) ~ e^(-z^2)/(z sqrt(pi)) sum (-1)^k (2k-1)!!/(2z^2)^k, Re z > 0."""
    w = 2 * z * z
    total = _asym_series(lambda k: -(2 * k - 1) / w)
    if total is None:
        return None
    return exp(-z * z) / (z * sqrt(Num.pi())) * total


def _fraction_region(z):
    if _native and z.is_real():           # the series is faster below this
        return z.real ** 2 > 2 * Num.precision
    return z.real >= 4 and z.real * 2 >= abs(z.imag)


def _erfc_right(z):
    """erfc(z) for Re z >= 0."""
    if abs(z) ** 2 > _big_cutoff():
        value = _erfc_asymptotic(z)
        if value is not None:
            return value
    if _fraction_region(z):
        return _erfc_fraction(z)
    # 1 - erf(z) loses about Re(z^2)/ln(10) digits
    extra = max(Num(0), (z * z).real) * Num("0.4343") + 5
    return _with_digits(extra, lambda w: 1 - _erf_series(w), z)


def _erf(z):
    if not z:
        return Num(0)
    if z.real < 0:
        return -_erf(-z)
    if abs(z) ** 2 > _big_cutoff() or _fraction_region(z):
        value = 1 - _erfc_right(z)
    else:
        value = _erf_series(z)
    if z.is_real():
        return value.real
    if not z.real:                       # erf(iy) = i erfi(y) is purely imaginary
        return I * value.imag
    return value


def _erfc(z):
    if z.real < 0:
        value = 2 - _erfc_right(-z)
    else:
        value = _erfc_right(z)
    return value.real if z.is_real() else value


@_special_guard
def erf(z):
    """The error function.

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        2/sqrt(pi) times the integral of ``e**(-t**2)`` over t from 0 to z.

    See Also
    --------
    erfc : 1 - erf(z).
    erfinv : The inverse.
    normal_cdf : The normal distribution, whose chances come from this.

    Examples
    --------
    >>> erf(1)
    0.8427007929497148693412206350826092592960669979663
    """
    return _erf(Num(z))


@_special_guard
def erfc(z):
    """The complementary error function, 1 - erf(z).

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The value. All its digits are right even when it is tiny.

    See Also
    --------
    erf : The error function.

    Examples
    --------
    >>> erfc(1)
    0.1572992070502851306587793649173907407039330020337
    >>> erfc(30)
    2.5646562037561116000333972775014471465488897227786e-393
    """
    return _erfc(Num(z))


@_special_guard
def erfi(z):
    """The imaginary error function.

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        2/sqrt(pi) times the integral of ``e**(t**2)`` over t from 0 to z, which is -i erf(i z).

    See Also
    --------
    dawson : The same with a factor that keeps it small.

    Examples
    --------
    >>> erfi(1)
    1.650425758797542876025337729561362443895679874874
    """
    z = Num(z)
    value = -I * _erf(I * z)
    return value.real if z.is_real() else value


@_special_guard
def erfinv(x):
    """The inverse of the error function.

    Parameters
    ----------
    x : number
        A real number between -1 and 1.

    Returns
    -------
    Num
        The y with erf(y) = x.

    Raises
    ------
    ValueError
        If x isn't real, or isn't between -1 and 1.

    See Also
    --------
    erf : The error function.

    Notes
    -----
    x can also be a real Interval, with the C++ core. Then the answer is an Interval that is sure to hold every value.

    Examples
    --------
    >>> erfinv(0.5)
    0.47693627620446987338141835364313055980896974905947
    >>> erf(erfinv(0.5))
    0.5
    """
    x = Num(x)
    if not x.is_real():
        raise ValueError("erfinv is for real x between -1 and 1")
    if not x:
        return Num(0)
    if abs(x) >= 1:
        raise ValueError("erfinv(x) needs -1 < x < 1")
    if x < 0:
        return -erfinv(-x)
    rest = 1 - x                                  # exact, since x is exact
    root_pi = sqrt(Num.pi())
    if x < Num("0.7"):
        y = root_pi / 2 * x * (1 + Num.pi() * x * x / 12)
    else:
        t = sqrt(-ln(rest))
        y = sqrt(max(Num("0.1"), -ln(rest * t * root_pi)))
    eps = Num(10) ** -(Num.precision // 3)
    close = False
    for _ in range(200):
        f = (rest - _erfc(y)) if y > 1 else (_erf(y) - x)     # erf(y) - x
        fp = 2 / root_pi * exp(-y * y)
        step = f / (fp + y * f)                               # Halley
        y -= step
        if close:                     # one more cubic step after getting close
            return y
        close = abs(step) <= eps * abs(y)
    raise ArithmeticError("erfinv didn't converge")


@_special_guard
def dawson(z):
    """Dawson's function.

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        ``e**(-z**2)`` times the integral of ``e**(t**2)`` over t from 0 to z.

    See Also
    --------
    erfi : The integral without the factor in front.

    Examples
    --------
    >>> dawson(1)
    0.53807950691276841913638742040755675479197500175393
    """
    z = Num(z)
    if not z:
        return Num(0)
    if abs(z) ** 2 > _big_cutoff():
        w = 2 * z * z
        total = _asym_series(lambda k: (2 * k - 1) / w)
        if total is not None:
            value = total / (2 * z)
            if z.is_real():
                return value
            sign = 1 if z.imag > 0 else -1
            return value + sign * I * sqrt(Num.pi()) / 2 * exp(-z * z)
    value = sqrt(Num.pi()) / 2 * exp(-z * z) * (-I * _erf(I * z))
    return value.real if z.is_real() else value


def _fresnel_series(z, sine):
    """S or C by their power series (for |z| up to a few)."""
    h = Num.pi() / 2
    tiny = Num(10) ** -(Num.precision + 3)
    if sine:
        power, k, total = h * z ** 3, 0, Num(0)       # (pi/2) z^3 / (1! * 3)
        fact = 1
        step = -(h * h) * z ** 4
        while True:
            term = power / (fact * (4 * k + 3))
            total += term
            if abs(term) <= tiny * abs(total):
                return total
            k += 1
            fact *= (2 * k) * (2 * k + 1)
            power *= step
    power, k, total = z, 0, Num(0)
    fact = 1
    step = -(h * h) * z ** 4
    while True:
        term = power / (fact * (4 * k + 1))
        total += term
        if abs(term) <= tiny * abs(total):
            return total
        k += 1
        fact *= (2 * k - 1) * (2 * k)
        power *= step


def _fresnel(z, sine):
    if not z:
        return Num(0)
    if abs(z) <= 2:
        extra = abs(z) ** 2 * Num("0.7") + 5
        value = _with_digits(extra, _fresnel_series, z, sine)
    else:
        k = sqrt(Num.pi()) / 2 * z
        a = _erf((1 + I) * k)
        b = _erf((1 - I) * k)
        if sine:
            value = (1 + I) / 4 * (a - I * b)
        else:
            value = (1 - I) / 4 * (a + I * b)
    return value.real if z.is_real() else value


@_special_guard
def fresnels(z):
    """The Fresnel integral S(z).

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The integral of ``sin(pi t**2 / 2)`` over t from 0 to z.

    See Also
    --------
    fresnelc : With a cosine.

    Examples
    --------
    >>> fresnels(1)
    0.43825914739035476607675669662515263749378657245242
    """
    return _fresnel(Num(z), True)


@_special_guard
def fresnelc(z):
    """The Fresnel integral C(z).

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The integral of ``cos(pi t**2 / 2)`` over t from 0 to z.

    See Also
    --------
    fresnels : With a sine.

    Examples
    --------
    >>> fresnelc(1)
    0.77989340037682282947420641365269013663062570813632
    """
    return _fresnel(Num(z), False)
