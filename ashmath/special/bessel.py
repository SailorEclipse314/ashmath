"""Bessel, Hankel and Airy functions."""

from ..core.arithmetic import _to_int
from ..core.num import I, Num
from ..core.functions import cos, exp, ln, sin, sqrt
from ..core.precision import _is_pole, _limit_in_order, _special_guard, _with_digits
from .gamma_family import _rgamma, _sinpi
from .hypergeometric import _native, _series_with_guard

__all__ = ["besselj", "bessely", "besseli", "besselk", "hankel1", "hankel2", "airyai",
           "airybi"]


# ---- Bessel functions ----
def _asymptotic_ok(z):
    return abs(z) > Num(Num.precision) * Num("1.2") + 10


def _whole_above_0(nu, z):
    """Does the series with a logarithm in C++ work here?"""
    return _native and z.is_real() and 0 < z < 1000 and nu.is_real() and nu.is_integer() and abs(nu) <= 1000


def _hankel_PQ(nu, z):
    """The P and Q series of the large-z expansion (or None if they don't
    reach the precision)."""
    mu = 4 * nu * nu
    P, Q = Num(1), Num(0)
    term = Num(1)
    tiny = Num(10) ** -(Num.precision + 2)
    smallest = None
    for k in range(1, 4 * Num.precision + 200):
        term = term * (mu - (2 * k - 1) ** 2) / (k * 8 * z)
        if k % 2:
            Q += term * (-1) ** ((k - 1) // 2)
        else:
            P += term * (-1) ** (k // 2)
        size = abs(term)
        if size <= tiny:
            return P, Q
        if smallest is not None and size > smallest:
            return None                     # the series started to grow
        smallest = size if smallest is None else min(smallest, size)
    return None


def _bessel_jy_asymptotic(nu, z):
    PQ = _hankel_PQ(nu, z)
    if PQ is None:
        return None
    P, Q = PQ
    omega = z - nu * Num.pi() / 2 - Num.pi() / 4
    front = sqrt(2 / (Num.pi() * z))
    c, s = cos(omega), sin(omega)
    return front * (P * c - Q * s), front * (P * s + Q * c)


def _besselj_series(nu, z):
    if _is_pole(nu + 1):                     # negative whole order
        n = -nu
        value = _besselj_series(n, z)
        return value if int(n) % 2 == 0 else -value
    return exp(nu * ln(z / 2)) * _rgamma(nu + 1) * _series_with_guard([], [nu + 1], -z * z / 4) \
        if z else (Num(1) if not nu else Num(0))


@_special_guard
def besselj(nu, z):
    """The Bessel function of the first kind J_nu(z).

    Parameters
    ----------
    nu : number
        The order, real or complex.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        J_nu(z).

    See Also
    --------
    bessely : The second solution of the same equation.
    besseli : The modified function.

    Notes
    -----
    It solves ``z**2 y'' + z y' + (z**2 - nu**2) y = 0`` and is finite at z = 0 for nu of 0 or more.
    It describes how a round drum vibrates.

    Examples
    --------
    >>> besselj(0, 1)
    0.76519768655796655144971752610266322090927428975533
    >>> besselj(0.5, 1)
    0.67139670714180309041636401204046708054564081676935
    """
    nu, z = Num(nu), Num(z)
    if _asymptotic_ok(z) and z.real > 0:
        jy = _bessel_jy_asymptotic(nu, z)
        if jy is not None:
            return jy[0]
    return _besselj_series(nu, z)


@_special_guard
def bessely(nu, z):
    """The Bessel function of the second kind Y_nu(z).

    Parameters
    ----------
    nu : number
        The order, real or complex.
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        Y_nu(z).

    Raises
    ------
    ValueError
        If z is 0, where it is infinite.

    See Also
    --------
    besselj : The first solution of the same equation.
    hankel1, hankel2 : Combine the two.

    Examples
    --------
    >>> bessely(0, 1)
    0.088256964215676957982926766023515162827817523090676
    """
    nu, z = Num(nu), Num(z)
    if not z:
        raise ValueError("Y is infinite at z = 0")
    if _asymptotic_ok(z) and z.real > 0:
        jy = _bessel_jy_asymptotic(nu, z)
        if jy is not None:
            return jy[1]

    if _whole_above_0(nu, z):
        order = _to_int(nu._re)
        value = _native.bessel_second(abs(order), z, False)
        return -value if order < 0 and order % 2 else value

    def formula(v):
        return (_besselj_series(v, z) * cos(Num.pi() * v) - _besselj_series(-v, z)) / _sinpi(v)
    return _limit_in_order(nu, formula)


def _besseli_series(nu, z):
    if _is_pole(nu + 1):
        return _besseli_series(-nu, z)           # I_{-n} = I_n
    if not z:
        return Num(1) if not nu else Num(0)
    return exp(nu * ln(z / 2)) * _rgamma(nu + 1) * _series_with_guard([], [nu + 1], z * z / 4)


@_special_guard
def besseli(nu, z):
    """The modified Bessel function of the first kind I_nu(z).

    Parameters
    ----------
    nu : number
        The order, real or complex.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        I_nu(z).

    See Also
    --------
    besselk : The second solution of the same equation.
    besselj : The ordinary function.

    Notes
    -----
    It solves ``z**2 y'' + z y' - (z**2 + nu**2) y = 0``. It grows like ``e**z``.

    Examples
    --------
    >>> besseli(0, 1)
    1.266065877752008335598244625214717537607670311355
    """
    return _besseli_series(Num(nu), Num(z))


@_special_guard
def besselk(nu, z):
    """The modified Bessel function of the second kind K_nu(z).

    Parameters
    ----------
    nu : number
        The order, real or complex.
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        K_nu(z).

    Raises
    ------
    ValueError
        If z is 0, where it is infinite.

    See Also
    --------
    besseli : The first solution of the same equation.

    Notes
    -----
    It goes to 0 like ``e**(-z)``.

    Examples
    --------
    >>> besselk(0, 1)
    0.42102443824070833333562737921260903613621974822666
    """
    nu, z = Num(nu), Num(z)
    if not z:
        raise ValueError("K is infinite at z = 0")
    if _asymptotic_ok(z) and z.real > 0:
        mu = 4 * nu * nu
        total, term = Num(1), Num(1)
        tiny = Num(10) ** -(Num.precision + 2)
        ok, smallest = False, None
        for k in range(1, 4 * Num.precision + 200):
            term = term * (mu - (2 * k - 1) ** 2) / (k * 8 * z)
            total += term
            if abs(term) <= tiny:
                ok = True
                break
            if smallest is not None and abs(term) > smallest:
                break
            smallest = abs(term) if smallest is None else min(smallest, abs(term))
        if ok:
            return sqrt(Num.pi() / (2 * z)) * exp(-z) * total
    if _whole_above_0(nu, z):
        return _native.bessel_second(abs(_to_int(nu._re)), z, True)
    # K = pi/2 (I_-nu - I_nu) / sin(nu pi): much cancellation for large z
    extra = _to_int((abs(z.real) * Num("0.87"))._re) + 5
    old = Num.precision
    Num.precision = old + extra
    try:
        def formula(v):
            return Num.pi() / 2 * (_besseli_series(-v, z) - _besseli_series(v, z)) / _sinpi(v)
        return _limit_in_order(nu, formula, target=old)
    finally:
        Num.precision = old


@_special_guard
def hankel1(nu, z):
    """The Hankel function of the first kind, J_nu(z) + i Y_nu(z).

    Parameters
    ----------
    nu : number
        The order, real or complex.
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        The value, usually complex.

    Raises
    ------
    ValueError
        If z is 0.

    See Also
    --------
    hankel2 : With a minus sign.

    Examples
    --------
    >>> hankel1(0, 1)
    0.76519768655796655144971752610266322090927428975533 + 0.088256964215676957982926766023515162827817523090676i
    """
    nu, z = Num(nu), Num(z)
    if z.imag > 0:          # H1 is small here: J + iY would cancel, so use K
        return 2 / (Num.pi() * I) * exp(-I * nu * Num.pi() / 2) * besselk(nu, -I * z)
    return besselj(nu, z) + I * bessely(nu, z)


@_special_guard
def hankel2(nu, z):
    """The Hankel function of the second kind, J_nu(z) - i Y_nu(z).

    Parameters
    ----------
    nu : number
        The order, real or complex.
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        The value, usually complex.

    Raises
    ------
    ValueError
        If z is 0.

    See Also
    --------
    hankel1 : With a plus sign.

    Examples
    --------
    >>> hankel2(0, 1)
    0.76519768655796655144971752610266322090927428975533 - 0.088256964215676957982926766023515162827817523090676i
    """
    nu, z = Num(nu), Num(z)
    if z.imag < 0:
        return -2 / (Num.pi() * I) * exp(I * nu * Num.pi() / 2) * besselk(nu, I * z)
    return besselj(nu, z) - I * bessely(nu, z)


# ---- Airy functions ----
def _airy_series(z):
    """(Ai, Ai', Bi, Bi') by the Maclaurin series."""
    w = z ** 3 / 9
    third = Num(1) / 3
    c1 = exp(-2 * third * ln(Num(3))) * _rgamma(2 * third)
    c2 = exp(-third * ln(Num(3))) * _rgamma(third)
    f = _series_with_guard([], [2 * third], w)
    g = z * _series_with_guard([], [4 * third], w)
    fp = z * z / 2 * _series_with_guard([], [5 * third], w)
    gp = _series_with_guard([], [third], w)
    r3 = sqrt(Num(3))
    return c1 * f - c2 * g, c1 * fp - c2 * gp, r3 * (c1 * f + c2 * g), r3 * (c1 * fp + c2 * gp)


def _airy_uv(zeta):
    """The sums of u_k/zeta^k and v_k/zeta^k with signs (-1)^k, split into
    even and odd parts: returns (U_even, U_odd, V_even, V_odd) where the
    alternating sums are U_even - U_odd etc."""
    tiny = Num(10) ** -(Num.precision + 3)
    u = Num(1)
    power = Num(1)
    sums = [Num(0), Num(0), Num(0), Num(0)]
    previous = None
    k = 0
    while True:
        v = u if k == 0 else -u * (6 * k + 1) / (6 * k - 1)
        tu, tv = u * power, v * power
        sums[k % 2] += tu
        sums[2 + k % 2] += tv
        size = abs(tu) + abs(tv)
        if size <= tiny * (abs(sums[0]) + abs(sums[1]) + tiny) and k > 2:
            return sums
        if previous is not None and size > previous and k > 3:
            return None
        previous = size
        k += 1
        u = u * (6 * k - 5) * (6 * k - 3) * (6 * k - 1) / (216 * k * (2 * k - 1))
        power = power / zeta


def _airy_ai_asymptotic(z):
    """(Ai, Ai') for large |z|, or None."""
    root_pi = sqrt(Num.pi())
    if z.real >= -abs(z) / 2:                        # |arg z| <= 2 pi/3
        L = ln(z)
        q = exp(L / 4)
        zeta = Num(2) / 3 * exp(L * 3 / 2)
        s = _airy_uv(zeta)
        if s is None:
            return None
        U = s[0] - s[1]
        V = s[2] - s[3]
        e = exp(-zeta)
        return e / (2 * root_pi * q) * U, -q * e / (2 * root_pi) * V
    w = -z                                           # |arg w| < pi/3
    L = ln(w)
    q = exp(L / 4)
    zeta = Num(2) / 3 * exp(L * 3 / 2)
    s = _airy_uv_osc(zeta)
    if s is None:
        return None
    Ue, Uo, Ve, Vo = s
    angle = zeta - Num.pi() / 4
    c, sn = cos(angle), sin(angle)
    ai = (c * Ue + sn * Uo) / (root_pi * q)
    aip = q / root_pi * (sn * Ve - c * Vo)
    return ai, aip


def _airy_uv_osc(zeta):
    """sum (-1)^k u_2k/zeta^2k, sum (-1)^k u_(2k+1)/zeta^(2k+1), and the same for v."""
    tiny = Num(10) ** -(Num.precision + 3)
    u = Num(1)
    power = Num(1)
    sums = [Num(0), Num(0), Num(0), Num(0)]
    previous = None
    k = 0
    while True:
        v = u if k == 0 else -u * (6 * k + 1) / (6 * k - 1)
        sign = -1 if (k // 2) % 2 else 1
        tu, tv = sign * u * power, sign * v * power
        sums[k % 2] += tu
        sums[2 + k % 2] += tv
        size = abs(tu) + abs(tv)
        if size <= tiny * (abs(sums[0]) + abs(sums[1]) + tiny) and k > 2:
            return sums
        if previous is not None and size > previous and k > 3:
            return None
        previous = size
        k += 1
        u = u * (6 * k - 5) * (6 * k - 3) * (6 * k - 1) / (216 * k * (2 * k - 1))
        power = power / zeta


def _airy_cutoff():
    return Num(Num.precision + 5) * Num("1.15") + 5


def _zeta_of(z):
    return Num(2) / 3 * exp(ln(z) * 3 / 2) if z else Num(0)


def _ai_pair(z):
    """(Ai(z), Ai'(z))."""
    zeta = _zeta_of(z)
    if abs(zeta) > _airy_cutoff():
        pair = _airy_ai_asymptotic(z)
        if pair is not None:
            return pair
    extra = (abs(zeta) + zeta.real) * Num("0.4343") + 5
    values = _with_digits(extra, _airy_series, z)
    return values[0], values[1]


def _bi_pair(z):
    """(Bi(z), Bi'(z))."""
    zeta = _zeta_of(z)
    if abs(zeta) > _airy_cutoff():
        # Bi(z) = e^(i pi/6) Ai(omega z) + e^(-i pi/6) Ai(omega^-1 z)
        omega = exp(2 * I * Num.pi() / 3)
        a, ap = _ai_pair(omega * z)
        b, bp = _ai_pair(z / omega)
        p = exp(I * Num.pi() / 6)
        return p * a + b / p, p * omega * ap + bp / (p * omega)
    extra = (abs(zeta) - abs(zeta.real)) * Num("0.4343") + 5
    values = _with_digits(extra, _airy_series, z)
    return values[2], values[3]


def _airy_derivative(pair, z, n):
    """The n-th derivative from (F, F'), using F'' = z F:
    F^(n) = p_n(z) F + q_n(z) F', polynomials kept as coefficient lists."""
    if n == 0:
        return pair[0]
    if n == 1:
        return pair[1]
    p, q = [Num(0)], [Num(1)]                      # F' = 0 F + 1 F'

    def deriv(c):
        return [c[i] * i for i in range(1, len(c))] or [Num(0)]

    def add(a, b):
        out = [Num(0)] * max(len(a), len(b))
        for i, x in enumerate(a):
            out[i] += x
        for i, x in enumerate(b):
            out[i] += x
        return out
    for _ in range(n - 1):
        p, q = add(deriv(p), [Num(0)] + q), add(p, deriv(q))
    pv = sum((c * z ** i for i, c in enumerate(p)), Num(0))
    qv = sum((c * z ** i for i, c in enumerate(q)), Num(0))
    return pv * pair[0] + qv * pair[1]


def _airy(z, derivative, pair_fn):
    z = Num(z)
    n = int(Num(derivative))
    if Num(derivative) != n or n < 0:
        raise ValueError("derivative should be 0, 1, 2, ...")
    extra = n * 2 + 5
    value = _with_digits(extra, lambda w: _airy_derivative(pair_fn(w), w, n), z)
    return value.real if z.is_real() else value


@_special_guard
def airyai(z, derivative=0):
    """The Airy function Ai(z).

    Parameters
    ----------
    z : number
        A real or complex number.
    derivative : int, optional
        Which derivative: 1 for Ai'(z). 0 is the function itself.

    Returns
    -------
    Num
        The value.

    Raises
    ------
    ValueError
        If derivative isn't a whole number of 0 or more.

    See Also
    --------
    airybi : The second solution of the same equation.

    Notes
    -----
    It solves y'' = z y, and goes to 0 for large positive z. For negative z it goes up and down.

    Examples
    --------
    >>> airyai(0)
    0.35502805388781723926006318600418317639797917419918
    >>> airyai(1, 1)
    -0.15914744129679321278750025249722968657388920151161
    """
    return _airy(z, derivative, _ai_pair)


@_special_guard
def airybi(z, derivative=0):
    """The Airy function Bi(z).

    Parameters
    ----------
    z : number
        A real or complex number.
    derivative : int, optional
        Which derivative: 1 for Bi'(z). 0 is the function itself.

    Returns
    -------
    Num
        The value.

    Raises
    ------
    ValueError
        If derivative isn't a whole number of 0 or more.

    See Also
    --------
    airyai : The first solution of the same equation.

    Notes
    -----
    It solves y'' = z y, and grows for positive z.

    Examples
    --------
    >>> airybi(0)
    0.6149266274460007351509223690936135535947281886486
    >>> airybi(1, 1)
    0.93243593339277563295945145367443534426956537523863
    """
    return _airy(z, derivative, _bi_pair)
