"""Jacobi theta functions and modular forms."""

from ..core.num import I, Num
from ..core.functions import cos, exp, ln, sin
from ..core.precision import _log10_size, _special_guard
from ..number_theory.sequences import _bernoulli_fraction

__all__ = ["jtheta", "dedekind_eta", "kleinj", "jinvariant", "eisenstein", "modular_lambda",
           "modular_discriminant"]


# ---- theta functions ----
def _theta_series(n, z, tau, derivative=0):
    """theta_n(z | tau) (q = e^(i pi tau), q^(1/4) = e^(i pi tau/4)) by its
    series, with extra digits if the terms cancel."""
    old = Num.precision
    added = 0
    try:
        for _ in range(4):
            tiny = Num(10) ** -(Num.precision + 3)
            ipt = I * Num.pi() * tau
            q = exp(ipt)
            k = derivative
            rot = k * Num.pi() / 2
            total, biggest = Num(0), Num(0)
            if n in (3, 4):
                if k == 0:
                    total = Num(1)
                biggest = abs(total)
                j = 1
                qpow, step = q, q ** 3          # q^(j^2), times q^(2j+1)
                sign = 1
                while True:
                    if n == 4:
                        sign = -sign
                    a = 2 * j
                    term = 2 * sign * qpow * a ** k * cos(a * z + rot)
                    total += term
                    size = abs(term)
                    biggest = max(biggest, size)
                    bound = abs(qpow) * exp(a * abs(z.imag)) * Num(a) ** k
                    if bound <= tiny * (abs(total) + tiny) and abs(step) * exp(2 * abs(z.imag)) < Num(1) / 2:
                        break
                    j += 1
                    qpow *= step
                    step *= q * q
            else:
                q4 = exp(ipt / 4)
                j = 0
                qpow, step = Num(1), q * q      # q^(j(j+1)), times q^(2j+2)
                while True:
                    a = 2 * j + 1
                    if n == 1:
                        term = 2 * (-1) ** j * q4 * qpow * a ** k * sin(a * z + rot)
                    else:
                        term = 2 * q4 * qpow * a ** k * cos(a * z + rot)
                    total += term
                    size = abs(term)
                    biggest = max(biggest, size)
                    bound = abs(q4 * qpow) * exp(a * abs(z.imag)) * Num(a) ** k
                    if bound <= tiny * (abs(total) + tiny) and abs(step) * exp(2 * abs(z.imag)) < Num(1) / 2:
                        break
                    j += 1
                    qpow *= step
                    step *= q * q
                    if j > 10 ** 6:
                        raise ArithmeticError("the theta series converges too slowly")
            if not total or not biggest:
                return total
            lost = _log10_size(biggest) - _log10_size(total)
            if lost <= added + 2:
                return total
            added = lost + 5
            Num.precision = old + added
            z, tau = z + 0, tau + 0
        return total
    finally:
        Num.precision = old


def _theta(n, z, tau, depth=0):
    """theta_n(z | tau) for any tau in the upper half-plane, moving tau to
    where the series is fast and z to the middle of its period box."""
    if depth > 200:
        raise ArithmeticError("couldn't reduce tau")
    shift = round(tau.real)
    if shift:
        tau0 = tau - shift
        if n in (1, 2):
            return exp(I * Num.pi() * shift / 4) * _theta(n, z, tau0, depth + 1)
        if shift % 2:
            n = 7 - n                           # 3 <-> 4
        return _theta(n, z, tau0, depth + 1)
    if tau.imag < Num("0.17"):
        # Jacobi's imaginary transformation tau -> -1/tau
        tp = -1 / tau
        zp = -z / tau
        factor = exp(-ln(-I * tau) / 2) * exp(I * tp * z * z / Num.pi())
        other = {1: 1, 2: 4, 3: 3, 4: 2}[n]
        value = factor * _theta(other, zp, tp, depth + 1)
        return -I * value if n == 1 else value
    # move z into the box |Re z| <= pi/2, |Im z| <= pi Im(tau)/2
    b = round(z.imag / (Num.pi() * tau.imag))
    z1 = z - b * Num.pi() * tau
    a = round(z1.real / Num.pi())
    z0 = z1 - a * Num.pi()
    factor = Num(1)
    if a and n in (1, 2) and a % 2:
        factor = -factor
    if b:
        s = -1 if n in (1, 4) and b % 2 else 1
        factor = factor * s * exp(-I * Num.pi() * tau * b * b - 2 * I * b * z1)
    return factor * _theta_series(n, z0, tau)


def _tau_from_q(q):
    if not q or abs(q) >= 1:
        raise ValueError("the nome q needs 0 < |q| < 1")
    return ln(q) / (I * Num.pi())


@_special_guard
def jtheta(n, z, q, derivative=0):
    """The Jacobi theta functions theta_n(z, q).

    Parameters
    ----------
    n : int
        Which one: 1, 2, 3 or 4.
    z : number
        A real or complex number.
    q : number
        The nome, real or complex, with ``|q| < 1``.
    derivative : int, optional
        Which derivative in z. 0 is the function itself.

    Returns
    -------
    Num
        The value.

    Raises
    ------
    ValueError
        If n isn't 1, 2, 3 or 4, ``|q|`` is 1 or more, or derivative is negative.

    See Also
    --------
    nome : The q for an elliptic function.
    modular_lambda : Made from these.

    Notes
    -----
    They are the same as in mpmath, with sums over k::

        theta_1 = 2 q**(1/4) sum (-1)**k q**(k(k+1)) sin((2k+1) z)
        theta_2 = 2 q**(1/4) sum q**(k(k+1)) cos((2k+1) z)
        theta_3 = 1 + 2 sum q**(k**2) cos(2kz)
        theta_4 = 1 + 2 sum (-1)**k q**(k**2) cos(2kz)

    Examples
    --------
    >>> jtheta(3, 0, 0.1)
    Num('1.2002000020000002000000002000000000020000000000002')
    >>> jtheta(1, pi()/2, 0.1) == jtheta(2, 0, 0.1)
    True
    """
    n = int(n)
    if n not in (1, 2, 3, 4):
        raise ValueError("n should be 1, 2, 3 or 4")
    z, q = Num(z), Num(q)
    k = int(derivative)
    if k < 0:
        raise ValueError("derivative should be 0, 1, 2, ...")
    if not q:
        if n in (1, 2):
            return Num(0)
        return Num(1) if k == 0 else Num(0)
    tau = _tau_from_q(q)
    if k:
        value = _theta_series(n, z, tau, k)
    else:
        value = _theta(n, z, tau)
    return value.real if z.is_real() and q.is_real() and q > 0 else value


# ---- modular forms ----
def _reduce_tau(tau):
    """Move tau into the fundamental domain |Re tau| <= 1/2, |tau| >= 1.
    Returns (tau', [[a, b], [c, d]]) with tau' = (a tau + b)/(c tau + d)."""
    if tau.imag <= 0:
        raise ValueError("tau must be in the upper half-plane (Im tau > 0)")
    a, b, c, d = 1, 0, 0, 1
    for _ in range(10000):
        n = round(tau.real)
        if n:
            tau = tau - n
            a, b = a - n * c, b - n * d
        if abs(tau) < 1 - Num(10) ** -(Num.precision + 5):
            tau = -1 / tau
            a, b, c, d = -c, -d, a, b
        else:
            return tau, (a, b, c, d)
    raise ArithmeticError("couldn't reduce tau")


def _eta_reduced(tau):
    """eta(tau) by the pentagonal-number series (fast when Im tau >= 0.8)."""
    tiny = Num(10) ** -(Num.precision + 3)
    q = exp(2 * I * Num.pi() * tau)
    total = Num(1)
    k = 1
    while True:
        e1 = k * (3 * k - 1) // 2
        e2 = k * (3 * k + 1) // 2
        term = (-1) ** k * (q ** e1 + q ** e2)
        total += term
        if abs(q) ** e1 <= tiny:
            break
        k += 1
    return exp(I * Num.pi() * tau / 12) * total


@_special_guard
def dedekind_eta(tau):
    """The Dedekind eta function.

    Parameters
    ----------
    tau : number
        A complex number with a positive imaginary part.

    Returns
    -------
    Num
        ``q**(1/24) (1 - q) (1 - q**2) (1 - q**3) ...`` with ``q = e**(2 pi i tau)``.

    Raises
    ------
    ValueError
        If the imaginary part of tau isn't positive.

    See Also
    --------
    modular_discriminant : Its 24th power.

    Examples
    --------
    >>> dedekind_eta(I)
    Num('0.76822542232605665900259417957618064451786691446481')
    """
    tau = Num(tau)
    # follow the moves one at a time, using eta(tau + 1) = e^(i pi/12) eta(tau)
    # and eta(-1/tau) = sqrt(-i tau) eta(tau)
    factor = Num(1)
    for _ in range(10000):
        if tau.imag <= 0:
            raise ValueError("tau must be in the upper half-plane (Im tau > 0)")
        n = round(tau.real)
        if n:
            factor *= exp(I * Num.pi() * n / 12)
            tau = tau - n
        if abs(tau) < 1 - Num(10) ** -(Num.precision + 5):
            # eta(tau) = eta(-1/tau) / sqrt(-i tau)
            factor /= exp(ln(-I * tau) / 2)
            tau = -1 / tau
        else:
            return factor * _eta_reduced(tau)
    raise ArithmeticError("couldn't reduce tau")


@_special_guard
def kleinj(tau):
    """Klein's invariant J(tau).

    Parameters
    ----------
    tau : number
        A complex number with a positive imaginary part.

    Returns
    -------
    Num
        J(tau), with J(i) = 1.

    Raises
    ------
    ValueError
        If the imaginary part of tau isn't positive.

    See Also
    --------
    jinvariant : 1728 times this.

    Examples
    --------
    >>> kleinj(I)
    Num('1')
    >>> kleinj(2 * I)
    Num('166.375')
    """
    tau, _ = _reduce_tau(Num(tau))
    t2, t3, t4 = (_theta(k, Num(0), tau) for k in (2, 3, 4))
    P = (t2 ** 8 + t3 ** 8 + t4 ** 8) ** 3
    Q = 54 * (t2 * t3 * t4) ** 8
    return P / Q


@_special_guard
def jinvariant(tau):
    """The j-invariant j(tau).

    Parameters
    ----------
    tau : number
        A complex number with a positive imaginary part.

    Returns
    -------
    Num
        j(tau), with j(i) = 1728.

    Raises
    ------
    ValueError
        If the imaginary part of tau isn't positive.

    See Also
    --------
    kleinj : Without the factor 1728.

    Notes
    -----
    It doesn't change if you replace tau by tau + 1 or -1/tau. It starts as 1/q + 744 + 196884 q +
    ..., with ``q = e**(2 pi i tau)``.

    Examples
    --------
    >>> jinvariant(I)
    Num('1728')
    >>> jinvariant(2 * I)
    Num('287496')
    """
    tau, _ = _reduce_tau(Num(tau))
    t2, t3, t4 = (_theta(k, Num(0), tau) for k in (2, 3, 4))
    return 32 * (t2 ** 8 + t3 ** 8 + t4 ** 8) ** 3 / (t2 * t3 * t4) ** 8


def _eisenstein_series(k, tau):
    """E_k by its q-series sum sigma_(k-1)(n) q^n = sum n^(k-1) q^n/(1 - q^n)."""
    tiny = Num(10) ** -(Num.precision + 3)
    q = exp(2 * I * Num.pi() * tau)
    total = Num(0)
    qn = Num(1)
    n = 1
    while True:
        qn *= q
        term = Num(n) ** (k - 1) * qn / (1 - qn)
        total += term
        if abs(term) <= tiny * (abs(total) + 1) and n > 2:
            break
        n += 1
    bn, bd = _bernoulli_fraction(k)
    return 1 - Num(2 * k * bd) / bn * total


@_special_guard
def eisenstein(k, tau):
    """The Eisenstein series E_k(tau).

    Parameters
    ----------
    k : int
        The weight, an even number of 2 or more.
    tau : number
        A complex number with a positive imaginary part.

    Returns
    -------
    Num
        1 - 2k/B_k times the sum of ``sigma_(k-1)(n) q**n``, with ``q = e**(2 pi i tau)`` and
        B_k a Bernoulli number.

    Raises
    ------
    ValueError
        If k isn't an even number of 2 or more, or the imaginary part of tau isn't positive.

    See Also
    --------
    divisor_sigma : The coefficients.

    Notes
    -----
    For k of 4 and more it is a modular form of weight k. E_2 almost is one.

    Examples
    --------
    >>> eisenstein(4, I)
    Num('1.4557628922687093224624220035988692874323945855282')
    >>> eisenstein(8, I) / eisenstein(4, I)**2
    Num('1')
    """
    k = int(k)
    if k < 2 or k % 2:
        raise ValueError("k should be an even number, 2 or more")
    tau = Num(tau)
    reduced, (a, b, c, d) = _reduce_tau(tau)
    # reduced = (a tau + b)/(c tau + d); E_k(reduced) = (c tau + d)^k E_k(tau) (+ a term for k = 2)
    w = c * tau + d
    value = _eisenstein_series(k, reduced)
    if k == 2:
        value = value - 6 * c * w / (Num.pi() * I)
    return value / w ** k


@_special_guard
def modular_lambda(tau):
    """The modular lambda function.

    Parameters
    ----------
    tau : number
        A complex number with a positive imaginary part.

    Returns
    -------
    Num
        ``(theta_2 / theta_3)**4`` at z = 0, with nome ``e**(i pi tau)``.

    Raises
    ------
    ValueError
        If the imaginary part of tau isn't positive.

    See Also
    --------
    jtheta : The theta functions.
    ellipk : lambda(tau) is m if tau is i K(1 - m) / K(m).

    Examples
    --------
    >>> modular_lambda(I)
    Num('0.5')
    """
    tau = Num(tau)
    if tau.imag <= 0:
        raise ValueError("tau must be in the upper half-plane (Im tau > 0)")
    zero = Num(0)
    return (_theta(2, zero, tau) / _theta(3, zero, tau)) ** 4


@_special_guard
def modular_discriminant(tau):
    """The modular discriminant Delta(tau).

    Parameters
    ----------
    tau : number
        A complex number with a positive imaginary part.

    Returns
    -------
    Num
        ``q (1 - q)**24 (1 - q**2)**24 ...`` with ``q = e**(2 pi i tau)``.

    Raises
    ------
    ValueError
        If the imaginary part of tau isn't positive.

    See Also
    --------
    ramanujan_tau : Its coefficients.
    dedekind_eta : This is its 24th power.

    Notes
    -----
    It is a cusp form of weight 12.

    Examples
    --------
    >>> modular_discriminant(I)
    Num('0.0017853698506421519043430549603422623105811098636164')
    """
    tau = Num(tau)
    return dedekind_eta(tau) ** 24
