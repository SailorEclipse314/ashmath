"""Elliptic integrals and Jacobi elliptic functions."""

from ..core.arithmetic import _to_int
from ..core.num import I, Num
from ..core.functions import (
    acos, acosh, asin, conjugate, cos, cosh, exp, ln, sin, sinh, sqrt, tan, tanh)
from ..core.precision import _accurate_sum, _log10_size, _special_guard, _with_digits
from ..calculus.integrals import integral
from .theta_modular import _theta

try:
    from .. import _native
    _native.polygamma
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["elliprf", "elliprc", "elliprj", "elliprd", "elliprg", "ellipk", "ellipe", "ellipf",
           "ellippi", "nome", "ellipfun", "jacobi_am"]


# ---------------------------------------------------------------------------
# Elliptic integrals (Carlson forms and Legendre forms), theta functions,
# Jacobi elliptic functions and modular forms
# ---------------------------------------------------------------------------

def _carlson_tol():
    return Num(10) ** -(Num.precision + 2)


def _rc(x, y, pv=True):
    if y == 0:
        raise ValueError("R_C(x, 0) is infinite")
    if x == 0:
        return Num.pi() / sqrt(y) / 2
    if pv and y.is_real() and y < 0:                   # Cauchy principal value
        return sqrt(x / (x - y)) * _rc(x - y, -y)
    if x == y:
        return 1 / sqrt(x)
    extra = 2 * max(0, _log10_size(x) - _log10_size(x - y)) + 5

    def work(x, y):
        if x.is_real() and y.is_real():
            a = sqrt(x / y)
            if x < y:
                return acos(a) / sqrt(y - x)
            return acosh(a) / sqrt(x - y)
        sx, sy = sqrt(x), sqrt(y)
        return acos(sx / sy) / (sqrt(1 - x / y) * sy)
    return _with_digits(extra, work, x, y)


def _rf(x, y, z):
    if y == z:
        return _rc(x, y)
    if x == z:
        return _rc(y, x)
    if x == y:
        return _rc(z, x)
    xm, ym, zm = x, y, z
    A0 = Am = (x + y + z) / 3
    Q = exp(-ln(3 * _carlson_tol()) / 6) * max(abs(A0 - x), abs(A0 - y), abs(A0 - z))
    pow4 = Num(1)
    quarter = Num(1) / 4
    while True:
        xs, ys, zs = sqrt(xm), sqrt(ym), sqrt(zm)
        lm = xs * ys + xs * zs + ys * zs
        Am1 = (Am + lm) * quarter
        xm, ym, zm = (xm + lm) * quarter, (ym + lm) * quarter, (zm + lm) * quarter
        if pow4 * Q < abs(Am):
            break
        Am = Am1
        pow4 *= quarter
    t = pow4 / Am
    X = (A0 - x) * t
    Y = (A0 - y) * t
    Z = -X - Y
    E2 = X * Y - Z * Z
    E3 = X * Y * Z
    return exp(-ln(Am) / 2) * (9240 - 924 * E2 + 385 * E2 * E2 + 660 * E3 - 630 * E2 * E3) / 9240


def _rj(x, y, z, p):
    if not p:
        raise ValueError("R_J is infinite when p = 0")
    if (not x) + (not y) + (not z) > 1:
        raise ValueError("R_J is infinite when two of x, y, z are 0")
    if p.is_real() and p < 0 and all(t.is_real() and t >= 0 for t in (x, y, z)):
        # DLMF 19.20.14 gives the principal value from an R_J with p > 0;
        # the integral passing just above the pole adds -3 pi i/(2 sqrt(...))
        a, b, c = sorted([x, y, z])
        q = -p
        pp = (c * (a + b + q) - a * b) / (c + q)
        pv = _accurate_sum(lambda: [(pp - c) * _rj(a, b, c, pp), -3 * _rf(a, b, c),
                                    3 * sqrt(a * b * c / (a * b + pp * q)) * _rc(a * b + pp * q, pp * q)]) / (q + c)
        return pv - 3 * Num.pi() * I / (2 * sqrt((x + q) * (y + q) * (z + q)))
    initial = Num(0)
    ok = x.real >= 0 and y.real >= 0 and z.real >= 0 and p.real > 0
    if not ok and (x == p or y == p or z == p):
        ok = True
    if not ok and (p.imag or p.real >= 0):
        if (x.is_real() and x >= 0 and conjugate(y) == z) or \
           (y.is_real() and y >= 0 and conjugate(x) == z) or \
           (z.is_real() and z >= 0 and conjugate(x) == y):
            ok = True
    if not ok:
        # integrate past the trouble first, then use Carlson's method from there
        N = Num(_to_int((-min(x.real, y.real, z.real, p.real))._re) + 2)
        params = [x, y, z, p]
        if all(t.imag >= 0 or t.real > 0 for t in params):
            margin = I
        elif all(t.imag < 0 or t.real > 0 for t in params):
            margin = -I
        else:
            margin = Num(1)
            for t in params:
                if t.imag >= 0 or t.real > 0:
                    continue
                margin = min(margin, abs(t.imag) / 2)
            margin = margin * I
        N = N + margin
        # t = u^2 (same straight path from 0 to N) removes a 1/sqrt(t) at t = 0
        G = lambda u: 2 * u / (sqrt(u * u + x) * sqrt(u * u + y) * sqrt(u * u + z) * (u * u + p))
        initial = Num(3) / 2 * integral(0, sqrt(N), G, precision=Num.precision + 5)
        x, y, z, p = x + N, y + N, z + N, p + N
    xm, ym, zm, pm = x, y, z, p
    A0 = Am = (x + y + z + 2 * p) / 5
    delta = (p - x) * (p - y) * (p - z)
    Q = exp(-ln(_carlson_tol() / 4) / 6) * max(abs(A0 - x), abs(A0 - y), abs(A0 - z), abs(A0 - p))
    quarter = Num(1) / 4
    pow4 = Num(1)
    S = Num(0)
    while True:
        sx, sy, sz, sp = sqrt(xm), sqrt(ym), sqrt(zm), sqrt(pm)
        lm = sx * sy + sx * sz + sy * sz
        Am1 = (Am + lm) * quarter
        xm, ym, zm, pm = (xm + lm) * quarter, (ym + lm) * quarter, (zm + lm) * quarter, (pm + lm) * quarter
        dm = (sp + sx) * (sp + sy) * (sp + sz)
        em = delta * pow4 ** 3 / (dm * dm)
        if pow4 * Q < abs(Am):
            break
        S += _rc(Num(1), 1 + em) * pow4 / dm
        pow4 *= quarter
        Am = Am1
    t = pow4 / Am
    X, Y, Z = (A0 - x) * t, (A0 - y) * t, (A0 - z) * t
    P = (-X - Y - Z) / 2
    E2 = X * Y + X * Z + Y * Z - 3 * P * P
    E3 = X * Y * Z + 2 * E2 * P + 4 * P ** 3
    E4 = (2 * X * Y * Z + E2 * P + 3 * P ** 3) * P
    E5 = X * Y * Z * P * P
    poly = 24024 - 5148 * E2 + 2457 * E2 * E2 + 4004 * E3 - 4158 * E2 * E3 - 3276 * E4 + 2772 * E5
    return initial + pow4 * exp(-ln(Am) * 3 / 2) * poly / 24024 + 6 * S


def _rg(x, y, z):
    zeros = (not x) + (not y) + (not z)
    if zeros == 3:
        return Num(0)
    if zeros == 2:
        return sqrt(x + y + z) / 2
    if zeros == 1 and not z:
        x, z = z, x
    return _accurate_sum(lambda: [z * _rf(x, y, z) / 2,
                                  -(x - z) * (y - z) * _rj(x, y, z, z) / 6,
                                  sqrt(x) * sqrt(y) / (2 * sqrt(z))])


@_special_guard
def elliprf(x, y, z):
    """Carlson's elliptic integral of the first kind R_F(x, y, z).

    Parameters
    ----------
    x, y, z : number
        Real or complex numbers. At most one can be 0.

    Returns
    -------
    Num
        Half the integral of 1/sqrt((t + x) (t + y) (t + z)) over t from 0 to infinity.

    Raises
    ------
    ValueError
        If two of them are 0.

    See Also
    --------
    ellipk, ellipf : Legendre's form.
    elliprj, elliprd, elliprg : The other Carlson integrals.

    Notes
    -----
    The order of x, y and z makes no difference.

    Examples
    --------
    >>> elliprf(0, 1, 2)
    1.3110287771460599052324197949455597068413774757158
    """
    return _rf(Num(x), Num(y), Num(z))


@_special_guard
def elliprc(x, y, pv=True):
    """Carlson's elliptic integral R_C(x, y), which is R_F(x, y, y).

    Parameters
    ----------
    x, y : number
        Real or complex numbers. y can't be 0.
    pv : bool, optional
        What to do if y is negative: True gives the principal value and False a complex value.

    Returns
    -------
    Num
        The value.

    Raises
    ------
    ValueError
        If y is 0.

    See Also
    --------
    elliprf : The general case.

    Notes
    -----
    It isn't really an elliptic integral: it can be written with atan or ln.

    Examples
    --------
    >>> elliprc(1, 2)
    0.78539816339744830961566084581987572104929234984378
    >>> elliprc(1, -2)
    0.38017299815047317376554712744020291210081386547359
    >>> elliprc(1, -2, pv=False)
    0.38017299815047317376554712744020291210081386547359 + 0.90689968211710892529703912882107786614203312404637i
    """
    return _rc(Num(x), Num(y), pv)


@_special_guard
def elliprj(x, y, z, p):
    """Carlson's elliptic integral of the third kind R_J(x, y, z, p).

    Parameters
    ----------
    x, y, z : number
        Real or complex numbers. At most one can be 0.
    p : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        3/2 times the integral of 1/((t + p) sqrt((t + x) (t + y) (t + z))) over t from 0 to
        infinity.

    Raises
    ------
    ValueError
        If p is 0, or two of x, y, z are.

    See Also
    --------
    ellippi : Legendre's form.

    Examples
    --------
    >>> elliprj(1, 2, 3, 4)
    0.23984809974956776217586167104163918463893640226325
    """
    return _rj(Num(x), Num(y), Num(z), Num(p))


@_special_guard
def elliprd(x, y, z):
    """Carlson's elliptic integral of the second kind R_D(x, y, z).

    Parameters
    ----------
    x, y, z : number
        Real or complex numbers. z can't be 0, and at most one of x and y can.

    Returns
    -------
    Num
        R_J(x, y, z, z).

    Raises
    ------
    ValueError
        If z is 0, or both x and y are.

    See Also
    --------
    elliprj : The general case.
    ellipe : Legendre's form.

    Examples
    --------
    >>> elliprd(0, 2, 1)
    1.7972103521033883111598837384204858173408189948235
    """
    x, y, z = Num(x), Num(y), Num(z)
    return _rj(x, y, z, z)


@_special_guard
def elliprg(x, y, z):
    """Carlson's elliptic integral R_G(x, y, z).

    Parameters
    ----------
    x, y, z : number
        Real or complex numbers.

    Returns
    -------
    Num
        The value.

    See Also
    --------
    ellipe : Legendre's form.
    elliprf : The first kind.

    Notes
    -----
    The order of x, y and z makes no difference. The surface of an ellipsoid with half axes a, b and
    c is ``4 pi R_G(a**2 b**2, a**2 c**2, b**2 c**2)``.

    Examples
    --------
    A sphere of radius 1:

    >>> 4 * pi() * elliprg(1, 1, 1)
    12.5663706143591729538505735331180115367886775975
    """
    return _rg(Num(x), Num(y), Num(z))


def _ellipk(m):
    if m == 1:
        raise ValueError("K(m) is infinite at m = 1")
    if _native and m.is_real() and m < 1:
        return _native.elliptic_K_and_E(m)[0]
    return _rf(Num(0), 1 - m, Num(1))


def _ellipe(m):
    if m == 1:
        return Num(1)
    if _native and m.is_real() and m < 1:
        return _native.elliptic_K_and_E(m)[1]
    y = 1 - m
    return _accurate_sum(lambda: [_rf(Num(0), y, Num(1)), -m * _rj(Num(0), y, Num(1), Num(1)) / 3])


@_special_guard
def ellipk(m):
    """The complete elliptic integral of the first kind K(m).

    Parameters
    ----------
    m : number
        The parameter, real or complex. It is the square of the modulus k.

    Returns
    -------
    Num
        The integral of ``1/sqrt(1 - m sin(t)**2)`` over t from 0 to pi/2.

    Raises
    ------
    ValueError
        If m is 1, where it is infinite.

    See Also
    --------
    ellipf : The incomplete integral.
    ellipe : The second kind.
    agm : How it is worked out.

    Notes
    -----
    Some books write K(k) with the modulus k. Then use ``ellipk(k**2)``.

    Examples
    --------
    >>> ellipk(0)
    1.5707963267948966192313216916397514420985846996876
    >>> ellipk(0.5)
    1.8540746773013719184338503471952600462175988235218
    """
    return _ellipk(Num(m))


def _phi_reduce(phi):
    """phi = z + pi d with |Re z| <= pi/2; returns (z, d)."""
    x = phi.real
    if abs(x) > Num.pi() / 2:
        d = round(x / Num.pi())
        return phi - Num.pi() * d, d
    return phi, 0


@_special_guard
def ellipf(phi, m):
    """The incomplete elliptic integral of the first kind F(phi, m).

    Parameters
    ----------
    phi : number
        The angle, real or complex.
    m : number
        The parameter, real or complex. It is the square of the modulus k.

    Returns
    -------
    Num
        The integral of ``1/sqrt(1 - m sin(t)**2)`` over t from 0 to phi.

    Raises
    ------
    ValueError
        If m is 1 and phi is pi/2 or more, where it is infinite.

    See Also
    --------
    ellipk : The complete integral, with phi = pi/2.
    jacobi_am : The inverse.

    Examples
    --------
    >>> ellipf(1, 0.5)
    1.0832167728451687504441324515653146878489466414053
    """
    phi, m = Num(phi), Num(m)
    if not m:
        return phi
    if not phi:
        return Num(0)
    Num.precision += max(0, _log10_size(phi.real))
    z, d = _phi_reduce(phi)
    if m == 1 and d:
        raise ValueError("F(phi, 1) is infinite for |Re phi| > pi/2")
    P = 2 * d * _ellipk(m) if d else Num(0)
    c, s = cos(z), sin(z)
    return s * _rf(c * c, 1 - m * s * s, Num(1)) + P


@_special_guard
def ellipe(*args):
    """The elliptic integral of the second kind.

    There are two forms: ellipe(m) is the complete integral E(m), and ellipe(phi, m) the incomplete
    one E(phi, m).

    Parameters
    ----------
    *args : number
        m, or phi and m. All can be real or complex. m is the square of the modulus k.

    Returns
    -------
    Num
        The integral of ``sqrt(1 - m sin(t)**2)`` over t from 0 to pi/2, or to phi.

    See Also
    --------
    ellipk : The first kind.

    Notes
    -----
    The length around an ellipse with half axes a and b is ``4 a E(1 - b**2/a**2)``, if a is the
    longer one.

    Examples
    --------
    >>> ellipe(0.5)
    1.3506438810476755025201747353387258413495223669244
    >>> ellipe(1, 0.5)
    0.92732988362444006696590416496076053176960190095023
    """
    if len(args) == 1:
        return _ellipe(Num(args[0]))
    phi, m = Num(args[0]), Num(args[1])
    if not m:
        return phi
    if not phi:
        return Num(0)
    Num.precision += max(0, _log10_size(phi.real))
    z, d = _phi_reduce(phi)
    P = 2 * d * _ellipe(m) if d else Num(0)

    def terms():
        c, s = cos(z), sin(z)
        x, y = c * c, 1 - m * s * s
        return [s * _rf(x, y, Num(1)), -m * s ** 3 * _rj(x, y, Num(1), Num(1)) / 3]
    return _accurate_sum(terms) + P


def _ellippi(n, z, m, complete):
    if complete:
        if m == 1 or n == 1:
            raise ValueError("Pi(n, m) is infinite when m = 1 or n = 1")
        c, s, P = Num(0), Num(1), Num(0)
    else:
        if not z:
            return Num(0)
        Num.precision += max(0, _log10_size(z.real))
        z, d = _phi_reduce(z)
        P = 2 * d * _ellippi(n, None, m, True) if d else Num(0)
        c, s = cos(z), sin(z)

    def terms():
        x, y = c * c, 1 - m * s * s
        return [s * _rf(x, y, Num(1)), n * s ** 3 * _rj(x, y, Num(1), 1 - n * s * s) / 3]
    return _accurate_sum(terms) + P


@_special_guard
def ellippi(*args):
    """The elliptic integral of the third kind.

    There are two forms: ellippi(n, m) is the complete integral, and ellippi(n, phi, m) the
    incomplete one.

    Parameters
    ----------
    *args : number
        n and m, or n, phi and m. All can be real or complex.

    Returns
    -------
    Num
        The integral of ``1/((1 - n sin(t)**2) sqrt(1 - m sin(t)**2))`` over t from 0 to pi/2,
        or to phi.

    Raises
    ------
    ValueError
        If the complete integral is infinite, at n = 1 or m = 1.

    See Also
    --------
    ellipk : The first kind.

    Notes
    -----
    For n above 1 it goes past a point where the function is infinite. You get the value that passes
    it on one side, like in mpmath, and not the principal value.

    Examples
    --------
    >>> ellippi(0.25, 0.5)
    2.1676193607665559599061575715383974749391430104821
    >>> ellippi(0.25, 1, 0.5)
    1.1716354216186771870484255403296551761503607721364
    """
    if len(args) == 2:
        return _ellippi(Num(args[0]), None, Num(args[1]), True)
    n, phi, m = (Num(a) for a in args)
    return _ellippi(n, phi, m, False)


# ---- Jacobi elliptic functions ----
_JACOBI = {
    'sn': ([3], [2], [1], [4], 'sin', 'tanh'),
    'cn': ([4], [2], [2], [4], 'cos', 'sech'),
    'dn': ([4], [3], [3], [4], '1', 'sech'),
    'ns': ([2], [3], [4], [1], 'csc', 'coth'),
    'nc': ([2], [4], [4], [2], 'sec', 'cosh'),
    'nd': ([3], [4], [4], [3], '1', 'cosh'),
    'sc': ([3], [4], [1], [2], 'tan', 'sinh'),
    'sd': ([3, 3], [2, 4], [1], [3], 'sin', 'sinh'),
    'cd': ([3], [2], [2], [3], 'cos', '1'),
    'cs': ([4], [3], [2], [1], 'cot', 'csch'),
    'dc': ([2], [3], [3], [2], 'sec', '1'),
    'ds': ([2, 4], [3, 3], [3], [1], 'csc', 'csch'),
    'cc': None, 'ss': None, 'nn': None, 'dd': None,
}


def _nome_tau(m):
    """tau = i K(1-m)/K(m), so the nome is q = e^(i pi tau)."""
    return I * _ellipk(1 - m) / _ellipk(m)


@_special_guard
def nome(m):
    """The elliptic nome q for a parameter m.

    Parameters
    ----------
    m : number
        The parameter, real or complex. It is the square of the modulus k.

    Returns
    -------
    Num
        ``e**(-pi K(1 - m) / K(m))``.

    See Also
    --------
    jtheta : Takes q.
    ellipk : The function K.

    Notes
    -----
    m can also be a real Interval between 0 and 1. Then the answer is an Interval that is sure to hold every value.

    Examples
    --------
    >>> nome(0.5)
    0.043213918263772249774417737171728011275728109810633
    >>> exp(-pi())
    0.043213918263772249774417737171728011275728109810633
    """
    m = Num(m)
    if not m:
        return Num(0)
    if m == 1:
        return Num(1)
    v = exp(I * Num.pi() * _nome_tau(m))
    if m.is_real() and m < 1:
        return v.real
    return v


def _elementary(name, u):
    if name == '1':
        return Num(1)
    table = {'sin': sin, 'cos': cos, 'tan': tan, 'tanh': tanh, 'sinh': sinh, 'cosh': cosh,
             'sec': lambda x: 1 / cos(x), 'csc': lambda x: 1 / sin(x), 'cot': lambda x: cos(x) / sin(x),
             'sech': lambda x: 1 / cosh(x), 'coth': lambda x: cosh(x) / sinh(x),
             'csch': lambda x: 1 / sinh(x)}
    return table[name](u)


@_special_guard
def ellipfun(kind, u, m):
    """The Jacobi elliptic functions sn, cn, dn and nine more.

    Parameters
    ----------
    kind : str
        Two letters from s, c, d and n, like "sn" or "cd".
    u : number
        A real or complex number.
    m : number
        The parameter, real or complex. It is the square of the modulus k.

    Returns
    -------
    Num
        The value.

    Raises
    ------
    ValueError
        If there is no such kind, or m doesn't work.

    See Also
    --------
    jacobi_am : The angle am(u), with sn = sin(am) and cn = cos(am).

    Notes
    -----
    For m = 0, sn is sin, and for m = 1 it is tanh.

    Examples
    --------
    >>> ellipfun("sn", 1, 0.5)
    0.80300182489564388763939734281898963119329431918423
    >>> ellipfun("sn", 1, 0.5)**2 + ellipfun("cn", 1, 0.5)**2
    1
    """
    if kind not in _JACOBI:
        raise ValueError("kind should be two letters from s, c, d, n, like 'sn'")
    spec = _JACOBI[kind]
    u, m = Num(u), Num(m)
    if spec is None:
        return Num(1)
    if not m:
        value = _elementary(spec[4], u)
    elif m == 1:
        value = _elementary(spec[5], u)
    else:
        tau = _nome_tau(m)
        if tau.imag <= 0:
            raise ValueError("ellipfun: this m gives a nome with |q| >= 1")
        zero = Num(0)
        t = u / _theta(3, zero, tau) ** 2
        value = Num(1)
        for a in spec[0]:
            value *= _theta(a, zero, tau)
        for b in spec[1]:
            value /= _theta(b, zero, tau)
        for c in spec[2]:
            value *= _theta(c, t, tau)
        for d in spec[3]:
            value /= _theta(d, t, tau)
    return value.real if u.is_real() and m.is_real() else value


@_special_guard
def jacobi_am(u, m):
    """The Jacobi amplitude am(u, m).

    Parameters
    ----------
    u : number
        A real number.
    m : number
        The parameter, a real number below 1.

    Returns
    -------
    Num
        The angle phi with ellipf(phi, m) = u.

    Raises
    ------
    ValueError
        If u isn't real, or m isn't real or is 1 or more.

    See Also
    --------
    ellipf : The inverse.
    ellipfun : The elliptic functions.

    Examples
    --------
    >>> jacobi_am(1, 0.5)
    0.93231507988385386595169561051625772744477372520109
    >>> sin(jacobi_am(1, 0.5))
    0.80300182489564388763939734281898963119329431918422
    """
    u, m = Num(u), Num(m)
    if not (u.is_real() and m.is_real()) or m >= 1:
        raise ValueError("jacobi_am is for real u and real m < 1")
    if not m:
        return u
    K = _ellipk(m)
    d = round(u / (2 * K))
    u0 = u - 2 * K * d
    sn = ellipfun('sn', u0, m)
    return asin(sn) + Num.pi() * d
