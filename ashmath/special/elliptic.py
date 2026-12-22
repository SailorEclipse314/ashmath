"""Elliptic integrals and Jacobi elliptic functions."""

from ..core.arithmetic import _to_int
from ..core.num import I, Num
from ..core.functions import (
    acos, acosh, asin, conjugate, cos, cosh, exp, ln, sin, sinh, sqrt, tan, tanh)
from ..core.precision import _accurate_sum, _log10_size, _special_guard, _with_digits
from ..calculus.integrals import integral
from .theta_modular import _theta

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
    """Carlson's symmetric elliptic integral of the first kind
    R_F(x, y, z) = 1/2 integral of ((t+x)(t+y)(t+z))**(-1/2) from 0 to infinity."""
    return _rf(Num(x), Num(y), Num(z))


@_special_guard
def elliprc(x, y, pv=True):
    """Carlson's degenerate integral R_C(x, y) = R_F(x, y, y); for y < 0 the
    Cauchy principal value (pv=False gives the complex value instead)."""
    return _rc(Num(x), Num(y), pv)


@_special_guard
def elliprj(x, y, z, p):
    """Carlson's symmetric elliptic integral of the third kind
    R_J(x, y, z, p) = 3/2 integral of 1/((t+p) sqrt((t+x)(t+y)(t+z))) from 0 to infinity."""
    return _rj(Num(x), Num(y), Num(z), Num(p))


@_special_guard
def elliprd(x, y, z):
    """Carlson's elliptic integral of the second kind R_D(x, y, z) = R_J(x, y, z, z)."""
    x, y, z = Num(x), Num(y), Num(z)
    return _rj(x, y, z, z)


@_special_guard
def elliprg(x, y, z):
    """Carlson's completely symmetric elliptic integral of the second kind R_G(x, y, z)."""
    return _rg(Num(x), Num(y), Num(z))


def _ellipk(m):
    if m == 1:
        raise ValueError("K(m) is infinite at m = 1")
    return _rf(Num(0), 1 - m, Num(1))


def _ellipe(m):
    if m == 1:
        return Num(1)
    y = 1 - m
    return _accurate_sum(lambda: [_rf(Num(0), y, Num(1)), -m * _rj(Num(0), y, Num(1), Num(1)) / 3])


@_special_guard
def ellipk(m):
    """The complete elliptic integral of the first kind
    K(m) = integral of 1/sqrt(1 - m sin(t)**2) from 0 to pi/2 (parameter m = k**2)."""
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
    """The incomplete elliptic integral of the first kind
    F(phi, m) = integral of 1/sqrt(1 - m sin(t)**2) from 0 to phi."""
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
    """The elliptic integral of the second kind:
        ellipe(m)        complete:   E(m) = integral of sqrt(1 - m sin(t)**2) from 0 to pi/2
        ellipe(phi, m)   incomplete: the same integral from 0 to phi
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
    """The elliptic integral of the third kind:
        ellippi(n, m)        complete:   integral of dt/((1 - n sin(t)**2) sqrt(1 - m sin(t)**2)) from 0 to pi/2
        ellippi(n, phi, m)   incomplete: the same integral from 0 to phi
    For n > 1 the integrand has a pole; the value is mpmath's (the pole
    passed on one side), not the principal value."""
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
    """The elliptic nome q = exp(-pi K(1-m)/K(m)) for parameter m."""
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
    """The Jacobi elliptic functions: kind is 'sn', 'cn', 'dn', or any of
    the twelve two-letter names made from s, c, d, n ('ns', 'sc', 'cd', ...).

        ellipfun('sn', u, m)        # sn(u | m), parameter m = k**2
        ellipfun('sn', u, 0)        # sin(u)
        ellipfun('sn', u, 1)        # tanh(u)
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
    """The Jacobi amplitude am(u | m) for real u and real m < 1: the angle
    with F(am(u), m) = u, so sn = sin(am) and cn = cos(am)."""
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
