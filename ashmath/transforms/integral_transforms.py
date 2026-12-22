"""Fourier, Laplace, Mellin, Hankel and Hilbert transforms, and their inverses."""

from ..core.num import I, Num
from ..core.functions import cos, exp, ln, sin
from ..core.expressions import _Formula
from ..core.precision import _round_to
from . import formulas
from .formulas import _Transform
from .half_line import (
    _checked_breaks, _digits_wanted, _FAILS, _half_line, _remembered, _working)

__all__ = ["fourier_transform", "inverse_fourier_transform", "sine_transform",
           "inverse_sine_transform", "cosine_transform", "inverse_cosine_transform",
           "laplace_transform", "inverse_laplace_transform", "mellin_transform",
           "inverse_mellin_transform", "hankel_transform", "inverse_hankel_transform",
           "hilbert_transform", "inverse_hilbert_transform"]


def _function_or_value(value, x, f, name, find, var, precision):
    """value(x), or without an x a function that prints as a formula if there
    is one. find looks for it (see formulas.py); var is its variable."""
    if not callable(f) or isinstance(f, Num):
        raise TypeError(f"{name} needs a function, like lambda t: exp(-t**2)")
    return _Transform(name, f, value, find, var, precision) if x is None else value(x)


def _plain(f):
    """f, or the bare formula if f is a transform that has one. The integral
    for an inverse goes to places where the first integral doesn't exist."""
    return _Formula(f.tree, f.vars) if isinstance(f, _Transform) and f.tree is not None else f


def _real(x, what):
    x = Num(x)
    if not x.is_real():
        raise ValueError(f"{what} must be real")
    return x


# ---- Fourier ----

def _two_sided(f, w, p, breaks):
    """The integral of f(t) e**(-i*w*t) over all t. The two halves are folded
    together: f(t) + f(-t) goes with cos and f(t) - f(-t) with sin."""
    breaks = [abs(b) for b in breaks]
    size = abs(w)
    f = _remembered(f)                         # both halves use the same points
    even = _half_line(lambda t: (f(t) + f(-t)) * cos(size * t), p, size, breaks)
    if not w:
        return even
    odd = _half_line(lambda t: (f(t) - f(-t)) * sin(size * t), p, size, breaks)
    return even - I * odd if w > 0 else even + I * odd


def fourier_transform(f, w=None, breaks=(), precision=None):
    """The Fourier transform of f at the angular frequency w:

        F(w) = integral of f(t) * e**(-i*w*t) for t from -inf to inf

        fourier_transform(lambda t: exp(-t**2), 1)     # sqrt(pi) * e**(-1/4)
        F = fourier_transform(lambda t: exp(-abs(t)))  # a function
        F(2)                                           # 2/5
        print(F)                                       # lambda w: 2/(w**2 + 1)

    Without w it gives a new function, which prints as a formula if one is
    found. F(w) then comes from the formula, to Num.precision digits. breaks lists the places where f jumps,
    has a corner, or has a narrow peak far from 0 (0 itself is never needed):

        pulse = lambda t: 1 if abs(t) < 1 else 0
        fourier_transform(pulse, 2, breaks=[-1, 1])    # sin(2)

    precision is the number of significant digits, normally 15. A result far
    smaller than f, by more than that many digits, shows as 0. If f doesn't
    die away but swings, like cos(t), you get the value where the swings
    cancel out, which may be 0. For frequencies in cycles, use w = 2*pi()*k.
    """
    breaks = _checked_breaks(breaks)

    def value(w):
        p = _digits_wanted(precision)
        v = _two_sided(f, _real(w, "w"), p, breaks)
        return _round_parts(v, p)
    return _function_or_value(value, w, f, "fourier_transform", formulas._fourier, "w", precision)


def inverse_fourier_transform(F, t=None, breaks=(), precision=None):
    """The function whose Fourier transform is F, at t:

        f(t) = 1/(2*pi) * integral of F(w) * e**(i*w*t) for w from -inf to inf

        inverse_fourier_transform(lambda w: 2/(1 + w**2), 1)     # e**(-1)

    Works like fourier_transform(), also with formulas. breaks are places on the w line. Where f
    jumps, the answer is halfway between the two sides. Give F as a formula if
    you can: F = fourier_transform(f) works too, but can take minutes, because
    it does an integral for each of the many values of F that this needs.
    """
    breaks = _checked_breaks(breaks)

    def value(t):
        p = _digits_wanted(precision)
        v = _two_sided(F, -_real(t, "t"), p + 2, breaks)
        with _working(p):
            v = v / (2 * Num.pi())
        return _round_parts(v, p)
    return _function_or_value(value, t, F, "inverse_fourier_transform",
                              formulas._inverse_fourier, "t", precision)


def _round_parts(v, p):
    """v with its real and imaginary parts rounded to p digits each."""
    return Num(_round_to(v.real, abs(v.real), p), _round_to(v.imag, abs(v.imag), p))


def _one_sided(name, kind, inverse, f, x, breaks, precision):
    breaks = _checked_breaks(breaks)
    wave = sin if kind == "sin" else cos

    def value(x):
        p = _digits_wanted(precision)
        x = _real(x, "the frequency" if not inverse else "t")
        if kind == "sin" and not x:
            return Num(0)
        size = abs(x)
        v = _half_line(lambda t: f(t) * wave(size * t), p + 2, size, breaks)
        with _working(p):
            v = (-v if kind == "sin" and x < 0 else v) * (2 / Num.pi() if inverse else 1)
        return _round_parts(v, p)
    return _function_or_value(value, x, f, name, formulas._one_sided(kind, inverse),
                              "t" if inverse else "w", precision)


def sine_transform(f, w=None, breaks=(), precision=None):
    """The Fourier sine transform of f at w:

        F(w) = integral of f(t) * sin(w*t) for t from 0 to inf

        sine_transform(lambda t: exp(-t), 2)           # 2/5
        print(sine_transform(lambda t: exp(-t)))       # lambda w: w/(w**2 + 1)

    Without w it gives a function. See fourier_transform() for the options.
    """
    return _one_sided("sine_transform", "sin", False, f, w, breaks, precision)


def inverse_sine_transform(F, t=None, breaks=(), precision=None):
    """The function whose sine transform is F, at t:

        f(t) = 2/pi * integral of F(w) * sin(w*t) for w from 0 to inf

        inverse_sine_transform(lambda w: w/(1 + w**2), 1)        # e**(-1)
    """
    return _one_sided("inverse_sine_transform", "sin", True, F, t, breaks, precision)


def cosine_transform(f, w=None, breaks=(), precision=None):
    """The Fourier cosine transform of f at w:

        F(w) = integral of f(t) * cos(w*t) for t from 0 to inf

        cosine_transform(lambda t: exp(-t), 2)         # 1/5
        print(cosine_transform(lambda t: exp(-t)))     # lambda w: 1/(w**2 + 1)

    Without w it gives a function. See fourier_transform() for the options.
    """
    return _one_sided("cosine_transform", "cos", False, f, w, breaks, precision)


def inverse_cosine_transform(F, t=None, breaks=(), precision=None):
    """The function whose cosine transform is F, at t:

        f(t) = 2/pi * integral of F(w) * cos(w*t) for w from 0 to inf

        inverse_cosine_transform(lambda w: 1/(1 + w**2), 1)      # e**(-1)
    """
    return _one_sided("inverse_cosine_transform", "cos", True, F, t, breaks, precision)


# ---- Laplace ----

def laplace_transform(f, s=None, breaks=(), precision=None):
    """The Laplace transform of f at s, a real or complex number:

        F(s) = integral of f(t) * e**(-s*t) for t from 0 to inf

        laplace_transform(sin, 2)                      # 1/5
        F = laplace_transform(lambda t: t**2)          # a function
        F(3)                                           # 2/27
        print(F)                                       # lambda s: 2/s**3

    Without s it gives a new function, which prints as a formula if one is
    found. F(s) then comes from the formula, to Num.precision digits. breaks lists the places where f jumps
    or has a corner:

        step = lambda t: 1 if t > 2 else 0
        laplace_transform(step, 1, breaks=[2])         # e**(-2)

    The real part of s must be large enough for the integral to settle.
    precision is the number of significant digits, normally 15.
    """
    breaks = _checked_breaks(breaks)

    def value(s):
        p, s = _digits_wanted(precision), Num(s)
        # put t = u/scale, so that e**(-s*t) doesn't end at a tiny u
        scale = max(abs(s), Num(1))
        v = _half_line(lambda u: f(u / scale) * exp(-s * u / scale), p + 2,
                       abs(s.imag) / scale or None, [b * scale for b in breaks])
        with _working(p):
            v = v / scale
        return _round_parts(v, p)
    return _function_or_value(value, s, f, "laplace_transform", formulas._laplace, "s", precision)


def _symmetric(F, c):
    """Is F(conjugate of s) the conjugate of F(s)? Then f is real."""
    for y in ("0.7391", "3.3127"):
        s = Num(c, Num(y))
        a, b = Num(F(s)), Num(F(s.conjugate()))
        if abs(a - b.conjugate()) > abs(a) * Num(10) ** -(Num.precision // 2):
            return False
    return True


def _talbot(F, t, n, both):
    """Talbot's method with n points: (value, sum of the sizes)."""
    r = Num(2 * n) / (5 * t)
    v = Num(F(r)) * exp(r * t) / 2
    total, size = v, abs(v)
    for k in range(1, n):
        a = Num.pi() * k / n
        cot = cos(a) / sin(a)
        s = r * a * (cot + I)
        slope = 1 + I * (a + (a * cot - 1) * cot)
        v = Num(F(s)) * exp(s * t) * slope
        if both:
            v = (v + Num(F(s.conjugate())) * exp(s.conjugate() * t) * slope.conjugate()) / 2
        else:
            v = v.real
        total += v
        size += abs(v)
    return total * r / n, size * r / n


def _along_line(F, c, x, digits, both, omega):
    """1/(2 pi i) times the integral of F(s) e**(s*x) up the line Re s = c."""
    def g(y):
        s = Num(c, y)
        v = Num(F(s)) * exp(s * x)
        if both:
            s = s.conjugate()
            return v + Num(F(s)) * exp(s * x)
        return 2 * v.real
    return _half_line(g, digits, omega) / (2 * Num.pi())


def _nothing_right_of(F, c, both):
    """Is F smooth everywhere to the right of the line Re s = c? Cauchy's
    formula then gives F there from its values on the line. False means no,
    None that it can't tell."""
    y, z = 2 * c, 3 * c
    with _working(10):
        try:
            on_line = _along_line(lambda s: Num(F(s)) / ((s - y) * (s - z)), c, Num(0), 8, both, None)
            right = (Num(F(y)) - Num(F(z))) / (z - y)
        except _FAILS:
            return None
        return abs(on_line - right) <= Num(10) ** -5 * abs(Num(F(c))) / c


def _loops(F, t, counts, both, p, enough=3):
    """The inverse Laplace transform from Talbot's method, which goes around
    everything that makes F blow up, or None. As many loops as `enough`, each
    twice as wide as the one before, have to give the same answer."""
    found = []
    for n in counts:
        # the terms are as large as e**(2n/5), which takes n/5 more digits
        with _working(p + 5 + n // 10):
            try:
                found.append(_talbot(F, t, n, both)[0])
            except _FAILS:
                return None
        if len(found) >= enough:
            v = found[-1]
            if all(abs(v - other) <= Num(10) ** -(p + 1) * abs(v) for other in found[-enough:]):
                with _working(p + 5):
                    if _nothing_right_of(F, Num(n) / (4 * t), both) is not False:
                        return v
    return None


def _two_lines(F, t, both, p):
    """The inverse Laplace transform straight from its definition, an integral
    up a line, or None. It must not matter which line."""
    try:
        a, b = (_along_line(F, c / t, t, p + 3, both, t) for c in (2, 3))
        size = max(abs(a), abs(b), abs(Num(F(3 / t))) / t)
        if abs(a - b) <= Num(10) ** -(p + 1) * size and _nothing_right_of(F, 3 / t, both):
            return b
    except _FAILS:
        pass
    return None


def inverse_laplace_transform(F, t=None, precision=None):
    """The function whose Laplace transform is F, at t > 0:

        inverse_laplace_transform(lambda s: 1/(s**2 + 1), 2)     # sin(2)
        f = inverse_laplace_transform(lambda s: 1/s**2)          # a function
        f(5)                                                     # 5
        print(f)                                                 # lambda t: t

    F must work for complex s. Without t it gives a new function, which prints
    as a formula if one is found. precision
    is the number of significant digits, normally 15.

    F is only looked at in a region around 0. If it blows up at an s whose
    imaginary part is above about 100/t, as 1/(s**2 + 10**8) does for t = 1,
    that part of the answer can be missed. It works best if F is a formula.
    """
    F, given = _plain(F), F

    def value(t):
        p, t = _digits_wanted(precision), _real(t, "t")
        if t <= 0:
            raise ValueError("t must be above 0")
        digits = p + 5
        try:
            with _working(digits):
                both = not _symmetric(F, 3 / t)
            n = digits * 17 // 10 + 10
            v = _loops(F, t, [n, 2 * n, 4 * n, 8 * n], both, p)
            if v is None:
                with _working(digits):
                    v = _two_lines(F, t, both, p)
            if v is None:
                v = _loops(F, t, [16 * n, 32 * n], both, p, enough=2)
            if v is not None:
                return _round_parts(v, p)
        except _FAILS:
            pass
        raise ArithmeticError(f"couldn't get the inverse Laplace transform to {p} digits. "
                              f"It may jump at this t, or F may not be a Laplace transform.")
    return _function_or_value(value, t, given, "inverse_laplace_transform",
                              formulas._inverse_laplace, "t", precision)


# ---- Mellin ----

def mellin_transform(f, s=None, breaks=(), precision=None):
    """The Mellin transform of f at s, a real or complex number:

        F(s) = integral of f(t) * t**(s - 1) for t from 0 to inf

        mellin_transform(lambda t: exp(-t), 5)         # gamma(5) = 24
        mellin_transform(lambda t: 1/(1 + t), "0.5")   # pi
        print(mellin_transform(lambda t: exp(-t)))     # lambda s: gamma(s)

    Without s it gives a new function, as a formula if one is found. It usually only exists for s in a
    strip, like 0 < s < 1 for 1/(1 + t). breaks lists the places where f jumps
    or has a corner. precision is the number of significant digits, normally 15.
    """
    breaks = _checked_breaks(breaks)

    def value(s):
        p, s = _digits_wanted(precision), Num(s)
        # t**(s - 1), in a way that also works for complex s
        power = (lambda t: t ** (s - 1)) if s.is_integer() else (lambda t: exp((s - 1) * ln(t)))
        return _round_parts(_half_line(lambda t: f(t) * power(t), p, None, breaks), p)
    return _function_or_value(value, s, f, "mellin_transform", formulas._mellin, "s", precision)


def inverse_mellin_transform(F, c, x=None, precision=None):
    """The function whose Mellin transform is F, at x > 0:

        f(x) = 1/(2*pi*i) * integral of F(s) * x**(-s) along the line Re s = c

        inverse_mellin_transform(gamma, 1, 2)          # e**(-2)
        f = inverse_mellin_transform(gamma, 1)         # a function
        print(f)                                       # lambda x: exp(-x)

    c is a real number inside the strip where F is the transform. In another
    strip F belongs to another function, so c matters: gamma with c = -0.5
    gives e**(-x) - 1. F must work for complex s.
    """
    c = _real(c, "c")
    F, given = _plain(F), F

    def value(x):
        p, x = _digits_wanted(precision), _real(x, "x")
        if x <= 0:
            raise ValueError("x must be above 0")
        with _working(p + 5):
            both = not _symmetric(F, c)
            log = -ln(x)
            v = _along_line(F, c, log, p + 2, both, abs(log) or None)
        return _round_parts(v, p)
    return _function_or_value(value, x, given, "inverse_mellin_transform",
                              formulas._inverse_mellin(c), "x", precision)


# ---- Hankel ----

def hankel_transform(f, k=None, nu=0, breaks=(), precision=None):
    """The Hankel transform of f at k >= 0, with the Bessel function J_nu:

        F(k) = integral of f(r) * besselj(nu, k*r) * r for r from 0 to inf

        hankel_transform(lambda r: exp(-r**2/2), 1)    # e**(-1/2)
        hankel_transform(lambda r: 1/r, 4)             # 1/4
        print(hankel_transform(lambda r: 1/r))         # lambda k: 1/k

    With nu = 0 this is the Fourier transform of a function on the plane that
    only depends on the distance r (divided by 2*pi). Without k it gives a
    new function. See fourier_transform() for the options.
    """
    return _hankel(f, k, nu, breaks, precision, "k")


def _hankel(f, k, nu, breaks, precision, var):
    from ..special.bessel import besselj
    breaks, nu = _checked_breaks(breaks), _real(nu, "nu")
    if nu <= -1:
        raise ValueError("nu must be above -1")

    def value(k):
        p, k = _digits_wanted(precision), _real(k, "k")
        if k < 0:
            raise ValueError("k must be 0 or more")
        v = _half_line(lambda r: f(r) * r * besselj(nu, k * r), p, k, breaks)
        return _round_parts(v, p)
    return _function_or_value(value, k, f, "hankel_transform", formulas._hankel(nu), var, precision)


def inverse_hankel_transform(F, r=None, nu=0, breaks=(), precision=None):
    """The function whose Hankel transform is F, at r. The Hankel transform
    undoes itself, so this is the same as hankel_transform(F, r, nu)."""
    return _hankel(F, r, nu, breaks, precision, "r")


# ---- Hilbert ----

def hilbert_transform(f, t=None, breaks=(), precision=None):
    """The Hilbert transform of f at a real t:

        H(t) = 1/pi * integral of f(x) / (t - x) for x from -inf to inf

        hilbert_transform(lambda x: 1/(1 + x**2), 2)   # 2/5
        hilbert_transform(cos, 1)                      # sin(1)
        print(hilbert_transform(cos))                  # lambda t: sin(t)

    The integral blows up at x = t, but the two sides cancel (the principal
    value). Without t it gives a new function. See fourier_transform() for
    the options.
    """
    breaks = _checked_breaks(breaks)

    def value(t):
        p, t = _digits_wanted(precision), _real(t, "t")
        if t in breaks:
            raise ValueError("t can't be one of the breaks")
        v = _half_line(lambda u: (f(t - u) - f(t + u)) / u, p + 2, None,
                       [abs(t - b) for b in breaks])
        with _working(p):
            v = v / Num.pi()
        return _round_parts(v, p)
    return _function_or_value(value, t, f, "hilbert_transform", formulas._hilbert, "t", precision)


def inverse_hilbert_transform(H, x=None, breaks=(), precision=None):
    """The function whose Hilbert transform is H, at x: the Hilbert transform
    again, with a minus sign. A constant is lost, since its transform is 0."""
    return _function_or_value(lambda x: -hilbert_transform(H, x, breaks, precision), x, H,
                              "inverse_hilbert_transform", formulas._inverse_hilbert, "x", precision)
