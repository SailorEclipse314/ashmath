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
    """The Fourier transform of a function.

    Parameters
    ----------
    f : function
        The function.
    w : number, optional
        The angular frequency. Leave it out to get a function.
    breaks : list of number, optional
        Places where f jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of ``f(t) e**(-i w t)`` over t from -infinity to infinity. Without w, a
        function of w that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If w isn't real, or an option can't be used.
    TypeError
        If f isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    inverse_fourier_transform : Goes back.
    fourier_series : For functions that repeat.
    fft : For a list of numbers.
    GeneralizedFunction : For waves, steps and spikes, like cos(t) or 1. They go in here too.

    Notes
    -----
    For a frequency k in cycles, use w = 2 pi k. There are other conventions, with a factor in
    front.

    A result that is smaller than f by more than precision digits shows as 0. If f doesn't die away
    but swings, like cos(t), you get the value where the swings cancel out, which may be 0.

    Examples
    --------
    >>> fourier_transform(lambda t: exp(-t**2), 1)
    Num('1.38038844704314')
    >>> sqrt(pi()) * exp(-Num(1)/4)
    Num('1.3803884470431429747734152467255912742707724655622')

    As a function:

    >>> F = fourier_transform(lambda t: exp(-abs(t)))
    >>> F
    lambda w: 2/(w**2 + 1)
    >>> F(2)
    Num('0.4')

    A pulse:

    >>> fourier_transform(lambda t: 1 if abs(t) < 1 else 0, 2, breaks=[-1, 1])
    Num('0.909297426825682')
    """
    if hasattr(f, "fourier_transform"):             # a GeneralizedFunction
        found = f.fourier_transform()
        return found if w is None else found(w)
    breaks = _checked_breaks(breaks)

    def value(w):
        p = _digits_wanted(precision)
        v = _two_sided(f, _real(w, "w"), p, breaks)
        return _round_parts(v, p)
    return _function_or_value(value, w, f, "fourier_transform", formulas._fourier, "w", precision)


def inverse_fourier_transform(F, t=None, breaks=(), precision=None):
    """The function that has a given Fourier transform.

    Parameters
    ----------
    F : function
        The transform. Give it as a formula if you can.
    t : number, optional
        Where to work it out. Leave it out to get a function.
    breaks : list of number, optional
        Places where F jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of ``F(w) e**(i w t)`` over w from -infinity to infinity, divided by 2 pi.
        Without t, a function of t that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If t isn't real, or an option can't be used.
    TypeError
        If F isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    fourier_transform : The transform itself.
    GeneralizedFunction : For waves, steps and spikes, like cos(t) or 1. They go in here too.

    Notes
    -----
    Where f jumps, the answer is halfway between the two sides. You can give F =
    fourier_transform(f) even if that has no formula, but then it can take minutes.

    Examples
    --------
    >>> inverse_fourier_transform(lambda w: 2/(1 + w**2), 1)
    Num('0.367879441171442')
    >>> inverse_fourier_transform(lambda w: 2/(1 + w**2))
    lambda t: exp(-abs(t))
    """
    if hasattr(F, "inverse_fourier_transform"):             # a GeneralizedFunction
        found = F.inverse_fourier_transform()
        return found if t is None else found(t)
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
    """The Fourier sine transform of a function.

    Parameters
    ----------
    f : function
        The function.
    w : number, optional
        The angular frequency. Leave it out to get a function.
    breaks : list of number, optional
        Places where f jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of f(t) sin(w t) over t from 0 to infinity. Without w, a function of w that
        prints as a formula if one is found.

    Raises
    ------
    ValueError
        If w isn't real, or an option can't be used.
    TypeError
        If f isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    inverse_sine_transform : Goes back.
    fourier_transform : With the whole line.

    Notes
    -----
    Only the values of f for positive t matter.

    Examples
    --------
    >>> sine_transform(lambda t: exp(-t), 2)
    Num('0.4')
    >>> sine_transform(lambda t: exp(-t))
    lambda w: w/(w**2 + 1)
    """
    return _one_sided("sine_transform", "sin", False, f, w, breaks, precision)


def inverse_sine_transform(F, t=None, breaks=(), precision=None):
    """The function that has a given Fourier sine transform.

    Parameters
    ----------
    F : function
        The transform. Give it as a formula if you can.
    t : number, optional
        Where to work it out. Leave it out to get a function.
    breaks : list of number, optional
        Places where F jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of F(w) sin(w t) over w from 0 to infinity, times 2/pi. Without t, a
        function of t that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If t isn't real, or an option can't be used.
    TypeError
        If F isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    sine_transform : The transform itself.

    Notes
    -----
    Apart from the factor 2/pi it is the same as sine_transform.

    Examples
    --------
    >>> inverse_sine_transform(lambda w: w/(1 + w**2), 1)
    Num('0.367879441171442')
    >>> inverse_sine_transform(lambda w: w/(1 + w**2))
    lambda t: t*exp(-abs(t))/abs(t)
    """
    return _one_sided("inverse_sine_transform", "sin", True, F, t, breaks, precision)


def cosine_transform(f, w=None, breaks=(), precision=None):
    """The Fourier cosine transform of a function.

    Parameters
    ----------
    f : function
        The function.
    w : number, optional
        The angular frequency. Leave it out to get a function.
    breaks : list of number, optional
        Places where f jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of f(t) cos(w t) over t from 0 to infinity. Without w, a function of w that
        prints as a formula if one is found.

    Raises
    ------
    ValueError
        If w isn't real, or an option can't be used.
    TypeError
        If f isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    inverse_cosine_transform : Goes back.
    fourier_transform : With the whole line.

    Notes
    -----
    Only the values of f for positive t matter.

    Examples
    --------
    >>> cosine_transform(lambda t: exp(-t), 2)
    Num('0.2')
    >>> cosine_transform(lambda t: exp(-t))
    lambda w: 1/(w**2 + 1)
    """
    return _one_sided("cosine_transform", "cos", False, f, w, breaks, precision)


def inverse_cosine_transform(F, t=None, breaks=(), precision=None):
    """The function that has a given Fourier cosine transform.

    Parameters
    ----------
    F : function
        The transform. Give it as a formula if you can.
    t : number, optional
        Where to work it out. Leave it out to get a function.
    breaks : list of number, optional
        Places where F jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of F(w) cos(w t) over w from 0 to infinity, times 2/pi. Without t, a
        function of t that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If t isn't real, or an option can't be used.
    TypeError
        If F isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    cosine_transform : The transform itself.

    Notes
    -----
    Apart from the factor 2/pi it is the same as cosine_transform.

    Examples
    --------
    >>> inverse_cosine_transform(lambda w: 1/(1 + w**2), 1)
    Num('0.367879441171442')
    >>> inverse_cosine_transform(lambda w: 1/(1 + w**2))
    lambda t: exp(-abs(t))
    """
    return _one_sided("inverse_cosine_transform", "cos", True, F, t, breaks, precision)


# ---- Laplace ----

def laplace_transform(f, s=None, breaks=(), precision=None):
    """The Laplace transform of a function.

    Parameters
    ----------
    f : function
        The function.
    s : number, optional
        A real or complex number. Its real part must be large enough for the integral to settle.
        Leave it out to get a function.
    breaks : list of number, optional
        Places where f jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of ``f(t) e**(-s t)`` over t from 0 to infinity. Without s, a function of s
        that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If an option can't be used.
    TypeError
        If f isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    inverse_laplace_transform : Goes back.
    solve_ode : Solves differential equations as numbers.

    Notes
    -----
    It turns derivatives into products with s, which makes it useful for linear differential
    equations.

    Examples
    --------
    >>> laplace_transform(sin, 2)
    Num('0.2')
    >>> laplace_transform(sin)
    lambda s: 1/(s**2 + 1)
    >>> laplace_transform(lambda t: t**2)
    lambda s: 2/s**3

    A step at t = 2:

    >>> laplace_transform(lambda t: 1 if t > 2 else 0, 1, breaks=[2])
    Num('0.135335283236613')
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
    """The function that has a given Laplace transform.

    Parameters
    ----------
    F : function
        The transform. Give it as a formula if you can.
    t : number, optional
        Where to work it out, above 0. Leave it out to get a function.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The value of that function at t. Without t, a function of t that prints as a formula if
        one is found.

    Raises
    ------
    ValueError
        If t isn't real and above 0, or an option can't be used.
    TypeError
        If F isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    laplace_transform : The transform itself.

    Notes
    -----
    F must work for complex s, and it is best if it is a formula. F is only looked at in a region
    around 0. If it blows up at an s whose imaginary part is above about 100/t, like ``1/(s**2 +
    10**8)`` does for t = 1, that part of the answer can be missed.

    Examples
    --------
    >>> inverse_laplace_transform(lambda s: 1/(s**2 + 1), 2)
    Num('0.909297426825682')
    >>> inverse_laplace_transform(lambda s: 1/(s**2 + 1))
    lambda t: sin(t)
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
    """The Mellin transform of a function.

    Parameters
    ----------
    f : function
        The function.
    s : number, optional
        A real or complex number. The integral usually only settles for s in a strip, like 0 < s
        < 1 for 1/(1 + t). Leave it out to get a function.
    breaks : list of number, optional
        Places where f jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of ``f(t) t**(s - 1)`` over t from 0 to infinity. Without s, a function of
        s that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If an option can't be used.
    TypeError
        If f isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    inverse_mellin_transform : Goes back.
    gamma : The transform of e**(-t).

    Notes
    -----
    It is used a lot in number theory, because it connects series with functions like zeta.

    Examples
    --------
    >>> mellin_transform(lambda t: exp(-t), 5)
    Num('24')
    >>> mellin_transform(lambda t: exp(-t))
    lambda s: gamma(s)
    >>> mellin_transform(lambda t: 1/(1 + t), 0.5)
    Num('3.14159265358979')
    """
    breaks = _checked_breaks(breaks)

    def value(s):
        p, s = _digits_wanted(precision), Num(s)
        # t**(s - 1), in a way that also works for complex s
        power = (lambda t: t ** (s - 1)) if s.is_integer() else (lambda t: exp((s - 1) * ln(t)))
        return _round_parts(_half_line(lambda t: f(t) * power(t), p, None, breaks), p)
    return _function_or_value(value, s, f, "mellin_transform", formulas._mellin, "s", precision)


def inverse_mellin_transform(F, c, x=None, precision=None):
    """The function that has a given Mellin transform.

    Parameters
    ----------
    F : function
        The transform. Give it as a formula if you can.
    c : number
        A real number in the strip where F is the transform.
    x : number, optional
        Where to work it out, above 0. Leave it out to get a function.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The value of that function at x. Without x, a function of x that prints as a formula if
        one is found.

    Raises
    ------
    ValueError
        If x isn't real and above 0, or an option can't be used.
    TypeError
        If F isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    mellin_transform : The transform itself.

    Notes
    -----
    It is the integral of ``F(s) x**(-s)`` along the line where the real part of s is c, divided by
    2 pi i. F must work for complex s.

    In another strip F can belong to another function, so c matters: gamma with c = -0.5 gives
    ``e**(-x) - 1``.

    Examples
    --------
    >>> inverse_mellin_transform(gamma, 1, 2, precision=8)
    Num('0.13533528')
    >>> inverse_mellin_transform(gamma, 1)
    lambda x: exp(-x)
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
    """The Hankel transform of a function.

    Parameters
    ----------
    f : function
        The function.
    k : number, optional
        The frequency, 0 or more. Leave it out to get a function.
    nu : number, optional
        The order of the Bessel function, above -1.
    breaks : list of number, optional
        Places where f jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of f(r) J_nu(k r) r over r from 0 to infinity. Without k, a function of k
        that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If k isn't real or is negative, nu is -1 or less, or an option can't be used.
    TypeError
        If f isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    inverse_hankel_transform : Goes back.
    besselj : The function J_nu.

    Notes
    -----
    With nu = 0 it is the Fourier transform of a function on the plane that only depends on the
    distance r, divided by 2 pi.

    Examples
    --------
    >>> hankel_transform(lambda r: exp(-r**2/2), 1)
    Num('0.606530659712633')
    >>> hankel_transform(lambda r: 1/r)
    lambda k: 1/k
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
    """The function that has a given Hankel transform.

    Parameters
    ----------
    F : function
        The transform. Give it as a formula if you can.
    r : number, optional
        Where to work it out, 0 or more. Leave it out to get a function.
    nu : number, optional
        The order of the Bessel function, above -1.
    breaks : list of number, optional
        Places where F jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of F(k) J_nu(k r) k over k from 0 to infinity. Without r, a function of r
        that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If r isn't real or is negative, nu is -1 or less, or an option can't be used.
    TypeError
        If F isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    hankel_transform : The transform itself.

    Notes
    -----
    The Hankel transform undoes itself, so this is the same as hankel_transform.

    Examples
    --------
    >>> inverse_hankel_transform(lambda k: exp(-k**2/2), 1)
    Num('0.606530659712633')
    """
    return _hankel(F, r, nu, breaks, precision, "r")


# ---- Hilbert ----

def hilbert_transform(f, t=None, breaks=(), precision=None):
    """The Hilbert transform of a function.

    Parameters
    ----------
    f : function
        The function.
    t : number, optional
        Where to work it out. Leave it out to get a function.
    breaks : list of number, optional
        Places where f jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of f(x) / (t - x) over x from -infinity to infinity, divided by pi. Without
        t, a function of t that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If t isn't real or is one of the breaks, or an option can't be used.
    TypeError
        If f isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    inverse_hilbert_transform : Goes back.

    Notes
    -----
    The integral blows up at x = t, but the two sides cancel out (the principal value). It turns cos
    into sin, and moves every wave by a quarter of a turn.

    Examples
    --------
    >>> hilbert_transform(lambda x: 1/(1 + x**2), 2)
    Num('0.4')
    >>> hilbert_transform(cos)
    lambda t: sin(t)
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
    """The function that has a given Hilbert transform.

    Parameters
    ----------
    H : function
        The transform.
    x : number, optional
        Where to work it out. Leave it out to get a function.
    breaks : list of number, optional
        Places where H jumps, has a corner, or has a narrow peak far from 0. You don't need to
        list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The value of that function at x. Without x, a function of x that prints as a formula if
        one is found.

    Raises
    ------
    ValueError
        If x isn't real or is one of the breaks, or an option can't be used.
    TypeError
        If H isn't a function.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    hilbert_transform : The transform itself.

    Notes
    -----
    It is the Hilbert transform again, with a minus sign. If f had a constant in it, that is lost,
    because the transform of a constant is 0.

    Examples
    --------
    >>> inverse_hilbert_transform(sin)
    lambda x: cos(x)
    >>> inverse_hilbert_transform(lambda t: t/(1 + t**2), 2)
    Num('0.2')
    """
    return _function_or_value(lambda x: -hilbert_transform(H, x, breaks, precision), x, H,
                              "inverse_hilbert_transform", formulas._inverse_hilbert, "x", precision)
