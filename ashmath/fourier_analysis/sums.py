"""The kernels behind sums of Fourier series, Poisson's summation formula, and functions of the distance."""

from collections import namedtuple

from ..calculus.fractions import _as_ratio, _NoFormula, _written_poly
from ..calculus.series import inf, nsum
from ..calculus.antiderivatives import _tidy
from ..core.dual import _Dual
from ..core.expressions import _Formula, _simplify, Expr
from ..core.functions import cos, exp, pi
from ..core.num import I, Num
from ..core.precision import _round_to, _whole_number, _with_digits
from ..transforms.half_line import _digits_wanted, _working
from ..transforms.integral_transforms import (
    _real, cosine_transform, fourier_transform, hankel_transform, sine_transform)

__all__ = ["dirichlet_kernel", "fejer_kernel", "poisson_kernel", "poisson_summation", "PoissonSummation",
           "radial_fourier_transform"]


def _order(n):
    n = _whole_number(n, "n")
    if n < 0:
        raise ValueError("n must be 0 or more")
    return n


def dirichlet_kernel(n, x):
    """Dirichlet's kernel, the sum of ``e**(i k x)`` for k from -n to n.

    Parameters
    ----------
    n : int
        The fastest wave, 0 or more.
    x : number
        Where to work it out.

    Returns
    -------
    Num
        1 + 2 cos(x) + ... + 2 cos(n x), which is sin((n + 1/2) x)/sin(x/2).

    Raises
    ------
    ValueError
        If n isn't a whole number from 0 up.

    See Also
    --------
    fejer_kernel : The average of the first ones, which is never negative.

    Notes
    -----
    The sum of a Fourier series up to n is the average over a period of ``f(x - t)`` times this kernel at t. As
    the kernel swings below 0, the sums swing past f next to a jump.

    Examples
    --------
    >>> dirichlet_kernel(5, 0), dirichlet_kernel(1, pi())
    (Num('11'), Num('-1'))
    >>> derivative(lambda x: dirichlet_kernel(2, x))
    lambda x: -2*(sin(x) + 2*sin(2*x))
    """
    return sum((2 * cos(k * x) for k in range(1, _order(n) + 1)), Num(1))


def fejer_kernel(n, x):
    """Fejer's kernel, the average of the Dirichlet kernels from 0 to n.

    Parameters
    ----------
    n : int
        The fastest wave, 0 or more.
    x : number
        Where to work it out.

    Returns
    -------
    Num
        The sum of ``(1 - abs(k)/(n + 1)) e**(i k x)`` for k from -n to n, which is
        ``(sin((n + 1) x/2)/sin(x/2))**2/(n + 1)``.

    Raises
    ------
    ValueError
        If n isn't a whole number from 0 up.

    See Also
    --------
    FourierSeries.smoothed : Uses it on a series.

    Notes
    -----
    It's never negative, and its average over a period is 1. That's why these averages go to f wherever f is
    continuous (Fejer's theorem), which the sums themselves don't always do.

    Examples
    --------
    >>> fejer_kernel(4, 0), fejer_kernel(1, pi())
    (Num('5'), Num('0'))
    """
    n = _order(n)
    return sum((2 * (1 - Num(k) / (n + 1)) * cos(k * x) for k in range(1, n + 1)), Num(1))


def poisson_kernel(r, x):
    """Poisson's kernel, the sum of ``r**abs(k) e**(i k x)`` over all whole numbers k.

    Parameters
    ----------
    r : number
        The distance from the middle of the disk, from 0 to below 1.
    x : number
        The angle.

    Returns
    -------
    Num
        ``(1 - r**2)/(1 - 2 r cos(x) + r**2)``

    See Also
    --------
    FourierSeries.smoothed : With "abel" it multiplies wave n by ``r**n``.
    solve_pde : Solves Laplace's equation in other places.

    Notes
    -----
    The average of ``f(t) poisson_kernel(r, x - t)`` over a period is the function in the disk with the values f on
    the edge that solves Laplace's equation, such as the temperature.

    Examples
    --------
    >>> poisson_kernel(0.5, 0), poisson_kernel(0.5, pi())
    (Num('3'), Num('0.33333333333333333333333333333333333333333333333333'))
    """
    return (1 - r * r) / (1 - 2 * r * cos(x) + r * r)


PoissonSummation = namedtuple("PoissonSummation", ["direct", "waves"])
PoissonSummation.__doc__ = """Both sides of Poisson's summation formula. This is what poisson_summation returns.

.direct is the sum of the function, and .waves that of its Fourier transform.

See Also
--------
poisson_summation : How to get one.

Examples
--------
>>> poisson_summation(lambda t: exp(-t**2)).direct
Num('1.7726372048266521530312505511578584813433860453722')
"""
PoissonSummation.direct.__doc__ = "The sum of f(shift + n*period) over all whole numbers n."
PoissonSummation.waves.__doc__ = "The sum of F(2*pi*k/period) e**(2*pi*i*k*shift/period)/period over all k."


def poisson_summation(f, period=1, shift=0):
    """Poisson's summation formula: the sum of a function at equal steps, and the same from its Fourier transform.

    Parameters
    ----------
    f : function
        A smooth function that dies away on both sides.
    period : number, optional
        The step from one place to the next.
    shift : number, optional
        The place of the first one.

    Returns
    -------
    PoissonSummation
        .direct, the sum of f(shift + n period) over all whole numbers n, and .waves, the sum of
        ``F(2 pi k/period) e**(2 pi i k shift/period)/period``, where F is the Fourier transform. They are the same.

    Raises
    ------
    ValueError
        If period isn't above 0, or shift isn't real.
    ArithmeticError
        If one of the sums doesn't settle.

    See Also
    --------
    nsum : One sum.
    fourier_transform : F in the second one.

    Notes
    -----
    If f is wide, the first sum needs many terms and the second only a few, and the other way around. If F has a
    formula, both have Num.precision digits. Otherwise the second has about 15 and takes longer.

    Examples
    --------
    >>> s = poisson_summation(lambda t: exp(-t**2/100))
    >>> s.direct
    Num('17.724538509055160272981674833411451827975494561224')
    >>> s.waves
    Num('17.724538509055160272981674833411451827975494561224')

    With 1/(1 + t**2) both are pi/tanh(pi):

    >>> poisson_summation(lambda t: 1/(1 + t**2)).waves
    Num('3.1533480949371623482681015895000009808913125328076')
    """
    period, shift = Num(period), _real(shift, "shift")
    if not period.is_real() or period <= 0:
        raise ValueError("period must be above 0")
    F = fourier_transform(f)
    known = {}

    def wave(k):
        """The two terms for k and -k."""
        key = k, Num.precision
        if key not in known:
            w, turn = 2 * pi() * k / period, exp(2 * pi() * I * k * shift / period) if shift else Num(1)
            known[key] = (F(w) * turn + F(-w) * turn.conjugate()) / period
        return known[key]
    direct = _with_digits(5, lambda: Num(f(shift)) + _both(lambda n: f(shift + n * period) + f(shift - n * period)))
    waves = _with_digits(5, lambda: F(0) / period + _both(wave))
    return PoissonSummation(direct + 0, waves + 0)


def _both(term):
    """The sum of term(n) for n = 1, 2, 3, ... If the terms die away fast it's just added up."""
    total, quiet = Num(0), 0
    for n in range(1, 400):
        v = Num(term(Num(n)))
        total += v
        quiet = quiet + 1 if abs(v) <= Num(10) ** -(Num.precision + 5) * max(abs(total), Num(1)) else 0
        if quiet == 4:
            return total
    return nsum(term, 1, inf)


def _shorter(t):
    """A fraction of polynomials in lowest terms. Anything else as it is."""
    if isinstance(t, Expr):
        try:
            ratio, x = _as_ratio(t), Expr("x", 0)
            return _written_poly(ratio.n, x) / _written_poly(ratio.d, x)
        except _NoFormula:
            pass
    return t


class _Radial(_Formula):
    """rule(k, inner(k), pi) as a function of k, and as a formula if inner has one."""

    def __init__(self, rule, inner, precision):
        super().__init__(None if inner.tree is None else _tidy(_simplify(rule(Expr("x", 0), inner.tree, Expr("pi")))), ["k"])
        self._rule, self._inner, self._digits = rule, inner, precision

    def __call__(self, *x):
        if len(x) != 1 or isinstance(x[0], (Expr, _Dual)):
            return super().__call__(*x)
        k = _real(x[0], "k")
        if k <= 0:
            raise ValueError("k must be above 0")
        p = _digits_wanted(self._digits) if self._digits is not None or self.tree is None else Num.precision
        inside = self._inner(k)
        with _working(p):
            v = self._rule(k, inside, Num.pi())
        return _round_to(v, abs(v), p)

    def __repr__(self):
        if self.tree is None:
            return "<radial_fourier_transform: no formula found, but it can be called with a number>"
        return super().__repr__()

    __str__ = __repr__


def radial_fourier_transform(f, k=None, dimension=3, breaks=(), precision=None):
    """The Fourier transform in space of a function that only depends on the distance from 0.

    Parameters
    ----------
    f : function
        The function of the distance r.
    k : number, optional
        The size of the frequency, above 0. Leave it out to get a function.
    dimension : int, optional
        How many dimensions the space has: 1, 2, 3 or more.
    breaks : list of number, optional
        Places where f jumps, has a corner, or has a narrow peak far from 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    Num or function
        The integral of ``f(abs(x)) e**(-i k.x)`` over all of space. It also depends only on the size of k. Without
        k, a function of k that prints as a formula if one is found.

    Raises
    ------
    ValueError
        If k isn't above 0, or an option can't be used.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    hankel_transform : The integral behind it.
    fftn : For a grid of numbers.

    Notes
    -----
    For the way back do it again and divide by ``(2 pi)**dimension``.

    Examples
    --------
    How a charge with the potential exp(-r)/r scatters particles:

    >>> radial_fourier_transform(lambda r: exp(-r)/r)
    lambda k: 4*pi()/(k**2 + 1)
    >>> radial_fourier_transform(lambda r: exp(-r)/r, 1)
    Num('6.28318530717959')

    A solid ball:

    >>> radial_fourier_transform(lambda r: 1 if r < 1 else 0, 2, breaks=[1])
    Num('2.73568490253297')
    """
    n = _whole_number(dimension, "dimension")
    if n < 1:
        raise ValueError("dimension must be 1 or more")

    if n == 1:
        inner = cosine_transform(f, None, breaks, precision)
        found = _Radial(lambda k, v, pi: 2 * v, inner, precision)
    elif n == 3:
        inner = sine_transform(lambda r: r * f(r), None, breaks, precision)
        found = _Radial(lambda k, v, pi: 4 * pi * _shorter(v / k), inner, precision)
    else:
        half = Num(n) / 2
        inner = hankel_transform(lambda r: f(r) * r ** (half - 1), None, half - 1, breaks, precision)
        found = _Radial(lambda k, v, pi: (2 * pi) ** half * v / k ** (half - 1), inner, precision)
    if k is None:
        return found
    v = found(k)
    return _round_to(v, abs(v), _digits_wanted(precision))
