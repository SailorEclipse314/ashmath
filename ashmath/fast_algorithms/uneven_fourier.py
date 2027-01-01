"""Fourier sums for points that aren't evenly spaced."""

from ..core import float_functions as floats
from ..core.functions import cos, exp, floor, sin
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from .plain_lists import _digits, _fourier, _numbers, _out, _power_of_2

__all__ = ["nonuniform_fft", "nonuniform_fourier_sum"]


class _Bells:
    """Each point is spread over the nearest places of an even grid, in the form of a bell. Then the ordinary fft does the rest, and the shape of the bell can be divided out
    exactly (Dutt and Rokhlin, 1993; Greengard and Lee, 2004)."""

    def __init__(self, points, n, precision, fast):
        self.fast, self.n, self.shift = fast, n, n // 2
        pi = floats.pi if fast else Num.pi()
        self.exp = floats.exp if fast else exp
        self.reach = int(precision * 1.15) + 3
        self.size = _power_of_2(max(2 * n, 2 * self.reach + 2))
        over = self.size / n if fast else Num(self.size) / n
        width = pi * self.reach / (n * n * over * (over - (0.5 if fast else Num("0.5"))))
        step = 2 * pi / self.size
        self.places = []                                  # (first place, weights) for each point
        side = [self.exp(-(m * step) ** 2 / (4 * width)) for m in range(self.reach + 1)]
        for x in points:
            middle = floats.floor(x / step) if fast else int(floor(x / step))
            off = x - middle * step
            peak, ratio = self.exp(-off * off / (4 * width)), self.exp(off * step / (2 * width))
            weights, up, down = {}, peak, peak
            weights[0] = peak
            for m in range(1, self.reach + 1):
                up, down = up * ratio, down / ratio
                weights[m], weights[-m] = up * side[m], down * side[m]
            self.places.append((middle - self.reach, [weights[m] for m in range(-self.reach, self.reach + 1)]))
        root = floats.sqrt(pi / width) if fast else (pi / width) ** Num("0.5")
        self.undo = [root * self.exp((k - self.shift) ** 2 * width) / self.size for k in range(n)]
        self.turns = [_wave(-self.shift * x, fast) for x in points]


def _wave(angle, fast):
    """e**(i angle)."""
    return floats.complex_exp(1j * angle) if fast else Num(cos(angle), sin(angle))


def nonuniform_fft(values, points, n, precision=10, fast=None):
    """The Fourier sums of values at points that can be anywhere, such as measurements at irregular times.

    Parameters
    ----------
    values : list of number
        One number for each point, real or complex.
    points : list of number
        Where they are. The waves have the period 2*pi, so for times t in a period P use ``2*pi*t/P``.
    n : int
        How many waves.
    precision : int, optional
        How many digits should be right, compared with the sizes of the values together.
    fast : bool, optional
        Use ordinary floats. If you leave it out, that depends on whether they have enough digits.

    Returns
    -------
    list of Num
        X[k] is the sum of ``values[j] e**(-i k points[j])`` over j, for k = 0, ..., n - 1.

    Raises
    ------
    ValueError
        If there aren't as many points as values, or n is below 1.

    See Also
    --------
    fft : For even distances. With points 2*pi*j/n both are the same.
    nonuniform_fourier_sum : The other way: from waves to values at points.

    Notes
    -----
    The sums one by one would take n times as many steps as there are points. Here each point is spread over about ``2.3*precision`` places of an even grid, and then one fft of
    length 2n or a little more is enough.

    Examples
    --------
    >>> times = [k + 0.3*sin(k) for k in range(500)]                     # irregular
    >>> signal = [cos(2*pi()*40*t/500) for t in times]
    >>> X = nonuniform_fft(signal, [2*pi()*t/500 for t in times], 100)
    >>> max(range(100), key=lambda k: abs(X[k]))                      # the wave that was in it
    40
    """
    n = _whole_number(n, "n")
    if n < 1:
        raise ValueError("n must be 1 or more")
    points = list(points)
    precision, fast = _digits(precision, fast)
    old = Num.precision
    if not fast:
        Num.precision = precision + 15
    try:
        points = _numbers(points, None, fast)
        values = _numbers(values, len(points), fast, "the list of values")
        if not points:
            raise ValueError("this needs at least one point")
        if n <= 16:
            out = [sum([v * _wave(-k * x, fast) for v, x in zip(values, points)], 0j if fast else Num(0)) for k in range(n)]
        else:
            b = _Bells(points, n, precision, fast)
            size, grid = b.size, [0j if fast else Num(0)] * b.size
            for v, (first, weights), turn in zip(values, b.places, b.turns):
                v = v * turn
                for m, w in enumerate(weights, first):
                    grid[m % size] += v * w
            waves = _fourier(grid, fast)
            out = [waves[(k - b.shift) % size] * u for k, u in enumerate(b.undo)]
        size = sum(map(abs, values))
        return _shown(out, size, precision)
    finally:
        Num.precision = old


def _shown(out, size, precision):
    """Nums without the digits that would only be noise."""
    size = Num(size) or Num(1)
    return [_round_to(Num(v), size, precision + 2) for v in out]


def nonuniform_fourier_sum(coefficients, points, precision=10, fast=None):
    """The value of a sum of waves at points that can be anywhere.

    Parameters
    ----------
    coefficients : list of number
        c[0], c[1], ..., real or complex.
    points : list of number
        Where to calculate the sum.
    precision : int, optional
        How many digits should be right, compared with the sizes of the coefficients together.
    fast : bool, optional
        Use ordinary floats. If you leave it out, that depends on whether they have enough digits.

    Returns
    -------
    list of Num
        The sum of ``c[k] e**(i k x)`` over k for each point x.

    Raises
    ------
    ValueError
        If there are no coefficients or no points.

    See Also
    --------
    nonuniform_fft : From values at points to waves.
    ifft : For even distances, divided by n.

    Notes
    -----
    It does the steps of `nonuniform_fft` in the opposite order. It isn't the inverse of it, because the points can be closer together in some places than in others. To find waves
    that fit irregular data, solve the equations of least squares with both.

    Examples
    --------
    >>> nonuniform_fourier_sum([1]*100, [0, pi()])
    [100, 0]
    >>> x = Num("0.7")
    >>> s = nonuniform_fourier_sum([Num(1)/2**k for k in range(100)], [x], precision=25)[0]
    >>> abs(s - 1/(1 - exp(I*x)/2)) < Num("1e-24")
    True
    """
    points, coefficients = list(points), list(coefficients)
    precision, fast = _digits(precision, fast)
    old = Num.precision
    if not fast:
        Num.precision = precision + 15
    try:
        points, c = _numbers(points, None, fast), _numbers(coefficients, None, fast)
        if not points or not c:
            raise ValueError("this needs at least one coefficient and one point")
        zero, n = 0j if fast else Num(0), len(c)
        if n <= 16:
            out = [sum([v * _wave(k * x, fast) for k, v in enumerate(c)], zero) for x in points]
        else:
            b = _Bells(points, n, precision, fast)
            grid = [zero] * b.size
            for k, (v, u) in enumerate(zip(c, b.undo)):
                grid[(k - b.shift) % b.size] = v * u
            grid = _fourier(grid, fast, True)
            out = [sum([w * grid[m % b.size] for m, w in enumerate(weights, first)], zero) * turn.conjugate() for (first, weights), turn in zip(b.places, b.turns)]
        return _shown(out, sum(map(abs, c)), precision)
    finally:
        Num.precision = old
