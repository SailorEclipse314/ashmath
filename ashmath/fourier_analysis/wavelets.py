"""Wavelets: short waves, at every place and in every size."""

import re

from ..calculus.integrals import integral
from ..calculus.roots import polyroots
from ..core.functions import exp, ln, pi, root, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import I, Num
from ..core.polynomial import _Q
from ..core.precision import _round_to, _whole_number, _with_digits
from ..number_theory.combinatorics import binomial
from ..transforms.fft import _numbers
from ..transforms.half_line import _checked_breaks, _digits_wanted

__all__ = ["Wavelet", "wavelet_transform", "WaveletCoefficients", "continuous_wavelet_transform"]

_filters = {}                 # (number of vanishing moments, digits): the filter


def _daubechies(moments):
    """Daubechies' filter with this many vanishing moments, lowest index first.

    The square of abs(H) is cos(w/2)**(2N) P(sin(w/2)**2) for a polynomial P, and
    H itself takes from each pair of roots z, 1/z of P the one inside the circle."""
    key = moments, Num.precision
    if key not in _filters:
        old = Num.precision
        Num.precision = old + 10 + 3 * moments
        try:
            h = [Num(1)]
            for _ in range(moments):
                h = _product(h, [Num(1), Num(1)])
            if moments > 1:
                P = [binomial(moments - 1 + k, k) for k in range(moments - 1, -1, -1)]
                for y in polyroots(P):
                    half = 1 - 2 * y               # (z + 1/z)/2
                    z = half + sqrt(half * half - 1)
                    h = _product(h, [Num(1), -(z if abs(z) < 1 else 1 / z)])
            total = sum(h, Num(0))
            h = [(c * sqrt(2) / total).real for c in h]
        finally:
            Num.precision = old
        _filters[key] = [_round_to(c, Num(1), old + 5) for c in h]
    return _filters[key]


def _product(a, b):
    out = [Num(0)] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            out[i + j] += u * v
    return out


class Wavelet:
    """A wavelet whose copies at all places and in all sizes, by powers of 2, are an orthonormal basis.

    Parameters
    ----------
    name : str or list
        "haar", or "db2" to "db20" for Daubechies' wavelets with 2 to 20 vanishing moments. A list is your own
        filter: the numbers h_k in ``phi(x) = sqrt(2) * (sum of h_k phi(2 x - k))``.

    Raises
    ------
    ValueError
        If there is no such wavelet, or your filter doesn't give an orthonormal basis.

    See Also
    --------
    wavelet_transform : Uses one on data.

    Notes
    -----
    .low is the filter h that takes averages, and .high the filter g that takes differences. With N vanishing moments
    the wavelet doesn't see polynomials of degree below N. "db4" with 4 moments has 8 numbers, and is also called D8.

    Examples
    --------
    >>> W = Wavelet("db2")
    >>> round(W.low[0] - (1 + sqrt(3))/(4*sqrt(2)), 45), round(W.scaling_function(1) - (1 + sqrt(3))/2, 45)
    (Num('0'), Num('0'))
    >>> W.vanishing_moments(), W.support
    (2, (0, 3))
    """

    def __init__(self, name="haar"):
        if isinstance(name, Wavelet):
            self.name, self._own, self._moments = name.name, name._own, name._moments
            return
        self.name, self._own, self._moments = name, None, None
        if isinstance(name, str):
            found = re.fullmatch(r"db([1-9]\d*)", "db1" if name == "haar" else name)
            if not found or int(found[1]) > 20:
                raise ValueError(f"there is no wavelet {name!r}. There are haar, and db2 to db20")
            self._moments = int(found[1])
            return
        h = _numbers(name, "Wavelet")
        self.name, self._own = "your own", h
        near = Num(10) ** -min(10, Num.precision // 2)
        if len(h) % 2 or not all(c.is_real() for c in h) or abs(sum(h, Num(0)) - sqrt(2)) > near or any(
                abs(sum((h[k] * h[k + 2 * m] for k in range(len(h) - 2 * m)), Num(0)) - (not m)) > near
                for m in range(len(h) // 2)):
            raise ValueError("the filter needs an even number of real numbers with the sum sqrt(2), and the sum of "
                             "h[k]*h[k + 2*m] must be 1 for m = 0 and 0 for the others")

    def _low(self):
        """The filter with a few more digits."""
        return self._own or _daubechies(self._moments)

    @property
    def low(self):
        """The filter that takes averages."""
        return [c + 0 for c in self._low()]

    @property
    def high(self):
        """The filter that takes differences: the other one backwards, with every second sign changed."""
        return [c + 0 for c in self._high()]

    def _high(self):
        h = self._low()
        return [(-1) ** k * h[-1 - k] for k in range(len(h))]

    @property
    def support(self):
        """Outside this interval both functions are 0."""
        return 0, len(self._low()) - 1

    def vanishing_moments(self):
        """For how many k = 0, 1, 2, ... the integral of x**k times the wavelet is 0."""
        if self._moments:
            return self._moments
        g, k = self._high(), 0
        while k < len(g) and abs(sum((c * Num(j) ** k for j, c in enumerate(g)), Num(0))) < Num("1e-8"):
            k += 1
        return k

    def _at_integers(self):
        """phi(0), phi(1), ...: the rule for phi at whole numbers is a system of equations, up to a factor, and
        the values add up to 1."""
        h = self._low()
        n = len(h) - 1

        def make():
            rows = [[sqrt(2) * h[2 * i - j] - (i == j) if 0 <= 2 * i - j <= n else Num(-(i == j)) for j in range(n)]
                    for i in range(n)]
            rows[-1] = [Num(1)] * n
            return list(solve(Matrix(rows), [Num(0)] * (n - 1) + [Num(1)])) if n > 1 else [Num(1)]
        if self._own:
            return make()
        key = "integers", self._moments, Num.precision
        if key not in _filters:
            _filters[key] = make()
        return _filters[key]

    def _scaling(self, x):
        """phi(x). The binary digits of x say which matrices to multiply (the method of Daubechies and Lagarias)."""
        h, x = self._low(), _Q.of(x)
        n = len(h) - 1
        place, rest = divmod(x.p, x.q)
        if not 0 <= place < n:
            return Num(0)
        digits = []
        while rest and len(digits) < 7 * Num.precision + 10:
            digit, rest = divmod(2 * rest, x.q)
            digits.append(digit)
        v, two = self._at_integers(), sqrt(2)
        for digit in reversed(digits):
            v = [two * sum((h[2 * i - j + digit] * v[j] for j in range(max(0, 2 * i + digit - n),
                                                                        min(n, 2 * i + digit + 1))), Num(0))
                 for i in range(n)]
        return v[place]

    def scaling_function(self, x):
        """The function phi at x. Sums of its copies are the smooth part of the data."""
        x = _real(x)
        v = _with_digits(10, lambda: self._scaling(x))
        return _round_to(v, Num(1), Num.precision)

    def __call__(self, x):
        """The wavelet psi at x, which is sqrt(2) times the sum of high[k]*phi(2*x - k)."""
        x = _real(x)

        def work():
            return sqrt(2) * sum((c * self._scaling(2 * x - k) for k, c in enumerate(self._high())), Num(0))
        return _round_to(_with_digits(10, work), Num(1), Num.precision)

    def table(self, level=7):
        """The points (x, phi(x), psi(x)) with 2**level steps for each 1, for a picture."""
        level = _whole_number(level, "level")
        h, g, n = self._low(), self._high(), len(self._low()) - 1
        phi = self._at_integers() + [Num(0)]
        two = sqrt(2)

        def finer(values, filter, size):
            """sqrt(2) * sum of filter[k]*phi(2 x - k) at twice as many places."""
            return [two * sum((c * values[i - k * size] for k, c in enumerate(filter)
                               if 0 <= i - k * size < len(values)), Num(0)) for i in range(2 * (len(values) - 1) + 1)]
        before = phi
        for j in range(level):
            before, phi = phi, finer(phi, h, 2 ** j)
        if not level:                                      # psi there needs phi at whole numbers
            psi = [two * sum((c * phi[2 * i - k] for k, c in enumerate(g) if 0 <= 2 * i - k <= n), Num(0))
                   for i in range(n + 1)]
        else:
            psi = finer(before, g, 2 ** (level - 1))
        return [(Num(i) / 2 ** level, a + 0, b + 0) for i, (a, b) in enumerate(zip(phi, psi))]

    def __repr__(self):
        return f"<Wavelet {self.name}: a filter with {len(self._low())} numbers>"


def _real(x):
    x = Num(x)
    if not x.is_real():
        raise ValueError("x must be real")
    return x


# ---- Data ----

def _split(x, h, g):
    """One step: averages and differences, each half as many."""
    n = len(x)
    return tuple([sum((c * x[(2 * k + j) % n] for j, c in enumerate(f)), Num(0)) for k in range(n // 2)]
                 for f in (h, g))


def _joined(smooth, detail, h, g):
    """The opposite of _split."""
    n = 2 * len(smooth)
    out = [Num(0)] * n
    for k, (a, d) in enumerate(zip(smooth, detail)):
        for j, (u, v) in enumerate(zip(h, g)):
            out[(2 * k + j) % n] += a * u + d * v
    return out


class WaveletCoefficients:
    """Data split into wavelets. This is what wavelet_transform returns.

    See Also
    --------
    wavelet_transform : How to get one.

    Notes
    -----
    .details is a list of lists, the finest waves first, and each is half as long as the one before. .smooth is what
    is left after that. All these numbers together are as many as the data, and their squares have the same sum. You
    can change them and go back with .inverse().

    Examples
    --------
    >>> C = wavelet_transform([5, 5, 5, 5, 9, 9, 9, 9])
    >>> C
    <WaveletCoefficients: 8 numbers, 3 levels of haar>
    >>> [[round(v, 6) for v in level] for level in C.details]
    [[Num('0'), Num('0'), Num('0'), Num('0')], [Num('0'), Num('0')], [Num('-5.656854')]]
    >>> C.inverse()
    [Num('5'), Num('5'), Num('5'), Num('5'), Num('9'), Num('9'), Num('9'), Num('9')]
    """

    def __init__(self, smooth, details, wavelet):
        self.smooth, self.details, self.wavelet = smooth, details, wavelet

    def _all(self):
        return [v for level in self.details for v in level] + self.smooth

    def inverse(self):
        """The data again."""
        h, g = self.wavelet._low(), self.wavelet._high()

        def work():
            x = self.smooth
            for detail in reversed(self.details):
                x = _joined(x, detail, h, g)
            return x
        size = max(abs(v) for v in self._all()) * len(self._all())
        return [_round_to(v, size, Num.precision) for v in _with_digits(10, work)]

    def energies(self):
        """The sum of the squares at each level, the finest first, and then that of .smooth."""
        return [sum((abs(v) ** 2 for v in level), Num(0)) for level in self.details + [self.smooth]]

    def threshold(self, size, soft=False):
        """New coefficients where all details smaller than ``size`` are 0. That keeps what matters with far
        fewer numbers. With soft=True the others get smaller by ``size`` too, which looks smoother."""
        size = Num(size)

        def cut(v):
            if abs(v) <= size:
                return Num(0)
            return v * (1 - size / abs(v)) if soft else v
        return WaveletCoefficients(list(self.smooth), [[cut(v) for v in level] for level in self.details], self.wavelet)

    def denoised(self, soft=False):
        """The data without its noise. The finest details show how strong the noise is, and what noise
        that strong can reach is taken away (the universal threshold of Donoho and Johnstone). With
        soft=True the answer is smoother, but its jumps get smaller."""
        finest = sorted(abs(v) for v in self.details[0])
        sigma = finest[len(finest) // 2] / Num("0.6745")
        return self.threshold(sigma * sqrt(2 * ln(len(self._all()))), soft).inverse()

    def __repr__(self):
        return f"<WaveletCoefficients: {len(self._all())} numbers, {len(self.details)} levels of {self.wavelet.name}>"


def wavelet_transform(values, wavelet="haar", levels=None):
    """Splits data into wavelets of different sizes: the fast wavelet transform.

    Parameters
    ----------
    values : list of number
        The data. It's taken to go around. Its length must be divisible by 2 for each level.
    wavelet : str, list or Wavelet, optional
        "haar", "db2" to "db20", or your own filter.
    levels : int, optional
        How many times to split. As often as it goes if left out, but not below the length of the filter.

    Returns
    -------
    WaveletCoefficients
        With .details and .smooth. .inverse() gives the data back.

    Raises
    ------
    ValueError
        If the length can't be halved that often, or there is no such wavelet.

    See Also
    --------
    fft : Waves without an end, which show frequencies but not places.
    Wavelet : The wavelets.
    continuous_wavelet_transform : Every size and place, not only powers of 2.

    Notes
    -----
    Where data is smooth its details are close to 0, and only jumps have large ones. A Fourier transform of a jump
    needs many waves instead.

    Examples
    --------
    >>> C = wavelet_transform([1, 1, 1, 1, 1, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1, 1])
    >>> sum(abs(v) > 1e-20 for level in C.details for v in level)
    7

    Noise goes away and the jump stays:

    >>> set_seed(1)
    >>> data = [(1 if k < 128 else 3) + v/5 for k, v in enumerate(normal_sample(256))]
    >>> clean = wavelet_transform(data).denoised()
    >>> max(abs(v - 1) for v in data[:128]) > 0.4, max(abs(v - 1) for v in clean[:128]) < 0.1
    (True, True)
    """
    x, wavelet = _numbers(values, "wavelet_transform"), Wavelet(wavelet)
    n, width = len(x), len(wavelet._low())
    if levels is None:
        levels = 0
        while (n >> levels) % 2 == 0 and (n >> levels) >= width:
            levels += 1
    else:
        levels = _whole_number(levels, "levels")
    if levels < 1 or n % 2 ** levels:
        raise ValueError(f"{n} numbers can't be halved {max(levels, 1)} times" if n % 2 ** max(levels, 1)
                         else "this needs at least one level, and data at least as long as the filter")
    h, g, details = wavelet._low(), wavelet._high(), []
    size = max(abs(v) for v in x) * n

    def work():
        smooth = x
        for _ in range(levels):
            smooth, detail = _split(smooth, h, g)
            details.append([_round_to(v, size, Num.precision - 5) for v in detail])
        return [_round_to(v, size, Num.precision - 5) for v in smooth]
    smooth = _with_digits(10, work)
    return WaveletCoefficients(smooth, details, wavelet)


# ---- Every size and place ----

def _mexican_hat(u):
    return 2 / (sqrt(3) * root(pi(), 4)) * (1 - u * u) * exp(-u * u / 2)


def _morlet(u):
    """A wave of 6 radians for each 1 in a bell curve. The small number makes its integral 0."""
    return (exp(6 * I * u) - exp(Num(-18))) * exp(-u * u / 2) / root(pi(), 4)


_SHAPES = {"mexican hat": _mexican_hat, "morlet": _morlet}


def continuous_wavelet_transform(f, scale, place, wavelet="mexican hat", breaks=(), precision=None):
    """How much a function looks like a wavelet of any size at any place.

    Parameters
    ----------
    f : function or list
        The function, or data for the times 0, 1, 2, ...
    scale : number
        How wide the wavelet is, above 0.
    place : number
        Where its middle is.
    wavelet : str, optional
        "mexican hat", the second derivative of a bell curve, or "morlet", a complex wave with 6 radians for each
        unit of the scale in a bell curve.
    breaks : list of number, optional
        Places where f jumps or has a corner.
    precision : int, optional
        How many significant digits you want. 15 if left out. A list gives Num.precision digits.

    Returns
    -------
    Num
        The integral of ``f(t) conjugate(psi((t - place)/scale))/sqrt(scale)`` over all t, or the sum for a list.

    Raises
    ------
    ValueError
        If scale isn't above 0, or there is no such wavelet.
    ArithmeticError
        If the integral doesn't settle.

    See Also
    --------
    wavelet_transform : Only sizes that are powers of 2, which is enough to go back.
    short_time_fourier_transform : With the same width for all frequencies.

    Notes
    -----
    With "morlet" the size of the answer is largest where the frequency of f is about 6/scale radians.

    Examples
    --------
    >>> [round(abs(continuous_wavelet_transform(lambda t: cos(3*t), a, 0, "morlet")), 6) for a in (1, 2, 4)]
    [Num('0.010458'), Num('1.331335'), Num('0')]

    A wavelet doesn't see a constant:

    >>> round(continuous_wavelet_transform(lambda t: 5, 1, 0), 14)
    Num('0')
    """
    if wavelet not in _SHAPES:
        raise ValueError(f"there is no wavelet {wavelet!r} here. There are {' and '.join(_SHAPES)}")
    scale, place, shape = Num(scale), _real(place), _SHAPES[wavelet]
    if not scale.is_real() or scale <= 0:
        raise ValueError("scale must be above 0")
    if not callable(f):
        x = _numbers(f, "continuous_wavelet_transform")
        return sum((v * shape((k - place) / scale).conjugate() for k, v in enumerate(x) if v), Num(0)) / sqrt(scale)
    digits = _digits_wanted(precision)
    end = sqrt(2 * ln(10) * (digits + 4))                  # past this the bell curve is too small to matter
    count = 8 * int(end / 4 + 1)
    ends = sorted({end * (2 * Num(k) / count - 1) for k in range(count + 1)}
                  | {u for b in _checked_breaks(breaks) for u in [(b - place) / scale] if abs(u) < end})
    total = sum((integral(a, b, lambda u: f(place + scale * u) * shape(-u if wavelet == "morlet" else u),
                          precision=digits + 2) for a, b in zip(ends, ends[1:])), Num(0)) * sqrt(scale)
    return _round_to(total, max(abs(total), Num(10) ** -2), digits)
