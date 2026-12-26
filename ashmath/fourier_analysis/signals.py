"""Data over time: spectra, windows, filters, and the curve between the points."""

from ..core.functions import cos, exp, pi, sin
from ..core.num import I, Num
from ..core.precision import _round_to, _whole_number, _with_digits
from ..special.bessel import besseli
from ..transforms.fft import _numbers, _roots, _transform, _with_extra
from ..transforms.fourier_series import _GivenSeries
from ..transforms.half_line import _working

__all__ = ["window", "power_spectrum", "Spectrum", "short_time_fourier_transform", "ShortTimeFourier",
           "frequency_filter", "resample", "analytic_signal", "trigonometric_interpolation", "sinc_interpolation"]


# ---- Windows ----

def _cosines(*a):
    """a[0] - a[1] cos(2 pi u) + a[2] cos(4 pi u) - ..."""
    a = [Num(c) for c in a]
    return lambda u, shape: sum(((-1) ** k * c * cos(2 * pi() * k * u) for k, c in enumerate(a)), Num(0))


# u goes from 0 to 1 along the window
_WINDOWS = {
    "rectangular": lambda u, shape: Num(1),
    "triangular": lambda u, shape: 1 - abs(2 * u - 1),
    "welch": lambda u, shape: 1 - (2 * u - 1) ** 2,
    "sine": lambda u, shape: sin(pi() * u),
    "hann": _cosines("0.5", "0.5"),
    "hamming": _cosines("0.54", "0.46"),
    "blackman": _cosines("0.42", "0.5", "0.08"),
    "blackman-harris": _cosines("0.35875", "0.48829", "0.14128", "0.01168"),
    "gaussian": lambda u, shape: exp(-((2 * u - 1) / shape) ** 2 / 2),
    "kaiser": lambda u, shape: besseli(0, shape * (1 - (2 * u - 1) ** 2).sqrt()) / besseli(0, shape),
}
_SHAPES = {"gaussian": Num("0.4"), "kaiser": Num(8)}


def window(name, n, shape=None, symmetric=False):
    """A list of factors that fade data in and out, so that its ends don't disturb its spectrum.

    Parameters
    ----------
    name : str
        "rectangular", "triangular", "welch", "sine", "hann", "hamming", "blackman", "blackman-harris", "gaussian"
        or "kaiser".
    n : int
        How many numbers.
    shape : number, optional
        For "gaussian" the standard deviation, where half the window is 1 (0.4 if left out). For "kaiser" the beta,
        which makes it narrower (8 if left out).
    symmetric : bool, optional
        Should the last number be the same as the first? Usually it's the one before that, which is right for
        spectra. A symmetric window is right for making filters.

    Returns
    -------
    list of Num
        The factors, from 0 to 1.

    Raises
    ------
    ValueError
        If there is no such window, n is below 1, or shape can't be used.

    See Also
    --------
    power_spectrum, short_time_fourier_transform : They use one.

    Notes
    -----
    A window makes each peak in a spectrum wider, but keeps it from spilling over far away. "hann" is a good first
    choice. "blackman-harris" and "kaiser" show weak waves next to strong ones.

    Examples
    --------
    >>> window("hann", 4)
    [Num('0'), Num('0.5'), Num('1'), Num('0.5')]
    >>> window("hann", 5, symmetric=True)
    [Num('0'), Num('0.5'), Num('1'), Num('0.5'), Num('0')]
    """
    if name not in _WINDOWS:
        raise ValueError(f"there is no window {name!r}. There are {', '.join(_WINDOWS)}")
    if shape is not None and name not in _SHAPES:
        raise ValueError(f"only {' and '.join(_SHAPES)} have a shape")
    n = _whole_number(n, "n")
    if n < 1:
        raise ValueError("n must be 1 or more")
    shape = Num(_SHAPES.get(name, 0) if shape is None else shape)
    if name in _SHAPES and not (shape.is_real() and shape > 0):
        raise ValueError("shape must be above 0")
    last = n - 1 if symmetric else n
    found = _with_digits(10, lambda: [_WINDOWS[name](Num(k) / last, shape) if last else Num(1) for k in range(n)])
    return [_round_to(v, Num(1), Num.precision) for v in found]


def _factors(given, n):
    """A window from its name, or a list of n factors."""
    if isinstance(given, str):
        return window(given, n)
    factors = _numbers(given, "window")
    if len(factors) != n:
        raise ValueError(f"this window needs {n} numbers, not {len(factors)}")
    return factors


def _positive(x, what):
    x = Num(x)
    if not x.is_real() or x <= 0:
        raise ValueError(f"{what} must be above 0")
    return x


# ---- Spectra ----

class Spectrum:
    """How strong each frequency is in some data. This is what power_spectrum returns.

    See Also
    --------
    power_spectrum : How to get one.

    Notes
    -----
    .frequencies and .powers are two lists of the same length, ready for ``Plot().points(...)``. .resolution is
    the distance between two frequencies.

    Examples
    --------
    >>> S = power_spectrum([1, -1, 1, -1], rate=8)
    >>> S
    <Spectrum: 3 frequencies from 0 to 4, total power 1>
    >>> S.frequencies, S.powers
    ([Num('0'), Num('2'), Num('4')], [Num('0'), Num('0'), Num('1')])
    """

    def __init__(self, frequencies, powers, resolution):
        self.frequencies, self.powers, self.resolution = frequencies, powers, resolution

    def total(self, low=None, high=None):
        """The power of all frequencies together, or of those from low to high."""
        return sum((p for f, p in zip(self.frequencies, self.powers)
                    if (low is None or f >= Num(low)) and (high is None or f <= Num(high))), Num(0))

    def peaks(self, count=5):
        """The highest peaks as (frequency, power), the strongest first. A peak is higher than both
        neighbors, and more than a millionth of the highest. The true frequency is within
        .resolution of it."""
        p = self.powers
        least = max(p) / 10 ** 6
        found = [k for k, v in enumerate(p) if v > least and (k == 0 or v > p[k - 1])
                 and (k == len(p) - 1 or v >= p[k + 1])]
        found.sort(key=lambda k: -p[k])
        return [(self.frequencies[k], p[k]) for k in found[:count]]

    def __len__(self):
        return len(self.powers)

    def __repr__(self):
        f = self.frequencies
        return f"<Spectrum: {len(f)} frequencies from {f[0]:.6} to {f[-1]:.6}, total power {self.total():.6}>"


def _frame_powers(x, factors, roots):
    """abs(X[k])**2 for one stretch of the data."""
    return [abs(v) ** 2 for v in _transform([a * w for a, w in zip(x, factors)], roots)]


def power_spectrum(values, rate=1, window="rectangular", length=None):
    """How strong each frequency is in a list of data.

    Parameters
    ----------
    values : list of number
        The data, at equal steps of time.
    rate : number, optional
        How many numbers there are for each unit of time. With a rate in 1/s the frequencies are in Hz.
    window : str or list, optional
        The name of a window, or your own factors. "hann" is good if the waves don't fit the length exactly.
    length : int, optional
        Cut the data into stretches of this length that overlap by half, and take the average of their spectra
        (Welch's method). That gives fewer frequencies but less noise.

    Returns
    -------
    Spectrum
        The .frequencies and their .powers. For real data they go from 0 to rate/2.

    Raises
    ------
    ValueError
        If the list is empty, or an option can't be used.

    See Also
    --------
    fft : The numbers behind it.
    short_time_fourier_transform : If the frequencies change with time.
    window : The windows.

    Notes
    -----
    The powers add up to the average of abs(x)**2 (Parseval's theorem). With a window that's only about right. A
    wave ``a sin(2 pi f t)`` has the power ``a**2/2``. Frequencies above rate/2 can't be told apart from lower ones.

    Examples
    --------
    A wave of 5 Hz with one of 12 Hz that is half as high, measured 100 times a second for a second:

    >>> data = [sin(2*pi()*5*k/100) + sin(2*pi()*12*k/100)/2 for k in range(100)]
    >>> [(f, round(p, 10)) for f, p in power_spectrum(data, rate=100).peaks()]
    [(Num('5'), Num('0.5')), (Num('12'), Num('0.125'))]
    """
    x, rate = _numbers(values, "power_spectrum"), _positive(rate, "rate")
    n = len(x) if length is None else _whole_number(length, "length")
    if not 1 <= n <= len(x):
        raise ValueError("length must be from 1 to the length of the data")
    factors = _factors(window, n)
    scale = n * sum((abs(w) ** 2 for w in factors), Num(0))
    if not scale:
        raise ValueError("this window is 0 everywhere")
    starts = range(0, len(x) - n + 1, max(1, n // 2))

    def work():
        roots, total = _roots(n), [Num(0)] * n
        for start in starts:
            total = [a + b for a, b in zip(total, _frame_powers(x[start:start + n], factors, roots))]
        return [v / (scale * len(starts)) for v in total]
    powers = _with_extra(work, lambda: sum((abs(v) ** 2 for v in x), Num(0)), n)
    step = rate / n
    if all(v.is_real() for v in x) and all(w.is_real() for w in factors):
        half = n // 2
        return Spectrum([k * step for k in range(half + 1)],
                        [powers[k] * (1 if k == 0 or 2 * k == n else 2) for k in range(half + 1)], step)
    order = [k for k in range((n + 1) // 2 - n, (n + 1) // 2)]
    return Spectrum([k * step for k in order], [powers[k] for k in order], step)


class ShortTimeFourier:
    """The frequencies in data as they change with time. This is what short_time_fourier_transform returns.

    See Also
    --------
    short_time_fourier_transform : How to get one.

    Notes
    -----
    ``S.values[i][k]`` is the complex number for the time S.times[i] and the frequency S.frequencies[k]. You can
    change these numbers and go back with S.inverse().

    Examples
    --------
    >>> S = short_time_fourier_transform([1, 2, 3, 4, 5, 6, 7, 8], 4)
    >>> S
    <ShortTimeFourier: 5 times, 3 frequencies>
    >>> S.times
    [Num('0'), Num('2'), Num('4'), Num('6'), Num('8')]
    >>> S.inverse()
    [Num('1'), Num('2'), Num('3'), Num('4'), Num('5'), Num('6'), Num('7'), Num('8')]
    """

    def __init__(self, values, times, frequencies, plan):
        self.values, self.times, self.frequencies, self._plan = values, times, frequencies, plan

    def powers(self):
        """The rows of abs(value)**2, one for each frequency and the lowest first: what is called a
        spectrogram. Show it with Plot().heatmap(S.powers(), x=..., y=...)."""
        return [[abs(row[k]) ** 2 for row in self.values] for k in range(len(self.frequencies))]

    def strongest(self):
        """The strongest frequency at each time."""
        return [self.frequencies[max(range(len(row)), key=lambda k: abs(row[k]))] for row in self.values]

    def inverse(self):
        """The data again. If you changed the values, the data that comes closest to them."""
        count, n, starts, factors, real = self._plan

        def work():
            roots = _roots(n)
            total, weight = [Num(0)] * count, [Num(0)] * count
            for start, row in zip(starts, self.values):
                row = [Num(v) for v in row]
                if real:                       # the other half is the mirror image
                    row = row + [row[n - k].conjugate() for k in range(len(row), n)]
                    back = _transform(row, roots)
                else:
                    split = (n + 1) // 2 - n
                    back = _transform(row[-split:] + row[:-split], roots)
                for j in range(n):
                    if 0 <= start + j < count:
                        total[start + j] += back[-j] / n * factors[j].conjugate()
                        weight[start + j] += abs(factors[j]) ** 2
            found = [a / b for a, b in zip(total, weight)]
            return [v.real for v in found] if real else found
        size = max(sum((abs(Num(v)) for v in row), Num(0)) for row in self.values)
        return _with_extra(work, lambda: size, n)

    def __repr__(self):
        return f"<ShortTimeFourier: {len(self.times)} times, {len(self.frequencies)} frequencies>"


def short_time_fourier_transform(values, length, step=None, window="hann", rate=1):
    """The Fourier transform of short stretches of data, which shows how the frequencies change with time.

    Parameters
    ----------
    values : list of number
        The data, at equal steps of time.
    length : int
        How many numbers each stretch has. Longer ones tell frequencies apart better, shorter ones times.
    step : int, optional
        How far it is from one stretch to the next. Half the length if left out.
    window : str or list, optional
        The name of a window, or your own factors.
    rate : number, optional
        How many numbers there are for each unit of time.

    Returns
    -------
    ShortTimeFourier
        With .times (the middle of each stretch), .frequencies and .values. .powers() is the spectrogram, and
        .inverse() gives the data back.

    Raises
    ------
    ValueError
        If the list is empty, an option can't be used, or some of the data would be lost between the stretches.

    See Also
    --------
    power_spectrum : If they don't change.
    continuous_wavelet_transform : With short stretches for high frequencies and long ones for low ones.

    Notes
    -----
    Before the start and after the end the data is taken as 0.

    Examples
    --------
    A sound that gets higher:

    >>> data = [sin(2*pi()*(Num(k)/64)**2*8) for k in range(128)]
    >>> S = short_time_fourier_transform(data, 32, rate=64)
    >>> [int(f) for f in S.strongest()[1:-1]]
    [4, 8, 12, 16, 20, 24, 28]
    """
    x, rate = _numbers(values, "short_time_fourier_transform"), _positive(rate, "rate")
    n = _whole_number(length, "length")
    if n < 1:
        raise ValueError("length must be 1 or more")
    step = max(1, n // 2) if step is None else _whole_number(step, "step")
    if step < 1:
        raise ValueError("step must be 1 or more")
    factors = _factors(window, n)
    starts = range(-(n // 2), len(x) - n // 2 + step, step)
    for j in range(len(x)):
        if not any(factors[j - s] for s in range(starts[0] + (j - starts[0]) // step * step, j - n, -step)
                   if s in starts):
            raise ValueError("some of the data is in no stretch. Make step smaller")
    real = all(v.is_real() for v in x) and all(w.is_real() for w in factors)
    order = range(n // 2 + 1) if real else range((n + 1) // 2 - n, (n + 1) // 2)

    def work():
        roots, found = _roots(n), []
        for start in starts:
            stretch = [x[start + j] * factors[j] if 0 <= start + j < len(x) else Num(0) for j in range(n)]
            transform = _transform(stretch, roots)
            found += [transform[k] for k in order]
        return found
    size = max(abs(v) for v in x) * n
    found, width = _with_extra(work, lambda: size, n), len(order)
    rows = [found[k:k + width] for k in range(0, len(found), width)]
    times = [Num(2 * (start + n // 2)) / (2 * rate) for start in starts]
    return ShortTimeFourier(rows, times, [k * rate / n for k in order], (len(x), n, starts, factors, real))


# ---- Changing data ----

def _spectrum_changed(values, name, change, count=None):
    """ifft(change(fft(values))), real if the values are."""
    x = _numbers(values, name)
    n = len(x)

    def work():
        X = change(_transform(x, _roots(n)))
        m = len(X)
        back = _transform(X, _roots(m))
        return [back[-j] / n for j in range(m)]
    found = _with_extra(work, lambda: sum((abs(v) for v in x), Num(0)), n)
    return x, found


def frequency_filter(values, low=None, high=None, rate=1, stop=False):
    """Data with only some of its frequencies.

    Parameters
    ----------
    values : list of number
        The data, at equal steps of time.
    low, high : number, optional
        Keep the frequencies from low to high. Only low keeps the high ones, and only high the low ones.
    rate : number, optional
        How many numbers there are for each unit of time.
    stop : bool, optional
        Take these frequencies away instead, and keep the others.

    Returns
    -------
    list of Num
        The new data, as long as the old.

    Raises
    ------
    ValueError
        If the list is empty, or neither low nor high is given.

    See Also
    --------
    power_spectrum : Shows what is there.
    WaveletCoefficients.denoised : Takes away noise but keeps jumps.

    Notes
    -----
    The filter cuts off sharply and has no delay. The data is taken to go around, so the start and the end
    influence each other.

    Examples
    --------
    >>> data = [sin(2*pi()*3*k/32) + sin(2*pi()*10*k/32) for k in range(32)]
    >>> slow = frequency_filter(data, high=5, rate=32)
    >>> round(slow[4] - sin(2*pi()*3*4/32), 45)
    Num('0')
    """
    if low is None and high is None:
        raise ValueError("give low, high or both")
    rate = _positive(rate, "rate")
    low = Num(0) if low is None else Num(low)
    high = None if high is None else Num(high)

    def change(X):
        n = len(X)
        kept = [low <= min(k, n - k) * rate / n and (high is None or min(k, n - k) * rate / n <= high) for k in range(n)]
        return [v if keep != bool(stop) else Num(0) for v, keep in zip(X, kept)]
    x, found = _spectrum_changed(values, "frequency_filter", change)
    return [v.real for v in found] if all(v.is_real() for v in x) else found


def resample(values, count):
    """Data at another number of equal steps, with the same waves in it.

    Parameters
    ----------
    values : list of number
        The data. It's taken to go around: after the last number comes the first again.
    count : int
        How many numbers you want for the same time.

    Returns
    -------
    list of Num
        The new data. The first number belongs to the same time as before. With fewer numbers, the frequencies that
        are too high for them are left out.

    Raises
    ------
    ValueError
        If the list is empty, or count is below 1.

    See Also
    --------
    trigonometric_interpolation : The curve that it uses, as a formula.

    Examples
    --------
    >>> resample([1, 0, -1, 0], 8)[:3]
    [Num('1'), Num('0.70710678118654752440084436210484903928483593768847'), Num('0')]
    """
    m = _whole_number(count, "count")
    if m < 1:
        raise ValueError("count must be 1 or more")

    def change(X):
        n, new = len(X), [Num(0)] * m
        for k in range(-(n // 2), n // 2 + 1):
            if 2 * abs(k) <= m:
                # the fastest wave of an even length is shared by k and -k
                new[k % m] += X[k % n] / (2 if k and 2 * abs(k) == n else 1)
        return new
    x, found = _spectrum_changed(values, "resample", change)
    return [v.real for v in found] if all(v.is_real() for v in x) else found


def analytic_signal(values):
    """The complex data that turns around 0 while the real data swings.

    Parameters
    ----------
    values : list of number
        The data. It's taken to go around.

    Returns
    -------
    list of Num
        The data plus i times its Hilbert transform. The size of these numbers is the envelope of the data, and
        their angle its phase.

    Raises
    ------
    ValueError
        If the list is empty, or the numbers aren't real.

    See Also
    --------
    hilbert_transform : For functions.

    Examples
    --------
    How loud is a wave that swells up and down?

    >>> data = [(2 + cos(2*pi()*k/32))*cos(2*pi()*8*k/32) for k in range(32)]
    >>> [round(abs(z), 10) for z in analytic_signal(data)[::8]]
    [Num('3'), Num('2'), Num('1'), Num('2')]
    """
    def change(X):
        n = len(X)
        return [v * (1 if k == 0 or 2 * k == n else 2 if 2 * k < n else 0) for k, v in enumerate(X)]
    values = _numbers(values, "analytic_signal")
    if not all(v.is_real() for v in values):
        raise ValueError("analytic_signal needs real numbers")
    return _spectrum_changed(values, "analytic_signal", change)[1]


# ---- The curve between the points ----

def trigonometric_interpolation(values, lower=0, upper=None):
    """The curve made of the slowest waves that goes through data at equal steps.

    Parameters
    ----------
    values : list of number
        The data at lower, and then at equal steps. The step after the last one ends at upper, where it starts again.
    lower, upper : number, optional
        One period. It is 0 to 2 pi if you leave them out.

    Returns
    -------
    FourierSeries
        The curve. It prints as a formula, you can call it, and derivative works on it.

    Raises
    ------
    ValueError
        If the list is empty, or lower isn't below upper.

    See Also
    --------
    interpolate : With a polynomial, for data that doesn't repeat.
    fourier_series : For a function in place of data.
    resample : Only its values at other equal steps.

    Examples
    --------
    >>> trigonometric_interpolation([3, 1, 1, 1])
    <Fourier series up to n = 2: lambda x: 1.5 + cos(x) + cos(2*x)/2>
    >>> trigonometric_interpolation([0, 1, 0, -1], 0, 4)
    <Fourier series up to n = 2: lambda x: sin(pi()*x/2)>
    """
    x, digits = _numbers(values, "trigonometric_interpolation"), Num.precision
    n = len(x)
    with _working(digits):
        lower, upper = Num(lower), 2 * Num.pi() + Num(lower) if upper is None else Num(upper)
        if not (lower.is_real() and upper.is_real() and lower < upper):
            raise ValueError("lower and upper must be real, and lower below upper")
        X, found = _transform(x, _roots(n)), {}
        size = sum((abs(v) for v in x), Num(0))
        w = 2 * Num.pi() / (upper - lower)
        for k in range(n // 2 + 1):
            turn = exp(-I * k * w * lower) if lower else Num(1)
            plus = X[k] / n * turn * (Num(1) / 2 if 2 * k == n else 1)
            minus = X[-k] / n * turn.conjugate() * (Num(1) / 2 if 2 * k == n else 1)
            for wave, v in (("cos", plus + minus), ("sin", I * (plus - minus))):
                found[wave, k] = _round_to(v, size, digits + 5)
        return _GivenSeries(found, lower, upper, n // 2, digits)


def sinc_interpolation(values, spacing=1, start=0):
    """The function without high frequencies that goes through data at equal steps, by Shannon's theorem.

    Parameters
    ----------
    values : list of number
        The data. Before and after it the function is 0 at every step.
    spacing : number, optional
        The time between two numbers.
    start : number, optional
        The time of the first number.

    Returns
    -------
    function
        A function of t. It has no frequencies above 1/(2 spacing), and it's the only one like that.

    Raises
    ------
    ValueError
        If the list is empty, or spacing isn't above 0.

    See Also
    --------
    trigonometric_interpolation : If the data repeats.
    spline : If it's only about a smooth curve.

    Notes
    -----
    If a function has only frequencies below 1/(2 spacing), its values at all steps are enough to know it everywhere.
    This is how sound comes back from a list of numbers.

    Examples
    --------
    >>> f = sinc_interpolation([0, 1, 0])
    >>> f(1), f(1.5)
    (Num('1'), Num('0.63661977236758134307553505349005744813783858296183'))
    >>> 2/pi()
    Num('0.63661977236758134307553505349005744813783858296183')
    """
    x, spacing, start = _numbers(values, "sinc_interpolation"), _positive(spacing, "spacing"), Num(start)

    def curve(t):
        """The value at the time t."""
        u = (Num(t) - start) / spacing
        if u.is_integer():
            k = int(u)
            return x[k] if 0 <= k < len(x) else Num(0)
        def work():
            u = (Num(t) - start) / spacing     # sin(pi (u - k)) is the same for all k, but for the sign
            return sin(pi() * u) / pi() * sum(((-1) ** k * v / (u - k) for k, v in enumerate(x) if v), Num(0))
        return _with_digits(10, work) + 0
    return curve
