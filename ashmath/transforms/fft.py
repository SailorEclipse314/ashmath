"""The fast Fourier transform."""

from ..core.integers import _digits
from ..core.num import I, Num
from ..core.dual import _Dual
from ..core.flows import _linear_map
from ..core.functions import cos, sin
from ..core.precision import _round_to
from ..core.vector import Vector

__all__ = ["fft", "ifft", "convolve"]


# ---------------------------------------------------------------------------
# A list of n = p*m numbers is split into p lists of m (every p-th number).
# Those are transformed first and then put together, and so on down for m.
# That takes about n * (sum of the prime factors of n) steps. A large prime
# factor would make that slow, so there Bluestein's method turns the transform
# into a convolution, which can use a power of 2 as its length.
# ---------------------------------------------------------------------------

_LARGE_PRIME = 50


def _numbers(values, name):
    if not isinstance(values, (list, tuple, Vector)):
        values = list(values)
    values = [Num(v) for v in values]
    if not values:
        raise ValueError(f"{name} needs at least one number")
    return values


def _roots(n):
    """e**(-2*pi*i*k/n) for k = 0 .. n-1, exact at quarter turns."""
    step = 2 * Num.pi() / n
    roots = []
    for k in range(n // 8 + 1):
        roots.append(Num(cos(step * k), -sin(step * k)))
    for k in range(len(roots), n // 2 + 1):
        if 4 * k == n:
            roots.append(-I)
        elif 2 * k == n:
            roots.append(Num(-1))
        elif n % 4 == 0 and 4 * k < n:         # mirror image in the 1/8 line
            z = roots[n // 4 - k]
            roots.append(Num(-z.imag, -z.real))
        elif n % 4 == 0:                       # a quarter turn further
            z = roots[k - n // 4]
            roots.append(Num(z.imag, -z.real))
        else:
            roots.append(Num(cos(step * k), -sin(step * k)))
    for k in range(len(roots), n):
        roots.append(roots[n - k].conjugate())
    return roots


def _smallest_prime(n):
    p = 2
    while p * p <= n:
        if n % p == 0:
            return p
        p += 1
    return n


def _transform(x, roots):
    """The transform of x. roots are those of len(x), or of a multiple."""
    n = len(x)
    if n == 1:
        return x
    p = _smallest_prime(n)
    if p > _LARGE_PRIME:
        return _bluestein(x)
    m, step = n // p, len(roots) // n
    parts = [_transform(x[j::p], roots) for j in range(p)]
    if p == 2:
        even, odd = parts
        turned = [roots[k * step] * odd[k] for k in range(m)]
        return [a + b for a, b in zip(even, turned)] + [a - b for a, b in zip(even, turned)]
    result = []
    for k in range(n):
        total = parts[0][k % m]
        for j in range(1, p):
            total += roots[j * k % n * step] * parts[j][k % m]
        result.append(total)
    return result


def _bluestein(x):
    """The transform of x for any length. j*k = (j**2 + k**2 - (k - j)**2)/2
    makes it a convolution with e**(pi*i*j**2/n)."""
    n = len(x)
    size = 1
    while size < 2 * n - 1:
        size *= 2
    half_roots = _roots(2 * n)
    chirp = [half_roots[k * k % (2 * n)] for k in range(n)]
    a = [v * c for v, c in zip(x, chirp)] + [Num(0)] * (size - n)
    b = [Num(0)] * size
    for k in range(n):
        b[k] = b[-k] = chirp[k].conjugate()
    return [v * c for v, c in zip(_around(a, b), chirp)]


def _around(a, b):
    """The convolution of two lists of the same length that wraps around."""
    n, roots = len(a), _roots(len(a))
    product = [u * v for u, v in zip(_transform(a, roots), _transform(b, roots))]
    back = _transform(product, roots)
    return [back[-k] / n for k in range(n)]


def _with_extra(work, size, n):
    """work() with extra digits. Digits too small next to size are dropped."""
    old = Num.precision
    Num.precision = old + 10 + _digits(n)
    try:
        result = work()
        size = size()
    finally:
        Num.precision = old
    return [_round_to(v, size, old) for v in result]


def fft(values):
    """The discrete Fourier transform of a list of numbers.

    Parameters
    ----------
    values : list of number
        The numbers x[0], ..., x[n - 1], real or complex.

    Returns
    -------
    list of Num
        X[k] is the sum of ``x[j] e**(-2 pi i j k / n)`` over j, for k = 0, ..., n - 1.

    Raises
    ------
    ValueError
        If the list is empty.

    See Also
    --------
    ifft : Goes back.
    fourier_transform : For functions.

    Notes
    -----
    The list can have any length. A power of 2 is fastest. X[k] belongs to the frequency k/n for k
    below n/2, and to (k - n)/n above that.

    Examples
    --------
    >>> fft([1, 2, 3, 4])
    [10, -2 + 2i, -2, -2 - 2i]
    """
    x = _numbers(values, "fft")
    if any(isinstance(v, _Dual) for v in x):
        return _linear_map(fft, fft, x)
    return _with_extra(lambda: _transform(x, _roots(len(x))),
                       lambda: sum((abs(v) for v in x), Num(0)), len(x))


def ifft(values):
    """The inverse of the discrete Fourier transform.

    Parameters
    ----------
    values : list of number
        The numbers X[0], ..., X[n - 1], real or complex.

    Returns
    -------
    list of Num
        x[j] is the sum of ``X[k] e**(2 pi i j k / n)`` over k, divided by n.

    Raises
    ------
    ValueError
        If the list is empty.

    See Also
    --------
    fft : The transform itself.

    Examples
    --------
    >>> ifft([10, -2 + 2*I, -2, -2 - 2*I])
    [1, 2, 3, 4]
    """
    x = _numbers(values, "ifft")
    if any(isinstance(v, _Dual) for v in x):
        return _linear_map(ifft, ifft, x)
    n = len(x)

    def work():
        forward = _transform(x, _roots(n))
        return [forward[-k] / n for k in range(n)]
    return _with_extra(work, lambda: sum((abs(v) for v in x), Num(0)) / n, n)


def convolve(a, b):
    """The convolution of two lists of numbers.

    Parameters
    ----------
    a, b : list of number
        The lists, real or complex.

    Returns
    -------
    list of Num
        c[k] is the sum of a[j] b[k - j] over j. It has len(a) + len(b) - 1 numbers.

    Raises
    ------
    ValueError
        If a list is empty.

    See Also
    --------
    fft : How it is worked out.

    Notes
    -----
    These are also the coefficients of the product of two polynomials.

    Examples
    --------
    >>> convolve([1, 2, 3], [1, 1])
    [1, 3, 5, 3]
    """
    a, b = _numbers(a, "convolve"), _numbers(b, "convolve")
    n = len(a) + len(b) - 1
    if min(len(a), len(b)) <= 16:              # faster directly
        result = [Num(0)] * n
        for i, u in enumerate(a):
            for j, v in enumerate(b):
                result[i + j] += u * v
        return result
    size = 1
    while size < n:
        size *= 2

    if any(isinstance(v, _Dual) for v in a + b):
        return ifft([u * v for u, v in zip(fft(a + [Num(0)] * (size - len(a))), fft(b + [Num(0)] * (size - len(b))))])[:n]

    def work():
        return _around(a + [Num(0)] * (size - len(a)), b + [Num(0)] * (size - len(b)))[:n]
    return _with_extra(work, lambda: sum((abs(v) for v in a), Num(0)) * max(abs(v) for v in b), size)
