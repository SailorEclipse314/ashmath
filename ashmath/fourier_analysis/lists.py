"""Transforms of lists of numbers besides the FFT: grids, cosines, sines, plus and minus signs, and exact ones."""

from ..abstract_algebra.modular import primitive_root
from ..core.num import I, Num
from ..core.precision import _whole_number
from ..core.matrix import Matrix
from ..core.vector import Vector
from ..number_theory.primes import isprime
from ..transforms.fft import _numbers, _roots, _smallest_prime, _transform, _with_extra, convolve

__all__ = ["fftn", "ifftn", "fft_frequencies", "fftshift", "ifftshift", "dct", "idct", "dst", "idst",
           "circular_convolution", "cross_correlation", "deconvolve",
           "walsh_hadamard_transform", "inverse_walsh_hadamard_transform",
           "number_theoretic_transform", "inverse_number_theoretic_transform"]


# ---- Grids ----

def _flat(values, name):
    """(all numbers in one list, the shape) of lists in lists."""
    if isinstance(values, Matrix):
        values = values.entries
    if not isinstance(values, (list, tuple, Vector)):
        return [Num(values)], ()
    parts = [_flat(v, name) for v in values]
    if not parts:
        raise ValueError(f"{name} needs at least one number")
    if any(shape != parts[0][1] for _, shape in parts):
        raise ValueError(f"{name} needs rows that all have the same length")
    return [v for numbers, _ in parts for v in numbers], (len(parts),) + parts[0][1]


def _nested(numbers, shape):
    """The opposite of _flat."""
    if len(shape) == 1:
        return list(numbers)
    step = len(numbers) // shape[0]
    return [_nested(numbers[k:k + step], shape[1:]) for k in range(0, len(numbers), step)]


def _grid(values, name, inverse):
    numbers, shape = _flat(values, name)
    if not shape:
        raise TypeError(f"{name} needs a list of numbers, or lists in a list")

    def work():
        x, step = list(numbers), len(numbers)
        for n in shape:                        # one direction after the other
            block, step = step, step // n
            roots = _roots(n)
            for start in range(0, len(x), block):
                for k in range(start, start + step):
                    line = _transform(x[k:k + block:step], roots)
                    x[k:k + block:step] = [line[-j] / n for j in range(n)] if inverse else line
        return x
    size = sum((abs(v) for v in numbers), Num(0)) / (len(numbers) if inverse else 1)
    return _nested(_with_extra(work, lambda: size, len(numbers)), shape)


def fftn(values):
    """The discrete Fourier transform of a grid of numbers, in all its directions.

    Parameters
    ----------
    values : list of lists, or Matrix
        The grid. A picture is a list of rows, and lists can go deeper than that.

    Returns
    -------
    list of lists
        Lists of the same shape. ``X[k][l]`` is the sum of ``x[i][j] e**(-2 pi i (i k/m + j l/n))``.

    Raises
    ------
    ValueError
        If the rows don't all have the same length, or one is empty.

    See Also
    --------
    ifftn : Goes back.
    fft : For one list.

    Examples
    --------
    >>> fftn([[1, 2], [3, 4]])
    [[Num('10'), Num('-2')], [Num('-4'), Num('0')]]
    """
    return _grid(values, "fftn", False)


def ifftn(values):
    """The inverse of the discrete Fourier transform of a grid.

    Parameters
    ----------
    values : list of lists, or Matrix
        The transform of a grid.

    Returns
    -------
    list of lists
        The grid.

    Raises
    ------
    ValueError
        If the rows don't all have the same length, or one is empty.

    See Also
    --------
    fftn : The transform itself.

    Examples
    --------
    >>> ifftn([[10, -2], [-4, 0]])
    [[Num('1'), Num('2')], [Num('3'), Num('4')]]
    """
    return _grid(values, "ifftn", True)


# ---- Which entry is which frequency ----

def _count(n, what="n"):
    n = _whole_number(n, what)
    if n < 1:
        raise ValueError(f"{what} must be 1 or more")
    return n


def fft_frequencies(n, spacing=1):
    """The frequency that each entry of fft belongs to.

    Parameters
    ----------
    n : int
        How many numbers the list has.
    spacing : number, optional
        The time between two of them.

    Returns
    -------
    list of Num
        The frequencies in cycles for each unit of time. The second half is negative.

    Raises
    ------
    ValueError
        If n is below 1, or spacing isn't above 0.

    See Also
    --------
    fftshift : Puts them in order.
    power_spectrum : Does all of it for real data.

    Notes
    -----
    For even n the entry n/2 stands for both 1/2 and -1/2 of a cycle for each step. It's shown as negative.

    Examples
    --------
    >>> fft_frequencies(4, 0.5)
    [Num('0'), Num('0.5'), Num('-1'), Num('-0.5')]
    """
    n, spacing = _count(n), Num(spacing)
    if not spacing.is_real() or spacing <= 0:
        raise ValueError("spacing must be above 0")
    return [Num(k if 2 * k < n else k - n) / (n * spacing) for k in range(n)]


def _turned(values, name, places):
    if isinstance(values, Matrix):
        values = values.entries
    values = list(values)
    if not values:
        raise ValueError(f"{name} needs at least one number")
    k = places(len(values))
    values = values[k:] + values[:k]
    if isinstance(values[0], (list, tuple, Vector)):
        return [_turned(row, name, places) for row in values]
    return values


def fftshift(values):
    """Moves the frequency 0 of a transform to the middle, so that the frequencies go up from left to right.

    Parameters
    ----------
    values : list, list of lists, or Matrix
        What fft, fftn or fft_frequencies gave.

    Returns
    -------
    list
        The same entries in another order. Of lists in a list, the middle is in the middle in every direction.

    Raises
    ------
    ValueError
        If the list is empty.

    See Also
    --------
    ifftshift : Goes back.

    Examples
    --------
    >>> fftshift([0, 1, 2, -2, -1])
    [-2, -1, 0, 1, 2]
    """
    return _turned(values, "fftshift", lambda n: (n + 1) // 2)


def ifftshift(values):
    """Undoes fftshift.

    Parameters
    ----------
    values : list, list of lists, or Matrix
        Entries with the frequency 0 in the middle.

    Returns
    -------
    list
        The same entries in the order that ifft and ifftn want.

    Raises
    ------
    ValueError
        If the list is empty.

    See Also
    --------
    fftshift : The other way.

    Examples
    --------
    >>> ifftshift([-2, -1, 0, 1, 2])
    [0, 1, 2, -2, -1]
    """
    return _turned(values, "ifftshift", lambda n: n // 2)


# ---------------------------------------------------------------------------
# Cosine and sine transforms. cos(2 pi p q/N) is half of e**(-i ...) plus half
# of e**(i ...), so each number goes in at the places p and -p of a longer list,
# whose FFT has the answers at the places q. For each kind: N, p and q.
# ---------------------------------------------------------------------------

_COSINES = {1: lambda n: (2 * (n - 1), range(n), range(n)),
            2: lambda n: (4 * n, range(1, 2 * n, 2), range(n)),
            3: lambda n: (4 * n, range(n), range(1, 2 * n, 2)),
            4: lambda n: (8 * n, range(1, 2 * n, 2), range(1, 2 * n, 2))}
_SINES = {1: lambda n: (2 * (n + 1), range(1, n + 1), range(1, n + 1)),
          2: lambda n: (4 * n, range(1, 2 * n, 2), range(1, n + 1)),
          3: lambda n: (4 * n, range(1, n + 1), range(1, 2 * n, 2)),
          4: lambda n: (8 * n, range(1, 2 * n, 2), range(1, 2 * n, 2))}
_BACK = {1: 1, 2: 3, 3: 2, 4: 4}


def _with_waves(values, kind, name, sines, inverse):
    x = _numbers(values, name)
    if kind not in (1, 2, 3, 4) or isinstance(kind, bool):
        raise ValueError("kind must be 1, 2, 3 or 4")
    n = len(x)
    if kind == 1 and not sines and n < 2:
        raise ValueError("kind 1 needs at least two numbers")
    if inverse:
        kind = _BACK[kind]
        scale = Num(2) / (n + (1 if sines else -1) * (kind == 1))
    else:
        scale = Num(1)
    size, places, picks = (_SINES if sines else _COSINES)[kind](n)
    half = scale * (I / 2 if sines else Num(1) / 2)
    halved = {(1, False): (0, n - 1), (3, False): (0,), (3, True): (n - 1,)}.get((kind, sines), ())

    def work():
        long = [Num(0)] * size
        for j, p in enumerate(places):
            v = x[j] * half / (2 if j in halved else 1)
            long[p] += v
            long[-p % size] += -v if sines else v
        found = _transform(long, _roots(size))
        return [found[q] for q in picks]
    result = _with_extra(work, lambda: scale * sum((abs(v) for v in x), Num(0)), size)
    return [v.real for v in result] if all(v.is_real() for v in x) else result


def dct(values, kind=2):
    """The discrete cosine transform of a list: how much of each cosine is in it.

    Parameters
    ----------
    values : list of number
        The numbers x[0], ..., x[n - 1], real or complex.
    kind : int, optional
        1, 2, 3 or 4. Kind 2 is the usual one, which pictures and sound are stored with.

    Returns
    -------
    list of Num
        For kind 2, X[k] is the sum of ``x[j] cos(pi k (2 j + 1)/(2 n))`` over j.

    Raises
    ------
    ValueError
        If the list is empty, or there is no such kind.

    See Also
    --------
    idct : Goes back.
    dst : With sines.
    chebyt : A polynomial in these is a cosine transform in disguise.

    Notes
    -----
    The others have ``cos(pi j k/(n - 1))`` for kind 1, ``cos(pi j (2 k + 1)/(2 n))`` for kind 3 and
    ``cos(pi (2 j + 1)(2 k + 1)/(4 n))`` for kind 4. In kind 1 the first and last x count half, and in kind 3
    the first. There is no factor in front, as in fft. scipy has twice these numbers.

    Numbers that change slowly need only the first few X.

    Examples
    --------
    >>> [round(v, 6) for v in dct([1, 2, 3, 4])]
    [Num('10'), Num('-3.154322'), Num('0'), Num('-0.224171')]
    """
    return _with_waves(values, kind, "dct", False, False)


def idct(values, kind=2):
    """The inverse of the discrete cosine transform.

    Parameters
    ----------
    values : list of number
        The numbers that dct gave.
    kind : int, optional
        The kind that dct used: 1, 2, 3 or 4.

    Returns
    -------
    list of Num
        The numbers that dct started from.

    Raises
    ------
    ValueError
        If the list is empty, or there is no such kind.

    See Also
    --------
    dct : The transform itself.

    Examples
    --------
    >>> [round(v, 40) for v in idct(dct([1, 2, 3, 4]))]
    [Num('1'), Num('2'), Num('3'), Num('4')]
    """
    return _with_waves(values, kind, "idct", False, True)


def dst(values, kind=2):
    """The discrete sine transform of a list: how much of each sine is in it.

    Parameters
    ----------
    values : list of number
        The numbers x[0], ..., x[n - 1], real or complex.
    kind : int, optional
        1, 2, 3 or 4.

    Returns
    -------
    list of Num
        For kind 2, X[k] is the sum of ``x[j] sin(pi (2 j + 1)(k + 1)/(2 n))`` over j.

    Raises
    ------
    ValueError
        If the list is empty, or there is no such kind.

    See Also
    --------
    idst : Goes back.
    dct : With cosines.

    Notes
    -----
    The others have ``sin(pi (j + 1)(k + 1)/(n + 1))`` for kind 1, ``sin(pi (j + 1)(2 k + 1)/(2 n))`` for kind 3
    and ``sin(pi (2 j + 1)(2 k + 1)/(4 n))`` for kind 4. In kind 3 the last x counts half.

    Kind 1 is for something that is held at 0 at both ends, like a string.

    Examples
    --------
    One arch of a sine has only the first:

    >>> [round(v, 10) for v in dst([sin(pi()*k/4) for k in (1, 2, 3)], kind=1)]
    [Num('2'), Num('0'), Num('0')]
    """
    return _with_waves(values, kind, "dst", True, False)


def idst(values, kind=2):
    """The inverse of the discrete sine transform.

    Parameters
    ----------
    values : list of number
        The numbers that dst gave.
    kind : int, optional
        The kind that dst used: 1, 2, 3 or 4.

    Returns
    -------
    list of Num
        The numbers that dst started from.

    Raises
    ------
    ValueError
        If the list is empty, or there is no such kind.

    See Also
    --------
    dst : The transform itself.

    Examples
    --------
    >>> [round(v, 40) for v in idst(dst([1, 2, 3]))]
    [Num('1'), Num('2'), Num('3')]
    """
    return _with_waves(values, kind, "idst", True, True)


# ---- Convolutions ----

def circular_convolution(a, b):
    """The convolution of two lists that go around: after the last number comes the first again.

    Parameters
    ----------
    a, b : list of number
        Two lists of the same length.

    Returns
    -------
    list of Num
        c[k] is the sum of a[j] b[k - j] over j, where k - j counts around. The FFT turns it into a product:
        ``fft(c)[k] = fft(a)[k] fft(b)[k]``.

    Raises
    ------
    ValueError
        If the lists don't have the same length, or are empty.

    See Also
    --------
    convolve : For lists that end.

    Examples
    --------
    >>> circular_convolution([1, 2, 3, 4], [0, 1, 0, 0])
    [Num('4'), Num('1'), Num('2'), Num('3')]
    """
    a, b = _numbers(a, "circular_convolution"), _numbers(b, "circular_convolution")
    n = len(a)
    if len(b) != n:
        raise ValueError("circular_convolution needs two lists of the same length")
    if n <= 32:                                # faster directly, and exact for whole numbers
        return [sum((a[j] * b[k - j] for j in range(n)), Num(0)) for k in range(n)]

    def work():
        roots = _roots(n)
        back = _transform([u * v for u, v in zip(_transform(a, roots), _transform(b, roots))], roots)
        return [back[-k] / n for k in range(n)]
    return _with_extra(work, lambda: sum((abs(v) for v in a), Num(0)) * max(abs(v) for v in b), n)


def cross_correlation(a, b=None):
    """How alike two lists are, for each way of moving one along the other.

    Parameters
    ----------
    a : list of number
        The first list.
    b : list of number, optional
        The list that is moved. Without it a is compared with itself, the autocorrelation.

    Returns
    -------
    dict
        For each whole number k, how far b is moved, the sum of ``a[j + k] conjugate(b[j])``. It's largest
        where the two fit best.

    Raises
    ------
    ValueError
        If a list is empty.

    See Also
    --------
    convolve : The same with b turned around.
    correlation : One number between -1 and 1 for two lists of data.

    Examples
    --------
    Where in the first list is the second one?

    >>> c = cross_correlation([0, 0, 1, 5, 2, 0], [1, 5, 2])
    >>> max(c, key=c.get), c[2]
    (2, Num('30'))
    >>> cross_correlation([1, 2])
    {-1: Num('2'), 0: Num('5'), 1: Num('2')}
    """
    a = _numbers(a, "cross_correlation")
    b = a if b is None else _numbers(b, "cross_correlation")
    c = convolve(a, [v.conjugate() for v in reversed(b)])
    return {k - len(b) + 1: v for k, v in enumerate(c)}


def deconvolve(c, b):
    """Undoes a convolution: finds a list whose convolution with b is c.

    Parameters
    ----------
    c : list of number
        The convolution.
    b : list of number
        One of the two lists. Its first number can't be 0.

    Returns
    -------
    tuple
        (a, rest): convolve(a, b) plus rest is c. The rest is all 0 if c really is a convolution with b.

    Raises
    ------
    ValueError
        If c is shorter than b, or b starts with 0.

    See Also
    --------
    convolve : The other way.

    Notes
    -----
    This is dividing polynomials, so it's exact for fractions with a short decimal form. If b is much smaller at
    its start than later on, small errors in c grow a lot.

    Examples
    --------
    >>> deconvolve([1, 3, 5, 3], [1, 1])
    ([Num('1'), Num('2'), Num('3')], [Num('0'), Num('0'), Num('0'), Num('0')])
    """
    rest, b = _numbers(c, "deconvolve"), _numbers(b, "deconvolve")
    if len(rest) < len(b):
        raise ValueError("c must be at least as long as b")
    if not b[0]:
        raise ValueError("b can't start with 0")
    a = []
    for k in range(len(rest) - len(b) + 1):
        a.append(rest[k] / b[0])
        for j, v in enumerate(b):
            rest[k + j] = rest[k + j] - a[-1] * v if j else Num(0)
    return a, rest


# ---- Only plus and minus ----

def _signs(values, name):
    x = _numbers(values, name)
    if len(x) & (len(x) - 1):
        raise ValueError(f"{name} needs a list whose length is a power of 2")
    step = 1
    while step < len(x):
        for start in range(0, len(x), 2 * step):
            for k in range(start, start + step):
                x[k], x[k + step] = x[k] + x[k + step], x[k] - x[k + step]
        step *= 2
    return x


def walsh_hadamard_transform(values):
    """The Walsh-Hadamard transform: like the Fourier transform, but its waves are only 1 and -1.

    Parameters
    ----------
    values : list of number
        The numbers. How many there are must be a power of 2.

    Returns
    -------
    list of Num
        X[k] is the sum of x[j] with the sign ``(-1)**(number of ones that j and k share in binary)``.

    Raises
    ------
    ValueError
        If the length isn't a power of 2.

    See Also
    --------
    inverse_walsh_hadamard_transform : Goes back.
    group_fourier_series : This is the case of the group with x*x = 1 for all x.

    Notes
    -----
    It only adds and subtracts, so it's exact for whole numbers. For a function of bits it shows which bits the
    function depends on.

    Examples
    --------
    >>> walsh_hadamard_transform([1, 0, 1, 0, 0, 1, 1, 0])
    [Num('4'), Num('2'), Num('0'), Num('-2'), Num('0'), Num('2'), Num('0'), Num('2')]
    """
    return _signs(values, "walsh_hadamard_transform")


def inverse_walsh_hadamard_transform(values):
    """The inverse of the Walsh-Hadamard transform.

    Parameters
    ----------
    values : list of number
        The transform. Its length must be a power of 2.

    Returns
    -------
    list of Num
        The numbers it came from. It's the same transform again, divided by the length.

    Raises
    ------
    ValueError
        If the length isn't a power of 2.

    See Also
    --------
    walsh_hadamard_transform : The transform itself.

    Examples
    --------
    >>> inverse_walsh_hadamard_transform([4, 2, 0, -2, 0, 2, 0, 2])
    [Num('1'), Num('0'), Num('1'), Num('0'), Num('0'), Num('1'), Num('1'), Num('0')]
    """
    x = _signs(values, "inverse_walsh_hadamard_transform")
    return [v / len(x) for v in x]


# ---- Whole numbers modulo a prime ----

def _modular(x, powers, p):
    """The transform of x. powers are those of the root of unity for len(x), or a multiple."""
    n = len(x)
    if n == 1:
        return x
    q = _smallest_prime(n)
    m, step, size = n // q, len(powers) // n, len(powers)
    parts = [_modular(x[j::q], powers, p) for j in range(q)]
    return [sum(powers[j * k * step % size] * parts[j][k % m] for j in range(q)) % p for k in range(n)]


def _checked_modular(values, p, name):
    values = [_whole_number(v, name) for v in values]
    p, n = _whole_number(p, "p"), len(values)
    if not n:
        raise ValueError(f"{name} needs at least one number")
    if p < 2 or not isprime(p):
        raise ValueError("p must be a prime")
    if (p - 1) % n:
        raise ValueError(f"the length must divide p - 1, and {n} doesn't divide {p - 1}")
    root = pow(int(primitive_root(p)), (p - 1) // n, p)
    return [v % p for v in values], p, root


def _powers(root, n, p):
    powers = [1]
    for _ in range(n - 1):
        powers.append(powers[-1] * root % p)
    return powers


def number_theoretic_transform(values, p=998244353):
    """The Fourier transform of whole numbers modulo a prime, which has no rounding at all.

    Parameters
    ----------
    values : list of int
        The numbers. How many there are must divide p - 1.
    p : int, optional
        A prime. The one you get without it is ``119 * 2**23 + 1``, which goes with every power of 2 up to
        ``2**23``.

    Returns
    -------
    list of int
        X[k] is the sum of ``x[j] r**(j k)`` modulo p, from 0 to p - 1. Here r is
        ``primitive_root(p)**((p - 1)/n)``, which takes the place of ``e**(-2 pi i/n)``.

    Raises
    ------
    ValueError
        If p isn't a prime, or the length doesn't divide p - 1.

    See Also
    --------
    inverse_number_theoretic_transform : Goes back.
    fft : With complex numbers.
    primitive_root : Where r comes from.

    Notes
    -----
    Multiplying two transforms and going back gives the circular convolution modulo p. That's how computers
    multiply very large numbers.

    Examples
    --------
    >>> number_theoretic_transform([1, 2, 3, 4], 5)
    [0, 4, 3, 2]
    """
    x, p, root = _checked_modular(values, p, "number_theoretic_transform")
    return _modular(x, _powers(root, len(x), p), p)


def inverse_number_theoretic_transform(values, p=998244353):
    """The inverse of the number theoretic transform.

    Parameters
    ----------
    values : list of int
        The transform.
    p : int, optional
        The same prime.

    Returns
    -------
    list of int
        The numbers it came from, from 0 to p - 1.

    Raises
    ------
    ValueError
        If p isn't a prime, or the length doesn't divide p - 1.

    See Also
    --------
    number_theoretic_transform : The transform itself.

    Examples
    --------
    >>> inverse_number_theoretic_transform([0, 4, 3, 2], 5)
    [1, 2, 3, 4]
    """
    x, p, root = _checked_modular(values, p, "inverse_number_theoretic_transform")
    n = len(x)
    found, shrink = _modular(x, _powers(root, n, p), p), pow(n, p - 2, p)
    return [found[-k] * shrink % p for k in range(n)]
