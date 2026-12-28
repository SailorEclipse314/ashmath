"""Points that fill a box more evenly than random ones."""

from ..core.num import Num
from ..stochastic_processes.chances import _count_of, _randomness

__all__ = ["halton_points", "sobol_points", "latin_hypercube", "discrepancy"]

# The numbers of S. Joe and F. Kuo (2008) for the dimensions after the first one: a primitive polynomial and the first directions.
_DIRECTIONS = [(0, (1,)), (1, (1, 3)), (1, (1, 3, 1)), (2, (1, 1, 1)), (1, (1, 1, 3, 3)), (4, (1, 3, 5, 13)), (2, (1, 1, 5, 5, 17)), (4, (1, 1, 5, 5, 5)),
               (7, (1, 1, 7, 11, 19)), (11, (1, 1, 5, 1, 1)), (13, (1, 1, 1, 3, 11)), (14, (1, 3, 5, 5, 31)), (1, (1, 3, 3, 9, 7, 49)), (13, (1, 1, 1, 15, 21, 21)),
               (16, (1, 3, 1, 13, 27, 49)), (19, (1, 1, 1, 15, 7, 5)), (22, (1, 3, 1, 15, 13, 25)), (25, (1, 1, 5, 5, 19, 61)), (1, (1, 3, 7, 11, 23, 15, 103)),
               (4, (1, 3, 7, 13, 13, 15, 69))]
_BITS = 40


def _direction_numbers(d):
    """For each dimension 40 whole numbers. Point number n is the xor of those where the Gray code of n has a 1."""
    out = [[1 << (_BITS - 1 - k) for k in range(_BITS)]]
    for a, m in _DIRECTIONS[:d - 1]:
        s = len(m)
        v = [m[k] << (_BITS - 1 - k) for k in range(s)]
        for k in range(s, _BITS):
            new = v[k - s] ^ (v[k - s] >> s)
            for i in range(1, s):
                if a >> (s - 1 - i) & 1:
                    new ^= v[k - i]
            v.append(new)
        out.append(v)
    return out


def _sobol(count, d, rng=None):
    """Tuples of floats. With rng, all points are moved by the same random bits, so each one alone is random and they stay as even."""
    table = _direction_numbers(d)
    now = [rng.getrandbits(_BITS) for _ in range(d)] if rng is not None else [0] * d
    half = 0.5 if rng is not None else 0.0               # never exactly 0
    size = 2.0 ** -_BITS
    for n in range(count):
        yield tuple([(v + half) * size for v in now])
        k = ((n + 1) & -(n + 1)).bit_length() - 1        # the bit in which the Gray code changes
        now = [v ^ row[k] for v, row in zip(now, table)]


def _dimensions(d, most):
    d = _count_of(d, "dimensions", 1)
    if d > most:
        raise ValueError(f"this works for up to {most} dimensions")
    return d


def sobol_points(count, dimensions, seed=None):
    """The first points of Sobol's sequence, which fill a box very evenly.

    Parameters
    ----------
    count : int
        How many points. Powers of 2 are best.
    dimensions : int
        How many numbers each point has, up to 21.
    seed : int, optional
        With a seed the points are moved in a random way that keeps them even. Without it they begin with 0, 0, ...

    Returns
    -------
    list of tuple
        The points, with floats from 0 to 1.

    Raises
    ------
    ValueError
        If there are more than 21 dimensions.

    See Also
    --------
    halton_points : Simpler, and good in few dimensions.
    monte_carlo_integral : Uses them.
    discrepancy : How even points are.

    Notes
    -----
    Of the first 2**k points, exactly one is in each of 2**k equal boxes, for many shapes of boxes. The average of a smooth function over n of them has an error of
    about 1/n. With random points it is 1/sqrt(n).

    Examples
    --------
    >>> sobol_points(4, 2)
    [(0.0, 0.0), (0.5, 0.5), (0.75, 0.25), (0.25, 0.75)]
    """
    return list(_sobol(_count_of(count, "count"), _dimensions(dimensions, 21), None if seed is None else _randomness(seed)))


_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]


def halton_points(count, dimensions, seed=None):
    """The first points of Halton's sequence, which fill a box evenly.

    Parameters
    ----------
    count : int
        How many points.
    dimensions : int
        How many numbers each point has, up to 25. Above 6 or so the points of `sobol_points` are better.
    seed : int, optional
        With a seed all points are moved by the same random distances, around the edges of the box.

    Returns
    -------
    list of tuple
        The points, with floats from 0 to 1.

    Raises
    ------
    ValueError
        If there are more than 25 dimensions.

    See Also
    --------
    sobol_points, latin_hypercube : Other even points.
    discrepancy : How even points are.

    Notes
    -----
    The number k of a point is written in base 2, 3, 5, 7, ..., one for each dimension, and its digits are put behind the point in the other order.

    Examples
    --------
    >>> [(x, round(y, 4)) for x, y in halton_points(4, 2)]
    [(0.5, 0.3333), (0.25, 0.6667), (0.75, 0.1111), (0.125, 0.4444)]
    """
    d, out = _dimensions(dimensions, len(_PRIMES)), []
    rng = None if seed is None else _randomness(seed)
    shift = [0.0 if rng is None else rng.random() for _ in range(d)]
    for n in range(1, _count_of(count, "count") + 1):
        point = []
        for p, s in zip(_PRIMES, shift):
            top, bottom, k = 0, 1, n
            while k:
                k, digit = divmod(k, p)
                top, bottom = top * p + digit, bottom * p
            point.append((top / bottom + s) % 1.0)
        out.append(tuple(point))
    return out


def latin_hypercube(count, dimensions, seed=None):
    """Random points of which each one has its own row in every direction.

    Parameters
    ----------
    count : int
        How many points.
    dimensions : int
        How many numbers each point has.
    seed : int, optional
        The same seed gives the same points.

    Returns
    -------
    list of tuple
        The points, with floats from 0 to 1.

    See Also
    --------
    sobol_points, halton_points : Points without chance.

    Notes
    -----
    Each side is cut into as many equal parts as there are points, and each part is used once, like rooks that don't attack each other. This is good for trying out
    an experiment with many inputs a few times.

    Examples
    --------
    >>> points = latin_hypercube(5, 2, seed=1)
    >>> sorted(int(5*x) for x, y in points), sorted(int(5*y) for x, y in points)
    ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    """
    count, rng, columns = _count_of(count, "count"), _randomness(seed), []
    for _ in range(_count_of(dimensions, "dimensions", 1)):
        rows = list(range(count))
        rng.shuffle(rows)
        columns.append([(k + rng.random()) / count for k in rows])
    return list(zip(*columns))


def discrepancy(points):
    """How unevenly points fill the box from 0 to 1.

    Parameters
    ----------
    points : list of tuple
        Points with numbers from 0 to 1.

    Returns
    -------
    float
        The L2 star discrepancy. Smaller is more even.

    Raises
    ------
    ValueError
        If there are no points, or one isn't in the box.

    See Also
    --------
    sobol_points, halton_points, latin_hypercube : Even points.

    Notes
    -----
    A box from 0 to a place x should have as many of the points as its size says. This is how far off that is, as the root of the average square over all x (Warnock's
    formula). It takes time that grows with the square of the number of points.

    Examples
    --------
    >>> even, chance = sobol_points(256, 2), list(zip(*[iter(float(x) for x in uniform_sample(512))]*2))
    >>> discrepancy(even) < discrepancy(chance)
    True
    """
    rows = [tuple(float(Num(v)) for v in (p if isinstance(p, (tuple, list)) or hasattr(p, "__iter__") else [p])) for p in points]
    if not rows or any(len(r) != len(rows[0]) or not all(0 <= v <= 1 for v in r) for r in rows):
        raise ValueError("this needs points with numbers from 0 to 1")
    n, d = len(rows), len(rows[0])
    single = double = 0.0
    for i, p in enumerate(rows):
        part = 1.0
        for v in p:
            part *= (1 - v * v) / 2
        single += part
        for q in rows[:i + 1]:
            part = 1.0
            for v, w in zip(p, q):
                part *= 1 - (v if v > w else w)
            double += part if q is p else 2 * part
    return max(3.0 ** -d - 2 * single / n + double / n ** 2, 0.0) ** 0.5
