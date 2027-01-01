"""The dimension of attractors, from their points or from Lyapunov exponents."""

from ..calculus.float_code import _from_floats
from ..core.float_functions import floor, log
from ..core.num import Num
from ..core.vector import Vector

__all__ = ["kaplan_yorke_dimension", "correlation_dimension", "box_dimension"]


def kaplan_yorke_dimension(exponents):
    """The dimension of an attractor by the formula of Kaplan and Yorke, from its Lyapunov exponents.

    Parameters
    ----------
    exponents : list of number
        All Lyapunov exponents, in any order.

    Returns
    -------
    Num
        The dimension. It isn't a whole number for a strange attractor.

    Raises
    ------
    ValueError
        If there are no exponents.

    See Also
    --------
    DynamicalSystem.lyapunov_exponents, IteratedMap.lyapunov_exponents : Work them out.
    correlation_dimension : From points.

    Notes
    -----
    It adds the exponents, the largest first, as long as the sum isn't negative, and takes a part of the next one that makes it 0. This is a conjecture that
    fits typical attractors.

    Examples
    --------
    Lorenz's attractor:

    >>> kaplan_yorke_dimension(["0.906", 0, "-14.572"])
    2.0621740323908866318967883612407356574251990118035
    """
    values = sorted((Num(v) for v in exponents), reverse=True)
    if not values:
        raise ValueError("this needs at least one exponent")
    total = Num(0)
    for k, v in enumerate(values):
        if total + v < 0:
            return k + total / abs(v)
        total += v
    return Num(len(values))


def _places(points):
    out = [tuple(float(v) for v in (p if isinstance(p, (Vector, list, tuple)) else [p])) for p in points]
    if len(out) < 100:
        raise ValueError("this needs at least 100 points, and many more for a good answer")
    if len({len(p) for p in out}) > 1:
        raise ValueError("all points must have as many numbers")
    low = [min(c) for c in zip(*out)]
    size = max(max(c) - a for c, a in zip(zip(*out), low))
    if not size:
        raise ValueError("all points are the same")
    return [tuple((v - a) / size for v, a in zip(p, low)) for p in out]


def _steepness(xs, ys):
    """The slope of the line that fits best."""
    n = len(xs)
    a, b = sum(xs) / n, sum(ys) / n
    return sum((x - a) * (y - b) for x, y in zip(xs, ys)) / sum((x - a) ** 2 for x in xs)


def correlation_dimension(points):
    """The dimension of a cloud of points, from how many pairs are close together (Grassberger and Procaccia).

    Parameters
    ----------
    points : list of Vector, list or number
        At least 100 points. A few thousand give an error of a few hundredths.

    Returns
    -------
    Num
        The dimension, with 3 digits.

    Raises
    ------
    ValueError
        If there are too few points, or they are all the same.

    See Also
    --------
    box_dimension : Counts boxes.
    kaplan_yorke_dimension : From Lyapunov exponents.
    similarity_dimension : For shapes made of smaller copies.

    Notes
    -----
    The number of pairs closer than r grows like r**dimension. It uses distances between about 1/200 and 1/12 of the size of the cloud, or a bit more for few
    points. At most 5000 points are used, spread evenly over the list.

    Examples
    --------
    >>> henon = IteratedMap.henon().points([0, 0], 3000)
    >>> abs(correlation_dimension(henon) - Num("1.21")) < Num("0.04")
    True
    """
    places = _places(points)
    if len(places) > 5000:
        places = [places[k * len(places) // 5000] for k in range(5000)]
    radii = [2.0 ** (-k / 2) / 12 for k in range(9)]
    counts, cells = [0] * len(radii), {}
    for p in places:                                   # only neighbors in a grid can be close enough
        cells.setdefault(tuple(floor(v / radii[0]) for v in p), []).append(p)
    squares = [r * r for r in radii]
    around = [()]
    for _ in places[0]:
        around = [m + (d,) for m in around for d in (-1, 0, 1)]
    for cell, inside in cells.items():
        for move in around:
            other = tuple(c + d for c, d in zip(cell, move))
            if other < cell or other not in cells:
                continue
            for i, p in enumerate(inside):
                for q in cells[other][i + 1:] if other == cell else cells[other]:
                    d = 0.0
                    for a, b in zip(p, q):
                        d += (a - b) * (a - b)
                    for k, s in enumerate(squares):
                        if d >= s:
                            break
                        counts[k] += 1
    good = [(log(r), log(c)) for r, c in zip(radii, counts) if c >= 30]
    if len(good) < 3:
        raise ValueError("there are too few points close to each other. Give more points")
    return _from_floats(_steepness(*zip(*good)), 3)


def box_dimension(points):
    """The dimension of a cloud of points, from how many boxes of a grid it touches.

    Parameters
    ----------
    points : list of Vector, list or number
        At least 100 points. Some ten thousand are better.

    Returns
    -------
    Num
        The dimension, with 3 digits. Often only the first one or two are right.

    Raises
    ------
    ValueError
        If there are too few points, or they are all the same.

    See Also
    --------
    correlation_dimension : Usually more accurate for the same points.
    similarity_dimension : For shapes made of smaller copies.

    Notes
    -----
    The number of boxes of size r grows like r**-dimension. It uses sizes from 1/4 down to where a box has about 5 points on average.

    Examples
    --------
    >>> circle = [[cos(k), sin(k)] for k in range(3000)]
    >>> abs(box_dimension(circle) - 1) < Num("0.1")
    True
    """
    places, xs, ys, size = _places(points), [], [], 4.0
    while True:
        boxes = len({tuple(floor(v * size * 0.999999) for v in p) for p in places})
        if len(places) < 5 * boxes and len(xs) >= 3 or size > 1e6:
            break
        xs.append(log(size))
        ys.append(log(boxes))
        size *= 2 ** 0.5
    return _from_floats(_steepness(xs, ys), 3)
