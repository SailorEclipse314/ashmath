"""Lattice paths: ways to walk from point to point with given steps, perhaps without leaving a region or crossing each other."""

from ..core.integers import _binomial
from ..core.precision import _whole_number

__all__ = ["count_paths", "lattice_paths", "nonintersecting_paths", "ballot_number", "narayana", "motzkin", "schroeder", "delannoy"]

_MOST_TRIES = 10000


def _point(p):
    try:
        return tuple(_whole_number(x, "a point") for x in p)
    except TypeError:
        raise TypeError("a point or step is a tuple of whole numbers, like (3, 2)") from None


def _read(end, steps, start, length):
    end = _point(end)
    start = (0,) * len(end) if start is None else _point(start)
    steps = [_point(s) for s in steps]
    if any(len(p) != len(end) for p in steps + [start]) or not end:
        raise ValueError("the points and steps must have the same number of coordinates")
    if len(set(steps)) < len(steps):
        raise ValueError("a step is there twice")
    if length is not None:
        length = _whole_number(length, "the length")
    return end, steps, start, length


def _forward(steps, size):
    """A direction in which every step goes ahead, as whole numbers, or None. It exists unless some steps can lead back to where they began."""
    w = [sum(s[i] for s in steps) for i in range(size)]
    for _ in range(_MOST_TRIES):                            # the perceptron rule finds one if there is one
        bad = next((s for s in steps if sum(a * b for a, b in zip(w, s)) <= 0), None)
        if bad is None:
            return w
        w = [a + b for a, b in zip(w, bad)]
    return None


def _table(end, steps, start, allowed, length):
    """(ways, left): ways(p, left) are the numbers of paths from p to the end. left is the number of steps that are left, or None."""
    fine = {}

    def is_fine(p):
        if p not in fine:
            fine[p] = allowed is None or bool(allowed(*p))
        return fine[p]
    if length is None:
        w = _forward(steps, len(end))
        if w is None:
            raise ValueError("with these steps a path can go in circles, so there can be infinitely many. Give the length")

        def height(p):
            return sum(a * b for a, b in zip(w, p))
    layers, last = [{start: 1} if is_fine(start) else {}], {}
    if length is not None:                                  # one layer for each number of steps
        for _ in range(length):
            new = {}
            for p, count in layers[-1].items():
                for s in steps:
                    q = tuple(a + b for a, b in zip(p, s))
                    if is_fine(q):
                        new[q] = new.get(q, 0) + count
            layers.append(new)
        return layers
    top, waiting = height(end), {height(start): layers[0]}  # one layer for each height
    while waiting:
        h = min(waiting)
        layer = waiting.pop(h)
        if h == top:
            last = layer
        if h >= top:
            break
        for p, count in layer.items():
            for s in steps:
                q = tuple(a + b for a, b in zip(p, s))
                k = height(q)
                if k <= top and is_fine(q):
                    row = waiting.setdefault(k, {})
                    row[q] = row.get(q, 0) + count
    return [last]


def count_paths(end, steps=((1, 0), (0, 1)), start=None, allowed=None, length=None):
    """How many ways there are to walk from one point to another.

    Parameters
    ----------
    end : tuple of int
        The last point, in any number of dimensions.
    steps : list of tuple, optional
        The steps that you may take, each as often as you like. Without it, one to the right or one up.
    start : tuple of int, optional
        The first point. Without it, the origin.
    allowed : function, optional
        ``allowed(x, y)`` says if a path may touch this point. It must hold for the start and the end too.
    length : int, optional
        The number of steps. You need it if some steps could take you back to where you were.

    Returns
    -------
    int
        The number of paths.

    Raises
    ------
    ValueError
        If there could be infinitely many paths, or the points don't have the same number of coordinates.

    See Also
    --------
    lattice_paths : The paths themselves.
    nonintersecting_paths : Several paths that don't touch.
    RandomWalk : Walks by chance.

    Examples
    --------
    Through a town with 5 x 3 blocks, and then without going above the diagonal:

    >>> count_paths((5, 3))
    56
    >>> count_paths((5, 5), allowed=lambda x, y: y <= x)
    42

    A knight that comes back to its corner of the chessboard after 6 moves:

    >>> knight = [(a, b) for a in (-2, -1, 1, 2) for b in (-2, -1, 1, 2) if abs(a) != abs(b)]
    >>> count_paths((0, 0), knight, allowed=lambda x, y: 0 <= x < 8 and 0 <= y < 8, length=6)
    264
    """
    end, steps, start, length = _read(end, steps, start, length)
    if length is not None and length < 0:
        return 0
    return _table(end, steps, start, allowed, length)[-1].get(end, 0)


def lattice_paths(end, steps=((1, 0), (0, 1)), start=None, allowed=None, length=None):
    """All ways to walk from one point to another.

    Parameters
    ----------
    end : tuple of int
        The last point.
    steps : list of tuple, optional
        The steps that you may take. Without it, one to the right or one up.
    start : tuple of int, optional
        The first point. Without it, the origin.
    allowed : function, optional
        ``allowed(x, y)`` says if a path may touch this point.
    length : int, optional
        The number of steps. You need it if some steps could take you back to where you were.

    Returns
    -------
    list of list of tuple
        The points of each path, from the start to the end.

    Raises
    ------
    ValueError
        If there could be infinitely many paths, or the points don't have the same number of coordinates.

    See Also
    --------
    count_paths : Only how many there are, which works for much larger numbers.

    Examples
    --------
    The mountains that you can draw with 3 strokes up and 3 down:

    >>> for path in lattice_paths((6, 0), [(1, 1), (1, -1)], allowed=lambda x, y: y >= 0):
    ...     print([y for x, y in path])
    [0, 1, 2, 3, 2, 1, 0]
    [0, 1, 2, 1, 2, 1, 0]
    [0, 1, 2, 1, 0, 1, 0]
    [0, 1, 0, 1, 2, 1, 0]
    [0, 1, 0, 1, 0, 1, 0]
    """
    end, steps, start, length = _read(end, steps, start, length)
    if length is not None and length < 0:
        return []
    # back from the end, to know from where it can still be reached
    back = [tuple(-a for a in s) for s in steps]
    fine = {}

    def is_fine(p):
        if p not in fine:
            fine[p] = allowed is None or bool(allowed(*p))
        return fine[p]
    if not is_fine(start) or not is_fine(end):
        return []
    if length is None:
        w = _forward(steps, len(end))
        if w is None:
            raise ValueError("with these steps a path can go in circles, so there can be infinitely many. Give the length")
        bottom = sum(a * b for a, b in zip(w, start))
        good, pending = {end}, [end]
        while pending:
            p = pending.pop()
            for s in back:
                q = tuple(a + b for a, b in zip(p, s))
                if q not in good and sum(a * b for a, b in zip(w, q)) >= bottom and is_fine(q):
                    good.add(q)
                    pending.append(q)
        layers = None
    else:
        layers = [{end}]
        for _ in range(length):
            layers.append({q for p in layers[-1] for q in (tuple(a + b for a, b in zip(p, s)) for s in back) if is_fine(q)})
        good = layers[-1]
    if start not in good:
        return []
    out, pending = [], [[start]]
    while pending:
        path = pending.pop()
        if path[-1] == end if length is None else len(path) == length + 1:
            out.append(path)
            continue
        good = good if layers is None else layers[length - len(path)]
        for s in reversed(steps):
            q = tuple(a + b for a, b in zip(path[-1], s))
            if q in good:
                pending.append(path + [q])
    return out


def nonintersecting_paths(starts, ends, allowed=None):
    """How many ways there are to walk from several points to several others, so that no two paths have a point in common.

    Parameters
    ----------
    starts : list of tuple of int
        Where the paths begin.
    ends : list of tuple of int
        Where they end: the first path at the first of them, and so on.
    allowed : function, optional
        ``allowed(x, y)`` says if a path may touch this point.

    Returns
    -------
    int
        The number of ways. Each path goes one to the right or one up at each step.

    Raises
    ------
    ValueError
        If there aren't as many ends as starts, or the points aren't in the plane, or if the starts and ends aren't in order.

    See Also
    --------
    count_paths : A single path.
    plane_partitions : Boxes in a corner, which are such paths too.

    Notes
    -----
    It is the determinant of the numbers of single paths (Lindström, Gessel and Viennot). For that the paths must cross if they went to
    each other's ends. So the starts must go down and to the right, or stay in the same row or column, and so must the ends.

    Examples
    --------
    >>> nonintersecting_paths([(0, 1), (1, 0)], [(2, 3), (3, 2)])
    20
    >>> count_paths((2, 2))**2 - count_paths((3, 1))*count_paths((1, 3))
    20
    """
    starts, ends = [_point(p) for p in starts], [_point(p) for p in ends]
    if len(starts) != len(ends) or not starts:
        raise ValueError("give as many ends as starts")
    if any(len(p) != 2 for p in starts + ends):
        raise ValueError("this only works in the plane")
    for row in (starts, ends):
        for (a, b), (c, d) in zip(row, row[1:]):
            if not (c >= a and d <= b):
                raise ValueError("give the starts, and also the ends, in order from the upper left to the lower right")
    if len(set(starts)) < len(starts) or len(set(ends)) < len(ends):
        return 0
    return _determinant([[count_paths(b, start=a, allowed=allowed) for b in ends] for a in starts])


def _determinant(rows):
    """The determinant of whole numbers, by Bareiss's way, which needs no fractions."""
    rows, n, sign, before = [list(r) for r in rows], len(rows), 1, 1
    for k in range(n - 1):
        if not rows[k][k]:
            other = next((i for i in range(k + 1, n) if rows[i][k]), None)
            if other is None:
                return 0
            rows[k], rows[other], sign = rows[other], rows[k], -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                rows[i][j] = (rows[i][j] * rows[k][k] - rows[i][k] * rows[k][j]) // before
        before = rows[k][k]
    return sign * rows[-1][-1]


# ---------------------------------------------------------------------------
# Famous numbers
# ---------------------------------------------------------------------------

def _count(n, what="n"):
    n = _whole_number(n, what)
    if n < 0:
        raise ValueError(f"{what} can't be negative")
    return n


def ballot_number(a, b):
    """In how many orders can votes be counted so that the winner is always ahead?

    Parameters
    ----------
    a : int
        The votes for the winner.
    b : int
        The votes for the other one.

    Returns
    -------
    int
        The number of orders in which a is ahead of b from the first vote on: (a - b)/(a + b) of all orders.

    Raises
    ------
    ValueError
        If a or b is negative.

    See Also
    --------
    catalan : ballot_number(n + 1, n).
    count_paths : Paths with any condition.

    Examples
    --------
    >>> ballot_number(5, 3)
    14
    >>> [ballot_number(n + 1, n) for n in range(7)]
    [1, 1, 2, 5, 14, 42, 132]
    """
    a, b = _count(a, "a"), _count(b, "b")
    if a <= b:
        return int(a == b == 0)
    return _binomial(a + b, b) * (a - b) // (a + b)


def narayana(n, k):
    """The Narayana number N(n, k): mountains with n strokes up and n down that have k peaks.

    Parameters
    ----------
    n : int
        The number of strokes up.
    k : int
        The number of peaks.

    Returns
    -------
    int
        The number of mountains. It is also the number of trees with n edges and k leaves, where the order of the branches counts.

    Raises
    ------
    ValueError
        If n is negative.

    See Also
    --------
    catalan : Their sum over all k.
    lattice_paths : The mountains themselves.

    Examples
    --------
    >>> [narayana(5, k) for k in range(1, 6)]
    [1, 10, 20, 10, 1]
    """
    n, k = _count(n), _whole_number(k, "k")
    if n == 0 or not 1 <= k <= n:
        return int(n == k == 0)
    return _binomial(n, k) * _binomial(n, k - 1) // n


def motzkin(n):
    """The Motzkin number M(n): ways to join some of n points on a circle by lines that don't meet.

    Parameters
    ----------
    n : int
        The number of points.

    Returns
    -------
    int
        The number of ways. They are also the paths with n steps up, down or straight ahead that end where they began and never go below.

    Raises
    ------
    ValueError
        If n is negative.

    See Also
    --------
    catalan : Without steps straight ahead.
    schroeder : Where a step straight ahead has the length 2.

    Examples
    --------
    >>> [motzkin(n) for n in range(10)]
    [1, 1, 2, 4, 9, 21, 51, 127, 323, 835]
    """
    n = _count(n)
    a, b = 1, 1
    for k in range(2, n + 1):
        a, b = b, ((2 * k + 1) * b + (3 * k - 3) * a) // (k + 2)
    return b


def schroeder(n, small=False):
    """The Schröder number S(n): paths from (0, 0) to (n, n) with steps right, up and diagonal that never go above the diagonal.

    Parameters
    ----------
    n : int
        The size of the grid.
    small : bool, optional
        True for the small Schröder numbers, which are half as large for n > 0. They count the ways to put brackets around n + 1 things.

    Returns
    -------
    int
        The number of paths.

    Raises
    ------
    ValueError
        If n is negative.

    See Also
    --------
    delannoy : Without the condition about the diagonal.
    catalan : Without diagonal steps.

    Examples
    --------
    >>> [schroeder(n) for n in range(8)]
    [1, 2, 6, 22, 90, 394, 1806, 8558]
    >>> [schroeder(n, small=True) for n in range(8)]
    [1, 1, 3, 11, 45, 197, 903, 4279]
    """
    n = _count(n)
    a, b = 1, 1                                             # the small ones
    for k in range(2, n + 1):
        a, b = b, ((6 * k - 3) * b - (k - 2) * a) // (k + 1)
    return b if small or n == 0 else 2 * b


def delannoy(m, n):
    """The Delannoy number D(m, n): how many ways a chess king can go from a corner to a point if it never goes back.

    Parameters
    ----------
    m, n : int
        How far it is to the right and up.

    Returns
    -------
    int
        The number of paths with steps right, up and diagonal.

    Raises
    ------
    ValueError
        If m or n is negative.

    See Also
    --------
    schroeder : Those that don't go above the diagonal.
    count_paths : Paths with any steps.

    Examples
    --------
    >>> [delannoy(n, n) for n in range(7)]
    [1, 3, 13, 63, 321, 1683, 8989]
    """
    m, n = _count(m, "m"), _count(n)
    return sum(_binomial(m, k) * _binomial(n, k) * 2 ** k for k in range(min(m, n) + 1))
