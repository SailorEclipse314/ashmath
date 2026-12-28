"""Short vectors in lattices, by the LLL algorithm of Lenstra, Lenstra and Lovász."""

from ..core.matrix import Matrix
from ..core.precision import _whole_number

__all__ = ["lattice_reduction"]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _reduced_rows(rows, top=99, bottom=100):
    """The LLL-reduced basis of independent rows, and the numbers d (see below). All in whole numbers (Cohen, algorithm 2.6.7).

    d[i] is the determinant of the dot products of the first i rows, and l[i][j] = d[j + 1]*mu[i][j] with the usual numbers mu of Gram and
    Schmidt. The squared length of the i-th orthogonal vector is d[i + 1]/d[i]."""
    b, n = [list(r) for r in rows], len(rows)
    d, l = [1] + [0] * n, [[0] * n for _ in range(n)]
    known = 0                                               # up to which row d and l are worked out

    def work_out(k):
        for j in range(k + 1):
            u = _dot(b[k], b[j])
            for i in range(j):
                u = (d[i + 1] * u - l[k][i] * l[j][i]) // d[i]
            if j < k:
                l[k][j] = u
            else:
                if not u:
                    raise ValueError("the rows must be independent")
                d[k + 1] = u

    def shorten(k, j):
        if 2 * abs(l[k][j]) > d[j + 1]:
            q = (2 * l[k][j] + d[j + 1]) // (2 * d[j + 1])
            b[k] = [x - q * y for x, y in zip(b[k], b[j])]
            l[k][j] -= q * d[j + 1]
            for i in range(j):
                l[k][i] -= q * l[j][i]

    work_out(0)
    k = 1
    while k < n:
        if k > known:
            known = k
            work_out(k)
        shorten(k, k - 1)
        m = l[k][k - 1]
        if bottom * (d[k + 1] * d[k - 1] + m * m) < top * d[k] * d[k]:
            b[k], b[k - 1] = b[k - 1], b[k]
            l[k][:k - 1], l[k - 1][:k - 1] = l[k - 1][:k - 1], l[k][:k - 1]
            new = (d[k - 1] * d[k + 1] + m * m) // d[k]
            for i in range(k + 1, known + 1):
                t = l[i][k]
                l[i][k] = (d[k + 1] * l[i][k - 1] - m * t) // d[k]
                l[i][k - 1] = (new * t + m * l[i][k]) // d[k + 1]
            d[k] = new
            k = max(1, k - 1)
        else:
            for j in range(k - 2, -1, -1):
                shorten(k, j)
            k += 1
    return b, d


def lattice_reduction(rows):
    """Short vectors with whole numbers that have the same combinations as the given ones (the LLL algorithm).

    Parameters
    ----------
    rows : Matrix or list
        The vectors, as rows of whole numbers. None of them may be a combination of the others.

    Returns
    -------
    Matrix
        Rows that generate the same lattice: all sums of whole multiples of the given rows. They are short and nearly at right angles. The first one is at most
        ``1.17**(n - 1)`` times as long as the shortest vector of the lattice, where n is the number of rows, and usually much closer.

    Raises
    ------
    ValueError
        If the entries aren't whole numbers, or if a row is a combination of the others.

    See Also
    --------
    hermite_normal_form : Another basis of the same lattice, with many zeros.
    integer_relation : What it is often used for.

    Examples
    --------
    >>> lattice_reduction([[1, 1, 1], [-1, 0, 2], [3, 5, 6]])
    Matrix([[ 0, 1, 0],
            [ 1, 0, 1],
            [-1, 0, 2]])

    Two whole numbers whose squares add up to the prime 1009, from a root of -1:

    >>> r = next(x for x in range(1009) if (x*x + 1) % 1009 == 0)
    >>> lattice_reduction([[1009, 0], [r, 1]])[0]
    Vector(-28, 15)
    """
    rows = rows.entries if isinstance(rows, Matrix) else rows
    rows = [[_whole_number(x, "lattice_reduction") for x in r] for r in rows]
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("a matrix needs rows of the same length")
    return Matrix(_reduced_rows(rows)[0])
