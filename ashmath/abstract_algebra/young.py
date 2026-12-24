"""Young tableaux, and the characters of symmetric groups."""

from ..number_theory.combinatorics import factorial
from ..number_theory.partition_theory import _shape

__all__ = ["standard_tableaux", "specht_dimension", "symmetric_character",
           "robinson_schensted"]


def specht_dimension(shape):
    """The dimension of an irreducible representation of S_n.

    Parameters
    ----------
    shape : tuple of int
        The partition of n that it belongs to.

    Returns
    -------
    int
        The dimension. It is also how many standard tableaux there are.

    Raises
    ------
    ValueError
        If shape isn't a partition.

    See Also
    --------
    hook_lengths : It is n! divided by all of these.
    symmetric_character : The character.

    Examples
    --------
    >>> specht_dimension((3, 2))
    5
    >>> factorial(5) // (4 * 3 * 1 * 2 * 1)
    5
    """
    shape = _shape(shape, "specht_dimension")
    hooks = 1
    for i, k in enumerate(shape):
        for j in range(k):
            hooks *= k - j + sum(1 for m in shape[i + 1:] if m > j)
    return factorial(sum(shape)) // hooks


def standard_tableaux(shape):
    """All standard Young tableaux of a shape.

    Parameters
    ----------
    shape : tuple of int
        A partition of n, like (2, 1).

    Returns
    -------
    list
        The tableaux, each a list of rows. They have 1, ..., n in the boxes, and go up along
        rows and down columns.

    Raises
    ------
    ValueError
        If shape isn't a partition, or there are too many to list.

    See Also
    --------
    specht_dimension : Only how many there are.
    robinson_schensted : Pairs of tableaux.

    Examples
    --------
    >>> standard_tableaux((2, 1))
    [[[1, 2], [3]], [[1, 3], [2]]]
    """
    shape = _shape(shape, "standard_tableaux")
    if specht_dimension(shape) > 100000:
        raise ValueError(f"there are {specht_dimension(shape)}, too many to list")

    def fill(shape, n):
        if not n:
            yield [[] for _ in range(len(shape))]
            return
        for i, k in enumerate(shape):                 # n is at the end of a row
            if k and (i == len(shape) - 1 or shape[i + 1] < k):
                for t in fill(shape[:i] + (k - 1,) + shape[i + 1:], n - 1):
                    t[i].append(n)
                    yield t
    return sorted(fill(shape, sum(shape)))


def symmetric_character(shape, cycle_type):
    """A value in the character table of the symmetric group S_n.

    Parameters
    ----------
    shape : tuple of int
        The partition of n that the character belongs to.
    cycle_type : tuple of int
        The lengths of the cycles of the permutation, with those of length 1. They add up to n
        too.

    Returns
    -------
    int
        The value.

    Raises
    ------
    ValueError
        If they aren't partitions of the same number.

    See Also
    --------
    CharacterTable : The whole table.

    Notes
    -----
    It uses the Murnaghan-Nakayama rule, so it works for large n too.

    Examples
    --------
    >>> symmetric_character((2, 1), (3,))
    -1
    >>> symmetric_character((2, 1), (1, 1, 1))
    2
    """
    shape = _shape(shape, "symmetric_character")
    kind = _shape(sorted(cycle_type, reverse=True), "symmetric_character")
    if sum(shape) != sum(kind):
        raise ValueError("both must be partitions of the same number")
    known = {}
    n = len(shape)

    # The set of the numbers shape[i] + n - 1 - i: taking away a strip of k boxes
    # makes one of them smaller by k, and its height is how many it jumps over.
    def value(beads, k):
        if k == len(kind):
            return 1
        if (beads, k) not in known:
            total = 0
            for b in beads:
                c = b - kind[k]
                if c >= 0 and c not in beads:
                    over = sum(1 for x in beads if c < x < b)
                    total += (-1) ** over * value(beads - {b} | {c}, k + 1)
            known[beads, k] = total
        return known[beads, k]
    return value(frozenset(k + n - 1 - i for i, k in enumerate(shape)), 0)


def robinson_schensted(permutation):
    """The two tableaux that belong to a permutation.

    Parameters
    ----------
    permutation : Permutation or list of int
        The permutation, or where 1, 2, 3, ... go.

    Returns
    -------
    (P, Q)
        Two standard tableaux of the same shape, as lists of rows.

    Raises
    ------
    ValueError
        If it isn't a permutation of 1, ..., n.

    See Also
    --------
    standard_tableaux : All tableaux of a shape.

    Notes
    -----
    Every pair of such tableaux belongs to exactly one permutation. The first row is as long as the
    longest part of the list that goes up.

    Examples
    --------
    >>> robinson_schensted([2, 3, 1])
    ([[1, 3], [2]], [[1, 2], [3]])
    """
    images = permutation.images() if hasattr(permutation, "images") else list(permutation)
    if sorted(images) != list(range(1, len(images) + 1)):
        raise ValueError("this needs a permutation of 1, ..., n")
    P, Q = [], []
    for time, x in enumerate(images, 1):
        for row, times in zip(P, Q):
            i = next((i for i, y in enumerate(row) if y > x), None)
            if i is None:
                row.append(x)
                times.append(time)
                break
            row[i], x = x, row[i]                     # it goes to the next row
        else:
            P.append([x])
            Q.append([time])
    return P, Q
