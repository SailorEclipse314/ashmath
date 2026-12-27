"""Representations of symmetric groups, and what Young diagrams say about products of representations of GL(n)."""

from ..abstract_algebra.named_groups import symmetric_group
from ..abstract_algebra.polynomial_rings import PolynomialRing
from ..abstract_algebra.rings import QQ, ZZ
from ..abstract_algebra.young import standard_tableaux
from ..core.precision import _whole_number
from ..number_theory.combinatorics import factorial
from ..number_theory.partition_theory import _shape
from .representations import GroupRepresentation

__all__ = ["specht_representation", "littlewood_richardson", "kostka_number", "schur_polynomial"]


def specht_representation(shape, group=None):
    """The irreducible representation of a symmetric group that belongs to a partition.

    Parameters
    ----------
    shape : tuple of int
        A partition of n, like (3, 1).
    group : PermutationGroup, optional
        The symmetric group, if you have it already. Representations of the same group can be added and multiplied.

    Returns
    -------
    GroupRepresentation
        The representation, with fractions as entries (Young's seminormal form). Its basis belongs to the `standard_tableaux`, in the same order.

    Raises
    ------
    ValueError
        If shape isn't a partition, or the group is a different one.

    See Also
    --------
    specht_dimension, symmetric_character : Only the dimension, and only the traces.
    irreducible_representations : For any finite group.

    Notes
    -----
    (n) gives the trivial one, and (1, 1, ..., 1) the sign of a permutation. The matrix of the swap of k and k + 1 looks at the diagonals where they are in a
    tableau.

    Examples
    --------
    >>> V = specht_representation((2, 1))
    >>> V(Permutation((1, 2))), V(Permutation((2, 3)))
    ([[1, 0], [0, -1]], [[-1/2, 3/4], [1, 1/2]])
    >>> W = specht_representation((3, 2, 1))
    >>> W.dimension, W.is_irreducible()
    (16, True)
    """
    shape = _shape(shape, "specht_representation")
    n = sum(shape)
    if group is None:
        group = symmetric_group(n)
    if any(max(g.moved_points(), default=1) > n for g in group.generators) or group.order() != factorial(n):
        raise ValueError(f"this needs a group of permutations of 1, ..., {n}")
    tableaux = standard_tableaux(shape)
    size = len(tableaux)
    number = {str(t): i for i, t in enumerate(tableaux)}
    swaps = []
    for k in range(1, n):                                    # the images of the unit vectors: {place: number}
        columns = []
        for j, t in enumerate(tableaux):
            place = {x: (r, c) for r, row in enumerate(t) for c, x in enumerate(row)}
            (a, b), (c, d) = place[k], place[k + 1]
            gap = (d - c) - (b - a)
            image = {j: QQ._divide(1, gap)}
            other = number.get(str([[k + 1 if x == k else k if x == k + 1 else x for x in row] for row in t]))
            if other is not None:                            # from the tableau with k further up to the other one: 1, and back 1 - 1/gap^2
                image[other] = 1 if a < c else QQ._sub(1, QQ._divide(1, gap * gap))
            columns.append(image)
        swaps.append(columns)
    out = []
    for g in group.generators:
        word, images = [], list(g.images())[:n]
        images += list(range(len(images) + 1, n + 1))
        while True:                                          # sort the images, with swaps of neighbors
            k = next((i for i in range(n - 1) if images[i] > images[i + 1]), None)
            if k is None:
                break
            images[k], images[k + 1] = images[k + 1], images[k]
            word.append(k)
        columns = [{j: 1} for j in range(size)]
        for k in word:                                       # g = ... s_2 s_1 for the word s_1, s_2, ..., so the first one acts first
            new = []
            for v in columns:
                total = {}
                for j, c in v.items():
                    for i, x in swaps[k][j].items():
                        total[i] = QQ._add(total.get(i, 0), QQ._mul(c, x))
                new.append(total)
            columns = new
        out.append(tuple(tuple(v.get(i, 0) for v in columns) for i in range(size)))
    return GroupRepresentation._make(group, QQ, size, out)


def _strips(shape, k, rows=None):
    """All (larger shape, new boxes in each row) with k more boxes, no two of them in the same column."""
    rows = len(shape) + 1 if rows is None else min(rows, len(shape) + 1)
    shape = list(shape) + [0] * (rows - len(shape))

    def fill(i, left):
        if i == rows:
            if not left:
                yield ()
            return
        most = left if i == 0 else min(left, shape[i - 1] - shape[i])
        for m in range(most, -1, -1):
            for rest in fill(i + 1, left - m):
                yield (m,) + rest
    for added in fill(0, k):
        yield tuple(a + b for a, b in zip(shape, added) if a + b), added


def littlewood_richardson(first, second):
    """The product of two irreducible representations of GL(n), as Young diagrams.

    Parameters
    ----------
    first, second : tuple of int
        Two partitions.

    Returns
    -------
    dict
        {partition: how often it is in the product}. For GL(n) and SU(n), leave out the partitions with more than n rows. In SU(n), columns with n boxes can be taken away.

    Raises
    ------
    ValueError
        If they aren't partitions.

    See Also
    --------
    schur_polynomial : These multiply in the same way.
    RootSystem.tensor_product : For other groups.

    Notes
    -----
    The same numbers say what is in the representation of S_(m+n) that two representations of S_m and S_n induce. It fills the second diagram's rows into the
    first one, by the Littlewood-Richardson rule.

    Examples
    --------
    Two particles with 8 states each, as for the quarks of SU(3): 27 + 10 + 10* + 8 + 8 + 1.

    >>> found = littlewood_richardson((2, 1), (2, 1))
    >>> {shape: k for shape, k in found.items() if len(shape) <= 3}
    {(4, 2): 1, (4, 1, 1): 1, (3, 3): 1, (3, 2, 1): 2, (2, 2, 2): 1}
    """
    first, second = _shape(first, "littlewood_richardson"), _shape(second, "littlewood_richardson")
    if sum(second) > sum(first):
        first, second = second, first
    states = {(first, None): 1}
    for k in second:
        new = {}
        for (shape, before), count in states.items():
            for bigger, added in _strips(shape, k):
                if before is not None:                       # reading from the top right, never more of this number than of the one before
                    mine = theirs = 0
                    fits = True
                    for i, m in enumerate(added):
                        mine += m
                        if mine > theirs:
                            fits = False
                            break
                        theirs += before[i] if i < len(before) else 0
                    if not fits:
                        continue
                key = bigger, added
                new[key] = new.get(key, 0) + count
        states = new
    out = {}
    for (shape, _), count in states.items():
        out[shape] = out.get(shape, 0) + count
    return dict(sorted(out.items(), reverse=True))


def kostka_number(shape, weight):
    """How many semistandard tableaux of a shape have given numbers in them.

    Parameters
    ----------
    shape : tuple of int
        A partition.
    weight : tuple of int
        How often 1, 2, 3, ... are in the tableau. The order doesn't change the result.

    Returns
    -------
    int
        The number of ways to fill the diagram such that rows don't go down and columns go up. It is also the dimension of the space with this weight in a
        representation of GL(n).

    Raises
    ------
    ValueError
        If shape isn't a partition, or a weight is negative.

    See Also
    --------
    standard_tableaux : The case where each number is there once.
    schur_polynomial : All weights together.

    Examples
    --------
    >>> kostka_number((3, 2), (2, 2, 1))
    2
    >>> kostka_number((3, 2), (1, 1, 1, 1, 1)) == specht_dimension((3, 2))
    True
    """
    shape = _shape(shape, "kostka_number")
    weight = [_whole_number(k, "kostka_number") for k in weight]
    if any(k < 0 for k in weight):
        raise ValueError("a number can't be there less than 0 times")
    states = {(): 1}
    for k in weight:
        new = {}
        for small, count in states.items():
            for bigger, _ in _strips(small, k, len(shape)):
                if all(a <= b for a, b in zip(bigger, shape)):
                    new[bigger] = new.get(bigger, 0) + count
        states = new
    return states.get(shape, 0)


def schur_polynomial(shape, n):
    """A Schur polynomial: the character of an irreducible representation of GL(n).

    Parameters
    ----------
    shape : tuple of int
        A partition.
    n : int
        How many variables x1, ..., xn.

    Returns
    -------
    RingElement
        The polynomial, with whole coefficients. It is 0 if the partition has more than n parts.

    Raises
    ------
    ValueError
        If shape isn't a partition, or n is below 1.

    See Also
    --------
    littlewood_richardson : Their products.
    kostka_number : Their coefficients.

    Notes
    -----
    For a matrix with the eigenvalues x1, ..., xn it is the trace in that representation, so with 1 everywhere it is the dimension.

    Examples
    --------
    >>> s = schur_polynomial((2, 1), 3)
    >>> s
    x1**2*x2 + x1*x2**2 + x1**2*x3 + 2*x1*x2*x3 + x2**2*x3 + x1*x3**2 + x2*x3**2
    >>> s(1, 1, 1)
    8
    """
    shape, n = _shape(shape, "schur_polynomial"), _whole_number(n, "schur_polynomial")
    if n < 1:
        raise ValueError("this needs at least one variable")
    P = PolynomialRing(ZZ, *[f"x{i + 1}" for i in range(n)])
    states = {(): {(): 1}}                                   # {shape so far: {powers: count}}
    for _ in range(n):
        new = {}
        for small, terms in states.items():
            for k in range(sum(shape) - sum(small) + 1):
                for bigger, _ in _strips(small, k, len(shape)):
                    if all(a <= b for a, b in zip(bigger, shape)):
                        into = new.setdefault(bigger, {})
                        for m, c in terms.items():
                            into[m + (k,)] = into.get(m + (k,), 0) + c
        states = new
    found = states.get(shape, {})
    if n > 1:
        return P(found)
    return P([0] * sum(shape) + [1]) if found else P(0)
