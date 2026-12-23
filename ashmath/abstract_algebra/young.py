"""Partitions, Young diagrams, and the characters of symmetric groups."""

from ..core.precision import _whole_number
from ..number_theory.combinatorics import factorial

__all__ = ["partitions", "standard_tableaux", "specht_dimension", "symmetric_character",
           "robinson_schensted"]


def _shape(p, what):
    p = tuple(_whole_number(k, what) for k in p)
    if any(k < 1 for k in p) or list(p) != sorted(p, reverse=True):
        raise ValueError(f"{what} needs a partition: positive whole numbers, biggest first")
    return p


def partitions(n):
    """All the ways to write n as a sum, biggest parts first. They number the
    classes and the irreducible representations of S_n. (partition(n) counts
    them.)

        partitions(4)      # [(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]
    """
    n = _whole_number(n, "partitions")
    if n < 0:
        return []

    def parts(n, most):
        if not n:
            yield ()
        for k in range(min(n, most), 0, -1):
            for rest in parts(n - k, k):
                yield (k,) + rest
    return list(parts(n, n))


def specht_dimension(shape):
    """The dimension of the irreducible representation of S_n for this partition of
    n: how many standard tableaux it has (the hook length formula)."""
    shape = _shape(shape, "specht_dimension")
    hooks = 1
    for i, k in enumerate(shape):
        for j in range(k):
            hooks *= k - j + sum(1 for m in shape[i + 1:] if m > j)
    return factorial(sum(shape)) // hooks


def standard_tableaux(shape):
    """All the standard Young tableaux of a shape, as lists of rows: 1, ..., n put
    in the boxes so that they increase along rows and down columns."""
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
    """The value of the irreducible character of S_n for the partition shape, at the
    permutations with these cycle lengths (the Murnaghan-Nakayama rule).

        symmetric_character((2, 1), (3,))      # -1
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
    """The two standard tableaux (P, Q) of the same shape that belong to a
    permutation, given as a Permutation or as the list of where 1, 2, ... go.
    Every pair of such tableaux belongs to exactly one permutation."""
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
