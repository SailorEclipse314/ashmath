"""Homology groups, from the boundary matrices of a shape."""

from collections import namedtuple

from ..abstract_algebra.integer_matrices import smith_normal_form
from ..core.integers import _gcd

__all__ = ["HomologyGroup"]


class HomologyGroup(namedtuple("HomologyGroup", "rank torsion")):
    """The group ZZ**rank x C_n1 x C_n2 x ..., where torsion is [n1, n2, ...] and each
    of these divides the next. It equals the pair (rank, torsion)."""

    __slots__ = ()

    def __repr__(self):
        free = ["ZZ" if self.rank == 1 else f"ZZ**{self.rank}"] if self.rank else []
        return " x ".join(free + [f"C{n}" for n in self.torsion]) or "0"

    __str__ = __repr__


def _divided(numbers):
    """The same product of cyclic groups, with each order dividing the next."""
    numbers = list(numbers)
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            a, b = numbers[i], numbers[j]
            g = _gcd(a, b)
            numbers[i], numbers[j] = g, a * b // g
    return [n for n in numbers if n > 1]


def _invariants(columns):
    """(rank, torsion) of a matrix of whole numbers, whose columns are given as
    {row: entry}. The columns are used up."""
    rows = {}                                    # the columns that have something in this row
    for c, column in enumerate(columns):
        for r in column:
            rows.setdefault(r, set()).add(c)
    rank = 0
    waiting = sorted(range(len(columns)), key=lambda c: len(columns[c]), reverse=True)
    while waiting:
        c = waiting.pop()
        column = columns[c]
        # an entry of 1 or -1 clears its row, and then its column is done with
        r = min((r for r, x in column.items() if x in (1, -1)), key=lambda r: len(rows[r]), default=None)
        if r is None:
            continue
        rank += 1
        for s in column:
            rows[s].discard(c)
        for d in rows.pop(r):
            other = columns[d]
            times = other[r] * column[r]
            for s, x in column.items():
                y = other.get(s, 0) - times * x
                if y:
                    if s not in other:
                        rows[s].add(d)
                    other[s] = y
                elif s in other:
                    del other[s]
                    if s != r:
                        rows[s].discard(d)
            waiting.append(d)
        columns[c] = {}
    left = [column for column in columns if column]
    if not left:
        return rank, []
    used = sorted({r for column in left for r in column})
    D = smith_normal_form([[column.get(r, 0) for r in used] for column in left])
    diagonal = [int(D[i, i]) for i in range(min(D.shape))]
    return rank + sum(1 for d in diagonal if d), [d for d in diagonal if d > 1]


def _with_modulus(group, below, n):
    """Homology with coefficients modulo n, from the group and the one a dimension
    below it (the universal coefficient theorem)."""
    parts = [n] * group.rank + [_gcd(t, n) for t in group.torsion + below.torsion]
    return HomologyGroup(0, _divided(parts))
