"""Finite sets: all their subsets, all ways to split them into groups, and products."""

from itertools import combinations, product

__all__ = ["subsets", "set_partitions", "cartesian_product"]


def _items(items):
    """The different things in it, in the order they come in."""
    return list(dict.fromkeys(items))


def _whole(n, what):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"{what} must be a whole number, not {type(n).__name__}")
    return n


def subsets(items, size=None):
    """All subsets of a set, one at a time, the small ones first.

    Parameters
    ----------
    items : iterable
        The set. A list or a string works too, and repeats don't count.
    size : int, optional
        Only the subsets with this many things in them.

    Returns
    -------
    iterator of set
        The subsets. A set of n things has 2**n of them.

    See Also
    --------
    set_partitions : All ways to split a set into groups.
    binomial : How many subsets of one size there are.

    Examples
    --------
    >>> list(subsets([1, 2, 3], 2))
    [{1, 2}, {1, 3}, {2, 3}]
    >>> list(subsets([1, 2]))
    [set(), {1}, {2}, {1, 2}]
    >>> sum(1 for s in subsets(range(10)))
    1024
    """
    items = _items(items)
    sizes = range(len(items) + 1) if size is None else [_whole(size, "size")]
    return (set(chosen) for k in sizes if k >= 0 for chosen in combinations(items, k))


def set_partitions(items, groups=None):
    """All ways to split a set into groups, one at a time.

    Everything is in just one group, no group is empty, and their order doesn't matter.

    Parameters
    ----------
    items : iterable
        The set. A list or a string works too, and repeats don't count.
    groups : int, optional
        Only the ways with this many groups.

    Returns
    -------
    iterator of list of set
        The ways to split it.

    See Also
    --------
    bell : How many there are.
    stirling2 : How many there are with some number of groups.
    partitions : The same for a whole number, such as 4 = 3 + 1.
    Relation.from_classes : The equivalence relation of such groups.

    Examples
    --------
    >>> for way in set_partitions([1, 2, 3]):
    ...     print(way)
    [{1, 2, 3}]
    [{1, 2}, {3}]
    [{1, 3}, {2}]
    [{1}, {2, 3}]
    [{1}, {2}, {3}]
    >>> sum(1 for way in set_partitions(range(6), 3)) == stirling2(6, 3)
    True
    """
    items = _items(items)
    if groups is not None:
        _whole(groups, "groups")
    return _split(items, groups)


def _split(items, groups):
    n = len(items)
    if groups is not None and not (0 < groups <= n or groups == n == 0):
        return
    # group[i] is the group of thing i. A new group is always the next number, so each way comes once.
    group, used = [0] * n, [0] * (n + 1)          # used[i]: how many groups the first i things have
    i = 0
    while True:
        while i < n:                              # the rest go into the first group that still works
            left = n - i - 1
            group[i] = 0 if i and (groups is None or used[i] + left >= groups) else used[i]
            used[i + 1] = max(used[i], group[i] + 1)
            i += 1
        way = [set() for _ in range(used[n])]
        for thing, g in zip(items, group):
            way[g].add(thing)
        yield way
        i = n - 1
        while i > 0 and (group[i] == used[i] or groups is not None and group[i] + 1 == used[i] == groups):
            i -= 1
        if i <= 0:
            return
        group[i] += 1
        used[i + 1] = max(used[i], group[i] + 1)
        i += 1


def cartesian_product(*sets):
    """All tuples with one thing from each set.

    Parameters
    ----------
    *sets : iterable
        The sets.

    Returns
    -------
    set of tuple
        The tuples. There are as many as the sizes of the sets multiplied.

    See Also
    --------
    Relation : Some of the pairs of two sets.

    Examples
    --------
    >>> sorted(cartesian_product([1, 2], "ab"))
    [(1, 'a'), (1, 'b'), (2, 'a'), (2, 'b')]
    """
    return set(product(*sets))
