"""Counting: inclusion and exclusion, onto functions, permutations with forbidden places, and equations in whole numbers."""

from itertools import combinations

from ..core.precision import _whole_number
from ..number_theory.combinatorics import binomial, factorial

__all__ = ["inclusion_exclusion", "surjections", "rook_numbers", "restricted_permutations", "compositions",
           "count_solutions", "integer_solutions"]


def _natural(n, what):
    n = _whole_number(n, what)
    if n < 0:
        raise ValueError(f"{what} must be 0 or more")
    return n


def inclusion_exclusion(sets, count=None, exactly=None, at_least=None, total=None):
    """How many things are in at least one of several sets, or in exactly k of them, from the sizes of their overlaps.

    Parameters
    ----------
    sets : list of sets, or function
        The sets, or a function that takes a tuple of numbers such as (0, 2) and gives the size of what sets 0 and 2 have in common.
    count : int, optional
        For a function, how many sets there are.
    exactly : int, optional
        Count what is in exactly so many of the sets.
    at_least : int, optional
        Count what is in so many of them or more. 1 if you leave out both.
    total : int, optional
        How many things there are at all. It's needed for exactly=0: what is in none of the sets.

    Returns
    -------
    int
        The number of things. If the function gives other numbers, such as chances, so is the answer.

    Raises
    ------
    ValueError
        If the options don't fit together.

    See Also
    --------
    restricted_permutations : Permutations without certain places.
    surjections : Functions that miss nothing.

    Notes
    -----
    With S(j) for the sum of the sizes of all overlaps of j sets, exactly k is the sum of ``(-1)**(j - k)*binomial(j, k)*S(j)`` over j
    from k on. The function is called once for each of the ``2**count`` choices of sets, so up to about 20 sets are fine.

    Examples
    --------
    >>> inclusion_exclusion([{1, 2, 3}, {3, 4}, {4, 5, 1}])
    5
    >>> inclusion_exclusion([{1, 2, 3}, {3, 4}, {4, 5, 1}], exactly=2)
    3

    The numbers up to 1000 that 2, 3 or 5 divides, and those that none of them divides:

    >>> p = [2, 3, 5]
    >>> def both(some):
    ...     product = 1
    ...     for i in some:
    ...         product *= p[i]
    ...     return 1000 // product
    >>> inclusion_exclusion(both, 3), inclusion_exclusion(both, 3, exactly=0, total=1000)
    (734, 266)

    The same works for chances. Two dice of which at least one shows a six:

    >>> inclusion_exclusion(lambda some: QQ("1/6")**len(some), 2)
    11/36
    """
    if exactly is not None and at_least is not None:
        raise ValueError("give exactly or at_least, not both")
    if callable(sets):
        if count is None:
            raise ValueError("say how many sets there are, with count")
        size, n = sets, _natural(count, "count")
    else:
        found = [set(s) for s in sets]
        if count is not None and count != len(found):
            raise ValueError("count is for a function. A list of sets has its own")
        n = len(found)

        def size(some):
            return len(set.intersection(*[found[i] for i in some]))
    k = _natural(1 if exactly is None and at_least is None else at_least if exactly is None else exactly, "the number of sets")
    if k == 0 and total is None:
        raise ValueError("say how many things there are at all, with total")
    if k == 0 and exactly is None:
        return total
    answer = total if k == 0 else 0
    for j in range(max(k, 1), n + 1):
        factor = binomial(j, k) if exactly is not None else binomial(j - 1, k - 1)
        for some in combinations(range(n), j):
            v = size(some) * factor
            answer = answer + v if (j - k) % 2 == 0 else answer - v
    return answer


def surjections(n, k):
    """How many functions from n things to k things miss none of the k.

    Parameters
    ----------
    n, k : int
        The numbers of things, 0 or more.

    Returns
    -------
    int
        The number of such functions.

    Raises
    ------
    ValueError
        If one is negative.

    See Also
    --------
    stirling2 : The same without an order of the k groups.
    inclusion_exclusion : How it is worked out.

    Notes
    -----
    Leave out the functions that miss something: ``k**n - k*(k - 1)**n + binomial(k, 2)*(k - 2)**n - ...``

    Examples
    --------
    Five children share three kinds of ice cream, and each kind must be eaten:

    >>> surjections(5, 3)
    150
    """
    n, k = _natural(n, "n"), _natural(k, "k")
    if k > n:
        return 0
    return sum((-1)**j * binomial(k, j) * (k - j)**n for j in range(k + 1))


def _squares(squares):
    found = set()
    for square in squares:
        row, column = square
        found.add((row, column))
    return found


def rook_numbers(squares):
    """In how many ways 0, 1, 2, ... rooks fit on some squares so that none attacks another.

    Parameters
    ----------
    squares : list of pairs
        The squares as (row, column).

    Returns
    -------
    list of int
        The number of ways for 0 rooks, 1 rook and so on, up to the most that fit.

    See Also
    --------
    restricted_permutations : Uses them.

    Notes
    -----
    It goes through the rows one by one and keeps the columns that are taken, so what counts is the shorter side of the board.

    Examples
    --------
    >>> rook_numbers([(row, column) for row in range(8) for column in range(8)])[8] == factorial(8)
    True
    >>> rook_numbers([(0, 0), (0, 1), (1, 1)])
    [1, 3, 1]
    """
    squares = _squares(squares)
    if len({c for _, c in squares}) > len({r for r, _ in squares}):
        squares = {(c, r) for r, c in squares}
    rows, names = {}, {}
    for r, c in squares:
        rows.setdefault(r, []).append(1 << names.setdefault(c, len(names)))
    # a column that no later row has can be forgotten
    order = sorted(rows, key=lambda r: sorted(rows[r]))
    ways = {(0, 0): 1}                                 # (columns taken, rooks): ways
    for i, r in enumerate(order):
        later = 0
        for other in order[i + 1:]:
            for bit in rows[other]:
                later |= bit
        new = {}
        for (taken, count), number in ways.items():
            new[taken & later, count] = new.get((taken & later, count), 0) + number
            for bit in rows[r]:
                if not taken & bit:
                    key = (taken | bit) & later, count + 1
                    new[key] = new.get(key, 0) + number
        ways = new
    out = [0] * (max(count for _, count in ways) + 1)
    for (_, count), number in ways.items():
        out[count] += number
    return out


def restricted_permutations(n, forbidden):
    """How many ways there are to put n things in n places if some places are forbidden for some things.

    Parameters
    ----------
    n : int
        How many things.
    forbidden : list of pairs
        (i, j) if thing i may not come to place j, both from 0 to n - 1.

    Returns
    -------
    int
        The number of permutations without any of these.

    Raises
    ------
    ValueError
        If a pair is outside of 0 to n - 1.

    See Also
    --------
    derangements : Nothing may stay in its place.
    rook_numbers : How many ways there are to break the rules, from which inclusion and exclusion gives this.

    Examples
    --------
    >>> restricted_permutations(5, [(i, i) for i in range(5)]) == derangements(5)
    True

    The problem of the married couples: around a table with women on every other chair, in how many ways can their 6 husbands sit in
    between, if none sits next to his wife?

    >>> restricted_permutations(6, [(i, i) for i in range(6)] + [(i, (i + 1) % 6) for i in range(6)])
    80
    """
    n, forbidden = _natural(n, "n"), _squares(forbidden)
    if any(not (0 <= i < n and 0 <= j < n) for i, j in forbidden):
        raise ValueError("the pairs must be from 0 to n - 1")
    return sum((-1)**k * v * factorial(n - k) for k, v in enumerate(rook_numbers(forbidden) if forbidden else [1]))


def compositions(n, parts=None, smallest=1):
    """All ways to write n as a sum where the order counts.

    Parameters
    ----------
    n : int
        The number, 0 or more.
    parts : int, optional
        Only those with so many parts.
    smallest : int, optional
        The smallest part. 0 is allowed if you give parts.

    Returns
    -------
    list of tuples
        The compositions in alphabetical order.

    Raises
    ------
    ValueError
        If there would be no end of them.

    See Also
    --------
    partitions : The order doesn't count.
    count_solutions : Only the number, with other limits.

    Examples
    --------
    >>> compositions(4)
    [(1, 1, 1, 1), (1, 1, 2), (1, 2, 1), (1, 3), (2, 1, 1), (2, 2), (3, 1), (4,)]
    >>> compositions(3, parts=2, smallest=0)
    [(0, 3), (1, 2), (2, 1), (3, 0)]
    """
    n, smallest = _natural(n, "n"), _natural(smallest, "smallest")
    if parts is not None:
        parts = _natural(parts, "parts")
    elif not smallest:
        raise ValueError("with parts of 0 there is no end of them. Say how many parts")
    out = []

    def go(left, some):
        if parts is not None and len(some) == parts or parts is None and not left:
            if not left:
                out.append(tuple(some))
            return
        need = 0 if parts is None else (parts - len(some) - 1) * smallest
        for k in range(smallest, left - need + 1):
            go(left - k, some + [k])
    go(n, [])
    return out


def _equation(total, weights, limits):
    total = _whole_number(total, "total")
    weights = [_whole_number(w, "a weight") for w in weights]
    if any(w < 1 for w in weights):
        raise ValueError("the weights must be 1 or more")
    limits = [(0, None)] * len(weights) if limits is None else list(limits)
    if len(limits) != len(weights):
        raise ValueError("give one pair of limits for each weight")
    out = []
    for low, high in limits:
        low, high = _whole_number(low, "a limit"), None if high is None else _whole_number(high, "a limit")
        out.append((low, high))
    return total, weights, out


def count_solutions(total, weights, limits=None):
    """How many whole numbers x, y, ... from 0 up fit ``a*x + b*y + ... = total``.

    Parameters
    ----------
    total : int
        The right side.
    weights : list of int
        The numbers a, b and so on, 1 or more.
    limits : list of pairs, optional
        (lowest, highest) for each unknown, with None for no highest one. (0, None) if you leave it out.

    Returns
    -------
    int
        The number of solutions.

    Raises
    ------
    ValueError
        If a weight is below 1, or the limits don't fit.

    See Also
    --------
    integer_solutions : The solutions themselves.
    coefficient_formula : A formula for every total.

    Notes
    -----
    It is the coefficient of ``x**total`` in the product of 1/(1 - ``x**a``), one for each unknown.

    Examples
    --------
    In how many ways can you pay a dollar with coins?

    >>> count_solutions(100, [1, 5, 10, 25, 50])
    292

    In how many ways can three dice show 10?

    >>> count_solutions(10, [1, 1, 1], limits=[(1, 6)]*3)
    27
    """
    total, weights, limits = _equation(total, weights, limits)
    total -= sum(w * low for w, (low, _) in zip(weights, limits))
    if total < 0:
        return 0
    ways = [1] + [0] * total
    for w, (low, high) in zip(weights, limits):
        for k in range(w, total + 1):
            ways[k] += ways[k - w]
        if high is not None:
            if high < low:
                return 0
            step = w * (high - low + 1)
            for k in range(total, step - 1, -1):
                ways[k] -= ways[k - step]
    return ways[total]


def integer_solutions(total, weights, limits=None):
    """All whole numbers x, y, ... from 0 up with ``a*x + b*y + ... = total``.

    Parameters
    ----------
    total : int
        The right side.
    weights : list of int
        The numbers a, b and so on, 1 or more.
    limits : list of pairs, optional
        (lowest, highest) for each unknown, with None for no highest one.

    Returns
    -------
    list of tuples
        The solutions in alphabetical order.

    Raises
    ------
    ValueError
        If a weight is below 1, or the limits don't fit.

    See Also
    --------
    count_solutions : Only how many, which is much quicker.
    solve_conditions : Finds one solution of many conditions.

    Examples
    --------
    >>> integer_solutions(11, [2, 3])
    [(1, 3), (4, 1)]
    """
    total, weights, limits = _equation(total, weights, limits)
    out = []
    lowest = [0]                                       # the least that the unknowns from i on need
    for w, (low, _) in zip(reversed(weights), reversed(limits)):
        lowest.append(lowest[-1] + w * low)
    lowest.reverse()

    def go(i, left, some):
        if i == len(weights):
            if not left:
                out.append(tuple(some))
            return
        low, high = limits[i]
        most = (left - lowest[i + 1]) // weights[i]
        if i == len(weights) - 1:
            if left % weights[i]:
                return
            low = max(low, most)
        for k in range(low, (most if high is None else min(most, high)) + 1):
            go(i + 1, left - k * weights[i], some + [k])
    go(0, total, [])
    return out
