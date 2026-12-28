"""Counting up to symmetry: colorings, necklaces and graphs, where two are the same if a symmetry turns one into the other."""

from itertools import product

from ..abstract_algebra.permutation_groups import PermutationGroup
from ..abstract_algebra.polynomial_rings import PolynomialRing
from ..abstract_algebra.rings import QQ, ZZ
from ..core.integers import _gcd
from ..core.precision import _whole_number
from ..number_theory.arithmetic_functions import divisors, mobius, totient
from ..number_theory.combinatorics import factorial
from ..number_theory.partition_theory import partitions

__all__ = ["cycle_index_polynomial", "pattern_inventory", "colorings_up_to_symmetry", "count_necklaces", "necklaces", "count_graphs"]

_MOST_COLORINGS = 5_000_000


def _group(G):
    if not isinstance(G, PermutationGroup):
        raise TypeError("this needs a group of permutations, like dihedral_group(6)")
    return G


def _at_least(n, least, what):
    n = _whole_number(n, what)
    if n < least:
        raise ValueError(f"{what} must be {least} or more")
    return n


def cycle_index_polynomial(group, n=None):
    """The cycle index of a group of permutations, which knows how to count everything up to its symmetry.

    Parameters
    ----------
    group : PermutationGroup
        The group.
    n : int, optional
        How many points it moves, if there are more than it knows of because the last ones stay where they are.

    Returns
    -------
    RingElement
        The average over the group of s1**(cycles of length 1) * s2**(cycles of length 2) * ..., a polynomial with fractions.

    Raises
    ------
    TypeError
        If it isn't a group of permutations.

    See Also
    --------
    pattern_inventory : Puts sums of powers of colors in place of s1, s2, ...
    PermutationGroup.cycle_index : The same as a dictionary, without the average.
    PermutationGroup.count_colorings : All s1, s2, ... are the number of colors.

    Examples
    --------
    The four turns of a square:

    >>> cycle_index_polynomial(cyclic_group(4))
    1/4*s1**4 + 1/4*s2**2 + 1/2*s4
    """
    G = _group(group)
    index = G.cycle_index(n)
    lengths = sorted({length for kind in index for length in kind})
    R = PolynomialRing(QQ, *[f"s{k}" for k in lengths])
    place = dict(zip(lengths, R.variables))
    total = R(0)
    for kind, count in index.items():
        term = R(1)
        for length in kind:
            term = term * place[length]
        total = total + term * QQ(count, G.order())
    return total


def pattern_inventory(group, colors, n=None):
    """How often each color is used in the colorings that are different up to symmetry (Pólya's theorem).

    Parameters
    ----------
    group : PermutationGroup
        The symmetries, as permutations of the places.
    colors : list of str
        A name for each color, which becomes a variable.
    n : int, optional
        The number of places, if there are more than the group moves.

    Returns
    -------
    RingElement
        A polynomial. The number in front of ``r**2*b**3`` says how many colorings have 2 red places and 3 blue ones.

    Raises
    ------
    TypeError
        If it isn't a group of permutations.
    ValueError
        If there are no colors, or two have the same name.

    See Also
    --------
    colorings_up_to_symmetry : The colorings themselves.
    PermutationGroup.count_colorings : Only how many there are.
    cycle_index_polynomial : What it is made from.

    Examples
    --------
    Necklaces of 6 beads that may be turned and turned over:

    >>> pattern_inventory(dihedral_group(6), ["r", "b"])
    r**6 + r**5*b + 3*r**4*b**2 + 3*r**3*b**3 + 3*r**2*b**4 + r*b**5 + b**6
    """
    G, colors = _group(group), [str(c) for c in colors]
    if not colors or len(set(colors)) < len(colors):
        raise ValueError("give at least one color, and each one a name of its own")
    R = PolynomialRing(QQ, *colors)
    sums, total = {}, R(0)
    for kind, count in G.cycle_index(n).items():
        term = R(count)
        for length in kind:
            if length not in sums:
                sums[length] = sum((x ** length for x in R.variables), R(0))
            term = term * sums[length]
        total = total + term
    return PolynomialRing(ZZ, *colors)(total * QQ(1, G.order()))


def colorings_up_to_symmetry(group, colors, n=None):
    """One coloring for each kind that is different up to symmetry.

    Parameters
    ----------
    group : PermutationGroup
        The symmetries, as permutations of the places 1, ..., n.
    colors : list
        The colors, for example ``"rb"`` or ``[0, 1, 2]``.
    n : int, optional
        The number of places, if there are more than the group moves.

    Returns
    -------
    list of tuple
        The colors of the places 1, 2, ..., n. Of all colorings that are the same, it is the first one in the order of the colors.

    Raises
    ------
    TypeError
        If it isn't a group of permutations.
    ValueError
        If there are more than 5 million colorings to go through.

    See Also
    --------
    PermutationGroup.count_colorings : How many there are, also for large numbers.
    pattern_inventory : How many there are with each color how often.
    necklaces : Quicker for beads around a circle.

    Examples
    --------
    >>> colorings_up_to_symmetry(cyclic_group(4), "rb")
    [('r', 'r', 'r', 'r'), ('r', 'r', 'r', 'b'), ('r', 'r', 'b', 'b'), ('r', 'b', 'r', 'b'), ('r', 'b', 'b', 'b'), ('b', 'b', 'b', 'b')]
    """
    G, colors = _group(group), list(colors)
    n = G.degree if n is None else _at_least(n, G.degree, "the number of places")
    if len(colors) ** n > _MOST_COLORINGS:
        raise ValueError(f"there are {len(colors)}**{n} colorings, too many to go through. count_colorings counts them")
    moves = [[x - 1 for x in g.images(n)] for g in G.generators]
    seen, out = set(), []
    for c in product(range(len(colors)), repeat=n):
        if c in seen:
            seen.remove(c)                                  # it won't come again
            continue
        out.append(tuple(colors[i] for i in c))
        same, pending = {c}, [c]
        while pending:
            d = pending.pop()
            for move in moves:
                e = tuple([d[i] for i in move])
                if e not in same:
                    same.add(e)
                    pending.append(e)
        same.remove(c)
        seen |= same
    return out


def count_necklaces(n, colors, flips=False, primitive=False):
    """How many different necklaces of n beads there are.

    Parameters
    ----------
    n : int
        The number of beads, at least 1.
    colors : int
        The number of colors.
    flips : bool, optional
        True if a necklace can also be turned over (a bracelet).
    primitive : bool, optional
        True to count only those that have no symmetry when you turn them. These are also called Lyndon words.

    Returns
    -------
    int
        The number of necklaces.

    Raises
    ------
    ValueError
        If n is less than 1 or colors less than 0, or with both flips and primitive.

    See Also
    --------
    necklaces : The necklaces themselves.
    PermutationGroup.count_colorings : For all other symmetries.

    Notes
    -----
    For a prime power q, the primitive necklaces with n beads and q colors are as many as the monic polynomials of degree n over GF(q) that can't be factored.

    Examples
    --------
    >>> count_necklaces(6, 2), count_necklaces(6, 2, flips=True), count_necklaces(6, 2, primitive=True)
    (14, 13, 9)
    >>> count_necklaces(100, 3)
    5153775207320113310364618476636089662632208888
    """
    n, k = _at_least(n, 1, "the number of beads"), _at_least(colors, 0, "the number of colors")
    if flips and primitive:
        raise ValueError("choose flips or primitive, not both")
    turns = [int(d) for d in divisors(n)]
    if primitive:
        return sum(int(mobius(d)) * k ** (n // d) for d in turns) // n
    total = sum(int(totient(d)) * k ** (n // d) for d in turns)
    if not flips:
        return total // n
    mirrored = n * k ** ((n + 1) // 2) if n % 2 else n // 2 * (k ** (n // 2) + k ** (n // 2 + 1))
    return (total + mirrored) // (2 * n)


def necklaces(n, colors, flips=False, primitive=False):
    """All different necklaces of n beads.

    Parameters
    ----------
    n : int
        The number of beads, at least 1.
    colors : list or int
        The colors, or how many there are, which are then called 0, 1, 2, ...
    flips : bool, optional
        True if a necklace can also be turned over (a bracelet).
    primitive : bool, optional
        True for only those that have no symmetry when you turn them.

    Returns
    -------
    list of tuple
        Each necklace once, cut open where it comes first in the order of the colors.

    Raises
    ------
    ValueError
        If n is less than 1, or with both flips and primitive.

    See Also
    --------
    count_necklaces : Only how many there are.
    de_bruijn_sequence : The primitive necklaces of all lengths that divide n, one after the other.

    Notes
    -----
    It goes from each necklace straight to the next (Fredricksen, Kessler and Maiorana), so it doesn't go through all colorings.

    Examples
    --------
    >>> necklaces(4, "ab")
    [('a', 'a', 'a', 'a'), ('a', 'a', 'a', 'b'), ('a', 'a', 'b', 'b'), ('a', 'b', 'a', 'b'), ('a', 'b', 'b', 'b'), ('b', 'b', 'b', 'b')]
    >>> ["".join(w) for w in necklaces(5, "ab", primitive=True)]
    ['aaaab', 'aaabb', 'aabab', 'aabbb', 'ababb', 'abbbb']
    """
    n = _at_least(n, 1, "the number of beads")
    colors = list(range(_at_least(colors, 0, "the number of colors"))) if not isinstance(colors, (str, list, tuple, range)) else list(colors)
    if flips and primitive:
        raise ValueError("choose flips or primitive, not both")
    last, out = len(colors) - 1, []
    if last < 0:
        return out
    word, period = [0] * n, 1
    while True:
        if n % period == 0 and (not primitive or period == n):
            if not flips or _first_of_flips(word):
                out.append(tuple(colors[i] for i in word))
        i = n - 1
        while i >= 0 and word[i] == last:
            i -= 1
        if i < 0:
            return out
        word[i] += 1
        period = i + 1
        for j in range(period, n):
            word[j] = word[j - period]


def _first_of_flips(word):
    """Does no turn of the mirrored necklace come before this word?"""
    back = word[::-1]
    return all(word <= back[i:] + back[:i] for i in range(len(word)))


def count_graphs(n, edges=None, directed=False, loops=False):
    """How many different graphs with n vertices there are, if the vertices have no names.

    Parameters
    ----------
    n : int
        The number of vertices.
    edges : int, optional
        Only count those with this many edges.
    directed : bool, optional
        True if each edge has a direction. Then there can be one in both directions.
    loops : bool, optional
        True if an edge can go from a vertex to itself.

    Returns
    -------
    int
        The number of graphs up to isomorphism.

    Raises
    ------
    ValueError
        If n is negative.

    See Also
    --------
    Graph.is_isomorphic : Are two graphs the same up to names?
    PermutationGroup.count_colorings : Colorings up to symmetry, which this is one of: each pair of vertices has an edge or not.

    Notes
    -----
    It uses Pólya's theorem for the permutations of the vertices, and goes through the partitions of n, not through graphs.

    Examples
    --------
    >>> [count_graphs(n) for n in range(8)]
    [1, 1, 2, 4, 11, 34, 156, 1044]
    >>> [count_graphs(4, edges=k) for k in range(7)]
    [1, 1, 2, 3, 2, 1, 1]
    >>> count_graphs(4, directed=True)
    218
    """
    n = _at_least(n, 0, "the number of vertices")
    if edges is not None:
        edges = _whole_number(edges, "the number of edges")
        if edges < 0:
            return 0
    total, every = 0, int(factorial(n))
    for kind in partitions(n):
        kind = [int(a) for a in kind]
        size, counts = 1, {}                                # how many permutations commute with this one
        for a in kind:
            counts[a] = counts.get(a, 0) + 1
            size *= a * counts[a]
        cycles = {}                                         # {length: how many cycles of pairs have it}
        for i, a in enumerate(kind):
            inside = {a: a - 1} if directed else {a: (a - 1) // 2}
            if not directed and a % 2 == 0:
                inside[a // 2] = inside.get(a // 2, 0) + 1
            if loops:
                inside[a] = inside.get(a, 0) + 1
            for b in kind[:i]:
                g = _gcd(a, b)
                inside[a * b // g] = inside.get(a * b // g, 0) + (2 * g if directed else g)
            for length, count in inside.items():
                cycles[length] = cycles.get(length, 0) + count
        ways = 2 ** sum(cycles.values()) if edges is None else _with_edges(cycles, edges)
        total += every // size * ways
    return total // every


def _with_edges(cycles, edges):
    """The coefficient of x**edges in the product of (1 + x**length)**count."""
    row = [1] + [0] * edges
    for length, count in cycles.items():
        for _ in range(count):
            for k in range(edges, length - 1, -1):
                row[k] += row[k - length]
    return row[edges]
