"""Groups from generators and relations, by the Todd-Coxeter method."""

from itertools import groupby

from .permutation_groups import PermutationGroup
from .permutations import Permutation

try:
    from .. import _native
    _native.coset_table
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["presented_group", "coset_table"]


class Word:
    """A product of generators and their inverses. Generator number k is
    written 2k and its inverse 2k + 1."""

    __slots__ = ("letters", "names")

    def __init__(self, letters, names):
        out = []
        for a in letters:
            if out and out[-1] == a ^ 1:
                out.pop()
            else:
                out.append(a)
        self.letters, self.names = tuple(out), names

    def __mul__(self, other):
        if not isinstance(other, Word):
            return NotImplemented
        return Word(self.letters + other.letters, self.names)

    def inverse(self):
        return Word([a ^ 1 for a in reversed(self.letters)], self.names)

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int):
            return NotImplemented
        w = self if n >= 0 else self.inverse()
        return Word(w.letters * abs(n), self.names)

    def __eq__(self, other):
        return isinstance(other, Word) and self.letters == other.letters

    def __hash__(self):
        return hash(self.letters)

    def __repr__(self):
        out = []
        for a, run in groupby(self.letters):
            power = len(list(run)) * (-1 if a % 2 else 1)
            out.append(self.names[a // 2] + (f"**{power}" if power != 1 else ""))
        return "*".join(out) or "1"


def _read(relations, subgroup):
    """(names of the generators, relations, generators of the subgroup), the
    last two as lists of letters."""
    code = getattr(relations, "__code__", None)
    if code is None:
        raise TypeError("give a function of the generators, like "
                        "lambda a, b: [a**4, b**2, (a*b)**2]")
    names = code.co_varnames[:code.co_argcount]
    letters = [Word([2 * k], names) for k in range(len(names))]

    def words(f, what):
        out = f(*letters)
        out = list(out) if isinstance(out, (list, tuple)) else [out]
        found = []
        for w in out:
            if isinstance(w, tuple) and len(w) == 2:          # (left side, right side)
                left, right = (Word((), names) if x == 1 else x for x in w)
                w = left * right.inverse()
            if not isinstance(w, Word):
                raise TypeError(f"{what} must be products of the generators, not {w!r}")
            found.append(list(w.letters))
        return found
    return names, words(relations, "the relations"), \
        words(subgroup, "the generators of the subgroup") if subgroup else []


def _enumerate(letters, relations, subgroup, most):
    """The table of cosets, as in coset_table but counted from 0, with a column
    for each letter. The Python version of cpp/groups.cpp."""
    table = [[None] * letters]
    parent = [0]
    alive = 1

    def top(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    def merge(a, b):
        """Cosets a and b turned out to be the same."""
        nonlocal alive
        pending = [(a, b)]
        while pending:
            a, b = pending.pop()
            a, b = top(a), top(b)
            if a == b:
                continue
            a, b = min(a, b), max(a, b)
            parent[b] = a
            alive -= 1
            for x in range(letters):
                c = table[b][x]
                if c is None:
                    continue
                table[b][x] = None
                if table[c][x ^ 1] == b:
                    table[c][x ^ 1] = None
                a2, c2 = top(a), top(c)
                if table[a2][x] is not None:
                    pending.append((table[a2][x], c2))
                elif table[c2][x ^ 1] is not None:
                    pending.append((table[c2][x ^ 1], a2))
                else:
                    table[a2][x] = c2
                    table[c2][x ^ 1] = a2

    def trace(c, word, fill):
        """Going along the word from c must end at c."""
        nonlocal alive
        i, j = 0, len(word) - 1
        f = b = c
        while True:
            while i <= j and table[f][word[i]] is not None:
                f = table[f][word[i]]
                i += 1
            if i > j:
                if f != b:
                    merge(f, b)
                return
            while j >= i and table[b][word[j] ^ 1] is not None:
                b = table[b][word[j] ^ 1]
                j -= 1
            if j < i:
                merge(f, b)
                return
            if i == j:                                        # one gap: it is known now
                table[f][word[i]] = b
                table[b][word[i] ^ 1] = f
                return
            if not fill:
                return
            define(f, word[i])

    def define(c, x):
        nonlocal alive
        if alive >= most or len(table) >= 8 * most:
            raise ValueError(f"this needs more than {most} cosets: the group may be "
                             f"infinite, or try a bigger most=")
        d = len(table)
        table.append([None] * letters)
        parent.append(d)
        alive += 1
        table[c][x] = d
        table[d][x ^ 1] = c

    for w in subgroup:
        trace(0, w, True)
    c = 0
    while c < len(table):
        if parent[c] == c:
            for w in relations:
                trace(c, w, True)
                if parent[c] != c:
                    break
            if parent[c] == c:
                for x in range(letters):
                    if table[c][x] is None:
                        define(c, x)
        c += 1
    # number the ones that are left in the order they are first met
    number, order = {0: 0}, [0]
    for c in order:
        for x in range(letters):
            d = table[c][x]
            if d not in number:
                number[d] = len(order)
                order.append(d)
    return [[number[table[c][x]] for c in order] for x in range(letters)]


def _table(names, relations, subgroup, most):
    find = _native.coset_table if _native else _enumerate
    return find(2 * len(names), [w for w in relations if w], subgroup, most)


def coset_table(relations, subgroup=None, most=1000000):
    """How generators move the cosets of a subgroup.

    Parameters
    ----------
    relations : function
        As for presented_group.
    subgroup : function, optional
        A function of the generators that returns elements of the subgroup H. Without it, the
        cosets are the elements of the group.
    most : int, optional
        When to give up, as a number of cosets.

    Returns
    -------
    dict
        For each generator, a list of where the cosets 1, 2, 3, ... go. H itself is number 1.

    Raises
    ------
    ValueError
        If it needs more than most cosets.
    TypeError
        If relations isn't a function of this kind.

    See Also
    --------
    presented_group : Makes the group.

    Examples
    --------
    >>> coset_table(lambda a, b: [a**3, b**2, (a*b)**2], lambda a, b: b)
    {'a': [2, 3, 1], 'b': [1, 3, 2]}
    """
    names, relations, subgroup = _read(relations, subgroup)
    columns = _table(names, relations, subgroup, most)
    return {name: [c + 1 for c in columns[2 * k]] for k, name in enumerate(names)}


def presented_group(relations, subgroup=None, most=1000000):
    """The group that some generators and relations give.

    Parameters
    ----------
    relations : function
        A function of the generators that returns a list. Each part is something that equals 1,
        or a pair of equal things.
    subgroup : function, optional
        A function of the generators that returns some elements of a subgroup. The points are
        then its cosets, which is quicker for a large group.
    most : int, optional
        When to give up, as a number of cosets.

    Returns
    -------
    PermutationGroup
        The group. Its points are its own elements, or the cosets of the subgroup. In that case
        you get the whole group unless part of the subgroup is normal.

    Raises
    ------
    ValueError
        If it needs more than most cosets. That always happens if the group is infinite.
    TypeError
        If relations isn't a function of this kind.

    See Also
    --------
    coset_table : The table behind it.
    FundamentalGroup : Groups that can be infinite.

    Notes
    -----
    It uses coset enumeration (Todd-Coxeter).

    Examples
    --------
    >>> G = presented_group(lambda a, b: [a**4, b**2, (a*b)**2])
    >>> G.order()
    8
    >>> G.describe()
    'D4'
    """
    return _presented(*_read(relations, subgroup), most)


def _presented(names, relations, subgroup, most):
    """presented_group, from lists of letters."""
    columns = _table(names, relations, subgroup, most)
    # x*g for a coset x is a move from the right. The inverse makes it one
    # from the left, as Permutations are multiplied.
    images = [Permutation._of(columns[2 * k + 1]) for k in range(len(names))]
    G = PermutationGroup(*images)
    G.named_generators = dict(zip(names, images))
    if not subgroup:
        G._cache["order"] = len(columns[0]) if columns else 1
    return G
