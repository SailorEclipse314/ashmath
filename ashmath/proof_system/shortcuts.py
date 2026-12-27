"""Longer steps of logic, each made of the rules in kernel.py."""

from ..logic.first_order import _put
from .kernel import basic, derive, FALSE

# Nothing here has to be trusted: a mistake gives a ValueError and not a wrong theorem.


def assume(tree):
    return derive("assumption", data=(tree,))


def opposite(tree):
    return tree[1] if tree[0] == "not" else ("not", tree)


def clash(p, q):
    """false, from a formula and its opposite in any order."""
    if basic(p.says)[0] == "not":
        try:
            return derive("contradiction", p, q)
        except ValueError:                            # p is "not a", but q is "not not a"
            pass
    return derive("contradiction", q, p)


def refute(p, tree):
    """not tree, from a way to get false that can use tree. For "not a" it gives a."""
    if tree[0] == "not":
        return derive("the opposite is impossible", p, data=(tree[1],))
    return derive("impossible", p, data=(tree,))


def anything(p, tree):
    return derive("anything follows from false", p, data=(tree,))


def twice(p):
    """a, from not not a."""
    a = basic(p.says)[1][1]
    return derive("the opposite is impossible", derive("contradiction", p, assume(("not", a))), data=(a,))


def not_twice(p):
    """not not a, from a."""
    no = ("not", p.says)
    return derive("impossible", derive("contradiction", assume(no), p), data=(no,))


# ----- what a joined formula says about its parts, given the others -----

def neither(p, k):
    """not a_k, from not (a_1 or a_2 or ...)."""
    whole = basic(p.says)[1]
    part = whole[k + 1]
    return derive("impossible", derive("contradiction", p, derive("at least one", assume(part), data=(k, whole))), data=(part,))


def last_one(p, k, others):
    """a_k, from (a_1 or a_2 or ...) and {j: not a_j} for all others. With k None, it gives false."""
    tree = basic(p.says)
    says = FALSE if k is None else tree[k + 1]
    cases = [assume(part) if j == k else anything(derive("contradiction", others[j], assume(part)), says)
             for j, part in enumerate(tree[1:])]
    return derive("cases", p, *cases)


def not_all(p, k, others):
    """not a_k, from not (a_1 and a_2 and ...) and {j: a_j} for all others."""
    whole = basic(p.says)[1]
    part = whole[k + 1]
    all_of = derive("both", *(assume(part) if j == k else others[j] for j in range(len(whole) - 1)))
    return derive("impossible", derive("contradiction", p, all_of), data=(part,))


def not_and(tree, k, no):
    """not (a_1 and a_2 and ...), from not a_k."""
    return derive("impossible", derive("contradiction", no, derive("one of both", assume(tree), data=(k,))), data=(tree,))


def not_or(tree, nos):
    """not (a_1 or a_2 or ...), from not a_1, not a_2, ..."""
    return derive("impossible", last_one(assume(tree), None, dict(enumerate(nos))), data=(tree,))


def backwards(p, no):
    """not a, from a -> b and not b."""
    a = basic(p.says)[1]
    return derive("impossible", derive("contradiction", no, derive("so", p, assume(a))), data=(a,))


def implied(tree, no=None, yes=None):
    """a -> b, from not a or from b."""
    if yes is None:
        yes = anything(derive("contradiction", no, assume(tree[1])), tree[2])
    return derive("suppose", yes, data=(tree[1],))


def not_implied(tree, yes, no):
    """not (a -> b), from a and not b."""
    return derive("impossible", derive("contradiction", no, derive("so", assume(tree), yes)), data=(tree,))


def broken(p):
    """a and not b, from not (a -> b)."""
    whole = basic(p.says)[1]
    a, b = whole[1:]
    no = assume(("not", a))
    first = derive("the opposite is impossible", derive("contradiction", p, implied(whole, no=no)), data=(a,))
    second = derive("impossible", derive("contradiction", p, implied(whole, yes=assume(b))), data=(b,))
    return first, second


def across(p, k, yes=None, no=None):
    """The other side of a <-> b, or its opposite, from side k or its opposite."""
    if yes is not None:
        return derive("so", derive("one way", p, data=(k,)), yes)
    return backwards(derive("one way", p, data=(1 - k,)), no)


def both_ways(tree, yes=None, no=None):
    """a <-> b, from a pair of both or a pair of both opposites."""
    a, b = tree[1:]
    if yes:
        return derive("both ways", implied(("->", a, b), yes=yes[1]), implied(("->", b, a), yes=yes[0]))
    return derive("both ways", implied(("->", a, b), no=no[0]), implied(("->", b, a), no=no[1]))


def not_both_ways(tree, k, yes, no):
    """not (a <-> b), from side k and the opposite of the other."""
    return derive("impossible", derive("contradiction", no, across(assume(tree), k, yes=yes)), data=(tree,))


def not_across(p, k, yes=None, no=None):
    """From not (a <-> b) and side k, the opposite of the other. From the opposite of side k, the other."""
    whole = basic(p.says)[1]
    other = whole[2 - k]
    if yes is not None:
        pair = (yes, assume(other)) if k == 0 else (assume(other), yes)
        return derive("impossible", derive("contradiction", p, both_ways(whole, yes=pair)), data=(other,))
    not_other = assume(("not", other))
    pair = (no, not_other) if k == 0 else (not_other, no)
    return derive("the opposite is impossible", derive("contradiction", p, both_ways(whole, no=pair)), data=(other,))


# ----- for all and there exists -----

def none_is(p, term):
    """not a(t), from not (exists x: a(x))."""
    whole = basic(p.says)[1]
    this = _put(whole[3], {whole[1]: term})
    return derive("impossible", derive("contradiction", p, derive("there is one", assume(this), data=(term, whole))), data=(this,))


# ----- equality -----

_HOLE = "□"             # no name in a formula can be this


def turned(p):
    """t = s, from s = t."""
    _, s, _ = p.says
    return derive("put equal for equal", p, derive("equal to itself", data=(s,)), data=(_HOLE, ("=", ("name", _HOLE), s)))


def chained(p, q):
    """a = c, from a = b and b = c."""
    return derive("put equal for equal", q, p, data=(_HOLE, ("=", p.says[1], ("name", _HOLE))))


def swapped(p, equals):
    """A relation or equality with other terms in it, from [None or a sequent s = t for each term]."""
    for k, equal in enumerate(equals):
        if equal is not None:
            tree, no = (p.says[1], True) if p.says[0] == "not" else (p.says, False)
            at = k + (1 if tree[0] == "=" else 2)
            hole = tree[:at] + (("name", _HOLE),) + tree[at + 1:]
            p = derive("put equal for equal", equal, p, data=(_HOLE, ("not", hole) if no else hole))
    return p


def same_call(term, equals):
    """f(a, b) = f(c, d), from [None or a = c, None or b = d]."""
    p = derive("equal to itself", data=(term,))
    for k, equal in enumerate(equals):
        if equal is not None:
            right = p.says[2]
            hole = right[:k + 2] + (("name", _HOLE),) + right[k + 3:]
            p = derive("put equal for equal", equal, p, data=(_HOLE, ("=", term, hole)))
    return p
