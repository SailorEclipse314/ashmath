"""Picks the theorems that are most likely to help with a goal, because a search with hundreds of them gets lost."""

from ..core.float_functions import log2
from ..logic.first_order import _QUANTIFIERS
from .kernel import basic

# ---------------------------------------------------------------------------
# A theorem helps if it is about the same signs as the goal, above all about the
# rare ones: = is everywhere, but "prime" is in few theorems. So each sign
# weighs more the rarer it is, and a theorem gets the share of its weight that
# is in signs that matter. The best one is taken first. Its own signs matter a
# bit from then on, so that what it needs itself can come next.
# ---------------------------------------------------------------------------

_LATER = 0.6            # how much less the signs matter that only come in with another theorem
_MEANS = 1.5            # a definition of a sign that matters is worth more


def signs_of(tree):
    """The signs in a formula with how often they are there: names of relations, functions and constants."""
    found = {}

    def add(sign):
        found[sign] = found.get(sign, 0) + 1

    def of_term(t, bound):
        if t[0] == "name":
            if t[1] not in bound:
                add(t[1])
        else:
            add((t[1], len(t) - 2))
            for part in t[2:]:
                of_term(part, bound)

    def of(tree, bound):
        op = tree[0]
        if op in _QUANTIFIERS:
            of(tree[3], bound | {tree[1]})
        elif op in ("=", "rel"):
            add("=" if op == "=" else (tree[1], len(tree) - 2, "rel"))
            for t in tree[1 if op == "=" else 2:]:
                of_term(t, bound)
        elif op not in ("true", "false"):
            for part in tree[1:]:
                of(part, bound)
    of(basic(tree), frozenset())
    return found


def _meaning(tree):
    """The sign that a definition such as "forall x: f(x) = ..." gives a meaning to, or None."""
    tree = basic(tree)
    while tree[0] == "forall":
        tree = tree[3]
    head = tree[1] if tree[0] in ("<->", "=") else None
    if head is None:
        return None
    if head[0] == "rel":
        return head[1], len(head) - 2, "rel"
    return (head[1], len(head) - 2) if head[0] == "call" else head[1] if head[0] == "name" else None


def in_order(goal, theorems):
    """The theorems with the most useful ones first. Each has a _tree and a kind."""
    signs = [set(signs_of(t._tree)) for t in theorems]
    count = {}
    for some in signs:
        for sign in some:
            count[sign] = count.get(sign, 0) + 1
    weight = {sign: 1 + 2 / log2(1 + k) for sign, k in count.items()}
    total = [sum(weight[sign] for sign in some) for some in signs]
    means = [_meaning(t._tree) if t.kind == "definition" else None for t in theorems]
    matter = {sign: 1.0 for sign in signs_of(goal)}
    # The same theorem can gain only through signs that are new, so just those are added up.
    score = [sum(weight[sign] * matter.get(sign, 0) for sign in some) for some in signs]
    where = {}
    for k, some in enumerate(signs):
        for sign in some:
            where.setdefault(sign, []).append(k)
    left, found = set(range(len(theorems))), []
    while left:
        def value(k):
            own = score[k] / total[k] if total[k] else 1.0
            return own * (1 + (_MEANS - 1) * matter.get(means[k], 0)) if means[k] is not None else own
        best = max(left, key=lambda k: (value(k), -k))
        left.remove(best)
        found.append(theorems[best])
        much = min(1.0, value(best)) * _LATER
        for sign in signs[best]:
            more = much - matter.get(sign, 0)
            if more > 0:
                matter[sign] = much
                for k in where[sign]:
                    score[k] += more * weight[sign]
    return found
