"""Finds where a theorem fits: which things its variables must be so that it says something about a goal."""

from ..logic.first_order import _put, _QUANTIFIERS
from ..logic.reading import _joined
from ..proof_system.kernel import basic, FALSE

__all__ = []

# The variables of a theorem get names with a "?" in front, which no text can have. So they can't be mixed up with other names.


def opened(tree):
    """The ways to read "for all x: a -> (b -> c)": yields (names of the variables, what is needed first, what follows)."""
    tree, names, needed = basic(tree), {}, []
    while True:
        yield dict(names), list(needed), tree
        if tree[0] == "forall":
            x = tree[1]
            while x in names:
                x += "_"
            names[x] = "?" + x
            tree = _put(tree[3], {tree[1]: ("name", "?" + x)})
        elif tree[0] == "->":
            needed += tree[1][1:] if tree[1][0] == "and" else [tree[1]]
            tree = tree[2]
        elif tree[0] == "not":
            needed.append(tree[1])
            tree = FALSE
        else:
            break
    if tree[0] == "<->":
        yield dict(names), needed + [tree[1]], tree[2]
        yield dict(names), needed + [tree[2]], tree[1]
    if tree[0] == "and":
        for part in tree[1:]:
            yield dict(names), list(needed), part


def fits(pattern, tree, values, bound=()):
    """Can the variables of the pattern be chosen so that it is this formula? Adds them to values. bound has the pairs of bound variables
    around this place. If the answer is no, values can have wrong things in it."""
    tree = basic(tree) if tree[0] in ("rel", "xor", *_QUANTIFIERS) else tree
    op = pattern[0]
    if op != tree[0] or len(pattern) != len(tree):
        return False
    if op in ("forall", "exists"):
        return fits(pattern[3], tree[3], values, bound + ((pattern[1], tree[1]),))
    if op == "rel":
        return pattern[1] == tree[1] and all(term_fits(s, t, values, bound) for s, t in zip(pattern[2:], tree[2:]))
    if op == "=":
        return all(term_fits(s, t, values, bound) for s, t in zip(pattern[1:], tree[1:]))
    return all(fits(s, t, values, bound) for s, t in zip(pattern[1:], tree[1:]))


def term_fits(pattern, t, values, bound=()):
    if pattern[0] == "name":
        x = pattern[1]
        for a, b in reversed(bound):
            if a == x:
                return t == ("name", b)
            if t == ("name", b):
                return False
        if x[0] != "?":
            return t == pattern
        if x not in values:
            if _names(t) & {b for _, b in bound}:
                return False
            values[x] = t
        return values[x] == t
    return t[0] == "call" and t[1] == pattern[1] and len(t) == len(pattern) and \
        all(term_fits(s, u, values, bound) for s, u in zip(pattern[2:], t[2:]))


def _names(t):
    return {t[1]} if t[0] == "name" else set().union(*map(_names, t[2:]))


def left_open(*trees):
    """The names of the variables that weren't chosen yet, without the "?"."""
    found = set()

    def go(tree):
        if isinstance(tree, tuple):
            if tree[0] == "name" and tree[1][0] == "?":
                found.add(tree[1][1:])
            for part in tree[1:]:
                go(part)
    for tree in trees:
        go(tree)
    return sorted(found)


def first_fit(pattern, tree, given):
    """The values for the first place in a formula where the pattern fits, from outside to inside, or None."""
    about_terms = pattern[0] in ("name", "call")

    def in_term(t):
        values = dict(given)
        if term_fits(pattern, t, values):
            return values
        return first(map(in_term, t[2:])) if t[0] == "call" else None

    def go(tree):
        op = tree[0]
        if not about_terms:
            values = dict(given)
            if fits(pattern, tree, values):
                return values
        if op in ("true", "false"):
            return None
        if op in ("=", "rel"):
            return first(map(in_term, tree[1 if op == "=" else 2:])) if about_terms else None
        if op in _QUANTIFIERS:
            inside = in_term(tree[2]) if about_terms and tree[2] else None
            return inside if inside is not None else go(tree[3])
        return first(map(go, tree[1:]))

    def first(some):
        return next((values for values in some if values is not None), None)
    return go(tree)


def replaced(tree, old, new):
    """The formula with new in all places of old. Both are terms, or both are formulas."""
    about_terms = old[0] in ("name", "call")

    def in_term(t):
        if t == old:
            return new
        return ("call", t[1], *map(in_term, t[2:])) if t and t[0] == "call" else t

    def go(tree):
        op = tree[0]
        if not about_terms and (tree == old or basic(tree) == old):
            return new
        if op in ("true", "false"):
            return tree
        if op == "=":
            return (op, *map(in_term, tree[1:])) if about_terms else tree
        if op == "rel":
            return (op, tree[1], *map(in_term, tree[2:])) if about_terms else tree
        if op in _QUANTIFIERS:
            return op, tree[1], in_term(tree[2]) if about_terms else tree[2], go(tree[3])
        parts = list(map(go, tree[1:]))
        return _joined(op, parts) if op in ("and", "or", "xor") else (op, *parts)
    return go(tree)
