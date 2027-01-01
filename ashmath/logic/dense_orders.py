"""Statements about an endless order without gaps, like that of the fractions or the real numbers."""

from .first_order import FirstOrderFormula
from .reading import _joined

__all__ = ["eliminate_quantifiers"]

_MOST_CASES = 5000


# ---------------------------------------------------------------------------
# A formula without "for all" and "there exists" is kept as a set of cases, one
# of which must hold. A case is a frozenset of ("<", s, t) and ("=", s, t),
# which must all hold. s and t are names, or ints for numbers.
#
# "There exists x with a < x, b < x and x < c" is the same as "a < c and b < c",
# because there is always something in between and never a last one.
# ---------------------------------------------------------------------------

def _key(t):
    return (0, t, "") if isinstance(t, int) else (1, 0, t)


def _case(facts):
    """The case in its shortest form, or None if it can't be so."""
    names = {t for _, *pair in facts for t in pair}
    first = {t: t for t in names}

    def find(t):
        while first[t] != t:
            t = first[t]
        return t
    for op, a, b in facts:
        if op == "=":
            a, b = sorted((find(a), find(b)), key=_key)
            if a != b and isinstance(b, int):
                return None                           # two different numbers
            first[b] = a
    things = sorted({find(t) for t in names}, key=_key)
    numbers = [t for t in things if isinstance(t, int)]
    above = {t: set() for t in things}
    for a, b in zip(numbers, numbers[1:]):
        above[a].add(b)
    for op, a, b in facts:
        if op == "<":
            above[find(a)].add(find(b))
    for k in things:                                  # everything that follows
        for a in things:
            if k in above[a]:
                above[a] |= above[k]
    if any(t in above[t] for t in things):
        return None
    result = {("=", find(t), t) for t in names if find(t) != t}
    for a in things:
        for b in above[a]:
            if not (isinstance(a, int) and isinstance(b, int)) and not any(b in above[c] for c in above[a]):
                result.add(("<", a, b))
    return frozenset(result)


def _cases(found):
    found = {case for case in found if case is not None}
    if len(found) > _MOST_CASES:
        raise ValueError(f"this formula needs more than {_MOST_CASES} cases")
    kept = []
    for case in sorted(found, key=len):               # a case that says more than another one isn't needed
        if not any(other <= case for other in kept):
            kept.append(case)
    return set(kept)


def _both(one, two):
    if len(one) * len(two) > 20 * _MOST_CASES:
        raise ValueError(f"this formula needs more than {_MOST_CASES} cases")
    return _cases({_case(a | b) for a in one for b in two})


def _opposite(cases):
    result = {frozenset()}
    for case in sorted(cases, key=len):
        turned = set()
        for op, a, b in case:
            turned |= {_case([("<", b, a)]), _case([("=", a, b)] if op == "<" else [("<", a, b)])}
        result = _both(result, _cases(turned))
    return result


def _without(case, x):
    """The same as "there exists x with this case"."""
    same = [b if a == x else a for op, a, b in case if op == "=" and x in (a, b)]
    if same:                                          # put one that is the same in its place
        facts = [(op, same[0] if a == x else a, same[0] if b == x else b) for op, a, b in case]
        return _case([f for f in facts if f[1] != f[2] or f[0] == "<"])
    lower = [a for op, a, b in case if op == "<" and b == x]
    upper = [b for op, a, b in case if op == "<" and a == x]
    return _case([f for f in case if x not in f[1:]] + [("<", a, b) for a in lower for b in upper])


def _solve(tree):
    op = tree[0]
    if op in ("true", "false"):
        return {frozenset()} if op == "true" else set()
    if op in ("=", "rel"):
        terms = tree[1 if op == "=" else 2:]
        if op == "rel" and tree[1] not in ("<", "<=", ">", ">=") or any(t[0] != "name" for t in terms):
            raise ValueError("only =, !=, <, <=, > and >= between variables and whole numbers work here")
        a, b = (int(t[1]) if t[1].isdigit() else t[1] for t in terms)
        sign = "=" if op == "=" else tree[1]
        if sign in (">", ">="):
            a, b, sign = b, a, {">": "<", ">=": "<="}[sign]
        return _cases({_case([(s, a, b)]) for s in sign})        # <= is < or =
    if op == "not":
        return _opposite(_solve(tree[1]))
    if op in ("forall", "exists", "exists!"):
        _, x, inside, body = tree
        if inside is not None:
            raise ValueError("\"in\" doesn't work here")
        if op == "exists!":                           # some x, and no other one
            other = "other than " + x                 # no name in a formula has spaces
            holds = _solve(body)
            again = {frozenset((s, *(other if t == x else t for t in pair)) for s, *pair in case) for case in holds}
            different = {frozenset([("<", x, other)]), frozenset([("<", other, x)])}
            two = _cases({_without(case, other) for case in _both({_case(c) for c in again}, different)})
            holds = _both(holds, _opposite(two))
            return _cases({_without(case, x) for case in holds})
        holds = _solve(body)
        if op == "forall":
            holds = _opposite(holds)
        holds = _cases({_without(case, x) for case in holds})
        return _opposite(holds) if op == "forall" else holds
    first, *rest = map(_solve, tree[1:])
    for other in rest:
        if op == "and":
            first = _both(first, other)
        elif op == "or":
            first = _cases(first | other)
        elif op == "->":
            first = _cases(_opposite(first) | other)
        else:
            same = _cases(_both(first, other) | _both(_opposite(first), _opposite(other)))
            first = same if op == "<->" else _opposite(same)
    return first


def _formula(cases):
    if not _opposite(cases):                          # they cover everything
        return ("true",)
    if not cases:
        return ("false",)
    # "a < b" in one case and "a = b" in another that is the same otherwise is "a <= b".
    left, parts = sorted(cases, key=lambda c: (len(c), sorted(map(repr, c)))), []
    gone, grown = set(), set()            # those that are part of another one now, and those that took one in
    for case in left:
        if case in gone:
            continue
        facts = set(case)
        for fact in sorted(case, key=repr):
            if fact[0] == "<":
                same = _case((case - {fact}) | {("=", *fact[1:])})
                if same in cases and same not in gone and same not in grown and same != case:
                    gone.add(same)
                    grown.add(case)
                    facts = (facts - {fact}) | {("<=", *fact[1:])}
                    break
        parts.append((case, facts))

    def term(t):
        return "name", str(t)

    def written(fact):
        op, a, b = fact
        if op == "=":
            a, b = (b, a) if isinstance(a, int) else (a, b)
            return "=", term(a), term(b)
        return "rel", op, term(a), term(b)
    shown = [[written(f) for f in sorted(facts, key=lambda f: (_key(f[1]), _key(f[2])))]
             for case, facts in parts if case not in gone]
    shown = [_joined("and", facts) if len(facts) > 1 else facts[0] for facts in shown]
    return _joined("or", shown) if len(shown) > 1 else shown[0]


def eliminate_quantifiers(formula, numbers=None):
    """An equivalent formula without "for all" and "there exists", for an endless order without gaps or for numbers.

    Such an order is one where any two things can be compared, there is always something between two of them, and there
    is no first or last one, like the fractions or the real numbers. A sentence without free variables
    becomes ``true`` or ``false``, so this decides every such statement about them.

    Parameters
    ----------
    formula : FirstOrderFormula or str
        The formula. It can use ``= != < <= > >=`` between variables and whole numbers. With numbers it can also use ``+``, ``-``
        and multiples such as ``2*x``.
    numbers : str, optional
        ``"integers"`` or ``"reals"``, to say what the variables are. Without it they are things in any endless order without gaps.

    Returns
    -------
    FirstOrderFormula
        The formula without quantifiers. Its variables are the free ones, or fewer.

    Raises
    ------
    ValueError
        If the formula has other signs, such as ``+`` without numbers, or needs more than 5000 cases.
    ArithmeticError
        If a formula about numbers has too many cases.

    See Also
    --------
    decide_arithmetic : Is a statement about numbers true?
    Structure.holds : For finite structures.

    Notes
    -----
    The whole numbers have gaps, so ``exists x: 0 < x < 1`` is only false with ``numbers="integers"``. For them the answer can have
    ``divides(2, a)``, which says that a is even.

    Examples
    --------
    >>> eliminate_quantifiers("exists x: a < x and x < b")
    FirstOrderFormula('a < b')
    >>> eliminate_quantifiers("forall x: x < a -> x < b")
    FirstOrderFormula('a <= b')
    >>> eliminate_quantifiers("forall x: exists y: x < y")
    FirstOrderFormula('true')

    When does ``3*x + a = b`` have a solution?

    >>> eliminate_quantifiers("exists x: 3*x + a = b", "integers")
    FirstOrderFormula('divides(3, 2*a + b)')
    >>> eliminate_quantifiers("exists x: 2*x > a and 3*x < b", "reals")
    FirstOrderFormula('3*a < 2*b')
    """
    if numbers is not None:
        from .arithmetic import _is_whole, without_quantifiers
        return FirstOrderFormula._of(without_quantifiers(FirstOrderFormula(formula)._tree, _is_whole(numbers)))
    return FirstOrderFormula._of(_formula(_solve(FirstOrderFormula(formula)._tree)))
