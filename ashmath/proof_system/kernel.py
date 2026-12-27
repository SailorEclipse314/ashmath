"""The rules of logic. This small file is all that has to be right for every theorem to be right."""

from functools import lru_cache

from ..logic.first_order import _all_names, _names_of_term, _new_name, _put, _QUANTIFIERS
from ..logic.reading import _joined

# ---------------------------------------------------------------------------
# A Sequent says "from these assumptions, this follows". The only way to make
# one is derive(rule, parents, data), which looks up the rule and works out the
# assumptions and the conclusion by itself. So whatever the rest of the package
# does, it can't make a sequent that doesn't follow: at worst it finds none.
#
# Axioms get no special treatment. A theorem of group theory is a sequent with
# the axioms of a group that it needs as its assumptions, so what a theorem
# rests on is always known exactly.
#
# Formulas are the trees of FirstOrderFormula. They count as the same if they
# only differ in the names of bound variables or in these ways to write them:
#     forall x in A: p   is   forall x: x in A -> p
#     exists x in A: p   is   exists x: x in A and p
#     exists! x: p(x)    is   exists x: p(x) and forall y: p(y) -> y = x
#     p xor q            is   not (p <-> q)
#     x > y, x >= y      are  y < x, y <= x
# ---------------------------------------------------------------------------

_TURNED = {">": "<", ">=": "<="}
FALSE = ("false",)


@lru_cache(maxsize=100000)
def basic(tree):
    """The formula without the short ways to write things: only forall, exists, and, or, not, ->, <->, = and relations."""
    op = tree[0]
    if op in ("true", "false", "="):
        return tree
    if op == "rel":
        return ("rel", _TURNED[tree[1]], tree[3], tree[2]) if tree[1] in _TURNED and len(tree) == 4 else tree
    if op in _QUANTIFIERS:
        _, x, inside, body = tree
        if inside is not None and x in _names_of_term(inside):     # forall x in f(x): the last x is another one
            other = _new_name(x, _all_names(tree))
            body, x = _put(body, {x: ("name", other)}), other
        body = basic(body)
        if inside is not None:
            within = ("rel", "in", ("name", x), inside)
            body = ("->", within, body) if op == "forall" else _joined("and", [within, body])
        if op == "exists!":
            other = _new_name(x, _all_names(body) | {x})
            only = ("forall", other, None, ("->", _put(body, {x: ("name", other)}), ("=", ("name", other), ("name", x))))
            return "exists", x, None, _joined("and", [body, only])
        return op, x, None, body
    parts = [basic(part) for part in tree[1:]]
    if op == "xor":
        result = parts[0]
        for part in parts[1:]:
            result = ("not", ("<->", result, part))
        return result
    return _joined(op, parts) if op in ("and", "or") else (op, *parts)


@lru_cache(maxsize=100000)
def same_form(tree):
    """Two formulas are the same if this is equal. Bound variables become numbers: how many quantifiers out they are."""
    return _numbered(basic(tree), ())


def _numbered(tree, bound):
    op = tree[0]
    if op in ("true", "false"):
        return tree
    if op == "=":
        return op, _numbered_term(tree[1], bound), _numbered_term(tree[2], bound)
    if op == "rel":
        return ("rel", tree[1], *(_numbered_term(t, bound) for t in tree[2:]))
    if op in ("forall", "exists"):
        return op, _numbered(tree[3], (tree[1],) + bound)
    return (op, *(_numbered(part, bound) for part in tree[1:]))


def _numbered_term(t, bound):
    if t[0] == "name":
        return ("bound", bound.index(t[1])) if t[1] in bound else t
    return ("call", t[1], *(_numbered_term(part, bound) for part in t[2:]))


def _has_name(form, name):
    """Is this name free in something that same_form gave? Numbers such as 0 are names too."""
    if form[0] == "name":
        return form[1] == name
    return any(isinstance(part, tuple) and _has_name(part, name) for part in form)


def _has_function(form, name):
    """Is there a function with this name in something that same_form gave?"""
    return form[0] == "call" and form[1] == name or \
        any(isinstance(part, tuple) and _has_function(part, name) for part in form)


def put_relation(tree, name, inputs, formula):
    """The formula with another one in place of a relation: with inputs (x,) and formula x = 0, P(3) becomes 3 = 0."""
    op = tree[0]
    if op == "rel":
        if tree[1] == name and len(tree) - 2 == len(inputs):
            return _put(formula, dict(zip(inputs, tree[2:])))
        return tree
    if op in ("true", "false", "="):
        return tree
    if op in _QUANTIFIERS:
        _, x, inside, body = tree
        if _has_name(same_form(formula), x) and x not in inputs:   # another x than the one of this quantifier
            other = _new_name(x, _all_names(body) | _all_names(formula) | set(inputs) | {x})
            body, x = _put(body, {x: ("name", other)}), other
        return op, x, inside, put_relation(body, name, inputs, formula)
    parts = [put_relation(part, name, inputs, formula) for part in tree[1:]]
    return _joined(op, parts) if op in ("and", "or", "xor") else (op, *parts)


# ---------------------------------------------------------------------------
# The rules. Each gets the sequents it starts from and some data, checks that
# they fit, and gives the assumptions {same_form: formula} and the conclusion.
# ---------------------------------------------------------------------------

def _need(condition):
    if not condition:
        raise ValueError("this rule doesn't fit here")


def _shape(p, op):
    """The basic form of what a sequent says, which must be of this kind."""
    tree = basic(p.says)
    _need(tree[0] == op)
    return tree


def _same(a, b):
    return same_form(a) == same_form(b)


def _all(*parents):
    found = {}
    for p in parents:
        found.update(p.given)
    return found


def _without(given, tree):
    form = same_form(tree)
    return {key: value for key, value in given.items() if key != form}


def _nowhere(name, *groups):
    """The name isn't free in any of these, so nothing special is known about it."""
    for given in groups:
        _need(not any(_has_name(form, name) for form in given))


def _assume(parents, tree):
    return {same_form(tree): tree}, tree


def _true(parents):
    return {}, ("true",)


def _anything(parents, tree):                         # from false, anything follows
    p, = parents
    _shape(p, "false")
    return p.given, tree


def _rewrite(parents, tree):                          # another way to write the same formula
    p, = parents
    _need(_same(p.says, tree))
    return p.given, tree


def _both(parents, *_):
    _need(len(parents) > 1)
    return _all(*parents), _joined("and", [p.says for p in parents])


def _part(parents, k):
    p, = parents
    tree = _shape(p, "and")
    _need(0 <= k < len(tree) - 1)
    return p.given, tree[k + 1]


def _either(parents, k, tree):
    p, = parents
    form = basic(tree)
    _need(form[0] == "or" and 0 <= k < len(form) - 1 and _same(p.says, form[k + 1]))
    return p.given, tree


def _cases(parents):
    choice, *cases = parents
    tree = _shape(choice, "or")
    _need(len(cases) == len(tree) - 1)
    given = dict(choice.given)
    for part, p in zip(tree[1:], cases):
        _need(_same(p.says, cases[0].says))
        given.update(_without(p.given, part))
    return given, cases[0].says


def _suppose(parents, tree):
    p, = parents
    return _without(p.given, tree), ("->", tree, p.says)


def _follow(parents):
    rule, p = parents
    tree = _shape(rule, "->")
    _need(_same(tree[1], p.says))
    return _all(rule, p), tree[2]


def _impossible(parents, tree):
    p, = parents
    _shape(p, "false")
    return _without(p.given, tree), ("not", tree)


def _clash(parents):
    no, yes = parents
    _need(_same(_shape(no, "not")[1], yes.says))
    return _all(no, yes), FALSE


def _contradiction(parents, tree):                    # the only rule that isn't constructive
    p, = parents
    _shape(p, "false")
    return _without(p.given, ("not", tree)), tree


def _two_ways(parents):
    there, back = parents
    a, b = _shape(there, "->")[1:], _shape(back, "->")[1:]
    _need(_same(a[0], b[1]) and _same(a[1], b[0]))
    return _all(there, back), ("<->", *a)


def _one_way(parents, k):
    p, = parents
    _, a, b = _shape(p, "<->")
    _need(k in (0, 1))
    return p.given, ("->", a, b) if k == 0 else ("->", b, a)


def _for_all(parents, name, tree):
    """What holds for a name that nothing is known about holds for everything."""
    p, = parents
    form = basic(tree)
    _need(form[0] == "forall" and not _has_name(same_form(tree), name))
    _need(_same(_put(form[3], {form[1]: ("name", name)}), p.says))
    _nowhere(name, p.given)
    return p.given, tree


def _for_this(parents, term):
    p, = parents
    _, x, _, body = _shape(p, "forall")
    return p.given, _put(body, {x: term})


def _there_is(parents, term, tree):
    p, = parents
    form = basic(tree)
    _need(form[0] == "exists" and _same(_put(form[3], {form[1]: term}), p.says))
    return p.given, tree


def _call_it(parents, name):
    """Something exists, so give it a name that nothing is known about."""
    there, p = parents
    _, x, _, body = _shape(there, "exists")
    given = _without(p.given, _put(body, {x: ("name", name)}))
    _nowhere(name, given, [same_form(p.says), same_form(there.says)])
    return {**there.given, **given}, p.says


def _call_it_a_function(parents, name, count):
    """For all x there is something, so call it f(x), with an f that nothing is known about. The x can be several.
    This is right because any structure where the first sequent holds can choose one for each x, and call that f."""
    there, p = parents
    tree, xs = basic(there.says), []
    _need(count > 0 and isinstance(name, str))
    for _ in range(count):
        _need(tree[0] == "forall" and tree[1] not in xs)
        xs.append(tree[1])
        tree = tree[3]
    _need(tree[0] == "exists" and tree[1] not in xs)
    chosen = _put(tree[3], {tree[1]: ("call", name, *(("name", x) for x in xs))})
    for x in reversed(xs):
        chosen = ("forall", x, None, chosen)
    given = _without(p.given, chosen)
    _need(not any(_has_function(form, name) for form in [*given, same_form(p.says), same_form(there.says)]))
    return {**there.given, **given}, p.says


def _equal(parents, term):
    return {}, ("=", term, term)


def _swap(parents, name, tree):
    """From s = t, and a formula with s in place of the name, the formula with t there."""
    equal, p = parents
    _, s, t = _shape(equal, "=")
    _need(_same(_put(tree, {name: s}), p.says))
    return _all(equal, p), _put(tree, {name: t})


def _cut(parents):
    """An assumption that is proven isn't one anymore."""
    proven, p = parents
    return {**_without(p.given, proven.says), **proven.given}, p.says


def _any_relation(parents, name, inputs, formula):
    """What holds for a relation that can be anything holds for each formula."""
    p, = parents
    _need(name.isidentifier() and name != "in" and len(set(inputs)) == len(inputs))
    given = [put_relation(tree, name, inputs, formula) for tree in p.given.values()]
    return {same_form(tree): tree for tree in given}, put_relation(p.says, name, inputs, formula)


RULES = {"assumption": _assume, "true": _true, "anything follows from false": _anything, "same meaning": _rewrite,
         "both": _both, "one of both": _part, "at least one": _either, "cases": _cases, "suppose": _suppose,
         "so": _follow, "impossible": _impossible, "contradiction": _clash, "the opposite is impossible": _contradiction,
         "both ways": _two_ways, "one way": _one_way, "for any": _for_all, "for this one": _for_this,
         "there is one": _there_is, "call it": _call_it, "call it a function": _call_it_a_function,
         "equal to itself": _equal, "put equal for equal": _swap, "already proven": _cut,
         "for any relation": _any_relation}


class Sequent:
    """From the formulas in ``given``, a dict {same_form: formula}, follows the formula ``says``."""

    __slots__ = ("given", "says", "rule", "parents", "data")

    def __init__(self):
        raise TypeError("only derive can make a sequent")


def derive(rule, *parents, data=()):
    """What follows from some sequents by one rule. A ValueError if the rule doesn't fit."""
    given, says = RULES[rule](parents, *data)
    new = object.__new__(Sequent)
    new.given, new.says, new.rule, new.parents, new.data = given, says, rule, parents, data
    return new


def steps(last):
    """A sequent and everything it came from, each once and after what it needs."""
    found, seen, todo = [], set(), [(last, False)]
    while todo:
        p, ready = todo.pop()
        if ready:
            found.append(p)
        elif id(p) not in seen:
            seen.add(id(p))
            todo.append((p, True))
            todo.extend((q, False) for q in reversed(p.parents))
    return found


def check(last):
    """Go through all the steps again, without trusting any of them."""
    for p in steps(last):
        given, says = RULES[p.rule](p.parents, *p.data)
        if set(given) != set(p.given) or not _same(says, p.says):
            return False
    return True
