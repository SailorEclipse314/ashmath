"""The rules of higher-order logic. Everything that was proven went through check(), so the other files can't make a wrong theorem."""

from ..type_theory.values import TypingError
from .terms import _constants, _equal, _negated, _put, _simple, _split, _type_of, FALSE, TRUE

__all__ = []

# ---------------------------------------------------------------------------
# A proof shows that some statements can't all be true. To prove A from others, it starts with these and "not A". Each step looks at one
# of the statements that are known so far, and says what else must be true then. All statements are in normal form, so two that only differ in
# putting in inputs count as the same. A proof is a tree of tuples:
#
#     ("close", A)               A and "not A" are both known, which can't be
#     ("false",)                 "false" is known, or "not true"
#     ("same", t)                "not t = t" is known
#     ("open", A, parts)         A says something about its parts, with "and", "or" and so on. There is one proof for each case
#     ("use", A, t, part)        A is about everything: "forall x. P x", "not exists x. P x", or "f = g" for functions. So it holds for t
#     ("new", A, x, part)        A says that there is something: "exists x. P x", "not forall x. P x", or "f != g". It gets the new name x
#     ("replace", E, C, turned, part)     E is "s = t". C s is known, so C t is true. If turned, it is the other way round
#     ("cut", A, parts)          either "not A" or A. The first part is for "not A"
#     ("given", name, part)      an axiom or a theorem that is known already
# ---------------------------------------------------------------------------


class WrongProof(Exception):
    """A step isn't allowed."""


def _not(a):
    return _simple(_negated(a))


def _shape(a):
    """(sign, inputs, is there a "not" in front?) of a statement."""
    head, inputs = _split(a)
    if head[:2] == ("const", "not") and len(inputs) == 1:
        inner, more = _split(inputs[0])
        return inner[1] if inner[0] == "const" else None, more, True, inner
    return head[1] if head[0] == "const" else None, inputs, False, head


def cases(a):
    """What each case adds if a is known, as a list of lists, or None if it doesn't say anything about its parts."""
    sign, inputs, turned, head = _shape(a)
    if sign == "not" and turned and len(inputs) == 1:
        return [[inputs[0]]]
    if len(inputs) != 2 or sign not in ("and", "or", "->", "=") or sign == "=" and head[2][0] != "o":
        return None
    p, q = inputs
    if sign == "=":
        return [[p, _not(q)], [_not(p), q]] if turned else [[p, q], [_not(p), _not(q)]]
    if sign == "->":
        return [[p, _not(q)]] if turned else [[_not(p)], [q]]
    if (sign == "and") != turned:
        return [[_not(p), _not(q)]] if turned else [[p, q]]
    return [[_not(p)], [_not(q)]] if turned else [[p], [q]]


def about(a):
    """("all" or "some", the type of x, what a says about x as a function) if a is about everything or something, or else None."""
    sign, inputs, turned, head = _shape(a)
    if sign in ("forall", "exists") and len(inputs) == 1:
        p = inputs[0]

        def says(x):
            b = _simple(("app", p, x))
            return _not(b) if turned else b
        return "all" if (sign == "forall") != turned else "some", head[2][0][0], says
    if sign == "=" and len(inputs) == 2 and isinstance(head[2][0], tuple):
        type, result = head[2][0]

        def says(x):
            b = _simple(_equal(("app", inputs[0], x), ("app", inputs[1], x), result))
            return _not(b) if turned else b
        return "some" if turned else "all", type, says
    return None


def _need(ok, why):
    if not ok:
        raise WrongProof(why)


def _statement(a):
    try:
        ok = _type_of(a) == "o"
    except (TypingError, IndexError):
        ok = False
    _need(ok, "this isn't a statement")
    return _simple(a)


def check(known, proof, given):
    """Check that these statements can't all be true. given(name) is the statement of an axiom or theorem. Gives the names that were used."""
    used = {}
    todo = [(frozenset(_statement(a) for a in known), proof)]
    while todo:
        known, step = todo.pop()
        rule = step[0]
        if rule == "close":
            _need(step[1] in known and _not(step[1]) in known, "nothing contradicts itself here")
        elif rule == "false":
            _need(FALSE in known or _not(TRUE) in known, "nothing says false here")
        elif rule == "same":
            t = _simple(step[1])
            _need(_not(_equal(t, t, _type_of(t))) in known, "no equation with the same sides is denied here")
        elif rule == "cut":
            a = _statement(step[1])
            todo += [(known | {_not(a)}, step[2][0]), (known | {a}, step[2][1])]
        elif rule == "given":
            used[step[1]] = None
            todo.append((known | {_statement(given(step[1]))}, step[2]))
        else:
            a = step[1]
            _need(a in known, "a step uses something that isn't known")
            if rule == "open":
                found = cases(a)
                _need(found is not None and len(found) == len(step[2]), "this has no such parts")
                todo += [(known.union(more), part) for more, part in zip(found, step[2])]
            elif rule in ("use", "new"):
                found = about(a)
                _need(found is not None and found[0] == ("all" if rule == "use" else "some"), "this isn't about everything or something")
                x = step[2]
                _need(_type_of(x) == found[1], "the types don't fit")
                if rule == "new":
                    _need(x[0] == "const" and all(x[1] != name for b in known for name, _ in _constants(b)) and x[1] not in _reserved,
                          "a new name must not be in use")
                todo.append((known | {found[2](_simple(x))}, step[3]))
            elif rule == "replace":
                head, sides = _split(a)
                _need(head[:2] == ("const", "=") and len(sides) == 2, "this isn't an equation")
                s, t = sides[::-1] if step[3] else sides
                place = step[2]
                _need(place[0] == "lam" and _type_of(place) == (head[2][0], "o"), "the place doesn't fit")
                _need(_simple(_put(place[3], s)) in known, "this isn't known")
                todo.append((known | {_simple(_put(place[3], t))}, step[4]))
            else:
                raise WrongProof(f"there is no rule {rule}")
    return tuple(used)


_reserved = {"true", "false", "not", "and", "or", "->", "=", "forall", "exists"}
