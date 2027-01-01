"""Guesses what could always hold in a loop, by looking at what happens when the program runs."""

from ..core.fraction import Fraction
from ..core.float_functions import gcd, lcm
from ..logic.arithmetic import holds_always
from ..logic.first_order import _free, _names_of_term, _put
from .programs import Broken, Runner, TooLong, _calls, _changed, _every, _with_terms, is_true, value_of

# ---------------------------------------------------------------------------
# The program runs for many small inputs, and the values are written down each
# time a loop looks if it goes on. Then there are three kinds of guesses:
#
#   equations such as i*i + i = 2*s. Each row of values gives an equation for the
#       factors, and the solutions of all of them are the guesses.
#   bounds such as i <= n, for the names in the condition of the loop
#   what the function promises, with a name that changes in place of the end:
#       "for all k < len(a): a[k] <= m" holds for all k < i before the loop is done
#
# Each guess holds for all values that were seen. Whether it always holds is for
# the prover to find out.
# ---------------------------------------------------------------------------

_MOST_ROWS = 400


def guesses(program, f, inputs_for):
    """({line of a loop: [formulas]}, {line of a loop or name of the function: [terms that may get smaller]})"""
    rows = {s[1]: {} for s in f.loops()}

    def watch(loop, values):
        if loop.line in rows and len(rows[loop.line]) < _MOST_ROWS:
            rows[loop.line][tuple(sorted(((str(k[1]) + " old" if isinstance(k, tuple) else k, v) for k, v in values.items()), key=lambda p: p[0]))] = \
                dict(values)
    for values in inputs_for(f, 60):
        try:
            Runner(program._functions, False, watch, most=400).call(f.name, values)
        except (Broken, TooLong, RecursionError):
            continue
    found, smaller = {}, {}
    for s in f.loops():
        _, line, test, body, loop = s
        seen = list(rows[line].values())
        if not seen:
            continue
        names = [x for x in seen[0] if all(x in row for row in seen)]
        changed = _changed(body)
        some = _equations(names, seen, changed, f) + _bounds(names, seen, changed, test, f) + _from_promises(f, s, seen, names)
        found[line] = _without_needless(some, [tree for _, tree in loop.invariants])
        if loop.smaller is None:
            smaller[line] = _smaller(test, seen, changed)
    if f.smaller is None and any(call[1] == f.name for tree in _every(f.body) for call in _calls(tree)):
        smaller[f.name] = [("name", x) for x in f.inputs if x not in f.lists] + \
            [("call", "-", ("name", x), ("name", y)) for x in f.inputs for y in f.inputs if x != y and not {x, y} & f.lists] + \
            [("call", "+", ("name", x), ("name", y)) for k, x in enumerate(f.inputs) for y in f.inputs[:k] if not {x, y} & f.lists]
    return found, smaller


def _as_term(x):
    return ("call", "old", ("name", x[1])) if isinstance(x, tuple) else ("name", x)


# ----- equations -----

def _equations(names, seen, changed, f):
    """Equations between sums of names and products of two of them that hold in all rows."""
    numbers = [x for x in names if not isinstance(seen[0][x], tuple) and not (isinstance(x, tuple) and x[1] not in changed)]
    numbers.sort(key=lambda x: (isinstance(x, tuple), x not in changed, str(x)))
    terms = [_as_term(x) for x in numbers]
    terms += [("call", "len", ("name", x)) for x in names if isinstance(seen[0][x], tuple) and not isinstance(x, tuple) and x not in changed]
    terms = terms[:7]
    found = []
    # First the sums. Each one lets one name go out of the products.
    left = list(terms)
    for factors in _solutions([[value_of(t, row) for t in left] + [1] for row in seen], len(left) + 1):
        if _about(factors[:-1], left, changed):
            found.append(_equation(factors, [(t,) for t in left] + [()]))
        k = next(k for k, a in enumerate(factors) if a)
        if k < len(terms):
            terms = [t for t in terms if t != left[k]]
    products = [(s, t) for k, s in enumerate(terms) for t in terms[k:]] + [(t,) for t in terms] + [()]

    def value(some, row):
        total = 1
        for t in some:
            total *= value_of(t, row)
        return total
    if len(seen) >= len(products) + 3:
        many = _solutions([[value(some, row) for some in products] for row in seen], len(products))
        for factors in many if len(many) < 5 else ():
            if max(abs(a) for a in factors) <= 12:
                found.append(_equation(factors, products))
    return found


def _about(factors, terms, changed):
    """Does it say something about a name that changes?"""
    return any(a and (_free(("=", t, t)) & changed) for a, t in zip(factors, terms))


def _solutions(rows, count):
    """A basis of all factors with sum factor*value = 0 in each row, as whole numbers."""
    reduced = {}                                      # {first place: row}
    for row in {tuple(row): None for row in rows}:
        row = [Fraction(v) for v in row]
        for k, other in reduced.items():
            if row[k]:
                a = row[k]
                row = [x - a * y for x, y in zip(row, other)]
        k = next((k for k in range(count - 1, -1, -1) if row[k]), None)       # the last place, so that names come first in the equations
        if k is None:
            continue
        a = row[k]
        row = [x / a for x in row]
        for j, other in reduced.items():
            if other[k]:
                b = other[k]
                reduced[j] = [x - b * y for x, y in zip(other, row)]
        reduced[k] = row
        if len(reduced) == count:
            return []
    found = []
    for free in range(count):
        if free not in reduced:
            factors = [Fraction(0)] * count
            factors[free] = Fraction(1)
            for k, row in reduced.items():
                factors[k] = -row[free]
            scale = Fraction(lcm(*(a.denominator for a in factors)), gcd(*(a.numerator for a in factors)))
            found.append([int(a * scale) for a in factors])
    return found


def _equation(factors, products):
    sides = [[], []]
    for a, some in zip(factors, products):
        if a:
            t = None
            for x in some:
                t = x if t is None else ("call", "*", t, x)
            size = "name", str(abs(a))
            sides[a < 0].append(size if t is None else t if abs(a) == 1 else ("call", "*", size, t))

    def added(parts):
        total = None
        for t in parts:
            total = t if total is None else ("call", "+", total, t)
        return total or ("name", "0")
    return "=", added(sides[0]), added(sides[1])


# ----- bounds -----

def _comparisons(tree):
    if tree[0] in ("rel", "="):
        yield tree
    elif tree[0] in ("and", "or", "not"):
        for part in tree[1:]:
            yield from _comparisons(part)


def _bounds(names, seen, changed, test, f):
    """Comparisons that hold in all rows, and are as narrow as they can be in some."""
    found = []

    def add(a, b):
        gaps = [value_of(b, row) - value_of(a, row) for row in seen if None not in (value_of(a, row), value_of(b, row))]
        if gaps and min(gaps) >= 0:
            if min(gaps) == 0:
                found.append(("rel", "<=", a, b))
            elif min(gaps) == 1:
                found.append(("rel", "<", a, b))
    whole = [x for x in names if not isinstance(x, tuple) and not isinstance(seen[0][x], tuple)]
    mine = [("name", x) for x in whole if x in changed]
    for x in mine:
        add(("name", "0"), x)
        add(("name", "1"), x)
    others = [("name", x) for x in whole] + [("call", "len", ("name", x)) for x in names if not isinstance(x, tuple) and isinstance(seen[0][x], tuple)]
    others += [_as_term(x) for x in names if isinstance(x, tuple) and x[1] in changed and not isinstance(seen[0][x], tuple)]
    for tree in _comparisons(test):
        others += [t for t in tree[1 if tree[0] == "=" else 2:] if t not in others and not (t[0] == "name" and t[1].isdigit())]
    for x in mine:
        for y in others[:8]:
            if x != y:
                add(x, y)
                if y not in mine:
                    add(y, x)
    return list(dict.fromkeys(found))


# ----- from what the function promises -----

def _parts(tree):
    """A formula and what it is made of, as long as that could hold by itself."""
    yield tree
    if tree[0] in ("and", "or"):
        for part in tree[1:]:
            yield from _parts(part)
    elif tree[0] == "->":
        yield from _parts(tree[2])


def _returned(body):
    for s in body:
        if s[0] == "return" and s[2] is not None:
            yield s[2]
        elif s[0] == "if":
            yield from _returned(s[3])
            yield from _returned(s[4])
        elif s[0] == "while":
            yield from _returned(s[3])


def _instead(tree, old, new):
    """A formula with another term in place of one."""
    def change(t):
        if t == old:
            return new
        return t if t is None or t[0] == "name" else ("call", t[1], *map(change, t[2:]))

    def go(tree):
        if tree[0] in ("forall", "exists", "exists!"):
            return tree if tree[1] in _names_of_term(old) else (*tree[:3], go(tree[3]))
        return _with_terms(tree, change) if tree[0] in ("true", "false", "=", "rel") else (tree[0], *map(go, tree[1:]))
    if tree[0] in ("name", "call"):
        return change(tree)
    put, new = new, ("name", "here")                  # first a name that is free, and _put gives "for all k" another name if k comes in
    return _put(go(tree), {"here": put})


def _from_promises(f, s, seen, names):
    _, line, test, body, _ = s
    changed = _changed(body)
    forms = []
    asserted = [s[2] for s in f.body if s[0] == "assert"]
    for tree in [tree for _, tree in f.promises] + asserted:
        if "result" in _free(tree):
            options = [_simpler(_instead(tree, ("name", "result"), t)) for t in dict.fromkeys(_returned(f.body))] + [tree]
        else:
            options = [tree]
        for option in options:
            forms += [part for part in _parts(option) if part not in forms]
    ends = []                                         # (what is there at the end, what goes there)
    for tree in _comparisons(test):
        a, b = tree[1 if tree[0] == "=" else 2:]
        for x, y in ((a, b), (b, a)):
            if x[0] == "name" and x[1] in changed:
                ends += [(y, x)]
                if y[0] == "name" and y[1].endswith("_end"):           # range(len(a)) was put into a name of its own
                    for other in f.body:
                        if other[0] == "set":
                            ends += [(value, x) for (name, _), value in zip(other[2], other[3]) if name == y[1]]
                            ends += [(t, x) for value in other[3] for t in _inside(value) if t[0] == "call" and t[1] == "len"]
    for x in sorted(changed) if not ends else ():
        if x in names and not isinstance(seen[0][x], tuple):
            ends += [(("name", p), ("name", x)) for p in f.inputs if p not in f.lists and p not in changed]
    found, options = [], []
    for tree in forms:
        for old, new in [(None, None), *ends]:
            option = tree if old is None else _instead(tree, old, new)
            options.append((tree, old, option))
            if old is not None and option != tree and option[0] == "=" and option[1][0] == "name" and option[2][0] == "call":
                # If a is fibonacci(i), then b may be fibonacci(i + 1).
                for sign in "+-":
                    other = _instead(option[2], new, ("call", sign, new, ("name", "1")))
                    options += [(tree, old, ("=", ("name", x), other)) for x in sorted(changed) if x != new[1]]
        if tree[0] == "=" and "result" in _free(tree):
            # result = gcd(old(a), old(b)) can come from gcd(a, b) = gcd(old(a), old(b)).
            for t, other in (tree[1:], tree[:0:-1]):
                if t == ("name", "result") and other != _without_old(other):
                    options.append((tree, None, ("=", _without_old(other), other)))
    for tree, old, option in options:
        if option in found or old is not None and option == tree:
            continue
        free = _free(option)
        if not free & changed or any(x not in names for x in free) or option[0] in ("true", "false"):
            continue
        values = [is_true(option, row) for row in seen]
        if False not in values and (True in values or any(part in ("forall", "exists") for part in _signs(option))):
            found.append(option)
    return found[:12]


def _without_old(t):
    return t if t[0] == "name" else t[2] if t[1] == "old" else ("call", t[1], *map(_without_old, t[2:]))


def _simpler(tree):
    """A formula after working out what has no names in it."""
    op = tree[0]
    if op in ("=", "rel"):
        return tree if _free(tree) or is_true(tree, {}) is None else ("true",) if is_true(tree, {}) else ("false",)
    if op in ("forall", "exists", "exists!", "true", "false"):
        return tree
    parts = [_simpler(part) for part in tree[1:]]
    if op == "not":
        return ("false",) if parts[0] == ("true",) else ("true",) if parts[0] == ("false",) else (op, *parts)
    if op == "->":
        return parts[1] if parts[0] == ("true",) else ("true",) if ("false",) == parts[0] or parts[1] == ("true",) else (op, *parts)
    if op in ("and", "or"):
        end, nothing = (("false",), ("true",)) if op == "and" else (("true",), ("false",))
        parts = [part for part in parts if part != nothing]
        return end if end in parts else nothing if not parts else parts[0] if len(parts) == 1 else (op, *parts)
    return (op, *parts)


def _inside(t):
    yield t
    if t[0] == "call":
        for part in t[2:]:
            yield from _inside(part)


def _signs(tree):
    yield tree[0]
    if tree[0] in ("forall", "exists"):
        yield from _signs(tree[3])
    elif tree[0] not in ("rel", "="):
        for part in tree[1:]:
            yield from _signs(part)


# ----- what gets smaller -----

def _smaller(test, seen, changed):
    found = []
    for tree in _comparisons(test):
        a, b = tree[1 if tree[0] == "=" else 2:]
        if tree[0] == "rel" and tree[1] in (">", ">="):
            a, b = b, a
        pairs = [(a, b), (b, a)] if tree[0] == "=" else [(a, b)]
        for a, b in pairs:
            if a[0] == "name" and a[1].isdigit():
                found.append(b)                       # while x > 0
            else:
                found.append(("call", "-", b, a))
            if tree[0] == "rel":
                found.append(("call", "+", found[-1], ("name", "1")))
    found += [("name", x) for x in sorted(changed) if all(x in row and not isinstance(row[x], tuple) and row[x] >= 0 for row in seen)]
    return list(dict.fromkeys(found))


# ----- needless ones -----

def _without_needless(some, given):
    """Without guesses that follow from the others by calculating."""
    some = [tree for k, tree in enumerate(some) if tree not in some[:k] and tree not in given]
    k = len(some) - 1
    while k >= 0:
        tree = some[k]
        if tree[0] in ("rel", "="):
            others = [other for j, other in enumerate(some) if j != k and other[0] in ("rel", "=")] + [t for t in given if t[0] in ("rel", "=")]
            if others and _follows(others, tree):
                some.pop(k)
        k -= 1
    return some


def _follows(given, tree):
    names = {}

    def change(t):
        if t[0] == "name":
            return t
        if t[1] in ("+", "-", "*"):
            return ("call", t[1], *map(change, t[2:]))
        return "name", names.setdefault(t, f"v_{len(names)}")
    try:
        return holds_always(("->", ("and", *(_with_terms(t, change) for t in given), ("true",)), _with_terms(tree, change)), True) is True
    except ValueError:
        return False
