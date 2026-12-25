"""Other ways to write a statement: values, clauses, and shorter forms."""

from itertools import groupby

from .reading import _joined

_MOST_CLAUSES = 10000        # cnf and dnf stop here
_MOST_FOR_SHORTEST = 10      # variables. With more, only the parts are made shorter

TRUE, FALSE = ("true",), ("false",)


def _names_in(tree):
    """The names of the variables, x2 before x10."""
    found, todo = set(), [tree]
    while todo:
        node = todo.pop()
        if node[0] == "var":
            found.add(node[1])
        else:
            todo.extend(node[1:])
    return sorted(found, key=_name_key)


def _name_key(name):
    letters = name.rstrip("0123456789")
    return letters, int(name[len(letters):] or -1), name


def _value(tree, values, full=1):
    """The value of a statement as the bits of an int, so that many rows are done at once.
    values has such an int for each variable, and full has a 1 for every row."""
    op = tree[0]
    if op == "var":
        return values[tree[1]]
    if op in ("true", "false"):
        return full if op == "true" else 0
    first, *rest = (_value(part, values, full) for part in tree[1:])
    if op == "not":
        return full ^ first
    for other in rest:
        if op == "and":
            first &= other
        elif op == "or":
            first |= other
        elif op == "xor":
            first ^= other
        elif op == "->":
            first = full ^ first | other
        else:
            first = full ^ first ^ other
    return first


def _columns(names):
    """Bit m of a variable's int says if it is true in case m: variable i is bit i of m."""
    full = (1 << (1 << len(names))) - 1
    return {name: full // ((1 << (1 << i)) + 1) << (1 << i) for i, name in enumerate(names)}, full


# ---------------------------------------------------------------------------
# Clauses. A literal is 2i for variable i and 2i + 1 for its opposite, and a
# clause is a frozenset of them.
# ---------------------------------------------------------------------------

def _least(clauses):
    """Without the clauses that hold all of another one: p and (p or q) is p."""
    kept, by_first = [], {}                # the shorter clauses that are kept, by their smallest literal
    for _, group in groupby(sorted(clauses, key=len), key=len):
        group = [c for c in group if not any(other <= c for x in c for other in by_first.get(x, ()))]
        if group and not group[0]:
            return {group[0]}
        for clause in group:               # clauses of the same length can't hold each other
            by_first.setdefault(min(clause), []).append(clause)
        kept += group
    return set(kept)


def _either(a, b):
    """The clauses of "a or b"."""
    if len(a) * len(b) > 50 * _MOST_CLAUSES:
        raise ValueError(f"this form would need more than {_MOST_CLAUSES} parts")
    joined = {x | y for x in a for y in b}
    return _checked({c for c in joined if not any(x ^ 1 in c for x in c)})


def _checked(clauses):
    clauses = _least(clauses)
    if len(clauses) > _MOST_CLAUSES:
        raise ValueError(f"this form would need more than {_MOST_CLAUSES} parts")
    return clauses


def _clauses(tree, place, holds=True, memo=None):
    """The clauses that say that the statement holds, or that it doesn't."""
    memo = {} if memo is None else memo
    key = id(tree), holds
    if key in memo:
        return memo[key]
    op, parts = tree[0], tree[1:]

    def of(part, side):
        return _clauses(part, place, side, memo)

    if op == "var":
        result = {frozenset([2 * place[tree[1]] + (not holds)])}
    elif op in ("true", "false"):
        result = set() if (op == "true") == holds else {frozenset()}
    elif op == "not":
        result = of(parts[0], not holds)
    elif op == "->":
        a, b = of(parts[0], not holds), of(parts[1], holds)
        result = _either(a, b) if holds else _checked(a | b)
    elif op in ("and", "or"):
        first, *rest = (of(part, holds) for part in parts)
        result = first
        if (op == "and") == holds:
            result = _checked(first.union(*rest))
        else:
            for other in rest:
                result = _either(result, other)
    else:
        first, *rest = parts
        if op == "<->":                    # the opposite of xor
            holds = not holds
        yes, no = of(first, True), of(first, False)
        for k, part in enumerate(rest):
            a, b = of(part, True), of(part, False)
            last = k == len(rest) - 1
            yes, no = (_checked(_either(yes, a) | _either(no, b)) if holds or not last else None,
                       _checked(_either(yes, b) | _either(no, a)) if not holds or not last else None)
        result = yes if holds else no
    memo[key] = result
    return result


def _tree_of(clauses, names, inner="or"):
    """Clauses as a statement: ands of ors, or ors of ands with inner="and"."""
    outer = "and" if inner == "or" else "or"
    if not clauses:
        return TRUE if outer == "and" else FALSE
    if frozenset() in clauses:
        return FALSE if outer == "and" else TRUE
    parts = []
    for clause in sorted(sorted(c) for c in clauses):
        literals = [("not", ("var", names[x >> 1])) if x & 1 else ("var", names[x >> 1]) for x in clause]
        parts.append(_joined(inner, literals) if len(literals) > 1 else literals[0])
    return _joined(outer, parts) if len(parts) > 1 else parts[0]


def _both_forms(tree, names, form):
    place = {name: i for i, name in enumerate(names)}
    if form == "cnf":
        return _tree_of(_clauses(tree, place), names)
    opposite = _clauses(tree, place, False)          # "not (p or q)" is "not p and not q"
    return _tree_of({frozenset(x ^ 1 for x in c) for c in opposite}, names, "and")


# ---------------------------------------------------------------------------
# Shorter forms
# ---------------------------------------------------------------------------

def _tidy(tree):
    """Without true, false, double "not" and parts that say the same."""
    op = tree[0]
    if op in ("var", "true", "false"):
        return tree
    return _tidy_node(op, [_tidy(part) for part in tree[1:]])


def _tidy_node(op, parts):
    """The same for a tree whose parts are tidy already."""
    if op == "not":
        part = parts[0]
        if part[0] in ("true", "false"):
            return FALSE if part == TRUE else TRUE
        return part[1] if part[0] == "not" else ("not", part)
    if op in ("and", "or"):
        nothing, all_of_it = (TRUE, FALSE) if op == "and" else (FALSE, TRUE)
        flat = [p for p in _joined(op, parts)[1:] if p != nothing]
        flat = list(dict.fromkeys(flat))
        found = set(flat)
        if all_of_it in found or any(p[0] == "not" and p[1] in found for p in flat):
            return all_of_it
        return (op, *flat) if len(flat) > 1 else flat[0] if flat else nothing
    if op == "->":
        a, b = parts
        if a == FALSE or b == TRUE or a == b:
            return TRUE
        if a == TRUE:
            return b
        return _tidy_node("not", [a]) if b == FALSE else (op, a, b)
    turned, odd = op == "<->", {}                    # xor: pairs that are the same cancel
    for part in _joined("xor", parts)[1:] if op == "xor" else parts:
        if part[0] == "not":
            part, turned = part[1], not turned
        if part[0] in ("true", "false"):
            turned ^= part == TRUE
        elif part in odd:
            del odd[part]
        else:
            odd[part] = True
    left = list(odd)
    if not left:
        return TRUE if turned else FALSE
    if len(left) == 1:
        return _tidy_node("not", left) if turned else left[0]
    if op == "<->":
        return ("<->", *left) if turned else ("xor", *left)
    return ("<->", *left) if turned and len(left) == 2 else ("not", ("xor", *left)) if turned else ("xor", *left)


def _size(tree):
    """How many names and operations it takes to write it."""
    if tree[0] in ("var", "true", "false"):
        return 1
    return sum(map(_size, tree[1:])) + max(1, len(tree) - 2)


def _shortest(tree):
    """A shorter statement with the same truth table."""
    tree = _tidy(tree)
    names = _names_in(tree)
    if not names:
        return tree
    if len(names) > _MOST_FOR_SHORTEST:
        return _tidy_node(tree[0], [_shortest(part) for part in tree[1:]])
    values, full = _columns(names)
    table = _value(tree, values, full)
    if table in (0, full):
        return TRUE if table else FALSE
    ors = _tree_of(_cover(table, len(names)), names, "and")
    opposite = _cover(full ^ table, len(names))
    ands = _tree_of({frozenset(x ^ 1 for x in c) for c in opposite}, names)
    return min([tree, ors, ands], key=_size)          # the first one, if they are equally long


def _cover(table, count):
    """A few products of literals that together are true in just the cases of the table.

    This is the method of Quine and McCluskey: join cases that differ in one variable for as long as
    that works, then pick products until every case is there."""
    cases = [m for m in range(1 << count) if table >> m & 1]
    primes, level = [], {(m, 0) for m in cases}       # (the values, the variables that don't matter)
    while level:
        joined, used = set(), set()
        for m, free in level:
            for i in range(count):
                bit = 1 << i
                if not (m | free) & bit and (m | bit, free) in level:
                    joined.add((m, free | bit))
                    used.update([(m, free), (m | bit, free)])
        primes.extend(level - used)
        level = joined
    primes.sort(key=lambda p: (-bin(p[1]).count("1"), p))

    covers = [sum(1 << k for k, m in enumerate(cases) if m & ~free == value) for value, free in primes]
    chosen, left = [], (1 << len(cases)) - 1
    for k in range(len(cases)):                       # the products that are the only one for a case
        having = [j for j, c in enumerate(covers) if c >> k & 1]
        if len(having) == 1 and having[0] not in chosen:
            chosen.append(having[0])
            left &= ~covers[having[0]]
    chosen += _fewest(covers, left, [count - bin(free).count("1") for _, free in primes])
    return {frozenset(2 * i + (not primes[j][0] >> i & 1) for i in range(count) if not primes[j][1] >> i & 1)
            for j in chosen}


def _fewest(covers, left, literals):
    """Which covers to take so that all of left is there, as short as a short search can find."""
    best, tries = [None, None], 0

    def search(left, chosen, price):
        nonlocal best, tries
        if best[0] is not None and price >= best[0]:
            return
        if not left:
            best = [price, chosen]
            return
        tries += 1
        if tries > 2000 and best[0] is not None:
            return
        low = left & -left                            # a case that still needs one
        having = [j for j, c in enumerate(covers) if c & low]
        having.sort(key=lambda j: (-bin(covers[j] & left).count("1"), literals[j]))
        for j in having:
            search(left & ~covers[j], chosen + [j], price + 2 * literals[j])

    search(left, [], 0)
    return best[1]
