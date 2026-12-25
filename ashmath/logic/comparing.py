"""When two structures are the same up to names, and which formulas can tell them apart."""

from itertools import product


def _graph(structure):
    """The constants of a structure, and everything else as sets of tuples of places in its list."""
    place = {x: i for i, x in enumerate(structure.items)}
    constants, relations = {}, {}
    for name, value in structure.tables().items():
        if isinstance(value, dict):                   # f(a, b) = c is the tuple (a, b, c)
            for inputs, out in value.items():
                key = name, "operation", len(inputs)
                relations.setdefault(key, set()).add(tuple(place[x] for x in inputs) + (place[out],))
        elif isinstance(value, set):
            relations[name, "relation"] = {tuple(place[x] for x in t) for t in value}
        else:
            constants[name] = place[value[0]]
    return constants, {name: tuples for name, tuples in relations.items() if tuples}


def _kinds(count, constants, relations):
    """A number for each thing that no isomorphism can change."""
    kinds = [hash(tuple(sorted(name for name, c in constants.items() if c == i))) for i in range(count)]
    while True:
        found = [[] for _ in range(count)]
        for name, tuples in relations.items():
            for t in tuples:
                seen = hash((name, tuple(kinds[i] for i in t)))
                for k, i in enumerate(t):
                    found[i].append((seen, k))
        new = [hash((kinds[i], tuple(sorted(found[i])))) for i in range(count)]
        if len(set(new)) == len(set(kinds)):
            return new
        kinds = new


def _isomorphisms(ours, theirs):
    """All ways to take one structure to another, each as a dict."""
    n = len(ours.items)
    (constants, relations), (constants_2, relations_2) = _graph(ours), _graph(theirs)
    if n != len(theirs.items) or constants.keys() != constants_2.keys() or relations.keys() != relations_2.keys() \
            or any(len(tuples) != len(relations_2[name]) for name, tuples in relations.items()):
        return
    kinds, kinds_2 = _kinds(n, constants, relations), _kinds(n, constants_2, relations_2)
    if sorted(kinds) != sorted(kinds_2):
        return
    order = sorted(range(n), key=lambda i: (kinds.count(kinds[i]), kinds[i]))
    when = {i: k for k, i in enumerate(order)}
    checks = [[] for _ in range(n)]                   # the tuples to look at once thing k has its place
    for name, tuples in relations.items():
        for t in tuples:
            if t:
                checks[max(when[i] for i in t)].append((t, relations_2[name]))
    if any((() in tuples) != (() in relations_2[name]) for name, tuples in relations.items()):
        return
    to, used = [None] * n, [False] * n
    options = [iter(range(n))]
    while options:
        k = len(options) - 1
        i = order[k]
        if to[i] is not None:
            used[to[i]], to[i] = False, None
        for j in options[-1]:
            if used[j] or kinds[i] != kinds_2[j]:
                continue
            to[i] = j
            # Both have as many tuples, so it is enough that each of ours goes to one of theirs.
            if all(tuple(to[m] for m in t) in others for t, others in checks[k]):
                used[j] = True
                if k + 1 == n:
                    yield {ours.items[m]: theirs.items[to[m]] for m in range(n)}
                    used[j], to[i] = False, None
                    continue
                options.append(iter(range(n)))
                break
            to[i] = None
        else:
            options.pop()


def _rounds(ours, theirs):
    """How many "for all" and "there exists" inside each other it takes to tell two structures apart.

    This is the game of Ehrenfeucht and Fraïssé. After k rounds the type of some chosen things is the set of
    types that they can have with one more thing chosen, after k - 1 rounds."""
    graphs = [_graph(ours), _graph(theirs)]
    if graphs[0][0].keys() != graphs[1][0].keys():
        raise ValueError("the structures have different constants")
    names = sorted(set(graphs[0][1]) | set(graphs[1][1]), key=repr)
    numbers, known = {}, {}                           # each type gets a number

    def number(what):
        return numbers.setdefault(what, len(numbers))

    def basic(side, chosen):
        relations = graphs[side][1]
        first, facts = {}, []
        for k, i in enumerate(chosen):
            first.setdefault(i, k)
        facts.append(tuple(first[i] for i in chosen))
        for name in names:
            tuples = relations.get(name, ())
            size = len(next(iter(tuples or graphs[1 - side][1].get(name, ())), ()))
            facts.append(tuple(sorted(t for t in product(first.values(), repeat=size)
                                      if tuple(chosen[k] for k in t) in tuples)))
        return number(("basic", *facts))

    def kind(side, chosen, rounds):
        key = side, chosen, rounds
        if key not in known:
            if not rounds:
                known[key] = basic(side, chosen)
            else:
                count = len((ours, theirs)[side].items)
                known[key] = number(frozenset(kind(side, chosen + (i,), rounds - 1) for i in range(count)))
        return known[key]
    start = [tuple(constants[name] for name in sorted(constants)) for constants, _ in graphs]
    rounds = 0
    while kind(0, start[0], rounds) == kind(1, start[1], rounds):
        rounds += 1
    return rounds
