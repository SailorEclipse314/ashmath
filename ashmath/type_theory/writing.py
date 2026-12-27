"""Terms of type theory as text."""

__all__ = []

_SIGNS = {"Equal": "=", "Sum": "+", "Pair": "*"}
_NUMBER_SIGNS = {"plus": "+", "times": "*"}
_ANY = 10**6                # the level of what a rec makes, before the kernel finds it
_STRENGTH = {"=": 2, "+": 3, "*": 4}


def _uses(term, k=0):
    """Is the variable k used?"""
    kind = term[0]
    if kind == "var":
        return term[1] == k
    if kind == "app":
        return _uses(term[1], k) or _uses(term[2], k)
    return kind in ("pi", "lam") and (_uses(term[3], k) or _uses(term[4], k + 1))


def _names_used(term, names, inner=0):
    """The names of constants and of variables from outside that a text of the term may have."""
    kind = term[0]
    if kind == "var":
        return {names[-1 - (term[1] - inner)]} if term[1] >= inner else set()
    if kind == "const":
        return {term[1]}
    if kind == "app":
        return _names_used(term[1], names, inner) | _names_used(term[2], names, inner)
    if kind in ("pi", "lam"):
        return _names_used(term[3], names, inner) | _names_used(term[4], names, inner + 1)
    return set()


def _fresh(name, body, names):
    """A name for a new variable that means nothing else in the body."""
    used = _names_used(body, names, 1)
    name = "x" if name == "_" else name
    while name in used:
        name += "'"
    return name


def _raised_name(name, up):
    return f"{name}^{up}" if up else name


def _write(term, names=(), strength=0):
    """strength is 0 for anything, 1 where an arrow needs brackets, 2 to 4 inside of = + *, and 5 and 6 for a function and its input."""
    names = list(names)
    text, own = _written(term, names)
    return f"({text})" if own < strength else text


def _written(term, names):
    """The text of a term, and how strong what joins it is."""
    kind = term[0]
    if kind == "var":
        return names[-1 - term[1]], 9
    if kind == "const":
        return _raised_name(term[1], term[2]), 9
    if kind == "num":
        return str(term[1]), 9
    if kind == "type":
        return ("Type", 9) if not term[1] or term[1] >= _ANY else (f"Type {term[1]}", 5)
    if kind == "meta":
        return "_", 9
    if kind == "lam":
        inputs = []
        while term[0] == "lam":
            name = _fresh(term[1], term[4], names) if _uses(term[4]) else "_"
            inputs.append(f"{{{name}}}" if term[2] else name)
            names, term = names + [name], term[4]
        return f"\\{' '.join(inputs)}. {_write(term, names)}", 0
    if kind == "pi":
        return _arrow(term, names)
    inputs = []
    while term[0] == "app":
        if not term[3]:
            inputs.append(term[2])
        term = term[1]
    if term[0] == "meta":
        return "_", 9
    inputs.reverse()
    name = term[1] if term[0] == "const" else None
    if len(inputs) == 2 and name in _SIGNS and not (name == "Pair" and inputs[1][0] != "lam"):
        sign = _SIGNS[name]
        own = _STRENGTH[sign]
        if name == "Pair":
            _, x, _, a, body = inputs[1]
            if _uses(body):
                x = _fresh(x, body, names)
                return f"({x} : {_write(inputs[0], names)}) * {_write(body, names + [x], own)}", own
            return f"{_write(inputs[0], names, own + 1)} * {_write(body, names + ['_'], own)}", own
        return f"{_write(inputs[0], names, own + 1)} {sign} {_write(inputs[1], names, own + (sign == '='))}", own
    if len(inputs) == 2 and name in _NUMBER_SIGNS and not term[2]:
        sign = _NUMBER_SIGNS[name]
        own = _STRENGTH[sign]
        return f"{_write(inputs[0], names, own + 1)} {sign} {_write(inputs[1], names, own)}", own
    head = _write(term, names, 5)
    if not inputs:
        return head, 9
    return " ".join([head] + [_write(x, names, 6) for x in inputs]), 5


def _arrow(term, names):
    """Arrows, with neighbors of the same type in one bracket."""
    groups = []                                     # (names, hidden, text of the type)
    while term[0] == "pi" and (term[2] or _uses(term[4])):
        _, name, hidden, a, body = term
        name, text = _fresh(name, body, names), _write(a, names)
        if name in names[len(names) - sum(len(g[0]) for g in groups):]:
            name += "'"
        if groups and groups[-1][1:] == [hidden, text] and not any(x in text.split() for x in groups[-1][0]):
            groups[-1][0].append(name)
        else:
            groups.append([[name], hidden, text])
        names, term = names + [name], body
    start = " ".join(f"{'{' if h else '('}{' '.join(some)} : {text}{'}' if h else ')'}" for some, h, text in groups)
    if term[0] == "pi" and not groups:
        return f"{_write(term[3], names, 2)} -> {_write(term[4], names + ['_'])}", 1
    return f"{start} -> {_write(term, names)}", 1
