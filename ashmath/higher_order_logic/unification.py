"""Huet's unification: functions and things that make two terms the same."""

from itertools import count

from ..automata_theory.words import _count
from ..type_theory.system_f import _Name
from .terms import _constants, _moved, _put, _Reader, _read_type, _simple, _split, _type_of, _with, HigherOrderTerm

__all__ = ["higher_order_unify"]

_NUMBERS = count(1)
_FAR = 10**9


class _Meta:
    """Something that is looked for. Only new names up to its level can be in it, because it was there before the others."""

    __slots__ = ("name", "type", "level", "value")

    def __init__(self, type, level=0, name=None):
        self.name, self.type, self.level, self.value = name or f"m{next(_NUMBERS)}", type, level, None


class _New(str):
    """The name of something that was made on the way, with a level that says when."""

    __slots__ = ("level",)

    def __new__(cls, name, level):
        new = str.__new__(cls, name)
        new.level = level
        return new

    def __getnewargs__(self):
        return str(self), self.level


def _level(name):
    return name.level if isinstance(name, _New) else 0


def _types(type):
    """The types of the inputs, and of the result."""
    inputs = []
    while isinstance(type, tuple):
        inputs.append(type[0])
        type = type[1]
    return inputs, type


def _function(types, body):
    for type in reversed(types):
        body = ("lam", _Name("x"), type, body)
    return body


class _Clash(Exception):
    """This can't be solved."""


class _Unsure(Exception):
    """This needs to be solved in another way."""


class _Solver:
    """Finds values for metas. trail has those that got one, so that it can be taken back."""

    def __init__(self):
        self.trail, self.stopped = [], False

    def bind(self, m, value):
        m.value = value
        self.trail.append(m)

    def back_to(self, mark):
        while len(self.trail) > mark:
            self.trail.pop().value = None

    def solve(self, pairs, budget):
        """A generator. Each time it stops, the metas have values that make the two terms of all pairs the same."""
        mark = len(self.trail)
        try:
            left = self.simplify(list(pairs))
        except _Clash:
            self.back_to(mark)
            return
        hard = next(((s, t) for s, t in left if _split(t)[0][0] != "meta"), None)
        if hard is None:
            for s, t in left:                              # both are free to choose: the same constant function will do
                s, t = _simple(s), _simple(t)
                if s != t:
                    self.constant([_split(s)[0][1], _split(t)[0][1]])
            yield
        elif budget <= 0:
            self.stopped = True
        else:
            here = len(self.trail)
            for m, value in self.options(*hard):
                self.bind(m, value)
                yield from self.solve(left, budget - 1)
                self.back_to(here)
        self.back_to(mark)

    def constant(self, metas):
        open = [m for m in dict.fromkeys(metas) if m.value is None]
        new = ("meta", _Meta(_types(metas[0].type)[1], min(m.level for m in metas)))
        for m in open:
            self.bind(m, _function(_types(m.type)[0], new))

    def options(self, s, t):
        """What the meta in front of s can be, when t has a constant in front."""
        (_, m), _ = _split(s)
        head, _ = _split(t)
        types, result = _types(m.type)
        n = len(types)
        inputs = [("bound", n - 1 - k) for k in range(n)]

        def filled(f, wanted):
            return _function(types, _with(f, [_with(("meta", _Meta(_arrows(types, type), m.level)), inputs) for type in wanted]))
        for k, type in enumerate(types):                   # it gives back one of its inputs
            wanted, end = _types(type)
            if end == result:
                yield m, filled(inputs[k], wanted)
        if _level(head[1]) <= m.level:                     # or it starts like t
            yield m, filled(head, _types(head[2])[0])

    def simplify(self, pairs):
        """Do all that has only one way. What is left starts with a meta on the left."""
        left, changed = [], True
        while changed:
            changed = False
            pairs += left
            left = []
            while pairs:
                s, t = map(_simple, pairs.pop())
                if s == t:
                    continue
                type = _quick_type(s)
                if isinstance(type, tuple):
                    x = ("const", _New(f"#{next(_NUMBERS)}", _FAR), type[0])
                    pairs.append((_applied(s, x), _applied(t, x)))
                    continue
                (head, a), (other, b) = _split(s), _split(t)
                if head[0] != "meta" and other[0] != "meta":
                    if head != other or len(a) != len(b):
                        raise _Clash
                    pairs += zip(a, b)
                elif self.direct(head, a, other, b, t) or self.direct(other, b, head, a, s):
                    changed = True
                else:
                    left.append((s, t) if head[0] == "meta" else (t, s))
        return left

    def direct(self, head, inputs, other, more, t):
        """Solve head(inputs) = t if the inputs are different bound names, which leaves only one best answer."""
        if head[0] != "meta" or not _all_bound(inputs, head[1].level):
            return False
        m = head[1]
        if other[0] == "meta" and _all_bound(more) and _all_bound(inputs):
            n = other[1]
            if m is n:                                     # it can't depend on inputs that differ
                same = [k for k, (x, y) in enumerate(zip(inputs, more)) if x == y]
                self.share([(m, same)], [inputs[k][2] for k in same], m.type, m.level)
            else:
                same = [x for x in inputs if x in more]
                self.share([(m, [inputs.index(x) for x in same]), (n, [more.index(x) for x in same])], [x[2] for x in same], m.type,
                           min(m.level, n.level))
            return True
        place, mark = {x[1]: k for k, x in enumerate(inputs)}, len(self.trail)

        def of(t, depth, sure, inside=None):
            """inside says if t is in something that m can't get from its inputs. Then m can't be in there, as it would have no end."""
            op = t[0]
            if op == "const":
                if t[1] in place and isinstance(t[1], _New):
                    return ("bound", depth + len(inputs) - 1 - place[t[1]])
                if _level(t[1]) > m.level:
                    raise _Clash if sure else _Unsure
                return t
            if op == "meta":
                n = t[1]
                if n is m:
                    raise _Clash if inside else _Unsure
                if n.level > m.level:
                    if not sure:
                        raise _Unsure
                    new = ("meta", _Meta(n.type, m.level))
                    self.bind(n, new)
                    return new
                return t
            if op == "lam":
                return (op, t[1], t[2], of(t[3], depth + 1, sure, inside))
            if op == "app":
                h, some = _split(t)
                inner = sure and h[0] != "meta"
                inside = inner and inside is not False and not (h[0] == "const" and h[1] in place)
                return _with(of(h, depth, sure), [of(x, depth, inner, inside) for x in some])
            return t
        try:
            value = of(t, 0, True)
        except _Unsure:
            self.back_to(mark)
            return False
        self.bind(m, _function([x[2] for x in inputs], value))
        return True

    def share(self, metas, types, type, level):
        """Both become the same new function of only some of their inputs."""
        new = ("meta", _Meta(_arrows(types, _types(type)[1]), level))
        for m, kept in metas:
            all_types = _types(m.type)[0]
            self.bind(m, _function(all_types, _with(new, [("bound", len(all_types) - 1 - k) for k in kept])))


def _all_bound(inputs, level=_FAR - 1):
    """Are these different names that nothing with this level knows by itself?"""
    return all(x[0] == "const" and _level(x[1]) > level for x in inputs) and len({x[1] for x in inputs}) == len(inputs)


def _arrows(types, result):
    for type in reversed(types):
        result = (type, result)
    return result


def _quick_type(t):
    """The type of a term in normal form whose parts fit."""
    if t[0] == "lam":
        return (t[2], None)
    head, inputs = _split(t)
    type = head[1].type if head[0] == "meta" else head[2]
    for _ in inputs:
        type = type[1]
    return type


def _applied(f, x):
    return _put(f[3], x) if f[0] == "lam" else ("app", f, x)


def _open_metas(t):
    found, todo = {}, [t]
    while todo:
        t = todo.pop()
        if t[0] == "meta":
            found[t[1]] = None
        elif t[0] == "lam":
            todo.append(t[3])
        elif t[0] == "app":
            todo += [t[2], t[1]]
    return list(found)


def _with_names(t, names):
    """Names such as ?F in place of metas."""
    op = t[0]
    if op == "meta":
        return ("const", names[t[1]], t[1].type)
    if op == "lam":
        return (op, t[1], t[2], _with_names(t[3], names))
    return (op, _with_names(t[1], names), _with_names(t[2], names)) if op == "app" else t


def _spelled_out(t, type):
    """A function as \\x. f x and not only f, with all its inputs."""
    if isinstance(type, str):
        return t
    if t[0] == "lam":
        return (*t[:3], _spelled_out(t[3], type[1]))
    return ("lam", _Name("x"), type[0], _spelled_out(("app", _moved(t, 1), ("bound", 0)), type[1]))


def higher_order_unify(s, t, types=None, most=10, depth=8):
    r"""What can stand for the names with a question mark so that two terms become the same, also functions.

    Parameters
    ----------
    s, t : str
        The two terms, written as a HigherOrderTerm. What is looked for has names such as ``?x`` and ``?F``.
    types : dict, optional
        The types of names, such as ``{"?F": "i -> i"}``. All others are found from how they are used.
    most : int
        How many answers to look for.
    depth : int
        How many times to guess on the way to an answer.

    Returns
    -------
    list of dict, or None
        Each answer has a HigherOrderTerm for each name. An empty list means that there is none for sure. None means that none was found, but
        with a greater depth there could be one. What is still free in an answer has names such as ``?1``.

    See Also
    --------
    HigherOrderTerm : How to write terms.
    HigherOrderLogic : Uses this to find proofs.
    RewriteSystem : Works with equations between first-order terms.

    Notes
    -----
    The terms must become the same when they are worked out. There can be several answers that have nothing to do with each other, or endlessly many, and no
    method can always find out if there is one. This is Huet's method: a function gives back one of its inputs, or starts like the other term, and its
    parts are looked for again. If each unknown function only gets different bound names, as in ``\x y. ?F x y``, there is at most one best answer, which is found
    directly (Miller's patterns).

    If at the end both sides start with something unknown, they get the same constant value. This is an answer, but not always the only one.

    Examples
    --------
    Which functions give ``g a a`` for a?

    >>> for answer in higher_order_unify("?F a", "g a a"):
    ...     print(answer["?F"])
    \x : i. g x x
    \x : i. g a x
    \x : i. g x a
    \x : i. g a a
    >>> higher_order_unify(r"\x. ?F x", r"\x. f (g x)")
    [{'?F': HigherOrderTerm('\\x : i. f (g x)')}]
    >>> higher_order_unify("?x", "f ?x")
    []
    """
    _count(most, "most", 1)
    _count(depth, "depth")
    known = {name: _read_type(type) for name, type in (types or {}).items()}
    tree = _Reader(f"({s}) = ({t})", known).all()[0]
    metas = {name: _Meta(type, name=name[1:]) for name, type in _constants(tree) if name.startswith("?")}

    def of(t):
        op = t[0]
        if op == "const" and t[1] in metas:
            return ("meta", metas[t[1]])
        if op == "lam":
            return (op, t[1], t[2], of(t[3]))
        return (op, of(t[1]), of(t[2])) if op == "app" else t
    _, pair = _split(of(tree))
    found, solver = [], _Solver()
    for _ in solver.solve([tuple(pair)], depth):
        values = {name: _simple(("meta", m)) for name, m in metas.items()}
        names = {}
        for value in values.values():
            for m in _open_metas(value):
                if m not in names:
                    names[m] = f"?{m.name}" if m in metas.values() else f"?{len(names) + 1}"
        answer = {name: HigherOrderTerm._of(_spelled_out(_with_names(value, names), metas[name].type)) for name, value in values.items()}
        if answer not in found:
            found.append(answer)
            if len(found) == most:
                break
    solver.back_to(0)
    return None if not found and solver.stopped else found
