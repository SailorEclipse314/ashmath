"""Turns what was read into terms, and finds what was left out: types of inputs, hidden inputs and holes."""

from .kernel import _around
from .values import _Stuck, _variable, TypingError
from .writing import _ANY, _write

__all__ = []


class _Around:
    """The variables around a place: their names and types."""

    def __init__(self, names=(), types=()):
        self.names, self.types = names, types

    def __len__(self):
        return len(self.names)

    def with_(self, name, type):
        return _Around(self.names + (name,), self.types + (type,))


class _Filler:
    """infer and check go through a text and give a term. Where something is missing, they put a thing to be found, which gets its value
    when two types must be the same. In the end everything is checked again by the kernel, so nothing here has to be trusted."""

    def __init__(self, values):
        self.values = values

    # ----- small things -----

    def value(self, term, around):
        return self.values.value(term, _around(len(around)))

    def text(self, value, around):
        return _write(self.values.term(value, len(around)), around.names)

    def missing(self, type, around):
        """A new thing to be found, with this type."""
        values, depth = self.values, len(around)

        def whole():
            term = values.term(type, depth)
            for k in range(depth - 1, -1, -1):
                term = ("pi", around.names[k], False, values.term(around.types[k], k), term)
            return values.value(term)
        term = ("meta", values.new(whole, depth))
        for k in range(depth):
            term = ("app", term, ("var", depth - 1 - k), False)
        return term

    def missing_type(self, around):
        return self.missing(("type", 0), around)

    def is_type_kind(self, v):
        v = self.values.open(v)
        return isinstance(v, tuple) and v[0] == "type"

    def is_nat(self, v):
        v = self.values.open(v)
        return isinstance(v, _Stuck) and v.head[:2] == ("const", "Nat")

    def level_of(self, a, around):
        """The n for a value that is a type in Type n. If it isn't clear yet, 0."""
        v = self.values
        a = v.open(a, False)
        if isinstance(a, tuple):
            if a[0] == "type":
                return a[1] + 1
            if a[0] != "pi":
                return 0
            return max(self.level_of(a[3], around), self.level_of(a[4](_variable(len(around))), around.with_("x", a[3])))
        head = a.head
        if head[0] == "level":
            kind = around.types[head[1]]
        elif head[0] == "meta":
            kind = v.kinds[head[1]]()
        elif v.names[head[1]].kind == "rec":
            opened = v.open(a)
            return 0 if isinstance(opened, _Stuck) and opened.head == head else self.level_of(opened, around)
        else:
            kind = v.type_of_name(head[1], head[2])
        for x, _ in a.inputs:
            kind = v.open(kind)
            if not isinstance(kind, tuple) or kind[0] != "pi":
                return 0
            kind = kind[4](x)
        kind = v.open(kind)
        return kind[1] if isinstance(kind, tuple) and kind[0] == "type" else 0

    def need_same(self, found, wanted, around, tree_text):
        if not self.values.same(found, wanted, len(around), below=True):
            raise TypingError(f"{tree_text()} has the type {self.text(found, around)}, but {self.text(wanted, around)} is needed")

    # ----- the two ways -----

    def type(self, tree, around):
        """The term for something that must be a type."""
        term, kind = self.infer(tree, around)
        opened = self.values.open(kind)
        if isinstance(opened, _Stuck) and opened.head[0] == "meta":
            self.values.same(opened, ("type", 0), len(around))
            opened = self.values.open(kind)
        if not isinstance(opened, tuple) or opened[0] != "type":
            raise TypingError(f"{_write(term, around.names)} has the type {self.text(kind, around)}, so it isn't a type")
        return term

    def check(self, tree, wanted, around):
        """The term for something that must have this type."""
        values, kind = self.values, tree[0]
        goal = values.open(wanted)
        is_pi = isinstance(goal, tuple) and goal[0] == "pi"
        if kind == "hole":
            return self.missing(wanted, around)
        if is_pi and goal[2] and not (kind == "lam" and tree[1][0][1]):               # a hidden input that the text leaves out
            _, name, _, a, b = goal
            body = self.check(tree, b(_variable(len(around))), around.with_(name + " ", a))       # the text can't name it
            return ("lam", name, True, values.term(a, len(around)), body)
        if kind == "lam" and is_pi:
            (name, hidden, own), *more = tree[1]
            _, _, needed, a, b = goal
            if hidden != needed:
                raise TypingError(f"the input {name} should be {'hidden, as {' + name + '}' if needed else 'without curly brackets'}")
            if own is not None:
                own = self.type(own, around)
                if not values.same(a, self.value(own, around), len(around)):
                    raise TypingError(f"the input {name} has the type {_write(own, around.names)}, but {self.text(a, around)} is needed")
            body = ("lam", more, tree[2]) if more else tree[2]
            body = self.check(body, b(_variable(len(around))), around.with_(name, a))
            return ("lam", name, hidden, values.term(a, len(around)), body)
        if kind == "lam" and not (isinstance(goal, _Stuck) and goal.head[0] == "meta"):
            raise TypingError(f"a function was given, but {self.text(wanted, around)} is needed")
        term, found = self.infer(tree, around, wanted)
        term, found = self.fill_hidden(term, found, around)
        self.need_same(found, wanted, around, lambda: _write(term, around.names))
        return term

    def fill_hidden(self, term, kind, around):
        while True:
            opened = self.values.open(kind)
            if not isinstance(opened, tuple) or opened[0] != "pi" or not opened[2]:
                return term, kind
            x = self.missing(opened[3], around)
            term, kind = ("app", term, x, True), opened[4](self.value(x, around))

    def infer(self, tree, around, wanted=None):
        """The term and its type. wanted is a type that it should have, if that is known, and only helps."""
        values, kind, depth = self.values, tree[0], len(around)
        if kind in ("name", "app"):
            return self.applied(tree, around, wanted)
        if kind == "type":
            return tree, ("type", tree[1] + 1)
        if kind == "num":
            return ("num", tree[1], 0), _Stuck(("const", "Nat", 0))
        if kind == "hole":
            a = self.value(self.missing_type(around), around)
            return self.missing(a, around), a
        if kind == "typed":
            a = self.value(self.type(tree[2], around), around)
            return self.check(tree[1], a, around), a
        if kind == "pi":
            _, name, hidden, a, b = tree
            a = self.type(a, around)
            inside = around.with_(name, self.value(a, around))
            term = ("pi", name, hidden, a, self.type(b, inside))
            return term, ("type", self.level_of(self.value(term, around), around))
        if kind == "lam":
            (name, hidden, a), *more = tree[1]
            a = self.type(a, around) if a is not None else self.missing_type(around)
            a_value = self.value(a, around)
            body, b = self.infer(("lam", more, tree[2]) if more else tree[2], around.with_(name, a_value))
            if not hidden:
                body, b = self.fill_hidden(body, b, around.with_(name, a_value)) if body[0] != "lam" else (body, b)
            b = values.term(b, depth + 1)
            return ("lam", name, hidden, a, body), (
                "pi", name, hidden, a_value, lambda x: values.value(b, _around(depth) + (x,)))
        if kind == "pair type":
            _, name, a, b = tree
            a = self.type(a, around)
            a_value = self.value(a, around)
            return self.pair_type(a, ("lam", name, False, a, self.type(b, around.with_(name, a_value))), around)
        return self.sign(tree, around, wanted)

    def pair_type(self, a, b, around):
        a_value = self.value(a, around)
        inside = around.with_("x", a_value)
        up = max(self.level_of(a_value, around), self.level_of(self.values.value(b[4], _around(len(inside))), inside))
        return ("app", ("app", ("const", "Pair", up), a, False), b, False), ("type", up)

    def sign(self, tree, around, wanted):
        """a = b, a + b and a * b. The last two are for numbers as well as types."""
        sign, one, other = tree
        if sign == "=":
            a, kind = self.infer(one, around)
            a, kind = self.fill_hidden(a, kind, around)
            opened = self.values.open(kind)
            if isinstance(opened, _Stuck) and opened.head[0] == "meta":           # the other side may say more
                b, kind = self.infer(other, around)
                b, kind = self.fill_hidden(b, kind, around)
                a = self.check(one, kind, around)
            else:
                b = self.check(other, kind, around)
            up = self.level_of(kind, around)
            term = ("app", ("const", "Equal", up), self.values.term(kind, len(around)), True)
            return ("app", ("app", term, a, False), b, False), ("type", up)
        nat = _Stuck(("const", "Nat", 0))
        if wanted is not None and self.is_nat(wanted):
            a = self.check(one, nat, around)
        else:
            a, kind = self.infer(one, around)
            if not self.is_nat(kind):
                a = self.type(one, around)
                b = self.type(other, around)
                if sign == "*":
                    return self.pair_type(a, ("lam", "_", False, a, _moved_in(b)), around)
                up = max(self.level_of(self.value(x, around), around) for x in (a, b))
                return ("app", ("app", ("const", "Sum", up), a, False), b, False), ("type", up)
        b = self.check(other, nat, around)
        name = {"+": "plus", "*": "times"}[sign]
        if name not in self.values.names:
            raise TypingError(f"{sign} needs {name}")
        return ("app", ("app", ("const", name, 0), a, False), b, False), nat

    # ----- a function with inputs -----

    def head(self, tree, around):
        if tree[0] != "name":
            return self.infer(tree, around)
        _, name, up = tree
        if name in around.names and not up:
            k = around.names[::-1].index(name)
            return ("var", k), around.types[-1 - k]
        if name not in self.values.names:
            raise TypingError(f"there is nothing with the name {name}")
        entry = self.values.names[name]
        if entry.kind == "rec":                            # the kernel finds out which level it really is
            return ("const", name, up), self.values.type_of_rec(entry.about, up, _ANY)
        return ("const", name, up), self.values.type_of_name(name, up)

    def applied(self, tree, around, wanted):
        values, inputs = self.values, []
        while tree[0] == "app":
            inputs.append((tree[2], tree[3]))
            tree = tree[1]
        term, kind = self.head(tree, around)
        is_rec = 0                                         # how many inputs a rec has, without hidden ones
        if tree[0] == "name" and tree[1] not in around.names and values.names[tree[1]].kind == "rec":
            is_rec = len(values.names[tree[1]].about.constructors) + 2
        waiting = []                                       # (tree, type, the thing that stands for it)
        for x, hidden in inputs[::-1]:
            if not hidden:
                term, kind = self.fill_hidden(term, kind, around)
            opened = values.open(kind)
            if waiting and not (isinstance(opened, tuple) and opened[0] == "pi"):
                self.work_off(waiting, around, is_rec)     # the inputs so far may show that this is a function
                opened = values.open(kind)
                if not hidden:
                    term, kind = self.fill_hidden(term, kind, around)
                    opened = values.open(kind)
            if isinstance(opened, _Stuck) and opened.head[0] == "meta":
                a = self.missing_type(around)
                b = self.missing_type(around.with_("x", self.value(a, around)))
                function = ("pi", "x", hidden, self.value(a, around), lambda y, b=b: values.value(b, _around(len(around)) + (y,)))
                values.same(opened, function, len(around))
                opened = function
            if not isinstance(opened, tuple) or opened[0] != "pi" or opened[2] != hidden:
                raise TypingError(f"{_write(term, around.names)} has the type {self.text(kind, around)}, so it can't have "
                                  f"{'the hidden' if hidden else 'another'} input {_shown(x)}")
            place = self.missing(opened[3], around)
            waiting.append((x, opened[3], place))
            term, kind = ("app", term, place, hidden), opened[4](self.value(place, around))
        if wanted is not None and waiting and not is_rec:                 # what is needed can say what the inputs are
            goal = values.open(wanted)
            if not (isinstance(goal, tuple) and goal[0] == "pi" and goal[2]):
                before, end = (term, kind), None
                term, end = self.fill_hidden(term, kind, around)
                values.careful = True
                ok = values.attempt(lambda: values.same(end, wanted, len(around), below=True))
                values.careful = False
                if ok:
                    kind = end
                else:
                    term, kind = before
        self.work_off(waiting, around, is_rec)
        return term, kind

    def work_off(self, waiting, around, is_rec):
        """Check the inputs that wait. First come those that the types of others depend on. Functions come last, because then more is
        known about their inputs. For a rec the last input comes first, because it says what the parameters are, and then all others in
        order."""
        if is_rec:
            some = waiting[-1:] + waiting[:-1] if len(waiting) >= is_rec else list(waiting)
        else:
            needed = set().union(*(_missing_in(self.values.term(kind, len(around))) for _, kind, _ in waiting))
            some = sorted(waiting, key=lambda one: 0 if _missing_in(one[2]) & needed else 1 + (one[0][0] == "lam"))
        waiting.clear()
        for x, kind, place in some:
            if x[0] == "hole":
                continue
            term = self.check(x, kind, around)
            if not self.values.same(self.value(place, around), self.value(term, around), len(around)):
                raise TypingError(f"{_write(term, around.names)} can't be here, because it must be "
                                  f"{self.text(self.value(place, around), around)}")

    def finished(self, term):
        """The term with everything that was found."""
        term = self.values.term(self.values.value(term))
        if _missing_in(term):
            raise TypingError(f"something is missing that can't be worked out: the _ in {_write(term)}. Give more types, "
                              "such as \\(x : Nat). x")
        return term


def _moved_in(term, inner=0):
    """The term at a place with one more variable around it."""
    kind = term[0]
    if kind == "var":
        return ("var", term[1] + (term[1] >= inner))
    if kind == "app":
        return ("app", _moved_in(term[1], inner), _moved_in(term[2], inner), term[3])
    if kind in ("pi", "lam"):
        return (kind, term[1], term[2], _moved_in(term[3], inner), _moved_in(term[4], inner + 1))
    return term


def _missing_in(term):
    """The numbers of what is still to be found in a term."""
    if term[0] == "meta":
        return {term[1]}
    return set().union(*(_missing_in(part) for part in term[1:] if isinstance(part, tuple)))


def _shown(tree):
    """A short text for something that was read."""
    if tree[0] == "name":
        return tree[1]
    return str(tree[1]) if tree[0] == "num" else "after it"
