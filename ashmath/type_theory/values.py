"""Terms of type theory, what they become, and when two of them are the same."""

__all__ = []

# ---------------------------------------------------------------------------
# A term is a tuple:
#     ("var", k)                    the variable of the k-th λ or (x : A) around it, counted from inside and from 0
#     ("const", name, up)           something with a name. All its levels are raised by up
#     ("num", n, up)                succ (succ (... zero))
#     ("type", level)
#     ("pi", name, hidden, A, B)    (name : A) -> B, or {name : A} -> B if it is hidden
#     ("lam", name, hidden, A, body)
#     ("app", f, a, hidden)
#     ("meta", m)                   something that is still to be found (only while a text is read)
#
# To compare terms or to work them out, they become values. In a value, a function is a Python function, so that nothing has to be
# renamed. A value is ("type", level), ("num", n, up), ("pi", name, hidden, A, f), ("lam", name, hidden, a function that gives A, f), or
# Stuck: a head with inputs that isn't a function that could go on. The head can also be a name with a definition. It is only put in
# when that is needed, so that types stay short.
# ---------------------------------------------------------------------------


class TypingError(ValueError):
    """Says why a term has no type, or not the one it should have.

    See Also
    --------
    TypeTheory : Raises it.
    TypedProgram : So does this.

    Examples
    --------
    >>> try:
    ...     TypeTheory().type("succ Nat")
    ... except TypingError as error:
    ...     print(error)
    Nat has the type Type, but Nat is needed
    """

    def __init__(self, message):
        super().__init__(message)


class _Stuck:

    __slots__ = ("head", "inputs", "after")

    def __init__(self, head, inputs=()):
        self.head, self.inputs, self.after = head, inputs, None       # after: what it becomes, once that is known


def _raised(term, up):
    """The term with all levels raised."""
    if not up:
        return term
    kind = term[0]
    if kind == "type":
        return ("type", term[1] + up)
    if kind in ("const", "num"):
        return (kind, term[1], term[2] + up)
    if kind == "app":
        return ("app", _raised(term[1], up), _raised(term[2], up), term[3])
    if kind in ("pi", "lam"):
        return (kind, term[1], term[2], _raised(term[3], up), _raised(term[4], up))
    return term


class _Data:
    """A type with constructors. All terms are below the parameters, and the inputs of a constructor also below those before them."""

    def __init__(self, name, parameters, indices, level):
        self.name, self.parameters, self.indices, self.level = name, parameters, indices, level      # (name, hidden, type) each
        self.constructors = []                                          # their names


class _Constructor:

    def __init__(self, data, number, inputs, recursive, indices):
        self.data, self.number = data, number
        self.inputs = inputs                                            # (name, hidden, type)
        self.recursive = recursive                                      # for each input None, or (its own inputs, indices)
        self.indices = indices                                          # of the type of what it makes


class _Entry:
    """What a name stands for. kind is "definition", "assumption", "data", "constructor" or "rec"."""

    def __init__(self, kind, type=None, value=None, about=None):
        self.kind, self.type, self.value, self.about, self.values = kind, type, value, about, {}

    def __reduce__(self):                                               # values can't be pickled, but come back when they are needed
        return _Entry, (self.kind, self.type, self.value, self.about)


class _Values:
    """Everything with a name, and what is done with values."""

    def __init__(self, names):
        self.names = names
        # For each thing to be found: its value or None, its type, and how many inputs it has wherever it is used.
        self.found, self.kinds, self.least = [], [], []
        self.order, self.trying = [], 0               # the order in which they were found
        self.careful = False                          # find only what is clear

    # ----- from terms to values -----

    def value(self, term, around=()):
        kind = term[0]
        if kind == "var":
            return around[-1 - term[1]]
        if kind == "app":
            return self.put(self.value(term[1], around), self.value(term[2], around), term[3])
        if kind == "lam":
            _, name, hidden, a, body = term
            return ("lam", name, hidden, lambda: self.value(a, around), lambda x: self.value(body, around + (x,)))
        if kind == "pi":
            _, name, hidden, a, b = term
            return ("pi", name, hidden, self.value(a, around), lambda x: self.value(b, around + (x,)))
        return _Stuck(term) if kind in ("const", "meta") else term

    @staticmethod
    def put(f, x, hidden=False):
        """f with the input x."""
        if isinstance(f, _Stuck):
            return _Stuck(f.head, f.inputs + ((x, hidden),))
        return f[4](x)

    def put_all(self, f, inputs):
        for x, hidden in inputs:
            f = self.put(f, x, hidden)
        return f

    def type_of_name(self, name, up=0):
        """The type of a name as a value. For a rec it needs the level of what it makes: see type_of_rec."""
        entry = self.names[name]
        key = "type", up
        if key not in entry.values:
            entry.values[key] = self.value(_raised(entry.type, up))
        return entry.values[key]

    def open(self, v, unfold=True):
        """The value with its outside worked out: with what was found by now, and with unfold also with definitions and rec."""
        while isinstance(v, _Stuck):
            head = v.head
            if head[0] == "meta":
                if self.found[head[1]] is None:
                    return v
                v = self.put_all(self.found[head[1]], v.inputs)
                continue
            if not unfold or head[0] != "const":
                return v
            if v.after is not None:
                v = v.after
                continue
            entry, new = self.names[head[1]], None
            if entry.kind == "definition":
                key = "value", head[2]
                if key not in entry.values:
                    entry.values[key] = self.value(_raised(entry.value, head[2]))
                new = self.put_all(entry.values[key], v.inputs)
            elif entry.kind == "rec":
                new = self.recursion(entry.about, head, v.inputs)
            if new is None:
                return v
            if not self.trying:
                v.after = new
            v = new
        return v

    def built(self, v):
        """(constructor, its inputs) if the value is made by one, or None."""
        if isinstance(v, tuple) and v[0] == "num":
            if not v[1]:
                return "zero", ()
            return "succ", ((("num", v[1] - 1, v[2]), False),)
        if isinstance(v, _Stuck) and v.head[0] == "const" and self.names[v.head[1]].kind == "constructor":
            return v.head[1], v.inputs
        return None

    def recursion(self, data, head, inputs):
        """What rec becomes if its last input is made by a constructor, or None."""
        p, c = len(data.parameters), len(data.constructors)
        end = p + 1 + c + len(data.indices)
        if len(inputs) <= end:
            return None
        built = self.built(self.open(inputs[end][0]))
        if built is None:
            return None
        about, parts = self.names[built[0]].about, built[1][p:]
        new = self.put_all(inputs[p + 1 + about.number][0], parts)
        around, up = tuple(x for x, _ in inputs[:p]), head[2]
        for k, (x, _) in enumerate(parts):
            if about.recursive[k]:
                before = around + tuple(y for y, _ in parts[:k])
                new = self.put(new, self.below(about.recursive[k], x, before, up, lambda indices, y: self.put_all(
                    _Stuck(head, inputs[:p + 1 + c]), [*((i, True) for i in indices), (y, False)])))
        return self.put_all(new, inputs[end + 1:])

    def below(self, recursive, x, around, up, make, kind="lam"):
        """make(indices, x y1 y2 ...) as a function of y1, y2, ... for an input x whose type is (y1 : ...) -> ... -> data."""
        own, indices = recursive

        def go(k, x, around):
            if k == len(own):
                return make([self.value(_raised(i, up), around) for i in indices], x)
            name, hidden, a = own[k]
            a = _raised(a, up)
            return (kind, name, hidden, self.value(a, around) if kind == "pi" else lambda: self.value(a, around),
                    lambda y: go(k + 1, self.put(x, y, hidden), around + (y,)))
        return go(0, x, around)

    def type_of_rec(self, data, up, level):
        """The type of data.rec, if what it makes is in Type level."""
        def telescope(things, around, then, hidden=None):
            def go(k, around):
                if k == len(things):
                    return then(around)
                name, own, a = things[k]
                return ("pi", name, own if hidden is None else hidden, self.value(_raised(a, up), around),
                        lambda x: go(k + 1, around + (x,)))
            return go(0, around)

        def whole(around, hidden=False):
            """The data with its parameters and indices."""
            return self.put_all(_Stuck(("const", data.name, up)), [(x, h) for x, (_, h, _) in zip(
                around, data.parameters + data.indices)])
        p = len(data.parameters)

        def with_parameters(around):
            goal = telescope(data.indices, around, lambda all_: (
                "pi", "x", False, whole(all_), lambda _: ("type", level)), hidden=False)
            return ("pi", "P", False, goal, lambda P: cases(around, P, 0))

        def made(P, indices, x):
            return self.put(self.put_all(P, [(i, False) for i in indices]), x)

        def cases(around, P, k):
            if k == len(data.constructors):
                return telescope(data.indices, around, lambda all_: (
                    "pi", "x", False, whole(all_), lambda x: made(P, all_[p:], x)), hidden=True)
            name = data.constructors[k]
            about = self.names[name].about

            def after_inputs(all_):
                inputs = [(x, True) for x in around] + [(x, h) for x, (_, h, _) in zip(all_[p:], about.inputs)]
                x = self.put_all(_Stuck(("const", name, up)), inputs)
                end = made(P, [self.value(_raised(i, up), all_) for i in about.indices], x)
                for j in range(len(about.inputs) - 1, -1, -1):
                    if about.recursive[j]:
                        known = self.below(about.recursive[j], all_[p + j], all_[:p + j], up, lambda i, y: made(P, i, y), "pi")
                        end = ("pi", "h", False, known, lambda _, end=end: end)
                return end
            return ("pi", name, False, telescope(about.inputs, around, after_inputs), lambda _: cases(around, P, k + 1))
        return telescope(data.parameters, (), with_parameters, hidden=True)

    # ----- from values to terms -----

    def term(self, v, depth=0, unfold=False):
        """The term of a value with so many variables around it. With unfold everything is worked out."""
        more = 0
        while True:                                                     # numbers don't need a call for each succ
            v = self.open(v, unfold)
            if isinstance(v, _Stuck) and v.head[:2] == ("const", "succ") and len(v.inputs) == 1:
                up, v, more = v.head[2], v.inputs[0][0], more + 1
                continue
            break
        term = self.plain_term(v, depth, unfold)
        if term[:2] == ("const", "zero"):
            term = ("num", 0, term[2])
        if term[0] == "num":
            return ("num", term[1] + more, term[2])
        for _ in range(more):
            term = ("app", ("const", "succ", up), term, False)
        return term

    def plain_term(self, v, depth, unfold):
        if isinstance(v, _Stuck):
            term = v.head
            if term[0] == "level":
                term = ("var", depth - 1 - term[1])
            for x, hidden in v.inputs:
                term = ("app", term, self.term(x, depth, unfold), hidden)
            return term
        if v[0] in ("type", "num"):
            return v
        kind, name, hidden, a, f = v
        return (kind, name, hidden, self.term(a() if kind == "lam" else a, depth, unfold),
                self.term(f(_variable(depth)), depth + 1, unfold))

    # ----- the same? -----

    def same(self, a, b, depth, below=False):
        """Are two values the same, once everything is worked out? With below, a may also be a type that is in all places where b
        is: Type is part of Type 1. If something is still to be found, this finds what makes them the same, if that is clear."""
        a, b = self.open(a, False), self.open(b, False)
        if a is b:
            return True
        if isinstance(a, _Stuck) and isinstance(b, _Stuck) and a.head == b.head and len(a.inputs) == len(b.inputs):
            if a.head[0] == "meta":
                return self.find(a, b, depth)
            if a.head[0] != "const" or self.names[a.head[1]].kind not in ("definition", "rec"):
                return self.same_inputs(a, b, depth)
            if self.attempt(lambda: self.same_inputs(a, b, depth)):
                return True
        for x, y in ((a, b), (b, a)):
            if isinstance(x, _Stuck) and x.head[0] == "meta":
                return self.find(x, y, depth)
        a, b = self.open(a), self.open(b)
        if any(isinstance(x, _Stuck) and x.head[0] == "meta" for x in (a, b)):
            return self.same(a, b, depth, below)
        kinds = [x[0] if isinstance(x, tuple) else "" for x in (a, b)]
        if "lam" in kinds:                                              # f is \x. f x
            x = _variable(depth)
            hidden = (a if kinds[0] == "lam" else b)[2]
            return all(k in ("lam", "") for k in kinds) and self.same(self.put(a, x, hidden), self.put(b, x, hidden), depth + 1)
        if kinds == ["type", "type"]:
            return a[1] <= b[1] if below else a[1] == b[1]
        if kinds == ["pi", "pi"]:
            x = _variable(depth)
            return a[2] == b[2] and self.same(a[3], b[3], depth) and self.same(a[4](x), b[4](x), depth + 1, below)
        while "num" in kinds:                                           # with a loop, so that large numbers are no problem
            if kinds == ["num", "num"]:
                return a == b
            one, two = self.built(a), self.built(b)
            if not one or not two or one[0] != two[0] or not one[1]:
                return bool(one and two) and one[0] == two[0]
            a, b = (self.open(x[1][0][0]) for x in (one, two))
            kinds = [x[0] if isinstance(x, tuple) else "" for x in (a, b)]
            if any(isinstance(x, _Stuck) and x.head[0] == "meta" for x in (a, b)):
                return self.same(a, b, depth)
        if kinds != ["", ""] or a.head != b.head or len(a.inputs) != len(b.inputs):
            return False
        return self.same_inputs(a, b, depth)

    def same_inputs(self, a, b, depth):
        return all(self.same(x, y, depth) for (x, _), (y, _) in zip(a.inputs, b.inputs))

    def attempt(self, work):
        """Do something that finds things, and forget what it found if it fails."""
        before = len(self.order)
        self.trying += 1
        ok = work()
        self.trying -= 1
        if not ok:
            for m in self.order[before:]:
                self.found[m] = None
            del self.order[before:]
        return ok

    # ----- what is still to be found -----

    def new(self, type, inputs):
        """Something to be found. type is a function that gives its type, with the variables that it can use as inputs."""
        self.least.append(inputs)
        self.found.append(None)
        self.kinds.append(type)
        return len(self.found) - 1

    def set(self, m, term):
        self.found[m] = self.value(term)
        self.order.append(m)

    def find(self, x, other, depth):
        """Make the thing x equal to the other value. Its inputs should be variables, and then there is only one way. For an input
        that isn't one, this tries a value that doesn't depend on it. A wrong try does no harm, as everything is checked again."""
        m, place = x.head[1], {}
        if isinstance(other, _Stuck) and other.head == x.head:
            if len(x.inputs) != len(other.inputs):
                return False
            kept = [self.attempt(lambda y=y, z=z: self.same(y, z, depth)) for (y, _), (z, _) in zip(x.inputs, other.inputs)]
            return all(kept) or not self.careful and self.with_fewer_inputs(m, kept) is not None      # it can't depend on the others
        for k, (y, _) in enumerate(x.inputs):
            y = self.open(y, False)
            if isinstance(y, _Stuck) and y.head[0] == "level" and not y.inputs:
                place.setdefault(y.head[1], k)
            elif self.careful:
                return False
        body = self.moved(self.term(other, depth), m, place, depth, len(x.inputs), 0)
        if body is None:
            return False
        return self.set_function(m, body, len(x.inputs))

    def set_function(self, m, body, count):
        """The thing m becomes a function with so many inputs. The types of those that it always has are never seen."""
        if count <= self.least[m]:
            for _ in range(count):
                body = ("lam", "x", False, ("type", 0), body)
            self.set(m, body)
            return True
        kind, domains = self.kinds[m](), []
        for k in range(count):                                          # the types of the inputs, for the text of the function
            kind = self.open(kind)
            if not isinstance(kind, tuple) or kind[0] != "pi":
                return False
            domains.append((kind[2], self.term(kind[3], k)))
            kind = kind[4](_variable(k))
        for hidden, a in domains[::-1]:
            body = ("lam", "x", hidden, a, body)
        self.set(m, body)
        return True

    def with_fewer_inputs(self, m, kept):
        """A new thing to be found in place of m that has only some of its inputs, or None if its type needs the others."""
        kind, own, depth = self.kinds[m](), [], 0
        for k, keep in enumerate(kept):
            kind = self.open(kind)
            if not isinstance(kind, tuple) or kind[0] != "pi":
                return None
            own.append((kind[1], kind[2], self.term(kind[3], depth)))
            kind = kind[4](_variable(depth if keep else _NOWHERE))
            depth += keep
        term = self.term(kind, depth)
        for keep, (name, hidden, a) in zip(kept[::-1], own[::-1]):
            if keep:
                term = ("pi", name, hidden, a, term)
        if _is_lost(term):
            return None
        new = ("meta", self.new(lambda: self.value(term), depth))
        body = new
        for k, keep in enumerate(kept):
            if keep:
                body = ("app", body, ("var", len(kept) - 1 - k), own[k][1])
        return new if self.set_function(m, body, len(kept)) else None

    def moved(self, term, m, place, depth, new_depth, inner):
        """The term with other places for the variables, or None if it uses one that has none, or m itself."""
        kind = term[0]
        if kind == "var":
            if term[1] < inner:
                return term
            level = depth - 1 - (term[1] - inner)
            return ("var", new_depth - 1 - place[level] + inner) if level in place else None
        if kind == "meta":
            return None if term[1] == m else term
        if kind not in ("app", "pi", "lam"):
            return term
        if kind == "app":
            head, inputs = term, []
            while head[0] == "app":
                inputs.append((head[2], head[3]))
                head = head[1]
            if head[0] == "meta" and head[1] != m:
                new = [self.moved(x, m, place, depth, new_depth, inner) for x, _ in inputs[::-1]]
                if None in new:                                         # then the other thing can't use these inputs either
                    head = self.with_fewer_inputs(head[1], [x is not None for x in new])
                    inputs = [one for one, x in zip(inputs, new[::-1]) if x is not None]
                    new = [x for x in new if x is not None]
                if head is None:
                    return None
                for x, (_, hidden) in zip(new, inputs[::-1]):
                    head = ("app", head, x, hidden)
                return head
        first = self.moved(term[1] if kind == "app" else term[3], m, place, depth, new_depth, inner)
        second = first and self.moved(term[2] if kind == "app" else term[4], m, place, depth, new_depth, inner + (kind != "app"))
        if not second:
            return None
        return ("app", first, second, term[3]) if kind == "app" else (kind, term[1], term[2], first, second)


def _variable(level):
    """The variable with so many others around it."""
    return _Stuck(("level", level))


_NOWHERE = 10**9


def _is_lost(term):
    return term[0] == "var" and term[1] < 0 or any(_is_lost(part) for part in term[1:] if isinstance(part, tuple))
