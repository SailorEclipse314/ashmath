"""The rules of type theory. Whatever a text is turned into has to get past them, and so does every new data type."""

from .values import _Constructor, _Data, _Entry, _Stuck, _variable, TypingError
from .writing import _write

__all__ = []

# Only this file and values.py have to be right for "it has the type A" to be true. What reads texts and fills in what was left out is
# elsewhere, and a mistake there can only lead to an error here.


class _Kernel:

    def __init__(self, values):
        self.values = values

    def text(self, value, depth):
        return _write(self.values.term(value, depth), [f"x{k}" for k in range(depth)])

    def infer(self, term, types=()):
        """The type of a term as a value, if everything in it is right. types has those of the variables around it."""
        v, kind, depth = self.values, term[0], len(types)
        if kind == "var":
            return types[-1 - term[1]]
        if kind == "type":
            return ("type", term[1] + 1)
        if kind == "num":
            return _Stuck(("const", "Nat", term[2]))
        if kind == "const":
            if v.names[term[1]].kind == "rec":
                raise TypingError(f"{term[1]} needs an input that says what it makes, such as {term[1]} (\\_. Nat)")
            return v.type_of_name(term[1], term[2])
        if kind == "pi":
            a = self.level(term[3], types)
            return ("type", max(a, self.level(term[4], types + (self.value(term[3], depth),))))
        if kind == "lam":
            _, name, hidden, a, body = term
            self.level(a, types)
            a = self.value(a, depth)
            b = v.term(self.infer(body, types + (a,)), depth + 1)
            around = _around(depth)
            return ("pi", name, hidden, a, lambda x: v.value(b, around + (x,)))
        if kind != "app":
            raise TypingError("something is still to be found")
        inputs = []
        while term[0] == "app":
            inputs.append((term[2], term[3]))
            term = term[1]
        inputs.reverse()
        if term[0] == "const" and v.names[term[1]].kind == "rec":
            f = self.rec(v.names[term[1]].about, term[2], inputs, types)
        else:
            f = self.infer(term, types)
        for x, hidden in inputs:
            f = v.open(f)
            if not isinstance(f, tuple) or f[0] != "pi" or f[2] != hidden:
                raise TypingError(f"something of the type {self.text(f, depth)} has an input that it can't have")
            self.check(x, f[3], types)
            f = f[4](self.value(x, depth))
        return f

    def value(self, term, depth):
        return self.values.value(term, _around(depth))

    def check(self, term, wanted, types=()):
        """The term must have this type."""
        found = self.infer(term, types)
        if not self.values.same(found, wanted, len(types), below=True):
            raise TypingError(f"{_write(term, [f'x{k}' for k in range(len(types))])} has the type {self.text(found, len(types))}, "
                              f"but {self.text(wanted, len(types))} is needed")

    def level(self, term, types=()):
        """The n for a term that is a type in Type n."""
        found = self.values.open(self.infer(term, types))
        if not isinstance(found, tuple) or found[0] != "type":
            raise TypingError(f"{_write(term, [f'x{k}' for k in range(len(types))])} isn't a type")
        return found[1]

    def rec(self, data, up, inputs, types):
        """The type of data.rec, at the level of what its motive makes."""
        p = len(data.parameters)
        if len(inputs) <= p:
            raise TypingError(f"{data.name}.rec needs an input that says what it makes")
        found = self.infer(inputs[p][0], types)
        for k in range(len(data.indices) + 2):
            found = self.values.open(found)
            if isinstance(found, tuple) and found[0] == "type":
                break
            if not isinstance(found, tuple) or found[0] != "pi":
                raise TypingError(f"the first input of {data.name}.rec must give a type")
            found = found[4](_variable(len(types) + k))
        else:
            raise TypingError(f"the first input of {data.name}.rec has too many inputs")
        return self.values.type_of_rec(data, up, found[1])

    # ----- new types -----

    def add_data(self, name, parameters, kind, constructors):
        """Add a type. parameters are (name, hidden, term), kind is the type below them, and constructors gives (name, type below the
        parameters) once the type itself has a name. If something is wrong, nothing is added."""
        values, types = self.values, ()
        for _, _, a in parameters:
            self.level(a, types)
            types += (self.value(a, len(types)),)
        self.level(kind, types)
        indices, rest = _inputs(values.term(self.value(kind, len(types)), len(types), unfold=True))
        if rest[0] != "type":
            raise TypingError(f"the type of {name} must end in Type")
        data = _Data(name, parameters, indices, rest[1])
        whole = kind
        for x, hidden, a in parameters[::-1]:
            whole = ("pi", x, hidden, a, whole)
        added = [name]
        values.names[name] = _Entry("data", whole, about=data)
        try:
            for k, (own, term) in enumerate(constructors()):
                if own in values.names:
                    raise TypingError(f"there is already something with the name {own}")
                self.level(term, types)
                about = self.constructor(data, k, own, term, types)
                for x, _, a in parameters[::-1]:
                    term = ("pi", x, True, a, term)
                values.names[own] = _Entry("constructor", term, about=about)
                added.append(own)
                data.constructors.append(own)
            values.names[name + ".rec"] = _Entry("rec", about=data)
        except Exception:
            for one in added:
                del values.names[one]
            raise
        return data

    def constructor(self, data, number, own, term, types):
        inputs, end = _inputs(term)
        p, recursive = len(data.parameters), []
        for k, (x, hidden, a) in enumerate(inputs):
            if self.level(a, types) > data.level:
                raise TypingError(f"{own} has an input that is too large for {data.name}: its type must be in "
                                  f"{_write(('type', data.level), [])}")
            below, last = _inputs(a)
            if _has(a, data.name):
                indices = self.indices(data, last, p, k + len(below))
                if indices is None or any(_has(b, data.name) for _, _, b in below):
                    raise TypingError(f"{own} may only have {data.name} itself as an input, or functions that end in it. "
                                      "Otherwise there would be proofs of everything")
                recursive.append((below, indices))
            else:
                recursive.append(None)
            types += (self.value(a, len(types)),)
        indices = self.indices(data, end, p, len(inputs))
        if indices is None:
            raise TypingError(f"{own} must make something of the type {data.name}, with the same parameters")
        return _Constructor(data, number, inputs, recursive, indices)

    @staticmethod
    def indices(data, term, p, more):
        """The indices of a term that is the data with its own parameters, or None if it is something else."""
        found = []
        while term[0] == "app":
            found.append(term[2])
            term = term[1]
        found.reverse()
        if term != ("const", data.name, 0) or found[:p] != [("var", p + more - 1 - k) for k in range(p)] \
                or any(_has(i, data.name) for i in found[p:]) or len(found) != p + len(data.indices):
            return None
        return found[p:]


def _around(depth):
    return tuple(map(_variable, range(depth)))


def _inputs(term):
    """[(name, hidden, type)] and what is left of a type at the end of its arrows."""
    found = []
    while term[0] == "pi":
        found.append(term[1:4])
        term = term[4]
    return found, term


def _has(term, name):
    if term[0] == "const":
        return term[1] == name
    return any(_has(part, name) for part in term[1:] if isinstance(part, tuple))
