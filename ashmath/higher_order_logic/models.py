"""Small worlds where statements of higher-order logic are true or false."""

from itertools import product

from .terms import _constants, _split, _write_type

__all__ = []

_MOST_VALUES, _MOST_CASES = 20_000, 300_000

# A value is True or False, a number from 0 for a thing, or for a function a tuple with its value for each input, in the order of _World.all.


class TooLarge(ValueError):
    pass


class _World:
    """A world with so many things of each type. Functions are all functions that there are."""

    def __init__(self, size):
        self.size, self.known, self.places = size, {"o": (False, True)}, {}

    def all(self, type):
        """All values of a type."""
        if type not in self.known:
            if isinstance(type, str):
                self.known[type] = tuple(range(self.size))
            else:
                a, b = map(self.all, type)
                if len(a) > 20 and len(b) > 1 or len(b) ** len(a) > _MOST_VALUES:
                    raise TooLarge(f"there are too many functions of the type {_write_type(type)}, even with only {self.size} things")
                self.known[type] = tuple(product(b, repeat=len(a)))
        return self.known[type]

    def place(self, type, value):
        if isinstance(type, str) and type != "o":
            return value
        if type not in self.places:
            self.places[type] = {v: k for k, v in enumerate(self.all(type))}
        return self.places[type][value]

    def value(self, t, names, around=(), types=()):
        """The value of a term. names has the values of its constants, and around and types what bound variables
        are."""
        op = t[0]
        if op == "bound":
            return around[-1 - t[1]]
        if op == "lam":
            return tuple([self.value(t[3], names, around + (x,), types + (t[2],)) for x in self.all(t[2])])
        head, inputs = _split(t)
        sign = head[1] if head[0] == "const" else None
        n = len(inputs)
        if sign == "true" or sign == "false":
            return sign == "true"
        if sign == "not" and n == 1:
            return not self.value(inputs[0], names, around, types)
        if sign in ("and", "or", "->") and n == 2:
            a = self.value(inputs[0], names, around, types)
            if a != (sign != "or"):
                return sign != "and"
            return self.value(inputs[1], names, around, types)
        if sign == "=" and n == 2:
            return self.value(inputs[0], names, around, types) == self.value(inputs[1], names, around, types)
        if sign in ("forall", "exists") and n == 1:
            p, test = inputs[0], all if sign == "forall" else any
            if p[0] == "lam":
                return test(self.value(p[3], names, around + (x,), types + (p[2],)) for x in self.all(p[2]))
            return test(self.value(p, names, around, types))
        if head[0] == "const":
            key = head[1:]
            f, type = names[key] if key in names else self.sign(head), head[2]
        else:                                              # only terms in normal form come here
            f, type = around[-1 - head[1]], types[-1 - head[1]]
        for x in inputs:
            f, type = f[self.place(type[0], self.value(x, names, around, types))], type[1]
        return f

    def sign(self, head):
        """A sign of logic by itself, as a function."""
        _, sign, type = head
        if sign == "not":
            return (True, False)
        if sign in ("forall", "exists"):
            return tuple((all if sign == "forall" else any)(p) for p in self.all(type[0]))
        if sign == "=":
            some = self.all(type[0])
            return tuple(tuple(a == b for b in some) for a in some)
        rule = {"and": lambda a, b: a and b, "or": lambda a, b: a or b, "->": lambda a, b: not a or b}[sign]
        return tuple(tuple(rule(a, b) for b in (False, True)) for a in (False, True))


def _shown(world, type, value):
    """A value for people: sets as sets, and functions as dicts."""
    if isinstance(type, str):
        return value
    inputs = [_shown(world, type[0], x) for x in world.all(type[0])]
    if type[1] == "o":
        inside = [x for x, here in zip(inputs, value) if here]
        return set(inside) if all(isinstance(x, (int, bool, tuple)) for x in inside) else inside
    values = [_shown(world, type[1], y) for y in value]
    return dict(zip(inputs, values)) if all(isinstance(x, (int, bool)) for x in inputs) else list(zip(inputs, values))


def find_world(true, size):
    """Values for all names so that these statements are true, as a dict, or None if there are none with so many things."""
    world, names = _World(size), {}
    for t in true:
        for constant in _constants(t):
            names[constant] = None
    # One name after the other. A statement is looked at as soon as all its names have values.
    order, waiting, steps = [], [(t, set(_constants(t))) for t in true], [0]
    while len(order) < len(names):
        have = set(order)
        t, needed = min(((t, n - have) for t, n in waiting if n - have), key=lambda pair: len(pair[1]))
        order += sorted(needed, key=lambda c: (len(world.all(c[1])), c[0]))
    ready = [[] for _ in range(len(order) + 1)]
    for t, needed in waiting:
        ready[max((order.index(c) + 1 for c in needed), default=0)].append(t)
    values = {}

    def fill(k):
        if not all(world.value(t, values) for t in ready[k]):
            return False
        if k == len(order):
            return True
        for value in world.all(order[k][1]):
            steps[0] += 1
            if steps[0] > _MOST_CASES:
                raise TooLarge("there are too many cases")
            values[order[k]] = value
            if fill(k + 1):
                return True
        return False
    return {name: _shown(world, type, values[name, type]) for name, type in order} if fill(0) else None
