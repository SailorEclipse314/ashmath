"""Finite structures: a set, and what the signs in a formula mean there."""

from itertools import product

from .first_order import _free, _QUANTIFIERS, FirstOrderFormula
from .orders import Poset
from .relations import Relation
from .sets import _items

__all__ = ["Structure"]


class Structure:
    """A finite set with a meaning for the signs in formulas, so that each formula is true or false in it.

    Parameters
    ----------
    items : iterable
        The set. "For all" and "there exists" are about the things in it.
    meaning : dict, optional
        What each sign or name means:

        - a function such as ``lambda a, b: (a + b) % 5`` for an operation or a relation, or a dict for an operation
        - a `Relation`, a `Poset`, or a set of tuples for a relation
        - anything else is a constant, which must be in the set

    **named
        The same for names: ``Structure(range(5), square=lambda a: a*a % 5)``.

    Raises
    ------
    ValueError
        If the set is empty, or a constant isn't in it.

    See Also
    --------
    FirstOrderFormula : The formulas, and how to write them.

    Notes
    -----
    ``=`` always means the same thing. A number such as 0 is the 0 in the set, unless you give it another meaning.
    With only one of ``<`` and ``<=`` given, the other one and ``>`` and ``>=`` follow from it.

    It goes through all the cases, so with n things and k variables inside each other that can be n**k steps.

    Examples
    --------
    >>> Z6 = Structure(range(6), {"+": lambda a, b: (a + b) % 6, "*": lambda a, b: a*b % 6})
    >>> Z6.holds("forall x, y: x + y = y + x")
    True
    >>> Z6.holds("forall x: x != 0 -> exists y: x*y = 1")
    False
    >>> Z6.counterexample("forall x: x != 0 -> exists y: x*y = 1")
    {'x': 2}
    >>> Z6.find("x*x = x")
    [{'x': 0}, {'x': 1}, {'x': 3}, {'x': 4}]
    """

    __slots__ = {"items": "The set, as a tuple.", "meaning": "What each sign means, as a dict.", "_set": "",
                 "_constants": "", "_operations": "", "_relations": ""}

    def __init__(self, items, meaning=None, **named):
        self.items = tuple(_items(items))
        if not self.items:
            raise ValueError("a structure needs at least one thing in it")
        self._set = frozenset(self.items)
        self.meaning = {**(meaning or {}), **named}
        if "=" in self.meaning:
            raise ValueError("= always means that two things are the same")
        self._constants, self._operations, self._relations = {}, {}, {}
        for name, value in self.meaning.items():
            if not isinstance(value, (dict, set)) and value in self._set:
                self._constants[name] = value         # also a frozenset, if the things are sets
            elif not callable(value) and not isinstance(value, (dict, set, frozenset, Relation, Poset)):
                raise ValueError(f"{name} is {value!r}, which isn't in the set")

    # ----- the meaning of a sign -----

    def _operation(self, name):
        """The operation as a function that remembers what it gave."""
        if name in self._operations:
            return self._operations[name]
        rule, items, known = self.meaning.get(name), self._set, {}
        if rule is None:
            raise ValueError(f"the structure has no operation {name}")
        if name in self._constants or not callable(rule) and not isinstance(rule, dict):
            raise ValueError(f"{name} isn't an operation in this structure")

        def operation(*inputs):
            try:
                return known[inputs]
            except KeyError:
                pass
            if isinstance(rule, dict):
                key = inputs if inputs in rule else inputs[0] if len(inputs) == 1 else inputs
                if key not in rule:
                    raise ValueError(f"{name} has no value for {', '.join(map(repr, inputs))}")
                value = rule[key]
            else:
                value = rule(*inputs)
            if value not in items:
                raise ValueError(f"{name} of {', '.join(map(repr, inputs))} is {value!r}, which isn't in the set")
            known[inputs] = value
            return value
        self._operations[name] = operation
        return operation

    def _relation(self, name):
        if name in self._relations:
            return self._relations[name]
        rule = self.meaning.get(name)
        if rule is None and name in ("<", "<=", ">", ">="):
            turned = {">": "<", ">=": "<="}
            other = {"<": "<=", "<=": "<"}
            if name in turned:
                below = self._relation(turned[name])

                def relation(a, b):
                    return below(b, a)
            elif other[name] in self.meaning:
                below = self._relation(other[name])
                if name == "<":
                    def relation(a, b):
                        return a != b and below(a, b)
                else:
                    def relation(a, b):
                        return a == b or below(a, b)
            else:
                raise ValueError(f"the structure has no relation {name}")
        elif rule is None:
            raise ValueError(f"the structure has no relation {name}")
        elif name in self._constants:
            raise ValueError(f"{name} isn't a relation in this structure")
        elif isinstance(rule, Poset):
            relation = rule.is_below
        elif isinstance(rule, Relation):
            def relation(a, b):
                return (a, b) in rule
        elif isinstance(rule, (set, frozenset)):
            pairs = {t if isinstance(t, tuple) else (t,) for t in rule}

            def relation(*inputs):
                return inputs in pairs
        elif callable(rule):
            known = {}

            def relation(*inputs):
                if inputs not in known:
                    known[inputs] = bool(rule(*inputs))
                return known[inputs]
        else:
            raise ValueError(f"{name} isn't a relation in this structure")
        self._relations[name] = relation
        return relation

    def _constant(self, name):
        """What a name that isn't a variable stands for, or None in a tuple if it has no meaning."""
        if name in self._constants:
            return (self._constants[name],)
        if name in self.meaning:
            raise ValueError(f"{name} needs inputs in this structure, as in {name}(x)")
        if name.isdigit() and int(name) in self._set:
            return (int(name),)
        if name.isdigit():
            raise ValueError(f"{name} isn't in the set, and the structure has no other meaning for it")
        return None

    # ----- formulas -----

    def _term(self, t, slots):
        """A function that gives the value of a term from the list of the variables' values."""
        if t[0] == "name":
            if t[1] in slots:
                k = slots[t[1]]
                return lambda now: now[k]
            value = self._constant(t[1])
            if value is None:
                raise ValueError(f"no value for {t[1]}")
            return lambda now: value[0]
        operation, parts = self._operation(t[1]), [self._term(part, slots) for part in t[2:]]
        if len(parts) == 2:
            a, b = parts
            return lambda now: operation(a(now), b(now))
        return lambda now: operation(*[part(now) for part in parts])

    def _check(self, tree, slots):
        """The same for a formula. slots says where in the list each variable is."""
        op = tree[0]
        if op in ("true", "false"):
            return lambda now: op == "true"
        if op == "=":
            a, b = self._term(tree[1], slots), self._term(tree[2], slots)
            return lambda now: a(now) == b(now)
        if op == "rel":
            relation, terms = self._relation(tree[1]), [self._term(t, slots) for t in tree[2:]]
            return lambda now: relation(*[t(now) for t in terms])
        if op in _QUANTIFIERS:
            _, x, inside, body = tree
            k, items = max(slots.values(), default=-1) + 1, self.items
            holds = self._check(body, {**slots, x: k})
            if inside is None:
                def cases(now):
                    return items
            else:
                within, container = self._relation("in"), self._term(inside, slots)

                def cases(now):
                    c = container(now)
                    return [a for a in items if within(a, c)]

            def each(now):
                now = now[:k] + [None]
                for a in cases(now):
                    now[k] = a
                    yield holds(now)
            if op == "forall":
                return lambda now: all(each(now))
            if op == "exists":
                return lambda now: any(each(now))
            return lambda now: sum(each(now)) == 1
        parts = [self._check(part, slots) for part in tree[1:]]
        if op == "not":
            a, = parts
            return lambda now: not a(now)
        if op == "and":
            return lambda now: all(part(now) for part in parts)
        if op == "or":
            return lambda now: any(part(now) for part in parts)
        if op == "xor":
            return lambda now: sum(part(now) for part in parts) % 2 == 1
        a, b = parts
        if op == "->":
            return lambda now: not a(now) or b(now)
        return lambda now: a(now) == b(now)

    def _open(self, formula):
        """The names in a formula that need a value."""
        return [name for name in FirstOrderFormula(formula).free if self._constant(name) is None]

    def holds(self, formula, values=None, **named):
        """Is the formula true here? If it has free variables, give their values: S.holds("x < y", x=1, y=2)."""
        formula, values = FirstOrderFormula(formula), {**(values or {}), **named}
        missing = [name for name in self._open(formula) if name not in values]
        if missing:
            raise ValueError(f"no value for {', '.join(missing)}. Give one, or start with \"forall {', '.join(missing)}:\"")
        for name, value in values.items():
            if value not in self._set:
                raise ValueError(f"{name} is {value!r}, which isn't in the set")
        slots = {name: k for k, name in enumerate(values)}
        return self._check(formula._tree, slots)(list(values.values()))

    def find(self, formula):
        """All values of the free variables that make the formula true, as a list of dicts."""
        formula = FirstOrderFormula(formula)
        names = self._open(formula)
        check = self._check(formula._tree, {name: k for k, name in enumerate(names)})
        return [dict(zip(names, now)) for now in product(self.items, repeat=len(names)) if check(list(now))]

    def counterexample(self, formula):
        """Values that show why a formula "forall x, y: ..." is false, as a dict, or None if it is true. Free
        variables count as "for all"."""
        return self._first(FirstOrderFormula(formula), "forall", False)

    def example(self, formula):
        """Values that show why a formula "exists x, y: ..." is true, as a dict, or None if it is false."""
        return self._first(FirstOrderFormula(formula), "exists", True)

    def _first(self, formula, kind, wanted):
        names, tree, limits = self._open(formula), formula._tree, {}
        while tree[0] == kind and tree[1] not in names and not _free(tree) & {tree[1]}:
            limits[tree[1]] = tree[2]
            names.append(tree[1])
            tree = tree[3]
        slots = {name: k for k, name in enumerate(names)}
        inside = [(k, self._term(limits[name], slots)) for name, k in slots.items() if limits.get(name)]
        within = self._relation("in") if inside else None
        check = self._check(tree, slots)
        for now in product(self.items, repeat=len(names)):
            now = list(now)
            if all(within(now[k], container(now)) for k, container in inside) and check(now) == wanted:
                return dict(zip(names, now))
        return None

    def __repr__(self):
        signs = ", ".join(map(str, self.meaning))
        things = ", ".join(map(repr, self.items[:6])) + (", ..." if len(self.items) > 6 else "")
        return f"<structure on {{{things}}}" + (f" with {signs}>" if signs else ">")
