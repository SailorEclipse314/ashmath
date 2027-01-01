"""Uses the theorems of one theory in another one, with other signs: what holds for * in groups holds for + in rings."""

from ..logic.first_order import _names_of_term, _put_in_term, _QUANTIFIERS, _Reader, _write, FirstOrderFormula
from .kernel import basic, derive, same_form, steps
from .script import ProofError
from .search import find_proof

# Nothing here has to be trusted. A proof is a list of steps, and each step is made again by the rules of kernel.py with
# the other signs in it. If a translation were wrong, a rule wouldn't fit, or the theorem would say something else that
# is true too.


def read_signs(signs, source):
    """{(kind, name, number of inputs): (inputs, the tree in place of it)} from {"x*y": "x + y", "e": "0"}."""
    if not isinstance(signs, dict):
        raise TypeError("the signs must be a dict like {\"x*y\": \"x + y\", \"e\": \"0\"}")
    known = _all_signs(source)
    found = {}
    for old, new in signs.items():
        key = tree = None
        for kinds, read in ((("function", "constant"), _term), (("relation",), _relation)):
            tree = read(old)
            if tree is None:
                continue
            if tree[0] == "name":
                key, inputs = ("constant", tree[1], 0), []
            else:
                kind = "relation" if tree[0] == "rel" else "function"
                key, inputs = (kind, tree[1], len(tree) - 2), tree[2:]
            if key in known and key[0] in kinds:
                break
            key = None
        if key is None:
            raise ValueError(f"{source.name} has no sign like {old!r}")
        names = [t[1] for t in inputs if t[0] == "name"]
        if len(names) < len(inputs) or len(set(names)) < len(names) or any(x.isdigit() for x in names):
            raise ValueError(f"{old!r} must have different variables as inputs, as in x*y")
        value = (_relation if key[0] == "relation" else _term)(new)
        if value is None:
            raise ValueError(f"{new!r} can't stand for {old!r}: it must be a {'relation' if key[0] == 'relation' else 'term'}")
        found[key] = names, value
    return found


def _term(text):
    try:
        reader = _Reader(text)
        return reader.whole(reader.term)
    except ValueError:
        return None


def _relation(text):
    try:
        tree = basic(FirstOrderFormula(text)._tree)
    except ValueError:
        return None
    return tree if tree[0] == "rel" else None


def _names(value):
    return _names_of_term(value) if value[0] in ("name", "call") else set().union(*map(_names_of_term, value[2:]))


class Translator:
    """Writes formulas and sequents with other signs.

    known has {same_form: sequent} of what is proven in the new theory. constants and functions are those of the old one,
    and taken are names that mean something in the new one."""

    def __init__(self, signs, known, constants, functions, taken):
        self.signs, self.known, self.constants, self.functions = signs, known, constants, functions
        self.taken = set(taken).union(*(_names(value) - set(inputs) for inputs, value in signs.values()))
        self.done, self.kept = {}, []

    def name(self, x):
        """A variable, or a name that a proof made up. It gets another one if that means something in the new theory."""
        while x in self.taken:
            x += "_"
        return x

    def term(self, t):
        if t[0] == "name":
            if ("constant", t[1], 0) in self.signs:
                return self.signs["constant", t[1], 0][1]
            return t if t[1].isdigit() or t[1] in self.constants else ("name", self.name(t[1]))
        parts = [self.term(part) for part in t[2:]]
        found = self.signs.get(("function", t[1], len(parts)))
        if found is None:
            return ("call", t[1] if t[1] in self.functions else self.name(t[1]), *parts)
        return _put_in_term(found[1], dict(zip(found[0], parts)))

    def formula(self, tree):
        op = tree[0]
        if op in _QUANTIFIERS and tree[2] is not None and ("relation", "in", 2) in self.signs or op == "rel" and tree[1] in (">", ">="):
            tree = basic(tree)                        # so that the sign that has another one in place of it is there
            op = tree[0]
        if op in ("true", "false"):
            return tree
        if op == "=":
            return op, self.term(tree[1]), self.term(tree[2])
        if op == "rel":
            parts = [self.term(part) for part in tree[2:]]
            found = self.signs.get(("relation", tree[1], len(parts)))
            if found is None:
                return ("rel", tree[1], *parts)
            return ("rel", found[1][1], *(_put_in_term(t, dict(zip(found[0], parts))) for t in found[1][2:]))
        if op in _QUANTIFIERS:
            return op, self.name(tree[1]), tree[2] and self.term(tree[2]), self.formula(tree[3])
        return (op, *map(self.formula, tree[1:]))

    def data(self, p):
        if p.rule == "for any relation":
            letter, inputs, formula = p.data
            return letter, tuple(map(self.name, inputs)), self.formula(formula)
        return tuple(x if isinstance(x, int) else self.name(x) if isinstance(x, str) else
                     self.term(x) if x[0] in ("name", "call") else self.formula(x) for x in p.data)

    def sequent(self, last):
        """The same proof with the other signs."""
        for p in steps(last):
            if id(p) in self.done:
                continue
            data = self.data(p)
            new = self.known.get(same_form(data[0])) if p.rule == "assumption" else None
            if new is None:
                new = derive(p.rule, *(self.done[id(q)] for q in p.parents), data=data)
            self.done[id(p)] = new
            self.kept.append(p)                       # so that no other one gets the same id
        return self.done[id(last)]


def include(T, source, signs, named):
    """Add the theorems of source to the theory T, and give the names of what is new. Theory.include explains it."""
    from .theories import _signs, Theorem
    if source._schemas():
        raise ValueError(f"{source.name} has axioms for any formula, so its theorems can't be used with other signs")
    if not isinstance(named, str) or named.count("{}") != 1:
        raise ValueError("named must have {} where the old name goes, as in \"{} for +\"")
    signs = read_signs(signs, source)
    for (kind, old, _), (inputs, value) in signs.items():
        unknown = sorted(_names(value) - set(inputs) - T._constants)
        if unknown and kind != "constant":
            raise ValueError(f"{unknown[0]} in place of {old} isn't a constant of {T.name}")
    known, names = {}, {}                             # {same_form: ...} of what is there
    for t in T._entries.values():
        if t.kind != "schema":
            known.setdefault(same_form(t._tree), t._sequent)
            names.setdefault(same_form(t._tree), t.name)
    here, there = _all_signs(T), _all_signs(source)
    new = Translator(signs, known, source._constants, {name for kind, name, _ in there if kind == "function"},
                     T._constants | {name for kind, name, _ in here if kind == "function"})
    free = there - {sign for t in source._entries.values() if t.kind != "theorem" for sign in _signs(t._tree)}
    called, added, left_out = {}, [], set()           # called has {old name: new name}
    for t in source._entries.values():
        tree = new.formula(t._tree)
        form = same_form(tree)
        if form in names:
            called[t.name] = names[form]
            continue
        if t.kind == "assumed" or any(name in left_out for name in (*t.uses, *t.rests_on, t._source)):
            left_out.add(t.name)
            continue
        name = named.format(t.name)
        if name in T and T[name].kind == t.kind == "definition":
            sequent = find_proof([T[name]._sequent], tree, 1)         # it is here, with its inputs in another order
            if sequent is not None:
                known[form], names[form], called[t.name] = sequent, name, name
                continue
        unknown = _signs(tree) - _all_signs(T) - free     # free ones can mean anything, as f in a theorem about maps
        if t.kind == "definition" and unknown:
            if t._source:
                name = next((value[1] for (kind, old, _), (_, value) in signs.items() if old == t.name and kind != "relation"), t.name)
                T.define_unique(name, called[t._source])
            else:
                T.define(name, _write(tree))
        else:
            if unknown:
                raise ValueError(f"{T.name} doesn't know {min(unknown)[1]}, so say which sign is in place of it")
            T._new_name(name)
            if t.kind == "theorem":
                sequent = derive("same meaning", new.sequent(t._sequent), data=(tree,))
                if any(form not in T._labels and form not in T._instances for form in sequent.given):
                    raise AssertionError(f"{name} rests on something that isn't in {T.name}")
                T._entries[name] = Theorem._make(T, name, "theorem", tree, sequent, f"# as {t.name} in {source.name}",
                                                 tuple(dict.fromkeys(called[other] for other in t.uses)))
            else:                                     # an axiom, which must hold here too
                try:
                    T._entries[name] = T._proven(name, tree, None)
                except ProofError as error:
                    raise ValueError(f"{t.name} must hold in {T.name}, so prove it first: {error}") from None
        added.append(name)
        sequent = T._entries[name]._sequent
        if same_form(sequent.says) != form:           # a definition with its inputs in another order
            sequent = find_proof([sequent], tree, 1)
            assert sequent is not None and same_form(sequent.says) == form
        known[form] = sequent
        names[form] = called[t.name] = name
    return added


def _all_signs(T):
    from .theories import _RESERVED, _signs
    found = {("constant", c, 0) for c in T._constants}.union(*(_signs(t._tree) for t in T._entries.values()))
    return found | _RESERVED | {("constant", "0", 0), ("constant", "1", 0)} if T._numbers else found
