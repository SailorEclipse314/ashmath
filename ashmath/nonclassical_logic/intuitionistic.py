"""Intuitionistic logic, where "p or q" needs to know which one, so that proofs are programs."""

from itertools import count

from ..logic.forms import _names_in
from ..logic.propositions import Proposition
from ..logic.reading import _joined, _write
from .deciding import _find_model

__all__ = ["IntuitionisticFormula"]

_TRUE, _FALSE = ("true",), ("false",)


class IntuitionisticFormula:
    """A formula of intuitionistic logic, where only what has a proof is true.

    Parameters
    ----------
    text : str, bool or Proposition
        The formula, written as a Proposition.

    Raises
    ------
    ValueError
        If the text isn't a formula.

    See Also
    --------
    Proposition : The same formulas in ordinary logic, where each is true or false.
    KripkeModel : The models that show what has no proof.
    TypeTheory : Checks the proofs.

    Notes
    -----
    A proof of ``p or q`` has to say which one, and a proof of ``p -> q`` turns each proof of p into one of q. ``not p`` means
    ``p -> false``. So ``p or not p`` isn't always true, because there are statements that nobody has proven or disproven yet. Everything
    that has a proof here is also true in ordinary logic.

    A proof is a program, and the formula is its type: "and" is a pair, "or" is one of two, and "->" is a function. This is called the
    Curry-Howard correspondence. ``proof`` gives the program in the language of TypeTheory, and ``as_type`` the type. If there is no
    proof, ``countermodel`` gives worlds with arrows to what may be known later. One of the two always exists, and is found.

    ``p xor q`` stands for ``(p or q) and not (p and q)``.

    Examples
    --------
    >>> f = IntuitionisticFormula("p -> not not p")
    >>> f.is_valid(), f.proof()
    (True, '\\\\p x y. y x')
    >>> f = IntuitionisticFormula("p or not p")
    >>> f.is_valid(), f.is_classical()
    (False, True)
    >>> f.countermodel()                                     # in world 0 p isn't known yet, and in world 1 it is
    KripkeModel([0, 1], [(0, 0), (0, 1), (1, 1)], {'p': [1]})
    >>> f = IntuitionisticFormula("p and q -> q and p")
    >>> print(f.proof(), "  has the type  ", f.as_type())
    \\p q x. pair (second x) (first x)   has the type   (p q : Type) -> p * q -> q * p
    >>> TypeTheory().check(f.proof(), f.as_type())
    True
    """

    __slots__ = {"_tree": ""}

    def __init__(self, text):
        self._tree = text._tree if isinstance(text, IntuitionisticFormula) else Proposition(text)._tree

    @classmethod
    def _of(cls, tree):
        new = object.__new__(cls)
        new._tree = tree
        return new

    # ----- joining -----

    def _with(self, other, op):
        if not isinstance(other, (IntuitionisticFormula, Proposition, str, bool)):
            return NotImplemented
        return IntuitionisticFormula._of(_joined(op, [self._tree, IntuitionisticFormula(other)._tree]))

    def __and__(self, other):
        return self._with(other, "and")

    def __or__(self, other):
        return self._with(other, "or")

    def __invert__(self):
        return IntuitionisticFormula._of(("not", self._tree))

    def implies(self, other):
        """The formula "self -> other"."""
        return IntuitionisticFormula._of(("->", self._tree, IntuitionisticFormula(other)._tree))

    def iff(self, other):
        """The formula "self <-> other"."""
        return IntuitionisticFormula._of(("<->", self._tree, IntuitionisticFormula(other)._tree))

    def __bool__(self):
        raise TypeError("an IntuitionisticFormula isn't true or false by itself. Use & | ~ in place of and, or, not, "
                        "and is_valid() to ask if it has a proof")

    # ----- questions -----

    @property
    def variables(self):
        """The names in it, in order."""
        return tuple(_names_in(self._tree))

    def _core(self):
        """The tree without "xor"."""
        def of(tree):
            if tree[0] in ("var", "true", "false"):
                return tree
            first, *rest = parts = [of(part) for part in tree[1:]]
            if tree[0] != "xor":
                return (tree[0], *parts)
            for part in rest:
                first = ("and", ("or", first, part), ("not", ("and", first, part)))
            return first
        return of(self._tree)

    def is_valid(self):
        """Does it have a proof?"""
        return _Search().prove({}, _two(self._core())) is not None

    def is_classical(self):
        """Is it always true in ordinary logic?"""
        return Proposition._of(self._tree).is_tautology()

    def is_equivalent(self, other):
        """Does each of them follow from the other?"""
        return self.iff(other).is_valid()

    def proof(self):
        """A program whose type is this formula, as a text that TypeTheory can check, or None if there is none. The first inputs are the
        variables themselves."""
        term = _Search().prove({}, _two(self._core()))
        if term is None:
            return None
        names, taken = self.variables, set(self.variables) | _WORDS
        free = (name for k in count() for letter in "xyzuvw" for name in [letter + (str(k) if k else "")] if name not in taken)
        order = {}
        _rename(term, order, free)
        text = _text(term, order)
        if not names:
            return text
        return f"\\{' '.join(names)}" + (f" {text[1:]}" if term[0] == "lam" else f". {text}")

    def as_type(self):
        """The formula as a type for TypeTheory, as a text: "and" becomes ``*``, "or" becomes ``+``, and false is ``Empty``."""
        def of(tree, strength):
            op = tree[0]
            if op in ("var", "true", "false"):
                return tree[1] if op == "var" else "Unit" if op == "true" else "Empty"
            sign, own = {"->": (" -> ", 1), "or": (" + ", 2), "and": (" * ", 3)}[op]
            text = of(tree[1], own + 1) + sign + of(tree[2], own)
            return f"({text})" if own < strength else text
        text = of(_two(self._core()), 1)
        return f"({' '.join(self.variables)} : Type) -> {text}" if self.variables else text

    def countermodel(self):
        """A KripkeModel where the formula isn't true in world 0, or None if it has a proof."""
        from .kripke import KripkeModel
        if self.is_valid():
            return None
        found = _find_model(("not", self.to_modal()._tree), "S4")
        n, arrows, values = found
        rows = [{b for a, b in arrows.get("", [(k, k) for k in range(n)]) if a == k} for k in range(n)]
        # Where p is known: in the worlds that see only worlds with p. Worlds that see each other then know the same, and become one.
        values = {name: [k for k in range(n) if rows[k] <= set(values.get(name, ()))] for name in self.variables}
        return KripkeModel(range(n), [(a, b) for a in range(n) for b in rows[a]], values)._smallest(
            lambda model, world: not model.holds(self, world))

    # ----- translations -----

    def to_modal(self):
        """Gödel's translation to modal logic: a ModalFormula that is always true in S4 just when this one has a proof. A box means "it can
        be proven that"."""
        from .modal import ModalFormula

        def of(tree):
            op = tree[0]
            if op == "var":
                return (("box", ""), tree)
            new = (op, *map(of, tree[1:]))
            return (("box", ""), new) if op in ("not", "->", "<->") else new
        return ModalFormula._of(of(self._core()))

    def negative_translation(self):
        """A formula that means the same in ordinary logic, and has a proof here just when this one is always true there. It says
        "not not" about each variable and each "or"."""
        def twice(tree):
            return ("not", ("not", tree))

        def of(tree):
            if tree[0] == "var":
                return twice(tree)
            new = (tree[0], *map(of, tree[1:]))
            return twice(new) if tree[0] == "or" else new
        return IntuitionisticFormula._of(of(self._core()))

    def symbols(self):
        """The formula as text with the signs of logic: ``p ∧ ¬q → r``."""
        return _write(self._tree, symbols=True)

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, IntuitionisticFormula) else NotImplemented

    def __hash__(self):
        return hash(self._tree)

    def __str__(self):
        return _write(self._tree)

    def __repr__(self):
        return f"IntuitionisticFormula({str(self)!r})"

    def __reduce__(self):      # for pickle and copy
        return IntuitionisticFormula, (str(self),)


# ---------------------------------------------------------------------------
# Looking for a proof. A formula here has only variables, "true", "false", and "and", "or" and "->" with two parts. The rules are
# those of Dyckhoff, where what is known gets simpler with every step, so that the search always ends:
#
#     from (a and b) -> c           a -> (b -> c)
#     from (a or b) -> c            a -> c  and  b -> c
#     from (a -> b) -> c            c, if a -> b follows from b -> c and the rest
#
# A proof is a term: ("name", x), ("lam", x, body), ("app", f, a), or ("pair", a, b), ("first", a), ("second", a), ("left", a), ("right", a),
# ("case", a, f, g), ("absurd", a), ("star",). What is known is a dict from formulas to their proofs.
# ---------------------------------------------------------------------------

_WORDS = {"pair", "first", "second", "left", "right", "case", "absurd", "star"}


def _two(tree):
    """The formula with only the signs that the search knows."""
    op = tree[0]
    if op in ("var", "true", "false"):
        return tree
    parts = [_two(part) for part in tree[1:]]
    if op == "not":
        return ("->", parts[0], _FALSE)
    if op == "<->":
        return ("and", ("->", *parts), ("->", *parts[::-1]))
    new = parts.pop()
    while parts:
        new = (op, parts.pop(), new)
    return new


_NUMBERS = count()


def _lam(make):
    x = next(_NUMBERS)
    return ("lam", x, make(("name", x)))


def _app(f, a):
    return _put(f[2], {f[1]: a}) if f[0] == "lam" else ("app", f, a)


def _part(which, a):
    """The first or second part of a pair."""
    return a[1 if which == "first" else 2] if a[0] == "pair" else (which, a)


def _case(a, f, g):
    return _app(f if a[0] == "left" else g, a[1]) if a[0] in ("left", "right") else ("case", a, f, g)


def _put(term, new):
    """Terms in place of names, with the steps that this makes possible. Every input gets a new name, so none can be mixed up."""
    kind = term[0]
    if kind == "name":
        return new.get(term[1], term)
    if kind == "lam":
        return _lam(lambda x: _put(term[2], {**new, term[1]: x}))
    parts = [_put(part, new) for part in term[1:]]
    if kind == "app":
        return _app(*parts)
    if kind in ("first", "second"):
        return _part(kind, *parts)
    return _case(*parts) if kind == "case" else (kind, *parts)


class _Search:

    def __init__(self):
        self.hopeless = set()

    def prove(self, known, goal):
        """A proof of the goal from what is known, or None."""
        known = dict(known)
        todo, known = list(known.items()), {}
        while True:
            # First all that loses nothing.
            while todo:
                fact, proof = todo.pop()
                if fact in known or fact == _TRUE:
                    continue
                if fact == goal:
                    return proof
                op = fact[0]
                if op == "false":
                    return ("absurd", proof)
                if op == "and":
                    todo += [(fact[1], _part("first", proof)), (fact[2], _part("second", proof))]
                elif op == "or":
                    cases = []
                    for part in fact[1:]:
                        x = next(_NUMBERS)
                        found = self.prove({**known, **dict(todo), part: ("name", x)}, goal)
                        if found is None:
                            return None
                        cases.append(("lam", x, found))
                    return _case(proof, *cases)
                elif op == "->":
                    a, c = fact[1:]
                    if a in known:
                        todo.append((c, _app(proof, known[a])))
                    elif a == _TRUE:
                        todo.append((c, _app(proof, ("star",))))
                    elif a[0] == "and":
                        todo.append((("->", a[1], ("->", a[2], c)),
                                     _lam(lambda x, p=proof: _lam(lambda y: _app(p, ("pair", x, y))))))
                    elif a[0] == "or":
                        todo += [(("->", a[k], c), _lam(lambda x, p=proof, side=side: _app(p, (side, x))))
                                 for k, side in ((1, "left"), (2, "right"))]
                    elif a != _FALSE:                      # nothing follows from false -> c
                        known[fact] = proof
                else:
                    known[fact] = proof
                    use = ("->", fact)
                    todo += [(f[2], _app(known.pop(f), proof)) for f in list(known) if f[:2] == use]
            if goal in known:
                return known[goal]
            op = goal[0]
            if op == "true":
                return ("star",)
            if op == "and":
                a = self.prove(known, goal[1])
                b = None if a is None else self.prove(known, goal[2])
                return None if b is None else ("pair", a, b)
            if op != "->":
                break
            x = next(_NUMBERS)
            found = self.prove({**known, goal[1]: ("name", x)} if goal[1] not in known else known, goal[2])
            return None if found is None else _short(("lam", x, found))
        # Now one of these must be chosen, and it can be the wrong one.
        place = frozenset(known), goal
        if place in self.hopeless:
            return None
        if op == "or":
            for part, side in ((goal[1], "left"), (goal[2], "right")):
                found = self.prove(known, part)
                if found is not None:
                    return (side, found)
        for fact, proof in known.items():
            if fact[0] == "->" and fact[1][0] == "->":
                (_, a, b), c = fact[1:]
                rest = {f: p for f, p in known.items() if f != fact}
                later = _lam(lambda y: _app(proof, _lam(lambda _: y)))              # b -> c
                first = self.prove({**rest, ("->", b, c): later}, fact[1])
                if first is not None:
                    found = self.prove({**rest, c: _app(proof, first)}, goal)
                    if found is not None:
                        return found
                    break                                  # c follows for sure, so nothing else could help
        self.hopeless.add(place)
        return None


def _short(term):
    """f in place of \\x. f x."""
    _, x, body = term
    if body[0] == "app" and body[2] == ("name", x) and not _uses(body[1], x):
        return body[1]
    return term


def _uses(term, x):
    return term == ("name", x) or any(_uses(part, x) for part in term[1:] if isinstance(part, tuple))


def _rename(term, order, free):
    """Give each input a name for the text, in the order of the text."""
    if term[0] == "lam":
        order[term[1]] = next(free)
        _rename(term[2], order, free)
    elif term[0] != "name":
        for part in term[1:]:
            _rename(part, order, free)


def _text(term, names):
    kind = term[0]
    if kind == "name":
        return names[term[1]]
    if kind == "lam":
        inputs = []
        while term[0] == "lam":
            inputs.append(names[term[1]])
            term = term[2]
        return f"\\{' '.join(inputs)}. {_text(term, names)}"
    if kind == "app":
        parts = [_text(term[1], names)]
        if term[1][0] == "lam":
            parts = [f"({parts[0]})"]
    else:
        parts = [kind]
    for part in term[2:] if kind == "app" else term[1:]:
        text = _text(part, names)
        parts.append(text if part[0] in ("name", "star") else f"({text})")
    return " ".join(parts)
