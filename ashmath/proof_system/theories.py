"""Axioms, and what follows from them."""

from ..logic.first_order import _free, _names_of_term, _put, _Reader, _write, FirstOrderFormula
from ..logic.arithmetic import holds_always
from ..logic.models import find_model
from ..logic.set_theory import zfc_axioms, zfc_axiom
from .kernel import _has_name, basic, check, derive, put_relation, same_form
from .script import _listed, _Script, ProofError
from .shortcuts import assume
from .translating import include

__all__ = ["Theory", "Theorem"]

_KINDS = {"axiom": "axiom", "schema": "axiom for each formula", "assumed": "assumed, not proven",
          "definition": "definition", "theorem": "theorem"}


def _signs(tree):
    """The relations, functions and constants in a formula, as (kind, name, number of inputs)."""
    found = set()

    def of_term(t, bound):
        if t[0] == "name":
            if t[1] not in bound:
                found.add(("constant", t[1], 0))
        else:
            found.add(("function", t[1], len(t) - 2))
            for part in t[2:]:
                of_term(part, bound)

    def of(tree, bound):
        op = tree[0]
        if op in ("forall", "exists"):
            of(tree[3], bound | {tree[1]})
        elif op in ("=", "rel"):
            if op == "rel":
                found.add(("relation", tree[1], len(tree) - 2))
            for t in tree[1 if op == "=" else 2:]:
                of_term(t, bound)
        elif op not in ("true", "false"):
            for part in tree[1:]:
                of(part, bound)
    of(basic(tree), frozenset())
    return found


_ARITHMETIC = {"integers": "every statement about whole numbers that is true because of what +, -, < and multiples mean",
               "reals": "every statement about real numbers that is true because of what +, -, < and multiples mean"}
_RESERVED = {("function", "+", 2), ("function", "-", 2), ("function", "-", 1), ("function", "*", 2), ("function", "^", 2), ("function", "/", 2),
             ("relation", "<", 2), ("relation", "<=", 2)}


def _closed(tree, names):
    for x in reversed(names):
        tree = ("forall", x, None, tree)
    return tree


def _exists(tree, name):
    """The x in front of "forall x: exists! y: ...", and the rest."""
    names = []
    while tree[0] == "forall" and tree[2] is None and tree[1] not in names:
        names.append(tree[1])
        tree = tree[3]
    if tree[0] not in ("exists", "exists!"):
        raise ValueError(f"{name} must be like \"forall x: exists! y: ...\"")
    if tree[0] == "exists" and names:
        raise ValueError(f"{name} needs \"exists!\", because a function needs just one value for each x")
    return names, tree


def _called(tree, sign, name):
    """What "forall x: exists! y: ..." says about the y when it is called sign(x)."""
    names, (_, y, inside, body) = _exists(tree, name)
    term = ("call", sign, *(("name", x) for x in names)) if names else ("name", sign)
    body = _put(body, {y: term})
    if inside is not None:
        within = ("rel", "in", term, inside)
        body = ("and", within, *(body[1:] if body[0] == "and" else (body,)))
    return _closed(body, names)


class Theorem:
    """Something in a `Theory`: a theorem, or an axiom, a definition or an assumption.

    A theory makes these. ``T["name"]`` gives one of them.

    See Also
    --------
    Theory : Where theorems come from.

    Notes
    -----
    A theorem can only come from the rules of logic. They are in one small file, and everything else, such as the search
    that fills in small steps, has to go through them. So a mistake somewhere else can't make a wrong theorem.

    Examples
    --------
    >>> T = Theory.groups()
    >>> t = T.prove("left cancellation", "forall a, b, c: a*b = a*c -> b = c", '''
    ...     take a, b, c
    ...     suppose a*b = a*c
    ...     inv(a)*(a*b) = inv(a)*(a*c)
    ...     (inv(a)*a)*b = (inv(a)*a)*c    by associative
    ...     by left inverse, left identity
    ... ''')
    >>> t
    <theorem left cancellation: ∀a, b, c: a*b = a*c → b = c>
    >>> t.rests_on
    ('associative', 'left identity', 'left inverse')
    >>> t.is_proven, t.check()
    (True, True)
    """

    __slots__ = {"name": "What it is called in the theory.",
                 "kind": "\"theorem\", \"axiom\", \"schema\" for an axiom for any formula, \"definition\" or \"assumed\".",
                 "text": "The proof as it was written. Empty if ashmath found it.",
                 "uses": "The names of what the proof uses directly.",
                 **dict.fromkeys(("_theory", "_sequent", "_tree", "_letter", "_source", "_plan"))}

    def __init__(self):
        raise TypeError("a Theorem comes from a Theory: use its prove or assume")

    @classmethod
    def _make(cls, theory, name, kind, tree, sequent=None, text="", uses=(), letter=None, source=None,
              plan=None):
        new = object.__new__(cls)
        new.name, new.kind, new.text, new.uses = name, kind, text, tuple(uses)
        new._theory, new._sequent, new._tree, new._letter, new._source = theory, sequent, tree, letter, source
        new._plan = plan
        return new

    def _in(self, theory):
        return Theorem._make(theory, self.name, self.kind, self._tree, self._sequent, self.text, self.uses, self._letter,
                             self._source, self._plan)

    @property
    def statement(self):
        """What it says, as a FirstOrderFormula."""
        return FirstOrderFormula._of(self._tree)

    @property
    def rests_on(self):
        """The names of the axioms and assumptions that it needs, also through other theorems and definitions.
        An axiom rests on itself."""
        return self._theory._resting(self)

    @property
    def assumptions(self):
        """The names of what it needs that was assumed without a proof."""
        return tuple(name for name in self.rests_on if self._theory[name].kind == "assumed")

    @property
    def definitions(self):
        """The names of the definitions that it needs."""
        if self.kind == "schema":
            return ()
        labels = self._theory._labels
        names = {labels[form] for form in self._sequent.given if form in labels}
        return tuple(name for name in self._theory if name in names and self._theory[name].kind == "definition")

    @property
    def is_proven(self):
        """Does it need nothing but axioms? False if something it rests on is only assumed."""
        return not self.assumptions

    def check(self):
        """Go through every step down to the axioms once more. True if they are all right."""
        return self.kind == "schema" or check(self._sequent) and all(
            self._theory._is_true_for_numbers(tree) for form, tree in self._sequent.given.items()
            if form not in self._theory._labels and self._theory._instances[form][0] == self._theory._numbers_name)

    @property
    def _says(self):
        """The statement as text. The axiom of arithmetic is more than one formula."""
        if self.kind == "schema" and self._letter is None:
            return _ARITHMETIC[self._theory._numbers]
        return _write(self._tree, symbols=True)

    def outline(self):
        """The proof in short lines for people. If it was written, that is its text. For one that ashmath found, each line
        shows in square brackets where it comes from: an axiom or theorem, or the lines before it.

        The x, y, ... in a line are about all things. Other letters are names that were given on the way, so a line
        with "suppose the opposite" is about some things for which the statement is false. ⊥ is a contradiction."""
        if self.kind != "theorem":
            return ""
        if self._plan:
            return self._plan.lines
        text = self.text.expandtabs().strip("\n").rstrip()
        if not text.strip():
            return f"by {', '.join(self.uses)}" if self.uses else "by logic alone"
        indent = min(len(line) - len(line.lstrip()) for line in text.split("\n") if line.strip())
        return "\n".join(line[indent:] for line in text.split("\n"))

    def formal_proof(self):
        """Every single step of the proof as text, with the rule of logic that gives it and the steps that it needs."""
        if self._sequent is None or self.kind != "theorem":
            return f"1. {self._says}   [{_KINDS[self.kind]}]"
        known = {id(t._sequent): t.name for t in self._theory._entries.values() if t is not self and t._sequent is not None}
        lines, numbers = [], {}
        for p in _own_steps(self._sequent, known):
            numbers[id(p)] = len(lines) + 1
            if id(p) in known:
                why = known[id(p)]
            else:
                why = p.rule + (" " + ", ".join(str(numbers[id(q)]) for q in p.parents) if p.parents else "")
            lines.append((_write(p.says, symbols=True), why))
        wide = min(70, max(len(says) for says, _ in lines))
        return "\n".join(f"{k:>{len(str(len(lines)))}}. {says:<{wide}}   [{why}]" for k, (says, why) in enumerate(lines, 1))

    def __repr__(self):
        named = f" {self.name}" if self.name else ""
        return f"<{'assumed' if self.kind == 'assumed' else 'axiom' if self.kind == 'schema' else self.kind}{named}: {self._says}>"

    def __str__(self):
        lines = [f"{self.name or 'Theorem'} ({_KINDS[self.kind]})", self._says]
        if self.kind == "theorem":
            lines.append("Proof:" if self.text.strip() else "Proof, found by ashmath:")
            lines += ["    " + line for line in self.outline().split("\n")]
            lines.append(f"Rests on: {', '.join(self.rests_on) or 'nothing but logic'}")
            if self.assumptions:
                lines.append(f"Not proven yet: {', '.join(self.assumptions)}")
        return "\n".join(lines)

    def __reduce__(self):      # for pickle and copy
        if self.name is None:
            return _again, (self._theory, str(self.statement), self._plan.saved() if self._plan else self.text)
        return _get, (self._theory, self.name)


def _own_steps(last, known):
    """The steps of a proof, down to other theorems."""
    found, seen, todo = [], set(), [(last, False)]
    while todo:
        p, ready = todo.pop()
        if ready:
            found.append(p)
        elif id(p) not in seen:
            seen.add(id(p))
            todo.append((p, True))
            if id(p) not in known:
                todo.extend((q, False) for q in reversed(p.parents))
    return found


class Theory:
    """Some axioms, and the theorems that are proven from them.

    Parameters
    ----------
    name : str
        What to call it.
    axioms : dict or list, optional
        The axioms as text or FirstOrderFormula, as {name: axiom}. In a list they are called axiom 1, axiom 2, ...
    constants : str or list of str, optional
        The names that stand for one fixed thing, such as ``"e"``. Every other name in an axiom or theorem needs a
        "for all" or "there exists". Numbers are always constants.
    schemas : dict, optional
        Axioms with a relation P that stands for any formula, as {name: axiom}, such as induction:
        ``"P(0) and (forall n: P(n) -> P(n + 1)) -> forall n: P(n)"``. Each is one axiom for every formula.

    Raises
    ------
    ValueError
        If something isn't a formula, or a name in it isn't known.

    See Also
    --------
    Theorem : What prove and assume give.
    InteractiveProof : Proofs one step at a time, from start_proof.
    ProofError : When a proof doesn't work.
    RewriteSystem : Rules that decide which terms are equal.
    zfc_axiom : The axioms of set theory.
    formal_theory : Theories that have many theorems already.

    Notes
    -----
    ``T.prove(name, statement, proof)`` checks a proof, and only adds the theorem if every step follows. ``T.assume(name,
    statement)`` adds something without a proof, and everything that uses it remembers that. Prove it later under
    the same name, and all of that is proven too.

    The proof is text with one step in each line:

    ==============================  =====================================================================
    Line                            What it does
    ==============================  =====================================================================
    ``x*e = x  by a, b``            shows this from a and b and the lines before it. by can be left out
    ``= y  by a``                   goes on with the last line, as in x*e = ... = y
    ``... as h``                    gives what the line says a name, for by
    ``take x``                      to show "for all x", take any x
    ``suppose p``                   to show "p -> q", suppose p. Or suppose the opposite of the goal
    ``obtain x where p  by a``      something like this exists, so call it x
    ``use t``                       to show "there exists x", it is enough to show it for t
    ``show p:``                     shows p by the lines below it, further to the right
    ``case p:``                     the proof if p holds, below it. One of the cases must always hold
    ``by a, b``                     the goal follows from these
    ``contradiction  by a``         what is known can't be
    ``# ...``                       a remark
    ==============================  =====================================================================

    After by come names of axioms, theorems, definitions and lines. ``by a with x: t`` uses a for x = t, and
    ``by induction with P(n): 0 + n = n`` says which formula an axiom with P is about. If the goal is like the end of that
    axiom, as "for all n" is for induction, it finds the formula itself.

    Without a proof, prove looks for one itself. It tries small steps first, then superposition, which is the method of the
    strongest automatic provers, and inductions with smaller theorems that it finds on the way. That often works for
    theorems that take a page in a book, and rarely for more. ``print(theorem)`` shows what it found, and ``seconds``
    says how long to look.

    The logic is classical first-order logic with equality. ``x > y`` means ``y < x``, and other signs mean only what the
    axioms say.

    Examples
    --------
    >>> T = Theory("Groups", {"associative": "forall x, y, z: (x*y)*z = x*(y*z)", "identity": "forall x: e*x = x",
    ...                       "inverse": "forall x: inv(x)*x = e"}, constants="e")
    >>> T.prove("right inverse", "forall x: x*inv(x) = e", '''
    ...     take x
    ...     x*inv(x) = e*(x*inv(x))                         by identity
    ...              = (inv(inv(x))*inv(x))*(x*inv(x))      by inverse
    ...              = inv(inv(x))*((inv(x)*x)*inv(x))      by associative
    ...              = inv(inv(x))*inv(x)                   by inverse, identity
    ...              = e                                    by inverse
    ... ''')
    <theorem right inverse: ∀x: x*inv(x) = e>
    >>> T.prove("right identity", "forall x: x*e = x", "by right inverse, associative, inverse, identity")
    <theorem right identity: ∀x: x*e = x>

    What if all groups were commutative?

    >>> T.assume("commutative", "forall x, y: x*y = y*x")
    <assumed commutative: ∀x, y: x*y = y*x>
    >>> t = T.prove("squares", "forall x, y: (x*y)*(x*y) = (x*x)*(y*y)", "by commutative, associative")
    >>> t.is_proven, t.rests_on
    (False, ('associative', 'commutative'))
    >>> T.consequences("commutative")
    ['squares']

    A proof that ashmath finds by itself:

    >>> G = Theory.groups()
    >>> print(G.prove("inverse of a product", "forall x, y: inv(x*y) = inv(y)*inv(x)"))
    inverse of a product (theorem)
    ∀x, y: inv(x*y) = inv(y)*inv(x)
    Proof, found by ashmath:
         1. e*x = x                        [left identity]
         2. x*y*z = x*(y*z)                [associative]
         3. inv(x)*x = e                   [left inverse]
         4. inv(x)*(x*y) = y               [from 3, 2, 1]
         5. inv(inv(x))*e = x              [from 3, 4]
         6. inv(inv(inv(x)))*x = e         [from 5, 4]
         7. inv(inv(x)) = x                [from 6, 4, 5]
         8. x*e = x                        [from 5, 7]
         9. x*inv(x) = e                   [from 7, 3]
        10. x*(y*inv(x*y)) = e             [from 9, 2]
        11. x*inv(y*x) = inv(y)            [from 10, 4, 8]
        12. inv(x*y) = inv(y)*inv(x)       [from 11, 4]
        13. inv(x1*y1) ≠ inv(y1)*inv(x1)   [suppose the opposite]
        14. ⊥                              [from 13, 12]
    Rests on: associative, left identity, left inverse
    """

    def __init__(self, name, axioms=None, constants=(), schemas=None):
        self.name = str(name)
        self._entries, self._constants = {}, set()
        self._labels = {}                             # {same_form: name} of what sequents can rest on
        self._instances = {}                          # {same_form: name of the schema}
        self._history = []
        self._numbers = self._numbers_name = None     # "integers" or "reals" for a theory about them
        self._extend(axioms, constants, schemas)

    def _add_arithmetic(self, name, numbers):
        """Add all that is true about + and < as an axiom."""
        self._new_name(name)
        self._numbers, self._numbers_name = numbers, name
        self._entries[name] = Theorem._make(self, name, "schema", ("true",))
        self._history.append(("_add_arithmetic", (name, numbers)))

    def _is_true_for_numbers(self, tree):
        if self._numbers == "integers" and any(sign[1] == "/" for sign in _signs(tree)):
            return False                              # x/2 isn't a whole number for each x
        try:
            return holds_always(tree, self._numbers == "integers", True) is True
        except ValueError:
            return False

    def _is_false_for_numbers(self, tree):
        """Is it certainly false for some numbers? Only for statements without products, other signs and constants."""
        if _free(tree):
            return False
        try:
            return holds_always(tree, self._numbers == "integers") is False
        except ValueError:
            return False

    def _true_for_numbers(self, tree):
        """A sequent for a statement that the axiom of arithmetic gives. A ValueError if it isn't one of them."""
        if not self._is_true_for_numbers(tree):
            raise ValueError("this doesn't follow from arithmetic")
        return self._instance(self._numbers_name, tree)

    def _extend(self, axioms, constants, schemas):
        axioms = _named(axioms, len([t for t in self._entries.values() if t.kind == "axiom"]))
        schemas = _named(schemas, 0)
        constants = constants.replace(",", " ").split() if isinstance(constants, str) else list(constants)
        for c in constants:
            if not (isinstance(c, str) and c.isidentifier()):
                raise ValueError(f"{c!r} can't be the name of a constant")
        self._constants.update(constants)
        for name, text in axioms.items():
            self._new_name(name)
            self._add_given(name, self._read(text), "axiom")
        for name, text in schemas.items():
            self._new_name(name)
            tree = self._read(text)
            if not any(kind == "relation" and sign == "P" for kind, sign, _ in _signs(tree)):
                raise ValueError(f"{name} needs a relation P that stands for any formula")
            self._entries[name] = Theorem._make(self, name, "schema", tree, letter="P")
        for t in self._entries.values():
            if t.kind != "schema" and any(sign[:2] == ("relation", "P") for sign in _signs(t._tree)) and self._schemas():
                raise ValueError(f"{t.name} can't use P, because it stands for any formula in {self._schemas()[0]}")
        self._history.append(("_extend", ({name: str(self[name].statement) for name in axioms}, constants,
                                          {name: str(self[name].statement) for name in schemas})))

    # ----- adding -----

    def _new_name(self, name):
        if not isinstance(name, str) or not name.strip() or name != " ".join(name.split()) or "," in name or \
                {"by", "as", "with"} & set(name.split()) or "#" in name:
            raise ValueError(f"{name!r} can't be a name: it must be text without commas, # and the words by, as and with")
        if name in self._entries:
            raise ValueError(f"there is already something called {name!r} here")

    def _read(self, text):
        tree = FirstOrderFormula(text)._tree
        self._known(tree, _free(tree) - self._constants)
        return tree

    @staticmethod
    def _known(tree, unknown):
        if unknown:
            x = min(unknown)
            raise ValueError(f"{x} is free in {_write(tree)!r}. Put \"forall {x}:\" in front, or list it in the constants")

    def _add_given(self, name, tree, kind, source=None):
        form = same_form(tree)
        if form in self._labels:
            raise ValueError(f"{name} says the same as {self._labels[form]}")
        self._labels[form] = name
        t = self._entries[name] = Theorem._make(self, name, kind, tree, assume(tree), source=source)
        return t

    def assume(self, name, statement):
        """Add something without a proof. Everything that uses it says so in ``.assumptions``.

        prove with the same name proves it later."""
        self._new_name(name)
        t = self._add_given(name, self._read(statement), "assumed")
        self._history.append(("assume", (name, str(t.statement))))
        return t

    def prove(self, name, statement=None, proof=None, seconds=10):
        """Check a proof and add the theorem, which it returns. The class shows how to write proofs.

        Without a proof it looks for one with everything that is in the theory, for at most about so many seconds. For
        something that was assumed before, statement can be left out. A ProofError tells which line doesn't work, or
        that no proof was found."""
        old = self._entries.get(name)
        if old is None:
            self._new_name(name)
            if statement is None:
                raise ValueError(f"there is nothing called {name!r} yet, so give a statement")
        elif old.kind != "assumed":
            raise ValueError(f"there is already something called {name!r} here")
        tree = old._tree if statement is None else self._read(statement)
        if old is not None and same_form(tree) != same_form(old._tree):
            raise ValueError(f"{name} was assumed as {_write(old._tree)!r}, which is something else")
        t = self._proven(name, tree, proof, old, seconds)
        if old is None:
            self._entries[name] = t
        else:
            if name in self._resting(t):
                raise ProofError(f"this proof goes in a circle, because it uses {name} itself or something that rests on it")
            form = same_form(tree)
            del self._labels[form]
            self._entries[name] = t                   # in the same place as before
            for other in self._entries.values():
                if other._sequent is not None and other is not t and form in other._sequent.given:
                    other._sequent = derive("already proven", t._sequent, other._sequent)
        self._history.append(("prove", (name, str(t.statement), t._plan.saved() if t._plan else t.text or None)))
        return t

    def start_proof(self, name, statement=None):
        """Prove something one step at a time, and see what is left after each step. Gives an InteractiveProof.

        For something that was assumed before, statement can be left out."""
        from ..interactive_proofs import InteractiveProof
        return InteractiveProof(self, name, statement)

    def _proven(self, name, tree, proof, old=None, seconds=10):
        script, plan = _Script(self), None
        if proof is None:
            sequent, plan = script.on_its_own(tree, [t for t in self._entries.values() if t is not old], seconds)
        elif isinstance(proof, tuple):                # a Plan that was saved
            (sequent, plan), proof = script.again(proof), None
        else:
            if not isinstance(proof, str):
                raise TypeError("a proof is text")
            sequent = script.prove(tree, proof)
        if same_form(sequent.says) != same_form(tree) or \
                any(form not in self._labels and form not in self._instances for form in sequent.given):
            raise AssertionError("the proof shows something else")
        if sequent.says != tree or any(sequent is t._sequent for t in self._entries.values()):
            sequent = derive("same meaning", sequent, data=(tree,))
        used = {script.cited[id(p)] for p in _own_steps(sequent, script.cited) if id(p) in script.cited}
        return Theorem._make(self, name, "theorem", tree, sequent, proof or "", [n for n in self._entries if n in used], plan=plan)

    def follows(self, statement, by=None, seconds=10):
        """Try to prove something without adding it. Gives a Theorem without a name, or None if it finds no proof.

        by has names to use, as in a proof: "associative, identity". Otherwise it uses everything, for at most about so
        many seconds. None doesn't mean that it is false, only that no proof was found. counterexample can show that it
        doesn't follow."""
        try:
            return self._proven(None, self._read(statement), None if by is None else "by " + by, seconds=seconds)
        except ProofError:
            return None

    def define(self, name, definition):
        """Add a new relation, function or constant by saying what it means, and give the definition a name.

        A definition is like ``"x <= y <-> exists z: x + z = y"`` for a relation, ``"double(x) = x + x"`` for a function,
        and ``"2 = 1 + 1"`` for a constant. "For all x, y" in front can be left out."""
        self._new_name(name)
        tree = FirstOrderFormula(definition)._tree
        while tree[0] == "forall" and tree[2] is None:
            tree = tree[3]
        if tree[0] == "<->" and basic(tree[1])[0] == "rel":
            head = tree[1]
            inputs, sign = list(head[2:]), ("relation", basic(head)[1], len(head) - 2)
        elif tree[0] == "=" and tree[1][0] == "call":
            inputs, sign = list(tree[1][2:]), ("function", tree[1][1], len(tree[1]) - 2)
        elif tree[0] == "=":
            inputs, sign = [], ("constant", tree[1][1], 0)
        else:
            raise ValueError("a definition is like \"x <= y <-> ...\" or \"f(x) = ...\", with the new sign alone on the left")
        names = [t[1] for t in inputs]
        if any(t[0] != "name" or t[1].isdigit() or t[1] in self._constants for t in inputs) or len(set(names)) < len(names):
            raise ValueError("the new sign must be about different variables, as in f(x, y)")
        self._must_be_new(sign, tree[2] if tree[0] == "<->" else ("=", tree[2], tree[2]))
        self._known(tree, (_free(tree[2]) if tree[0] == "<->" else _names_of_term(tree[2])) - set(names) - self._constants)
        t = self._add_given(name, _closed(tree, names), "definition")
        if sign[0] == "constant" and not sign[1].isdigit():
            self._constants.add(sign[1])
        self._history.append(("define", (name, str(t.statement))))
        return t

    def define_unique(self, sign, theorem):
        """Give a name to the one thing that a theorem says exists.

        From the theorem "forall x: exists! y: x + y = 0", ``define_unique("neg", ...)`` makes the function neg, with the
        definition "forall x: x + neg(x) = 0". Without a "for all" it makes a constant, and then "exists" is enough."""
        self._new_name(sign)
        source = self[theorem]
        if source.kind == "schema":
            raise ValueError(f"{theorem} is about any formula, so prove it for one first")
        names, _ = _exists(source._tree, theorem)
        term = ("call", sign, *(("name", x) for x in names)) if names else ("name", sign)
        reader = _Reader(_write(("=", term, term)))
        if reader.whole(reader.formula) != ("=", term, term):
            raise ValueError(f"{sign!r} can't be the sign of a {'function' if names else 'constant'}")
        if any(sign[:2] == ("relation", letter) for letter in self._letters(source) for sign in _signs(source._tree)):
            raise ValueError(f"{theorem} is about any relation, so prove it for one first")
        self._must_be_new(("function" if names else "constant", sign, len(names)), source._tree)
        t = self._add_given(sign, _called(source._tree, sign, theorem), "definition", source=theorem)
        if not names:
            self._constants.add(sign)
        self._history.append(("define_unique", (sign, theorem)))
        return t

    def include(self, theory, signs, named="{}"):
        """Use the theorems of another theory here, with other signs. Gives a list of the names of what was added.

        signs says what to write in place of the signs of the other theory. In rings, + is a commutative group:
        ``R.include(Theory.groups(), {"x*y": "x + y", "e": "0", "inv(x)": "-x"}, "{} for +")``. Then all theorems about groups
        hold for +, and "left cancellation" is called "left cancellation for +" here. A sign that isn't in signs stays as it is.

        The axioms of the other theory must hold here. Those that aren't here yet are proven, and a ValueError tells which
        one can't be. Its definitions come too, and what is here already isn't added again. What rests on something that is
        only assumed there is left out. It doesn't work with axioms for any formula, such as induction."""
        before = {name: value.copy() for name, value in vars(self).items() if isinstance(value, (dict, set, list))}
        try:
            added = include(self, theory, signs, named)
        except Exception:
            vars(self).update(before)
            raise
        self._history = before["_history"] + [("include", (theory.extend(theory.name), dict(signs), named))]
        return added

    def _must_be_new(self, sign, *others):
        if self._numbers and (sign in _RESERVED or sign[0] == "constant" and sign[1].isdigit()):
            raise ValueError(f"{sign[1]} already means something, so it can't be defined")
        given = [tree for _, tree in self._instances.values()]
        used = set().union(*map(_signs, [*(t._tree for t in self._entries.values()), *given, *others]))
        if sign in used or sign[0] == "constant" and sign[1] in self._constants:
            raise ValueError(f"{sign[1]} already means something, so it can't be defined")

    # ----- axioms for any formula -----

    def _schemas(self):
        return [t.name for t in self._entries.values() if t.kind == "schema"]

    def _letters(self, t):
        """The relations in it that can be any formula, because no axiom that it rests on says something about them."""
        if t.kind == "schema":
            return {t._letter} - {None}
        fixed = {sign for form, tree in t._sequent.given.items()
                 if form in self._labels or self._instances[form][0] == self._numbers_name for sign in _signs(tree)}
        return {name for kind, name, inputs in _signs(t._tree)
                if kind == "relation" and name.isidentifier() and name != "in" and (kind, name, inputs) not in fixed}

    def _fitting(self, t, goal):
        """If the statement ends with "forall n: P(n)", the (P, inputs, formula) that makes it end with the goal."""
        tree, front = basic(t._tree), []
        while tree[0] in ("->", "forall"):
            front = front + [tree[1]] if tree[0] == "forall" else []
            tree = tree[2] if tree[0] == "->" else tree[3]
        if tree[0] != "rel" or len(tree) < 3 or tree[1] not in self._letters(t):
            return None
        names = [part[1] for part in tree[2:]]
        if len(set(names)) < len(names) or names != front[-len(names):] or any(part[0] != "name" for part in tree[2:]):
            return None
        inputs, goal = [], basic(goal)
        for _ in names:
            if goal[0] != "forall" or goal[1] in inputs:
                return None
            inputs.append(goal[1])
            goal = goal[3]
        return tree[1], tuple(inputs), goal

    def _for_formula(self, t, letter, inputs, formula):
        """A sequent for the statement with a formula in place of a relation, closed with "for all" for its other names."""
        if letter not in self._letters(t):
            raise ValueError(f"{letter} doesn't stand for any formula in {t.name}")
        if any(sign[:2] == ("relation", letter) and sign[2] != len(inputs) for sign in _signs(t._tree)):
            raise ValueError(f"{letter} needs another number of inputs in {t.name}")
        if len(set(inputs)) < len(inputs) or any(not x.isidentifier() for x in inputs):
            raise ValueError(f"the inputs of {letter} must be different names")
        others = sorted(_free(formula) - set(inputs) - self._constants)
        if t.kind == "schema":
            return self._instance(t.name, _closed(put_relation(t._tree, letter, inputs, formula), others))
        p = derive("for any relation", t._sequent, data=(letter, inputs, formula))
        for form, tree in t._sequent.given.items():
            new = put_relation(tree, letter, inputs, formula)
            if same_form(new) == form:
                continue
            name, _ = self._instances[form]           # only these can have the letter in them
            free = [x for x in others if _has_name(same_form(new), x)]
            given = self._instance(name, _closed(new, free))
            for x in free:
                given = derive("for this one", given, data=(("name", x),))
            p = derive("already proven", given, p)
        for x in reversed(others):
            p = derive("for any", p, data=(x, ("forall", x, None, p.says)))
        return p

    def _instance(self, name, tree):
        form = same_form(tree)
        if form not in self._labels:
            self._instances.setdefault(form, (name, tree))
        return assume(tree)

    # ----- looking -----

    def _resting(self, t):
        if t.kind == "schema":
            return (t.name,)
        found, seen, todo = set(), set(), [t]
        while todo:
            t = todo.pop()
            for form in t._sequent.given:
                if form in self._labels:
                    name = self._labels[form]
                    source = self._entries[name]
                    if source.kind != "definition":
                        found.add(name)
                    elif source._source and name not in seen:
                        seen.add(name)
                        todo.append(self._entries[source._source])
                else:
                    found.add(self._instances[form][0])
        return tuple(name for name in self._entries if name in found)

    def consequences(self, name):
        """The names of all theorems that rest on this axiom or assumption."""
        self[name]
        return [t.name for t in self._entries.values() if t.kind == "theorem" and name in t.rests_on]

    @property
    def axioms(self):
        """The names of the axioms, also of those for any formula."""
        return self._of("axiom", "schema")

    @property
    def definitions(self):
        """The names of the definitions."""
        return self._of("definition")

    @property
    def assumptions(self):
        """The names of what is assumed and not proven yet."""
        return self._of("assumed")

    @property
    def theorems(self):
        """The names of the theorems, in the order they were added."""
        return self._of("theorem")

    def _of(self, *kinds):
        return [t.name for t in self._entries.values() if t.kind in kinds]

    def extend(self, name, axioms=None, constants=(), schemas=None):
        """A new theory with everything in this one, and more axioms. This one stays as it is."""
        new = object.__new__(Theory)
        new.name = str(name)
        new._entries = {key: t._in(new) for key, t in self._entries.items()}
        new._constants, new._labels, new._instances = set(self._constants), dict(self._labels), dict(self._instances)
        new._history = list(self._history)
        new._numbers, new._numbers_name = self._numbers, self._numbers_name
        new._extend(axioms, constants, schemas)
        return new

    def _finite(self):
        if self._schemas():
            raise ValueError(f"{self._schemas()[0]} is one axiom for each formula, so no program can check that a structure has them all")
        return [t.statement for t in self._entries.values() if t.kind != "theorem"]

    def model(self, size=range(1, 5)):
        """A finite Structure where all axioms, definitions and assumptions hold, or None if there is none of these sizes.

        If there is one, they don't contradict each other. It can't be used with axioms for any formula."""
        return find_model(self._finite(), size)

    def counterexample(self, statement, size=range(1, 5)):
        """A finite Structure where the axioms, definitions and assumptions hold but the statement doesn't.

        If there is one, no proof of it exists. None only says that there is none of these sizes."""
        return find_model(self._finite() + [FirstOrderFormula._of(("not", self._read(statement)))], size)

    def graph(self):
        """A DirectedGraph with an arrow from each axiom or theorem to the theorems that use it directly.

        In a drawing the axioms are at the bottom, and each theorem is above everything that it uses."""
        from ..graph_theory.directed import DirectedGraph
        uses = {t.name: t.uses + ((t._source,) if t._source else ()) for t in self._entries.values()}
        return DirectedGraph([(other, name) for name in uses for other in uses[name]], on=[*uses], places=_drawn(uses))

    def __getitem__(self, name):
        if name not in self._entries:
            raise KeyError(f"there is nothing called {name!r} in {self.name}")
        return self._entries[name]

    def __contains__(self, name):
        return name in self._entries

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def __repr__(self):
        counts = [("axiom", len(self.axioms)), ("definition", len(self.definitions)), ("assumption", len(self.assumptions)),
                  ("theorem", len(self.theorems))]
        shown = [f"{n} {word}{'s' if n > 1 else ''}" for word, n in counts if n]
        return f"<theory {self.name}: {', '.join(shown) or 'empty'}>"

    def __str__(self):
        lines = [self.name]
        for title, names in [("Axioms", self.axioms), ("Definitions", self.definitions), ("Assumed, not proven", self.assumptions),
                             ("Theorems", self.theorems)]:
            if names:
                lines += ["", title] + [f"    {name}: {self[name]._says}" +
                                        (f"   (rests on {_listed(self[name].assumptions)})"
                                         if title == "Theorems" and self[name].assumptions else "") for name in names]
        return "\n".join(lines)

    def __reduce__(self):      # for pickle and copy. Every proof is checked again
        return _replayed, (self.name, self._history)

    # ----- ready-made theories -----

    @classmethod
    def groups(cls, commutative=False):
        """The theory of groups, with ``*``, ``e`` and ``inv(x)``. Only the axioms for one side are given, so the
        other side can be proven."""
        axioms = {"associative": "forall x, y, z: (x*y)*z = x*(y*z)", "left identity": "forall x: e*x = x",
                  "left inverse": "forall x: inv(x)*x = e"}
        if commutative:
            axioms["commutative"] = "forall x, y: x*y = y*x"
        return cls("Commutative groups" if commutative else "Groups", axioms, "e")

    @classmethod
    def rings(cls):
        """The theory of rings with 1, with ``+``, ``*``, ``0``, ``1`` and ``-x``."""
        return cls("Rings", {
            "add associative": "forall x, y, z: (x + y) + z = x + (y + z)", "add commutative": "forall x, y: x + y = y + x",
            "add zero": "forall x: x + 0 = x", "add negative": "forall x: x + -x = 0",
            "times associative": "forall x, y, z: (x*y)*z = x*(y*z)", "times one": "forall x: x*1 = x and 1*x = x",
            "left distributive": "forall x, y, z: x*(y + z) = x*y + x*z",
            "right distributive": "forall x, y, z: (x + y)*z = x*z + y*z"})

    @classmethod
    def orders(cls, total=False):
        """The theory of partial orders with ``<=``, or of those where any two things can be compared."""
        axioms = {"reflexive": "forall x: x <= x", "antisymmetric": "forall x, y: x <= y and y <= x -> x = y",
                  "transitive": "forall x, y, z: x <= y and y <= z -> x <= z"}
        if total:
            axioms["total"] = "forall x, y: x <= y or y <= x"
        return cls("Total orders" if total else "Partial orders", axioms)

    @classmethod
    def peano(cls):
        """The whole numbers from 0 up, by the axioms of Peano, with ``s(n)`` for the next number, ``+`` and ``*``.
        ``induction`` holds for any formula. 1 and ``<=`` are defined."""
        T = cls("Peano arithmetic", {
            "zero is first": "forall n: s(n) != 0", "next is different": "forall m, n: s(m) = s(n) -> m = n",
            "add zero": "forall n: n + 0 = n", "add next": "forall m, n: m + s(n) = s(m + n)",
            "times zero": "forall n: n*0 = 0", "times next": "forall m, n: m*s(n) = m*n + m"},
            schemas={"induction": "P(0) and (forall n: P(n) -> P(s(n))) -> (forall n: P(n))"})
        T.define("one", "1 = s(0)")
        T.define("at most", "m <= n <-> (exists k: m + k = n)")
        return T

    @classmethod
    def integers(cls):
        """The whole numbers ..., -1, 0, 1, 2, ... with ``+``, ``-``, ``*``, ``<`` and ``<=``, for proofs that calculate.

        ``arithmetic`` is an axiom for each statement that `decide_arithmetic` finds to be true, so steps like
        ``x < y -> 2*x + 1 < 2*y`` need no proof. What is between signs of your own, such as f(x), counts as any number. ``product``
        says that products of numbers from 0 up aren't below 0. ``division`` is about div(x, y) and mod(x, y), which round down as // and %
        do in Python. ``induction`` shows something for each number from the same for all smaller ones that aren't below 0."""
        T = cls("Integers", {
            "product": "forall x, y: 0 <= x and 0 <= y -> 0 <= x*y",
            "division": "forall x, y: y != 0 -> x = y*div(x, y) + mod(x, y) and (y > 0 -> 0 <= mod(x, y) and mod(x, y) < y)"
                        " and (y < 0 -> y < mod(x, y) and mod(x, y) <= 0)"},
            schemas={"induction": "(forall n: (forall m: 0 <= m and m < n -> P(m)) -> P(n)) -> (forall n: P(n))"})
        T._add_arithmetic("arithmetic", "integers")
        return T

    @classmethod
    def reals(cls):
        """The real numbers with ``+``, ``-``, ``*``, ``<`` and ``<=``, for proofs that calculate. ``arithmetic`` and ``product`` are
        like those of `Theory.integers`, and ``x/2`` works for any number that isn't 0 in place of 2."""
        T = cls("Real numbers", {"product": "forall x, y: 0 <= x and 0 <= y -> 0 <= x*y"})
        T._add_arithmetic("arithmetic", "reals")
        return T

    @classmethod
    def zfc(cls):
        """Set theory with the axioms of zfc_axioms. ``separation`` and ``replacement`` hold for any formula P(x) and
        P(x, y). ``subset(x, y)`` is defined."""
        T = cls("ZFC", {axiom.name: axiom.formula for axiom in zfc_axioms()},
                schemas={"separation": zfc_axiom("separation", "P(x)").formula,
                         "replacement": zfc_axiom("replacement", "P(x, y)").formula})
        T.define("subset", "subset(x, y) <-> (forall z: z in x -> z in y)")
        return T


def _named(things, start):
    if things is None:
        return {}
    if isinstance(things, (str, FirstOrderFormula)):
        raise TypeError("give a dict or a list of axioms")
    return dict(things) if isinstance(things, dict) else {f"axiom {k}": a for k, a in enumerate(things, start + 1)}


def _drawn(uses, wide=3):
    """Places for the points of a drawing where each one is above all that it uses. wide is how far apart they are in a row."""
    rows, level, todo = {}, {}, list(uses)
    while todo:                                   # something proven later can come before what it uses
        name = todo.pop(0)
        if any(other not in level for other in uses[name]):
            todo.append(name)
            continue
        level[name] = max((level[other] + 1 for other in uses[name]), default=0)
        rows.setdefault(level[name], []).append(name)
    return _rows_drawn(rows, uses, wide)


def _rows_drawn(rows, uses, wide):
    """Places in rows from the bottom up, each row moved sideways so that few arrows go through other points."""
    places = {}
    for n, row in rows.items():
        if n:
            row = sorted(row, key=lambda name: sum(places[other][0] for other in uses[name]) / len(uses[name]))

        def moved(shift):
            return {name: ((k - (len(row) - 1) / 2) * wide + shift, 2 * n) for k, name in enumerate(row)}

        def crowded(shift):
            """How many points are close to an arrow to this row, and on equal terms how far it moved."""
            close = 0
            for name, (x, y) in moved(shift).items():
                for other in uses[name]:
                    a, b = places[other]
                    for u, v in places.values():
                        if b < v < y and abs(a + (x - a) * (v - b) / (y - b) - u) < 0.4:
                            close += 1
            return close, abs(shift), shift
        places.update(moved(min((k / 4 for k in range(-4 * wide, 4 * wide + 1)), key=crowded)))
    return places


def _replayed(name, history):
    T = object.__new__(Theory)
    T.name, T._entries, T._constants, T._labels, T._instances, T._history = name, {}, set(), {}, {}, []
    T._numbers = T._numbers_name = None
    for step, given in history:
        getattr(T, step)(*given)
    return T


def _get(theory, name):
    return theory[name]


def _again(theory, statement, text):
    return theory._proven(None, theory._read(statement), text or None)
