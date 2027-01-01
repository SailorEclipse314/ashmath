"""Proofs in higher-order logic."""

import re

from ..automata_theory.words import _count
from ..proof_system.script import ProofError
from ..type_theory.values import TypingError
from .checker import _not, about, cases, check, WrongProof
from .models import find_world, TooLarge
from .search import find_proof, shorter
from .terms import (_constants, _LOGIC, _quantified, _read_type, _Reader, _put, _replaced, _simple, _split, _type_of, _write, _write_type,
                    FALSE, HigherOrderTerm)

__all__ = ["HigherOrderLogic"]

_EFFORT = 20_000


class HigherOrderTheorem:
    """An axiom or a theorem of a HigherOrderLogic."""

    __slots__ = {"name": "What it is called.", "kind": "\"axiom\" or \"theorem\".", "text": "The proof as it was written. Empty if ashmath found it.",
                 "uses": "The names of what the proof uses directly.", "_statement": "", "_logic": "", "_proof": "", "_known": ""}

    def __init__(self, name, kind, statement, logic, text="", uses=(), proof=None, known=None):
        self.name, self.kind, self._statement, self._logic = name, kind, statement, logic
        self.text, self.uses, self._proof, self._known = text, tuple(uses), proof, known

    @property
    def statement(self):
        """What it says, as a HigherOrderTerm."""
        return HigherOrderTerm._of(self._statement)

    @property
    def rests_on(self):
        """The names of the axioms that it needs, also through other theorems. An axiom rests on itself."""
        if self.kind == "axiom":
            return (self.name,)
        needed = {axiom for name in self.uses for axiom in self._logic[name].rests_on}
        return tuple(name for name in self._logic if name in needed)

    def check(self):
        """Go through all steps of the proof once more, and those of the theorems that it uses. True if they are all right."""
        if self.kind == "axiom":
            return True
        try:
            used = check([_not(self._known)], self._proof, lambda name: self._logic[name]._known)
        except WrongProof:
            return False
        return all(self._logic[name].check() for name in used)

    def steps(self):
        """The proof as text, one step in each line. It assumes the opposite, and every way from there ends with a contradiction. Each case is
        further in."""
        return "" if self.kind == "axiom" else "\n".join(_shown_steps(self._proof, self._known, lambda name: self._logic[name]._known))

    def __repr__(self):
        return f"<{self.kind} {self.name}: {_write(self._statement, symbols=True)}>"


class HigherOrderLogic:
    r"""Higher-order logic with your own axioms: it checks proofs, and finds many by itself.

    Parameters
    ----------
    constants : dict, optional
        Names with their types, such as ``{"zero": "nat", "succ": "nat -> nat"}``.
    axioms : dict, optional
        Names of axioms with their statements, written as a HigherOrderTerm.

    Raises
    ------
    TypingError
        If a statement can't be read, or its parts don't fit.

    See Also
    --------
    HigherOrderTerm : How to write statements.
    Theory : First-order logic, with a much stronger search for proofs.
    TypeTheory : Another logic for functions and sets, where proofs are programs.

    Notes
    -----
    "For all" and "there exists" can also be about sets, functions, and sets of sets. That makes it possible to say what first-order logic can't:
    that there is no function onto all sets, or that the whole numbers are the only ones with their axioms. But no method can find a proof
    for everything that is true.

    A proof has a step in each line:

    ==============================  ========================================================================
    ``A``                           A follows from what is known. ashmath fills in the small steps
    ``A by name, name``             the same, from these axioms or theorems and what is known in the proof
    ``by name, name``               what is left to show follows now
    ``take x, y``                   for "forall x y. ...": show it for these
    ``suppose A``                   for "A -> B": A is known, and B is left. For "not A": show a contradiction
    ``suppose the opposite``        show that the opposite of what is left leads to a contradiction
    ``obtain x with A``             there is such an x. It gets this name, which must be new
    ``use t``                       for "exists x. ...": t is the one
    ==============================  ========================================================================

    Without "by", a step can use all axioms, but not the theorems. Without a proof, ashmath looks for one.

    The rules are those of classical logic with full use of sets: every statement about x gives a set, two functions are the same if they have the same
    values, and so are two statements that follow from each other. There is no axiom of choice, but you can add it. All rules are in one small file, which
    checks every proof, so a mistake in the search can't make a wrong theorem.

    counterexample looks for a small world where a statement is false. There every function that is possible exists.

    Examples
    --------
    Cantor's theorem: no function from things to sets of things gives all sets. ashmath finds the set that is missing:

    >>> logic = HigherOrderLogic()
    >>> cantor = logic.prove("Cantor", "not exists f : i -> i -> o. forall S. exists x. f x = S")
    >>> cantor
    <theorem Cantor: ¬(∃f : i -> i -> o. ∀S : i -> o. ∃x : i. f x = S)>
    >>> cantor.check(), cantor.rests_on
    (True, ())

    The same with a proof for people:

    >>> logic.prove("Cantor again", "not exists f : i -> i -> o. forall S. exists x. f x = S", r'''
    ...     suppose exists f : i -> i -> o. forall S. exists x. f x = S
    ...     obtain f with forall S. exists x. f x = S
    ...     obtain x with f x = (\y. not f y y)
    ...     f x x <-> not f x x
    ... ''').check()
    True
    >>> logic.counterexample("(forall x. exists y. R x y) -> exists y. forall x. R x y") is None
    False
    """

    __slots__ = {"_entries": "", "_types": "", "_definitions": ""}

    def __init__(self, constants=None, axioms=None):
        self._types, self._entries, self._definitions = {}, {}, {}
        for name, type in (constants or {}).items():
            self._new_constant(name, _read_type(type))
        for name, text in (axioms or {}).items():
            self.axiom(name, text)

    def _new_constant(self, name, type):
        reader = _Reader(name)
        if not reader.is_name() or len(reader.tokens) != 2:
            raise ValueError(f"{name!r} can't be a name")
        if name in self._types:
            raise ValueError(f"there is already something with the name {name}")
        self._types[name] = type

    @property
    def constants(self):
        """The names with their types, as a dict."""
        return {name: _write_type(type) for name, type in self._types.items()}

    @classmethod
    def peano(cls):
        """The whole numbers, with zero, succ for the next one, plus and times. Induction is a single axiom here, about all sets.

            >>> N = HigherOrderLogic.peano()
            >>> N.prove("zero plus", "forall n. plus zero n = n").rests_on
            ('add zero', 'add next', 'induction')"""
        return cls({"zero": "nat", "succ": "nat -> nat", "plus": "nat -> nat -> nat", "times": "nat -> nat -> nat"},
                   {"not zero": "forall n. succ n != zero", "different": "forall m n. succ m = succ n -> m = n",
                    "add zero": "forall m. plus m zero = m", "add next": "forall m n. plus m (succ n) = succ (plus m n)",
                    "times zero": "forall m. times m zero = zero", "times next": "forall m n. times m (succ n) = plus (times m n) m",
                    "induction": "forall P : nat -> o. P zero and (forall n. P n -> P (succ n)) -> forall n. P n"})

    # ----- what is there -----

    def __getitem__(self, name):
        if name not in self._entries:
            raise KeyError(f"there is no axiom or theorem {name!r}")
        return self._entries[name]

    def __contains__(self, name):
        return name in self._entries

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def _read(self, text, more=None, type="o"):
        """(the term as it is written, the same with definitions put in and worked out)."""
        known = {**self._types, **(more or {})}
        if isinstance(text, HigherOrderTerm):
            t = text._tree
            if type is not None and _type_of(t) != type:
                raise TypingError(f"{text} has the type {text.type()}, not {_write_type(type)}")
            for name, found in _constants(t):
                if known.get(name, found) != found:
                    raise TypingError(f"{name} has the type {_write_type(known[name])} here, not {_write_type(found)}")
        else:
            t = _Reader(text, known).all(type)[0]
        return t, self._plain(t)

    def _plain(self, t):
        while any(name in self._definitions for name, _ in _constants(t)):
            t = _replaced(t, self._definitions)
        return _simple(t)

    def term(self, text):
        """A HigherOrderTerm where the names have their types from here."""
        return HigherOrderTerm._of(self._read(text, type=None)[0])

    def axiom(self, name, statement):
        """Add an axiom."""
        return self._add(name, "axiom", *self._read(statement))

    def _add(self, name, kind, statement, known, **more):
        if not isinstance(name, str) or not name or "," in name:
            raise ValueError(f"{name!r} can't be a name")
        if name in self._entries:
            raise ValueError(f"there is already something with the name {name!r}")
        self._entries[name] = HigherOrderTheorem(name, kind, statement, self, known=known, **more)
        return self._entries[name]

    def define(self, name, text):
        r"""Give a term a name. It can be used everywhere in place of the term.

            >>> logic = HigherOrderLogic()
            >>> logic.define("subset", r"\A B : i -> o. forall x. x in A -> x in B")
            '(i -> o) -> (i -> o) -> o'
            >>> logic.prove("transitive", "forall A B C. subset A B and subset B C -> subset A C").check()
            True"""
        t, plain = self._read(text, type=None)
        unknown = [x for x, _ in _constants(t) if x not in self._types]
        if unknown:
            raise ValueError(f"the definition has names that aren't known: {', '.join(unknown)}")
        self._new_constant(name, _type_of(t))
        self._definitions[name] = plain
        return _write_type(self._types[name])

    # ----- proofs -----

    def prove(self, name, statement, proof="", effort=_EFFORT):
        """Prove a theorem and keep it under this name.

        proof is a text with a step in each line, see help(HigherOrderLogic). Without it ashmath looks for a proof. ``proof="by induction, add zero"`` says
        what it can use. effort says how long to look for each step. The result has statement, rests_on, check() and steps(). If a step doesn't
        work, this raises a ProofError with its line."""
        shown, known = self._read(statement)
        _count(effort, "effort", 1)
        if not isinstance(name, str) or not name or "," in name or name in self._entries:
            self._add(name, "theorem", shown, known)       # which says what is wrong
        text = proof.expandtabs()
        script = _Script(self, text, effort)
        free = {x: type for x, type in _constants(shown) if x not in self._types}
        tree = shorter(script.run(known, free), lambda name: self._entries[name]._known)
        try:
            used = check([_not(known)], tree, lambda name: self._entries[name]._known)
        except WrongProof as error:                        # the search made a mistake
            raise ProofError(f"the proof that was found is wrong: {error}") from None
        return self._add(name, "theorem", shown, known, text=text.strip("\n"), uses=used, proof=tree)

    def follows(self, statement, effort=_EFFORT):
        """Does ashmath find a proof? True or None: if it finds none, there may still be one.

            >>> logic = HigherOrderLogic()
            >>> logic.follows("(forall P : i -> o. P a -> P b) -> a = b")       # what has all properties of a is a
            True"""
        _, known = self._read(statement)
        found = find_proof([a._known for a in self._entries.values() if a.kind == "axiom"], [_not(known)], effort)
        return True if found else None

    def counterexample(self, statement, size=2):
        """A world with at most so many things of each type, where the axioms are true and the statement is false, as a dict with what each name
        stands for. Sets are shown as sets, and other functions as dicts. None if there is none. If there are too many cases, this raises a ValueError.

            >>> HigherOrderLogic().counterexample("P a -> forall x. P x")
            {'a': 0, 'P': {0}}"""
        _, known = self._read(statement)
        true = [a._known for a in self._entries.values() if a.kind == "axiom"] + [_not(known)]
        for n in range(1, _count(size, "size", 1) + 1):
            try:
                found = find_world(true, n)
            except TooLarge as error:
                raise ValueError(f"with {n} things, {error}") from None
            if found is not None:
                return found if any(constants for constants in map(_constants, true)) else {"things": n}
        return None

    def __repr__(self):
        axioms = sum(a.kind == "axiom" for a in self._entries.values())
        return f"<higher-order logic with {axioms} axioms and {len(self._entries) - axioms} theorems>"


def _shown_steps(proof, goal, given):
    """The lines of a proof for people."""
    def say(a):
        return _write(a, symbols=True)

    def walk(step, depth):
        space = "  " * depth
        while True:
            rule = step[0]
            if rule in ("close", "false", "same"):
                yield f"{space}contradiction" + (f": {say(step[1])} and its opposite" if rule == "close" else "")
                return
            if rule == "given":
                yield f"{space}{say(given(step[1]))}   [{step[1]}]"
                step = step[2]
            elif rule in ("open", "cut"):
                found = cases(step[1]) if rule == "open" else [[_not(step[1])], [step[1]]]
                if len(found) > 1:
                    for k, (more, part) in enumerate(zip(found, step[2]), 1):
                        yield f"{space}case {k}: {', '.join(map(say, more))}"
                        yield from walk(part, depth + 1)
                    return
                yield from (f"{space}{say(a)}" for a in found[0])
                step = step[2][0]
            elif rule in ("use", "new"):
                says = about(step[1])[2](step[2])
                yield f"{space}{say(says)}   [{'for ' + say(step[2]) if rule == 'use' else say(step[2]) + ' is new'}]"
                step = step[3]
            else:
                _, sides = _split(step[1])
                yield f"{space}{say(_simple(_put(step[2][3], sides[0 if step[3] else 1])))}   [{say(step[1])}]"
                step = step[4]
    return [f"{say(_not(goal))}   [the opposite]", *walk(proof, 0)]


class _Script:
    """Turns the lines of a proof into one for checker.py."""

    def __init__(self, logic, text, effort):
        self.logic, self.effort = logic, effort
        self.lines = [(k, line.partition("#")[0].strip()) for k, line in enumerate(text.split("\n"), 1)]
        self.lines = [(k, line) for k, line in self.lines if line]

    def run(self, goal, names):
        """A proof that "not goal" can't be. names has the types of those that the statement is about."""
        return self.after(0, (), goal, names)

    def reasons(self, text, line):
        found = [name.strip() for name in text.split(",")]
        for name in found:
            if name not in self.logic:
                raise ProofError(f"there is no axiom or theorem {name!r}", line)
        return found

    def shown(self, known, goal, reasons, line):
        """A proof that ashmath finds for a goal."""
        names = reasons if reasons is not None else [name for name in self.logic if self.logic[name].kind == "axiom"]
        given = [(name, self.logic[name]._known) for name in names]
        last = () if goal == FALSE else (_not(goal),)
        found = find_proof([a for _, a in given] + list(known), last, self.effort)
        if found is None:
            what = "a contradiction" if goal == FALSE else f'"{_write(goal)}"'
            raise ProofError(f"no proof was found for {what}. A smaller step may help", line)
        for name, _ in reversed(given):
            found = ("given", name, found)
        return found

    def statement(self, text, names, line, type="o"):
        try:
            t, known = self.logic._read(text, names, type)
        except TypingError as error:
            raise ProofError(str(error), line) from None
        for name, _ in _constants(t):
            if name not in names and name not in self.logic._types:
                raise ProofError(f"nothing has the name {name} here", line)
        return known

    def new_name(self, name, names, line):
        reader = _Reader(name)
        if not reader.is_name() or len(reader.tokens) != 2:
            raise ProofError(f"{name!r} can't be a name", line)
        if name in names or name in self.logic._types or name in _LOGIC:
            raise ProofError(f"{name} is already the name of something", line)

    def after(self, k, known, goal, names):
        """A proof from line k on. What is known here is known, "not goal", and nothing else."""
        if k == len(self.lines):
            return self.shown(known, goal, None, None)
        line, text = self.lines[k]
        word = text.split()[0]
        if word == "by":
            if k + 1 < len(self.lines):
                raise ProofError("nothing is left to show after this line", line)
            return self.shown(known, goal, self.reasons(text[2:], line), line)
        if word == "take":
            new = [x for x in re.split(r"[\s,]+", text[4:]) if x]
            return self.take(k, known, goal, names, new, line)
        if re.fullmatch(r"suppose\s+the\s+opposite", text):
            return self.after(k + 1, known + (_not(goal),), FALSE, names)
        if word == "suppose":
            return self.suppose(k, known, goal, names, text[7:].strip(), line)
        if word == "obtain":
            found = re.match(r"obtain\s+(\S+)\s*(:.*?)?\s+with\s+(.*)", text)
            if not found:
                raise ProofError("this must be like: obtain x with P x", line)
            x, type, says = found.groups()
            self.new_name(x, names, line)
            says, reasons = self.split(says, line)
            exists = self.exists(x, (type or "")[1:].strip(), says, names, line, known)
            first = self.shown(known, exists, reasons, line)
            _, kind, about_x = about(exists)
            a = ("const", x, kind)
            rest = self.after(k + 1, known + (exists, about_x(a)), goal, {**names, x: kind})
            return "cut", exists, (first, ("new", exists, a, rest))
        if word == "use":
            says = about(_not(goal))
            if says is None or says[0] != "all" or _split(goal)[0][:2] != ("const", "exists"):
                raise ProofError(f'what is left to show is "{_write(goal)}", which doesn\'t start with exists', line)
            t = self.statement(text[3:], names, line, says[1])
            new = says[2](t)
            return "use", _not(goal), t, self.turned(new, lambda goal: self.after(k + 1, known, goal, names))
        says, reasons = self.split(text, line)
        a = self.statement(says, names, line)
        return "cut", a, (self.shown(known, a, reasons, line), self.after(k + 1, known + (a,), goal, names))

    @staticmethod
    def turned(a, rest):
        """a is known, which should be "not" the new goal. rest makes the proof for that goal."""
        head, inputs = _split(a)
        if head[:2] == ("const", "not"):
            return rest(inputs[0])
        raise AssertionError("this must start with not")

    def split(self, text, line):
        """What a line says, and the names after "by", or None without them."""
        found = re.match(r"(.*\S)\s+by\s+(.*)", text)
        return (found[1], self.reasons(found[2], line)) if found else (text, None)

    def exists(self, x, type, says, names, line, facts=()):
        """The statement that there is an x with this. Without a type, it has the one from what is known, if that is the same statement."""
        if not type:
            for kind in dict.fromkeys(found[1] for found in map(about, facts) if found and found[0] == "some"):
                try:
                    t = self.exists(x, _write_type(kind), says, names, line)
                except ProofError:
                    continue
                if t in facts:
                    return t
        known = {**self.logic._types, **names}
        known.pop(x, None)
        reader = _Reader(f"exists {x}{f' : {type}' if type else ''}. {says}", known)
        try:
            t = reader.all("o")[0]
        except TypingError as error:
            raise ProofError(str(error), line) from None
        for name, _ in _constants(t):
            if name not in known:
                raise ProofError(f"nothing has the name {name} here", line)
        return self.logic._plain(t)

    def take(self, k, known, goal, names, new, line):
        if not new:
            return self.after(k + 1, known, goal, names)
        says = about(_not(goal))
        if says is None or says[0] != "some":
            raise ProofError(f'what is left to show is "{_write(goal)}", which doesn\'t start with forall', line)
        self.new_name(new[0], names, line)
        x = ("const", new[0], says[1])
        part = self.turned(says[2](x), lambda goal: self.take(k, known, goal, {**names, new[0]: says[1]}, new[1:], line))
        return "new", _not(goal), x, part

    def suppose(self, k, known, goal, names, text, line):
        head, inputs = _split(goal)
        sign = head[1] if head[0] == "const" else None
        if sign not in ("->", "not") or len(inputs) != (2 if sign == "->" else 1):
            raise ProofError(f'what is left to show is "{_write(goal)}", which isn\'t "A -> B" or "not A"', line)
        a = inputs[0]
        if text and self.statement(text, names, line) != a:
            raise ProofError(f'only "{_write(a)}" can be supposed here', line)
        rest = self.after(k + 1, known + (a,), inputs[1] if sign == "->" else FALSE, names)
        return "open", _not(goal), (rest,)
