"""Reads proofs that are written line by line, and checks each line."""

import re

from ..logic.first_order import _free, _put, _Reader, _write, _write_term, FirstOrderFormula
from ..logic.models import find_model
from ..logic.reading import _joined
from .automatic import search_proof
from . import arithmetic
from .kernel import basic, derive, FALSE, same_form
from .planning import DoesNotFollow, Planner, together
from .search import find_proof
from .shortcuts import assume, chained, swapped, turned

__all__ = ["ProofError"]

_MOST_FOR_A_STEP = 4000      # how many clauses to try for one step, which is the same on every computer
_WORDS = ("take", "suppose", "obtain", "use", "case", "show", "by", "contradiction")
_CHAIN = re.compile(r"(=|<|<=|>|>=|≤|≥)(?![=><-])")
_JOIN = re.compile(r"(and|or|xor|∧|∨|⊕|->|→|<->|↔)(?!\w)")


class ProofError(ValueError):
    """A proof has a step that doesn't work, or that ashmath couldn't fill in by itself.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int, optional
        The number of the line in the proof, from 1.
    counterexample : Structure, optional
        A structure where all the reasons hold and the step doesn't, so that it can't follow from them.

    See Also
    --------
    Theory.prove : Raises it.
    InteractiveProof : So does this, also for a TypeTheory.

    Notes
    -----
    If there is a counterexample, a reason is missing or the step is wrong. If there is none, the step can still be
    right but too big. Then smaller steps in between help.

    Examples
    --------
    >>> T = Theory("Order", ["forall x, y, z: x < y and y < z -> x < z"])
    >>> try:
    ...     T.prove("no loops", "forall x: not x < x", "take x")
    ... except ProofError as error:
    ...     print(error)
    ...     print(error.counterexample.holds("x < x"))
    at the end: "not (x < x)" can be false, because no reasons are given
    True
    """

    def __init__(self, message, line=None, counterexample=None):
        super().__init__(message)
        self.line, self.counterexample = line, counterexample

    def __reduce__(self):
        return ProofError, (str(self), self.line)      # a Structure has functions, which can't be pickled


class _Line:

    __slots__ = ("number", "indent", "text", "inside")

    def __init__(self, number, indent, text):
        self.number, self.indent, self.text, self.inside = number, indent, text, []


def _read_lines(text):
    """The lines of a proof, each with the lines that belong to it because they are further to the right."""
    top, open_lines, last = [], [], None
    written_lines = text.expandtabs().split("\n")
    first = written_lines[0].split("#")[0].rstrip()
    indents = [len(w) - len(w.lstrip()) for w in written_lines[1:] if w.split("#")[0].strip()]
    if first and indents and (not first.endswith(":") or min(indents) < indents[0]):       # it starts right after the quotes
        written_lines[0] = " " * min(indents) + first.lstrip()
    for number, written in enumerate(written_lines, 1):
        written = written.split("#")[0].rstrip()
        line = _Line(number, len(written) - len(written.lstrip()), written.strip())
        if not line.text:
            continue
        if last and not last.text.endswith(":") and _JOIN.match(line.text):         # it goes on with the last line
            last.text += " " + line.text
            continue
        if last and _CHAIN.match(line.text):
            line.indent = last.indent
        while open_lines and open_lines[-1].indent >= line.indent:
            open_lines.pop()
        if open_lines and not open_lines[-1].text.endswith(":"):
            raise ProofError(f"line {number} is further to the right than the one before it, which doesn't end with a colon", number)
        (open_lines[-1].inside if open_lines else top).append(line)
        open_lines.append(line)
        last = line
    return top


def _split(text):
    """The parts between commas that aren't in brackets."""
    parts, depth, now = [], 0, ""
    for c in text:
        depth += (c == "(") - (c == ")")
        if c == "," and not depth:
            parts.append(now.strip())
            now = ""
        else:
            now += c
    return parts + [now.strip()]


def _read_term(text):
    reader = _Reader(text)
    return reader.whole(reader.term)


def _statements(tree):
    """The names in a formula that are a statement on their own, as p in "p and q"."""
    if tree[0] == "rel":
        return {tree[1]} if len(tree) == 2 else set()
    if tree[0] in ("forall", "exists", "exists!"):
        return _statements(tree[3])
    return set() if tree[0] in ("=", "true", "false") else set().union(*map(_statements, tree[1:]))


def _shown(tree):
    return f'"{_write(tree)}"'


def _listed(things, word="and"):
    things = list(things)
    return f" {word} ".join(filter(None, [", ".join(things[:-1]), things[-1]])) if things else "nothing"


def _each_first(goal, constants):
    """For "for all a, b: p" with each variable in turn, last to first: the others, "for all a: p", and its place."""
    names, tree = [], basic(goal)
    while tree[0] == "forall":
        x = tree[1]
        while x in names or x in constants:
            x += "_"
        names.append(x)
        tree = _put(tree[3], {tree[1]: ("name", x)})
    return [(names[:k] + names[k + 1:], ("forall", names[k], None, tree), k) for k in reversed(range(len(names)))]


def _in_order(p, others, k, goal):
    """From "for all a: p", with the other names free, the goal with all of them in their places."""
    x = p.says[1]
    names = others[:k] + [x] + others[k:]
    p = derive("for this one", p, data=(("name", x),))
    for name in reversed(names):
        p = derive("for any", p, data=(name, ("forall", name, None, p.says)))
    return derive("same meaning", p, data=(goal,))


class _Script:
    """Checks one proof. theory gives it the names and the theorems it can use."""

    seconds = None                                    # how long to look for one step. None is until all was tried

    def __init__(self, theory):
        self.theory = theory
        self.cited, self.kept = {}, []                # {id of a sequent: the theorem it comes from}, and those sequents
        self.line, self.end = None, "at the end"

    def cite(self, p, name):
        self.cited[id(p)] = name
        self.kept.append(p)                           # so that no other one gets the same id

    def problem(self, message, counterexample=None):
        where = f"line {self.line.number}, \"{self.line.text}\"" if self.line else self.end
        return ProofError(f"{where}: {message}", self.line and self.line.number, counterexample)

    def prove(self, goal, text):
        return self.block(_read_lines(text), goal, [], frozenset())

    def on_its_own(self, goal, theorems, seconds):
        """The same without a text: look for a proof with all of these theorems. Gives a Plan too, or None for that if
        only small steps are needed."""
        planner = Planner(self, theorems)
        found = planner.small(goal)
        if found is not None:
            return found, None
        if planner.numbers and self.theory._is_false_for_numbers(goal):
            raise ProofError(f"{_shown(goal)} isn't true for all {'whole' if self.theory._numbers == 'integers' else 'real'} numbers")
        if not planner.endless:                       # it can be false, so don't look for long
            world = self.world([t._tree for t in theorems] + [("not", goal)])
            if world is not None:
                raise ProofError(f"{_shown(goal)} doesn't follow, because there is a small structure where it's false", None, world)
        try:
            found, plan = together(self, goal, theorems, seconds)
        except DoesNotFollow:
            raise ProofError(f"{_shown(goal)} doesn't follow. The search tried everything, and found no contradiction in its opposite") from None
        if found is None:
            raise ProofError(f"found no proof of {_shown(goal)} in {seconds:g} seconds. Give it more time, or write one with the "
                             "larger steps")
        return found, plan

    def again(self, saved):
        """Make a proof again that was found before."""
        names, parts = saved
        planner = Planner(self, [self.theory[name] for name in names])
        return planner.again(parts), planner.plan()

    # ----- reading -----

    def formula(self, text, names):
        try:
            tree = FirstOrderFormula(text)._tree
        except ValueError as error:
            raise self.problem(str(error)) from None
        self.check_names(_free(tree), names)
        thing = next((x for x in _statements(tree) if x in names or x in self.theory._constants), None)
        if thing:
            raise self.problem(f"{thing} is a thing here, and not a statement that can be true")
        return tree

    def term(self, text, names):
        try:
            t = _read_term(text)
        except ValueError as error:
            raise self.problem(str(error)) from None
        self.check_names(_free(("=", t, t)), names)
        return t

    def check_names(self, free, names):
        unknown = sorted(free - names - self.theory._constants)
        if unknown:
            raise self.problem(f"{_listed(unknown)} {'is' if len(unknown) == 1 else 'are'} not known here. "
                               "Names come from take, obtain or the constants of the theory")

    def parts(self, text):
        """What is said, the name it gets, and the reasons, or None without a by."""
        by = re.search(r"(?:^|\s)by(?:\s|$)", text)
        reasons = text[by.end():].strip() if by else None
        text = text[:by.start()].strip() if by else text
        label = None
        name = re.search(r"(?:^|\s)as\s+(\w+)$", text)
        if name:
            label, text = name[1], text[:name.start()].strip()
        elif reasons is not None:
            name = re.search(r"(?:^|\s)as\s+(\w+)$", reasons)
            if name:
                label, reasons = name[1], reasons[:name.start()].strip()
        if label is not None and label in self.theory:
            raise self.problem(f"{label} is already the name of something in the theory")
        return text, label, reasons

    def reasons(self, text, goal, facts, names):
        """The sequents that "by ..." is about."""
        text, *more = re.split(r"\swith\s", text, maxsplit=1)
        found = []
        listed = [name for name in _split(text) if name]
        local = {label: p for label, p in facts if label}
        for k, name in enumerate(listed):
            settings = more[0] if more and k == len(listed) - 1 else None
            if name in local:
                p = local[name]
                if settings:
                    p = self.special(p, settings, names)
            elif name == self.theory._numbers_name:
                continue                              # step looks for it in any case
            elif name in self.theory:
                p = self.from_theory(self.theory[name], goal, settings, names)
            else:
                from difflib import get_close_matches
                near = get_close_matches(name, [*local, *self.theory._entries], 1)
                raise self.problem(f"there is nothing called {name!r}" + (f". Is it {near[0]!r}?" if near else ""))
            found.append(p)
        if more and not listed:
            raise self.problem("there must be a name before with")
        return found

    def from_theory(self, theorem, goal, settings, names):
        theory = self.theory
        form = None
        if settings is not None:
            form = re.match(r"(\w+)\s*(?:\(([\w\s,]*)\))?\s*:(.*)$", settings, re.S)
            if not form or form[2] is None and form[1] not in theory._letters(theorem):
                form = None
            else:
                inputs = tuple(x for x in _split(form[2] or "") if x)
                form = form[1], inputs, self.formula(form[3], names | set(inputs))
        else:
            form = theory._fitting(theorem, goal)
        if form:
            try:
                p = theory._for_formula(theorem, *form)
            except ValueError as error:
                raise self.problem(str(error)) from None
            for name in sorted(names):                # it is about these names, and not about all things
                p = self.about(p, name)
        elif theorem.kind == "schema":
            letter = theorem._letter
            raise self.problem(f"say for which formula, as in \"by {theorem.name} with {letter}: ...\"")
        else:
            p = theorem._sequent
            if settings is not None:
                p = self.special(p, settings, names)
        self.cite(p, theorem.name)
        return p

    @staticmethod
    def about(p, name):
        """The formula that _for_formula closed with "for all k", for the k that is known here."""
        return derive("for this one", p, data=(("name", name),)) if p.says[0] == "forall" and p.says[1] == name else p

    def special(self, p, settings, names):
        """A "for all" with terms in place of some variables: x: a + 1, y: 0."""
        values = {}
        for part in _split(settings):
            x, colon, t = part.partition(":")
            if not colon:
                raise self.problem(f"{part!r} should be like \"x: a + 1\"")
            values[x.strip()] = self.term(t, names)
        kept, tree = [], p.says
        while tree[0] == "forall" and tree[2] is None:
            _, x, _, body = tree
            fresh = x
            while x not in values and (fresh in names or fresh in kept or fresh in self.theory._constants):
                fresh += "_"
            t = values.pop(x, None)
            if t is None:
                kept.append(fresh)
                t = ("name", fresh)
            p = derive("for this one", p, data=(t,))
            tree = p.says
        if values:
            raise self.problem(f"there is no \"for all {min(values)}\" in front of {_shown(p.says)}")
        for x in reversed(kept):
            p = derive("for any", p, data=(x, ("forall", x, None, p.says)))
        return p

    # ----- steps -----

    def step(self, goal, reasons, facts, names):
        """A sequent that says the goal, from the reasons and what was shown before it."""
        given = self.reasons(reasons, goal, facts, names) if reasons is not None else []
        before = [p for _, p in facts]
        near = given + before[:-3:-1]
        everything = given + before[::-1]
        if self.theory._numbers:
            found = find_proof(near, goal, 1, 5000)
            return found if found is not None else self.step_with_numbers(given, before, goal)
        found = find_proof(near, goal, 2)
        if found is None and len(near) < len(everything):
            found = find_proof(everything, goal, 2)
        if found is not None:
            return found
        names_used = [part for part in _split(re.split(r"\swith\s", reasons)[0]) if part] if reasons else []
        world = self.world([p.says for p in everything] + [("not", goal)])
        if world is not None:
            here = names_used + (["what was shown before it"] if before else [])
            if goal == FALSE:
                raise self.problem(f"there is no contradiction in {_listed(here)}" if here else "nothing is known yet", world)
            if not here:
                raise self.problem(f"{_shown(goal)} can be false, because no reasons are given", world)
            raise self.problem(f"{_shown(goal)} doesn't follow from {_listed(here)}. It can still be false", world)
        found = search_proof(everything, goal, self.seconds, _MOST_FOR_A_STEP)
        if found:
            return found.sequent
        if found is None:                             # for False it is certain that there is no proof
            found = find_proof(everything, goal)
            if found is not None:
                return found
        raise self.problem(self.not_shown(goal))

    @staticmethod
    def not_shown(goal):
        claim = "couldn't find a contradiction" if goal == FALSE else f"couldn't show {_shown(goal)}"
        return f"{claim}. Give more reasons, or smaller steps in between"

    def step_with_numbers(self, given, before, goal):
        """A step in a theory about numbers, where each step can use arithmetic."""
        planner = Planner(self, [self.theory[self.theory._numbers_name]])
        always = [t._sequent for t in self.theory._entries.values() if t.kind == "axiom" and t.name == "product"]
        for facts in ([given + before[:-3:-1]] if len(before) > 2 else []) + [given + before[::-1]]:
            for p in always:
                self.cite(p, "product")
            work, whole = [0], self.theory._numbers == "integers"
            for found in arithmetic.turns(facts + always, goal, whole, planner.true, work):
                if found is not None:
                    return found.sequent
                if work[0] > 5 * _MOST_FOR_A_STEP:
                    break
        found = find_proof(given + before[::-1], goal, 2, 30000)
        if found is None:
            raise self.problem(self.not_shown(goal))
        return found

    @staticmethod
    def world(trees):
        """A tiny structure where these hold."""
        try:
            return find_model([FirstOrderFormula._of(tree) for tree in trees], [1, 2])
        except (ValueError, RecursionError):
            return None

    def fact(self, tree, label, reasons, facts, names, chain=None):
        """Show a formula, and add it to the facts. A chain a = b = c goes link by link, and gives a = c too."""
        links = tree[1:] if tree[0] == "and" else [tree]
        shown = []
        for link in links:
            p = self.step(link, reasons, facts, names)
            facts.append((None, p))
            shown.append(p)
            if chain is not None and self.terms_of(chain.says)[1:] == self.terms_of(link)[:1]:
                chain = self.joined(chain, p)
                if chain is not None:
                    facts.append((None, chain))
            else:
                chain = p if self.terms_of(link) else None
        whole = derive("both", *shown) if len(shown) > 1 else shown[0]
        if len(shown) > 1 and chain is not None and chain is not shown[-1] and tree[0] == "and":
            facts.append((None, whole))
            facts.append((None, chain))
        if label:
            facts.append((label, whole))
        return chain

    @staticmethod
    def terms_of(tree):
        if tree[0] == "=":
            return tree[1:]
        return tree[2:] if tree[0] == "rel" and len(tree) == 4 else ()

    @staticmethod
    def joined(p, q):
        """a = c from a = b and b = c, and the same with a relation in place of one of the two."""
        if p.says[0] == "=":
            return chained(p, q) if q.says[0] == "=" else swapped(q, [turned(p), None])
        return swapped(p, [None, q]) if q.says[0] == "=" else None

    def new_name(self, x, names):
        if not x.isidentifier():
            raise self.problem(f"{x!r} can't be a name")
        if x in names or x in self.theory._constants:
            raise self.problem(f"{x} is already the name of something else")

    # ----- a list of lines -----

    def block(self, lines, goal, facts, names, head=None, chain=None):
        """A sequent that says the goal, by following the lines. If the first one can go on with a line before it, chain is
        what that one showed."""
        facts, endings, k, done = list(facts), [], 0, None
        while k < len(lines):
            line = self.line = lines[k]
            k += 1
            first = line.text.split(None, 1)[0].rstrip(":")
            rest = line.text[len(first):].strip()
            if first not in _WORDS:
                first = "fact"
            if line.inside and first not in ("case", "show"):
                raise self.problem("only show and case can have lines inside them")
            if done is not None:
                raise self.problem("the proof is already complete before this line")
            before, chain = chain, None
            if first == "fact":
                text, label, reasons = self.parts(line.text)
                if _CHAIN.match(text):
                    if before is None:
                        raise self.problem("there is nothing before it that this goes on with")
                    text = f"{_write_term(self.last_term)} {text}"
                    tree = self.formula(text, names)
                else:
                    before, tree = None, self.formula(text, names)
                chain = self.fact(tree, label, reasons, facts, names, before)
                links = tree[1:] if tree[0] == "and" else [tree]
                self.last_term = (self.terms_of(links[-1]) or (None,))[-1]
                chain = chain if chain is not None else facts[-1][1] if self.last_term else None
            elif first == "take":
                goal, names = self.take(rest, goal, facts, names, endings)
            elif first == "suppose":
                goal = self.suppose(rest, goal, facts, names, endings)
            elif first == "obtain":
                names = self.obtain(rest, facts, names, endings)
            elif first == "use":
                for text in _split(rest):
                    form = basic(goal)
                    if form[0] != "exists":
                        raise self.problem(f"use needs a goal with \"there exists\", and it is {_shown(goal)}")
                    t = self.term(text, names)
                    endings.append(lambda p, t=t, goal=goal: derive("there is one", p, data=(t, goal)))
                    goal = _put(form[3], {form[1]: t})
            elif first == "show":
                if not rest.endswith(":") or not line.inside:
                    raise self.problem("show needs a colon at the end and its proof below it, further to the right")
                text, label, reasons = self.parts(rest[:-1])
                if reasons is not None:
                    raise self.problem("leave out show if it has a by")
                tree = self.formula(text, names)
                p = self.block(line.inside, tree, facts, names, line)
                facts.append((label, p))
            elif first == "case":
                cases = [line]
                while k < len(lines) and re.match(r"case\s", lines[k].text):
                    cases.append(lines[k])
                    k += 1
                done = self.cases(cases, goal, facts, names)
            else:
                _, label, reasons = self.parts(line.text)
                if first == "by":
                    done = self.step(goal, reasons, facts, names)
                else:
                    if rest and not rest.startswith("by"):
                        raise self.problem("after contradiction only by can come")
                    p = self.step(FALSE, reasons, facts, names)
                    done = p if goal == FALSE else derive("anything follows from false", p, data=(goal,))
        if done is None:
            done = self.at_end(goal, facts, names, head, chain)
        for ending in reversed(endings):
            done = ending(done)
        return done

    def at_end(self, goal, facts, names, head, chain):
        """After the last line, what is left to show must be a small step."""
        self.line = None
        self.end = f"at the end of the part under line {head.number}, \"{head.text}\"" if head else "at the end"
        return self.step(goal, None, facts, names)

    def take(self, text, goal, facts, names, endings):
        written, _, place = text.partition(" in ")
        xs = [x for x in re.split(r"[,\s]+", written) if x]
        if not xs:
            raise self.problem("say what to take, as in \"take x\"")
        for x in xs:
            self.new_name(x, names)
            form = goal if goal[0] == "forall" else basic(goal)
            if form[0] != "forall":
                raise self.problem(f"take needs a goal with \"for all\", and it is {_shown(goal)}")
            endings.append(lambda p, x=x, goal=goal: derive("for any", p, data=(x, goal)))
            _, y, inside, body = form
            if inside is not None:
                form = basic(goal)
                within = _put(form[3][1], {form[1]: ("name", x)})
            goal = _put(body, {y: ("name", x)})
            names = names | {x}
            if inside is not None:
                facts.append((None, assume(within)))
                endings.append(lambda p, within=within: derive("suppose", p, data=(within,)))
            if place:
                says = ("rel", "in", ("name", x), self.term(place, names))
                if inside is None:
                    goal = self.suppose_tree(says, None, goal, facts, endings)
                elif same_form(says) != same_form(within):
                    raise self.problem(f"the goal is about {_shown(within)}")
        return goal, names

    def suppose(self, text, goal, facts, names, endings):
        text, label, reasons = self.parts(text)
        if reasons is not None:
            raise self.problem("suppose has no by, because it needs no reason")
        return self.suppose_tree(self.formula(text, names) if text else None, label, goal, facts, endings)

    def suppose_tree(self, tree, label, goal, facts, endings):
        form = goal if goal[0] in ("->", "not") else basic(goal)
        whole = goal
        if form[0] == "->":
            _, given, goal = form
            if tree is None or same_form(tree) == same_form(given):
                tree = given if tree is None else tree
                facts.append((label, assume(tree)))
                endings.append(lambda p: derive("suppose", p, data=(tree,)))
                return goal
            part = find_proof([assume(given)], tree, 1)
            if part is not None:                      # they say only a part of what is given
                facts += [(None, assume(given)), (label, part)]
                endings.append(lambda p: derive("suppose", p, data=(given,)))
                return goal
        if tree is None:
            if form[0] != "not":
                raise self.problem(f"the goal is {_shown(goal)}, so say what to suppose")
            tree = form[1]
        if form[0] == "not" and same_form(tree) == same_form(form[1]):
            facts.append((label, assume(tree)))
            endings.append(lambda p: derive("impossible", p, data=(tree,)))
            return FALSE
        if same_form(tree) == same_form(("not", whole)):
            facts.append((label, assume(tree)))
            endings.append(lambda p: derive("the opposite is impossible", p, data=(whole,)))
            return FALSE
        if form[0] == "forall":
            raise self.problem(f"the goal is {_shown(whole)}, so take {form[1]} first")
        what = f"{_shown(form[1])}, or the opposite of the goal" if form[0] == "->" else "the opposite of it"
        raise self.problem(f"the goal is {_shown(whole)}, so only {what} can be supposed")

    def obtain(self, text, facts, names, endings):
        text, label, reasons = self.parts(text)
        written, where, says = text.partition(" where ")
        if not where:
            raise self.problem("it should be like \"obtain x where x*x = 2\"")
        xs, inside, place = written.partition(" in ")
        xs = [x for x in re.split(r"[,\s]+", xs) if x]
        more = names
        for x in xs:
            self.new_name(x, more)
            more = more | {x}
        place = self.term(place, names) if inside else None
        tree = self.formula(says, more)
        for x in reversed(xs):
            tree = ("exists", x, place, tree)
        there = self.step(tree, reasons, facts, names)
        for x in xs:
            form = basic(there.says)
            endings.append(lambda p, there=there, x=x: derive("call it", there, p, data=(x,)))
            there = assume(_put(form[3], {form[1]: ("name", x)}))
        facts.append((label, there))
        return more

    def cases(self, lines, goal, facts, names):
        trees, labels = [], []
        for line in lines:
            self.line = line
            text = line.text[len("case"):].strip()
            if not text.endswith(":"):
                raise self.problem("case needs a colon at the end")
            text, label, reasons = self.parts(text[:-1])
            if reasons is not None:
                raise self.problem("a case has no by")
            trees.append(self.formula(text, names))
            labels.append(label)
        if len(lines) < 2:
            raise self.problem("there must be at least two cases")
        self.line = lines[0]
        # One of the cases can be an "or" itself, so the choice can have more parts than there are cases.
        choice = self.step(_joined("or", trees), None, facts, names)
        parts = basic(choice.says)[1:]
        sides = []
        for line, tree, label in zip(lines, trees, labels):
            self.line = line
            p = self.block(line.inside, goal, facts + [(label, assume(tree))], names, line)
            form = basic(tree)
            for part in form[1:] if form[0] == "or" else [form]:
                if form[0] == "or":
                    whole = derive("at least one", assume(part), data=(form[1:].index(part), tree))
                    sides.append(derive("already proven", whole, p))
                else:
                    sides.append(p)
        assert len(sides) == len(parts)
        return derive("cases", choice, *sides)

