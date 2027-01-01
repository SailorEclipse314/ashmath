"""The steps of a proof in a Theory. Each of them is turned into lines that Theory.prove reads."""

import re

from ..logic.first_order import _put, _write, _write_term, FirstOrderFormula
from ..logic.reading import _joined
from ..proof_system.automatic import search_proof
from ..proof_system.kernel import basic, derive, FALSE, same_form
from ..proof_system.script import _Line, _Script, _split, ProofError
from ..proof_system.shortcuts import assume
from ..proof_system.theories import _own_steps
from .patterns import first_fit, fits, left_open, opened, replaced
from .proof import Goal

__all__ = []

# ---------------------------------------------------------------------------
# A step replaces a goal with a list of parts, which together prove it:
#     a text                 a line of the proof
#     (word, tree, label, goal)    "show p as h:" or "case p as h:", with the proof of another goal below it
#     a goal                 the proof goes on with it. It can only come last
# In the end all of them are written one after the other, and Theory.prove
# checks the result. So nothing here has to be trusted. While the steps are
# done, the same code as in prove looks at each line, with the goals that are
# still open taken as known. So what works here also works there.
# ---------------------------------------------------------------------------

_LINES = ("take", "suppose", "obtain", "use", "by", "contradiction")      # these are lines of a proof already
_OWN_LABEL = re.compile(r"h\d+$")
_HELP = """\
take x              to show "for all x", take any x
suppose             to show "p -> q", suppose p
by a, b             the goal follows from these and what is known
x*e = x  by a       show this first
show p              make a goal for p first
apply a             use what a says at its end
rewrite a           put t for s, if a says s = t. rewrite <- a, rewrite a in h
split, left, right  for "and" and "or"
use t               to show "there exists x", show it for t
cases h, cases p    look at each case
obtain x where p    something like this exists, so call it x
induction n         show it for 0, and for the next number
contradiction       what is known can't be
auto                look for a proof
focus 2, undo, redo, hint, text, save file, quit"""


class _Stop(Exception):
    """The lines so far are right, and this is left to show."""

    def __init__(self, *state):
        self.state = state


class _Steps(_Script):
    """Follows a proof up to its last line, and stops there."""

    last_term, seconds = None, 10

    def problem(self, message, counterexample=None):
        return ProofError(message, None, counterexample)

    def at_end(self, goal, facts, names, head, chain):
        raise _Stop(goal, facts, names, chain, self.last_term)


class _Goal:

    __slots__ = ("tree", "facts", "names", "chain", "last_term")

    def __init__(self, tree, facts=(), names=frozenset(), chain=None, last_term=None):
        self.tree, self.facts, self.names, self.chain, self.last_term = tree, list(facts), names, chain, last_term

    def with_(self, tree, *facts):
        """Another goal at the same place, with more that is known, as (label, tree)."""
        return _Goal(tree, self.facts + [(label, assume(fact)) for label, fact in facts], self.names)


class TheorySteps:
    """What an InteractiveProof needs to know about a Theory."""

    help = _HELP
    in_a_hurry = False                                # then only small steps are tried

    def __init__(self, theory, name, statement):
        self.theory, self.name = theory, name
        if statement is None:
            if name not in theory:
                raise ValueError(f"there is nothing called {name!r} yet, so give a statement")
            self.tree = theory[name]._tree
        else:
            self.tree = theory._read(statement)
        self.statement = _write(self.tree)

    def need_new_name(self):
        if self.name not in self.theory:
            self.theory._new_name(self.name)
        elif self.theory[self.name].kind != "assumed":
            raise ValueError(f"there is already something called {self.name!r} here")

    def start(self):
        return _Goal(self.tree)

    def title(self):
        return f"{self.name}: {_write(self.tree, symbols=True)}"

    def shown(self, goal):
        known, seen = [], {}
        for label, p in goal.facts:
            form = same_form(p.says)
            if form in seen:
                if label:                             # a line with a name is there twice
                    known[seen[form]] = label, known[seen[form]][1]
                continue
            seen[form] = len(known)
            known.append((label, _write(p.says, symbols=True)))
        return Goal(sorted(goal.names), known, _write(goal.tree, symbols=True))

    @staticmethod
    def known_already(goal):
        """No lines are needed for a goal that is known, because prove sees that by itself."""
        form = same_form(goal.tree)
        forms = {same_form(p.says) for _, p in goal.facts}
        return [] if form in forms or FALSE in forms or form[0] == "true" or form[0] == "=" and form[1] == form[2] else None

    # ----- one step -----

    def step(self, goal, word, rest, line):
        """(the parts, the goals in them, the step as it should be kept)."""
        script = _Steps(self.theory)
        script.seconds = 0 if self.in_a_hurry else 10
        script.last_term = goal.last_term
        own = getattr(self, "do_" + word, None) if word.isalpha() else None
        if own and not (rest and rest[0] in "=<>≤≥≠∈" and not rest.startswith("<-")):      # split = x is about something called split
            parts, line = own(script, goal, rest, line)
        else:
            parts = self.line(script, goal, line)
        goals = [part[3] if isinstance(part, tuple) else part for part in parts if not isinstance(part, str)]
        return parts, [goal.goal if isinstance(goal, _Begun) else goal for goal in goals], line

    def line(self, script, goal, line):
        """A line as in a proof that is written all at once."""
        word = line.split(None, 1)[0]
        if word == "case":
            raise ProofError("here it is cases: \"cases p or q\" makes a goal for each of them")
        if line.split(" as ")[0].strip() == "suppose":          # say what, so that the text can be read
            form = goal.tree if goal.tree[0] in ("->", "not") else basic(goal.tree)
            if form[0] in ("->", "not"):
                line = f"suppose {_write(form[1])}{line[len('suppose'):]}"
        labeled = re.search(r"(^|\s)as\s+\w+$", line)
        if word not in ("take", "use", "by", "contradiction") and not labeled and not re.match(r"(=|<|>|≤|≥)", line):
            line += f" as {self.new_label(goal)}"
        try:
            script.block([_Line(1, 0, line)], goal.tree, goal.facts, goal.names, None, goal.chain)
        except _Stop as stop:
            return [line, _Goal(*stop.state)]
        return [line]

    def new_label(self, goal, *more):
        taken = {label for label, _ in goal.facts} | set(more)
        k = 1
        while f"h{k}" in taken or f"h{k}" in self.theory:
            k += 1
        return f"h{k}"

    @staticmethod
    def fact(goal, label):
        """What is known under this name, or None."""
        return next((p for name, p in goal.facts[::-1] if name and name == label), None)

    def ready(self, script, goal, line, shown):
        """Check that a last line works once these formulas are known."""
        facts = goal.facts + [(None, assume(tree)) for tree in shown]
        if line:
            script.block([_Line(1, 0, line)], goal.tree, facts, goal.names)
        else:
            script.step(goal.tree, None, facts, goal.names)

    def backwards(self, script, goal, line, needed):
        """Goals for what is needed, and then the line that uses them."""
        self.ready(script, goal, line, needed)
        known = {same_form(p.says) for _, p in goal.facts}
        needed = {same_form(tree): tree for tree in needed if same_form(tree) not in known}.values()
        return [("show", tree, None, goal.with_(tree)) for tree in needed] + ([line] if line else [])

    # ----- what a theorem says -----

    @staticmethod
    def source(rest):
        """The name of a theorem and what comes after with."""
        name, *settings = re.split(r"\swith\s", rest, maxsplit=1)
        return name.strip(), settings[0] if settings else None

    def says(self, script, goal, name, settings):
        """(the formula, the values that were given for some of its variables)."""
        if not name:
            raise ProofError("say which theorem, or the name of something that is known")
        p = self.fact(goal, name)
        if p is None:
            if name == self.theory._numbers_name:
                raise ProofError(f"{name} isn't one formula. Each step uses it by itself, so \"by\" is enough")
            theorem = self.theory[name] if name in self.theory else None
            about_formula = theorem is not None and (theorem.kind == "schema" or settings and re.match(r"\w+\s*\(", settings))
            if theorem is None or about_formula:      # this also gives the error for a wrong name
                return script.reasons(f"{name} with {settings}" if settings else name, goal.tree, goal.facts, goal.names)[0].says, {}
            p = theorem._sequent
        values = {}
        for part in _split(settings) if settings else ():
            x, colon, t = part.partition(":")
            if not colon:
                raise ProofError(f"{part!r} should be like \"x: a + 1\"")
            values["?" + x.strip()] = script.term(t, goal.names)
        *_, (names, _, _) = opened(p.says)
        wrong = [x[1:] for x in values if x not in names.values()]
        if wrong:
            raise ProofError(f"there is no \"for all {wrong[0]}\" in {name}")
        return p.says, values

    @staticmethod
    def with_all(name, names, values):
        """The line that uses a theorem for these values."""
        said = [f"{x}: {_write_term(values[y])}" for x, y in names.items() if y in values]
        return f"by {name} with {', '.join(said)}" if said else f"by {name}"

    def do_apply(self, script, goal, rest, line):
        name, settings = self.source(rest)
        says, given = self.says(script, goal, name, settings)
        error, missing = None, []
        for names, needed, end in opened(says):
            values = dict(given)
            if end[0] == "name" or not fits(end, goal.tree, values):
                continue
            needed = [_put(tree, values) for tree in needed]
            missing = left_open(*needed)
            if missing:
                continue
            for last in dict.fromkeys((f"by {rest}", self.with_all(name, names, values))):
                try:
                    return self.backwards(script, goal, last, needed), line
                except ProofError as problem:
                    error = problem
        if missing:
            raise ProofError(f"say what {missing[0]} should be, as in \"apply {name} with {missing[0]}: ...\"")
        raise error or ProofError(f"{name} doesn't say anything like the goal at its end: {_write(says, symbols=True)}")

    def do_rewrite(self, script, goal, rest, line):
        inside = re.search(r"\sin\s+(\w+)$", rest)
        place = inside and self.fact(goal, inside[1])
        if place:
            rest = rest[:inside.start()]
        elif inside:
            raise ProofError(f"nothing that is known has the name {inside[1]}")
        back = rest.startswith("<-")
        name, settings = self.source(rest[2:].strip() if back else rest)
        says, given = self.says(script, goal, name, settings)
        tree = place.says if place else goal.tree
        error, missing, is_equation = None, [], False
        for names, needed, end in opened(says):
            if end[0] not in ("=", "<->"):
                continue
            is_equation = True
            old, new = (end[2], end[1]) if back else end[1:]
            values = first_fit(old, tree, given)
            if values is None:
                continue
            needed, (old, new) = [_put(one, values) for one in needed], (
                _put(("not", one), values)[1] if end[0] == "<->" else _put(("=", one, one), values)[1] for one in (old, new))
            missing = left_open(*needed, new if end[0] == "<->" else ("=", new, new))
            if missing:
                continue
            result = replaced(tree, old, new)
            if result == tree:
                error = ProofError("this changes nothing")
                continue
            for last in dict.fromkeys((f"by {name}" + (f" with {settings}" if settings else ""), self.with_all(name, names, values))):
                try:
                    if not place:
                        return self.backwards(script, goal, last, needed + [result]), line
                    label = self.new_label(goal)
                    fact = f"{_write(result)}  {last}"
                    known = goal.with_(goal.tree, *((None, one) for one in needed))
                    now = self.line(script, known, f"{fact} as {label}")
                    return [("show", one, None, goal.with_(one)) for one in needed] + now, line
                except ProofError as problem:
                    error = problem
        if missing:
            raise ProofError(f"say what {missing[0]} should be, as in \"rewrite {name} with {missing[0]}: ...\"")
        if not is_equation:
            raise ProofError(f"{name} isn't an equation or an \"if and only if\": {_write(says, symbols=True)}")
        raise error or ProofError(f"there is no place where {name} fits: {_write(says, symbols=True)}")

    # ----- taking goals and facts apart -----

    @staticmethod
    def nothing_after(word, rest):
        if rest:
            raise ProofError(f"nothing can come after {word}")

    def do_split(self, script, goal, rest, line):
        self.nothing_after("split", rest)
        tree = goal.tree if goal.tree[0] == "and" else basic(goal.tree)
        if tree[0] == "and":
            needed = list(tree[1:])
        elif tree[0] == "<->":
            needed = [("->", tree[1], tree[2]), ("->", tree[2], tree[1])]
        else:
            raise ProofError("split needs a goal with \"and\" or \"<->\"")
        return self.backwards(script, goal, None, needed), line

    def one_side(self, script, goal, rest, line, k):
        self.nothing_after(line, rest)
        tree = goal.tree
        if tree[0] != "or":
            raise ProofError(f"{line} needs a goal with \"or\"")
        side = tree[1] if k == 0 else tree[2] if len(tree) == 3 else ("or", *tree[2:])
        return self.backwards(script, goal, None, [side]), line

    def do_left(self, script, goal, rest, line):
        return self.one_side(script, goal, rest, line, 0)

    def do_right(self, script, goal, rest, line):
        return self.one_side(script, goal, rest, line, 1)

    def do_show(self, script, goal, rest, line):
        text, label, reasons = script.parts(rest.rstrip(":").strip())
        if reasons is not None:
            raise ProofError("leave out show if it has a by")
        if not text:
            raise ProofError("say what to show first")
        tree = script.formula(text, goal.names)
        label = label or self.new_label(goal)
        return [("show", tree, label, goal.with_(tree)), goal.with_(goal.tree, (label, tree))], line

    def do_cases(self, script, goal, rest, line):
        text, label, reasons = script.parts(rest)
        p = self.fact(goal, text)
        if p is None:
            tree = script.formula(text, goal.names)
        elif reasons is not None:
            raise ProofError(f"{text} is known, so it needs no by")
        else:
            form = tree = basic(p.says)
            if form[0] == "and":
                parts = []
                for part in form[1:]:
                    parts[-1:] = self.line(script, parts[-1] if parts else goal, f"{_write(part)}  by {text}")
                return parts, line
            if form[0] == "exists":
                x = label or form[1]
                while not label and (x in goal.names or x in self.theory._constants):
                    x += "_"
                body = _put(form[3], {form[1]: ("name", x)})
                return self.line(script, goal, f"obtain {x} where {_write(body)}  by {text}"), line
            if form[0] == "<->":
                parts = self.line(script, goal, f"{_write(('->', form[1], form[2]))}  by {text}")
                return parts[:-1] + self.line(script, parts[-1], f"{_write(('->', form[2], form[1]))}  by {text}"), line
            if form[0] != "or":
                raise ProofError(f"{text} has no parts to look at. It needs an \"or\", \"and\", \"<->\" or \"there exists\"")
        trees = tree[1:] if tree[0] == "or" else (tree, ("not", tree))
        before = []
        if reasons is not None:
            before = self.line(script, goal, f"{_write(_joined('or', trees))}  by {reasons}")
            goal = before.pop()
        try:
            script.step(_joined("or", trees), None, goal.facts, goal.names)
        except ProofError as error:
            raise ProofError(f"it isn't clear that one of these cases must hold: {error}", None, error.counterexample) from None
        label = label or self.new_label(goal)
        return before + [("case", one, label, goal.with_(goal.tree, (label, one))) for one in trees], line

    def do_induction(self, script, goal, rest, line):
        x, _, axiom = rest.partition(" by ")
        x = x.strip()
        axioms = [axiom.strip()] if axiom else self.theory._schemas()
        parts = []
        if x in goal.names:
            raise ProofError(f"{x} is one fixed thing now. Do the induction before \"take {x}\"")
        while x and basic(goal.tree)[0] == "forall" and basic(goal.tree)[1] != x:
            parts[-1:] = self.line(script, goal, f"take {self.free_name(basic(goal.tree)[1], goal)}")
            goal = parts[-1]
        form = basic(goal.tree)
        if form[0] != "forall":
            raise ProofError(f"induction needs a goal with \"for all{' ' + x if x else ''}\"")
        x = form[1]
        for name in axioms:
            if name not in self.theory:
                raise ProofError(f"there is nothing called {name!r}")
            if not self.theory._fitting(self.theory[name], goal.tree):
                continue
            says = script.from_theory(self.theory[name], goal.tree, None, goal.names).says
            for _, needed, end in opened(says):
                if needed and same_form(end) == same_form(goal.tree):
                    new = self.backwards(script, goal, f"by {name}", needed)
                    return parts[:-1] + [self.begun(script, part, x) for part in new], line
        raise ProofError("this theory has no axiom like induction that fits here")

    def free_name(self, x, goal):
        while x in goal.names or x in self.theory._constants:
            x += "_"
        return x

    def begun(self, script, part, x):
        """In a goal such as "for all n: p(n) -> p(s(n))", take the n and suppose p(n)."""
        if isinstance(part, str):
            return part
        word, tree, label, goal = part
        lines = []
        while basic(goal.tree)[0] in ("forall", "->"):
            form = basic(goal.tree)
            if form[0] == "->" and not lines:
                break
            if form[0] == "forall":
                if any(line.startswith("suppose") for line in lines):
                    break                             # this one belongs to what is shown
                line = f"take {self.free_name(form[1], goal)}"
            else:
                line = "suppose"
            line, goal = self.line(script, goal, line)
            lines.append(line)
            if line.startswith("suppose"):
                break
        return (word, tree, label, _Begun(lines, goal)) if lines else part

    def do_auto(self, script, goal, rest, line):
        if rest and not re.fullmatch(r"\d+(\.\d+)?", rest):
            raise ProofError("after auto only a number of seconds can come")
        script.seconds = seconds = float(rest or 10)
        facts = [p for _, p in goal.facts]
        try:
            script.step(goal.tree, None, goal.facts, goal.names)
            return ["by"], "by"
        except ProofError:
            pass
        given = []
        for name in self.theory:
            t = self.theory[name]
            if name in (self.name, self.theory._numbers_name) or t.kind == "schema" and not self.theory._fitting(t, goal.tree):
                continue
            p = script.from_theory(t, goal.tree, None, goal.names) if t.kind == "schema" else derive("same meaning", t._sequent, data=(t._tree,))
            script.cite(p, name)
            given.append(p)
        if self.theory._numbers:
            p = script.step_with_numbers(given, facts, goal.tree)
        else:
            found = search_proof(given + facts[::-1], goal.tree, seconds=seconds)
            if not found:
                raise ProofError(f"found no proof in {seconds:g} seconds" if found is None else "this doesn't follow from what is known")
            p = found.sequent
        used = {script.cited[id(p)] for p in _own_steps(p, script.cited) if id(p) in script.cited}
        last = "by " + ", ".join(name for name in self.theory if name in used)
        try:
            return self.line(script, goal, last), last
        except ProofError:
            raise ProofError(f"there is a proof {last}, but it is too long for one step. Give it a goal in between, or prove it as a "
                             "theorem of its own") from None

    # ----- ideas -----

    def ideas(self, goal):
        """Steps that could work, the best ones first."""
        yield "by"
        form = basic(goal.tree)
        if goal.tree[0] in ("and", "<->") or form[0] in ("and", "<->"):
            yield "split"
        if form[0] == "forall":
            yield f"take {self.free_name(form[1], goal)}"
            if any(self.theory._fitting(self.theory[name], goal.tree) for name in self.theory._schemas()):
                yield f"induction {form[1]}"
        if form[0] in ("->", "not"):
            yield "suppose"
        if goal.tree[0] == "or":
            yield from ("left", "right")
        if form == FALSE:
            yield "contradiction"
        for label, p in goal.facts:
            if label and basic(p.says)[0] in ("or", "exists", "and"):
                yield f"cases {label}"
        names = [label for label, _ in goal.facts[::-1] if label] + list(self.theory)[::-1]
        for name in names:
            yield f"by {name}"
        yield "auto 2"
        for name in names:
            yield f"apply {name}"
        for name in names:
            if name not in self.theory or self.theory[name].kind != "schema":
                yield f"rewrite {name}"
        if form[0] not in ("forall", "->", "not", "and", "false"):
            yield f"suppose {_write(('not', goal.tree))}"

    # ----- the whole proof -----

    def written(self, filled, goal, inner=""):
        """The lines of the proof of a goal, as [(how far to the right, text)]."""
        lines = []
        if isinstance(goal, _Begun):
            lines, goal = [inner + line for line in goal.lines], goal.goal
        if goal not in filled:
            return lines + [f"{inner}# left to show: {_write(goal.tree)}"]
        for part in filled[goal]:
            if isinstance(part, str):
                lines.append(inner + part)
            elif isinstance(part, tuple):
                word, tree, label, below = part
                lines.append(f"{inner}{word} {_write(tree)}{f' as {label}' if label else ''}:")
                lines += self.written(filled, below, inner + "    ") or [inner + "    by"]
            else:
                lines += self.written(filled, part, inner)
        return lines

    @staticmethod
    def shorter(lines):
        """The same proof without names that aren't used, and without "show p:" where it isn't needed."""
        text = "\n".join(lines)
        for label in set(re.findall(r"\bas (h\d+)\b", text)):
            if len(re.findall(rf"\b{label}\b", text)) == len(re.findall(rf"\bas {label}\b", text)):
                text = re.sub(rf" as {label}\b", "", text)
        lines = text.split("\n")
        k = len(lines) - 1
        while k >= 0:                                 # from the end, so that what is inside comes first
            line = lines[k]
            indent = len(line) - len(line.lstrip())
            says = re.match(r"\s*show (.*):$", line)
            if says and not re.search(r"\sas \w+$", says[1]) and FirstOrderFormula(says[1])._tree[0] not in ("and", "true"):
                end = k + 1
                while end < len(lines) and len(lines[end]) - len(lines[end].lstrip()) > indent:
                    end += 1
                inside = [one.strip() for one in lines[k + 1:end]]
                if all(one.split()[0] not in ("take", "suppose", "obtain", "use", "case", "show", "contradiction", "#") and
                       not re.search(r"\sas \w+$", one) for one in inside):
                    last = inside.pop() if inside and inside[-1].split()[0] == "by" else ""
                    form = same_form(FirstOrderFormula(says[1])._tree)
                    if last not in ("", "by"):
                        inside.append(f"{says[1]}  {last}")
                    elif form[0] != "=" or form[1] != form[2]:             # nobody needs to be told that a = a
                        inside.append(says[1])
                    lines[k:end] = [" " * indent + one for one in inside]
            elif says and (k + 1 == len(lines) or len(lines[k + 1]) - len(lines[k + 1].lstrip()) <= indent):
                lines.insert(k + 1, " " * (indent + 4) + "by")
            k -= 1
        return lines

    def text(self, filled, left):
        lines = self.written(filled, self.first(filled, left))
        return "\n".join(self.shorter(lines))

    def first(self, filled, left):
        return next(iter(filled), None) or left[0]

    def finish(self, filled):
        self.need_new_name()
        lines = self.written(filled, self.first(filled, ()))
        statement = self.statement if self.name not in self.theory else None
        try:
            return self.theory.prove(self.name, statement, "\n".join(self.shorter(lines)))
        except ProofError:
            return self.theory.prove(self.name, statement, "\n".join(lines))


class _Begun:
    """A goal with some lines that are already there before it."""

    def __init__(self, lines, goal):
        self.lines, self.goal = lines, goal
