"""The steps of a proof in a TypeTheory. Each of them puts a piece of a term in place of a goal."""

import re

from ..proof_system.script import ProofError
from ..type_theory.filling_in import _Around, _Filler, _missing_in
from ..type_theory.kernel import _around, _inputs
from ..type_theory.reading import _NAME, _read
from ..type_theory.values import _Entry, _Stuck, _variable, TypingError
from ..type_theory.writing import _write
from .proof import Goal

__all__ = []

# ---------------------------------------------------------------------------
# A goal is a place in the term where something is missing: the variables
# around it with their types, and the type that is needed. A step replaces
# it with a term that can have ("goal", another goal) in it. As each goal has
# exactly the variables of its place, the pieces fit together as they are.
#
# Most steps write down what they mean with holes, for example "pair _ _",
# and let the part of TypeTheory that reads terms find the types. The holes
# that are still open then are the new goals. After each step the kernel
# checks the piece, with an assumption for each goal, and in the end it checks
# the whole term. So nothing here has to be trusted.
#
# Besides what reading.py makes, the texts here can have
#     ("term", term, type)      something that is a term already, with the type as a value
#     ("make", f)               f(around) gives the term and its type
# ---------------------------------------------------------------------------

_HELP = """\
take x              an input gets the name x. suppose h does the same
by t                t has the type that is needed. Each _ in it can become a goal
apply f             as by f _ _, with as many inputs as it needs
show A as h         make a goal for A first
rewrite e           put b for a, if e is a proof of a = b. rewrite <- e, rewrite e in h
induction n         a goal for each constructor
cases h as a, b     the same for a pair or one of two
split, left, right  the parts of a pair, or one side of a sum
use t               to show that there is an x, show it for t
simplify            work out what can be. simplify in h
auto a, b           try what is known, and a and b
focus 2, undo, redo, hint, text, save file, quit"""
_DEPTH = 5                   # how many steps after each other auto tries
_MOST = 400                  # and how many in all
_OLD = " "                   # after a name that can't be used anymore


class _Goal:

    __slots__ = ("names", "types", "type")

    def __init__(self, names, types, type):
        self.names, self.types, self.type = names, types, type

    @property
    def around(self):
        return _Around(self.names, self.types)

    def __len__(self):
        return len(self.names)


class _Steps(_Filler):
    """Reads texts that have terms in them."""

    def infer(self, tree, around, wanted=None):
        if tree[0] == "term":
            return tree[1:]
        if tree[0] == "make":
            return tree[1](around)
        return super().infer(tree, around, wanted)


class TypeSteps:
    """What an InteractiveProof needs to know about a TypeTheory."""

    help = _HELP
    in_a_hurry = False

    def __init__(self, theory, name, statement):
        if statement is None:
            raise ValueError("say which type")
        self.theory, self.name, self.statement = theory, name, " ".join(statement.split())
        self.kind = theory._type_term(statement)

    @property
    def values(self):
        return self.theory._values

    def need_new_name(self):
        self.theory._new_name(self.name)

    def start(self):
        return _Goal((), (), self.values.value(self.kind))

    def title(self):
        return f"{self.name} : {_write(self.kind)}"

    def shown(self, goal):
        known = []
        for k, (name, a) in enumerate(zip(goal.names, goal.types)):
            if _OLD not in name and name not in goal.names[k + 1:]:
                known.append((name, self.write(self.term(a, k), goal.names[:k])))
        return _TypeGoal((), known, self.write(self.term(goal.type, len(goal)), goal.names))

    @staticmethod
    def write(term, names):
        """The text of a term. Names of variables that can't be used anymore get a sign."""
        return _write(term, [name.replace(_OLD, "'") for name in names])

    def known_already(self, goal):
        """The proof of a goal that says a = a. Another goal with something known of this type isn't done by itself, because
        then it matters what is taken."""
        both = self.equation(goal.type)
        if both and self.term(both[1], len(goal)) == self.term(both[2], len(goal)):
            return self.refine(goal, ("name", "refl", both[3]))[0]
        return None

    # ----- small things -----

    def term(self, v, depth):
        return self.values.term(v, depth)

    def value(self, term, depth):
        return self.values.value(term, _around(depth))

    def whole(self, v):
        """The value with its outside worked out."""
        return self.values.open(v)

    def equation(self, v):
        """(the type, a, b, the level) if the value is the type a = b."""
        v = self.whole(v)
        if isinstance(v, _Stuck) and v.head[:2] == ("const", "Equal") and len(v.inputs) == 3:
            return (*(x for x, _ in v.inputs), v.head[2])
        return None

    def data(self, v):
        """(what is known about it, its inputs, its level) if the value is a type with constructors."""
        v = self.whole(v)
        if isinstance(v, _Stuck) and v.head[0] == "const" and self.values.names[v.head[1]].kind == "data":
            return self.values.names[v.head[1]].about, [x for x, _ in v.inputs], v.head[2]
        return None

    def free_name(self, name, names):
        name = name.strip() or "x"
        name = "x" if name == "_" else name
        while name in names or name in self.values.names:
            name += "'"
        return name

    def new_name(self, name, goal):
        if not _NAME.match(name) or "." in name or "^" in name or name == "Type":
            raise ProofError(f"{name!r} can't be a name")
        if name in goal.names:
            raise ProofError(f"{name} is already the name of something else")

    def place(self, goal, name):
        """The number of a variable, from outside, or None."""
        return len(goal) - 1 - goal.names[::-1].index(name) if name in goal.names else None

    # ----- a piece of the term -----

    def work(self, do):
        try:
            return self.theory._work(do)
        except TypingError as error:
            raise ProofError(str(error)) from None

    @staticmethod
    def read(text):
        try:
            return _read(text)
        except TypingError as error:
            raise ProofError(str(error)) from None

    def refine(self, goal, tree):
        """The term for a text, and a goal for each hole in it."""
        filler = _Steps(self.values)

        def do():
            term = filler.check(tree, goal.type, goal.around)
            return self.with_goals(self.term(self.value(term, len(goal)), len(goal)), goal)
        piece, new = self.work(do)
        self.check(goal, piece, new)
        return piece, new

    def with_goals(self, term, goal):
        """What is still to be found in a term becomes goals."""
        new, seen = [], set()

        def clear(term, *_):
            if _missing_in(term):
                raise TypingError(f"it isn't clear what the _ in {self.write(term, goal.names)} is, so say more")
            return term

        def go(term, names, types):
            head, inputs = term, []
            while head[0] == "app":
                inputs.append((head[2], head[3]))
                head = head[1]
            if head[0] == "meta":
                if head[1] in seen:
                    raise TypingError("the same thing is missing in two places, so say what it is")
                seen.add(head[1])
                kind = self.values.kinds[head[1]]()
                for x, _ in inputs[::-1]:
                    kind = self.whole(kind)[4](self.value(x, len(names)))
                kind = self.term(kind, len(names))
                if _missing_in(kind):
                    raise TypingError("one of the goals would depend on what is missing in another one, so say that first"
                                      + (", with use" if term else ""))
                new.append(_Goal(names, types, self.value(kind, len(names))))
                return "goal", new[-1]
            if term[0] == "lam":
                _, name, hidden, a, body = term
                a = clear(a)
                name = self.free_name(name, names)
                return "lam", name, hidden, a, go(body, names + (name,), types + (self.value(a, len(names)),))
            if head is term:
                return clear(term)
            for x, hidden in inputs[::-1]:
                head = ("app", head, clear(x) if hidden else go(x, names, types), hidden)
            return head
        term = go(term, goal.names, goal.types)
        if seen & _missing_in(term):
            raise TypingError("something depends on what is missing, so say what it is")
        return term, new

    def check(self, goal, piece, new):
        """Let the kernel check a piece, with something assumed for each goal."""
        names, added = self.values.names, []

        def assumed(term):
            if term[0] == "goal":
                return places[term[1]]
            return tuple(assumed(part) if isinstance(part, tuple) else part for part in term)
        places = {}
        try:
            for one in new:
                kind = self.term(one.type, len(one))
                for k in range(len(one) - 1, -1, -1):
                    kind = ("pi", "x", False, self.term(one.types[k], k), kind)
                name = f"?{len(added) + 1}"
                names[name] = _Entry("assumption", kind)
                added.append(name)
                term = ("const", name, 0)
                for k in range(len(one)):
                    term = ("app", term, ("var", len(one) - 1 - k), False)
                places[one] = term
            self.work(lambda: self.theory._kernel.check(assumed(piece), goal.type, goal.types))
        finally:
            for name in added:
                del names[name]

    # ----- one step -----

    def step(self, goal, word, rest, line):
        own = getattr(self, "do_" + word, None) if word.isalpha() else None
        if own is None:
            raise ProofError(f"{word!r} isn't a step. There are take, suppose, by, apply, show, rewrite, induction, cases, split, left, "
                             "right, use, simplify, contradiction, auto and focus")
        piece, new = own(goal, rest)
        return piece, new, line

    def do_take(self, goal, rest):
        names = re.split(r"[,\s]+", rest) if rest else [None]
        lams = []
        for name in names:
            goal, lam = self.taken(goal, name)
            lams.append(lam)
        return self.functions(lams, ("goal", goal)), [goal]

    def taken(self, goal, name):
        form = self.whole(goal.type)
        if not isinstance(form, tuple) or form[0] != "pi":
            raise ProofError(f"the goal isn't a function, \"if\" or \"for all\": {self.shown(goal).statement}")
        _, own, hidden, a, b = form
        if name is None:
            name = self.free_name("h" if own == "_" else own, goal.names)
        self.new_name(name, goal)
        depth = len(goal)
        return (_Goal(goal.names + (name,), goal.types + (a,), b(_variable(depth))), (name, hidden, self.term(a, depth)))

    @staticmethod
    def functions(lams, term):
        for name, hidden, a in lams[::-1]:
            term = ("lam", name, hidden, a, term)
        return term

    def do_suppose(self, goal, rest):
        text, _, name = rest.rpartition(" as ") if " as " in rest else ("", "", rest)
        if not text and name and (not _NAME.match(name) or name in goal.names or name in self.values.names):
            text, name = name, ""
        if text:
            form = self.whole(goal.type)
            said = self.value(self.type_of_text(goal, text), len(goal))
            if not isinstance(form, tuple) or form[0] != "pi" or not self.work(lambda: self.values.same(form[3], said, len(goal))):
                raise ProofError(f"{text} can't be supposed for the goal {self.shown(goal).statement}")
        return self.do_take(goal, name)

    def type_of_text(self, goal, text):
        filler, tree = _Steps(self.values), self.read(text)

        def do():
            term = self.term(self.value(filler.type(tree, goal.around), len(goal)), len(goal))
            if _missing_in(term):
                raise TypingError(f"something is missing in {text}")
            return term
        return self.work(do)

    def do_by(self, goal, rest):
        if not rest:
            raise ProofError("say what is of this type, as in \"by refl\"")
        return self.refine(goal, self.read(rest))

    def do_apply(self, goal, rest):
        if not rest:
            raise ProofError("say what to apply")
        tree, error = self.read(rest), None
        for _ in range(self.inputs_of(goal, tree) + 1):
            try:
                return self.refine(goal, tree)
            except ProofError as problem:
                error = problem
            tree = ("app", tree, ("hole",), False)
        raise error

    def inputs_of(self, goal, tree):
        """How many inputs something can have, without the hidden ones."""
        filler = _Steps(self.values)

        def do():
            _, kind = filler.infer(tree, goal.around)
            return self.count(kind, len(goal))
        return self.work(do)

    def count(self, kind, depth):
        found, kind = 0, self.whole(kind)
        while isinstance(kind, tuple) and kind[0] == "pi":
            found += not kind[2]
            kind, depth = self.whole(kind[4](_variable(depth))), depth + 1
        return found

    def do_show(self, goal, rest):
        text, _, name = rest.rstrip(":").rpartition(" as ") if " as " in rest else (rest.rstrip(":"), "", "")
        if not text.strip():
            raise ProofError("say what to show first")
        name = name.strip() or self.free_name("h", goal.names)
        self.new_name(name, goal)
        a = self.type_of_text(goal, text)
        return self.with_known(goal, name, a)

    def with_known(self, goal, name, a, proof=None, instead=None):
        """The goal with something more that is known, and before it a goal for that, if there is no proof yet. instead is the
        number of a variable that it takes the place of."""
        first = _Goal(goal.names, goal.types, self.value(a, len(goal)))
        names = goal.names if instead is None else self.aged(goal.names, [instead])
        then = _Goal(names + (name,), goal.types + (first.type,), goal.type)
        proof, new = (("goal", first), [first]) if proof is None else (proof, [])
        return ("app", ("lam", name, False, a, ("goal", then)), proof, False), new + [then]

    @staticmethod
    def aged(names, places):
        return tuple(name + _OLD if k in places and _OLD not in name else name for k, name in enumerate(names))

    def pair(self, goal):
        found = self.data(goal.type)
        return found if found and found[0].name == "Pair" else None

    def do_split(self, goal, rest):
        found = self.data(goal.type)
        if rest or not found or len(found[0].constructors) != 1:
            raise ProofError("split needs a goal like A * B, and nothing after it")
        name = found[0].constructors[0]
        tree = ("name", name, found[2])
        for _, hidden, _ in self.values.names[name].about.inputs:
            tree = tree if hidden else ("app", tree, ("hole",), False)
        return self.refine(goal, tree)

    def do_left(self, goal, rest, k=0):
        found = self.data(goal.type)
        if rest or not found or found[0].name != "Sum":
            raise ProofError("left and right need a goal like A + B, and nothing after them")
        return self.refine(goal, ("app", ("name", found[0].constructors[k], found[2]), ("hole",), False))

    def do_right(self, goal, rest):
        return self.do_left(goal, rest, 1)

    def do_use(self, goal, rest):
        found = self.pair(goal)
        if not rest or not found:
            raise ProofError("use needs a goal like (x : A) * B, and what to take for x")
        return self.refine(goal, ("app", ("app", ("name", "pair", found[2]), self.read(rest), False), ("hole",), False))

    def do_contradiction(self, goal, rest):
        if rest:
            return self.refine(goal, ("app", ("name", "absurd", 0), self.read(rest), False))
        piece, new = self.refine(goal, ("app", ("name", "absurd", 0), ("hole",), False))
        return self.put_in(piece, {new[0]: self.searched(new[0], [])}), []

    # ----- each constructor -----

    def known_thing(self, goal, text):
        """(its number if it is a variable, the term, its type) for a text."""
        k = self.place(goal, text)
        if k is not None:
            return k, ("var", len(goal) - 1 - k), goal.types[k]
        filler, tree = _Steps(self.values), self.read(text)

        def do():
            term, kind = filler.infer(tree, goal.around)
            term, kind = filler.fill_hidden(term, kind, goal.around)
            term, kind = (self.term(self.value(term, len(goal)), len(goal)), self.term(kind, len(goal)))
            if _missing_in(term) or _missing_in(kind):
                raise TypingError(f"something is missing in {text}")
            return None, term, self.value(kind, len(goal))
        return self.work(do)

    def do_cases(self, goal, rest):
        return self.each_constructor(goal, rest, "cases")

    def do_induction(self, goal, rest):
        text = rest.partition(" as ")[0].strip()
        lams = []
        while _NAME.match(text) and text not in goal.names and text not in self.values.names:       # take everything up to it first
            form = self.whole(goal.type)
            if not isinstance(form, tuple) or form[0] != "pi":
                raise ProofError(f"there is nothing with the name {text}")
            goal, lam = self.taken(goal, text if form[1] == text else None)
            lams.append(lam)
        piece, new = self.each_constructor(goal, rest, "induction")
        return self.functions(lams, piece), new

    def each_constructor(self, goal, rest, word):
        text, _, given = rest.partition(" as ")
        given = [x for x in re.split(r"[,\s]+", given) if x]
        if not text:
            raise ProofError(f"say what {word} should be about")
        depth = len(goal)
        place, e, kind = self.known_thing(goal, text.strip())
        found = self.data(kind)
        if not found:
            raise ProofError(f"{text} has the type {self.write(self.term(kind, depth), goal.names)}, which has no constructors")
        data, inputs, up = found
        indices = [self.term(x, depth) for x in inputs[len(data.parameters):]]
        if any(i[0] != "var" for i in indices) or len(set(indices)) < len(indices):
            raise ProofError(f"in the type of {text}, {self.write(self.term(kind, depth), goal.names)}, there must be "
                             "different variables after the parameters")
        # What is known about a variable changes with it, so it goes into the goal first, and comes out again afterwards.
        changing = {depth - 1 - i[1] for i in indices} | ({place} if place is not None else set())
        moved = []
        for k in range(min(changing, default=depth), depth):
            if k not in changing and _uses_any(self.term(goal.types[k], k), {k - 1 - j for j in changing | set(moved) if j < k}):
                moved.append(k)
        whole = self.term(goal.type, depth)
        for k in moved[::-1]:
            whole = ("pi", goal.names[k].strip(), False, _lifted(self.term(goal.types[k], k), depth - k),
                     _with_places(whole, [("var", depth - 1 - k)]))
        motive = _with_places(whole, indices + [e])
        count = len(indices) + 1

        def make(around):
            return motive, ("type", filler.level_of(self.value(motive, depth + count), around))
        filler = _Steps(self.values)
        tree = ("app", ("name", data.name + ".rec", up), ("lam", [("x", False, None)] * count, ("make", make)), False)
        for _ in data.constructors:
            tree = ("app", tree, ("hole",), False)
        tree = ("app", tree, ("term", e, kind), False)
        piece, new = self.refine(_Goal(goal.names, goal.types, self.value(whole, depth)), tree)
        for k in moved:
            piece = ("app", piece, ("var", depth - 1 - k), False)
        pieces, goals = {}, []
        own = goal.names[place].strip() if place is not None else "x"
        for name, one in zip(data.constructors, new):
            about = self.values.names[name].about
            names = [(own if again else "x") if x == "_" else x for (x, _, _), again in zip(about.inputs, about.recursive)]
            names += ["known"] * sum(again is not None for again in about.recursive)
            asked, given = given[:len(names)], given[len(names):]
            one_goal, lams = _Goal(self.aged(one.names, changing | set(moved)), one.types, one.type), []
            for k, x in enumerate(names + [goal.names[k].strip() for k in moved]):
                x = asked[k] if k < len(asked) else self.free_name(x, one_goal.names)
                one_goal, lam = self.taken(one_goal, x)
                lams.append(lam)
            one_goal = self.simple(one_goal)
            pieces[one] = self.functions(lams, ("goal", one_goal))
            goals.append(one_goal)
        if given:
            raise ProofError(f"there is nothing left that could have the name {given[0]}")
        return self.put_in(piece, pieces), goals

    @staticmethod
    def put_in(term, pieces):
        """The term with pieces in place of goals."""
        if term[0] == "goal":
            return pieces.get(term[1], term)
        return tuple(TypeSteps.put_in(part, pieces) if isinstance(part, tuple) else part for part in term)

    # ----- equations -----

    def do_rewrite(self, goal, rest):
        depth, instead = len(goal), None
        inside = re.search(r"\sin\s+(\S+)$", rest)
        if inside:
            instead = self.place(goal, inside[1])
            if instead is None:
                raise ProofError(f"nothing that is known has the name {inside[1]}")
            rest = rest[:inside.start()]
        back = rest.startswith("<-")
        rest = rest[2:].strip() if back else rest
        if not rest:
            raise ProofError("say which equation to use")
        tree, filler = self.read(rest), _Steps(self.values)
        target = goal.type if instead is None else goal.types[instead]

        def look(where):
            """The proof of the equation, its type, and the formula with a new variable where the old side was."""
            term, kind = filler.infer(tree, goal.around)
            while True:
                term, kind = filler.fill_hidden(term, kind, goal.around)
                form = self.whole(kind)
                if not isinstance(form, tuple) or form[0] != "pi":
                    break
                x = filler.missing(form[3], goal.around)
                term, kind = ("app", term, x, False), form[4](self.value(x, depth))
            both = self.equation(kind)
            if not both:
                raise TypingError(f"{rest} isn't a proof of an equation, but has the type {filler.text(kind, goal.around)}")
            old = both[2] if back else both[1]
            pattern = self.term(old, depth)
            if _head(pattern)[0] == "meta":
                raise TypingError(f"{rest} fits everywhere, so say what it is about")
            for part in _parts(where):
                if (_head(part) == _head(pattern) or pattern[0] == "num" == part[0] or _head(pattern)[:2] == ("const", "succ") and part[0] == "num"):
                    self.values.careful = True
                    try:
                        fits = self.values.attempt(lambda part=part: self.values.same(old, self.value(part, depth), depth))
                    finally:
                        self.values.careful = False
                    if fits:
                        break
            else:
                return None
            term = self.term(self.value(term, depth), depth)
            if _missing_in(term):
                raise TypingError(f"it isn't clear what {rest} is about, so give it more inputs")
            return term, self.value(self.term(kind, depth), depth), _with_places(where, [part])

        found = self.work(lambda: look(self.term(target, depth)))
        if found is None:
            found = self.work(lambda: look(self.simplified(target, goal)))
        if found is None:
            raise ProofError(f"there is no place where {rest} fits")
        proof, kind, body = found
        forward = back == (instead is None)              # does transport go the way of the equation?
        proof = ("term", proof, kind)
        proof = proof if forward else ("app", ("name", "symmetric", 0), proof, False)

        def make(around):
            return body, ("type", filler.level_of(self.value(body, depth + 1), around))
        step = ("app", ("app", ("name", "transport", 0), ("lam", [("x", False, None)], ("make", make)), False), proof, False)
        _, a, b, _ = self.equation(kind)
        if instead is None:
            return self.refine(goal, ("app", step, ("hole",), False))
        result = self.values.value(body, _around(depth) + ((a if back else b),))
        known = ("term", ("var", depth - 1 - instead), goal.types[instead])
        new, _ = self.refine(_Goal(goal.names, goal.types, result), ("app", step, known, False))
        return self.with_known(goal, goal.names[instead], self.term(result, depth), new, instead)

    # ----- working things out -----

    def do_simplify(self, goal, rest):
        if not rest:
            new = self.simple(goal)
            if self.term(new.type, len(goal)) == self.term(goal.type, len(goal)):
                raise ProofError("nothing can be simplified here")
            return ("goal", new), [new]
        k = self.place(goal, rest[2:].strip()) if rest.startswith("in ") else None
        if k is None:
            raise ProofError("it should be like \"simplify\" or \"simplify in h\"")
        above = _Goal(goal.names[:k], goal.types[:k], goal.types[k])
        new = _Goal(goal.names, goal.types[:k] + (self.simple(above).type,) + goal.types[k + 1:], goal.type)
        return ("goal", new), [new]

    def simple(self, goal):
        return _Goal(goal.names, goal.types, self.value(self.work(lambda: self.simplified(goal.type, goal)), len(goal)))

    def simplified(self, v, goal):
        """The term of a value where everything is worked out that gets simpler by that: succ n + 0 becomes succ (n + 0), and not the rec
        behind the +."""
        term = self.term(v, len(goal))
        first = [name for name, entry in self.values.names.items() if entry.kind == "definition" and _has(term, name)]
        names = first + [name for name, entry in self.values.names.items() if entry.kind == "definition" and name not in first]
        filler = _Filler(self.values)

        def next_one(v):
            """What a stuck value becomes with the next constructor, or None if there is nothing to do."""
            while True:
                entry = self.values.names[v.head[1]] if v.head[0] == "const" else None
                if entry and entry.kind == "rec":
                    return self.values.recursion(entry.about, v.head, v.inputs)
                if not entry or entry.kind != "definition":
                    return v
                v = self.values.open(self.values.put_all(self.values.value(entry.value), v.inputs), False)
                if not isinstance(v, _Stuck):
                    return v if v[0] != "lam" else None

        def named(v, around):
            """A stuck rec as a function with a name, or None."""
            for name in names:
                body, count = self.values.names[name].value, 0
                while body[0] == "lam":
                    body, count = body[4], count + 1
                if not count or _head(body) != v.head or v.head[2]:
                    continue
                before = len(self.values.found)

                def fits():
                    f, kind = _Stuck(("const", name, 0)), self.values.type_of_name(name)
                    for _ in range(count):
                        form = self.whole(kind)
                        x = self.value(filler.missing(form[3], around), len(around))
                        f, kind = self.values.put(f, x, form[2]), form[4](x)
                    nonlocal result
                    inside = self.values.put_all(self.values.value(self.values.names[name].value), f.inputs)
                    if not self.values.same(inside, v, len(around)):
                        return False
                    result = self.term(f, len(around))
                    return not _missing_in(result) or min(_missing_in(result)) < before
                result = None
                if self.values.attempt(fits):
                    return self.value(result, len(around))
            return None

        def go(v, around):
            while True:
                v = self.values.open(v, False)
                if not isinstance(v, _Stuck):
                    break
                new = next_one(v)
                if new is None or new is v:
                    break
                v = new
            if isinstance(v, _Stuck):
                if v.head[0] == "const" and self.values.names[v.head[1]].kind == "rec":
                    v = named(v, around) or v
                term = ("var", len(around) - 1 - v.head[1]) if v.head[0] == "level" else v.head
                if term[:2] == ("const", "zero"):
                    return "num", 0, term[2]
                for x, hidden in v.inputs:
                    x = go(x, around)
                    if term[:2] == ("const", "succ") and x[0] == "num":
                        term = ("num", x[1] + 1, x[2])
                    else:
                        term = ("app", term, x, hidden)
                return term
            if v[0] in ("type", "num"):
                return v
            kind, name, hidden, a, f = v
            a = a() if kind == "lam" else a
            return kind, name, hidden, go(a, around), go(f(_variable(len(around))), around.with_(name, a))
        return go(v, goal.around)

    # ----- looking for a proof -----

    def do_auto(self, goal, rest):
        given = [name for name in re.split(r"[,\s]+", rest) if name]
        for name in given:
            if name not in self.values.names and name not in goal.names:
                raise ProofError(f"there is nothing with the name {name}")
        return self.searched(goal, given), []

    def searched(self, goal, given):
        """A term for a goal from what is known, with a few steps."""
        left = [_MOST]

        def attempt(goal, step, depth, taken):
            left[0] -= 1
            if left[0] < 0:
                return None
            try:
                piece, new = step()
            except ProofError:
                return None
            done = {}
            for one in new:
                done[one] = go(one, depth - 1, taken)
                if done[one] is None:
                    return None
            return self.put_in(piece, done)

        def go(goal, depth, taken):
            """taken has the goals that this one is for, because coming back to one of them doesn't help."""
            if depth < 0:
                return None
            form = self.whole(goal.type)
            if isinstance(form, tuple) and form[0] == "pi":
                return attempt(goal, lambda: self.do_take(goal, ""), depth + 1, taken)
            says = self.shown(goal)
            if says in taken:
                return None
            taken = taken | {says}
            usable = [name for name, _ in says.known[::-1]]
            tries = [lambda name=name: self.refine(goal, ("name", name, 0)) for name in usable]
            if self.equation(goal.type):
                tries.append(lambda: self.refine(goal, ("name", "refl", 0)))
            steps = []
            data = self.data(goal.type)
            for name in usable:
                about = self.data(goal.types[self.place(goal, name)])
                if about and about[0].name in ("Empty", "Pair", "Sum"):
                    steps.append((name, lambda name=name: self.do_cases(goal, name)))
            if steps:                                    # taking something apart loses nothing, so no other way is needed
                return next(filter(None, (attempt(goal, one, 0, taken) for one in tries)), None) or \
                    attempt(goal, steps[0][1], depth + 1, taken)
            if data and data[0].name in ("Pair", "Unit"):
                tries.append(lambda: self.do_split(goal, ""))
            tries += [lambda name=name: self.do_apply(goal, name) for name in usable + given if self.is_function(goal, name)]
            if data and data[0].name == "Sum":
                tries += [lambda: self.do_left(goal, ""), lambda: self.do_right(goal, "")]
            return next(filter(None, (attempt(goal, one, depth, taken) for one in tries)), None)
        found = go(goal, _DEPTH, frozenset())
        if found is None:
            raise ProofError("found no proof" + (" from what is known" if not given else ""))
        self.check(goal, found, [])
        return found

    def is_function(self, goal, name):
        k = self.place(goal, name)
        if k is None:
            return True
        form = self.whole(goal.types[k])
        return isinstance(form, tuple) and form[0] == "pi"

    # ----- ideas -----

    def ideas(self, goal):
        yield "by refl"
        yield "auto"
        form = self.whole(goal.type)
        names = [name for name, _ in self.shown(goal).known[::-1]]
        if isinstance(form, tuple) and form[0] == "pi":
            yield f"take {self.free_name('h' if form[1] == '_' else form[1], goal.names)}"
        data = self.data(goal.type)
        if data and len(data[0].constructors) == 1 and data[0].name != "Equal":
            yield "split"
        if data and data[0].name == "Sum":
            yield from ("left", "right")
        if self.term(self.simple(goal).type, len(goal)) != self.term(goal.type, len(goal)):
            yield "simplify"
        own = [name for name in list(self.values.names)[::-1] if self.values.names[name].kind in ("definition", "assumption", "constructor")
               and name not in ("transport", "absurd", "case", "if", "first", "second", "transitive")]
        for name in names:
            yield f"by {name}"
            data = self.data(goal.types[self.place(goal, name)])
            if data and data[0].name in ("Pair", "Sum", "Empty"):
                yield f"cases {name}"
        for name in names + own:
            yield f"rewrite {name}"
        for name in names + own:
            yield f"apply {name}"
        for name in names:
            data = self.data(goal.types[self.place(goal, name)])
            if data and any(again for one in data[0].constructors for again in self.values.names[one].about.recursive):
                yield f"induction {name}"

    # ----- the whole term -----

    def joined(self, filled, goal, place):
        """The term for a goal, with place(goal) for each goal that is still open."""
        if goal not in filled:
            return place(goal)

        def go(term):
            if term[0] == "goal":
                return self.joined(filled, term[1], place)
            return tuple(go(part) if isinstance(part, tuple) else part for part in term)
        return go(filled[goal])

    def text(self, filled, left):
        term = self.joined(filled, next(iter(filled), None if filled else left[0]), lambda goal: ("const", f"?{left.index(goal) + 1}", 0))
        return _write(term)

    def finish(self, filled):
        self.need_new_name()
        term = self.joined(filled, next(iter(filled)), None)
        self.work(lambda: self.theory._kernel.check(term, self.values.value(self.kind)))
        self.values.names[self.name] = _Entry("definition", self.kind, term)


class _TypeGoal(Goal):
    """A goal where names have types."""

    __slots__ = ()

    def __str__(self):
        return "\n".join([f"{name} : {says}" for name, says in self.known] + [f"⊢ {self.statement}"])


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------

def _head(term):
    while term[0] == "app":
        term = term[1]
    return term


def _has(term, name):
    return term[:2] == ("const", name) or any(_has(part, name) for part in term[1:] if isinstance(part, tuple))


def _uses_any(term, wanted, inner=0):
    """Does it use one of these variables?"""
    if term[0] == "var":
        return term[1] - inner in wanted
    if term[0] in ("pi", "lam"):
        return _uses_any(term[3], wanted, inner) or _uses_any(term[4], wanted, inner + 1)
    return any(_uses_any(part, wanted, inner) for part in term[1:] if isinstance(part, tuple))


def _lifted(term, by, inner=0):
    """The term at a place with more variables around it."""
    if term[0] == "var":
        return ("var", term[1] + by) if term[1] >= inner else term
    if term[0] in ("pi", "lam"):
        return term[0], term[1], term[2], _lifted(term[3], by, inner), _lifted(term[4], by, inner + 1)
    if term[0] == "app":
        return "app", _lifted(term[1], by, inner), _lifted(term[2], by, inner), term[3]
    return term


def _with_places(term, parts, inner=0):
    """The body of a function \\x1 ... xn. term, with the x in all places of the parts."""
    for k, part in enumerate(parts):
        if term == _lifted(part, inner):
            return "var", inner + len(parts) - 1 - k
    if term[0] == "var":
        return ("var", term[1] + len(parts)) if term[1] >= inner else term
    if term[0] in ("pi", "lam"):
        return term[0], term[1], term[2], _with_places(term[3], parts, inner), _with_places(term[4], parts, inner + 1)
    if term[0] == "app":
        return "app", _with_places(term[1], parts, inner), _with_places(term[2], parts, inner), term[3]
    return term


def _parts(term, inner=0):
    """All parts of a term that use no variable from inside of it, from outside to inside."""
    if not _uses_any(term, set(range(inner))):
        yield _lifted(term, -inner)
    if term[0] in ("pi", "lam"):
        yield from _parts(term[3], inner)
        yield from _parts(term[4], inner + 1)
    elif term[0] == "app":
        yield from _parts(term[1], inner)
        yield from _parts(term[2], inner)
