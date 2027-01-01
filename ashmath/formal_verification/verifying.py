"""Proves that programs are right: finds what has to be shown (Hoare logic), and shows it in the theory of whole numbers."""

from itertools import islice, product
from time import monotonic

from ..core.randomness import Random
from ..logic.first_order import _free, _put, _put_in_term, FirstOrderFormula
from ..proof_system.script import ProofError
from ..proof_system.theories import Theory
from .guessing import guesses
from .programs import both, Broken, BUILT_IN, is_true, Runner, shown, TooLong, _calls, _changed, _every, _replaced, _with_terms

__all__ = ["Verification"]

# ---------------------------------------------------------------------------
# A program is followed from the top with names in place of numbers. What is known
# about them are formulas, and each way through an "if" is followed by itself.
# A loop is cut into pieces, because nobody knows how often it goes around:
#
#   1. Its invariants must hold when it starts.
#   2. After that, all that changes in it gets a new name, and only the invariants
#      are known about those. If they hold and it goes around once, they must
#      hold again.
#   3. What comes after it can only use the invariants, and that it stopped.
#
# Each thing that has to be shown is a formula "what is known -> what should hold".
# A Theory proves it, so there is a proof for each one, made with the rules of logic.
# ---------------------------------------------------------------------------

_MOST_WAYS = 1000
_LISTS = {"read what was written": "forall a, i, v: item(changed(a, i, v), i) = v",
          "read something else": "forall a, i, j, v: i != j -> item(changed(a, i, v), j) = item(a, j)",
          "same length": "forall a, i, v: len(changed(a, i, v)) = len(a)", "length": "forall a: 0 <= len(a)"}


class _Check:
    """Something to show: known are formulas, and claim is what follows from them if the program is right."""

    def __init__(self, function, line, what, known, claim, source=None):
        self.function, self.line, self.what, self.known, self.claim, self.source = function, line, what, known, claim, source

    def tree(self):
        tree = ("->", both(self.known), self.claim) if self.known else self.claim
        return tree


class _State:
    """What each name stands for, and what is known, on one way through a function."""

    def __init__(self, values, known):
        self.values, self.known = values, known

    def copy(self):
        return _State(dict(self.values), list(self.known))


class _Walker:
    """Collects what has to be shown for a function."""

    def __init__(self, program, f, guessed, measures):
        self.functions, self.f, self.guessed, self.measures = program._functions, f, guessed, measures
        self.checks, self.names, self.ways = [], set(), 0
        self.ends = True                              # is it clear for each call that it ends, if the checks hold?

    def new_name(self, x):
        name, k = x, 1
        while name in self.names:
            name, k = f"{x}{k}", k + 1
        self.names.add(name)
        return "name", name

    def put(self, tree, state, **more):
        """A formula or term of the program with the values that its names have now."""
        values = {**state.values, **more}

        def old(t):
            if t is None or t[0] == "name":
                return t
            if t[1] == "old":
                return "name", "old " + t[2][1]
            return ("call", t[1], *map(old, t[2:]))
        if tree[0] in ("name", "call"):
            return _put_in_term(old(tree), values)
        return _put(_with_terms(tree, old), values)

    def check(self, line, what, state, claim, source=None):
        for part in claim[1:] if claim[0] == "and" else [claim]:
            self.checks.append(_Check(self.f.name, line, what, list(state.known), part, source))

    # ----- expressions -----

    def term(self, t, state, line):
        """The value of a term of the program. Checks that it has one."""
        if t[0] == "name":
            if t[1].isdigit():
                return t
            if t[1] not in state.values:
                raise ValueError(f"line {line}: {t[1]} may have no value here")
            return state.values[t[1]]
        parts = [self.term(part, state, line) for part in t[2:]]
        name = t[1]
        if name in self.functions:
            return self.call(name, parts, state, line)
        new = ("call", name, *parts)
        if name == "item":
            self.check(line, f"{shown(t)} is there", state, both([("rel", "<=", _ZERO, parts[1]), ("rel", "<", parts[1], ("call", "len", parts[0]))]))
        elif name in ("div", "mod"):
            if parts[1] == _ZERO or not (parts[1][0] == "name" and parts[1][1].isdigit()):
                self.check(line, f"{shown(t)} doesn't divide by 0", state, ("not", ("=", parts[1], _ZERO)))
        return new

    def call(self, name, parts, state, line):
        """The value of a call, where all that is known is what the function promises."""
        g = self.functions[name]
        there = _State({**dict(zip(g.inputs, parts)), **{"old " + x: v for x, v in zip(g.inputs, parts)}}, [])
        for _, tree in g.needs:
            self.check(line, f"what {name} needs, {shown(tree)}", state, self.put(tree, there))
        result = self.new_name(f"{name}_result")
        changed = _changed(g.body)
        for number, tree in g.promises:
            inner = self.put(("true",) if tree is None else tree, there, result=result)
            used = {x for x in _names_outside_old(tree) if x != "result"}
            if used & changed:
                raise ValueError(f"line {number}: {min(used & changed)} changes in {name}, so what it promises should be about old({min(used & changed)}), "
                                 "because others can't see its own names")
            if used - set(g.inputs):
                raise ValueError(f"line {number}: others can't see {min(used - set(g.inputs))}, so {name} can only promise something about "
                                 "its result and inputs")
            state.known.append(inner)
        if list(self.functions).index(name) >= list(self.functions).index(self.f.name):
            self.smaller_inputs(g, there, state, line)
        return result

    def smaller_inputs(self, g, there, state, line):
        """A function that calls itself must get something smaller each time."""
        mine = self.measures.get(self.f.name)
        if g is not self.f or mine is None:
            self.ends = False
            return
        start = _State({x: ("name", x) for x in self.f.inputs}, [])
        before, now = self.put(mine, start), self.put(mine, there)
        self.check(line, f"{shown(mine)} gets smaller", state, both([("rel", "<=", _ZERO, now), ("rel", "<", now, before)]), ("end", self.f.name))

    def condition(self, tree, state, line):
        """A condition of the program. Like Python it stops at the first part that settles it, so later parts can rely on that."""
        op = tree[0]
        if op in ("true", "false"):
            return tree
        if op == "not":
            return "not", self.condition(tree[1], state, line)
        if op in ("and", "or"):
            count, parts, more = len(state.known), [], []
            for part in tree[1:]:
                before = [p if op == "and" else ("not", p) for p in parts]
                state.known[count:] = more + before
                place = len(state.known)
                parts.append(self.condition(part, state, line))
                # What a call in a later part promises is only known if Python gets there.
                more += [("->", both(before), p) if before else p for p in state.known[place:]]
            state.known[count:] = more
            return (op, *parts)
        if op == "=":
            return (op, *(self.term(t, state, line) for t in tree[1:]))
        return ("rel", tree[1], *(self.term(t, state, line) for t in tree[2:]))

    # ----- statements -----

    def run(self):
        f = self.f
        self.names = {x for x in _changed(f.body)} | set(f.inputs) | {"result"}
        state = _State({x: ("name", x) for x in f.inputs}, [])
        for x in f.inputs:
            state.values["old " + x] = ("name", x)
        for _, tree in f.needs:
            state.known.append(self.put(tree, state))
        for last in self.block(f.body, [state], []):
            self.at_end(last, None, f.line)
        return self.checks

    def at_end(self, state, result, line):
        more = {} if result is None else {"result": result}
        for number, tree in self.f.promises:
            unknown = {x for x in _names_outside_old(tree)} - set(state.values) - set(more)
            if unknown:
                raise ValueError(f"line {number}: {min(unknown)} may have no value at the end")
            self.check(number, f"{shown(tree)} at the end", state, self.put(tree, state, **more))

    def block(self, body, states, breaks):
        """All ways to get to the end of some statements."""
        for s in body:
            kind, line, new = s[0], s[1], []
            for state in states:
                self.ways += 1
                if self.ways > _MOST_WAYS:
                    raise ValueError(f"there are too many ways through {self.f.name}. Make it smaller, or use more functions")
                if kind == "set":
                    self.set(s, state)
                    new.append(state)
                elif kind == "if":
                    test = self.condition(s[2], state, line)
                    other = state.copy()
                    state.known.append(test)
                    other.known.append(_opposite(test))
                    new += self.block(s[3], [state], breaks) + self.block(s[4], [other], breaks)
                elif kind == "while":
                    new += self.loop(s, state)
                elif kind == "return":
                    result = None if s[2] is None else self.term(s[2], state, line)
                    self.at_end(state, result, line)
                elif kind == "assert":
                    claim = self.put(s[2], state)
                    self.check(line, shown(s[2]), state, claim)
                    state.known.append(claim)
                    new.append(state)
                else:
                    breaks.append(state)
            states = new
        return states

    def set(self, s, state):
        line = s[1]
        values = [self.term(t, state, line) for t in s[3]]
        places = [None if index is None else self.term(index, state, line) for _, index in s[2]]
        for (name, index), place, value in zip(s[2], places, values):
            if index is not None:
                if name not in state.values:
                    raise ValueError(f"line {line}: {name} may have no value here")
                a = state.values[name]
                self.check(line, f"{name}[{shown(index)}] is there", state,
                           both([("rel", "<=", _ZERO, place), ("rel", "<", place, ("call", "len", a))]))
                value = "call", "changed", a, place, value
            if _size(value) > 12 and name not in self.f.lists:
                new = self.new_name(name)             # a short name for it, which keeps the formulas small
                state.known.append(("=", new, value))
                value = new
            state.values[name] = value

    def loop(self, s, state):
        _, line, test, body, loop = s
        found = [*loop.invariants, *((line, tree) for tree in self.guessed.get(line, ()))]
        for number, tree in found:
            unknown = _names_outside_old(tree) - set(state.values)
            if unknown:
                raise ValueError(f"line {number}: {min(unknown)} may have no value when the loop starts")
            self.check(number, f"the invariant {shown(tree)} at the start", state, self.put(tree, state), ("invariant", line, tree))
        changed, whole = _changed(body), _replaced(body)
        for name in sorted(changed):
            if name in state.values:
                before, new = state.values[name], self.new_name(name)
                state.values[name] = new
                if name in self.f.lists and name not in whole:
                    state.known.append(("=", ("call", "len", new), ("call", "len", before)))
        for _, tree in found:
            state.known.append(self.put(tree, state))
        now = self.condition(test, state, line)
        after = state.copy()
        after.known.append(_opposite(now))
        state.known.append(now)
        smaller = loop.smaller or self.measures.get(line)
        if smaller is None:
            self.ends = False
        else:
            before = self.put(smaller, state)
            self.check(line, f"{shown(smaller)} is at least 0 in the loop", state, ("rel", "<=", _ZERO, before), ("end", line))
        breaks = []
        for last in self.block(body, [state], breaks):
            for number, tree in found:
                self.check(number, f"the invariant {shown(tree)} after going around", last, self.put(tree, last), ("invariant", line, tree))
            if smaller is not None:
                self.check(line, f"{shown(smaller)} gets smaller", last, ("rel", "<", self.put(smaller, last), before), ("end", line))
        here = set(after.values)
        for other in breaks:
            other.values = {x: v for x, v in other.values.items() if x in here}
        return [after, *breaks]


_ZERO = ("name", "0")


def _size(t):
    return 1 if t[0] == "name" else 1 + sum(map(_size, t[2:]))


def _opposite(tree):
    return tree[1] if tree[0] == "not" else ("not", tree)


def _names_outside_old(tree):
    """The free names in a formula or term, but not those in old(x)."""
    def gone(t):
        if t is None or t[0] == "name":
            return t
        return _ZERO if t[1] == "old" else ("call", t[1], *map(gone, t[2:]))
    if tree[0] in ("name", "call"):
        tree = "=", tree, tree
    return _free(_with_terms(tree, gone))


# ---------------------------------------------------------------------------
# Proofs
# ---------------------------------------------------------------------------

def _theory(program):
    """The theory for a program, with what its built-in functions mean."""
    T = (program.theory or Theory.integers()).extend("Programs")
    used = {"item"} if any(f.lists for f in program._functions.values()) else set()
    for f in program._functions.values():
        trees = [*(tree for _, tree in f.needs + f.promises), *_every(f.body), *(s[4].smaller for s in f.loops() if s[4].smaller)]
        used |= {call[1] for tree in trees for call in _calls(tree)}
    axioms = {}
    if used & {"item", "len", "sum"}:
        axioms.update(_LISTS)
    for name in BUILT_IN:
        if name in used:
            axioms.update(BUILT_IN[name][2])
    there = {t._tree for t in T._entries.values()}
    return T.extend(f"Programs about {program.name}", {name: text for name, text in axioms.items()
                                                       if name not in T and FirstOrderFormula(text)._tree not in there})


class _Prover:
    """Proves formulas in a theory, and remembers them."""

    def __init__(self, theory):
        self.theory, self.known = theory, {}
        names = [t.name for t in theory._entries.values() if t.kind != "schema"]
        self.reasons = "by arithmetic, " + ", ".join(names)

    def theorem(self, check):
        """A Theorem for a _Check, or None."""
        tree = _renamed(check.tree(), self.theory)
        for x in sorted(_free(tree) - self.theory._constants, reverse=True):
            tree = ("forall", x, None, tree)
        if tree not in self.known:
            try:
                self.known[tree] = self.theory._proven(None, tree, self.reasons)
            except (ProofError, RecursionError):
                self.known[tree] = None
        return self.known[tree]


def _renamed(tree, theory):
    """With other names where the program uses one that means something in the theory."""
    names, new = _free(tree), {}
    for x in sorted(names & theory._constants):
        other = x + "_"
        while other in names or other in theory._constants:
            other += "_"
        names.add(other)
        new[x] = "name", other
    return _put(tree, new)


# ---------------------------------------------------------------------------
# Examples where a program is wrong
# ---------------------------------------------------------------------------

def inputs_for(f, most):
    """Small inputs for a function that fit what it needs, those with small numbers first."""
    numbers = [0, 1, 2, 3, -1, 5, 4, -2, 7, 10, 6, 12]
    lists = [(), (0,), (1,), (1, 2), (2, 1), (1, 1), (0, 3, 1), (3, 2, 1), (1, 2, 3), (-1, 2, -2, 1), (2, 2, 1, 3), (1, 2, 4, 7, 9)]
    choices = [lists if x in f.lists else numbers for x in f.inputs]
    found = 0
    # The sum of the places grows, so that no input gets all its values before another one has any.
    for total in range(sum(len(c) - 1 for c in choices) + 1):
        for places in product(*(range(len(c)) for c in choices)) if len(choices) < 4 else _random(choices, total):
            if len(choices) < 4 and sum(places) != total:
                continue
            values = [c[k] for c, k in zip(choices, places)]
            given = dict(zip(f.inputs, values))
            if all(is_true(tree, given) is not False for _, tree in f.needs):
                yield values
                found += 1
                if found >= most:
                    return


def _random(choices, total):
    rng = Random(total)
    return [[min(rng.randrange(len(c)), rng.randrange(len(c))) for c in choices] for _ in range(60)]


def _broken(program, f, tries=400):
    """({input: value}, the line, what is wrong) for inputs where the program does something wrong, or None."""
    for values in inputs_for(f, tries):
        try:
            Runner(program._functions, True, most=3000).call(f.name, values)
        except Broken as error:
            return dict(zip(f.inputs, [list(v) if isinstance(v, tuple) else v for v in values])), error.line, error.what
        except (TooLong, RecursionError):
            continue
    return None


# ---------------------------------------------------------------------------

class Verification:
    """What `Program.verify` found out. In an ``if`` it counts as True if the program is right.

    See Also
    --------
    Program : The programs.
    Theorem : Each part of the proof is one.

    Notes
    -----
    There are three cases: ``is_right`` is True if everything is proven, False if there is an example where the program does something wrong,
    and None if neither was found. Then the program can still be right. Look at ``open`` for what is missing, and help with an invariant.

    Examples
    --------
    >>> v = Program('''
    ... def double(n):
    ...     requires n >= 0
    ...     ensures result = 2*n
    ...     found = 0
    ...     for k in range(n):
    ...         found += 2
    ...     return found
    ... ''').verify()
    >>> v.is_right, v.always_ends
    (True, True)
    >>> v.invariants
    {6: ['found = 2*k']}
    >>> v.theorems[-1].check()
    True
    """

    __slots__ = {"program": "The Program.", "is_right": "True, False, or None if that isn't known.",
                 "always_ends": "Is it proven that it always comes to an end? False only says that it isn't proven.",
                 "invariants": "What ashmath found for each loop besides what was written, as {line: [text]}.",
                 "decreases": "What ashmath found that gets smaller, as {line of a loop or name of a function: text}.",
                 "theorems": "A Theorem for each thing that had to be shown and was proven.",
                 "open": "What couldn't be shown, as a list of text.",
                 "counterexample": "Inputs for which a function does something wrong, as {name: value}, or None.",
                 "reason": "What is wrong for these inputs."}

    def __init__(self, program, **found):
        self.program = program
        for name, value in found.items():
            setattr(self, name, value)

    def __bool__(self):
        return self.is_right is True

    def __repr__(self):
        what = {True: "right", False: "wrong", None: "not known"}[self.is_right]
        return f"<verification of {self.program.name}: {what}>"

    def __str__(self):
        name = ", ".join(self.program.functions)
        several = len(self.program.functions) > 1
        if self.is_right is False:
            values = ", ".join(f"{x} = {v}" for x, v in self.counterexample.items())
            return f"{name} {'are' if several else 'is'} wrong: {self.reason}" + (f", for {values}" if values else "")
        if self.is_right:
            lines = [f"{name} {'are' if several else 'is'} right" + (f", and always {'end' if several else 'ends'}" if self.always_ends else
                                                                     f" if {'they end' if several else 'it ends'}, which isn't proven")]
        else:
            lines = [f"couldn't prove that {name} {'are' if several else 'is'} right. Still open:"] + [f"    {text}" for text in self.open]
        for line in sorted({*self.invariants, *(k for k in self.decreases if isinstance(k, int))}):
            lines.append(f"Found for the loop in line {line}:")
            lines += [f"    invariant {text}" for text in self.invariants.get(line, ())]
            if line in self.decreases:
                lines.append(f"    decreases {self.decreases[line]}")
        lines += [f"Found for {name}: decreases {text}" for name, text in self.decreases.items() if isinstance(name, str)]
        return "\n".join(lines)


def verify(program, find, seconds):
    end = monotonic() + seconds
    functions = program._functions
    for f in functions.values():
        wrong = _broken(program, f)
        if wrong is not None:
            given, line, what = wrong
            return Verification(program, is_right=False, always_ends=False, invariants={}, decreases={}, theorems=[], open=[],
                                counterexample=given, reason=f"line {line}: {what}")
    prover = _Prover(_theory(program))
    theorems, still_open, invariants, decreases, ends = [], [], {}, {}, True
    for f in functions.values():
        guessed, measures = guesses(program, f, inputs_for) if find else ({}, {})
        if find:
            guessed = _kept(program, f, guessed, prover, end)
        measure = _measures(program, f, guessed, measures, prover, end) if find else {}
        if find:
            guessed = _needed(program, f, guessed, measure, prover, monotonic() + min(seconds / 4, max(0, end - monotonic())))
        if f.smaller is not None:
            measure[f.name] = f.smaller
        walker = _Walker(program, f, guessed, measure)
        mine = True
        for check in walker.run():
            t = prover.theorem(check)
            if t is not None:
                theorems.append(t)
            elif check.source and check.source[0] == "end":
                mine = False
                if f.smaller is not None or any(s[4].smaller for s in f.loops() if s[1] == check.source[1]):
                    still_open.append(f"line {check.line}: {check.what}")
            else:
                text = f"line {check.line}: {check.what}"
                if text not in still_open:
                    still_open.append(text)
        ends = ends and mine and walker.ends
        invariants.update({line: [shown(tree) for tree in trees] for line, trees in guessed.items() if trees})
        decreases.update({k: shown(t) for k, t in measure.items() if t is not f.smaller})
    return Verification(program, is_right=None if still_open else True, always_ends=ends, invariants=invariants, decreases=decreases, theorems=theorems,
                        open=still_open, counterexample=None, reason=None)


def _kept(program, f, guessed, prover, end):
    """Throw out guesses until all that are left hold at the start of their loop and again after each time around (Houdini)."""
    guessed = {line: list(trees) for line, trees in guessed.items()}
    while any(guessed.values()) and monotonic() < end:
        gone = set()
        for check in _Walker(program, f, guessed, {}).run():
            if check.source is None or check.source[0] != "invariant" or check.source[2] not in guessed.get(check.source[1], ()) or \
                    check.source[1:] in gone:
                continue
            if monotonic() > end or prover.theorem(check) is None:
                gone.add(check.source[1:])
        if not gone:
            return guessed
        guessed = {line: [tree for tree in trees if (line, tree) not in gone] for line, trees in guessed.items()}
    return guessed if monotonic() < end else {}


def _needed(program, f, guessed, measure, prover, end):
    """Leave out the guesses that the proof doesn't need, as long as there is time."""
    def missing(guessed):
        return sum(prover.theorem(check) is None for check in _Walker(program, f, guessed, measure).run())
    least = missing(guessed)
    for line, trees in list(guessed.items()):
        for tree in sorted(trees, key=lambda tree: -len(shown(tree))):
            fewer = {**guessed, line: [other for other in guessed[line] if other is not tree]}
            if monotonic() < end and missing(fewer) <= least:
                guessed = fewer
    return guessed


def _measures(program, f, guessed, measures, prover, end):
    """What gets smaller in each loop, and for a function that calls itself."""
    found = {}
    for where, options in measures.items():
        for t in islice(options, 6):
            if monotonic() > end:
                break
            checks = [c for c in _Walker(program, f, guessed, {**found, where: t}).run() if c.source == ("end", where)]
            if all(prover.theorem(c) is not None for c in checks):
                found[where] = t
                break
    return found
