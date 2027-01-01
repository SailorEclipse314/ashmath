"""Looks for proofs in higher-order logic."""

from heapq import heappop, heappush
from itertools import count

from ..type_theory.system_f import _Name
from .checker import _not, _shape, about, cases
from .terms import _constants, _equal, _put, _simple, _split, _type_of, FALSE, TRUE
from .unification import _function, _Meta, _New, _open_metas, _Solver, _types

__all__ = []

# ---------------------------------------------------------------------------
# It takes the statements apart until two of them contradict each other (a tableau). What is said about everything is used for something that isn't
# known yet, a meta, and unification.py finds out what it must be when two statements should fit. This can also find sets and functions. If
# the metas get values that don't work out somewhere else, it goes back and tries others. How often something may be used goes up step by step.
#
# What comes out is a proof for checker.py, which doesn't trust anything here.
# ---------------------------------------------------------------------------

_EQUATIONS = 150                                           # how many statements to look at when equations are used
_GUESSES = 5                                               # how deep unification goes


class _Stop(Exception):
    """Enough work was done."""


class _State:
    """A place in the tableau. These are never changed, so going back is easy."""

    __slots__ = ("todo", "wide", "facts", "simple", "general", "made")

    def __init__(self, todo, wide=(), facts=(), simple=(), general=(), made=0):
        self.todo = todo                                   # what wasn't looked at yet
        self.wide = wide                                   # what has several cases
        self.facts = facts                                 # all that is known
        self.simple = simple                               # what can't be taken apart
        self.general = general                             # (how often it was used, number, what is about everything)
        self.made = made                                   # how many new names there are

    def but(self, **new):
        values = {name: new.get(name, getattr(self, name)) for name in self.__slots__}
        return _State(**values)


class _Search:

    def __init__(self, effort):
        self.solver, self.left, self.cut, self.numbers, self.tried = _Solver(), effort, False, count(), {}

    def find(self, known):
        """A proof that these statements can't all be true. None if there is none of this kind, and _Stop if it took too much work."""
        for limit in range(0, 40):
            self.cut = self.solver.stopped = False
            start = _State(tuple(reversed(known)))
            for proof in self.prove(start, limit):
                return self.settled(proof)
            if not self.cut and not self.solver.stopped:
                return None
        raise _Stop

    def work(self, much=1):
        self.left -= much
        if self.left < 0:
            raise _Stop

    def prove(self, state, limit):
        """A generator: it gives a proof each time, and while it waits the metas have the values that this proof needs."""
        self.work()
        if state.todo:
            yield from self.take(state, limit)
            return
        wide = [_simple(a) for a in state.wide]
        if wide:
            # First those with a case that ends at once, then those without anything unknown.
            k = min(range(len(wide)), key=lambda k: self.cost(wide[k], state))
            yield from self.split(wide[k], state.but(wide=tuple(wide[:k] + wide[k + 1:])), limit)
            return
        proof = self.by_equations(state)
        if proof is not None:
            yield proof
            return
        if limit <= 0:
            self.cut = self.cut or bool(state.general)
            return
        general = sorted(state.general, key=lambda g: g[:2])
        for k, (uses, number, a) in enumerate(general):
            a = _simple(a)
            _, type, says = about(a)
            x = ("meta", _Meta(type, state.made))
            rest = general[:k] + general[k + 1:] + [(uses + 1, number, a)]
            later = state.but(todo=(says(x),), general=tuple(rest))
            for proof in self.prove(later, limit - 1):
                yield ("use", a, x, proof)
            return                                         # the others get their turn when this one was used

    def cost(self, a, state):
        facts = set(state.facts)
        found = cases(a)
        quick = sum(any(_not(b) in facts or b[0] == "app" and b[1] == ("const", "not", ("o", "o")) and b[2] in facts for b in more)
                    for more in found)
        return -quick, len(_open_metas(a)), len(found)

    def split(self, a, state, limit):
        found = cases(a)
        # The case with what follows comes first in "A -> B", because it says more about what is unknown.
        order = sorted(range(len(found)), key=lambda k: (-k if _shape(a)[0] == "->" else k))

        def rest(k, proofs):
            if k == len(order):
                yield ("open", a, tuple(proofs[i] for i in range(len(order))))
                return
            i = order[k]
            for proof in self.prove(state.but(todo=tuple(_simple(b) for b in reversed(found[i]))), limit):
                proofs[i] = proof
                yield from rest(k + 1, proofs)
        yield from rest(0, {})

    def take(self, state, limit):
        """Look at the last statement that wasn't looked at yet."""
        a = _simple(state.todo[-1])
        state = state.but(todo=state.todo[:-1])
        if a in state.facts or a == TRUE or a == _not(FALSE):
            yield from self.prove(state, limit)
            return
        if a == FALSE or a == _not(TRUE):
            yield ("false",)
            return
        b = _not(a)
        if b in state.facts:
            yield ("close", a)
            return
        if a[0] == "app" and a[1] == ("const", "not", ("o", "o")) and a[2] in state.facts:
            yield ("close", a[2])
            return
        sign, inputs, turned, head = _shape(a)
        if turned and sign == "=" and len(inputs) == 2 and inputs[0] == inputs[1]:
            yield ("same", inputs[0])
            return
        if turned and sign == "=" and head[2][0] == "o" and any(_split(x)[0][0] == "meta" for x in inputs):
            for _ in self.solver.solve([tuple(inputs)], _GUESSES):
                self.work()
                yield ("same", inputs[0])
        found, says = cases(a), about(a)
        if found or says:                                  # something unknown can be this statement
            for other in map(_simple, state.simple):
                if _shape(other)[3][0] == "meta":
                    yield from self.contradict(a, other)
        if found and len(found) == 1:
            later = state.but(todo=state.todo + tuple(reversed(found[0])), facts=state.facts + (a,))
            for proof in self.prove(later, limit):
                yield ("open", a, (proof,))
            return
        if says or found:
            # Does it contradict something as a whole?
            if says:
                for other in state.facts:
                    other = _simple(other)
                    if _shape(other)[:1] == (sign,) and _shape(other)[2] != turned and (_open_metas(a) or _open_metas(other)):
                        yield from self.contradict(a, other)
            later = state.but(facts=state.facts + (a,))
            if found:
                yield from self.prove(later.but(wide=state.wide + (a,)), limit)
            elif says[0] == "all":
                yield from self.prove(later.but(general=state.general + ((0, next(self.numbers), a),)), limit)
            else:
                name = self.new_name(a, state.made + 1)
                x = ("const", name, says[1])
                for proof in self.prove(later.but(todo=state.todo + (says[2](x),), made=state.made + 1), limit):
                    yield ("new", a, x, proof)
            return
        yield from self.simplest(a, state, limit)

    def simplest(self, a, state, limit):
        """A statement that can't be taken apart."""
        sign, inputs, turned, head = _shape(a)
        alone = not _open_metas(a)
        if turned and sign == "=" and not alone:
            for _ in self.solver.solve([tuple(inputs)], _GUESSES):
                self.work()
                yield ("same", inputs[0])
        again = []
        for other in state.simple:
            new = _simple(other)
            if new != other and (cases(new) or about(new)):
                again.append(new)                          # something in front of it is known now
                continue
            if alone and not _open_metas(new):
                continue                                   # they would have been the same
            yield from self.contradict(a, new)
        if head[0] == "meta":
            for other in map(_simple, state.facts):
                if cases(other) or about(other):
                    yield from self.contradict(a, other)
        later = state.but(simple=tuple(b for b in state.simple if _simple(b) not in again) + (a,), facts=state.facts + (a,),
                          todo=state.todo + tuple(again))
        yield from self.prove(later, limit)

    def contradict(self, a, b):
        """Values for what is unknown so that one says "not" the other."""
        free = [_shape(c)[3][0] == "meta" for c in (a, b)]
        turned = [_shape(c)[2] for c in (a, b)]
        inner = [c[2] if t else c for c, t in zip((a, b), turned)]
        x, y = inner if free[0] else inner[::-1]           # the unknown one first
        if turned[0] != turned[1]:
            pair = x, y
        elif free[0] or free[1]:                           # the unknown one can be "not" the other
            pair = x, _not(y)
        else:
            return
        for _ in self.solver.solve([pair], _GUESSES):
            self.work()
            if turned[0] != turned[1]:
                yield ("close", y)
            elif turned[0]:                                # not X is not not Y, which gives Y
                yield ("open", ("app", ("const", "not", ("o", "o")), x), (("close", y),))
            else:                                          # X is not Y, and Y is known
                yield ("close", y)

    def new_name(self, a, level):
        """A name for something new that hasn't been used, like the one that is bound."""
        sign, inputs, _, _ = _shape(a)
        hint = str(inputs[0][1]) if inputs and inputs[0][0] == "lam" else "x"
        return _New(f"{hint.rstrip('0123456789') or 'x'}_{next(self.numbers) + 1}", level)

    # ----- equations -----

    def by_equations(self, state):
        """A proof that replaces equal things by each other until two statements contradict. Only for statements without anything unknown."""
        rules = []
        for a in state.simple + tuple(g[2] for g in state.general):
            a = _simple(a)
            steps, metas, b = [], [], a
            while True:
                sign, inputs, turned, head = _shape(b)
                if sign == "=" and not turned and len(inputs) == 2 and head[2][0] != "o" and not isinstance(head[2][0], tuple):
                    if set(_open_metas(b)) <= set(metas):
                        rules.append((a, tuple(steps), tuple(metas), inputs[0], inputs[1]))
                    break
                found = about(b)
                if not found or found[0] != "all" or sign not in ("forall", "=") or len(metas) > 8:
                    break
                m = _Meta(found[1], 10**8)
                metas.append(m)
                steps.append(m)
                b = found[2](("meta", m))
        if not rules:
            return None
        simple = [a for a in map(_simple, state.simple) if not _open_metas(a)]
        known = set(simple)
        targets = [a for a in simple if _shape(a)[2]]
        key = frozenset(known), tuple(rule[0] for rule in rules)
        if key in self.tried:
            return self.tried[key]
        found = None
        for a in targets:
            found = found or self.replace_in(a, known, rules)
        self.tried[key] = found
        return found

    def replace_in(self, start, known, rules):
        """Replace things in one statement until it contradicts another one. The shortest statements come first."""
        seen, todo, number = {start: None}, [(_size(start), 0, start)], count(1)
        while todo:
            _, _, a = heappop(todo)
            for place, rule, turned, mark in self.places(a, rules):
                self.work(0.1)
                other = _simple(rule[3] if turned else rule[4])
                if _open_metas(other):                     # it says nothing about what would be there
                    continue
                new, filled = _simple(_put(place[3], other)), [_simple(("meta", m)) for m in rule[2]]
                self.solver.back_to(mark)
                if new in seen or _size(new) > 2*_size(start) + 20:
                    continue
                seen[new] = (a, rule, filled, place, turned)
                _, inputs, _, _ = _shape(new)
                b = new[2] if new[0] == "app" else None
                end = ("same", inputs[0]) if _shape(new)[0] == "=" and len(inputs) == 2 and inputs[0] == inputs[1] else \
                    ("close", b) if b in known else None
                if end:
                    return self.written(new, seen, end)
                if len(seen) > _EQUATIONS:
                    return None
                heappush(todo, (_size(new), next(number), new))
        return None

    def written(self, a, seen, proof):
        """The steps that led to a statement, and then the proof."""
        while seen[a]:
            a, (first, steps, metas, _, _), filled, place, turned = seen[a]
            values = dict(zip(metas, filled))
            uses, b = [], first
            for m in steps:
                uses.append((b, values[m]))
                b = about(b)[2](values[m])
            proof = ("replace", b, place, turned, proof)
            for b, x in reversed(uses):
                proof = ("use", b, x, proof)
        return proof

    def places(self, a, rules):
        """Each place in a statement where an equation fits. While this waits, the metas of the equation have their values."""
        def walk(t, around):
            """All parts that aren't inside of a λ, with a function that puts something else there."""
            yield t, around
            if t[0] == "app":
                yield from walk(t[1], lambda x: around(("app", x, t[2])))
                yield from walk(t[2], lambda x: around(("app", t[1], x)))
        parts = [(part, around) for part, around in walk(a, lambda x: x) if part[0] != "lam" and not isinstance(_kind(part), tuple)
                 and _kind(part) != "o"]
        for rule in rules:
            for turned in (False, True):
                side = rule[4] if turned else rule[3]
                type = _kind(side)
                for part, around in parts:
                    if _kind(part) != type:
                        continue
                    mark = len(self.solver.trail)
                    for _ in self.solver.solve([(side, part)], 2):
                        place = ("lam", _Name("x"), type, around(("bound", 0)))
                        yield place, rule, turned, mark
                        break
                    self.solver.back_to(mark)

    def settled(self, proof):
        """The proof with the values of all metas, and something simple for those that nobody needed."""
        def of(t):
            t = _simple(t)
            for m in _open_metas(t):
                types, end = _types(m.type)
                self.solver.bind(m, _function(types, FALSE if end == "o" else ("const", f"any_{end}", end)))
            return _simple(t)

        def walk(step):
            rule = step[0]
            if rule in ("close", "same"):
                return rule, of(step[1])
            if rule == "false":
                return step
            if rule == "open":
                return rule, of(step[1]), tuple(map(walk, step[2]))
            if rule == "replace":
                return rule, of(step[1]), step[2], step[3], walk(step[4])
            return rule, of(step[1]), of(step[2]), walk(step[3])
        return walk(proof)


def shorter(proof, given):
    """The same proof without steps that nothing comes from. given is as in check()."""
    def walk(step):
        """(the shorter proof, all statements that it needs)."""
        rule = step[0]
        if rule == "close":
            return step, {step[1], _not(step[1])}
        if rule == "false":
            return step, {FALSE, _not(TRUE)}
        if rule == "same":
            t = _simple(step[1])
            return step, {_not(_equal(t, t, _type_of(t)))}
        if rule in ("open", "cut"):
            adds = cases(step[1]) if rule == "open" else [[_not(step[1])], [step[1]]]
            parts, needs = [], {step[1]} if rule == "open" else set()
            for add, part in zip(adds, step[2]):
                part, needed = walk(part)
                if not needed.intersection(add):
                    return part, needed
                parts.append(part)
                needs |= needed.difference(add)
            return (rule, step[1], tuple(parts)), needs
        part, needed = walk(step[-1])
        if rule == "given":
            add, needs = given(step[1]), set()
        elif rule == "replace":
            sides = _split(step[1])[1]
            old, new = (_simple(_put(step[2][3], side)) for side in (sides[::-1] if step[3] else sides))
            add, needs = new, {step[1], old}
        else:
            add, needs = about(step[1])[2](step[2]), {step[1]}
        return (step[:-1] + (part,), needed - {add} | needs) if add in needed else (part, needed)
    return walk(proof)[0]


def _kind(t):
    """The type of a part in normal form."""
    head, inputs = _split(t)
    if head[0] == "bound":
        return None
    type = head[1].type if head[0] == "meta" else head[2]
    for _ in inputs:
        type = type[1]
    return type


def _size(t):
    return 1 if t[0] in ("bound", "const", "meta") else _size(t[3]) + 1 if t[0] == "lam" else _size(t[1]) + _size(t[2])


def find_proof(facts, denied, effort):
    """A proof that the facts can't all be true together with the opposite of the goal, or None. denied has this opposite, or nothing."""
    facts, denied = [_simple(a) for a in facts], [_simple(a) for a in denied]
    # Too many facts are in the way, so after a short look with all of them, try only one or two.
    tries = [(facts, effort // 4)]
    if len(facts) > 2:
        few = [(a,) for a in reversed(facts)] + [(facts[i], facts[j]) for j in reversed(range(len(facts))) for i in reversed(range(j))]
        tries += [(some, effort // 40) for some in few[:60]] + [(some, effort // 10) for some in few[:30]]
    for some, much in tries + [(facts, effort)]:
        try:
            found = _Search(much).find([*some, *denied])
        except (_Stop, RecursionError):
            continue
        if found or len(some) == len(facts):
            return found
    return None
