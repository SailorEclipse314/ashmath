"""Turns formulas into clauses for the automatic prover, and keeps how each of them follows."""

from ..logic.first_order import _new_name, _put
from .kernel import _has_name, basic, derive, same_form
from .shortcuts import assume, backwards, both_ways, clash, implied, not_and, not_both_ways, not_implied, not_or, not_twice

# ---------------------------------------------------------------------------
# A clause is "a or b or c or ..." for all x, y, ..., where each part is a
# relation or equality or the opposite of one. Every formula can be written as
# clauses: "and" splits it in two, and for "there exists y" a new name is made.
# If the y can depend on x, that name is a new function f(x). All that is known
# about it is
#     (exists y: A(x, y)) -> A(x, f(x))
# which is assumed at first. The rule "call it a function" takes the assumption
# away at the end, because the new name is in nothing else by then.
#
# While a formula is taken apart, its parts are kept with a sequent that says:
# if all of them are false, that is impossible. That sequent is only made once
# the clause is used in a proof.
# ---------------------------------------------------------------------------


class TooMany(Exception):
    """A formula has more clauses than can be used."""


def opposite(tree):
    return tree[1] if tree[0] == "not" else ("not", tree)


def _no(tree):
    """not a, from the opposite of a. These are only different if a starts with "not"."""
    return not_twice(assume(tree[1])) if tree[0] == "not" else assume(("not", tree))


class Open:
    """A clause that isn't done yet: "one of the parts holds", for all values of the names."""

    __slots__ = ("names", "parts", "make", "made", "source")

    def __init__(self, names, parts, make, source):
        self.names, self.parts, self.make, self.source, self.made = names, parts, make, source, None

    def proof(self):
        """A sequent for "false", with the opposites of the parts as assumptions."""
        if self.made is None:
            self.made, self.make = self.make(), None
        return self.made


class Clauses:
    """The clauses of some facts, which are sequents. taken has the names that can't be used for something new."""

    def __init__(self, taken, most=1500):
        self.taken, self.most = taken, most
        self.done, self.chosen = [], {}               # chosen is {what exists: (name, count, assumption, tree of the lemma)}

    def new_name(self, x):
        name = _new_name(x, self.taken)
        self.taken.add(name)
        return name

    def add(self, fact, source):
        """Take a sequent apart. The source is kept with each of its clauses."""
        tree = basic(fact.says)

        def make():
            p = fact if fact.says == tree else derive("same meaning", fact, data=(tree,))
            return clash(p, assume(opposite(tree)))
        todo = [Open((), (tree,), make, source)]
        while todo:
            clause = todo.pop()
            k = next((k for k, part in enumerate(clause.parts) if not _is_simple(part)), None)
            if k is None:
                self.done.append(clause)
                if len(self.done) > self.most:
                    raise TooMany
            else:
                todo += reversed(self.split(clause, k))

    def split(self, clause, k):
        """The clauses without a joined formula in place k."""
        whole = clause.parts[k]
        names = clause.names

        def with_parts(new, why, more=()):
            """The clause with other parts there. why makes the opposite of the old part from those of the new ones."""
            parts = tuple(dict.fromkeys(clause.parts[:k] + tuple(new) + clause.parts[k + 1:]))
            return Open(names + more, parts, lambda: derive("already proven", why(), clause.proof()), clause.source)

        no, tree = whole[0] == "not", whole[1] if whole[0] == "not" else whole
        op, parts = tree[0], tree[1:]
        if op in ("true", "false"):
            if (op == "true") != no:
                return []                             # always true, so it says nothing
            return [with_parts((), (lambda: derive("true")) if no else
                               lambda: derive("impossible", assume(tree), data=(tree,)))]
        if op == "not":                               # not not a
            return [with_parts(parts, lambda: _no(parts[0]))]
        if op in ("forall", "exists"):
            _, x, _, body = tree
            if (op == "forall") != no:                # for all x: a new variable
                y = self.new_name(x)
                this = _put(body, {x: ("name", y)})
                if no:
                    return [with_parts([("not", this)], lambda: derive("there is one", assume(this), data=(("name", y), tree)),
                                       (y,))]
                return [with_parts([this], lambda: derive("impossible", clash(derive(
                    "for this one", assume(tree), data=(("name", y),)), _no(this)), data=(tree,)), (y,))]
            form = same_form(tree)
            inputs = [name for name in names if _has_name(form, name)]
            term, choice = self.choose(tree, x, inputs)
            this = _put(body, {x: term})

            def instance():
                p = assume(choice)
                for name in inputs:
                    p = derive("for this one", p, data=(("name", name),))
                return p
            if no:                                    # not for all x: A(f) -> for all x: A(x)
                return [with_parts([("not", this)], lambda: derive("so", instance(), assume(this)))]
            return [with_parts([this], lambda: backwards(instance(), _no(this)))]
        nots = [("not", part) for part in parts]
        if op == "or":
            if no:
                return [with_parts([part], lambda j=j: derive("at least one", assume(parts[j]), data=(j, tree)))
                        for j, part in enumerate(nots)]
            return [with_parts(parts, lambda: not_or(tree, [_no(part) for part in parts]))]
        if op == "and":
            if no:
                return [with_parts(nots, lambda: derive("both", *map(assume, parts)))]
            return [with_parts([part], lambda j=j: not_and(tree, j, _no(parts[j]))) for j, part in enumerate(parts)]
        a, b = parts
        not_a, not_b = nots
        if op == "->":
            if no:
                return [with_parts([a], lambda: implied(tree, no=_no(a))), with_parts([not_b], lambda: implied(tree, yes=assume(b)))]
            return [with_parts([not_a, b], lambda: not_implied(tree, assume(a), _no(b)))]
        if no:
            return [with_parts([a, b], lambda: both_ways(tree, no=(_no(a), _no(b)))),
                    with_parts([not_a, not_b], lambda: both_ways(tree, yes=(assume(a), assume(b))))]
        return [with_parts([not_a, b], lambda: not_both_ways(tree, 0, assume(a), _no(b))),
                with_parts([a, not_b], lambda: not_both_ways(tree, 1, assume(b), _no(a)))]

    def choose(self, tree, x, inputs):
        """A new name for what makes "exists x: ..." true, or "forall x: ..." false, if there is something like that.
        Gives the term, and the assumption about it."""
        closed = tree
        for name in reversed(inputs):
            closed = ("forall", name, None, closed)
        form = same_form(closed), len(inputs)
        if form not in self.chosen:
            name = self.new_name(x)
            y = self.new_name(x)                      # so that it is none of the inputs
            here = _put(tree[3], {x: ("name", y)})
            lemma = ("exists", y, None, ("->", tree, here) if tree[0] == "exists" else ("->", here, tree))
            term = ("call", name, *(("name", i) for i in inputs)) if inputs else ("name", name)
            choice = _put(lemma[3], {y: term})
            for i in reversed(inputs):
                choice = ("forall", i, None, choice)
            self.chosen[form] = name, tuple(inputs), choice, lemma
        name, _, choice, _ = self.chosen[form]
        return ("call", name, *(("name", i) for i in inputs)) if inputs else ("name", name), choice

    def close(self, p):
        """The same sequent without the assumptions about new names."""
        for name, inputs, choice, lemma in reversed(self.chosen.values()):
            if same_form(choice) not in p.given:
                continue
            there = _some_is_best(lemma)
            for i in reversed(inputs):
                there = derive("for any", there, data=(i, ("forall", i, None, there.says)))
            if inputs:
                p = derive("call it a function", there, p, data=(name, len(inputs)))
            else:
                p = derive("call it", there, p, data=(name,))
        return p


def _is_simple(tree):
    return (tree[1] if tree[0] == "not" else tree)[0] in ("=", "rel")


def _some_is_best(lemma):
    """exists y: (exists x: A(x)) -> A(y), or exists y: A(y) -> (forall x: A(x)). There is always such a y."""
    _, y, _, body = lemma
    none = assume(("not", lemma))
    here = ("name", y)

    def found(p):
        """false, if this shows the body for y"""
        return derive("contradiction", none, derive("there is one", p, data=(here, lemma)))
    if body[1][0] == "exists" and same_form(_put(body[1][3], {body[1][1]: here})) == same_form(body[2]) :
        some, this = body[1:]
        no = derive("impossible", derive("call it", assume(some), found(implied(body, yes=assume(this))), data=(y,)), data=(some,))
        return derive("the opposite is impossible", found(implied(body, no=no)), data=(lemma,))
    this, every = body[1:]
    yes = derive("the opposite is impossible", found(implied(body, no=assume(("not", this)))), data=(this,))
    every = derive("for any", yes, data=(y, every))
    return derive("the opposite is impossible", found(implied(body, yes=every)), data=(lemma,))
