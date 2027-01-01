"""Proves theorems without help: runs the search in several ways, and turns what it finds into steps of logic."""

from time import monotonic

from ..logic.first_order import _all_names, _write
from ..logic.reading import _joined
from .clauses import Clauses, opposite, TooMany
from .kernel import _has_name, basic, derive, FALSE, same_form
from .search import _assumed, _Fact, _State, find_proof
from .shortcuts import assume, neither, refute, twice
from .superposition import OutOfTime, Superposition, TRUE
from .terms import ByPath, ByWeight, places, variables

# ---------------------------------------------------------------------------
# To prove something, assume its opposite, write everything as clauses, and look
# for a contradiction. Different ways to search are good at different theorems,
# so five of them take turns, each time for longer.
#
# A clause in the search remembers which clauses it was made from, and with what
# in place of their variables. To make its sequent, assume that all of its parts
# are false and look at those clauses for just these terms: then only simple
# steps are left, which _State can do. So nothing about the search has to be
# trusted, and only the clauses that led to the contradiction need any of this.
# ---------------------------------------------------------------------------


class Found:
    """A proof: the sequent, what is needed to make it again without a search, and lines for people."""

    def __init__(self, sequent, record, lines):
        self.sequent, self.record, self.lines = sequent, record, lines


class _Problem:
    """Facts and the opposite of a goal, as clauses."""

    def __init__(self, facts, goal):
        self.goal, self.tree = goal, basic(goal)
        names = set().union(_all_names(self.tree), *(_all_names(basic(p.says)) for p in facts),
                            *(_all_names(basic(g)) for p in facts for g in p.given.values()))
        self.clauses = Clauses(names)
        if self.tree != FALSE:
            self.against = opposite(self.tree)
            self.clauses.add(assume(self.against), None)      # the source None is the goal
        for k, p in enumerate(facts):
            self.clauses.add(p, k)
        self.starts, self.numbers = [], []            # for each clause: its parts for the search, and {name: variable}
        for clause in self.clauses.done:
            numbers = {name: k for k, name in enumerate(clause.names)}
            self.starts.append(tuple(_read_part(part, numbers) for part in clause.parts))
            self.numbers.append(numbers)
        fixed = {part[0] for parts in self.starts for _, *sides in parts for t in sides for _, part in places(t)}
        letters = [x for x in ("x", "y", "z", "u", "v", "w")] + [f"x{k}" for k in range(1, 100)]
        self.letters = [x for x in letters if x not in fixed]

    # ----- the search -----

    def ways(self):
        """Searches of different kinds."""
        count, near, inverse = {}, set(), None        # near has the signs in the goal
        for clause, parts in zip(self.clauses.done, self.starts):
            for _, *sides in parts:
                for _, part in (pair for t in sides for pair in places(t)):
                    sign = part[0], len(part)
                    count[sign] = count.get(sign, 0) + 1
                    if clause.source is None:
                        near.add(sign)
                    if len(part) == 3 and part[0][0] != "?":
                        for a, b in (part[1:], part[:0:-1]):
                            if type(b) is int and type(a) is tuple and len(a) == 2 and a[1] == b:
                                inverse = a[0]        # as in inv(x)*x

        def ordered(key):
            order = {sign: k for k, sign in enumerate(sorted(count, key=key))}
            if inverse:
                order[inverse, 2] = len(order)
            order[TRUE[0], 1] = -1
            return order.get
        first = {sign: k for k, sign in enumerate(count)}
        often = ordered(lambda sign: (sign[1], -count[sign], sign[0]))
        defined = ordered(lambda sign: (sign[1] > 2, first[sign]))        # what is defined later is replaced by its meaning
        far = ordered(lambda sign: (sign not in near, sign[1], -count[sign], sign[0]))

        def by_size(parts):
            return sum(_weigh(s, None) + _weigh(t, None) for _, s, t in parts)

        def by_goal(parts):                           # signs that aren't in the goal make it longer
            return sum(_weigh(s, near) + _weigh(t, near) for _, s, t in parts)

        yield lambda: Superposition(ByWeight(often, inverse), by_size, True, 5)
        yield lambda: Superposition(ByPath(defined), by_goal, True, 5)
        yield lambda: Superposition(ByWeight(far), by_goal, False, 4)
        yield lambda: Superposition(ByWeight(often, inverse), by_size, True, 8, aim=3)
        yield lambda: Superposition(ByPath(far), by_size, False, 12)

    def begin(self, make):
        search = make()
        self.origin = getattr(self, "origin", {})
        for k, parts in enumerate(self.starts):
            self.origin[id(search), id(search.add(parts, self.clauses.done[k].source is None))] = k
        return search

    # ----- the proof -----

    def record(self, search, last):
        """What led to a clause, as [(number of a starting clause, None) or (parts, [(line, values)])]."""
        lines, numbers, todo = [], {}, [last]
        kept = {}
        while todo:
            clause = todo[-1]
            if id(clause) in numbers:
                todo.pop()
                continue
            if clause.why is None:
                numbers[id(clause)] = len(lines)
                lines.append((self.origin[id(search), id(clause)], None))
                todo.pop()
                continue
            if id(clause) not in kept:
                kept[id(clause)] = clause.parents()
            missing = [other for other, _ in kept[id(clause)] if id(other) not in numbers]
            if missing:
                todo += missing
                continue
            todo.pop()
            made_from = []
            for other, values in kept[id(clause)]:
                pair = numbers[id(other)], tuple(sorted(values.items()))
                if pair not in made_from:
                    made_from.append(pair)
            numbers[id(clause)] = len(lines)
            lines.append((clause.parts, tuple(made_from)))
        return lines

    def term(self, t):
        if type(t) is int:
            return "name", self.letters[t % len(self.letters)]        # a large one was in a part that isn't there anymore
        return ("name", t[0]) if len(t) == 1 else ("call", t[0], *map(self.term, t[1:]))

    def part(self, part):
        holds, s, t = part
        tree = ("rel", s[0][1:], *map(self.term, s[1:])) if t == TRUE else ("=", self.term(s), self.term(t))
        return tree if holds else ("not", tree)

    def rebuild(self, record):
        """The sequent for the goal, from a record."""
        made = []                                     # (sequent, which variables it is about)
        for first, second in record:
            if second is None:
                made.append(self.start(first))
                continue
            trees = [self.part(part) for part in first]
            p = self.small_step([self.about(*made[line], dict(values)) for line, values in second], trees)
            made.append(self.for_all(p, first, trees))
        return self.finish(made[-1][0])

    def for_all(self, p, parts, trees):
        """(sequent for the clause, which variables it is about)"""
        about = sorted({x for _, *sides in parts for t in sides for x in variables(t)})
        return self.closed(p, trees, about), about

    def start(self, k):
        """The same for clause k of those that the search starts with."""
        clause, parts = self.clauses.done[k], self.starts[k]
        p = clause.proof()
        for name, number in self.numbers[k].items():
            if any(_has_name(form, name) for form in p.given):
                p = self.renamed(p, clause, name, number)
        return self.for_all(p, parts, [self.part(part) for part in parts])

    def finish(self, p):
        """The sequent for the goal, from one for "false"."""
        p = self.clauses.close(p)
        if self.tree != FALSE:
            p = derive("impossible" if self.tree[0] == "not" else "the opposite is impossible", p,
                       data=(self.tree[1] if self.tree[0] == "not" else self.tree,))
        return p if p.says == self.goal else derive("same meaning", p, data=(self.goal,))

    def renamed(self, p, clause, name, k):
        """The sequent for "false" with another name for a variable."""
        parts = list(p.given.values())
        for tree in parts:                            # move what has the name to the right, make it "for all", and use that
            if _has_name(same_form(tree), name):
                p = derive("suppose", p, data=(tree,))
        p = derive("for any", p, data=(name, ("forall", name, None, p.says)))
        p = derive("for this one", p, data=(("name", self.letters[k]),))
        while basic(p.says)[0] == "->":
            p = derive("so", p, assume(basic(p.says)[1]))
        return p

    def about(self, p, names, values):
        for x in names:
            p = derive("for this one", p, data=(self.term(values.get(x, x)),))
        return p

    @staticmethod
    def small_step(facts, trees):
        """A sequent for "false" from some facts and the opposites of the trees."""
        state = _State()
        for p in facts:
            state.add(_Fact(p.says, 0, lambda p=p: p))
        for tree in trees:
            state.add(_assumed(opposite(tree)))
        if not state.settle(None):
            return state.close()
        p = find_proof(facts + [assume(opposite(tree)) for tree in trees], FALSE)
        if p is None:
            raise ValueError("this step doesn't follow")
        return p

    def closed(self, p, trees, about):
        """"a or b or ..." for all values of the variables, from a sequent for "false" with the opposites of a, b, ..."""
        if len(trees) == 1:
            p = refute(p, opposite(trees[0])) if trees[0][0] != "not" else derive("impossible", p, data=(trees[0][1],))
        elif trees:
            whole = _joined("or", trees)
            none = assume(("not", whole))
            for k, tree in enumerate(trees):
                no = neither(none, k)
                p = derive("already proven", twice(no) if tree[0] == "not" else no, p)
            p = derive("the opposite is impossible", p, data=(whole,))
        for x in reversed(about):
            name = self.letters[x]
            p = derive("for any", p, data=(name, ("forall", name, None, p.says)))
        return p

    # ----- for people -----

    def lines(self, record):
        """[(what it says, number of the fact that it comes from or None for the goal, the lines it comes from)]"""
        found, place = [], []
        for k, (first, second) in enumerate(record):
            if second is None:
                place.append(self.say(found, self.starts[first], self.clauses.done[first].source, ()))
                continue
            before = list(dict.fromkeys(place[line] for line, _ in second))
            says = in_words([self.part(part) for part in first])
            if len(before) == 1 and found[before[0]][0] == says:
                place.append(before[0])
            else:
                place.append(len(found))
                found.append((says, False, tuple(before)))
        return only_needed(found)

    def say(self, found, parts, source, before):
        line = in_words([self.part(part) for part in parts]), source, before
        if line in found:
            return found.index(line)
        found.append(line)
        return len(found) - 1


def only_needed(lines):
    need, k = set(), len(lines) - 1
    todo = [k]
    while todo:
        k = todo.pop()
        if k not in need:
            need.add(k)
            todo += lines[k][2]
    new = {k: n for n, k in enumerate(sorted(need))}
    return [(lines[k][0], lines[k][1], tuple(new[j] for j in lines[k][2])) for k in sorted(need)]


def in_words(trees):
    if not trees:
        return "⊥"
    given = [tree[1] for tree in trees if tree[0] == "not"]
    then = [tree for tree in trees if tree[0] != "not"]
    if given and then:
        return _write(("->", _joined("and", given) if len(given) > 1 else given[0], _joined("or", then) if len(then) > 1
                       else then[0]), symbols=True)
    return _write(_joined("or", trees) if len(trees) > 1 else trees[0], symbols=True)


def _weigh(t, near):
    if t == TRUE:
        return 0
    if type(t) is int:
        return 2
    return (3 if near is None or (t[0], len(t)) in near else 5) + sum(_weigh(part, near) for part in t[1:])


def _read_part(tree, numbers):
    holds = tree[0] != "not"
    tree = tree if holds else tree[1]
    if tree[0] == "=":
        return holds, _read_term(tree[1], numbers), _read_term(tree[2], numbers)
    return holds, ("?" + tree[1], *(_read_term(t, numbers) for t in tree[2:])), TRUE


def _read_term(t, numbers):
    if t[0] == "name":
        return numbers[t[1]] if t[1] in numbers else (t[1],)
    return (t[1], *(_read_term(part, numbers) for part in t[2:]))


def rebuild(facts, goal, record):
    """A proof that was found before, from its record. The facts must be the same ones in the same order."""
    problem = _Problem(facts, goal)
    return Found(problem.rebuild(record), record, problem.lines(record))


def search_proof(facts, goal, seconds=None, most=None):
    """A Found, False if the goal certainly doesn't follow from the facts, or None if that isn't known.

    It stops after so many seconds, or after each kind of search made ``most`` clauses, which is the same on each
    computer."""
    return next((found for found in turns(facts, goal, seconds, most) if found is not None), None)


def turns(facts, goal, seconds=None, most=None, work=None):
    """The same in small parts, to do something else in between: gives None after each part. work is a list with one
    number, to which it adds how many clauses it looked at."""
    end = None if seconds is None else monotonic() + seconds
    try:
        problem = _Problem(facts, goal)
    except (TooMany, RecursionError):
        return
    searches, share = [], 300                         # how many clauses, and not how long, so that all computers do the same
    for make in problem.ways():
        searches.append(problem.begin(make))
    while searches:
        for search in list(searches):
            before = search.made + search.checks
            try:
                last = search.run(end, share if most is None else min(share, most))
            except OutOfTime:
                if end is not None and monotonic() >= end:
                    return
                if most is not None and share >= most:
                    searches.remove(search)
                yield None
                continue
            except RecursionError:
                searches.remove(search)
                continue
            finally:
                if work is not None:
                    work[0] += search.made + search.checks - before
            if last is None:
                if search.complete:
                    yield False
                    return
                searches.remove(search)
                continue
            record = problem.record(search, last)
            yield Found(problem.rebuild(record), record, problem.lines(record))
            return
        share *= 2
