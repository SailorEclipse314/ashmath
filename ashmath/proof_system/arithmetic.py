"""Proofs about numbers: uses "for all" on the terms that are there, and lets the method for + and < find the contradiction."""

from itertools import product

from ..core.fraction import Fraction
from ..logic.arithmetic import _Numbers
from .automatic import _Problem, Found, in_words, only_needed
from .kernel import basic, derive
from .search import find_proof
from .terms import put_once, places, variables

# ---------------------------------------------------------------------------
# This works like the solvers that check programs (SMT). The clauses are those
# of automatic.py. In each round
#
#   1. logic/arithmetic.py looks for numbers that make all clauses without
#      variables true, where f(a), x*y and so on count as unknown numbers. If
#      there are none, that is the contradiction.
#   2. Otherwise each clause with variables is used for the terms that look like
#      a part of it. s(n + 1) fits s(k) with n = k - 1, because it can calculate.
#
# Equal inputs give equal values, so "a = b gives f(a) = f(b)" is added for
# terms that are there, and the same for products.
#
# In the proof, the last step is one statement that is true for all numbers, so
# it is an instance of the axiom "arithmetic" of Theory.integers or Theory.reals.
# All others are the usual steps of logic.
# ---------------------------------------------------------------------------

_SIGNS = {("+", 3), ("-", 3), ("-", 2), ("*", 3)}
_COMPARE = ("?<", "?<=")
_MOST_AT_ONCE = 60          # new clauses in a round
_MOST = 400                 # clauses in all


def _is_number(t):
    return type(t) is tuple and len(t) == 1 and t[0].isdigit()


def _is_simple(name, parts):
    """Is it a number divided by one, or a power with a number that logic/arithmetic.py can multiply out?"""
    return name == "/" and len(parts) == 2 and parts[1] not in (None, "0") or \
        name == "^" and len(parts) == 2 and parts[1] is not None and int(parts[1]) <= 20


def _numbers_in(parts):
    return [part[0] if _is_number(part) else None for part in parts]


def as_sum(t, known):
    """A term as {product of other terms: factor}, where a product is a sorted tuple. Terms inside others are in normal form."""
    found = known.get(t)
    if found is not None:
        return found
    if type(t) is int:
        found = {(t,): Fraction(1)}
    elif _is_number(t):
        found = {(): Fraction(int(t[0]))} if int(t[0]) else {}
    elif (t[0], len(t)) in _SIGNS:
        parts = [as_sum(part, known) for part in t[1:]]
        if t[0] == "*":
            found = {}
            for x, a in parts[0].items():
                for y, b in parts[1].items():
                    both = tuple(sorted(x + y, key=repr))
                    found[both] = found.get(both, 0) + a * b
        elif len(t) == 2:
            found = {x: -a for x, a in parts[0].items()}
        else:
            found = dict(parts[0])
            for x, a in parts[1].items():
                found[x] = found.get(x, 0) + (a if t[0] == "+" else -a)
        found = {x: a for x, a in found.items() if a}
    elif _is_simple(t[0], _numbers_in(t[1:])):
        base, number = as_sum(t[1], known), int(t[2][0])
        if t[0] == "/":
            found = {x: a / number for x, a in base.items()}
        else:
            power = ("1",)
            for _ in range(number):
                power = "*", power, t[1]
            found = as_sum(power, known)
    else:
        found = {((t[0], *(from_sum(as_sum(part, known)) for part in t[1:])),): Fraction(1)}
    known[t] = found
    return found


def from_sum(some):
    """The term in normal form."""
    plus, minus = None, None
    for x, a in sorted(some.items(), key=lambda pair: (not pair[0], repr(pair[0]))):
        t = None
        for part in x:
            t = part if t is None else ("*", t, part)
        size = abs(a)
        if t is None or size != 1:
            number = (str(size.numerator),)
            if size.denominator != 1:
                number = "/", number, (str(size.denominator),)
            t = number if t is None else ("*", number, t)
        if a > 0:
            plus = t if plus is None else ("+", plus, t)
        else:
            minus = t if minus is None else ("+", minus, t)
    if minus is None:
        return ("0",) if plus is None else plus
    return ("-", minus) if plus is None else ("-", plus, minus)


class _Lemma:
    """If a = b for all inputs, then f(a) = f(b), or the same for a product."""

    def __init__(self, name, ones, others):
        self.name, self.ones, self.others = name, ones, others
        self.parts = tuple((False, a, b) for a, b in zip(ones, others) if a != b) + ((True, (name, *ones), (name, *others)),)


class Arithmetic:
    """The search. problem is a _Problem, and whole says if it is about whole numbers."""

    def __init__(self, problem, whole):
        self.problem, self.whole, self.known = problem, whole, {}
        self.ground = []                              # (parts in normal form, where from, round)
        self.seen, self.seen_lemmas = set(), set()
        self.rules, self.products = [], []            # (number of a clause, its parts, ways to find its variables)
        self.things, self.relations = {}, {}          # {(name, length): {term: round}}, for functions and for relations
        self.sums, self.times = {}, {}                # all terms in comparisons, and all products
        self.round, self.work = 0, 0
        for k, parts in enumerate(problem.starts):
            names = sorted({x for _, *sides in parts for t in sides for x in variables(t)})
            if not names:
                self.add(parts, (k, ()))
            elif self.is_product(parts):
                self.products.append(k)
            else:
                self.rules.append((k, parts, names, self.triggers(parts, names)))
                for _, *sides in parts:
                    for side in sides:
                        for _, t in places(side):
                            if len(t) > 1 and not variables(t):
                                self.look(self.normal_atom(t))

    def normal(self, t):
        return from_sum(as_sum(t, self.known))

    @staticmethod
    def is_product(parts):
        """Is it "0 <= x and 0 <= y -> 0 <= x*y"? There are special ways to use that."""
        if len(parts) != 3 or any(s[0] != "?<=" or s[1] != ("0",) for _, s, _ in parts if type(s) is tuple) or \
                any(type(s) is int for _, s, _ in parts):
            return False
        free = [s[2] for holds, s, _ in parts if not holds]
        then = [s[2] for holds, s, _ in parts if holds]
        return len(free) == 2 and len(then) == 1 and all(type(x) is int for x in free) and free[0] != free[1] and \
            then[0] in (("*", *free), ("*", *free[::-1]))

    # ----- clauses without variables -----

    def add(self, parts, source):
        """Keep a clause without variables, unless it is known or always true."""
        parts = tuple(dict.fromkeys((holds, self.normal_atom(s), self.normal(t)) for holds, s, t in parts))
        key = frozenset(parts)
        if key in self.seen or any((not holds, s, t) in key for holds, s, t in parts) or \
                any(holds and s == t for holds, s, t in parts):
            return False
        self.seen.add(key)
        parts = tuple(part for part in parts if self.value(part) is None)
        if any(self.value(part) for part in key):
            return False
        self.ground.append((parts, source, self.round))
        for _, s, t in parts:
            self.look(s)
            self.look(t)
            for side in s[1:] if s[0] in _COMPARE else (s, t) if s[0][0] != "?" else ():
                self.sums.setdefault(side, self.round)
                for x in as_sum(side, self.known):
                    if len(x) > 1:
                        self.times.setdefault(x, self.round)
        return True

    def look(self, t):
        """Remember the terms in a term or relation, so that "for all" can be used on them."""
        for _, part in places(t):
            if part[0][0] == "?":
                if part[0] not in _COMPARE:
                    self.relations.setdefault((part[0], len(part)), {}).setdefault(part, self.round)
            elif (part[0], len(part)) not in _SIGNS and len(part) > 1:
                self.things.setdefault((part[0], len(part)), {}).setdefault(part, self.round)

    @staticmethod
    def value(part):
        """Is a comparison of two numbers true? None for anything else."""
        holds, s, t = part
        a, b = s[1:] if s[0] in _COMPARE else (s, t)
        if s[0][0] == "?" and s[0] not in _COMPARE or not (_is_number(a) and _is_number(b)):
            return None
        a, b = int(a[0]), int(b[0])
        return (a < b if s[0] == "?<" else a <= b if s[0] == "?<=" else a == b) == holds

    def normal_atom(self, s):
        return (s[0], *map(self.normal, s[1:])) if type(s) is tuple and s[0][0] == "?" else self.normal(s)

    # ----- is there a contradiction? -----

    def formula(self, work, parts):
        """A clause as a formula of logic/arithmetic.py."""
        return work.joined("or", [work.read(self.tree(part)) for part in parts])

    def tree(self, part):
        """A part as the tree of a formula, with a name for each term that isn't made by + and *."""
        holds, s, t = part
        if s[0][0] == "?":
            tree = "rel", s[0][1:], *map(self.named, s[1:])
        else:
            tree = "=", self.named(s), self.named(t)
        return tree if holds else ("not", tree)

    def named(self, t):
        if _is_number(t):
            return "name", t[0]
        if (t[0], len(t)) in _SIGNS or t[0] == "/" and all(map(_is_number, t[1:])):
            return ("call", t[0], *map(self.named, t[1:]))
        return "name", self.names.setdefault(t, f"v{len(self.names)}")

    def contradicts(self, clauses):
        """Is there no way to make all of them true? It can also say no because it couldn't find out."""
        work, self.names = _Numbers(self.whole, True), {}
        try:
            return work.solution(work.joined("and", [self.formula(work, parts) for parts, *_ in clauses])) is None
        except (ArithmeticError, RecursionError):
            return False

    def needed(self, clauses):
        """As few of the clauses as possible that still contradict each other."""
        clauses = sorted(clauses, key=lambda c: -c[2])
        size = len(clauses)
        while size > 1:
            size = (size + 1) // 2
            k = 0
            while k < len(clauses):
                fewer = clauses[:k] + clauses[k + size:]
                if fewer and self.contradicts(fewer):
                    clauses = fewer
                else:
                    k += size
        return clauses

    def run(self):
        """A record for the proof as soon as there is a contradiction. Gives None after each round."""
        while len(self.ground) < _MOST:
            self.add_lemmas()
            if self.ground and self.contradicts(self.ground):
                yield self.record(self.needed(self.ground))
                return
            yield None
            self.round += 1
            if not self.next_round():
                return

    # ----- clauses with variables -----

    def triggers(self, parts, names):
        """Lists of terms that have all variables that can be found by looking at terms, each list one way to do so."""
        every = []
        for _, s, t in parts:
            for side in (s, t):
                for _, part in places(side):
                    plain = part[0][0] != "?" and (part[0], len(part)) not in _SIGNS or part[0][0] == "?" and part[0] not in _COMPARE
                    if len(part) > 1 and plain and variables(part) and part not in every:
                        every.append(part)
        # What is inside another one isn't needed, unless the other one is too special.
        found = [[t] for t in every if len(variables(t)) == len(names)]
        if not found:
            some, have = [], set()
            for t in sorted(every, key=lambda t: -len(variables(t))):
                if set(variables(t)) - have:
                    some.append(t)
                    have |= set(variables(t))
            found = [some]
        return found

    def fits(self, pattern, t, values):
        """Ways to make the pattern equal to a term, as {variable: term}."""
        if type(pattern) is int:
            if pattern not in values:
                yield {**values, pattern: t}
            elif values[pattern] == t:
                yield values
            return
        if not variables(pattern):
            if self.normal(pattern) == t or _is_number(pattern) and type(t) is tuple and not self.surely_different(pattern, t):
                yield values                          # gcd(x, 0) fits gcd(a, b), because b may be 0
            return
        if (pattern[0], len(pattern)) in _SIGNS:
            left = as_sum(put_once(pattern, values), self.known)
            free = {y for x in left for part in x for y in variables(part)}
            if not free:
                if from_sum(left) == t:
                    yield values
            elif len(free) == 1:
                x, = free
                if all(len(key) == 1 for key in left if any(x in variables(part) for part in key)) and (x,) in left and \
                        not any(x in variables(part) for key in left if key != (x,) for part in key):
                    a, rest = left[x,], dict(as_sum(t, self.known))
                    for key, b in left.items():
                        if key != (x,):
                            rest[key] = rest.get(key, 0) - b
                    rest = {key: b / a for key, b in rest.items() if b}
                    if not self.whole or all(b.denominator == 1 for b in rest.values()):
                        yield {**values, x: from_sum(rest)}
            return
        if type(t) is tuple and t[0] == pattern[0] and len(t) == len(pattern):
            some = [values]
            for p, part in sorted(zip(pattern[1:], t[1:]), key=lambda pair: type(pair[0]) is not int):
                some = [more for given in some for more in self.fits(p, part, given)]
            yield from some

    def near(self, x, parts, values):
        """Terms to try for a variable that is only in comparisons: its bounds, and then all that is there."""
        found = {}
        for _, s, t in parts:
            sides = (s, t) if type(s) is int or s[0][0] != "?" else s[1:] if s[0] in _COMPARE else ()
            if len(sides) != 2:
                continue
            a, b = (as_sum(put_once(side, values), self.known) for side in sides)
            left = dict(a)
            for key, c in b.items():
                left[key] = left.get(key, 0) - c
            left = {key: c for key, c in left.items() if c}
            inside = [key for key in left if any(x in variables(part) for part in key)]
            if inside == [(x,)] and not any(variables(part) for key in left if key != (x,) for part in key):
                a = left.pop((x,))
                if not self.whole or all((c / a).denominator == 1 for c in left.values()):
                    for more in (0, 1, -1):
                        end = {key: -c / a for key, c in left.items()}
                        end[()] = end.get((), 0) + more
                        found[from_sum({key: c for key, c in end.items() if c})] = None
        for t in sorted(self.sums, key=lambda t: (len(repr(t)), repr(t)))[:12]:
            found[t] = None
        return list(found)[:16]

    def next_round(self):
        """Use the clauses with variables on the terms that are there. Is anything new?"""
        new = []
        for k, parts, names, ways in self.rules:
            for some in ways:
                found = [({}, 0)]
                for pattern in some:
                    there = (self.relations if pattern[0][0] == "?" else self.things).get((pattern[0], len(pattern)), {})
                    found = [(values, max(age, when)) for given, age in found for t, when in there.items()
                             for values in self.fits(("", *pattern[1:]), ("", *t[1:]), given)][:400]
                    self.work += len(there) * len(found)
                for values, age in found:
                    missing = [x for x in names if x not in values]
                    for fill in product(*(self.near(x, parts, values) for x in missing)) if len(missing) < 3 else ():
                        new.append((age + len(missing), k, {**values, **dict(zip(missing, fill))}))
        for k in self.products:
            new += [(age, k, values) for age, values in self.signs_of_products(k)]
        new.sort(key=lambda item: (item[0], sum(len(repr(t)) for t in item[2].values()), item[1]))
        count = 0
        for _, k, values in new:
            parts = [(holds, put_once(s, values), put_once(t, values)) for holds, s, t in self.problem.starts[k]]
            count += self.add(parts, (k, tuple(sorted(values.items()))))
            if count >= _MOST_AT_ONCE:
                break
        return count > 0

    def most_factors(self):
        """How many factors the products in the problem itself have at most."""
        return max((len(x) for x, age in self.times.items() if age == 0), default=2)

    def signs_of_products(self, k):
        """For x*y there, whether it is above or below 0 depending on x and y. Later also for differences that are known to be above 0."""
        x, y = (s[2] for holds, s, _ in self.problem.starts[k] if not holds)
        pairs = {}
        for some, age in self.times.items():
            for j in range(len(some)) if len(some) <= self.most_factors() else ():
                one = from_sum({(some[j],): Fraction(1)})
                rest = from_sum({some[:j] + some[j + 1:]: Fraction(1)})
                pairs.setdefault((one, rest), age)
        found = []
        for (one, rest), age in pairs.items():
            for a, b in ((one, rest), (("-", one), ("-", rest)), (one, ("-", rest)), (("-", one), rest)):
                found.append((age, {x: self.normal(a), y: self.normal(b)}))
        inside = sorted({part for some in self.times for part in some}, key=repr)[:6]
        if self.round:                                # squares of differences
            for j, a in enumerate(inside):
                for b in inside[:j]:
                    gap = self.normal(("-", a, b))
                    found.append((self.round, {x: gap, y: gap}))
        bounds = self.bounds()
        for (one, rest), age in pairs.items():        # 1 <= a and 1 <= b gives 0 <= (a - 1)*(b - 1)
            if age == 0:
                for a in [gap for gap in bounds if set(as_sum(gap, self.known)) - {()} == {(one,)}][:3]:
                    for b in [gap for gap in bounds if set(as_sum(gap, self.known)) - {()} == {(rest,)}][:3]:
                        found.append((0, {x: a, y: b}))
        if self.round > 1:                            # a <= b and 0 <= c gives a*c <= b*c
            bounds = [gap for gap in bounds if all(len(key) < 2 for key in as_sum(gap, self.known))
                      and any(set(key) & set(inside) for key in as_sum(gap, self.known))][:10]
            found += [(self.round, {x: a, y: b}) for j, a in enumerate(bounds) for b in bounds[j:]]
        return found

    def bounds(self):
        """Terms that are at least 0 if some comparison that is there holds."""
        found = []
        for parts, _, _ in self.ground:
            for holds, s, t in parts:
                if s[0] in _COMPARE:
                    low, high = s[1:] if holds else s[:0:-1]
                    strict = (s[0] == "?<") == holds and self.whole
                    gap = self.normal(("-", ("-", high, low), ("1",)) if strict else ("-", high, low))
                    if gap not in found and len(as_sum(gap, self.known)) < 4 and not _is_number(gap):
                        found.append(gap)
        return found

    def add_lemmas(self):
        """Equal inputs give equal values."""
        most = self.most_factors()

        def lemma(name, ones, others):
            new = _Lemma(name, ones, others)
            key = frozenset([(name, *ones), (name, *others)])
            if key not in self.seen_lemmas and len(self.seen_lemmas) < _MOST:
                self.seen_lemmas.add(key)
                self.add(new.parts, new)
        for (name, size), there in list(self.things.items()):
            there = list(there)
            for j, s in enumerate(there):
                for t in there[:j]:
                    if not any(self.surely_different(a, b) for a, b in zip(s[1:], t[1:])):
                        lemma(name, s[1:], t[1:])
        # x = t gives x*rest = t*rest, if x and t are compared somewhere
        for parts, _, age in list(self.ground):
            for _, s, t in parts if len(parts) == 1 or not age else ():
                sides = s[1:] if s[0] in _COMPARE else (s, t) if s[0][0] != "?" else ()
                if len(sides) != 2:
                    continue
                gap = as_sum(("-", *sides), self.known)
                for key, a in gap.items():
                    largest = max((_size(part) for other in gap for part in other), default=0)
                    if len(key) == 1 and abs(a) == 1 and (self.round and len(parts) == 1 or _size(key[0]) >= largest):
                        other = from_sum({x: -b / a for x, b in gap.items() if x != key})
                        if any(len(x) > 1 for x in gap):
                            continue
                        for some in list(self.times):
                            if key[0] in some and len(some) <= most:
                                j = some.index(key[0])
                                rest = from_sum({some[:j] + some[j + 1:]: Fraction(1)})
                                lemma("*", (key[0], rest), (other, rest))

    def surely_different(self, a, b):
        gap = as_sum(("-", a, b), self.known)
        return bool(gap) and not any(gap)             # only a number that isn't 0

    # ----- the proof -----

    def record(self, clauses):
        """The proof as _Problem.record gives it, with a last line that is made by rebuild."""
        lines, place, uses = [], {}, []
        for parts, source, _ in sorted(clauses, key=lambda c: c[2]):
            if isinstance(source, _Lemma):
                uses.append((None, (source.name, source.ones, source.others)))
                continue
            k, values = source
            if k not in place:
                place[k] = len(lines)
                lines.append((k, None))
            uses.append((place[k], values))
        return [*lines, ("arithmetic", tuple(uses))]


def _size(t):
    return 1 if type(t) is int else 1 + sum(map(_size, t[1:]))


class WithNumbers(_Problem):
    """A _Problem where the last step is a true statement about numbers. true gives a sequent for such a statement."""

    def __init__(self, facts, goal, true):
        super().__init__(facts, goal)
        self.true = true

    def rebuild(self, record):
        *first, (_, uses) = record
        made, self.last = [], None
        for k, _ in first:
            made.append(self.start(k))
        facts = []
        for place, values in uses:
            if place is None:
                facts.append(self.equal_inputs(*values))
            else:
                facts.append(self.about(*made[place], dict(values)))
        return self.finish(contradiction(facts, self.true))

    def equal_inputs(self, name, ones, others):
        """a sequent for "a = b gives f(a) = f(b)"."""
        given = [("=", self.term(a), self.term(b)) for a, b in zip(ones, others) if a != b]
        then = "=", self.term((name, *ones)), self.term((name, *others))
        return find_proof([], ("->", ("and", *given) if len(given) > 1 else given[0], then), 2)

    def lines(self, record):
        *first, (_, uses) = record
        found = []
        place = [self.say(found, self.starts[k], self.clauses.done[k].source, ()) for k, _ in first]
        last = []
        for line, values in uses:
            if line is None:
                name, ones, others = values
                parts = _Lemma(name, ones, others).parts
            elif not values:
                last.append(place[line])
                continue
            else:
                parts = [(holds, put_once(s, dict(values)), put_once(t, dict(values))) for holds, s, t in self.starts[first[line][0]]]
            last.append(self.say(found, self.tidy(parts), False, () if line is None else (place[line],)))
        found.append((in_words([]), False, tuple(dict.fromkeys(last))))
        return only_needed(found)

    @staticmethod
    def tidy(parts):
        known = {}
        return [(holds, (s[0], *(from_sum(as_sum(t, known)) for t in s[1:])) if type(s) is tuple and s[0][0] == "?" else from_sum(as_sum(s, known)),
                 from_sum(as_sum(t, known))) for holds, s, t in parts]


def contradiction(facts, true):
    """A sequent for "false" from sequents that can't all be true for numbers."""
    known, made = {}, {}
    for k, p in enumerate(facts):
        for t in dict.fromkeys(_functions(basic(p.says))):
            equal = _in_normal_form(t, known, made, true)
            if equal is not None:
                p = derive("put equal for equal", equal, p, data=("here", _with(basic(p.says), t, ("name", "here"))))
        facts[k] = p
    whole = derive("both", *facts) if len(facts) > 1 else facts[0]
    return derive("contradiction", _true_about(("not", basic(whole.says)), true), whole)


def _true_about(tree, true):
    """A sequent for a statement without "for all" that is true whatever its functions mean."""
    names = {}
    tree = without_functions(tree, names)
    for name in reversed(names.values()):
        tree = ("forall", name, None, tree)
    p = true(tree)
    for t in names:
        p = derive("for this one", p, data=(t,))
    return p


def _functions(tree):
    """The largest terms in a formula or term that aren't made by +, - and *, if they have inputs."""
    if tree[0] == "call":
        if without_functions(("=", tree, tree), {})[1][0] == "name":
            yield tree
            return
        tree = tree[1:]
    for part in tree[1:]:
        if isinstance(part, tuple):
            yield from _functions(part)


def _with(tree, old, new):
    """A formula without "for all", with another term in place of one."""
    return new if tree == old else tuple(_with(part, old, new) if isinstance(part, tuple) else part for part in tree)


def _in_normal_form(t, known, made, true):
    """A sequent for f(n - 1 + 1) = f(n) and the like, or None if nothing changes."""
    if t not in made:
        made[t] = None
        new, equal = [], []
        for part in t[2:]:
            other = _as_tree(from_sum(as_sum(_as_term(part), known)))
            new.append(other)
            if other != part:
                inner = [p for f in _functions(part) for p in [_in_normal_form(f, known, made, true)] if p is not None]
                claim = "=", part, other
                given = derive("both", *inner) if len(inner) > 1 else inner[0] if inner else None
                equal.append(_true_about(claim, true) if given is None else
                             derive("so", _true_about(("->", basic(given.says), claim), true), given))
        if equal:
            made[t] = find_proof(equal, ("=", t, ("call", t[1], *new)), 2)
    return made[t]


def _as_term(t):
    return (t[1],) if t[0] == "name" else (t[1], *map(_as_term, t[2:]))


def _as_tree(t):
    return ("name", t[0]) if len(t) == 1 else ("call", t[0], *map(_as_tree, t[1:]))


def without_functions(tree, names):
    """A formula without "for all", with a name for each term that isn't made by +, - and *. Adds {term: name} to names."""
    def of_term(t):
        if t[0] == "name" and t[1].isdigit():
            return t
        if t[0] == "call" and ((t[1], len(t) - 1) in _SIGNS or _is_simple(
                t[1], [x[1] if x[0] == "name" and x[1].isdigit() else None for x in t[2:]])):
            return ("call", t[1], *map(of_term, t[2:]))
        return "name", names.setdefault(t, f"v{len(names)}")
    op = tree[0]
    if op == "rel":
        return ("rel", tree[1], *map(of_term, tree[2:]))
    if op == "=":
        return ("=", *map(of_term, tree[1:]))
    return (op, *(without_functions(part, names) for part in tree[1:]))


def turns(facts, goal, whole, true, work=None):
    """Like automatic.turns, but for numbers: a Found, or None after each round."""
    from .clauses import TooMany
    try:
        problem = WithNumbers(facts, goal, true)
    except (TooMany, RecursionError):
        return
    search = Arithmetic(problem, whole)
    for record in search.run():
        if work is not None:
            work[0] += 1000 + 20 * len(search.ground)
        if record is None:
            yield None
            continue
        try:
            found = Found(problem.rebuild(record), record, problem.lines(record))
        except ValueError:                            # such as x/2 in a theory about whole numbers, which has no meaning there
            return
        yield found
        return


def rebuild(facts, goal, record, true):
    """A proof that was found before, from its record."""
    problem = WithNumbers(facts, goal, true)
    return Found(problem.rebuild(record), record, problem.lines(record))


def directly(goal, true):
    """A sequent for a goal that is only about numbers, or None."""
    try:
        return true(goal)
    except ValueError:
        return None
