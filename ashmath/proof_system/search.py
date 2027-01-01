"""Finds the small steps between one line of a proof and the next."""

from itertools import islice, product

from ..logic.first_order import _all_names, _new_name, _put
from .kernel import basic, derive, FALSE, same_form
from .shortcuts import (across, anything, assume, backwards, both_ways, broken, chained, clash, implied, last_one, neither,
                        none_is, not_across, not_all, not_and, not_both_ways, not_implied, not_or, not_twice, refute,
                        same_call, swapped, turned, twice)

# ---------------------------------------------------------------------------
# To show a goal, assume its opposite and look for something impossible:
#
# 1. Take apart what is known, and give a name to what exists.
# 2. Keep the terms that are known to be equal in groups. If a = b then f(a) and
#    f(b) go in the same group as well.
# 3. Use each "for all" on terms that look like a part of it. For x*e = x these
#    are all terms that are equal to something times e.
# 4. If all that is done, take one formula that is still open and try both cases.
#
# Every fact has a function that makes its sequent. Those only run once something
# impossible is found, and only for the facts that led there, so the search is
# done with plain trees and the proof has no steps that it doesn't need.
# ---------------------------------------------------------------------------


class _Enough(Exception):
    """The search got too long."""


class _Fact:

    __slots__ = ("tree", "age", "make", "made")

    def __init__(self, tree, age, make):
        self.tree, self.age, self.make, self.made = tree, age, make, None

    def proof(self):
        if self.made is None:
            self.made, self.make = self.make(), None
        return self.made


def _assumed(tree, age=0):
    return _Fact(tree, age, lambda: assume(tree))


class _Rule:
    """A "for all", opened: its variables are ?0, ?1, ... in what it says about them."""

    __slots__ = ("fact", "count", "inside", "triggers", "wide", "shapes")

    def __init__(self, fact):
        self.fact, tree, self.count = fact, fact.tree, 0
        while True:
            part = _one_step(tree)
            if part is None:
                break
            x, tree = part
            tree = _put(tree, {x: ("name", f"?{self.count}")})
            self.count += 1
        self.inside = tree
        self.triggers = self.wide = self.shapes = None


def _one_step(tree):
    """(x, what holds for each x), if the formula is like a "for all"."""
    if tree[0] == "forall":
        return tree[1], tree[3]
    if tree[0] == "not" and tree[1][0] == "exists":
        return tree[1][1], ("not", tree[1][3])
    return None


def _size(t):
    return 1 if t[0] == "name" else 1 + sum(map(_size, t[2:]))


def _unknowns(t):
    """Which of ?0, ?1, ... are in a term or atom."""
    if t[0] == "name":
        return {t[1]} if t[1][0] == "?" else set()
    return set().union(*(_unknowns(part) for part in t[2 if t[0] in ("call", "rel") else 1:]))


def _patterns(tree, bound, atoms, terms):
    """The relations, equalities and terms in a formula that are only about names outside of it."""
    op = tree[0]
    if op in ("forall", "exists"):
        _patterns(tree[3], bound | {tree[1]}, atoms, terms)
    elif op in ("=", "rel"):
        parts = tree[1 if op == "=" else 2:]
        if all([_terms_in(t, bound, terms) for t in parts]):
            atoms.append(tree)
    elif op not in ("true", "false"):
        for part in tree[1:]:
            _patterns(part, bound, atoms, terms)


def _terms_in(t, bound, terms):
    """Adds the term and its parts that have no bound names. Has it none itself?"""
    if t[0] == "name":
        if t[1] in bound:
            return False
        terms.append(t)
        return True
    if all([_terms_in(part, bound, terms) for part in t[2:]]):
        terms.append(t)
        return True
    return False


def _quantified(tree):
    """The parts of a formula that start with "for all" or "there exists"."""
    if tree[0] in ("forall", "exists"):
        return [tree]
    return [] if tree[0] in ("true", "false", "=", "rel") else [q for part in tree[1:] for q in _quantified(part)]


def _covers(found, count):
    """Sets of patterns with all variables in them. The first list has the best ones, the second has more."""
    have = [(p, _unknowns(p)) for p in dict.fromkeys(found)]
    have = [(p, names) for p, names in have if names and p[0] != "name"]
    whole = [p for p, names in have if len(names) == count]
    good = [p for p in whole if p[0] != "="]
    best = [(p,) for p in good if not any(p is not q and _inside(p, q) for q in good)]
    between = [(p,) for p in whole if p[0] == "=" and p[1][0] == p[2][0] == "name"]       # x = y alone
    more = [(p,) for p in whole]
    for p, names in have:
        if len(names) < count:
            chosen, left = [p], set(f"?{k}" for k in range(count)) - names
            while left:
                q, also = max(have, key=lambda pair: (len(pair[1] & left), -_size_of(pair[0])))
                if not also & left:
                    break
                chosen.append(q)
                left -= also
            chosen = tuple(sorted(chosen, key=lambda p: -len(_unknowns(p))))
            if chosen not in more:
                more.append(chosen)
    several = [c for c in more if not any(p[0] == "=" for p in c)]
    if not best and several:
        best = [min(several, key=lambda c: (-len(set().union(*map(_unknowns, c))), len(c)))]
    best = best + between or more[:1]
    return best or [()], more or [()]


def _inside(p, q):
    """Is p a part of q?"""
    return any(part == p or isinstance(part, tuple) and _inside(p, part) for part in q)


def _size_of(p):
    return sum(map(_size, p[2 if p[0] == "rel" else 1:])) if p[0] != "call" else _size(p)


# ---------------------------------------------------------------------------
# What is known in one case
# ---------------------------------------------------------------------------

class _State:

    def __init__(self):
        self.ids, self.terms, self.ages = {}, [], []            # each term has a number
        self.root, self.members, self.users = [], {}, {}        # the groups of equal terms
        self.link = []                                          # why it is in its group: (another number, reason)
        self.signs = {}                                         # {(f, groups of its inputs): a term}
        self.merges = []
        self.atoms = {}                                         # {relation: {inputs: age}}
        self.held = []                                          # (relation, inputs, does it hold, fact)
        self.different = []                                     # (a, b, fact)
        self.table = None
        self.known = {}                                         # {same_form: fact} for the others
        self.new, self.open, self.rules = [], [], []
        self.done = set()
        self.named = []                                         # what got a name: (name, assumption, fact)
        self.end = None

    def copy(self):
        new = object.__new__(_State)
        for name, value in vars(self).items():
            if name in ("members", "users", "atoms"):
                value = {key: value[key].copy() for key in value}
            elif value is not None:
                value = value.copy()
            setattr(new, name, value)
        new.named = []
        return new

    # ----- terms -----

    def number(self, t, age=99):
        """The number of a term, which is added if it is new. The age is how many steps it took to get to it."""
        n = self.ids.get(t)
        if n is not None:
            if age < self.ages[n]:
                self.ages[n] = age
            return n
        inputs = tuple(self.number(part, age) for part in t[2:]) if t[0] == "call" else ()
        n = self.ids[t] = len(self.terms)
        self.terms.append(t)
        self.ages.append(age)
        self.root.append(n)
        self.link.append(None)
        self.members[n], self.users[n] = [n], []
        self.table = None
        if inputs:
            sign = (t[1],) + tuple(self.root[i] for i in inputs)
            for i in set(sign[1:]):
                self.users[i].append(n)
            other = self.signs.setdefault(sign, n)
            if other != n:
                self.merges.append((n, other, None))
                self.merge()
        return n

    def merge(self):
        """Join groups until nothing more follows."""
        while self.merges:
            a, b, why = self.merges.pop()
            ra, rb = self.root[a], self.root[b]
            if ra == rb:
                continue
            self.table = None
            if len(self.members[ra]) > len(self.members[rb]):
                a, b, ra, rb = b, a, rb, ra
            step, reason = a, (b, why)                          # turn the links around from a to the top of its tree
            while step is not None:
                before, self.link[step] = self.link[step], reason
                step, reason = (before[0], (step, before[1])) if before else (None, None)
            for n in self.members[ra]:
                self.root[n] = rb
            self.members[rb] += self.members.pop(ra)
            for n in self.users.pop(ra):
                t = self.terms[n]
                sign = (t[1],) + tuple(self.root[self.ids[part]] for part in t[2:])
                other = self.signs.setdefault(sign, n)
                if self.root[other] != self.root[n]:
                    self.merges.append((n, other, None))
                self.users[rb].append(n)

    def why_equal(self, a, b):
        """A sequent that says a = b, or None if they are the same term."""
        if a == b:
            return None
        above, n = {a: 0}, a
        while self.link[n]:
            n = self.link[n][0]
            above[n] = len(above)
        right, n = [], b
        while n not in above:
            right.append(n)
            n = self.link[n][0]
        meet, proof, n = n, None, a
        while n != meet:
            step = self.why_step(n)
            proof = step if proof is None else chained(proof, step)
            n = self.link[n][0]
        for n in reversed(right):
            step = turned(self.why_step(n))
            proof = step if proof is None else chained(proof, step)
        return proof

    def why_step(self, n):
        """That n equals the term it is linked to."""
        other, why = self.link[n]
        s, t = self.terms[n], self.terms[other]
        if why is None:                                         # the same function of equal inputs
            return same_call(s, [self.why_equal(self.ids[p], self.ids[q]) for p, q in zip(s[2:], t[2:])])
        proof = why.proof()
        return proof if proof.says[1] == s and proof.says[2] == t else turned(proof)

    # ----- what holds -----

    def atom(self, tree, age=99):
        """The key of a relation and the numbers of its inputs, which get known."""
        inputs = tuple(self.number(t, age) for t in tree[2:])
        key = tree[1], len(inputs)
        found = self.atoms.setdefault(key, {})
        if inputs not in found or age < found[inputs]:
            found[inputs] = age
        return key, inputs

    def looked_up(self):
        if self.table is None:
            self.table = {}
            for k, (key, inputs, holds, _) in enumerate(self.held):
                self.table.setdefault((key, tuple(self.root[i] for i in inputs)), {}).setdefault(holds, k)
            for k, (a, b, _) in enumerate(self.different):
                for pair in ((a, b), (b, a)):
                    self.table.setdefault(("=", tuple(self.root[i] for i in pair)), {}).setdefault(False, k)
        return self.table

    def value(self, tree, known=True):
        """(True, how to show it) or (False, how to show its opposite), or None if it isn't known.
        Without known it only looks at the parts of the formula."""
        op = tree[0]
        if op == "true":
            return True, lambda: derive("true")
        if op == "false":
            return False, lambda: derive("impossible", assume(FALSE), data=(FALSE,))
        if op == "=":
            a, b = self.number(tree[1]), self.number(tree[2])
            if self.root[a] == self.root[b]:
                return True, lambda: self.why_equal(a, b) or derive("equal to itself", data=(tree[1],))
            k = self.looked_up().get(("=", (self.root[a], self.root[b])), {}).get(False)
            if k is None:
                return None
            c, d, fact = self.different[k]
            if self.root[a] == self.root[c]:
                return False, lambda: swapped(fact.proof(), [self.why_equal(c, a), self.why_equal(d, b)])
            def other_way():                                    # d != c, from c != d
                no, s, t = fact.proof(), self.terms[c], self.terms[d]
                no = derive("impossible", derive("contradiction", no, turned(assume(("=", t, s)))), data=(("=", t, s),))
                return swapped(no, [self.why_equal(d, a), self.why_equal(c, b)])
            return False, other_way
        if op == "rel":
            key, inputs = self.atom(tree)
            found = self.looked_up().get((key, tuple(self.root[i] for i in inputs)))
            if not found:
                return None
            holds, k = next(iter(found.items()))
            _, others, _, fact = self.held[k]
            return holds, lambda: swapped(fact.proof(), [self.why_equal(i, j) for i, j in zip(others, inputs)])
        if op == "not":
            found = self.value(tree[1])
            if found is None:
                return None
            holds, how = found
            return (False, lambda: not_twice(how())) if holds else (True, how)
        if known:
            form = same_form(tree)
            if form in self.known:
                fact = self.known[form]
                return True, lambda: fact.proof()
            if ("not", form) in self.known:
                fact = self.known["not", form]
                return False, lambda: fact.proof()
        if op in ("forall", "exists"):
            return None
        parts = [self.value(part) for part in tree[1:]]
        if op in ("and", "or"):
            enough = op == "or"                                 # one part with this value decides it
            for k, found in enumerate(parts):
                if found and found[0] == enough:
                    how = found[1]
                    if enough:
                        return True, lambda: derive("at least one", how(), data=(k, tree))
                    return False, lambda: not_and(tree, k, how())
            if None in parts:
                return None
            if enough:
                return False, lambda: not_or(tree, [how() for _, how in parts])
            return True, lambda: derive("both", *(how() for _, how in parts))
        a, b = parts
        if op == "->":
            if a and not a[0]:
                return True, lambda: implied(tree, no=a[1]())
            if b and b[0]:
                return True, lambda: implied(tree, yes=b[1]())
            if a and b:
                return False, lambda: not_implied(tree, a[1](), b[1]())
            return None
        if a is None or b is None:
            return None
        if a[0] and b[0]:
            return True, lambda: both_ways(tree, yes=(a[1](), b[1]()))
        if not a[0] and not b[0]:
            return True, lambda: both_ways(tree, no=(a[1](), b[1]()))
        if a[0]:
            return False, lambda: not_both_ways(tree, 0, a[1](), b[1]())
        return False, lambda: not_both_ways(tree, 1, b[1](), a[1]())

    # ----- taking facts apart -----

    def add(self, fact):
        self.new.append(fact)

    def settle(self, search):
        """Follow everything that needs no choice. False if something impossible was found: then end makes it."""
        while True:
            while self.new:
                if not self.take(self.new.pop(), search):
                    return False
            if not self.agrees():
                return False
            left, self.open = self.open, []
            for k, fact in enumerate(left):
                if not self.narrow(fact):
                    return False
                if self.new:
                    self.open += left[k + 1:]
                    break
            if not self.new:
                return True

    def take(self, fact, search):
        """Use one new fact. False if it is impossible."""
        tree, age = fact.tree, fact.age
        op, no = tree[0], tree[0] == "not"
        inner = tree[1] if no else None
        if op == "true" or no and inner[0] == "false":
            return True
        if op == "false":
            self.end = fact.proof
            return False
        if no and inner[0] == "true":
            self.end = lambda: derive("contradiction", fact.proof(), derive("true"))
            return False
        if op in ("=", "rel") or no and inner[0] in ("=", "rel"):
            atom = inner if no else tree
            if atom[0] == "=":
                a, b = self.number(atom[1], age), self.number(atom[2], age)
                if no:
                    self.different.append((a, b, fact))
                    self.table = None
                else:
                    self.merges.append((a, b, fact))
                    self.merge()
            else:
                self.held.append((*self.atom(atom, age), not no, fact))
                self.table = None
            return self.agrees()
        form = same_form(tree)
        if form in self.known:
            return True
        self.known[form] = fact
        self.see(tree, age)
        if no and inner[0] == "not":
            self.add(_Fact(inner[1], age, lambda: twice(fact.proof())))
        elif op == "and":
            for k, part in enumerate(tree[1:]):
                self.add(_Fact(part, age, lambda k=k: derive("one of both", fact.proof(), data=(k,))))
        elif no and inner[0] == "or":
            for k, part in enumerate(inner[1:]):
                self.add(_Fact(("not", part), age, lambda k=k: neither(fact.proof(), k)))
        elif no and inner[0] == "->":
            self.add(_Fact(inner[1], age, lambda: broken(fact.proof())[0]))
            self.add(_Fact(("not", inner[2]), age, lambda: broken(fact.proof())[1]))
        elif _one_step(tree):
            rule = _Rule(fact)
            atoms, terms = [], []
            _patterns(rule.inside, frozenset(), atoms, terms)
            rule.triggers, rule.wide = _covers(atoms + terms, rule.count)
            rule.shapes = [same_form(part) for part in _quantified(rule.inside)] if rule.triggers == [()] else []
            self.rules.append(rule)
        elif op == "exists" or no and inner[0] == "forall":
            _, x, _, body = inner if no else tree
            name = search.new_name(x)
            body = _put(body, {x: ("name", name)})
            body = basic(("not", body)) if no else body
            self.named.append((name, body, fact))
            self.number(("name", name), age)
            self.add(_assumed(body, age))
        else:
            self.open.append(fact)
        return True

    def see(self, tree, age):
        """Get to know the terms in a formula."""
        atoms, terms = [], []
        _patterns(tree, frozenset(), atoms, terms)
        for t in terms:
            self.number(t, age)
        for atom in atoms:
            if atom[0] == "rel":
                self.atom(atom, age)

    def agrees(self):
        """Is nothing both true and false? Otherwise end shows it."""
        for a, b, fact in self.different:
            if self.root[a] == self.root[b]:
                def end():
                    same = self.why_equal(a, b) or derive("equal to itself", data=(self.terms[a],))
                    return derive("contradiction", fact.proof(), same)
                self.end = end
                return False
        for (key, _), found in self.looked_up().items():
            if len(found) == 2 and key != "=":
                _, right, _, yes = self.held[found[True]]
                _, wrong, _, no = self.held[found[False]]
                self.end = lambda: derive("contradiction", swapped(
                    no.proof(), [self.why_equal(i, j) for i, j in zip(wrong, right)]), yes.proof())
                return False
        return True

    def narrow(self, fact):
        """Look at "a or b" and the like: is it settled, or is only one part left? False if none is."""
        tree, age = fact.tree, fact.age
        op, no = tree[0], tree[0] == "not"
        whole = tree[1] if no else tree
        found = self.value(whole, known=False)
        if found:
            if found[0] != no:
                return True
            self.end = lambda: clash(found[1](), fact.proof())
            return False
        parts = [self.value(part) for part in whole[1:]]
        left = [k for k, part in enumerate(parts) if part is None]
        if len(left) > 1:
            self.open.append(fact)
            return True
        k, = left
        part = whole[k + 1]
        others = {j: how[1] for j, how in enumerate(parts) if j != k}
        if op == "or":
            self.add(_Fact(part, age, lambda: last_one(fact.proof(), k, {j: how() for j, how in others.items()})))
        elif whole[0] == "and":
            self.add(_Fact(("not", part), age, lambda: not_all(fact.proof(), k, {j: how() for j, how in others.items()})))
        elif op == "->":
            how = others[1 - k]
            if k == 1:
                self.add(_Fact(part, age, lambda: derive("so", fact.proof(), how())))
            else:
                self.add(_Fact(("not", part), age, lambda: backwards(fact.proof(), how())))
        else:
            holds, how = parts[1 - k]
            step = not_across if no else across
            says = part if holds != no else ("not", part)
            given = "yes" if holds else "no"
            self.add(_Fact(says, age, lambda: step(fact.proof(), 1 - k, **{given: how()})))
        return True

    def close(self):
        """The sequent that says false, without the names that were given on the way."""
        proof = self.end()
        for name, body, fact in reversed(self.named):
            if same_form(body) not in proof.given:
                continue
            if fact.tree[0] == "exists":
                proof = derive("call it", fact.proof(), proof, data=(name,))
            else:
                whole = fact.tree[1]
                this = _put(whole[3], {whole[1]: ("name", name)})
                yes = refute(proof, body) if body[0] == "not" and same_form(body[1]) == same_form(this) else \
                    derive("the opposite is impossible", proof, data=(this,))
                proof = derive("contradiction", fact.proof(), derive("for any", yes, data=(name, whole)))
        return proof

    # ----- using "for all" -----

    def matches(self, pattern, n, given):
        """Ways to give values to ?0, ?1, ... such that the pattern is equal to term n. given is {variable: term}."""
        if pattern[0] == "name":
            if pattern[1][0] != "?":
                same = self.ids.get(pattern)
                if same is not None and self.root[same] == self.root[n]:
                    yield given
            elif pattern[1] not in given:
                yield {**given, pattern[1]: n}
            elif self.root[given[pattern[1]]] == self.root[n]:
                yield given
            return
        for m in list(self.members[self.root[n]]):
            t = self.terms[m]
            if t[0] == "call" and t[1] == pattern[1] and len(t) == len(pattern):
                yield from self.match_all(pattern[2:], [self.ids[part] for part in t[2:]], given)

    def match_all(self, patterns, inputs, given):
        if not patterns:
            yield given
            return
        for found in self.matches(patterns[0], inputs[0], given):
            yield from self.match_all(patterns[1:], inputs[1:], found)

    def places(self, pattern):
        """The inputs that a pattern could be about, and their age."""
        if pattern[0] == "rel":
            return [(pattern[2:], inputs, age) for inputs, age in self.atoms.get((pattern[1], len(pattern) - 2), {}).items()]
        if pattern[0] == "=":
            return [(pattern[1:], pair, fact.age) for a, b, fact in self.different for pair in ((a, b), (b, a))]
        return [((pattern,), (n,), min(self.ages[m] for m in members)) for n, members in self.members.items()]

    def choices(self, triggers, search):
        """Ways to fit all the triggers, as (age, {variable: term})."""
        found = [(0, {})]
        for pattern in triggers:
            places = self.places(pattern)
            search.compared += len(found) * len(places)
            if search.compared > (search.quick or _MOST_COMPARED):
                raise _Enough
            found = list(islice(((max(age, here), more) for age, given in found for patterns, inputs, here in places
                                 for more in self.match_all(patterns, inputs, given)), 2000))
            if search.quick:
                search.compared += 5 * len(found)
        return found

    def shaped(self, rule):
        """Ways to make a "for all" or "there exists" inside the rule into one that is known."""
        found = []
        for shape in rule.shapes:
            for form, fact in list(self.known.items()):
                values = {}
                if _fits(shape, form[1] if form[0] == "not" else form, values) and len(values) == rule.count:
                    found.append((fact.age, {name: self.number(t, fact.age) for name, t in values.items()}))
        return found

    def use_rules(self, search, before):
        """Use each "for all" on the terms that fit, the oldest first. Were there new ones?
        Those that are not older than before have to wait."""
        found = []
        best = {r: min(self.members[r], key=lambda n: (_size(self.terms[n]), self.ages[n], n)) for r in self.members}
        youngest = {r: min(self.ages[n] for n in self.members[r]) for r in self.members}
        for k, rule in enumerate(self.rules):
            names = [f"?{i}" for i in range(rule.count)]
            covers = rule.wide if search.wide else rule.triggers
            givens = [self.choices(triggers, search) for triggers in covers if triggers]
            givens += [self.shaped(rule)]
            if search.wide or not any(givens):                  # nothing looks like it, so guess, but later
                givens += [[(1, {})]]
            for some in givens:
                for seen, given in some:
                    given = {name: self.root[n] for name, n in given.items()}
                    missing = [name for name in names if name not in given]
                    if missing:
                        if not self.terms:
                            self.number(("name", search.new_name("x")), 0)
                            return True
                        near = sorted(self.members, key=lambda r: (youngest[r], _size(self.terms[best[r]]), r))
                        near = near[:max(2, int(search.most_guesses ** (1 / len(missing))))]
                        fills = islice(product(near, repeat=len(missing)), 1000)
                    else:
                        fills = [()]
                    for fill in fills:
                        values = {**given, **dict(zip(missing, fill))}
                        key = (k, *(values[name] for name in names))
                        if key in self.done:
                            continue
                        age = 1 + max(seen, rule.fact.age, *(youngest[r] for r in key[1:]))
                        if age > search.oldest:
                            search.cut_short = True
                            continue
                        if age < before:
                            found.append((age, sum(_size(self.terms[best[r]]) for r in key[1:]), len(found), rule, key))
        found.sort(key=lambda item: item[:3])
        for age, _, _, rule, key in [item for item in found if item[0] == found[0][0]][:_AT_ONCE]:
            if key in self.done:
                continue
            self.done.add(key)
            search.used += 1
            if search.used > search.most:
                raise _Enough
            self.add(_instance(rule, [self.terms[best[r]] for r in key[1:]], age))
        return bool(found)

    def undecided(self):
        """(age, a part of some open formula to try both ways), or None."""
        def parts_of(fact):
            tree = fact.tree[1] if fact.tree[0] == "not" else fact.tree
            return [part for part in tree[1:] if self.value(part) is None]
        choices = [(fact.age, len(parts), k, parts) for k, fact in enumerate(self.open) for parts in [parts_of(fact)]]
        if not choices:
            return None
        age, _, _, parts = min(choices)
        return age, parts[0]


def _instance(rule, terms, age):
    values = {f"?{k}": t for k, t in enumerate(terms)}

    def make():
        proof = rule.fact.proof()
        for term in terms:
            proof = derive("for this one", proof, data=(term,)) if basic(proof.says)[0] == "forall" else none_is(proof, term)
        return proof
    return _Fact(_put(rule.inside, values), age, make)


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------

class _Search:

    def __init__(self, taken, most, oldest, wide, most_guesses, quick=None):
        self.taken, self.most, self.oldest, self.wide, self.most_guesses = taken, most, oldest, wide, most_guesses
        self.used, self.compared, self.cut_short, self.quick = 0, 0, False, quick

    def new_name(self, x):
        name = _new_name(x, self.taken)
        self.taken.add(name)
        return name

    def run(self, state):
        """A sequent that says false, or None if it finds nothing."""
        while True:
            if not state.settle(self):
                return state.close()
            choice = state.undecided()
            if state.use_rules(self, choice[0] + 1 if choice else self.oldest + 1):
                continue
            if choice is None:
                return None
            age, part = choice
            self.used += 5
            if self.used > self.most:
                raise _Enough
            case = state.copy()
            case.add(_assumed(part, age))
            try:
                proof = self.run(case)
            except RecursionError:
                raise _Enough from None
            if proof is None:
                return None
            if same_form(part) not in proof.given:              # it was impossible without this
                state.end = lambda: proof
                return state.close()
            says = part[1] if part[0] == "not" else ("not", part)
            state.add(_Fact(says, age, lambda proof=proof, part=part: refute(proof, part)))


def _aimed(p, goal_form):
    """What a fact says about the terms of the goal, if it ends like the goal. "For all A: there exists B ..." has
    nothing else that shows which A is needed."""
    rule = _Rule(_Fact(basic(p.says), 0, lambda: p))
    if not rule.count:
        return None
    ends, end = [rule.inside], rule.inside
    while end[0] == "->":
        end = end[2]
        ends += [end, *(end[1:] if end[0] == "and" else ())]
    for end in ends:
        values = {}
        if end[0] not in ("=", "rel") and _fits(same_form(end), goal_form, values) and len(values) == rule.count:
            return _instance(rule, [values[f"?{k}"] for k in range(rule.count)], 0).proof()
    return None


def _fits(pattern, form, values):
    if pattern[0] == "name" and pattern[1][0] == "?":
        return form[0] in ("name", "call") and not _is_bound(form) and values.setdefault(pattern[1], form) == form
    if len(pattern) != len(form):
        return False
    return all(_fits(a, b, values) if isinstance(a, tuple) and isinstance(b, tuple) else a == b
               for a, b in zip(pattern, form))


def _is_bound(t):
    return t[0] == "bound" or any(isinstance(part, tuple) and _is_bound(part) for part in t)


# (how many times to use a "for all", how far to go, try everything that fits, how many blind guesses)
_AT_ONCE = 40
_MOST_COMPARED = 150000             # keeps a search that finds nothing down to about a second
_TRIES = [(60, 2, False, 4), (400, 4, False, 25), (500, 3, True, 60), (1500, 8, False, 100)]


def find_proof(facts, goal, effort=4, quick=None):
    """A sequent that says the goal, from sequents of facts, or None if it finds none.

    It may use fewer of the facts than there are, and the effort is from 1 to 4. With quick it gives up after it compared
    about so many terms."""
    if effort < 1:
        return None
    goal_form = same_form(goal)
    for p in facts:
        if same_form(p.says) == goal_form:
            return p if p.says == goal else derive("same meaning", p, data=(goal,))
    facts = [p for p in [_aimed(p, goal_form) for p in facts] if p is not None] + facts
    tree = basic(goal)
    against = tree[1] if tree[0] == "not" else ("not", tree)
    names = set().union(_all_names(tree), *(_all_names(basic(p.says)) for p in facts),
                        *(_all_names(basic(g)) for p in facts for g in p.given.values()))
    for most, oldest, wide, guesses in _TRIES[:effort]:
        search = _Search(set(names), most, oldest, wide, guesses, quick)
        state = _State()
        for p in reversed(facts):
            says = basic(p.says)
            state.add(_Fact(says, 0, lambda p=p, says=says: p if p.says == says else derive("same meaning", p, data=(says,))))
        if tree != FALSE:
            state.add(_assumed(against))
        try:
            found = search.run(state)
        except _Enough:
            continue
        if found is not None:
            if tree == FALSE:
                return found
            proof = derive("impossible" if tree[0] == "not" else "the opposite is impossible", found,
                           data=(tree[1] if tree[0] == "not" else tree,))
            return proof if proof.says == goal else derive("same meaning", proof, data=(goal,))
        if not search.cut_short and wide:
            return None                                         # there is nothing left to try
    return None
