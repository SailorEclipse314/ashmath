"""The search for harder proofs: looks for a contradiction in clauses, by resolution that knows about equality."""

from heapq import heappop, heappush
from time import monotonic

from .terms import match, moved, places, put, put_at, put_once, RuleTree, unify, variables

# ---------------------------------------------------------------------------
# This is superposition, the method of the strongest provers for logic with
# equality. A clause is a list of (holds, s, t): s = t, or s != t. A relation
# is an equality too: P(x) is "P(x) = true".
#
# The clauses are in two groups. At first all are waiting. In each round one of
# them, mostly the shortest, is combined with all that were taken before:
#
#   from s = t and a clause with s in it, comes the clause with t there
#   from "s != t or C" comes C, if s and t can be made equal
#
# The s in the clause may also be equal to it only for some values of the
# variables, and then the new clause is about those. What makes it work well is
# an order of terms: only the greater side of an equation is replaced, only the
# greatest parts of a clause are used, and equations make other clauses simpler
# all the time. Clauses that say nothing new are thrown away.
#
# If the empty clause comes out, the clauses contradict each other. If nothing
# is waiting anymore, they don't.
# ---------------------------------------------------------------------------

TRUE = ("⊤",)
_FAR = 1 << 20                      # added to the variables of one of two clauses, so that they are different


_TOO_LONG = 400                     # the weight of a clause that is not worth keeping


class OutOfTime(Exception):
    """The search took too long."""


class Clause:
    """parts is ((holds, s, t), ...), with s greater than t where they can be compared: then sure is True for it.

    ``why`` is how it was made: (others, equations, new numbers). ``others`` has (clause, what was added to its variables,
    what unify gave) or (clause, None, {variable: term}), and ``equations`` has (clause, values) for the equations that made it simpler."""

    __slots__ = ("parts", "sure", "why", "weight", "age", "use", "chosen", "far", "alive", "features", "rules", "near")

    def __init__(self, parts, sure, why):
        self.parts, self.sure, self.why = parts, sure, why
        self.weight = self.age = 0
        self.use = self.chosen = self.far = self.features = None
        self.alive, self.rules = True, []             # rules are its places in a RuleTree
        self.near = why is not None and any(other.near for other, *_ in why[0])        # does it come from the goal?

    def apart(self):
        """The parts with other variables."""
        if self.far is None:
            self.far = tuple((holds, moved(s, _FAR), moved(t, _FAR)) for holds, s, t in self.parts)
        return self.far

    def parents(self):
        """(clause, {variable: term}) for each clause that it was made from."""
        others, equations, numbers = self.why
        found = []
        for clause, by, values in others:
            found.append((clause, {x: put_once(t, numbers) for x, t in _values_of(clause, by, values).items()}))
        for clause, values in equations:
            found.append((clause, {x: put_once(t, numbers) for x, t in values.items()}))
        return found


# ---------------------------------------------------------------------------
# Finding terms that can be made equal: only a few places in them are compared
# at first, which rules out most pairs.
# ---------------------------------------------------------------------------

_LOOK_AT = ((), (1,), (2,), (1, 1), (1, 2), (2, 1), (2, 2))


def _print_of(t):
    found = []
    for path in _LOOK_AT:
        part = t
        for k in path:
            if type(part) is int:
                part = 0                              # it is inside a variable, so it can be anything
                break
            if k >= len(part):
                part = None                           # it isn't there
                break
            part = part[k]
        else:
            part = 0 if type(part) is int else (part[0], len(part))
        found.append(part)
    return tuple(found)


def _can_fit(a, b):
    for p, q in zip(a, b):
        if p != q and p != 0 and q != 0:
            return False
    return True


class _Places:
    """Things that are kept by a term, and can be found by terms that it could be made equal to."""

    def __init__(self):
        self.by_print = {}
        self.fits = {}                                # {print: [prints that fit it]}, for the prints asked before

    def add(self, t, thing):
        look = _print_of(t)
        if look not in self.by_print:
            self.by_print[look] = []
            for other, found in self.fits.items():
                if _can_fit(other, look):
                    found.append(look)
        self.by_print[look].append(thing)

    def near(self, t):
        look = _print_of(t)
        if look not in self.fits:
            self.fits[look] = [other for other in self.by_print if _can_fit(look, other)]
        for other in self.fits[look]:
            things = self.by_print[other]
            if any(not thing[0].alive for thing in things):
                things = self.by_print[other] = [thing for thing in things if thing[0].alive]
            yield from things


# ---------------------------------------------------------------------------
# The prover
# ---------------------------------------------------------------------------

class Superposition:
    """Looks for a contradiction in clauses.

    order is a ByWeight or ByPath. select says if a clause with an opposite in it should only be used at that part.
    weigh(clause parts) says how late a clause is used, and every few rounds the oldest one goes first instead. With a
    number for aim, clauses that don't come from the goal are used as late as if they weighed so many times more."""

    def __init__(self, order, weigh, select=True, few=5, most_waiting=300000, aim=1):
        self.aim = aim
        self.order, self.weigh, self.select, self.few, self.most_waiting = order, weigh, select, few, most_waiting
        self.greater = order.greater
        self.waiting, self.by_age, self.count, self.rounds, self.made = [], [], 0, 0, 0
        self.active = []
        self.rules, self.unlike = RuleTree(), RuleTree()        # equations that hold always, and those that never do
        self.simple = {}                                        # terms that no equation makes simpler
        self.sources, self.inside = _Places(), _Places()        # greater sides of equations, and places to use them
        self.several = []                                       # active clauses with more than one part
        self.seen = set()                                       # clauses that were waiting once
        self.commutes, self.regroups = set(), set()             # signs that are known to be commutative and associative
        self.complete = True                                    # was nothing left out?
        self.empty = None
        self.only = None                                        # (clause x = y, a constant), if there is only one thing
        self.constant = None
        self.checks = 0

    # ----- in and out -----

    def add(self, parts, near=False):
        """Start with this clause. Gives it back as a Clause. near says that it is from the goal."""
        clause = Clause(tuple(parts), None, None)
        clause.near = near
        for _, *sides in parts:
            for t in sides:
                for _, part in places(t):
                    if len(part) == 1 and part != TRUE and part[0][0] != "?" and \
                            (self.constant is None or self.greater(self.constant, part)):
                        self.constant = part
        self.keep(self.simpler(clause.parts, [(clause, 0, {})]))
        return clause

    def run(self, until=None, most=None):
        """The empty clause, or None if there is none. OutOfTime if that isn't known at the time until, or after so many
        clauses were made since the start. It can go on after that."""
        self.until, self.most = until, most
        while self.empty is None:
            if self.made + self.checks > (most or float("inf")) or until is not None and monotonic() > until:
                raise OutOfTime
            clause = self.next()
            if clause is None:
                return None
            self.rounds += 1
            self.use(clause)
        return self.empty

    def look_at_clock(self):
        """Stop in the middle of a round if it takes far too long. What is left of the round is lost then."""
        if self.until is not None and monotonic() > self.until or \
                self.most is not None and self.made + self.checks > 4 * self.most + 20000:
            self.complete = False
            raise OutOfTime

    def next(self):
        """The clause to use next."""
        while self.waiting:
            queue = self.by_age if self.rounds % (self.few + 1) == self.few and self.by_age else self.waiting
            clause = heappop(queue)[-1]
            if clause.alive and clause.age >= 0:
                clause.age = -clause.age - 1          # it is in both queues, so mark it
                return clause
        return None

    def keep(self, clause):
        """Let a new clause wait, unless it says nothing new."""
        if clause is None:
            return
        self.made += 1
        if not clause.parts:
            self.empty = self.empty or clause
            return
        key = clause.parts
        if key in self.seen:
            return
        clause.weight = self.weigh(clause.parts)
        if len(self.waiting) > self.most_waiting or clause.weight > _TOO_LONG:
            self.complete = False
            return
        self.seen.add(key)
        self.count += 1
        clause.age = self.count
        heappush(self.waiting, (clause.weight if clause.near else self.aim * clause.weight, self.count, clause))
        heappush(self.by_age, (self.count, clause))

    # ----- making a clause simpler -----

    def normal(self, t, used):
        """The term after using equations for as long as one fits. Adds what it used."""
        if type(t) is int:
            return t
        known = self.simple.get(t)
        if known is not None:
            t, more = known
            used += more
            return t
        start, own = t, []
        if self.only and t != self.constant and t != TRUE and t[0][0] != "?":
            (_, x, y), = self.only.parts
            used.append((self.only, {x: t, y: self.constant}))
            return self.constant
        while True:
            if len(t) > 1:
                t = (t[0], *[self.normal(part, own) for part in t[1:]])
            for (clause, right, sure), values in self.rules.fitting(t):
                new = put_once(right, values)
                if sure or self.greater(t, new):
                    own.append((clause, values))
                    t = new
                    break
            else:
                break
            if type(t) is int:
                break
        self.simple[start] = t, own
        used += own
        return t

    def simpler(self, parts, others, equations=()):
        """A Clause, or None if it always holds."""
        used, new, sure = list(equations), [], []
        k = 0
        parts = list(parts)
        while k < len(parts):
            holds, s, t = parts[k]
            k += 1
            s, t = self.normal(s, used), self.normal(t, used)
            if s == t:
                if holds:
                    return None
                continue
            if t is TRUE or t == TRUE:
                known = True
            elif s == TRUE or self.greater(t, s):
                s, t, known = t, s, True
            else:
                known = self.greater(s, t)
            if not holds and not known and (type(s) is int or type(t) is int):
                if type(s) is not int:
                    s, t = t, s
            if not holds and (type(s) is int or type(t) is int):          # x != t or C(x) is C(t)
                x, other = (s, t) if type(s) is int and not (type(t) is not int and s in variables(t)) else (t, s)
                if type(x) is int and x not in variables(other):
                    values = {x: other}
                    others = [(clause, None, {y: put_once(u, values) for y, u in _values_of(clause, by, had).items()})
                              for clause, by, had in others]
                    used = [(clause, {y: put_once(u, values) for y, u in had.items()}) for clause, had in used]
                    parts = [(h, put_once(p, values), put_once(q, values)) for h, p, q in new + parts[k:]]
                    new, sure, k = [], [], 0
                    continue
            if self.settled(holds, s, t, used):
                continue
            if (holds, s, t) in new or not known and (holds, t, s) in new:
                continue
            if (not holds, s, t) in new or not known and (not holds, t, s) in new:
                return None
            if holds and self.regroups and self.is_only_order(s, t) and not (len(parts) == 1 and self.is_basic(s, t)):
                return None
            new.append((holds, s, t))
            sure.append(known)
        return self.numbered(new, sure, others, used)

    def settled(self, holds, s, t, used):
        """Is this part false because of a clause with only one part?"""
        if holds:
            for (clause, right), values in self.unlike.fitting(s):
                if match(right, t, values):
                    used.append((clause, values))
                    return True
            if t != TRUE:
                for (clause, right), values in self.unlike.fitting(t):
                    if match(right, s, values):
                        used.append((clause, values))
                        return True
            return False
        while type(s) is not int and type(t) is not int and s[0] == t[0] and len(s) == len(t):
            found = self.known_equal(s, t)            # f(a, b) = f(a, c), if b = c
            if found:
                used.append(found)
                return True
            differ = [k for k in range(1, len(s)) if s[k] != t[k]]
            if len(differ) != 1:
                return False
            s, t = s[differ[0]], t[differ[0]]
        found = self.known_equal(s, t)
        if found:
            used.append(found)
        return bool(found)

    def known_equal(self, s, t):
        """The equation that says s = t, with its values."""
        for a, b in ((s, t), (t, s)):
            if type(a) is not int:
                for (clause, right, _), values in self.rules.fitting(a):
                    if match(right, b, values):
                        return clause, values
        return None

    def numbered(self, parts, sure, others, used):
        """The clause with its variables numbered from 0, so that the same clause always looks the same."""
        if len(parts) > 1:
            order = sorted(range(len(parts)), key=lambda k: (not parts[k][0], _shape(parts[k][1]), _shape(parts[k][2])))
            parts, sure = [parts[k] for k in order], [sure[k] for k in order]
        numbers = {}
        for _, s, t in parts:
            for side in (s, t):
                _number(side, numbers)
        parts = tuple((holds, put_once(s, numbers), put_once(t, numbers)) for holds, s, t in parts)
        return Clause(parts, tuple(sure), (others, used, numbers))

    # ----- signs like + where neither the order nor the brackets matter -----

    def learn_signs(self, clause):
        """Is it x*y = y*x or (x*y)*z = x*(y*z)?"""
        (_, s, t), = clause.parts
        for s, t in ((s, t), (t, s)):
            if type(s) is not int and type(t) is not int and len(s) == len(t) == 3 and s[0] == t[0]:
                a, b, c, d = *s[1:], *t[1:]
                if type(a) is type(b) is int and (a, b) == (d, c) and a != b:
                    self.commutes.add(s[0])
                elif type(a) is tuple and len(a) == 3 and a[0] == s[0] and d == (s[0], a[2], b) and a[1] == c and \
                        type(b) is type(c) is type(a[2]) is int and len({b, c, a[2]}) == 3:
                    self.regroups.add(s[0])

    def is_only_order(self, s, t):
        both = self.commutes & self.regroups
        return bool(both) and self.flat(s, both) == self.flat(t, both)

    def flat(self, t, signs):
        if type(t) is int:
            return t
        if t[0] in signs and len(t) == 3:
            found, todo = [], [t]
            while todo:
                part = todo.pop()
                if type(part) is tuple and part[0] == t[0] and len(part) == 3:
                    todo += part[1:]
                else:
                    found.append(self.flat(part, signs))
            return t[0], *sorted(found, key=repr)
        return t[0], *(self.flat(part, signs) for part in t[1:])

    @staticmethod
    def is_basic(s, t):
        """One of the three that all others follow from: x*y = y*x, (x*y)*z = x*(y*z) and x*(y*z) = y*(x*z)."""
        def are_free(*things):
            return all(type(x) is int for x in things) and len(set(things)) == len(things)
        f = s[0]
        if len(s) != 3 or len(t) != 3 or t[0] != f:
            return False
        if are_free(*s[1:]) and are_free(*t[1:]):
            return True
        for s, t in ((s, t), (t, s)):
            x, inner = s[1:]
            if type(inner) is tuple and inner[0] == f and are_free(x, *inner[1:]):
                y, z = inner[1:]
                if t == (f, y, (f, x, z)) or t == (f, (f, x, y), z):
                    return True
        return False

    # ----- throwing away -----

    def is_known(self, clause):
        """Does it follow from only one of the clauses in use?"""
        parts = clause.parts
        for holds, s, t in parts:
            if holds:
                if t == TRUE:
                    for (_, right, _), values in self.rules.fitting(s):
                        if right == TRUE:
                            return True
                elif self.known_deep(s, t):
                    return True
            else:
                for a, b in ((s, t), (t, s)):
                    for (_, right), values in self.unlike.fitting(a):
                        if match(right, b, values):
                            return True
        features = _features(clause)
        return any(other.alive and _all_less(other.features, features) and _covers(other.parts, parts)
                   for other in self.several)

    def known_deep(self, s, t):
        while True:
            if self.known_equal(s, t):
                return True
            if type(s) is int or type(t) is int or s[0] != t[0] or len(s) != len(t):
                return False
            differ = [k for k in range(1, len(s)) if s[k] != t[k]]
            if len(differ) != 1:
                return False
            s, t = s[differ[0]], t[differ[0]]

    # ----- one round -----

    def use(self, clause):
        parents = [(clause, 0, {})]
        again = self.simpler(clause.parts, parents)   # there can be more equations than when it was made
        if again is None:
            return
        if again.parts != clause.parts:
            again.age = clause.age
            clause = again
            if not clause.parts:
                self.empty = clause
                return
        if self.is_known(clause):
            return
        single = len(clause.parts) == 1
        clause.features = _features(clause)
        self.choose(clause)
        gone = self.make_others_simpler(clause)
        self.active.append(clause)
        if single:
            holds, s, t = clause.parts[0]
            if holds:
                if t != TRUE:
                    self.learn_signs(clause)
                self.new_rule(clause)
            else:
                self.add_rule(self.unlike, clause, s, (clause, t))
        else:
            self.several.append(clause)
        for other in gone:
            self.keep(self.simpler(other.parts, [(other, 0, {})]))
        for k in clause.use:                          # what comes out of it alone
            holds, s, t = clause.parts[k]
            if not holds:
                values = {}
                if unify(s, t, values):
                    self.combine(clause.parts[:k] + clause.parts[k + 1:], [(clause, 0, values)], values)
        if not single and not clause.chosen:
            self.join_equal_parts(clause)
        self.store(clause)
        self.meet(clause)

    def new_rule(self, clause):
        """Use an equation to make things simpler from now on."""
        (_, s, t), = clause.parts
        self.simple = {}
        if type(s) is type(t) is int:
            self.only = clause if self.constant else None
        if clause.sure[0]:
            self.add_rule(self.rules, clause, s, (clause, t, True))
            return
        for a, b in ((s, t), (t, s)):
            if type(a) is not int and all(x in variables(a) for x in variables(b)):
                self.add_rule(self.rules, clause, a, (clause, b, False))

    @staticmethod
    def add_rule(tree, clause, pattern, thing):
        tree.add(pattern, thing)
        clause.rules.append((tree, pattern, thing))

    def choose(self, clause):
        """Which parts have to be used? An opposite if there is one, and otherwise the greatest."""
        parts = clause.parts
        clause.chosen = False
        if self.select and len(parts) > 1:
            against = [k for k, part in enumerate(parts) if not part[0]]
            if against:
                clause.use = [max(against, key=lambda k: (parts[k][2] == TRUE, _weight(parts[k][1]) + _weight(parts[k][2])))]
                clause.chosen = True
                return
        clause.use = [k for k in range(len(parts)) if not any(
            j != k and self.is_greater_part(parts[j], parts[k]) for j in range(len(parts)))]

    def is_greater_part(self, a, b):
        ours = [a[1], a[2]] if a[0] else [a[1], a[1], a[2], a[2]]
        theirs = [b[1], b[2]] if b[0] else [b[1], b[1], b[2], b[2]]
        for t in list(ours):
            if t in theirs:
                ours.remove(t)
                theirs.remove(t)
        return bool(ours) and all(any(t == TRUE and s != TRUE or self.greater(s, t) for s in ours) for t in theirs)

    def sides(self, clause, k):
        """The sides of a part that aren't known to be the smaller one, as (greater, other)."""
        _, s, t = clause.parts[k]
        return [(s, t)] if clause.sure[k] else [(s, t), (t, s)]

    def store(self, clause):
        for k in clause.use:
            holds = clause.parts[k][0]
            for side, (s, t) in enumerate(self.sides(clause, k)):
                if holds and not clause.chosen:
                    self.sources.add(s, (clause, k, s, t))
                for path, part in places(s):
                    self.inside.add(part, (clause, k, s, t, path, part))

    def meet(self, clause):
        """Combine it with everything in use, also with itself."""
        far = clause.apart()
        for k in clause.use:
            holds = clause.parts[k][0]
            swap = [(1, 2)] if clause.sure[k] else [(1, 2), (2, 1)]
            for i, j in swap:
                s, t = far[k][i], far[k][j]
                if holds and not clause.chosen:       # use its equation in others
                    for thing in self.inside.near(s):
                        self.replace(clause, k, s, t, _FAR, *thing[:5], thing[5], 0)
                for path, part in places(s):          # use the equations of others in it
                    for other, m, a, b in self.sources.near(part):
                        if other is not clause:
                            self.replace(other, m, a, b, 0, clause, k, s, t, path, part, _FAR)

    def replace(self, first, k, s, t, by, second, m, a, b, path, part, also_by):
        """From s = t in the first clause, put t for s in the side a of a part of the second."""
        if not path and t == TRUE and second.parts[m][0]:
            return                                    # P and P give only "true = true"
        if type(s) is int and part[0][0] == "?":
            return                                    # a variable stands for a thing, and not for something true or false
        values = {}
        if not unify(s, part, values):
            return
        self.checks += 1
        if not self.checks % 256:
            self.look_at_clock()
        if not first.sure[k] and self.greater(put(t, values), put(s, values)):
            return
        if not second.sure[m] and self.greater(put(b, values), put(a, values)):
            return
        ours = first.apart() if by else first.parts
        theirs = second.apart() if also_by else second.parts
        rest = ours[:k] + ours[k + 1:] + theirs[:m] + theirs[m + 1:]
        self.combine(rest + ((second.parts[m][0], put_at(a, path, t), b),), [(first, by, values), (second, also_by, values)], values)

    def combine(self, parts, others, values):
        self.keep(self.simpler([(holds, put(s, values), put(t, values)) for holds, s, t in parts], others))

    def join_equal_parts(self, clause):
        """From "s = t or s = u" comes "t != u or s = u"."""
        parts = clause.parts
        for k in clause.use:
            if not parts[k][0]:
                continue
            for j, (holds, *_) in enumerate(parts):
                if not holds or j == k:
                    continue
                for s, t in self.sides(clause, k):
                    for a, b in self.sides(clause, j):
                        values = {}
                        if (t == TRUE) == (b == TRUE) and unify(s, a, values):
                            rest = tuple(part for i, part in enumerate(parts) if i != k)
                            self.combine(rest + (((False, t, b),) if t != TRUE else ()), [(clause, 0, values)], values)

    def make_others_simpler(self, clause):
        """Take clauses out of use that the new one makes simpler or that say less than it does."""
        single = len(clause.parts) == 1
        gone = []
        if single and clause.parts[0][0]:
            rules = RuleTree()
            _, s, t = clause.parts[0]
            for a, b in [(s, t)] if clause.sure[0] else [(s, t), (t, s)]:
                if type(a) is not int and (clause.sure[0] or all(x in variables(a) for x in variables(b))):
                    rules.add(a, b)
            for other in self.active:
                if any(self.fits_in(rules, side, clause.sure[0]) for part in other.parts for side in part[1:]):
                    gone.append(other)
        for other in self.active:
            if len(other.parts) >= len(clause.parts) and _all_less(clause.features, other.features) and \
                    _covers(clause.parts, other.parts):
                other.alive = False
                if other in gone:
                    gone.remove(other)
        for other in gone:
            other.alive = False
        if gone or any(not other.alive for other in self.active):
            for other in self.active:
                if not other.alive:
                    for tree, pattern, thing in other.rules:
                        tree.remove(pattern, thing)
            self.active = [other for other in self.active if other.alive]
            self.several = [other for other in self.several if other.alive]
        return gone

    def fits_in(self, rules, t, sure):
        for _, part in places(t):
            for right, values in rules.fitting(part):
                if sure or self.greater(part, put_once(right, values)):
                    return True
        return False


def _values_of(clause, by, values):
    """What is in place of each variable of a clause."""
    if by is None:
        return values
    return {x: put(x + by, values) for part in clause.parts for side in part[1:] for x in variables(side)}


def _number(t, numbers):
    if type(t) is int:
        numbers.setdefault(t, len(numbers))
    else:
        for part in t[1:]:
            _number(part, numbers)


def _shape(t):
    """A text for a term that is the same for all names of its variables."""
    return "0" if type(t) is int else t[0] + "(" + ",".join(map(_shape, t[1:])) + ")" if len(t) > 1 else t[0]


def _weight(t):
    return 1 if type(t) is int else 1 + sum(map(_weight, t[1:]))


def _features(clause):
    """Numbers that are never larger for a clause that covers this one."""
    found = [0, 0, 0, 0]
    for holds, s, t in clause.parts:
        found[not holds] += 1
        found[2 + (not holds)] += _weight(s) + _weight(t)
    signs = set()
    for _, s, t in clause.parts:
        for side in (s, t):
            for _, part in places(side):
                signs.add((part[0], len(part)))
    return found, signs


def _all_less(a, b):
    p, q = a[0], b[0]
    return p[0] <= q[0] and p[1] <= q[1] and p[2] <= q[2] and p[3] <= q[3] and a[1] <= b[1]


def _covers(general, parts):
    """Is each part of the first clause, for some values of its variables, a different part of the second?
    It can take very long to find out, and then this says no."""
    left = [400]

    def down(k, values, taken):
        if k == len(general):
            return True
        holds, s, t = general[k]
        for j, (also, a, b) in enumerate(parts):
            if holds == also and (t == TRUE) == (b == TRUE) and not taken >> j & 1:
                for p, q in ((a, b), (b, a)):
                    left[0] -= 1
                    if left[0] < 0:
                        return False
                    new = dict(values)
                    if match(s, p, new) and match(t, q, new) and down(k + 1, new, taken | 1 << j):
                        return True
                    if b == TRUE:
                        break
        return False
    return down(0, {}, 0)
