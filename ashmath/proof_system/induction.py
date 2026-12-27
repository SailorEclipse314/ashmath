"""Finds the smaller theorems that a proof by induction needs."""

from ..logic.first_order import _put
from .automatic import _read_term
from .kernel import basic
from .terms import ByPath, places, put_once, RuleTree, simplified, variables

# ---------------------------------------------------------------------------
# m + n = n + m can't be shown by one induction. This looks at where it gets
# stuck, as a person would:
#
# 1. Write both sides of each case as simply as the axioms allow.
# 2. Use what is supposed to hold for n in one of the sides.
# 3. What is left is an equation such as s(n + m) = s(n) + m. Take away what is
#    the same around both sides, and put a variable for a part that is in both.
#
# If that holds for some small numbers, it may well be a theorem, and the prover
# tries to show it first. That can need more small theorems in the same way.
# ---------------------------------------------------------------------------


def _equation(tree):
    """(names, s, t) if the formula is "for all names: s = t"."""
    names = []
    while tree[0] == "forall":
        names.append(tree[1])
        tree = tree[3]
    return (names, tree[1], tree[2]) if tree[0] == "=" and len(set(names)) == len(names) else None


class Ideas:
    """Suggests small theorems. facts are formulas that hold, and axiom is one like induction."""

    def __init__(self, facts, axiom):
        equations = list(filter(None, (_equation(basic(tree)) for tree in facts)))
        signs = {(part[0], len(part)) for part in _terms_of(basic(axiom)) if "□" not in part}
        self.ranks = {sign: k for k, sign in enumerate(sorted(signs, key=lambda sign: (sign[1], sign[0])))}
        self.things = self.small_things()
        for names, s, t in equations:                 # what is defined later is less simple
            for side in (t, s):
                for _, part in reversed(list(places(_read_term(side, dict.fromkeys(names, 0))))):
                    self.ranks.setdefault((part[0], len(part)), len(self.ranks))
        self.order = ByPath(lambda sign: (1, self.ranks[sign], "") if sign in self.ranks else (0, 0, sign[0]))
        self.rules = RuleTree()
        for names, s, t in equations:
            numbers = {x: k for k, x in enumerate(names)}
            s, t = _read_term(s, numbers), _read_term(t, numbers)
            sure = self.order.greater(s, t)
            for a, b in ((s, t), (t, s)):
                if type(a) is not int and not self.order.greater(b, a) and set(variables(b)) <= set(variables(a)):
                    self.rules.add(a, (b, sure))

    def simple(self, t):
        return simplified(t, self.rules, self.order)

    def after(self, instance, goal):
        """What could help to show the goal, from an axiom like induction for this goal: formulas, the best first."""
        found = []
        tree = instance
        while tree[0] == "forall":
            tree = tree[3]
        if tree[0] != "->" or _equation(basic(goal)) is None:
            return []
        cases = tree[1][1:] if tree[1][0] == "and" else [tree[1]]
        for case in cases:
            while case[0] == "forall":
                case = case[3]
            given = []
            while case[0] == "->":
                before = _equation(case[1])
                if before:
                    given.append(before)
                case = case[2]
                while case[0] == "forall":
                    case = case[3]
            end = _equation(case)
            if end is None or end[0]:
                continue
            sides = [self.simple(_read_term(side, {})) for side in end[1:]]
            choices = [sides]
            for names, *equal in given:
                if names:
                    continue
                a, b = [self.simple(_read_term(side, {})) for side in equal]
                for old, new in ((a, b), (b, a)):
                    for k in (0, 1):
                        side = _with(sides[k], old, new)
                        if side != sides[k]:
                            choices.insert(0, [side, sides[1]] if k == 0 else [sides[0], side])
            for s, t in choices:
                found += self.wider(s, t)
        return list(dict.fromkeys(found))

    def small_things(self):
        """Some terms such as 0, s(0) and s(s(0)), from the signs in the axiom."""
        fixed = [name for name, n in self.ranks if n == 1]
        single = [name for name, n in self.ranks if n == 2]
        if not fixed or not single:
            return []
        found = [(fixed[0],)]
        for _ in range(3):
            found.append((single[0], found[-1]))
        return found

    def wider(self, s, t):
        """"For all ..." from an equation with names, also with new names for larger parts that are in both sides."""
        while type(s) is tuple and type(t) is tuple and len(s) == len(t) > 1 and s[0] == t[0]:
            differ = [k for k in range(1, len(s)) if s[k] != t[k]]
            if len(differ) != 1:
                break
            s, t = s[differ[0]], t[differ[0]]
        if s == t:
            return []
        free = lambda x: len(x) == 1 and (x[0], 1) not in self.ranks
        found = []
        both = {part for _, part in places(s)} & {part for _, part in places(t)}
        both = [part for part in both if len(part) > 1 and any(free(p) for _, p in places(part))]
        for part in sorted(both, key=lambda p: (-len(list(places(p))), repr(p))) + [None]:
            pair = (s, t) if part is None else tuple(_with(side, part, ("□",)) for side in (s, t))
            names = list(dict.fromkeys(p for side in pair for _, p in places(side) if free(p)))
            numbers = {name: k for k, name in enumerate(names)}
            a, b = [_as_variables(side, numbers) for side in pair]
            if not names or not self.seems_right(a, b, len(names)):
                continue
            letters = [x for x in ("k", "m", "n", "a", "b", "c", "d", "x", "y", "z", "u", "v", "w")
                       if not any(x == sign for sign, _ in self.ranks)][:len(names)]
            if len(letters) == len(names):
                if self.order.greater(b, a):
                    a, b = b, a
                tree = ("=", _as_tree(a, letters), _as_tree(b, letters))
                for x in reversed(letters):
                    tree = ("forall", x, None, tree)
                found.append(tree)
        return found

    def seems_right(self, s, t, count):
        """Is it right for all small numbers, as far as the rules can work it out?"""
        things = self.things
        if not things:
            return True
        for k in range(min(len(things) ** count, 81)):
            values = {j: things[k // len(things)**j % len(things)] for j in range(count)}
            a, b = self.simple(put_once(s, values)), self.simple(put_once(t, values))
            if a != b and {part[0] for side in (a, b) for _, part in places(side)} <= {name for name, _ in list(self.ranks)[:2]}:
                return False
        return True


def _terms_of(tree):
    if tree[0] in ("=", "rel"):
        for t in tree[1 if tree[0] == "=" else 2:]:
            for _, part in places(_read_term(t, {})):
                yield part
    elif tree[0] in ("forall", "exists"):
        for part in _terms_of(_put(tree[3], {tree[1]: ("name", "□")})):
            yield part
    else:
        for part in tree[1:]:
            yield from _terms_of(part)


def _with(t, old, new):
    if t == old:
        return new
    return t if type(t) is int or len(t) == 1 else (t[0], *(_with(part, old, new) for part in t[1:]))


def _as_variables(t, numbers):
    if t in numbers:
        return numbers[t]
    return (t[0], *(_as_variables(part, numbers) for part in t[1:]))


def _as_tree(t, letters):
    if type(t) is int:
        return "name", letters[t]
    return ("name", t[0]) if len(t) == 1 else ("call", t[0], *(_as_tree(part, letters) for part in t[1:]))
