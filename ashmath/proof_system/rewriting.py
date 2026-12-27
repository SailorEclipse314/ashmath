"""Equations as rules that make terms simpler, and the method of Knuth and Bendix to find all the rules that are needed."""

from heapq import heappop, heappush
from time import monotonic

from ..logic.first_order import _Reader, _write_term, FirstOrderFormula
from .automatic import _read_term
from .kernel import basic
from .terms import ByPath, ByWeight, match, moved, places, put, put_at, put_once, RuleTree, simplified, size, unify, variables

__all__ = ["RewriteSystem"]

# ---------------------------------------------------------------------------
# With the rules (x*y)*z -> x*(y*z) and inv(x)*x -> e, the term (inv(x)*x)*y can
# get simpler in two ways: to e*y and to inv(x)*(x*y). These must be equal, so
# if no rule shows it, it has to be a rule itself. Such a pair is found wherever
# the left sides of two rules overlap. Once all pairs get to the same term, it
# doesn't matter anymore which rule is used first, so each term has just one
# simplest form, and two terms are equal if and only if they have the same one.
# ---------------------------------------------------------------------------

_LETTERS = ["x", "y", "z", "u", "v", "w"] + [f"x{k}" for k in range(1, 200)]


class RewriteSystem:
    """Equations that are used in one direction, to make terms as simple as possible.

    Parameters
    ----------
    equations : list of str, or Theory
        The equations. They hold for all values of their variables. A `Theory` gives all of its axioms, definitions,
        assumptions and theorems that are equations, and its constants.
    constants : str or list of str, optional
        The names that stand for one fixed thing, such as ``"e"``. All others are variables. Numbers are always constants.
    order : {"weight", "path"}, optional
        What makes a term simpler. With "weight" it is a shorter one, as Knuth and Bendix did it. With "path" it is one with
        simpler signs, even if it gets longer, as in x*(y + z) = x*y + x*z. If it isn't given, it is one that uses
        as many equations as possible from left to right.
    signs : str or list of str, optional
        The signs from the simplest on, such as ``"e, *, inv"``. If they aren't given, a few ways are tried.

    Raises
    ------
    ValueError
        If something isn't an equation, or if no side of one is simpler than the other, as in x*y = y*x.

    See Also
    --------
    Theory : Proves equations and other statements.

    Notes
    -----
    `complete` adds rules until it doesn't matter anymore which one is used first. Then `same` decides for any two terms
    if the equations make them equal. That isn't possible for all equations: then it goes on forever, or gets to an
    equation without a simpler side.

    ``rules`` are the rules as text. A new RewriteSystem has only those of the equations, each in the direction that makes
    terms simpler.

    Examples
    --------
    Everything that is true for products and inverses in all groups:

    >>> R = RewriteSystem(["(x*y)*z = x*(y*z)", "e*x = x", "inv(x)*x = e"], constants="e").complete()
    >>> for rule in R.rules:
    ...     print(rule)
    inv(e) -> e
    e*x -> x
    inv(inv(x)) -> x
    x*e -> x
    inv(x)*x -> e
    x*inv(x) -> e
    inv(x)*(x*y) -> y
    x*(inv(x)*y) -> y
    inv(x*y) -> inv(y)*inv(x)
    x*y*z -> x*(y*z)
    >>> R.simplify("inv(x*inv(y))*x")
    'y'
    >>> R.same("inv(x*y)", "inv(x)*inv(y)")
    False
    """

    def __init__(self, equations, constants=(), order=None, signs=None):
        if order not in (None, "weight", "path"):
            raise ValueError("order must be \"weight\" or \"path\"")
        constants = constants.replace(",", " ").split() if isinstance(constants, str) else list(constants)
        if hasattr(equations, "_entries"):
            theory = equations
            constants += sorted(theory._constants)
            equations = [t.statement for t in theory._entries.values() if t.kind != "schema" and _is_equation(t._tree)]
        elif isinstance(equations, (str, FirstOrderFormula)):
            equations = [equations]
        self._constants = frozenset(constants)
        self._pairs = [self._read_equation(equation) for equation in equations]
        self._complete = False
        given = signs.replace(",", " ").split() if isinstance(signs, str) else list(signs or ())
        self._orders = [make for name, make in _orders(self._pairs, given) if order in (None, name)]
        self._orders.sort(key=lambda order: sum(1 if order.greater(t, s) else 0 if order.greater(s, t) else 100 for s, t in self._pairs))
        self._rules = problem = None
        for self._order in self._orders:
            try:
                self._rules = _oriented(self._pairs, self._order)
                break
            except _NoSimpler as error:
                problem = problem or _text(error.pair, " = ")
        if self._rules is None:
            raise ValueError(f"{problem!r} can't be a rule, because no side is simpler than the other")
        self._tree = _tree_of(self._rules)

    # ----- reading and writing -----

    def _numbers(self, *terms):
        """{name: number} for the variables."""
        numbers = {}

        def look(t):
            if t[0] == "name":
                if t[1] not in self._constants and not t[1].isdigit():
                    numbers.setdefault(t[1], len(numbers))
            else:
                for part in t[2:]:
                    look(part)
        for t in terms:
            look(t)
        return numbers

    def _read_equation(self, equation):
        tree = basic(FirstOrderFormula(equation)._tree)
        while tree[0] == "forall":
            tree = tree[3]
        if tree[0] != "=":
            raise ValueError(f"{str(equation)!r} isn't an equation")
        numbers = self._numbers(*tree[1:])
        return _read_term(tree[1], numbers), _read_term(tree[2], numbers)

    def _read_terms(self, *texts):
        trees = []
        for text in texts:
            reader = _Reader(text)
            trees.append(reader.whole(reader.term))
        numbers = self._numbers(*trees)
        return [_read_term(t, numbers) for t in trees], list(numbers)

    @property
    def rules(self):
        """The rules as text, such as ``"x*e -> x"``, the shortest first."""
        return [_text(pair, " -> ") for pair in self._rules]

    @property
    def equations(self):
        """The equations it was made from, as text."""
        return [_text(pair, " = ") for pair in self._pairs]

    # ----- using the rules -----

    def simplify(self, term):
        """The simplest form of a term, as text. If the system isn't complete, there can be more than one of them."""
        (t,), names = self._read_terms(term)
        return _write_term(_as_tree(simplified(t, self._tree, self._order), names))

    def steps(self, term):
        """The terms on the way to the simplest form, each from the one before it by one rule."""
        (t,), names = self._read_terms(term)
        found = [t]
        while True:
            for path, part in sorted(places(t), key=lambda pair: -len(pair[0])):
                thing = next(self._tree.fitting(part), None)
                if thing:
                    t = put_at(t, path, put_once(thing[0][0], thing[1]))
                    found.append(t)
                    break
            else:
                return [_write_term(_as_tree(t, names)) for t in found]

    def same(self, a, b):
        """Do the equations make these two terms equal, for all values of the variables? None if that isn't clear, which only
        happens if the system isn't complete."""
        (s, t), _ = self._read_terms(a, b)
        if simplified(s, self._tree, self._order) == simplified(t, self._tree, self._order):
            return True
        return False if self.is_complete() else None

    def critical_pairs(self):
        """What a term can turn into in two ways, where the left sides of two rules overlap: a list of pairs of text.
        Only those that don't get to the same simplest form."""
        found = []
        for p in self._rules:
            for q in self._rules:
                for s, t in _overlaps(p, q):
                    s, t = (simplified(side, self._tree, self._order) for side in (s, t))
                    if s != t:
                        pair = tuple(_text(_numbered((s, t)), "\n").split("\n"))
                        if pair not in found and pair[::-1] not in found:
                            found.append(pair)
        return found

    def is_complete(self):
        """Does every term have just one simplest form?"""
        if not self._complete:
            self._complete = not self.critical_pairs()
        return self._complete

    def complete(self, seconds=10):
        """A RewriteSystem with all the rules that are needed for just one simplest form of every term, by the method of
        Knuth and Bendix. An ArithmeticError if it finds none in this time."""
        end, problem = monotonic() + seconds, None
        share = seconds / len(self._orders)
        for k, order in enumerate(self._orders):
            try:
                rules = _completed(self._pairs, order, min(end, monotonic() + share))
            except _NoSimpler as error:
                pair = _text(_numbered(error.pair), " = ")
                problem = problem or f"it leads to {pair!r}, where no side is simpler than the other"
                continue
            except (_TooLong, RecursionError):
                problem = f"there was no end to the rules after {seconds:g} seconds"
                continue
            new = object.__new__(RewriteSystem)
            new._constants, new._pairs, new._orders, new._order = self._constants, self._pairs, self._orders[k:], order
            new._rules, new._complete = rules, True
            new._tree = _tree_of(rules)
            return new
        raise ArithmeticError(f"found no complete system: {problem}")

    def __len__(self):
        return len(self._rules)

    def __repr__(self):
        count = len(self._rules)
        return f"<RewriteSystem with {count} rule{'s' if count != 1 else ''}{', complete' if self._complete else ''}>"

    def __str__(self):
        return "\n".join(self.rules)

    def __reduce__(self):      # for pickle and copy
        return _again, (self._constants, self._pairs, self._rules, self._order.saved(), self._complete)


class _NoSimpler(Exception):
    """No side of an equation is simpler."""

    def __init__(self, pair):
        super().__init__()
        self.pair = pair


class _TooLong(Exception):
    """It took too much time."""


class _Order:
    """An order of terms that can be saved."""

    def __init__(self, kind, ranks, weightless=None):
        self.data = kind, tuple(ranks), weightless
        order = {sign: k for k, sign in enumerate(ranks)}

        def rank(sign):
            return order.get(sign, -1), sign          # signs that are in no rule are the simplest
        self.greater = (ByWeight(rank, weightless) if kind == "weight" else ByPath(rank)).greater

    def saved(self):
        return self.data


def _again(constants, pairs, rules, order, complete):
    new = object.__new__(RewriteSystem)
    new._constants, new._pairs, new._rules, new._complete = constants, pairs, rules, complete
    new._order = _Order(*order)
    new._orders, new._tree = [new._order], _tree_of(rules)
    return new


def _is_equation(tree):
    tree = basic(tree)
    while tree[0] == "forall":
        tree = tree[3]
    return tree[0] == "="


def _orders(pairs, given):
    """(kind, order) for the orders to try."""
    first, inverse = [], None
    for pair in pairs:
        for side in pair:
            for _, part in places(side):
                sign = part[0], len(part)
                if sign not in first:
                    first.append(sign)
                if len(part) == 3 and any(type(a) is tuple and len(a) == 2 and a[1] == b for a, b in (part[1:], part[:0:-1])):
                    inverse = next(a[0] for a, b in (part[1:], part[:0:-1]) if type(a) is tuple and len(a) == 2 and a[1] == b)
    if given:
        unknown = [name for name in given if all(name != sign for sign, _ in first)]
        if unknown:
            raise ValueError(f"{unknown[0]!r} isn't in the equations")
        ways = [sorted(first, key=lambda sign: given.index(sign[0]) if sign[0] in given else -1)]
    else:
        ways = [sorted(first, key=lambda sign: sign[1]), sorted(first, key=lambda sign: sign[1] > 1),
                sorted(first, key=lambda sign: (sign[1] > 1, -first.index(sign)))]
        if inverse:
            ways = [[s for s in way if s != (inverse, 2)] + [(inverse, 2)] for way in ways[:1]] + ways
    found = []
    for way in ways:
        light = inverse if way[-1] == (inverse, 2) else None
        for kind in ("weight", "path"):
            if all(order.data != (kind, tuple(way), light if kind == "weight" else None) for _, order in found):
                found.append((kind, _Order(kind, way, light if kind == "weight" else None)))
    return found


def _oriented(pairs, order):
    found = []
    for s, t in pairs:
        if s == t:
            continue
        if order.greater(t, s):
            s, t = t, s
        elif not order.greater(s, t):
            raise _NoSimpler((s, t))
        pair = _numbered((s, t))
        if pair not in found:
            found.append(pair)
    return _sorted(found)


def _sorted(rules):
    return sorted(rules, key=lambda pair: (size(pair[0]) + size(pair[1]), size(pair[0]), _text(pair, " ")))


def _tree_of(rules):
    tree = RuleTree()
    for s, t in rules:
        tree.add(s, (t, True))
    return tree


def _numbered(pair):
    numbers = {x: k for k, x in enumerate(dict.fromkeys(x for side in pair for x in variables(side)))}
    return tuple(put_once(side, numbers) for side in pair)


def _overlaps(p, q):
    """What the terms turn into where the left side of q is a part of the left side of p, for some values."""
    far = 1000
    s, t = (moved(side, far) for side in q)
    for path, part in places(p[0]):
        if not path and p == q:
            continue
        values = {}
        if unify(part, s, values):
            yield put(p[1], values), put(put_at(p[0], path, t), values)


def _completed(pairs, order, end):
    """All the rules, by the method of Knuth and Bendix."""
    waiting, count, rules, tree = [], 0, [], RuleTree()

    def later(s, t):
        nonlocal count
        s, t = simplified(s, tree, order), simplified(t, tree, order)
        if s != t:
            count += 1
            heappush(waiting, (size(s) + size(t), count, s, t))
    for s, t in pairs:
        later(s, t)
    left = []                                         # equations without a simpler side, which others may still make simpler
    while waiting:
        if monotonic() > end:
            raise _TooLong
        _, _, s, t = heappop(waiting)
        s, t = simplified(s, tree, order), simplified(t, tree, order)
        if s == t:
            continue
        if order.greater(t, s):
            s, t = t, s
        elif not order.greater(s, t):
            left.append((s, t))
            if len(left) > 20:
                raise _NoSimpler(left[0])
            continue
        new = _numbered((s, t))
        kept = []
        for rule in rules:                            # does the new one make old ones simpler?
            if any(match(new[0], part, {}) for _, part in places(rule[0])):
                count += 1
                heappush(waiting, (0, count, *rule))
            else:
                kept.append(rule)
        tree = _tree_of(kept + [new])
        rules = [(a, simplified(b, tree, order)) for a, b in kept] + [new]
        tree = _tree_of(rules)
        for rule in rules:
            for pair in _overlaps(new, rule):
                later(*pair)
            if rule != new:
                for pair in _overlaps(rule, new):
                    later(*pair)
            if monotonic() > end:
                raise _TooLong
        if not waiting:
            before, left = left, []
            for pair in before:
                later(*pair)
            if waiting and len(waiting) == len(before) and all((s, t) in before for _, _, s, t in waiting):
                raise _NoSimpler(before[0])
    if left:
        raise _NoSimpler(left[0])
    return _sorted(rules)


def _as_tree(t, names):
    if type(t) is int:
        return "name", names[t]
    return ("name", t[0]) if len(t) == 1 else ("call", t[0], *(_as_tree(part, names) for part in t[1:]))


def _text(pair, between):
    taken = {part[0] for side in pair for _, part in places(side)}
    names = [x for x in _LETTERS if x not in taken]
    return between.join(_write_term(_as_tree(side, names)) for side in pair)
