"""Inequalities between numbers that belong to things, and properties that follow from others."""

from itertools import combinations

from ..core.fraction import Fraction
from .conjecture import Conjecture, exact

__all__ = ["conjecture_bounds", "conjecture_rules"]

# So many times each of the other numbers can be in a bound.
_FACTORS = sorted({Fraction(p, q) for p in range(-4, 5) for q in (1, 2, 3)} | {Fraction(0)}, key=lambda f: (f.denominator, abs(f), f < 0))


def _asking(of):
    """{name: function} from a dict, or from the names of methods."""
    if isinstance(of, str):
        of = [of]
    if not isinstance(of, dict):
        for name in of:
            if not isinstance(name, str):
                raise TypeError("give a dict {name: function}, or a list of names of methods")
        of = {name: _method(name) for name in of}
    return dict(of)


def _method(name):
    def ask(thing):
        value = getattr(thing, name)
        return value() if callable(value) else value
    return ask


class _Bound:
    """target <= (or >= or =) the sum of factor times number, and a constant."""

    def __init__(self, target, sign, parts, constant, ask):
        self.target, self.sign, self.parts, self.constant, self.ask = target, sign, parts, constant, ask

    def side(self, row):
        return sum((f * _worth(row, names) for names, f in self.parts), self.constant)

    def fits(self, row):
        here, there = row[self.target], self.side(row)
        return here == there if self.sign == "=" else here <= there if self.sign == "<=" else here >= there

    def __call__(self, thing):
        needed = {self.target}.union(*(names for names, _ in self.parts))
        return self.fits({name: exact(self.ask[name](thing), name) for name in needed})

    def simplicity(self):
        """Small for those that are easy to read."""
        numbers = [f for _, f in self.parts] + [self.constant]
        return sum(len(names) for names, _ in self.parts), sum(f.denominator - 1 + abs(f) for f in numbers), len([f for f in numbers if f < 0])

    def __str__(self):
        text = ""
        for names, f in sorted(self.parts, key=lambda part: part[1] < 0) + [((), self.constant)] * bool(self.constant or not self.parts):
            name = "*".join(names) if len(set(names)) == len(names) else f"{names[0]}**2"
            p, q = abs(f.numerator), f.denominator
            part = (name if p == 1 else f"{p}*{name}") + (f"/{q}" if q > 1 else "") if name else f"{p}/{q}" if q > 1 else str(p)
            text += (" - " if f < 0 else " + ") + part if text else ("-" if f < 0 else "") + part
        return f"{self.target} {self.sign} {text}"


def _worth(row, names):
    value = Fraction(1)
    for name in names:
        value *= row[name]
    return value


def _solved(rows, right):
    """The numbers x with the sum of row[k]*x[k] = right for all rows, or None if there are none or more than one."""
    table = [list(row) + [value] for row, value in zip(rows, right)]
    n, done = len(rows[0]), 0
    for k in range(n):
        pivot = next((i for i in range(done, len(table)) if table[i][k]), None)
        if pivot is None:
            return None
        table[done], table[pivot] = table[pivot], table[done]
        head = table[done][k]
        table[done] = [v / head for v in table[done]]
        for i, row in enumerate(table):
            if i != done and row[k]:
                table[i] = [v - row[k] * w for v, w in zip(row, table[done])]
        done += 1
    return None if any(row[n] for row in table[done:]) else [row[n] for row in table[:n]]


def _equations(target, rows, terms, ask):
    """An equation that holds in all rows, with as few terms as possible."""
    distinct = list({tuple(sorted(row.items())): row for row in rows}.values())
    for count in range(len(terms) + 1):
        for some in combinations(terms, min(count, len(terms))):
            if len(distinct) < count + 2:             # any numbers would fit
                return None
            found = _solved([[_worth(row, names) for names in some] + [Fraction(1)] for row in distinct], [row[target] for row in distinct])
            if found and all(found[:-1]) and max(f.denominator for f in found) <= 60:
                return _Bound(target, "=", list(zip(some, found)), found[-1], ask)
    return None


def _candidates(target, sign, rows, terms, ask):
    """Bounds with one or two terms that are as sharp as they can be: at least one thing is on the line, and mostly more."""
    turn = 1 if sign == "<=" else -1
    distinct = {}
    for row in rows:                                  # only the largest target for each value of the others matters
        key = tuple(_worth(row, names) for names in terms)
        if key not in distinct or turn * row[target] > turn * distinct[key]:
            distinct[key] = row[target]
    points = list(distinct.items())
    found = []
    for count in (0, 1, 2):
        for some in combinations(range(len(terms)), count):
            best = {}
            for key, value in points:
                small = tuple(key[k] for k in some)
                if small not in best or turn * value > turn * best[small]:
                    best[small] = value
            for factors in _choices(count):
                gaps = [value - sum(f * v for f, v in zip(factors, small)) for small, value in best.items()]
                constant = max(gaps) if turn > 0 else min(gaps)
                if constant.denominator <= 6 and (gaps.count(constant) > count or count == 0):
                    found.append(_Bound(target, sign, [(terms[k], f) for k, f in zip(some, factors)], constant, ask))
    return found


def _choices(count):
    factors = [f for f in _FACTORS if f]
    if count == 2:
        few = [f for f in factors if f.denominator < 3 and abs(f) <= 2]
        return [(a, b) for a in few for b in few]
    return [(f,) for f in factors] if count else [()]


def conjecture_bounds(things, target, others, more=(), known=(), products=False, count=10):
    """Guess inequalities between numbers that belong to things, such as "in a graph, the independence number is at most the vertices minus the matching number".

    Parameters
    ----------
    things : iterable
        The examples, such as many graphs.
    target : str or dict
        The number to find bounds for: the name of a method of the things, such as ``"diameter"``, or ``{name: function}``.
    others : list of str or dict
        The numbers that can be in the bounds, given in the same way. All must be whole numbers or exact fractions.
    more : iterable, optional
        Things to look for counterexamples in. Each one that it finds becomes an example, and the guessing starts again.
    known : list of Conjecture, optional
        Bounds that you know already. Only what says more than these for at least one of the things is given.
    products : bool, optional
        If True, products of two of the others and their squares can be in the bounds too.
    count : int, optional
        How many bounds to give at most in each direction.

    Returns
    -------
    list of Conjecture
        First an equation, if there is one, and otherwise upper and then lower bounds. Those that are sharp for the most things come first.
        ``examples`` has the things where the two sides are equal.

    Raises
    ------
    ValueError
        If there are no things, or a number isn't exact.

    See Also
    --------
    conjecture_rules : The same for properties that are true or false.
    Conjecture.test : Tries a bound on more things.
    Graph.all : All graphs with a few vertices.

    Notes
    -----
    It only guesses, so all of them are open. Some are known theorems, some are easy, and with too few examples some are false. Large
    or odd things are the best ones for ``more``.

    A bound is kept if it is the best one for at least one of the things. This idea is from the program Graffiti of Siemion Fajtlowicz, whose
    guesses about graphs became the subject of many papers.

    Examples
    --------
    In a connected planar graph, vertices, edges and faces hang together, as Euler found:

    >>> graphs = [g for n in (3, 4, 5) for g in Graph.all(n, connected=True) if g.is_planar()]
    >>> faces, edges = {"faces": lambda g: len(g.faces())}, lambda g: len(g.edges())
    >>> conjecture_bounds(graphs, faces, {"vertices": len, "edges": edges})
    [<open: faces = edges - vertices + 2>]

    Bounds for the number of colors that a graph needs:

    >>> graphs = [g for n in (2, 3, 4, 5) for g in Graph.all(n, connected=True)]
    >>> for c in conjecture_bounds(graphs, "chromatic_number", {"clique": Graph.clique_number, "largest degree": lambda g: max(g.degrees().values())}):
    ...     print(c.statement)
    chromatic_number <= clique - largest degree/2 + 2
    chromatic_number <= largest degree + 1
    chromatic_number >= clique

    The first one is false for a star with many points. With that as one more example, it is gone:

    >>> found = conjecture_bounds(graphs, "chromatic_number", {"clique": Graph.clique_number, "largest degree": lambda g: max(g.degrees().values())},
    ...                           more=[Graph.star(9), Graph.cycle(7), Graph.petersen(), Graph.wheel(6)])
    >>> [c.statement for c in found][:1]
    ['chromatic_number <= largest degree + 1']
    """
    target, others = _asking(target), _asking(others)
    if len(target) != 1:
        raise ValueError("give one target")
    (goal, ask_goal), = target.items()
    if goal in others:
        raise ValueError(f"{goal} can't be the target and one of the others")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a whole number from 1")
    ask = {goal: ask_goal, **others}

    def row(thing):
        return {name: exact(f(thing), name) for name, f in ask.items()}
    things = list(things)
    if not things:
        raise ValueError("there are no things to look at")
    rows, more = [row(thing) for thing in things], [(thing, row(thing)) for thing in more]
    terms = [(name,) for name in others]
    if products:
        terms += [(a, b) for k, a in enumerate(others) for b in list(others)[k:]]
    while True:
        found = _guessed(goal, rows, terms, ask, [c._holds for c in known if isinstance(c._holds, _Bound)], count)
        # one new example for each wrong guess
        wrong = {id(thing): (thing, r) for b in found for thing, r in [next(((t, r) for t, r in more if not b.fits(r)), (None, None))] if r}
        if not wrong:
            break
        things += [thing for thing, _ in wrong.values()]
        rows += [r for _, r in wrong.values()]
    everything = list(zip(things, rows)) + [pair for pair in more if not any(pair[0] is thing for thing in things)]
    return [Conjecture._make(str(b), b, len(everything), [t for t, r in everything if r[goal] == b.side(r)] if b.sign != "=" else (),
                             data="Both sides are equal for") for b in found]


def _guessed(goal, rows, terms, ask, known, count):
    equation = _equations(goal, rows, terms, ask)
    if equation:
        return [equation] * all(k.target != goal or str(k) != str(equation) for k in known)
    found = []
    for sign in ("<=", ">="):
        turn = 1 if sign == "<=" else -1
        best = [None] * len(rows)                     # the sharpest side so far for each thing
        for b in known:
            if b.target == goal and b.sign in (sign, "=") and all(names_ in r for names, _ in b.parts for names_ in names for r in rows[:1]):
                best = [side if old is None or turn * side < turn * old else old for old, side in zip(best, map(b.side, rows))]
        some = []
        for b in _candidates(goal, sign, rows, terms, ask):
            sides = [b.side(r) for r in rows]
            some.append((-sum(side == r[goal] for side, r in zip(sides, rows)), b.simplicity(), str(b), b, sides))
        some.sort(key=lambda s: s[:3])
        kept = 0
        for _, _, _, b, sides in some:
            better = [k for k, side in enumerate(sides) if best[k] is None or turn * side < turn * best[k]]
            if not better or not any(sides[k] == rows[k][goal] for k in better):
                continue
            best = [side if old is None or turn * side < turn * old else old for old, side in zip(best, sides)]
            found.append(b)
            kept += 1
            if kept == count:
                break
    return found


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

class _Rule:
    """All things with these properties have those too, or no thing has all of these."""

    def __init__(self, given, then, ask):
        self.given, self.then, self.ask = given, then, ask

    def __call__(self, thing):
        if not all(self.ask[name](thing) for name in self.given):
            return True
        return self.then is not None and all(self.ask[name](thing) for name in self.then)

    def __str__(self):
        if self.then is None:
            return f"never {' and '.join(self.given)}"
        if not self.given:
            return f"always {' and '.join(self.then)}"
        return f"{' and '.join(self.given)} -> {' and '.join(self.then)}"


def conjecture_rules(things, properties, more=(), known=()):
    """Guess which properties of things follow from others, such as "a tree is bipartite".

    Parameters
    ----------
    things : iterable
        The examples, such as many graphs, or numbers.
    properties : list of str or dict
        The names of methods that say yes or no, such as ``"is_tree"``, or ``{name: function}``. At most 12.
    more : iterable, optional
        Things to look for counterexamples in. Each one that it finds becomes an example, and the guessing starts again.
    known : list of Conjecture, optional
        Rules that you know already. What follows from them is left out.

    Returns
    -------
    list of Conjecture
        Rules like ``"p and q -> r"``, or ``"never p and q"`` if nothing has both. ``examples`` has the things that a rule says something about.
        All rules that hold for the things follow from these.

    Raises
    ------
    ValueError
        If there are no things, or too many properties.

    See Also
    --------
    conjecture_bounds : The same for numbers.
    Proposition : Statements with "and" and "if".

    Notes
    -----
    It only guesses, so all of them are open. A rule that follows from the others isn't given, so there are few of them. That is the basis of Duquenne and
    Guigues from formal concept analysis, with each condition made as short as possible.

    Examples
    --------
    >>> graphs = [g for n in (1, 2, 3, 4, 5) for g in Graph.all(n)]
    >>> for c in conjecture_rules(graphs, ["is_tree", "is_forest", "is_connected", "is_bipartite", "is_planar"]):
    ...     print(c.statement, "|", len(c.examples))
    is_bipartite -> is_planar | 26
    is_forest -> is_bipartite | 22
    is_tree -> is_forest and is_connected | 8
    is_forest and is_connected -> is_tree | 8

    The first one is only true for small graphs:

    >>> conjecture_rules(graphs, ["is_bipartite", "is_planar"], more=Graph.all(6))
    []

    Numbers from 1 to 500:

    >>> conjecture_rules(range(1, 501), {"prime": isprime, "even": lambda n: n % 2 == 0, "above 2": lambda n: n > 2})
    [<open: never prime and even and above 2>]
    """
    ask = _asking(properties)
    names = list(ask)
    if not 1 <= len(names) <= 12:
        raise ValueError("give 1 to 12 properties")
    things = list(things)
    if not things:
        raise ValueError("there are no things to look at")

    def bits(thing):
        return sum(1 << k for k, name in enumerate(names) if ask[name](thing))
    rows, more = [bits(thing) for thing in things], [(thing, bits(thing)) for thing in more]
    never, before = (2 << len(names)) - 1, []          # with one more bit, for "this can't be"
    for c in known:
        rule = c._holds
        if isinstance(rule, _Rule) and set(rule.given) | set(rule.then or ()) <= set(names):
            before.append((_as_bits(rule.given, names), never if rule.then is None else _as_bits(rule.then, names)))
    while True:
        rules = _basis(set(rows), len(names), before)
        wrong = {}
        for given, then in rules:
            for thing, row in more:
                if not given & ~row and then & ~row:
                    wrong[row] = thing
                    break
        if not wrong:
            break
        things += wrong.values()
        rows += wrong
    everything = list(zip(things, rows)) + [pair for pair in more if not any(pair[0] is thing for thing in things)]
    found = []
    for given, then in rules:
        fitting = [thing for thing, row in everything if not given & ~row]
        rule = _Rule([name for k, name in enumerate(names) if given >> k & 1],
                     None if then == never else [name for k, name in enumerate(names) if (then & ~given) >> k & 1], ask)
        found.append(Conjecture._make(str(rule), rule, len(everything), fitting, data="It is about"))
    return sorted(found, key=lambda c: (c._holds.then is None, len(c._holds.given), -len(c.examples)))


def _as_bits(some, names):
    return sum(1 << names.index(name) for name in some)


def _closed_under(bits, rules):
    """With everything that the rules give."""
    while True:
        new = bits
        for given, then in rules:
            if not given & ~new:
                new |= then
        if new == bits:
            return bits
        bits = new


def _basis(rows, n, known):
    """As few rules (given, then) as possible, from which all that hold in the rows follow. Rows and rules are the bits of numbers.

    If no row has all that is given, then has all n bits and one more."""
    full, rules = (2 << n) - 1, []

    def closure(bits):
        found = full
        for row in rows:
            if not bits & ~row:
                found &= row
        return found
    # Sets in order of size: one that isn't closed, though all rules so far keep it, needs a new rule.
    for bits in sorted(range(1 << n), key=lambda b: (bin(b).count("1"), b)):
        if _closed_under(bits, known + rules) == bits and closure(bits) != bits:
            rules.append((bits, closure(bits)))
    short = []
    for k, (given, then) in enumerate(rules):         # leave out conditions that the others give anyway
        for i in range(n):
            less = given & ~(1 << i)
            if less != given and closure(less) == then:
                given = less
        short.append((given, then))
    needed = list(short)
    for rule in sorted(short, key=lambda r: -bin(r[0]).count("1")):
        rest = [r for r in needed if r is not rule]
        if not rule[1] & ~_closed_under(rule[0], known + rest):
            needed = rest
    # and what comes from the other rules needn't be said again
    found = []
    for rule in needed:
        given, then = rule
        for i in range(n):
            less = then & ~(1 << i)
            if less != then and not given >> i & 1 and then != full:
                rest = [(g, t) for g, t in found + needed[len(found) + 1:]]
                if not then & ~_closed_under(given, known + rest + [(given, less)]):
                    then = less
        found.append((given, then))
    return found
