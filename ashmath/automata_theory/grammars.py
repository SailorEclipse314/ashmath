"""Context-free grammars: rules that make words, and trees that show how."""

import re
from itertools import islice, product

from ..graph_theory.trees import _Tree
from .words import _count, _in_order, _letters, _word

__all__ = ["Grammar", "ParseTree"]


class ParseTree(_Tree):
    """How a grammar makes a word: a variable, and what it becomes. Grammar.parse finds one.

    Parameters
    ----------
    symbol : str
        The variable, or a letter at an end.
    children : iterable of ParseTree, optional
        The trees below it, from left to right. A letter has none, and a variable that becomes the empty word has ().

    See Also
    --------
    Grammar : parse gives the tree of a word, and count_parses how many there are.
    Plot.draw : Draws it.

    Examples
    --------
    >>> tree = Grammar("S -> a S b | c").parse("acb")
    >>> tree
    S(a S(c) b)
    >>> tree.word(), tree.height(), tree.derivation()
    ('acb', 2, ['S', 'a S b', 'a c b'])
    >>> [child.symbol for child in tree.children]
    ['a', 'S', 'b']
    """

    __slots__ = {"symbol": "The variable, or the letter at an end.", "children": "The trees below it, as a tuple, or None "
                 "for a letter."}

    def __init__(self, symbol, children=None):
        self.symbol, self.children = symbol, None if children is None else tuple(children)

    def _ends(self):
        found, todo = [], [self]
        while todo:
            tree = todo.pop()
            if tree.children is None:
                found.append(tree.symbol)
            else:
                todo += tree.children[::-1]
        return found

    def word(self):
        """The word at the ends."""
        return _word(self._ends())

    def height(self):
        """How many rules there are at most on the way down."""
        return 0 if self.children is None else 1 + max((t.height() for t in self.children), default=0)

    def derivation(self):
        """The steps from the first variable to the word as texts. Each one uses a rule for the variable that is
        furthest to the left."""
        now, found = [self], [str(self.symbol)]
        while True:
            k = next((k for k, t in enumerate(now) if t.children is not None), None)
            if k is None:
                return found
            now[k:k + 1] = now[k].children
            found.append(_joined([t.symbol for t in now]))

    def graph(self):
        """The tree as a Graph. The vertices are (number, symbol)."""
        from ..graph_theory import Graph
        texts, places, edges = self._drawing()
        names = list(enumerate(texts))
        return Graph([(names[i], names[j]) for i, j in edges], on=names, places={x: (a, -b) for x, (a, b) in zip(names, places)})

    def _nodes(self):
        found, todo = {}, [((), self)]
        for way, tree in todo:
            found[way] = str(tree.symbol) if tree.children != () else f"{tree.symbol} → ε"
            todo += [(way + (i,), one) for i, one in enumerate(tree.children or ())]
        return found

    def _made_by(self):        # for saving plots
        return "ParseTree", (self.symbol,) if self.children is None else (self.symbol, self.children)

    def __eq__(self, other):
        return (self.symbol, self.children) == (other.symbol, other.children) if isinstance(other, ParseTree) \
            else NotImplemented

    def __hash__(self):
        return hash((self.symbol, self.children))

    def __repr__(self):
        if self.children is None:
            return _quoted(self.symbol)
        return f"{self.symbol}({' '.join(map(repr, self.children)) or 'ε'})"


class Grammar:
    """A context-free grammar: variables, and rules that say what each one can become.

    Parameters
    ----------
    rules : str, or dict
        One rule in each line, such as ``"S -> a S b | ε"``. What is on the left of a rule somewhere is a variable, and every
        other letter stands for itself. ``|`` is a choice, and ``ε`` or nothing at all is the word without letters. A name
        with several letters needs spaces around it. Quotes make a letter of what is in them: ``"|"`` or ``"if"``. A dict has a
        list of texts or of tuples for each variable.
    start : str, optional
        The variable to start with. Without it, it is that of the first rule.

    Raises
    ------
    ValueError
        If the rules can't be read, or start isn't a variable.

    See Also
    --------
    PushdownAutomaton : A machine for the same languages.
    RegularExpression, FiniteAutomaton : For the simpler, regular languages.

    Notes
    -----
    The language of the grammar is all words without variables that you can get from the start. A `parse` tree shows how. If a
    word has two trees, the grammar is ambiguous.

    Context-free languages have no quick answers for everything: no method can decide for every grammar if it is
    ambiguous, or if two of them have the same words. ambiguous_word and difference_word look at all words up to some
    length.

    ``g | h``, ``g + h`` and ``g & r`` are grammars for the words of any of both, for a word of g and then one of h, and
    for the words of g that also a `FiniteAutomaton` or `RegularExpression` r accepts.

    Examples
    --------
    >>> G = Grammar("S -> a S b | ε")
    >>> G.generates("aaabbb"), G.generates("aab")
    (True, False)
    >>> G.words(4)
    ['', 'ab', 'aabb', 'aaabbb']
    >>> G.parse("aabb").derivation()
    ['S', 'a S b', 'a a S b b', 'a a b b']
    >>> sums = Grammar("E -> E + E | E * E | x")
    >>> sums.count_parses("x+x*x"), sums.ambiguous_word(5)
    (2, 'x*x*x')
    >>> better = Grammar('''
    ...     Sum -> Sum + Product | Product
    ...     Product -> Product * Part | Part
    ...     Part -> ( Sum ) | x''')
    >>> better.count_parses("x+x*(x+x)"), better.ambiguous_word(7)
    (1, None)
    >>> (G & "aa(a|b)*").words(2)
    ['aabb', 'aaabbb']
    """

    __slots__ = {"rules": "All rules as pairs (variable, what it becomes), where the second one is a tuple.",
                 "start": "The variable to start with.", "variables": "All variables, as a tuple.",
                 "alphabet": "All letters, as a tuple.", "_known": ""}

    def __init__(self, rules, start=None):
        if isinstance(rules, str):
            given = _read(rules)
        elif hasattr(rules, "items"):
            names, given = set(rules), []
            for left, choices in rules.items():
                for right in [choices] if isinstance(choices, str) else choices:
                    given += [(left, body) for body in _bodies(right, names)] if isinstance(right, str) else [(left, tuple(right))]
        else:
            raise TypeError(f"rules are a text or a dict, not {type(rules).__name__}")
        if not given:
            raise ValueError("a grammar needs at least one rule")
        self._set(given, given[0][0] if start is None else start)

    def _set(self, rules, start, alphabet=()):
        self.rules, self.start, self._known = tuple(dict.fromkeys(rules)), start, {}
        self.variables = tuple(dict.fromkeys(left for left, _ in self.rules))
        if start not in self.variables:
            raise ValueError(f"{start!r} isn't a variable. It has no rule")
        names = set(self.variables)
        self.alphabet = tuple(_in_order(list(alphabet) + [x for _, body in self.rules for x in body if x not in names]))

    @classmethod
    def _of(cls, rules, start, alphabet=()):
        new = object.__new__(cls)
        rules = list(rules)
        if not any(left == start for left, _ in rules):        # a language without words: a rule that never ends
            rules.append((start, (start,)))
        new._set(rules, start, alphabet)
        return new

    def _by_left(self):
        if "left" not in self._known:
            found = {v: [] for v in self.variables}
            for left, body in self.rules:
                found[left].append(body)
            self._known["left"] = found
        return self._known["left"]

    def _empty_trees(self):
        """{variable: a tree without letters}, for the variables that can become the empty word."""
        if "empty" not in self._known:
            found, more = {}, True
            while more:
                more = False
                for left, body in self.rules:
                    if left not in found and all(x in found for x in body):
                        found[left] = ParseTree(left, tuple(found[x] for x in body))
                        more = True
            self._known["empty"] = found
        return self._known["empty"]

    # ----- words -----

    def _chart(self, word):
        """What each part of the word can come from, by Earley's method: {(variable, i, j): how it was found first}."""
        by_left, empty, n = self._by_left(), self._empty_trees(), len(word)
        done = {}                                              # (variable, i, j): (body, the first way to its last step)
        waiting = [{} for _ in range(n + 1)]                   # at place j: {variable: the steps that wait for it}
        steps = [{} for _ in range(n + 1)]                     # at place j: {(left, body, k, i): (step before, what it read)}
        steps[0].update(((self.start, body, 0, 0), None) for body in by_left[self.start])
        for j in range(n + 1):
            todo, asked = list(steps[j]), {self.start} if j == 0 else set()

            def add(step, before, read, at=j):
                if step not in steps[at]:
                    steps[at][step] = before, read
                    if at == j:
                        todo.append(step)
            for step in todo:
                left, body, k, i = step
                if k == len(body):
                    if (left, i, j) not in done:
                        done[left, i, j] = step
                        for other in list(waiting[i].get(left, ())):
                            add((other[0], other[1], other[2] + 1, other[3]), (other, i), (left, i, j))
                    continue
                x = body[k]
                if x in by_left:
                    waiting[j].setdefault(x, []).append(step)
                    if x not in asked:
                        asked.add(x)
                        for new in by_left[x]:
                            add((x, new, 0, j), None, None)
                    if x in empty:
                        add((left, body, k + 1, i), (step, j), empty[x])
                    elif (x, j, j) in done:
                        add((left, body, k + 1, i), (step, j), (x, j, j))
                elif j < n and word[j] == x:
                    add((left, body, k + 1, i), (step, j), x, j + 1)
        return done, steps

    def generates(self, word):
        """Can this word come from the start?"""
        word = _letters(word)
        return (self.start, 0, len(word)) in self._chart(word)[0]

    __contains__ = generates

    def parse(self, word):
        """A tree that shows how the word comes from the start, or None if it doesn't.

        It has symbol, children, word(), height(), derivation() with the steps as texts, and graph(). Plot.draw can show it."""
        word = _letters(word)
        done, steps = self._chart(word)
        trees = {}

        def build(key):
            """Each step was found from earlier ones, so this always ends."""
            todo = [key]
            while todo:
                key = todo[-1]
                if key in trees:
                    todo.pop()
                    continue
                parts, at, step = [], key[2], done[key]
                while step[2]:
                    (before, place), read = steps[at][step]
                    parts.append(ParseTree(read) if step[1][step[2] - 1] not in self._by_left() else read)
                    step, at = before, place
                missing = [p for p in parts if isinstance(p, tuple) and p not in trees]
                if missing:
                    todo += missing
                    continue
                trees[key] = ParseTree(key[0], tuple(trees[p] if isinstance(p, tuple) else p for p in parts[::-1]))
                todo.pop()
            return trees[key]
        start = self.start, 0, len(word)
        return build(start) if start in done else None

    def count_parses(self, word):
        """How many different trees the word has. It is inf if a variable can become itself on the way."""
        from ..calculus.series import inf
        word = _letters(word)
        done, _ = self._chart(word)
        if (self.start, 0, len(word)) not in done:
            return 0
        by_left = self._by_left()
        empty = self._empty_trees()
        ways, busy = {}, set()

        class Endless(Exception):
            pass

        def can(x, i, j):
            if x not in by_left:
                return j == i + 1 and word[i] == x
            return (x, i, j) in done or i == j and x in empty

        def rows(body, i, j):
            """The ways to split the part from i to j over the body, as lists of (variable, i, j)."""
            found = [(i, ())]
            for k, x in enumerate(body):
                last = k == len(body) - 1
                found = [(m, parts + ((x, at, m),)) for at, parts in found for m in ((j,) if last else range(at, j + 1))
                         if can(x, at, m)]
            return [parts for at, parts in found if at == j]

        def count(key):
            if key[0] not in by_left:
                return 1
            if key in busy:
                raise Endless
            if key not in ways:
                busy.add(key)
                total = 0
                for body in by_left[key[0]]:
                    for parts in rows(body, *key[1:]):
                        product_of = 1
                        for part in parts:
                            product_of *= count(part)
                        total += product_of
                busy.discard(key)
                ways[key] = total
            return ways[key]
        # Earley only looks at what can come up, so a part may be missing in done that isn't needed anyway.
        try:
            return count((self.start, 0, len(word)))
        except Endless:
            return inf

    def _sets(self):
        """A function that gives all words of one length from a variable of Chomsky's form."""
        form = self.chomsky_normal_form()
        by_left, known = form._by_left(), {}

        def words(v, n):
            if (v, n) not in known:
                found = set()
                for body in by_left[v]:
                    if len(body) < 2:
                        if len(body) == n:
                            found.add(body)
                    else:
                        for k in range(1, n):
                            first = words(body[0], k)
                            if first:
                                found.update(a + b for a, b in product(first, words(body[1], n - k)))
                known[v, n] = found
            return known[v, n]
        return lambda n: words(form.start, n)

    def _all_words(self):
        """All words, the short ones first."""
        longest = self._longest()
        if longest is None:
            return
        words, n = self._sets(), 0
        while longest < 0 or n <= longest:
            yield from map(_word, _in_order(words(n)))
            n += 1

    def words(self, count=10):
        """The first words of the language as a list, the short ones first. count=None gives all of them, if there are
        finitely many."""
        if count is None and not self.is_finite():
            raise ValueError("there are infinitely many words, so say how many you want")
        return list(islice(self._all_words(), None if count is None else _count(count, "count")))

    def count_words(self, length):
        """How many different words of this length there are."""
        return len(self._sets()(_count(length, "length")))

    def ambiguous_word(self, length=8):
        """The first word with up to this many letters that has more than one tree, or None if there is none."""
        words = self._sets()
        for n in range(_count(length, "length") + 1):
            for word in _in_order(words(n)):
                if self.count_parses(word) != 1:
                    return _word(word)
        return None

    def difference_word(self, other, length=8):
        """The first word with up to this many letters that only one of two grammars has, or None if there is none."""
        if not isinstance(other, Grammar):
            raise TypeError(f"this needs a Grammar, not {type(other).__name__}")
        one, two = self._sets(), other._sets()
        for n in range(_count(length, "length") + 1):
            only = one(n) ^ two(n)
            if only:
                return _word(_in_order(only)[0])
        return None

    def is_empty(self):
        """Does it have no word at all?"""
        return self._longest() is None

    def is_finite(self):
        """Does it have only finitely many words?"""
        return self._longest() is None or self._longest() >= 0

    def _longest(self):
        """The length of the longest word, None if there are no words, and -1 if there are infinitely many."""
        if "longest" not in self._known:
            form = self.chomsky_normal_form()
            by_left, lengths = form._by_left(), {}

            def longest(v):
                if v not in lengths:
                    lengths[v] = -1                            # if it comes up again below itself, there is no end
                    found = [len(body) if len(body) < 2 else (longest(body[0]), longest(body[1])) for body in by_left[v]]
                    ends = [x if isinstance(x, int) else -1 if -1 in x else sum(x) for x in found]
                    lengths[v] = -1 if -1 in ends else max(ends)
                return lengths[v]
            empty = form.rules == ((form.start, (form.start,)),)
            self._known["longest"] = None if empty else longest(form.start)
        return self._known["longest"]

    # ----- other forms -----

    def trim(self):
        """Without the variables that make no word, and those that can't come up."""
        good, more = set(), True
        names = set(self.variables)
        while more:
            more = False
            for left, body in self.rules:
                if left not in good and all(x in good or x not in names for x in body):
                    good.add(left)
                    more = True
        rules = [(left, body) for left, body in self.rules if left in good and all(x in good or x not in names for x in body)]
        seen, todo = {self.start}, [self.start]
        by_left = {}
        for left, body in rules:
            by_left.setdefault(left, []).append(body)
        for v in todo:
            for body in by_left.get(v, ()):
                for x in body:
                    if x in names and x not in seen:
                        seen.add(x)
                        todo.append(x)
        return Grammar._of([rule for rule in rules if rule[0] in seen], self.start, self.alphabet)

    def _new_names(self):
        taken = set(self.variables) | set(self.alphabet)

        def new(name):
            k = 1
            while f"{name}{k}" in taken:
                k += 1
            taken.add(f"{name}{k}")
            return f"{name}{k}"
        return new

    def chomsky_normal_form(self):
        """A grammar for the same words where each rule gives two variables or one letter. Only the start can become the empty word,
        and then it is on no right side."""
        small, new = self.trim(), self._new_names()
        if small.rules == ((self.start, (self.start,)),):
            return small
        empty, names, letters, start = set(small._empty_trees()), set(small.variables), {}, self.start
        rules = []
        for left, body in small.rules:
            if len(body) > 1:                                  # letters get variables of their own
                for x in body:
                    if x not in names and x not in letters:
                        letters[x] = new("T")
                body = tuple(letters.get(x, x) for x in body)
            while len(body) > 2:
                rest = new("X")
                rules.append((left, (body[0], rest)))
                if all(x in empty for x in body[1:]):
                    empty.add(rest)
                left, body = rest, body[1:]
            rules.append((left, body))
        rules += [(name, (x,)) for x, name in letters.items()]
        if start in empty and any(start in body for _, body in rules):
            start = new(str(start))
            rules.insert(0, (start, (self.start,)))
            empty.add(start)
        names = {left for left, _ in rules}
        short = {}                                             # without the empty word: one of two may be left out
        for left, body in rules:
            some = short.setdefault(left, {})
            if body:
                some[body] = None
            if len(body) == 2:
                some.update({(b,): None for a, b in (body, body[::-1]) if a in empty})
        found = []
        for v in short:                                        # a rule that gives one variable takes over its rules
            seen, todo = {v}, [v]
            for u in todo:
                for body in short[u]:
                    if len(body) == 1 and body[0] in names:
                        if body[0] not in seen:
                            seen.add(body[0])
                            todo.append(body[0])
                    else:
                        found.append((v, body))
        if start in empty:
            found.append((start, ()))
        left = set(names)
        while True:                                            # a variable for only the empty word has no rule anymore
            found = [rule for rule in found if all(x in left or x not in names for x in rule[1])]
            if {v for v, _ in found} == left:
                break
            left = {v for v, _ in found}
        return Grammar._of(found, start, self.alphabet).trim()

    def first(self):
        """{variable: the letters that its words can start with}, and "" if it can become the empty word."""
        found, more = {v: set() for v in self.variables}, True
        while more:
            more = False
            for left, body in self.rules:
                new = self._first_of(body, found)
                if not new <= found[left]:
                    found[left] |= new
                    more = True
        return found

    def _first_of(self, body, first):
        found = set()
        for x in body:
            if x not in first:
                return found | {x}
            found |= first[x] - {""}
            if "" not in first[x]:
                return found
        return found | {""}

    def follow(self):
        """{variable: the letters that can come right after it}, and "" if it can be at the end."""
        first, found, more = self.first(), {v: set() for v in self.variables}, True
        found[self.start].add("")
        while more:
            more = False
            for left, body in self.rules:
                for k, x in enumerate(body):
                    if x in found:
                        new = self._first_of(body[k + 1:], first)
                        new = new - {""} | (found[left] if "" in new else set())
                        if not new <= found[x]:
                            found[x] |= new
                            more = True
        return found

    def is_ll1(self):
        """Is the next letter always enough to know which rule to use?"""
        first, follow = self.first(), self.follow()
        for v, bodies in self._by_left().items():
            seen = set()
            for body in bodies:
                starts = self._first_of(body, first)
                starts = starts - {""} | (follow[v] if "" in starts else set())
                if starts & seen:
                    return False
                seen |= starts
        return True

    def automaton(self):
        """A `FiniteAutomaton` for the same words. Each rule must have at most one variable, always at the end of it.
        Otherwise it raises a ValueError, even if the language is regular."""
        from .finite import FiniteAutomaton
        names, moves, count = {v: i for i, v in enumerate(self.variables)}, [], len(self.variables) + 1
        end = count - 1
        for left, body in self.rules:
            if any(x in names for x in body[:-1]):
                raise ValueError(f"the rule {left} -> {_joined(body)} has a variable that isn't at its end")
            at = names[left]
            letters, to = (body[:-1], names[body[-1]]) if body and body[-1] in names else (body, end)
            for a in letters[:-1]:
                moves.append((at, a, count))
                at, count = count, count + 1
            moves.append((at, letters[-1] if letters else "", to))
        return FiniteAutomaton._of(count, self.alphabet, moves, [names[self.start]], [end])

    def pushdown(self):
        """A `PushdownAutomaton` for the same words. It has one state and keeps on its stack what must still come."""
        from .pushdown import PushdownAutomaton
        moves = [("q", "", left, "q", body) for left, body in self.rules] + [("q", a, a, "q", ()) for a in self.alphabet]
        return PushdownAutomaton(moves, "q", bottom=self.start)

    # ----- new languages -----

    def _renamed(self, taken):
        """The rules and the start with other names for the variables that are taken."""
        names = {}
        for v in self.variables:
            name = v
            while name in taken:
                name = f"{name}'"
            names[v] = name
            taken.add(name)
        return [(names[left], tuple(names.get(x, x) for x in body)) for left, body in self.rules], names[self.start]

    def _joined_with(self, other, bodies):
        if not isinstance(other, Grammar):
            return NotImplemented
        taken = set(self.alphabet) | set(other.alphabet)
        start = "S"
        while start in taken:
            start += "'"
        taken.add(start)
        (one, first), (two, second) = self._renamed(taken), other._renamed(taken)
        return Grammar._of([(start, body) for body in bodies(first, second)] + one + two, start,
                           self.alphabet + other.alphabet)

    def __or__(self, other):
        return self._joined_with(other, lambda a, b: [(a,), (b,)])

    def __add__(self, other):
        return self._joined_with(other, lambda a, b: [(a, b)])

    def star(self):
        """Any number of these words one after the other, also none."""
        start = self._new_names()("S")
        return Grammar._of([(start, (self.start, start)), (start, ())] + list(self.rules), start, self.alphabet)

    def reverse(self):
        """The words read backward."""
        return Grammar._of([(left, body[::-1]) for left, body in self.rules], self.start, self.alphabet)

    def __and__(self, other):
        from .finite import _automaton
        other = _automaton(other)
        if other is None:
            return NotImplemented
        form, (table, accept) = self.chomsky_normal_form(), other._smallest()
        place, n = {a: k for k, a in enumerate(other.alphabet)}, len(table)
        ends = {}                                              # {(variable, i): where the automaton can get to with its words}
        rules, more = {}, True
        while more:
            more = False
            for left, body in form.rules:
                for i in range(n):
                    if len(body) == 1:
                        found = [(table[i][place[body[0]]], body)] if body[0] in place else []
                    elif body:
                        found = [(k, ((body[0], i, j), (body[1], j, k))) for j in ends.get((body[0], i), ())
                                 for k in ends.get((body[1], j), ())]
                    else:
                        found = []
                    for k, new in list(found):
                        if ((left, i, k), new) not in rules:
                            rules[(left, i, k), new] = None
                            ends.setdefault((left, i), set()).add(k)
                            more = True
        names, taken = {}, set(self.alphabet) | {"S"}

        def name(x):
            if x not in names:
                new, k = str(x[0]), 0
                while new in taken:
                    k += 1
                    new = f"{x[0]}{k}"
                names[x] = new
                taken.add(new)
            return names[x]
        start = "S" if "S" not in self.alphabet else self._new_names()("S")
        found = [(start, (name((form.start, 0, k)),)) for k in range(n) if accept[k] and k in ends.get((form.start, 0), ())]
        if (form.start, ()) in form.rules and accept[0]:
            found.append((start, ()))
        found += [(name(left), body if len(body) == 1 else tuple(map(name, body))) for left, body in rules]
        return Grammar._of(found, start, self.alphabet).trim()

    def __str__(self):
        lines = []
        for v, bodies in sorted(self._by_left().items(), key=lambda x: x[0] != self.start):      # the start comes first
            lines.append(f"{v} -> " + " | ".join(_joined(body, self.variables) for body in bodies))
        return "\n".join(lines)

    def __repr__(self):
        return f"<grammar with {len(self.variables)} variables and {len(self.rules)} rules>"


def _quoted(x):
    x = str(x)
    return f'"{x}"' if len(x) != 1 or x in "|ε\"' " else x


def _joined(body, variables=()):
    return " ".join(str(x) if x in variables else _quoted(x) if variables else str(x) for x in body) or "ε"


def _read(text):
    lines = [line for line in re.split(r"[\n;]", text) if line.strip()]
    parts = []
    for line in lines:
        left, arrow, right = re.sub("→|::=", "->", line).partition("->")
        if not arrow and "|" in line and line.lstrip().startswith("|") and parts:       # more choices for the last one
            parts[-1][1] += line
            continue
        if not arrow or len(left.split()) != 1:
            raise ValueError(f"{line.strip()!r} isn't a rule such as S -> a S b | ε")
        parts.append([left.strip(), right])
    names = {left for left, _ in parts}
    return [(left, body) for left, right in parts for body in _bodies(right, names)]


def _bodies(text, names):
    """The choices on the right side of a rule."""
    bodies = [[]]
    for quoted, single, piece in re.findall(r'"([^"]*)"|\'([^\']*)\'|(\||[^\s|"\']+)', text):
        letter = quoted or single
        if letter:
            if letter in names:
                raise ValueError(f"{letter!r} is a variable and also a letter")
            bodies[-1].append(letter)
        elif piece == "|":
            bodies.append([])
        elif piece in names:
            bodies[-1].append(piece)
        else:
            bodies[-1] += [c for c in piece if c != "ε"]
    return [tuple(body) for body in bodies]
