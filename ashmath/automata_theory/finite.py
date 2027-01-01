"""Finite automata: machines that read a word letter by letter, and only remember which state they are in."""

from itertools import islice

from ..core.fraction import Fraction
from ..logic.relations import _bits
from .words import _count, _in_order, _letters, _Machine, _states, _word

__all__ = ["FiniteAutomaton"]


class FiniteAutomaton(_Machine):
    """A finite automaton: states, and arrows with letters that lead from one state to another.

    Parameters
    ----------
    transitions : dict or iterable of tuples
        ``{(state, letter): next_state}``, or a list of (state, letter, next_state). In a dict, a set or list of next
        states means that each of them is possible. The letter "" is a step that reads nothing. States and letters can
        be anything that can be in a set.
    start : state, or set of states
        Where it starts.
    accept : iterable of states
        The states in which a word may end. A state that is alone needs no list.
    alphabet : iterable, optional
        All letters. It is only needed for those that no transition has.

    Raises
    ------
    ValueError
        If a transition has a letter that isn't in alphabet.

    See Also
    --------
    RegularExpression : The same languages as short texts.
    Grammar : More languages, such as brackets that fit.
    DirectedGraph : graph() gives the states as one.
    Plot.draw : Draws it, with a second ring around the accepting states.

    Notes
    -----
    A word is a text or a list of letters. The automaton accepts it if some way through the arrows, with these letters,
    ends in an accepting state. If no arrow fits, that way ends. The accepted words are its language.

    With a and b for automata, ``a | b``, ``a & b``, ``a - b`` and ``a ^ b`` accept the words of any, of both, of only a,
    and of exactly one. ``~a`` accepts all others, ``a + b`` a word of a and then one of b, and ``a <= b`` asks if b has
    all words of a. The other one can also be a `RegularExpression`, or its text.

    An automaton that comes from another one has the numbers 0, 1, 2, ... as states.

    Other ways to make one: FiniteAutomaton.from_words(words), containing(word, alphabet) and divisible_by(n, base).

    Examples
    --------
    >>> even = FiniteAutomaton({("even", "a"): "odd", ("odd", "a"): "even", ("even", "b"): "even", ("odd", "b"): "odd"},
    ...                        start="even", accept="even")          # an even number of a's
    >>> even.accepts("abba"), even.accepts("ab")
    (True, False)
    >>> even.words(6)
    ['', 'b', 'aa', 'bb', 'aab', 'aba']
    >>> even.regex()
    RegularExpression('(b|ab*a)*')
    >>> (even & "a*").words(4)
    ['', 'aa', 'aaaa', 'aaaaaa']
    >>> third = FiniteAutomaton([(0, "a", 0), (0, "b", 0), (0, "a", 1), (1, "a", 2), (1, "b", 2),
    ...                          (2, "a", 3), (2, "b", 3)], start=0, accept=3)      # the third letter from the end is a
    >>> third.is_deterministic(), len(third.states), len(third.minimal().states)
    (False, 4, 8)
    """

    __slots__ = {"states": "All states, as a tuple.", "alphabet": "All letters, as a tuple.", "start": "The set of states "
                 "where it can start.", "accept": "The set of accepting states.", "_place": "", "_moves": "", "_free": "",
                 "_known": ""}

    def __init__(self, transitions, start, accept, alphabet=None):
        given = []
        if hasattr(transitions, "items"):
            for key, to in transitions.items():
                if not isinstance(key, tuple) or len(key) != 2:
                    raise ValueError(f"{key!r} must be a pair (state, letter)")
                given += [(*key, q) for q in _states(to)]
        else:
            for item in transitions:
                if len(tuple(item)) != 3:
                    raise ValueError(f"{item!r} must be (state, letter, next state)")
                given.append(tuple(item))
        start, accept = _states(start), [accept] if isinstance(accept, (str, tuple, int)) else list(accept)
        states = dict.fromkeys(start)
        for p, _, q in given:
            states[p] = states[q] = None
        states.update(dict.fromkeys(accept))
        letters = [a for _, a, _ in given if a != ""]
        if alphabet is not None:
            alphabet = list(dict.fromkeys(alphabet))
            if not set(letters) <= set(alphabet):
                raise ValueError(f"{next(a for a in letters if a not in alphabet)!r} isn't in the alphabet")
        self._set(states, _in_order(letters) if alphabet is None else alphabet)
        for p, a, q in given:
            i, j = self._place[p], self._place[q]
            if a == "":
                self._free[i] |= 1 << j
            else:
                self._moves[a][i] |= 1 << j
        self._close()
        self.start, self.accept = frozenset(start), frozenset(accept)

    def _set(self, states, alphabet):
        self.states, self.alphabet = tuple(states), tuple(alphabet)
        if "" in self.alphabet:
            raise ValueError('"" can\'t be in the alphabet. It means that nothing is read')
        self._place = {x: i for i, x in enumerate(self.states)}
        self._moves = {a: [0] * len(self.states) for a in self.alphabet}
        self._free = [0] * len(self.states)                # where steps that read nothing lead
        self._known = {}

    def _close(self):
        """Follow the steps that read nothing as far as they go. Each state then leads to itself too."""
        closed = []
        for i in range(len(self.states)):
            seen, todo = 1 << i, 1 << i
            while todo:
                new = 0
                for j in _bits(todo):
                    new |= self._free[j]
                todo = new & ~seen
                seen |= todo
            closed.append(seen)
        self._known["closed"] = closed

    @classmethod
    def _of(cls, count, alphabet, moves, start, accept):
        """States 0, 1, ..., with moves as (state, letter, next state)."""
        new = object.__new__(cls)
        new._set(range(count), alphabet)
        for i, a, j in moves:
            if a == "":
                new._free[i] |= 1 << j
            else:
                new._moves[a][i] |= 1 << j
        new._close()
        new.start, new.accept = frozenset(start), frozenset(accept)
        return new

    @classmethod
    def _from_table(cls, table, accept, alphabet):
        """A complete deterministic one that starts in state 0."""
        return cls._of(len(table), alphabet, [(i, a, j) for i, row in enumerate(table) for a, j in zip(alphabet, row)],
                       [0], [i for i in range(len(table)) if accept[i]])

    # ----- ways to make one -----

    @classmethod
    def from_words(cls, words, alphabet=None):
        """The smallest complete automaton that accepts exactly these words."""
        moves, accept, tree = [], set(), {(): 0}
        for word in words:
            word = _letters(word)
            for k in range(len(word)):
                if word[:k + 1] not in tree:
                    tree[word[:k + 1]] = len(tree)
                    moves.append((tree[word[:k]], word[k], tree[word[:k + 1]]))
            accept.add(tree[word])
        return cls(moves, 0, accept, alphabet).minimal()

    @classmethod
    def containing(cls, word, alphabet):
        """The smallest complete automaton for the words that have this word somewhere inside."""
        word, alphabet = _letters(word), list(dict.fromkeys(alphabet))
        n = len(word)
        moves = [(k, a, k + 1) for k, a in enumerate(word)] + [(k, a, k) for k in {0, n} for a in alphabet]
        return cls(moves, 0, [n], alphabet).minimal()

    @classmethod
    def divisible_by(cls, n, base=10):
        """It reads a number in this base, from 2 to 36, and accepts if n divides it. The states are the remainders."""
        _count(n, "n", 1)
        if not 2 <= _count(base, "base") <= 36:
            raise ValueError("base must be from 2 to 36")
        digits = "0123456789abcdefghijklmnopqrstuvwxyz"[:base]
        return cls._of(n, digits, [(r, c, (r * base + d) % n) for r in range(n) for d, c in enumerate(digits)], [0], [0])

    # ----- reading -----

    def _mask(self, states):
        return sum(1 << self._place[x] for x in states)

    def _first(self):
        """The bits of the states where it can be before it reads anything."""
        return self._closed(self._mask(self.start))

    def _closed(self, mask):
        closed, result = self._known["closed"], 0
        for i in _bits(mask):
            result |= closed[i]
        return result

    def _read(self, mask, a):
        moves, new = self._moves.get(a), 0
        if moves is None:
            return 0
        for i in _bits(mask):
            new |= moves[i]
        return self._closed(new)

    def run(self, word):
        """The sets of states where it can be, before the first letter and after each one, as a list."""
        masks = [self._first()]
        for a in _letters(word):
            masks.append(self._read(masks[-1], a))
        return [{self.states[i] for i in _bits(mask)} for mask in masks]

    def accepts(self, word):
        """Is this word in the language?"""
        mask = self._first()
        for a in _letters(word):
            mask = self._read(mask, a)
        return bool(mask & self._mask(self.accept))

    __contains__ = accepts

    def transitions(self):
        """All steps as a list of (state, letter, next state)."""
        found = [(self.states[i], a, self.states[j]) for a in self.alphabet for i in range(len(self.states))
                 for j in _bits(self._moves[a][i])]
        return found + [(self.states[i], "", self.states[j]) for i, row in enumerate(self._free) for j in _bits(row)]

    # ----- deterministic ones -----

    def is_deterministic(self):
        """Is there at most one way for each word?"""
        return len(self.start) == 1 and not any(self._free) and \
            all(not row & row - 1 for rows in self._moves.values() for row in rows)

    def is_complete(self):
        """Does each state have a step for each letter?"""
        return all(all(rows) for rows in self._moves.values())

    def _table(self):
        """(rows with the next state for each letter, which states accept) of a complete deterministic one."""
        if "table" not in self._known:
            first, last = self._first(), self._mask(self.accept)
            number, order, table = {first: 0}, [first], []
            for mask in order:
                row = []
                for a in self.alphabet:
                    new = self._read(mask, a)
                    if new not in number:
                        number[new] = len(order)
                        order.append(new)
                    row.append(number[new])
                table.append(row)
            self._known["table"] = table, [bool(mask & last) for mask in order]
        return self._known["table"]

    def _smallest(self):
        """The same with as few states as possible, numbered in the order in which they are reached. There is only one."""
        if "smallest" not in self._known:
            table, accept = self._table()
            group, count = [int(x) for x in accept], len(set(accept))
            while True:                                     # split the groups until all in one do the same
                keys = {}
                new = [keys.setdefault((group[i], *[group[j] for j in row]), len(keys)) for i, row in enumerate(table)]
                if len(keys) == count:
                    break
                group, count = new, len(keys)
            number, order, small = {group[0]: 0}, [0], []
            for i in order:
                row = []
                for j in table[i]:
                    if group[j] not in number:
                        number[group[j]] = len(order)
                        order.append(j)
                    row.append(number[group[j]])
                small.append(row)
            self._known["smallest"] = small, [accept[i] for i in order]
        return self._known["smallest"]

    def determinize(self):
        """A complete deterministic automaton for the same language, by the subset construction."""
        return FiniteAutomaton._from_table(*self._table(), self.alphabet)

    def minimal(self):
        """The complete deterministic automaton for the same language with the fewest states. There is only one."""
        return FiniteAutomaton._from_table(*self._smallest(), self.alphabet)

    def trim(self):
        """Without the states that no accepted word goes through. The others keep their names."""
        steps = self.transitions()
        ahead, back = {}, {}
        for p, _, q in steps:
            ahead.setdefault(p, []).append(q)
            back.setdefault(q, []).append(p)
        useful = _reached(self.start, ahead) & _reached(self.accept, back)
        new = FiniteAutomaton([(p, a, q) for p, a, q in steps if p in useful and q in useful],
                              set(self.start & useful or list(self.start)[:1]), self.accept & useful, self.alphabet)
        return new

    # ----- the language -----

    def is_empty(self):
        """Does it accept no word at all?"""
        return not any(self._smallest()[1])

    def is_universal(self):
        """Does it accept every word?"""
        return all(self._smallest()[1])

    def _live(self):
        """The states of the smallest one from which an accepting one can be reached."""
        table, accept = self._smallest()
        back = {}
        for i, row in enumerate(table):
            for j in row:
                back.setdefault(j, []).append(i)
        return _reached([i for i, yes in enumerate(accept) if yes], back)

    def is_finite(self):
        """Does it accept only finitely many words?"""
        table, live = self._smallest()[0], self._live()
        left = {i: sum(j in live for j in table[i]) for i in live}
        back = {}
        for i in live:
            for j in table[i]:
                back.setdefault(j, []).append(i)
        todo = [i for i in live if not left[i]]            # take the states without a way on away, again and again
        for j in todo:
            for i in back.get(j, []):
                left[i] -= 1
                if not left[i]:
                    todo.append(i)
        return len(todo) == len(live)

    def _all_words(self):
        """The accepted words, the short ones first."""
        (table, accept), live = self._smallest(), self._live()
        now = [((), 0)] if 0 in live else []
        while now:
            yield from (_word(word) for word, i in now if accept[i])
            now = [(word + (a,), j) for word, i in now for a, j in zip(self.alphabet, table[i]) if j in live]

    def words(self, count=10):
        """The first accepted words as a list, the short ones first. count=None gives all of them, if there are finitely many."""
        if count is None and not self.is_finite():
            raise ValueError("there are infinitely many words, so say how many you want")
        return list(islice(self._all_words(), None if count is None else _count(count, "count")))

    def shortest_word(self):
        """The shortest accepted word, or None if there is none."""
        return self._path(lambda i, accept=self._smallest()[1]: accept[i])

    def _path(self, good):
        table = self._smallest()[0]
        before, order = {0: None}, [0]
        for i in order:
            if good(i):
                word = []
                while before[i] is not None:
                    i, a = before[i]
                    word.append(a)
                return _word(word[::-1])
            for a, j in zip(self.alphabet, table[i]):
                if j not in before:
                    before[j] = i, a
                    order.append(j)
        return None

    def count_words(self, length):
        """How many words of this length it accepts."""
        return self._counts(_count(length, "length") + 1)[-1]

    def _counts(self, n):
        table, accept = self._smallest()
        ways, found = {0: 1}, []
        for _ in range(n):
            found.append(sum(c for i, c in ways.items() if accept[i]))
            new = {}
            for i, c in ways.items():
                for j in table[i]:
                    new[j] = new.get(j, 0) + c
            ways = new
        return found

    def generating_function(self):
        """Polynomials (p, q) so that p/q = c0 + c1*x + c2*x**2 + ..., where c_n is count_words(n)."""
        from ..core.polynomial import Polynomial
        size = len(self._smallest()[0])
        counts = self._counts(2 * size + 2)
        q = _recurrence(counts)
        p = [sum(q[i] * counts[k - i] for i in range(min(k, len(q) - 1) + 1)) for k in range(size + 1)]
        while len(p) > 1 and not p[-1]:
            p.pop()
        return Polynomial(p), Polynomial(q)

    def difference_word(self, other):
        """The shortest word that only one of the two accepts, or None if they have the same language."""
        return (self ^ other).shortest_word()

    def is_equivalent(self, other):
        """Do both accept the same words?"""
        return self.difference_word(other) is None

    def __le__(self, other):
        other = _automaton(other)
        return NotImplemented if other is None else (self - other).is_empty()

    def __ge__(self, other):
        other = _automaton(other)
        return NotImplemented if other is None else (other - self).is_empty()

    def pumping(self, word):
        """Split a word into x, y and z, so that x + y*n + z is accepted for every n. The word must be accepted, and at least
        as long as the smallest automaton has states. This is the pumping lemma."""
        letters = _letters(word)
        if not self.accepts(letters):
            raise ValueError(f"{word!r} isn't accepted")
        table, i, seen = self._smallest()[0], 0, {0: 0}
        for k, a in enumerate(letters):
            i = table[i][self.alphabet.index(a)]
            if i in seen:
                return tuple(map(_word, (letters[:seen[i]], letters[seen[i]:k + 1], letters[k + 1:])))
            seen[i] = k + 1
        raise ValueError(f"no state comes twice. The word must have at least {len(table)} letters")

    def syntactic_monoid(self):
        """What words can do to the states of the smallest automaton: {word: next state of each one}, with the shortest word
        for each. Two words that do the same can replace each other anywhere."""
        table = self._smallest()[0]
        steps = [(a, [row[k] for row in table]) for k, a in enumerate(self.alphabet)]
        found, order = {tuple(range(len(table))): ()}, [tuple(range(len(table)))]
        for f in order:
            for a, step in steps:
                g = tuple(step[i] for i in f)
                if g not in found:
                    found[g] = found[f] + (a,)
                    order.append(g)
        return {_word(word): f for f, word in found.items()}

    def is_star_free(self):
        """Can the language be written without a star, if you may also use complements? By Schützenberger's theorem this asks if
        no word goes around states in a circle."""
        for f in self.syntactic_monoid().values():
            power, seen = f, set()
            while power not in seen:
                seen.add(power)
                last, power = power, tuple(f[i] for i in power)
            if power != last:                              # the powers of f end in a circle, not in one place
                return False
        return True

    # ----- new languages -----

    def _together(self, other, rule):
        """The words for which rule(accepted here, accepted there) holds."""
        other = _automaton(other)
        if other is None:
            return NotImplemented
        letters = list(dict.fromkeys(self.alphabet + other.alphabet))
        tables = []
        for one in (self, other):                          # a letter that one of them doesn't know leads nowhere
            table, accept = one._smallest()
            dead = len(table)
            place = {a: k for k, a in enumerate(one.alphabet)}
            tables.append(([[row[place[a]] if a in place else dead for a in letters] for row in table]
                           + [[dead] * len(letters)], accept + [False]))
        (one, yes), (two, also) = tables
        number, order, table = {(0, 0): 0}, [(0, 0)], []
        for i, j in order:
            row = []
            for new in zip(one[i], two[j]):
                if new not in number:
                    number[new] = len(order)
                    order.append(new)
                row.append(number[new])
            table.append(row)
        return FiniteAutomaton._from_table(table, [rule(yes[i], also[j]) for i, j in order], letters).minimal()

    def __or__(self, other):
        return self._together(other, lambda a, b: a or b)

    def __and__(self, other):
        return self._together(other, lambda a, b: a and b)

    def __sub__(self, other):
        return self._together(other, lambda a, b: a and not b)

    def __xor__(self, other):
        return self._together(other, lambda a, b: a != b)

    def __invert__(self):
        table, accept = self._smallest()
        return FiniteAutomaton._from_table(table, [not yes for yes in accept], self.alphabet)

    def _numbered(self, shift=0):
        """The steps, the starts and the ends with numbers for the states."""
        place = {x: i + shift for x, i in self._place.items()}
        return ([(place[p], a, place[q]) for p, a, q in self.transitions()],
                [place[x] for x in self.start], [place[x] for x in self.accept])

    def __add__(self, other):
        other = _automaton(other)
        if other is None:
            return NotImplemented
        n = len(self.states)
        moves, start, middle = self._numbered()
        more, then, accept = other._numbered(n)
        return FiniteAutomaton._of(n + len(other.states), dict.fromkeys(self.alphabet + other.alphabet),
                                   moves + more + [(p, "", q) for p in middle for q in then], start, accept)

    def star(self):
        """Any number of accepted words one after the other, also none."""
        moves, start, accept = self._numbered()
        n = len(self.states)
        return FiniteAutomaton._of(n + 1, self.alphabet, moves + [(n, "", q) for q in start] + [(p, "", n) for p in accept],
                                   [n], [n])

    def reverse(self):
        """The accepted words read backward."""
        moves, start, accept = self._numbered()
        return FiniteAutomaton._of(len(self.states), self.alphabet, [(q, a, p) for p, a, q in moves], accept, start)

    # ----- other forms -----

    def regex(self):
        """A `RegularExpression` for the same language. It takes one state away after the other."""
        from .regular import _either, _in_a_row, _repeated, EMPTY, NOTHING, RegularExpression
        table, accept = self._smallest()
        live, n = self._live(), len(table)
        ways = {}                                          # what can be read from i to j. The start is -1, the end n
        for i in live:
            for a, j in zip(self.alphabet, table[i]):
                if j in live:
                    ways[i, j] = _either(ways.get((i, j), NOTHING), ("letter", a))
            if accept[i]:
                ways[i, n] = EMPTY
        if 0 in live:
            ways[-1, 0] = EMPTY
        left = set(live)
        while left:
            k = min(left, key=lambda k: (sum(1 for i, j in ways if i == k) * sum(1 for i, j in ways if j == k), -k))
            left.discard(k)
            around = _repeated(ways.pop((k, k), NOTHING))
            into = [(i, w) for (i, j), w in ways.items() if j == k]
            out = [(j, w) for (i, j), w in ways.items() if i == k]
            ways = {pair: w for pair, w in ways.items() if k not in pair}
            for i, before in into:
                for j, after in out:
                    ways[i, j] = _either(ways.get((i, j), NOTHING), _in_a_row(before, around, after))
        return RegularExpression._of(ways.get((-1, n), NOTHING), self.alphabet)

    def grammar(self):
        """A `Grammar` for the same language, where each rule gives at most one letter and one variable after it."""
        from .grammars import Grammar
        small = self.minimal().trim()
        name = {x: f"S{i}" if i else "S" for i, x in enumerate(small.states)}
        rules = [(name[p], (a, name[q])) for p, a, q in small.transitions()] + [(name[x], ()) for x in small.accept]
        return Grammar._of(rules, name[small.states[0]], self.alphabet)

    def _from_start(self):
        """(the states in the order in which they are reached, all steps in that order). A saved plot gives the same one."""
        steps = {}
        for p, a, q in self.transitions():
            steps.setdefault(p, []).append((p, a, q))
        order = dict.fromkeys(x for x in self.states if x in self.start)
        todo = list(order) + [x for x in self.states if x not in order]
        for start in todo:
            found = [start]
            order.setdefault(start)
            for p in found:
                for _, _, q in steps.get(p, ()):
                    if q not in order:
                        order[q] = None
                        found.append(q)
        return list(order), [step for p in order for step in steps.get(p, ())]

    def _arrows(self):
        order, steps = self._from_start()
        return [(p, q, str(a) if a != "" else "ε") for p, a, q in steps], [x for x in order if x in self.start], self.accept

    def _shown_states(self):
        return self._from_start()[0]

    def _made_by(self):        # for saving plots
        order, steps = self._from_start()
        return "FiniteAutomaton", (steps, [x for x in order if x in self.start], [x for x in order if x in self.accept],
                                   list(self.alphabet))

    def __repr__(self):
        return f"<finite automaton with {len(self.states)} states over {{{', '.join(map(str, self.alphabet))}}}>"


def _reached(start, ahead):
    """Everything that can be reached from start."""
    seen, todo = set(start), list(start)
    while todo:
        for j in ahead.get(todo.pop(), ()):
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return seen


def _automaton(x):
    """x as an automaton, also from a regular expression or its text. None if it is something else."""
    from .regular import RegularExpression
    if isinstance(x, str):
        x = RegularExpression(x)
    return x.automaton() if isinstance(x, RegularExpression) else x if isinstance(x, FiniteAutomaton) else None


def _recurrence(values):
    """The shortest [1, q1, q2, ...] with v_n + q1*v_(n-1) + ... = 0 from some place on (Berlekamp and Massey)."""
    now, before, length, gap, last = [Fraction(1)], [Fraction(1)], 0, 1, Fraction(1)
    for n in range(len(values)):
        off = sum((c * values[n - i] for i, c in enumerate(now) if i <= n), Fraction(0))
        if not off:
            gap += 1
            continue
        new = now + [Fraction(0)] * max(0, len(before) + gap - len(now))
        for i, c in enumerate(before):
            new[i + gap] -= off / last * c
        if 2 * length <= n:
            length, before, last, gap = n + 1 - length, now, off, 1
        else:
            gap += 1
        now = new
    while len(now) > 1 and not now[-1]:
        now.pop()
    return [int(c) if c.denominator == 1 else c for c in now]
