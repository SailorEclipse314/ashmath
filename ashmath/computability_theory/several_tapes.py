"""Turing machines with several tapes or heads, and those that may ask an oracle."""

from ..automata_theory.words import _count, _in_order, _letters, _Machine, _word
from .turing import _MOVES

__all__ = ["MultitapeTuringMachine", "OracleTuringMachine"]


class MultitapeRun:
    """How far a Turing machine with several tapes got."""

    __slots__ = {"halted": "Did it stop by itself?", "accepted": "Did it stop in an accepting state? If it didn't stop, this is "
                 "None.", "steps": "How many steps it took.", "state": "The state at the end.", "heads": "Where each head is. The first "
                 "sign of an input is at 0.", "tapes": "What is on each tape, without the blank cells at both ends.",
                 "questions": "For an oracle machine, what it asked and the answers, as a list of (word, True or False)."}

    def __init__(self, halted, accepted, steps, state, heads, tapes, questions=()):
        self.halted, self.accepted, self.steps, self.state = halted, accepted, steps, state
        self.heads, self.tapes, self.questions = heads, tapes, list(questions)

    def __repr__(self):
        return f"<{'halted' if self.halted else 'still running'} after {self.steps} steps in state {self.state}>"


def _written(cells, blank):
    """What is in the cells of a dict, without the blank ones at both ends."""
    places = [k for k, sign in cells.items() if sign != blank]
    return _word(cells.get(k, blank) for k in range(min(places), max(places) + 1)) if places else ""


class MultitapeTuringMachine(_Machine):
    """A Turing machine with several tapes, or with several heads on a tape.

    Parameters
    ----------
    rules : dict or iterable of tuples
        ``{(state, signs): (write, moves, next_state)}``, or a list of (state, signs, write, moves, next_state). With two heads,
        signs is what both read, such as ``1_``, write is what both write, and moves is such as "RN": one to the right, and the other
        stays. Signs that are longer than one letter go in a tuple.
    start : state, optional
        Where it starts. Without it, it is the state of the first rule.
    accept : iterable of states, optional
        The states in which it accepts if it halts there.
    blank : optional
        What is in all other cells of the tapes.
    heads : iterable of int, optional
        The tape of each head, counted from 0. Without it, each head has its own tape. ``heads=[0, 0, 1]`` is two heads on the first tape and
        one on the second.

    Raises
    ------
    ValueError
        If a rule can't be read, or there are two for the same state and signs.

    See Also
    --------
    TuringMachine : Only one tape.
    OracleTuringMachine : One that can ask questions.
    NondeterministicTuringMachine : One that has a choice.

    Notes
    -----
    The machine halts when no rule fits. All heads start at 0.

    More tapes don't make more things computable, because one tape can hold all of them side by side. They only save time: n steps
    become at most about n**2 steps with one tape. To see if a word of length n is the same backwards needs about n**2 steps with one tape, and
    only about 3*n with two.

    If two heads write in the same cell, a new sign counts more than one that stays as it was, and after that the last head counts.

    Examples
    --------
    >>> rules = [("copy", a + "_", a + a, "RR", "copy") for a in "ab"] + [("copy", "__", "__", "LN", "back")]
    >>> rules += [("back", a + "_", a + "_", "LN", "back") for a in "ab"] + [("back", "__", "__", "RL", "compare")]
    >>> rules += [("compare", a + a, a + a, "RL", "compare") for a in "ab"] + [("compare", "__", "__", "NN", "same")]
    >>> palindrome = MultitapeTuringMachine(rules, accept="same")
    >>> palindrome.accepts("abba"), palindrome.accepts("abab")
    (True, False)
    >>> palindrome.run("abba")
    <halted after 15 steps in state same>
    """

    __slots__ = {"rules": "All rules as a dict {(state, signs): (write, moves, next state)}, where signs, write and moves are tuples.",
                 "start": "Where it starts.", "accept": "The set of accepting states.", "blank": "The sign in empty cells.",
                 "states": "All states, as a tuple.", "signs": "All signs, as a tuple with the blank first.",
                 "heads": "The tape of each head, as a tuple."}

    def __init__(self, rules, start=None, accept=(), blank="_", heads=None):
        if hasattr(rules, "items"):
            given = []
            for key, value in rules.items():
                if not isinstance(key, tuple) or len(key) != 2 or not isinstance(value, (tuple, list)) or len(value) != 3:
                    raise ValueError(f"{key!r}: {value!r} must be (state, signs): (write, moves, next state)")
                given.append((*key, *value))
        else:
            given = [tuple(rule) for rule in rules]
        if start is None and not given:
            raise ValueError("a machine without rules needs a start")
        self.blank, self.rules, count = blank, {}, None if heads is None else len(tuple(heads))
        for rule in given:
            if len(rule) != 5:
                raise ValueError(f"{rule!r} must be (state, signs, write, moves, next state)")
            p, a, b, moves, q = rule
            a, b, moves = _letters(a), _letters(b), _letters(moves)
            count = len(a) if count is None else count
            if not len(a) == len(b) == len(moves) == count or any(move not in _MOVES for move in moves):
                raise ValueError(f"{rule!r} needs {count} signs to read and to write, and {count} moves, each L, R or N")
            if self.rules.setdefault((p, a), (b, moves, q)) != (b, moves, q):
                raise ValueError(f"there are two rules for the state {p} and the signs {_word(a)}")
        self.heads = tuple(range(count or 1)) if heads is None else tuple(_count(k, "a tape") for k in heads)
        if not self.heads or set(self.heads) != set(range(max(self.heads) + 1)):
            raise ValueError("heads needs the tape of each head, and no tape without one")
        self.start = given[0][0] if start is None else start
        self.accept = frozenset([accept] if isinstance(accept, str) else accept)
        self.states = tuple(dict.fromkeys([self.start] + [q for rule in given for q in (rule[0], rule[4])] + list(self.accept)))
        self.signs = tuple(dict.fromkeys([blank] + _in_order(c for (_, a), (b, _, _) in self.rules.items() for c in a + b)))

    def _walk(self, words, questions=None):
        """(state, heads, tapes) at the start and after each step. They change from step to step."""
        tapes = [{} for _ in range(max(self.heads) + 1)]
        if len(words) > len(tapes):
            raise ValueError(f"there are {len(words)} inputs, but only {len(tapes)} tapes")
        for tape, word in zip(tapes, words):
            tape.update(enumerate(_letters(word)))
        heads, state, blank, rules = [0] * len(self.heads), self.start, self.blank, self.rules
        on = [(k, tapes[t]) for k, t in enumerate(self.heads)]
        alone = len(set(self.heads)) == len(self.heads)
        while True:
            yield state, heads, tapes
            read = tuple([tape.get(heads[k], blank) for k, tape in on])
            rule = rules.get((state, read))
            if rule is None:
                return
            write, moves, state = rule
            if not alone:                                  # what stays as it was first, then what is new
                for (k, tape), old, new in zip(on, read, write):
                    if old == new:
                        tape[heads[k]] = new
            for (k, tape), old, new in zip(on, read, write):
                if alone or old != new:
                    tape[heads[k]] = new
            for k, move in enumerate(moves):
                heads[k] += _MOVES[move]

    def run(self, *inputs, steps=100_000):
        """Run it with an input for each tape, for at most so many steps: run("101", "11"). Tapes without an input are empty. The result
        has halted, accepted, steps, state, heads and tapes."""
        return self._run(inputs, steps)

    def _run(self, inputs, steps):
        _count(steps, "steps")
        questions, done = [], -1
        for state, heads, tapes in self._walk(inputs, questions):
            done += 1
            if done == steps:
                break
        halted = self._next(state, heads, tapes) is None
        return MultitapeRun(halted, state in self.accept if halted else None, done, state, tuple(heads),
                            [_written(tape, self.blank) for tape in tapes], questions)

    def _next(self, state, heads, tapes):
        """The rule that comes next, or None if it halts."""
        return self._rule(state, heads, tapes)

    def _rule(self, state, heads, tapes):
        return self.rules.get((state, tuple(tapes[t].get(head, self.blank) for head, t in zip(heads, self.heads))))

    def accepts(self, *inputs, steps=100_000):
        """Does it halt in an accepting state? None if it is still running after so many steps."""
        return self._run(inputs, steps).accepted

    def history(self, *inputs, steps=20):
        """What it was like at the start and after each step, as a list of (state, heads, tapes)."""
        found = []
        for state, heads, tapes in self._walk(inputs):
            found.append((state, tuple(heads), [_written(tape, self.blank) for tape in tapes]))
            if len(found) > _count(steps, "steps"):
                break
        return found

    def _arrows(self):
        return [(p, q, f"{self._text(a)} → {self._text(b)}, {''.join(m)}") for (p, a), (b, m, q) in self.rules.items()], \
            [self.start], self.accept

    @staticmethod
    def _text(signs):
        word = _word(signs)
        return word if isinstance(word, str) else " ".join(map(str, word))

    def _made_by(self):        # for saving plots
        return type(self).__name__, ([(p, a, b, m, q) for (p, a), (b, m, q) in self.rules.items()], self.start,
                                     [x for x in self.states if x in self.accept], self.blank, list(self.heads))

    def __str__(self):
        return "\n".join(f"{p}, {self._text(a)} → {self._text(b)}, {''.join(m)}, {q}" for (p, a), (b, m, q) in self.rules.items())

    def __repr__(self):
        tapes = max(self.heads) + 1
        return f"<Turing machine with {len(self.states)} states, {tapes} tape{'s' * (tapes > 1)} and {len(self.heads)} " \
               f"head{'s' * (len(self.heads) > 1)}>"


class OracleTuringMachine(MultitapeTuringMachine):
    """A Turing machine that may ask questions, and gets the right answer in one step.

    Parameters
    ----------
    rules : dict or iterable of tuples
        As for a MultitapeTuringMachine with two tapes. The first one has the input, and on the second one it writes its question.
    oracle : callable or container
        What answers: a function that gives True or False for a word, or a set of the words with the answer yes.
    ask, yes, no : state
        When it gets into the state ask, the question on the second tape is answered: it goes on in the state yes or no, and the second tape
        is empty again. This takes one step.
    start, accept, blank : optional
        As for a MultitapeTuringMachine.

    Raises
    ------
    ValueError
        If a rule can't be read, or there is one for the state ask.

    See Also
    --------
    MultitapeTuringMachine : The same without questions.
    TuringMachine.halts : The question that no machine without an oracle can always answer.

    Notes
    -----
    The oracle can know things that no machine can work out, such as which machines halt. With such an oracle a machine can do more than
    any other, but there are still questions that it can't answer: if machines with this oracle halt (Turing). So there are always harder
    questions.

    The word of a question is a text if each sign is one letter, and a tuple otherwise.

    Examples
    --------
    A machine that turns its input around in the question, and asks if this is a prime number:

    >>> rules = [("end", d + "_", d + "_", "RN", "end") for d in "0123456789"] + [("end", "__", "__", "LN", "copy")]
    >>> rules += [("copy", d + "_", d + d, "LR", "copy") for d in "0123456789"] + [("copy", "__", "__", "NN", "ask")]
    >>> mirror = OracleTuringMachine(rules, lambda word: isprime(int(word)), accept="yes")
    >>> mirror.accepts("71"), mirror.accepts("23")
    (True, False)
    >>> mirror.run("23").questions
    [('32', False)]
    """

    __slots__ = {"oracle": "What answers.", "ask": "The state in which it asks.", "yes": "Where it goes on after the answer yes.",
                 "no": "Where it goes on after the answer no."}

    def __init__(self, rules, oracle, ask="ask", yes="yes", no="no", start=None, accept=(), blank="_"):
        super().__init__(rules, start, accept, blank, heads=(0, 1))
        if not callable(oracle) and not hasattr(oracle, "__contains__"):
            raise TypeError("an oracle must be a function or a set of words")
        if any(p == ask for p, _ in self.rules):
            raise ValueError(f"there can't be a rule for the state {ask}, because the oracle answers there")
        self.oracle, self.ask, self.yes, self.no = oracle, ask, yes, no
        self.states = tuple(dict.fromkeys(self.states + (ask, yes, no)))

    def _answer(self, word):
        return bool(self.oracle(word)) if callable(self.oracle) else word in self.oracle

    def _walk(self, words, questions=None):
        state, tapes, heads = self.start, [{}, {}], [0, 0]
        if len(words) > 2:
            raise ValueError(f"there are {len(words)} inputs, but only 2 tapes")
        for tape, word in zip(tapes, words):
            tape.update(enumerate(_letters(word)))
        while True:
            yield state, heads, tapes
            if state == self.ask:
                word = _written(tapes[1], self.blank)
                answer = self._answer(word)
                if questions is not None:
                    questions.append((word, answer))
                state, heads[1] = self.yes if answer else self.no, 0
                tapes[1].clear()
                continue
            rule = self._rule(state, heads, tapes)
            if rule is None:
                return
            write, moves, state = rule
            for k in (0, 1):
                tapes[k][heads[k]] = write[k]
                heads[k] += _MOVES[moves[k]]

    def _next(self, state, heads, tapes):
        return "ask" if state == self.ask else self._rule(state, heads, tapes)

    def _arrows(self):
        arrows, starts, ends = super()._arrows()
        return arrows + [(self.ask, self.yes, "yes"), (self.ask, self.no, "no")], starts, ends

    def _made_by(self):        # a plot can't save the oracle, so it saves the picture of the states
        (rules, start, accept, blank, _) = super()._made_by()[1]
        return "OracleTuringMachine", (rules, [], self.ask, self.yes, self.no, start, accept, blank)

    def __reduce__(self):      # for pickle and copy
        name, (rules, _, *rest) = self._made_by()
        return OracleTuringMachine, (rules, self.oracle, *rest)

    def __repr__(self):
        return f"<oracle machine with {len(self.states)} states>"
