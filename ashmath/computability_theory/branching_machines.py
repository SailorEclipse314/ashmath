"""Turing machines that have a choice, and those that throw a coin."""

from ..automata_theory.words import _count, _in_order, _letters, _Machine, _word
from ..core.fraction import Fraction
from ..core.randomness import Random
from .turing import _MOVES, TuringRun

__all__ = ["NondeterministicTuringMachine", "ProbabilisticTuringMachine"]

_MOST = 100_000

# What a machine is like at some moment is (state, left, sign, right): the sign under the head, the signs to the left of it, the nearest
# one last, and those to the right, the nearest one last as well. Blank cells at the far ends are left out, so each moment is written in
# only one way. Where the head is isn't part of it, because that makes no difference for what comes next.


def _first(state, word, blank):
    cells = list(_letters(word)) or [blank]
    return _tidy(state, (), cells[0], tuple(cells[:0:-1]), blank)


def _tidy(state, left, sign, right, blank):
    k = m = 0
    while k < len(left) and left[k] == blank:
        k += 1
    while m < len(right) and right[m] == blank:
        m += 1
    return state, left[k:] if k else left, sign, right[m:] if m else right


def _after(moment, write, move, state, blank):
    """The moment after a step."""
    _, left, _, right = moment
    if move == "N":
        return state, left, write, right
    if move == "R":
        left = left + (write,) if left or write != blank else left
        return (state, left, right[-1], right[:-1]) if right else (state, left, blank, right)
    right = right + (write,) if right or write != blank else right
    return (state, left[:-1], left[-1], right) if left else (state, left, blank, right)


def _tape(moment, blank):
    """What is on the tape, without the blank cells around it."""
    _, left, sign, right = moment
    cells = list(left) + [sign] + list(right[::-1])
    while cells and cells[-1] == blank:
        cells.pop()
    k = next((k for k, c in enumerate(cells) if c != blank), 0)
    return _word(cells[k:])


class _Branching(_Machine):
    """What machines with several rules for the same state and sign have in common. Each rule is (..., write, move, next state), and what comes
    first, if there is anything, is how likely it is."""

    __slots__ = {"rules": "All rules as a dict from (state, sign) to a tuple of everything that can happen.", "start": "Where it starts.",
                 "accept": "The set of accepting states.", "blank": "The sign in empty cells.", "states": "All states, as a tuple.",
                 "signs": "All signs, as a tuple with the blank first."}
    _SIZE, _RULE = 3, "(write, move, next state)"

    def __init__(self, rules, start=None, accept=(), blank="_"):
        found = {}
        if hasattr(rules, "items"):
            for key, several in rules.items():
                if not isinstance(key, tuple) or len(key) != 2:
                    raise ValueError(f"{key!r} must be (state, sign)")
                # One rule alone is fine as well.
                several = [several] if isinstance(several, tuple) and len(several) == self._SIZE \
                    and not all(isinstance(rule, (tuple, list)) for rule in several) else several
                found.setdefault(key, []).extend(map(tuple, several))
        else:
            for rule in rules:
                found.setdefault(tuple(rule[:2]), []).append(tuple(rule[2:]))
        self.blank, self.rules = blank, {}
        for (p, a), several in found.items():
            for rule in several:
                if len(rule) != self._SIZE or rule[-2] not in _MOVES:
                    raise ValueError(f"{rule!r} must be {self._RULE}, where move is L, R or N")
            if several:
                self.rules[p, a] = self._joined(p, a, several)
        if start is None:
            if not self.rules:
                raise ValueError("a machine without rules needs a start")
            start = next(iter(self.rules))[0]
        self.start = start
        self.accept = frozenset([accept] if isinstance(accept, str) else accept)
        every = [(p, a, *rule[-3:]) for (p, a), several in self.rules.items() for rule in several]
        self.states = tuple(dict.fromkeys([start] + [q for rule in every for q in (rule[0], rule[4])] + list(self.accept)))
        self.signs = tuple(dict.fromkeys([blank] + _in_order(a for rule in every for a in rule[1:3])))

    def _joined(self, p, a, several):
        return tuple(dict.fromkeys(several))

    def _list(self):
        return [(p, a, *rule) for (p, a), several in self.rules.items() for rule in several]

    def _arrows(self):
        return [(rule[0], rule[-1], f"{rule[1]} → {rule[-3]}, {rule[-2]}") for rule in self._list()], [self.start], self.accept

    def _made_by(self):        # for saving plots
        return type(self).__name__, (self._list(), self.start, [x for x in self.states if x in self.accept], self.blank)

    def __str__(self):
        return "\n".join(f"{p}, {a} → {b}, {move}, {q}" + "".join(f"   ({x})" for x in chance)
                         for p, a, *chance, b, move, q in self._list())


class NondeterministicTuringMachine(_Branching):
    """A Turing machine that can have several rules for the same state and sign, and accepts if one of the ways leads to an accepting state.

    Parameters
    ----------
    rules : dict or iterable of tuples
        ``{(state, sign): [(write, move, next_state), ...]}``, or a list of (state, sign, write, move, next_state). A move is "L", "R" or "N".
    start : state, optional
        Where it starts. Without it, it is the state of the first rule.
    accept : iterable of states, optional
        The states in which it accepts if it halts there.
    blank : optional
        What is in all other cells of the tape.

    Raises
    ------
    ValueError
        If a rule can't be read.

    See Also
    --------
    TuringMachine : Only one rule for each case.
    ProbabilisticTuringMachine : Each way has a probability.
    FiniteAutomaton, PushdownAutomaton : Smaller machines, which can also have a choice.

    Notes
    -----
    It is as if the machine could guess, and always guessed right. An ordinary machine can try all ways one after the other, which is what
    ashmath does, so no more things are computable. But nobody knows if it can be as quick: with n steps there can be 2**n ways. If
    everything that such a machine does in a polynomial number of steps could also be done by an ordinary one in a polynomial number, then P = NP.

    accepts() goes through all moments that can come up, step by step. When there is nothing new left, the answer is False for sure.

    Examples
    --------
    A machine that accepts words with 11 in them. At each 1 it either goes on, or guesses that this is the place:

    >>> has_11 = NondeterministicTuringMachine([
    ...     ("look", "0", "0", "R", "look"), ("look", "1", "1", "R", "look"),
    ...     ("look", "1", "1", "R", "one"), ("one", "1", "1", "N", "found")], accept="found")
    >>> has_11.accepts("010110"), has_11.accepts("0101")
    (True, False)
    >>> [state for state, head, cells in has_11.way("0110")]
    ['look', 'look', 'one', 'found']
    >>> has_11.ways("0111", steps=3)
    [1, 1, 2, 3]
    """

    __slots__ = ()

    def _next(self, moment):
        return [(_after(moment, b, move, q, self.blank), move) for b, move, q in self.rules.get((moment[0], moment[2]), ())]

    def _search(self, tape, steps, most, stop=True):
        """(the accepting moment or None, {moment: (the one before, move)}, is that all there is?)"""
        _count(steps, "steps")
        first = _first(self.start, tape, self.blank)
        seen, now = {first: None}, [first]
        for done in range(steps + 1):
            later = []
            for moment in now:
                coming = self._next(moment)
                if stop and not coming and moment[0] in self.accept:
                    return moment, seen, True
                for new, move in coming:
                    if new not in seen:
                        seen[new] = moment, move
                        later.append(new)
            if not later:
                return None, seen, True
            if len(seen) > most:
                break
            now = later
        return None, seen, False

    def accepts(self, tape, steps=10_000, most=_MOST):
        """Is there a way on which it halts in an accepting state? None if it isn't known after so many steps, or so many different
        moments."""
        found, _, all_seen = self._search(tape, steps, most)
        return True if found else False if all_seen else None

    def way(self, tape, steps=10_000, most=_MOST):
        """The shortest way to an accepting state, as a list of (state, head, cells) like the history of a TuringMachine, or None if none was
        found. All cells are equally long tuples that start at the same place, and head counts from their start."""
        found, seen, _ = self._search(tape, steps, most)
        if found is None:
            return None
        moments, moves = [found], []
        while seen[moments[-1]]:
            before, move = seen[moments[-1]]
            moments.append(before)
            moves.append(move)
        moments, head, rows = moments[::-1], 0, []
        for moment, move in zip(moments, moves[::-1] + ["N"]):
            _, left, sign, right = moment
            rows.append((moment[0], head, dict(zip(range(head - len(left), head + len(right) + 1), left + (sign,) + right[::-1]))))
            head += _MOVES[move]
        low, high = min(min(cells) for _, _, cells in rows), max(max(cells) for _, _, cells in rows)
        return [(state, head - low, tuple(cells.get(k, self.blank) for k in range(low, high + 1))) for state, head, cells in rows]

    def ways(self, tape, steps=20):
        """How many ways there are to go 0, 1, 2, ... steps, as a list."""
        now, found = {_first(self.start, tape, self.blank): 1}, [1]
        for _ in range(_count(steps, "steps")):
            later = {}
            for moment, n in now.items():
                for new, _ in self._next(moment):
                    later[new] = later.get(new, 0) + n
            now = later
            found.append(sum(now.values()))
        return found

    def outputs(self, tape, steps=10_000, most=_MOST):
        """Everything that can be on the tape when it halts, as a set. If it isn't sure that these are all, this raises a ValueError."""
        _, seen, all_seen = self._search(tape, steps, most, stop=False)
        if not all_seen:
            raise ValueError("there are too many ways. Allow more steps, or a larger most")
        return {_tape(moment, self.blank) for moment in seen if (moment[0], moment[2]) not in self.rules}

    def is_deterministic(self):
        """Is there never a choice?"""
        return all(len(several) == 1 for several in self.rules.values())

    def __repr__(self):
        return f"<nondeterministic Turing machine with {len(self.states)} states and {len(self.signs)} signs>"


class Chances:
    """How likely it is that a machine accepts, does not, or is still running."""

    __slots__ = {"accepted": "The probability that it halted in an accepting state.", "rejected": "The probability that it halted in another "
                 "state.", "running": "The probability that it is still running, or in the long run, that it never halts.",
                 "tapes": "The probability of everything that can be on the tape when it halts, as a dict, the likeliest first.",
                 "steps": "How many steps it takes on average in the long run, inf if it may never halt, and otherwise the steps that were "
                 "looked at."}

    def __init__(self, accepted, rejected, running, tapes, steps):
        self.accepted, self.rejected, self.running, self.steps = accepted, rejected, running, steps
        self.tapes = dict(sorted(tapes.items(), key=lambda pair: -pair[1]))

    def __repr__(self):
        return f"<accepted: {self.accepted}, rejected: {self.rejected}, still running: {self.running}>"


class ProbabilisticTuringMachine(_Branching):
    """A Turing machine that throws a coin to choose its next step.

    Parameters
    ----------
    rules : dict or iterable of tuples
        ``{(state, sign): [(probability, write, move, next_state), ...]}``, or a list of (state, sign, probability, write, move, next_state). The
        probabilities for the same state and sign must add up to 1. They can be fractions as a text, such as "1/3".
    start : state, optional
        Where it starts. Without it, it is the state of the first rule.
    accept : iterable of states, optional
        The states in which it accepts if it halts there.
    blank : optional
        What is in all other cells of the tape.

    Raises
    ------
    ValueError
        If a rule can't be read, or the probabilities don't add up to 1.

    See Also
    --------
    NondeterministicTuringMachine : It only matters what is possible, not how likely it is.
    QuantumTuringMachine : Where ways can also cancel each other.
    MarkovChain : The same without a tape.

    Notes
    -----
    All probabilities are exact fractions. after() looks at a number of steps, and in_the_long_run() at all of them, which works if only
    finitely many moments can come up.

    If a machine gives the right answer with a probability of at least 2/3, you can run it again and again, and take the answer that comes most
    often. The chance to be wrong gets small very quickly. What such machines can do in a polynomial number of steps is called BPP.

    Examples
    --------
    Three equally likely results from a coin: throw it twice, and start over after two heads.

    >>> dice = ProbabilisticTuringMachine([
    ...     ("first", "_", "1/2", "h", "N", "heads"), ("first", "_", "1/2", "t", "N", "tails"),
    ...     ("heads", "h", "1/2", "_", "N", "first"), ("heads", "h", "1/2", "a", "N", "done"),
    ...     ("tails", "t", "1/2", "b", "N", "done"), ("tails", "t", "1/2", "c", "N", "done")], accept="done")
    >>> dice.after(4)
    <accepted: 15/16, rejected: 0, still running: 1/16>
    >>> result = dice.in_the_long_run()
    >>> {word: str(p) for word, p in result.tapes.items()}, str(result.steps)
    ({'a': '1/3', 'b': '1/3', 'c': '1/3'}, '8/3')
    """

    __slots__ = ()
    _SIZE, _RULE = 4, "(probability, write, move, next state)"

    def _joined(self, p, a, several):
        found = {}
        for chance, *rest in several:
            chance = Fraction(str(chance)) if isinstance(chance, float) else Fraction(chance)
            if chance < 0:
                raise ValueError(f"the probability {chance} is below 0")
            found[tuple(rest)] = found.get(tuple(rest), 0) + chance
        if sum(found.values()) != 1:
            raise ValueError(f"the probabilities for the state {p} and the sign {a} add up to {sum(found.values())}, not 1")
        return tuple((chance, *rest) for rest, chance in found.items() if chance)

    def _next(self, moment):
        return [(chance, _after(moment, b, move, q, self.blank)) for chance, b, move, q in self.rules.get((moment[0], moment[2]), ())]

    def after(self, steps, tape=""):
        """How likely it is that it has accepted after so many steps, or not, or is still running, and what is then on the tape."""
        now, halted = {_first(self.start, tape, self.blank): Fraction(1)}, {}
        for k in range(_count(steps, "steps") + 1):
            later = {}
            for moment, chance in now.items():
                coming = self._next(moment)
                if not coming:
                    halted[moment] = halted.get(moment, 0) + chance
                elif k == steps:
                    later[moment] = chance
                else:
                    for p, new in coming:
                        later[new] = later.get(new, 0) + chance*p
            now = later
            if not now:
                break
        return self._chances(halted, steps)

    def _chances(self, halted, steps):
        accepted = sum((p for moment, p in halted.items() if moment[0] in self.accept), Fraction(0))
        total, tapes = sum(halted.values(), Fraction(0)), {}
        for moment, p in halted.items():
            if p:
                word = _tape(moment, self.blank)
                tapes[word] = tapes.get(word, 0) + p
        return Chances(accepted, total - accepted, 1 - total, tapes, steps)

    def in_the_long_run(self, tape="", most=2000):
        """The same after all steps. running is then the probability that it never halts, and steps how many steps it takes on average. If more
        than so many different moments can come up, this raises a ValueError."""
        first = _first(self.start, tape, self.blank)
        arrows, todo = {}, [first]
        seen = {first}
        for moment in todo:
            arrows[moment] = self._next(moment)
            for _, new in arrows[moment]:
                if new not in seen:
                    seen.add(new)
                    todo.append(new)
            if len(todo) > most:
                raise ValueError(f"more than {most} different moments can come up. Allow more, or use after(steps)")
        before = {moment: [] for moment in todo}
        for moment, coming in arrows.items():
            for _, new in coming:
                before[new].append(moment)
        ends = [moment for moment in todo if not arrows[moment]]
        halting, left = set(ends), list(ends)              # from where can it still halt?
        for moment in left:
            for old in before[moment]:
                if old not in halting:
                    halting.add(old)
                    left.append(old)
        # How often each moment comes up on average: visits[m] = (m is the first) + sum of visits[k]*p(k -> m).
        place = {moment: k for k, moment in enumerate(m for m in todo if m in halting and arrows[m])}
        rows = [{k: Fraction(1)} for k in range(len(place))]
        for moment, k in place.items():
            for p, new in arrows[moment]:
                if new in place:
                    row = rows[place[new]]
                    row[k] = row.get(k, 0) - p
        visits = _solve(rows, place[first]) if first in place else []
        halted = {first: Fraction(1)} if first in ends else {}
        for moment, k in place.items():
            for p, new in arrows[moment]:
                if not arrows[new]:
                    halted[new] = halted.get(new, 0) + visits[k]*p
        chances = self._chances(halted, 0)
        if chances.running:
            from ..calculus.series import inf
            chances.steps = inf
        else:
            chances.steps = sum(visits, Fraction(0))
        return chances

    def run(self, tape="", steps=100_000, seed=None):
        """Let it run once, with coins that are thrown. The same seed gives the same run. The result is like that of TuringMachine.run."""
        _count(steps, "steps")
        random, state, head, done = Random(seed), self.start, 0, 0
        cells = dict(enumerate(_letters(tape)))
        cells.setdefault(0, self.blank)
        while done < steps:
            several = self.rules.get((state, cells.get(head, self.blank)))
            if several is None:
                break
            common = 1
            for chance, *_ in several:
                if common % chance.denominator:
                    common *= chance.denominator
            pick = random.randrange(common)
            for chance, b, move, q in several:
                pick -= chance*common
                if pick < 0:
                    break
            cells[head], state = b, q
            head += _MOVES[move]
            done += 1
        halted = (state, cells.get(head, self.blank)) not in self.rules
        used = [k for k, c in cells.items() if c != self.blank] + [head]
        low, high = min(used), max(used)
        return TuringRun(halted, state in self.accept if halted else None, done, state, head, low,
                         tuple(cells.get(k, self.blank) for k in range(low, high + 1)), self.blank)

    def _arrows(self):
        return [(p, q, f"{a} → {b}, {move} ({chance})") for p, a, chance, b, move, q in self._list()], [self.start], self.accept

    def _made_by(self):        # for saving plots
        name, (rules, *rest) = super()._made_by()
        return name, ([(p, a, str(chance), b, move, q) for p, a, chance, b, move, q in rules], *rest)

    def __repr__(self):
        return f"<probabilistic Turing machine with {len(self.states)} states and {len(self.signs)} signs>"


def _solve(rows, place):
    """The solution of sparse equations with exact fractions, where the right side is 1 in one place and 0 elsewhere. Each row is a dict."""
    n = len(rows)
    right = [Fraction(k == place) for k in range(n)]
    within = [set() for _ in range(n)]                     # the rows with each unknown
    for k, row in enumerate(rows):
        for j in row:
            within[j].add(k)
    left, order = set(range(n)), []
    for _ in range(n):
        # The unknown k and the row k belong together. First those that change the least.
        k = min(left, key=lambda k: (len(within[k] & left) * len(rows[k]), k))
        left.discard(k)
        order.append(k)
        row, p = rows[k], rows[k][k]
        for i in list(within[k]):
            if i not in left:
                continue
            other = rows[i]
            factor = other.pop(k) / p
            within[k].discard(i)
            for j, x in row.items():
                if j != k:
                    value = other.get(j, 0) - factor*x
                    if value:
                        other[j] = value
                        within[j].add(i)
                    elif j in other:
                        del other[j]
                        within[j].discard(i)
            right[i] -= factor*right[k]
    found = [Fraction(0)] * n
    for k in reversed(order):
        found[k] = (right[k] - sum((x*found[j] for j, x in rows[k].items() if j != k), Fraction(0))) / rows[k][k]
    return found
