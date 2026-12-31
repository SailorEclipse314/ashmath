"""Turing machines: a head that moves over an endless tape, and reads and writes one sign at a time."""

import re

from ..automata_theory.words import _count, _in_order, _letters, _Machine, _word

__all__ = ["TuringMachine"]

_MOVES = {"L": -1, "R": 1, "N": 0}


class TuringRun:
    """How far a Turing machine got."""

    __slots__ = {"halted": "Did it stop by itself?", "accepted": "Did it stop in an accepting state? If it didn't stop, this is "
                 "None.", "steps": "How many steps it took.", "state": "The state at the end.", "head": "Where the head is. The "
                 "first sign of the input is at 0.", "left": "The place of the first sign in cells.", "cells": "The part of the "
                 "tape where the head was, or where the input was, as a tuple.", "_blank": ""}

    def __init__(self, halted, accepted, steps, state, head, left, cells, blank):
        self.halted, self.accepted, self.steps, self.state = halted, accepted, steps, state
        self.head, self.left, self.cells, self._blank = head, left, cells, blank

    @property
    def tape(self):
        """What is on the tape, without the blank cells at both ends."""
        cells = list(self.cells)
        while cells and cells[-1] == self._blank:
            cells.pop()
        k = next((k for k, c in enumerate(cells) if c != self._blank), 0)
        return _word(cells[k:])

    def count(self, sign=None):
        """How often a sign is on the tape. Without one, how many cells aren't blank."""
        return sum(c != self._blank if sign is None else c == sign for c in self.cells)

    def __repr__(self):
        return f"<{'halted' if self.halted else 'still running'} after {self.steps} steps in state {self.state}>"


class TuringMachine(_Machine):
    """A Turing machine with one tape.

    Parameters
    ----------
    rules : dict, iterable of tuples, or str
        ``{(state, sign): (write, move, next_state)}``, or a list of (state, sign, write, move, next_state). A move is "L", "R"
        or "N", for left, right or not at all. The short text of busy beavers works too, such as "1RB1LB_1LA1RZ": for the
        states A, B, ... what they do when they read 0, 1, ..., and ``---`` where there is no rule.
    start : state, optional
        Where it starts. Without it, it is the state of the first rule.
    accept : iterable of states, optional
        The states in which it accepts if it halts there.
    blank : optional
        What is in all other cells of the tape, "_" or for the short text "0".

    Raises
    ------
    ValueError
        If a rule can't be read, or there are two for the same state and sign.

    See Also
    --------
    busy_beaver : The small machines that run the longest.
    FiniteAutomaton, PushdownAutomaton : Machines that can do less.
    LambdaTerm, RecursiveFunction, RegisterMachine : Other ways to compute, which can do the same.
    Plot.draw : Draws the states.
    Plot.tape : Draws the tape, step by step. TuringMachine.animate lets it run.

    Notes
    -----
    The input is on the tape, with the head on its first sign. The machine halts when no rule fits.

    No method can say for every machine if it halts. halts() runs it, and also notices when it repeats itself, in the same
    place or while it moves along the tape. If it finds neither, the answer is None, for unknown.

    Examples
    --------
    >>> add_one = TuringMachine({("right", "0"): ("0", "R", "right"), ("right", "1"): ("1", "R", "right"),
    ...                          ("right", "_"): ("_", "L", "carry"), ("carry", "1"): ("0", "L", "carry"),
    ...                          ("carry", "0"): ("1", "N", "done"), ("carry", "_"): ("1", "N", "done")})
    >>> add_one.run("1011").tape
    '1100'
    >>> beaver = TuringMachine("1RB1LB_1LA1RZ")
    >>> run = beaver.run()
    >>> run.steps, run.count("1"), run.halted
    (6, 4, True)
    >>> TuringMachine("1RB1LZ_1LA1RB").halts(), TuringMachine("1RB1LZ_1RA0LB").halts()
    (True, False)
    """

    __slots__ = {"rules": "All rules as a dict {(state, sign): (write, move, next state)}.", "start": "Where it starts.",
                 "accept": "The set of accepting states.", "blank": "The sign in empty cells.", "states": "All states, as a tuple.",
                 "signs": "All signs, as a tuple with the blank first."}

    def __init__(self, rules, start=None, accept=(), blank=None):
        if isinstance(rules, str):
            given, blank = _read(rules), "0" if blank is None else blank
        elif hasattr(rules, "items"):
            given = []
            for key, value in rules.items():
                if not isinstance(key, tuple) or len(key) != 2 or not isinstance(value, (tuple, list, str)) or len(value) != 3:
                    raise ValueError(f"{key!r}: {value!r} must be (state, sign): (write, move, next state)")
                given.append((*key, *value))
        else:
            given = [tuple(rule) for rule in rules]
        self.blank = "_" if blank is None else blank
        self.rules = {}
        for rule in given:
            if len(rule) != 5 or rule[3] not in _MOVES:
                raise ValueError(f"{rule!r} must be (state, sign, write, move, next state), where move is L, R or N")
            p, a, b, move, q = rule
            if self.rules.setdefault((p, a), (b, move, q)) != (b, move, q):
                raise ValueError(f"there are two rules for the state {p} and the sign {a}")
        if start is None:
            if not given:
                raise ValueError("a machine without rules needs a start")
            start = given[0][0]
        self.start = start
        self.accept = frozenset([accept] if isinstance(accept, str) else accept)
        self.states = tuple(dict.fromkeys([start] + [q for rule in given for q in (rule[0], rule[4])] + list(self.accept)))
        self.signs = tuple(dict.fromkeys([self.blank] + _in_order(a for rule in given for a in rule[1:3])))

    def _ready(self, tape):
        """The rules in numbers, for speed: for state*signs + sign the new sign, the move and the new state*signs, or None."""
        letters = _letters(tape)
        signs = list(dict.fromkeys(self.signs + letters))
        place, state, n = {a: k for k, a in enumerate(signs)}, {q: k for k, q in enumerate(self.states)}, len(signs)
        table = [None] * (n * len(self.states))
        for (p, a), (b, move, q) in self.rules.items():
            table[state[p] * n + place[a]] = place[b], _MOVES[move], state[q] * n
        return signs, table, [place[a] for a in letters] or [0], state[self.start] * n

    def run(self, tape="", steps=100_000):
        """Run it with this input, for at most so many steps. The result has halted, accepted, steps, state, tape (without the
        blanks around it), head, cells, left and count(sign)."""
        _count(steps, "steps")
        signs, table, cells, state = self._ready(tape)
        head, left, done = 0, 0, 0                         # head counts from the first of the cells
        size = len(cells)
        while done < steps:
            rule = table[state + cells[head]]
            if rule is None:
                break
            cells[head], move, state = rule
            head += move
            done += 1
            if head < 0:                                   # make room, always as much as there is already
                cells[:0] = [0] * size
                head += size
                left -= size
                size *= 2
            elif head >= size:
                cells += [0] * size
                size *= 2
        halted = table[state + cells[head]] is None
        first = next((k for k, c in enumerate(cells) if c), head)
        last = next((k for k in range(size - 1, -1, -1) if cells[k]), head)
        first, last = min(first, head), max(last, head)
        name = self.states[state // len(signs)]
        return TuringRun(halted, name in self.accept if halted else None, done, name, head + left, first + left,
                         tuple(signs[c] for c in cells[first:last + 1]), self.blank)

    def history(self, tape="", steps=20):
        """The tape at the start and after each step, as a list of (state, head, cells). All cells are equally long tuples that start
        at the same place, and head counts from their start."""
        return self._history(tape, steps)[0]

    def _history(self, tape, steps):
        signs, moments = self._moments(tape, steps)
        found = [(state, head, dict(now)) for state, head, now in moments]
        low = min(min(h for _, h, _ in found), 0)
        high = max(max(h for _, h, _ in found), max(found[-1][2]))
        return [(state, h - low, tuple(signs[row.get(k, 0)] for k in range(low, high + 1))) for state, h, row in found], signs

    def _moments(self, tape, steps):
        """All signs, and an iterator with (state, head, cells) at the start and after each step. cells is one dict from places to
        the numbers of signs, and it changes from step to step."""
        signs, table, cells, state = self._ready(tape)
        _count(steps, "steps")

        def walk(state):
            now, head = dict(enumerate(cells)), 0
            for _ in range(steps + 1):
                yield self.states[state // len(signs)], head, now
                rule = table[state + now.get(head, 0)]
                if rule is None:
                    return
                now[head], move, state = rule
                head += move
        return signs, walk(state)

    def picture(self, tape="", steps=100):
        """The tape as rows of numbers, one for each step, the last one first. Each sign has a number from 0 up. To see the tape,
        use Plot.tape, which also shows the head and the states."""
        rows, signs = self._history(tape, steps)
        place = {a: k for k, a in enumerate(signs)}
        return [[place[c] for c in cells] for _, _, cells in rows[::-1]]

    def animate(self, tape="", steps=None, states=True, full=False, cells=None, **settings):
        """A plot in which the machine runs: its tape, the head, and the states with the rule that comes next.

            TuringMachine("1RB1LB_1LA1RZ").animate().show()
            busy_beaver(4).animate(full=True).show()             # all of the tape, not only the part around the head

        Press Play in the page, or move the slider to go to any step. The page can also save it as a GIF.

        There is no limit to the steps. A machine that doesn't halt within 1000 goes on for as long as it plays, and a slider for
        the first 100 is only the start: it gets longer when the machine is at its end. Type any step into the box beside it, such as
        47176870 for busy_beaver(5), or choose a higher speed. With steps=50 the slider has 50 steps and then it starts again, but
        with "keep growing" below it (or p.sliders["step"].end = "grow") the machine goes on after those too, until it halts.

        A tape with more than 19 cells moves along, with the head in the middle. cells=51 shows 51 of them, and full=True all that
        were ever used: the cells get smaller as the tape gets longer. The page has both under Style, below the name of the machine.

        states=False leaves out the picture of the states, which gets crowded if there are many. The settings are those of Plot, such
        as title or theme."""
        from ..plotting import Plot
        from ..plotting.tapes import _FIRST, _Run
        p = Plot(**dict({"legend": False}, **settings))
        last = _Run(self, tape, steps).last
        slider = p.slider("step", 0, low=0, high=_FIRST if last is None else max(1, last), step=1, end="grow" if last is None else "loop")
        p.tape(self, tape, steps, at=slider, states=states, full=full, cells=cells)
        return p

    def accepts(self, tape, steps=100_000):
        """Does it halt in an accepting state? None if it isn't known if it halts."""
        halts = self.halts(tape, steps)
        return self.run(tape, steps).accepted if halts else halts

    def halts(self, tape="", steps=100_000):
        """Does it halt with this input? The answer is None if it is still running after so many steps, and doesn't repeat itself."""
        _count(steps, "steps")
        signs, table, cells, state = self._ready(tape)
        n = len(signs)
        seen, todo = {state // n}, [state // n]            # can a missing rule come up at all?
        missing = False
        for p in todo:
            for rule in table[p * n:p * n + n]:
                if rule is None:
                    missing = True
                elif rule[2] // n not in seen:
                    seen.add(rule[2] // n)
                    todo.append(rule[2] // n)
        if not missing:
            return False
        tape = dict(enumerate(cells))
        head, low, high = 0, 0, len(cells) - 1
        same = (state, head, dict(tape))                   # what it was like at some step, to see if it comes again
        again = 1                                          # when to remember the next one
        edge = {-1: None, 1: None}                         # the same for when the head went further than ever before
        for done in range(1, steps + 1):
            rule = table[state + tape.get(head, 0)]
            if rule is None:
                return True
            tape[head], move, state = rule
            head += move
            for side in (-1, 1):
                if edge[side] and (head - edge[side][4]) * side < 0:
                    edge[side][4] = head                   # how far back it was since then
            if not low <= head <= high:
                side = -1 if head < low else 1
                low, high = min(low, head), max(high, head)
                old = edge[side]
                if old and old[0] == state:
                    # It does the same again if all cells that it read since then look as they did before, moved along.
                    by = head - old[1]
                    if all(old[2].get(k, 0) == tape.get(k + by, 0) for k in range(min(old[4], old[1]), max(old[4], old[1]) + 1)):
                        return False
                if not old or done >= 2 * old[3]:
                    edge[side] = [state, head, dict(tape), done, head]
            if state == same[0] and head == same[1] and all(
                    tape.get(k, 0) == same[2].get(k, 0) for k in range(low, high + 1)):
                return False
            if done == again:
                same, again = (state, head, dict(tape)), 2 * again
        return True if table[state + tape.get(head, 0)] is None else None

    def _arrows(self):
        return [(p, q, f"{a} → {b}, {move}") for (p, a), (b, move, q) in self.rules.items()], [self.start], self.accept

    def _made_by(self):        # for saving plots
        return "TuringMachine", ([(p, a, b, move, q) for (p, a), (b, move, q) in self.rules.items()], self.start,
                                 [x for x in self.states if x in self.accept], self.blank)

    def __str__(self):
        """The short text, if the states and signs allow it, or a rule in each line."""
        names = "ABCDEFGHIJKLMNOPQRSTUVWXY"
        states = _in_order({p for p, _ in self.rules} | {self.start})
        signs = _in_order(self.signs)
        if self.start == "A" and states == list(names[:len(states)]) and self.blank == "0" and signs == list("0123456789"[:len(signs)]) \
                and all(q in states or q == "Z" for _, _, q in self.rules.values()) and all(m != "N" for _, m, _ in self.rules.values()):
            return "_".join("".join("".join(self.rules.get((p, a), "---")) for a in signs) for p in states)
        return "\n".join(f"{p}, {a} → {b}, {move}, {q}" for (p, a), (b, move, q) in self.rules.items())

    def __repr__(self):
        text = str(self)
        return f"TuringMachine({text!r})" if text.count("\n") == 0 and "→" not in text else \
            f"<Turing machine with {len(self.states)} states and {len(self.signs)} signs>"


def _read(text):
    """The rules of a text such as 1RB1LB_1LA1RZ."""
    found, parts = [], text.strip().split("_")
    for p, part in zip("ABCDEFGHIJKLMNOPQRSTUVWXY", parts):
        if len(part) % 3 or len(part) != len(parts[0]) or len(parts) > 25 or not part:
            raise ValueError(f"{text!r} isn't a machine such as 1RB1LB_1LA1RZ")
        for a in range(len(part) // 3):
            rule = part[3 * a:3 * a + 3]
            if rule == "---":
                continue
            if not re.fullmatch(r"[0-9][LR][A-Z]", rule):
                raise ValueError(f"{rule!r} isn't a rule such as 1RB")
            found.append((p, str(a), *rule))
    return found
