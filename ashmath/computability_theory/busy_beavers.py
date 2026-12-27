"""Busy beavers: the machines that run the longest and still halt."""

from collections import namedtuple

from ..automata_theory.words import _count
from .turing import TuringMachine

__all__ = ["busy_beaver", "busy_beaver_search"]

BusyBeaverSearch = namedtuple("BusyBeaverSearch", ["steps", "machine", "machines", "undecided"])

_CHAMPIONS = {(1, 2): "1RZ---", (2, 2): "1RB1LB_1LA1RZ", (3, 2): "1RB1RZ_1LB0RC_1LC1LA", (4, 2): "1RB1LB_1LA0LC_1RZ1LD_1RD0RA",
              (5, 2): "1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA", (2, 3): "1RB2LB1RZ_2LA2RB1LB",
              (2, 4): "1RB2LA1RA1RA_1LB1LA3RB1RZ"}


def busy_beaver(states, colors=2):
    """The Turing machine that takes the most steps on an empty tape, of all with so many states that halt.

    Parameters
    ----------
    states : int
        From 1 to 5, or 2 for 3 or 4 colors. The state in which it halts doesn't count.
    colors : int, optional
        How many signs there are, with the blank one.

    Returns
    -------
    TuringMachine
        The machine. A blank cell is "0".

    Raises
    ------
    ValueError
        If nobody knows which one it is.

    See Also
    --------
    busy_beaver_search : Finds it, for few states.
    TuringMachine : run gives the number of steps.

    Notes
    -----
    With 2 colors the numbers of steps are 1, 6, 21, 107 and 47176870. The last one was conjectured in 1990 and proven in
    2024. For 6 states the number is so large that it isn't known, and no program can find it for every number
    of states: then you could decide which machines halt.

    run stops after 100,000 steps unless you allow more. The one with 5 states takes some seconds.

    Examples
    --------
    >>> [busy_beaver(n).run().steps for n in range(1, 5)]
    [1, 6, 21, 107]
    >>> busy_beaver(5)
    TuringMachine('1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA')
    >>> busy_beaver(2, colors=4).run(steps=10**7).steps
    3932964
    """
    _count(states, "states", 1)
    _count(colors, "colors", 2)
    if (states, colors) not in _CHAMPIONS:
        raise ValueError(f"nobody knows the busy beaver with {states} states and {colors} colors")
    return TuringMachine(_CHAMPIONS[states, colors])


def busy_beaver_search(states, colors=2, steps=1000):
    """Look at all Turing machines with so many states, and find the one that takes the most steps and halts.

    Parameters
    ----------
    states : int
        How many states there are, without the one in which it halts. 3 takes some seconds, and 4 much longer.
    colors : int, optional
        How many signs there are, with the blank one.
    steps : int, optional
        How many steps to try with each machine.

    Returns
    -------
    BusyBeaverSearch
        steps and machine of the best one, machines, which is how many it looked at, and undecided, a list
        of those that didn't halt in these steps and don't repeat themselves either. If that list is empty, the
        answer is proven.

    Raises
    ------
    ValueError
        If there are too few states or colors.

    See Also
    --------
    busy_beaver : The known ones.
    TuringMachine.halts : How it decides.

    Notes
    -----
    It starts with a machine without rules. When a machine needs a rule that it doesn't have, that is where it could halt, and
    each possible rule there gives a new machine to look at. Machines that only differ in the names of states or in left
    and right come up once.

    Examples
    --------
    >>> found = busy_beaver_search(2)
    >>> found.steps, found.undecided
    (6, [])
    """
    _count(states, "states", 1)
    _count(colors, "colors", 2)
    _count(steps, "steps", 1)
    names = "ABCDEFGHIJKLMNOPQRSTUVWXY"[:states]
    if len(names) < states or colors > 10:
        raise ValueError("this works with at most 25 states and 10 colors")
    signs = "0123456789"[:colors]
    best, champion, count, undecided = 1, {("A", "0"): ("1", "R", "Z")}, 1, []
    # The first rule goes to the right, and to B, or it halts at once or never leaves the blank part of the tape.
    todo = [{("A", "0"): (sign, "R", "B")} for sign in signs[:2]] if states > 1 else []
    while todo:
        rules = todo.pop()
        count += 1
        machine = TuringMachine(rules, start="A", blank="0")
        run = machine.run(steps=steps)
        if not run.halted:
            if machine.halts(steps=steps) is None:
                undecided.append(machine)
            continue
        cell = run.cells[run.head - run.left]
        if run.steps + 1 > best:
            best, champion = run.steps + 1, dict(rules)
            champion[run.state, cell] = "1", "R", "Z"
        if len(rules) == states * colors - 1:              # the last place without a rule must be where it halts
            continue
        used = {q for _, _, q in rules.values()} | {"A"}
        written = {w for w, _, _ in rules.values()} | {"0"} | {a for _, a in rules}
        next_states = [q for q in names if q in used] + [q for q in names if q not in used][:1]
        next_signs = [a for a in signs if a in written] + [a for a in signs if a not in written][:1]
        for q in next_states:
            for a in next_signs:
                for move in "LR":
                    new = dict(rules)
                    new[run.state, cell] = a, move, q
                    todo.append(new)
    return BusyBeaverSearch(best, TuringMachine(champion, start="A", blank="0"), count, undecided)
