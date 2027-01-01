"""Systems with states and steps, and whether statements about time hold in them (model checking)."""

from collections import deque

from ..automata_theory.words import _Machine
from .temporal import Automaton, simple, TemporalFormula

__all__ = ["TransitionSystem", "Trace"]

# ---------------------------------------------------------------------------
# Every state has at least one arrow: where nothing can happen, it stays as it is.
#
# A and E are done from the inside out. Each gives the set of states where it
# holds, which then counts like a variable. "E something" holds where a path
# starts that fits the automaton of temporal.py. Such a path goes around forever
# at the end, in states that can all reach each other (a component). So look for
# the components that have all they need, and go back from there.
# For AG, EF and most others of CTL there is a shorter way without an automaton.
# ---------------------------------------------------------------------------

_STAY = ""


class Trace:
    """One way in which a system can go on.

    See Also
    --------
    TransitionSystem : Makes these, with counterexample and example.

    Examples
    --------
    >>> S = TransitionSystem("red", [("red", "green"), ("green", "green"), ("green", "red")], {"red": ["red"]})
    >>> t = S.counterexample("G F red")
    >>> t
    <trace with 2 states, and then around forever>
    >>> print(t)
    0. red
    1. green
    and it stays there forever
    >>> list(t), t.loop
    (['red', 'green'], 1)
    """

    __slots__ = {"states": "The states, one after the other.",
                 "steps": "The names of the steps between them. There is one more if it goes around at the end.",
                 "loop": "The number of the state where it goes back to after the last one, and so goes around forever. None if what comes after the "
                         "last state doesn't matter."}

    def __init__(self, states, steps, loop=None):
        self.states, self.steps, self.loop = tuple(states), tuple(steps), loop

    def __len__(self):
        return len(self.states)

    def __iter__(self):
        return iter(self.states)

    def __getitem__(self, k):
        return self.states[k]

    def __eq__(self, other):
        return (self.states, self.steps, self.loop) == (other.states, other.steps, other.loop) if isinstance(other, Trace) else NotImplemented

    __hash__ = None

    def __str__(self):
        shown = [_shown(state) for state in self.states]
        wide, lines = max(map(len, shown)), []
        for k, text in enumerate(shown):
            step = self.steps[k] if k < len(self.steps) else ""
            lines.append(f"{k:>{len(str(len(shown)))}}. {text:<{wide if step else 0}}{f'   then {step}' if step else ''}".rstrip())
        if self.loop is not None:
            lines.append(f"and from there back to {self.loop}, again and again" if self.loop < len(shown) - 1 else "and it stays there forever")
        return "\n".join(lines)

    def __repr__(self):
        return f"<trace with {len(self.states)} state{'s' if len(self.states) != 1 else ''}{', and then around forever' if self.loop is not None else ''}>"


def _shown(state):
    return state if isinstance(state, str) else repr(state)


class TransitionSystem(_Machine):
    """A system with states, and steps that lead from one to others, such as a machine, a protocol or several programs at once.

    Parameters
    ----------
    start : a state, or a list or set of states
        Where it can start. A state can be anything that can be in a set, such as a name or a tuple.
    steps : function, dict or iterable of pairs
        What can happen. A function gives a list of all states that can come after a state. A dict has such a function for each kind of step,
        by its name, such as one for each of several programs. Or give pairs of states (v, w), if w can come after v.
    values : dict, optional
        What the names in a TemporalFormula mean: for each one a function that says if it is true in a state, or the states where it is.
    fair : str or list of str, optional
        Names of steps that can't be passed over forever: if it is possible from some time on without a break, it is taken at some
        time. Without this, a program that could go on may wait forever because it is never its turn.
    most : int, optional
        How many states there can be at most.

    Raises
    ------
    ValueError
        If there are more states than that, or ``fair`` has something that isn't the name of a step.

    See Also
    --------
    TemporalFormula : How to write what should hold.
    Program : Proofs for programs with numbers, which have no end of states.
    KripkeModel : Worlds and what is possible in them.

    Notes
    -----
    Only states that can be reached from the start matter, and all of them are looked at. So an answer is certain, for every way in which
    things can happen. If there is nothing that can happen in a state, it stays like that forever. `deadlocks` has these.

    The checks are those of Clarke, Emerson and Sifakis for CTL and of Vardi and Wolper for LTL. They take about as long as there are steps,
    times 2 to the length of the formula at worst.

    ``Plot().draw(system)`` shows the states and steps.

    Examples
    --------
    Two programs want to use a printer. Each one waits, prints and is done again, and only looks if the other one is printing:

    >>> def steps(me):
    ...     def after(state):
    ...         mine, other = state[me], state[1 - me]
    ...         if mine == "waits" and other == "prints":
    ...             return []
    ...         new = {"idle": "waits", "waits": "prints", "prints": "idle"}[mine]
    ...         return [(new, other) if me == 0 else (other, new)]
    ...     return after
    >>> S = TransitionSystem(("idle", "idle"), {"one": steps(0), "two": steps(1)}, {
    ...     "waits": lambda s: s[0] == "waits", "prints": lambda s: s[0] == "prints", "clash": lambda s: s == ("prints", "prints")})
    >>> S
    <TransitionSystem with 8 states and 14 steps>
    >>> S.holds("G not clash")
    True

    But the first one could wait forever, because the second one is always faster:

    >>> S.holds("G (waits -> F prints)")
    False
    >>> print(S.counterexample("G (waits -> F prints)"))
    0. ('idle', 'idle')      then one
    1. ('waits', 'idle')     then two
    2. ('waits', 'waits')    then two
    3. ('waits', 'prints')   then two
    and from there back to 1, again and again
    """

    __slots__ = {"states": "All states that can be reached, those at the start first.", "starts": "The states at the start.",
                 "fair": "The names of the steps that can't be passed over forever.",
                 "_place": "", "_after": "", "_before": "", "_bits": "", "_known": "", "_fair_sets": "", "_dead": ""}

    def __init__(self, start, steps, values=None, fair=(), most=200000):
        self.starts = tuple(dict.fromkeys(start if isinstance(start, (list, set, frozenset)) else [start]))
        if not self.starts:
            raise ValueError("a system needs at least one state to start")
        if callable(steps):
            steps = {_STAY: steps}
        elif not isinstance(steps, dict):
            pairs = {}
            for v, w in steps:
                pairs.setdefault(v, []).append(w)
            steps = {_STAY: lambda state: pairs.get(state, ())}
        self.fair = (fair,) if isinstance(fair, str) else tuple(fair)
        if any(name not in steps for name in self.fair):
            raise ValueError(f"there is no step called {next(name for name in self.fair if name not in steps)!r}")
        self._place, states, self._after, self._dead = {s: k for k, s in enumerate(self.starts)}, list(self.starts), [], []
        k = 0
        while k < len(states):
            arrows = {}                               # {(number of the state, name of the step): None}
            for name, after in steps.items():
                for state in after(states[k]):
                    if state not in self._place:
                        if len(states) >= most:
                            raise ValueError(f"there are more than {most} states. Give a larger most, or make the system smaller")
                        self._place[state] = len(states)
                        states.append(state)
                    arrows[self._place[state], name] = None
            if not arrows:
                self._dead.append(k)
                arrows[k, None] = None
            self._after.append(list(arrows))
            k += 1
        self.states = tuple(states)
        self._before = [[] for _ in states]
        for k, arrows in enumerate(self._after):
            for j in dict.fromkeys(j for j, _ in arrows):
                self._before[j].append(k)
        self._bits = {}
        for name, some in (values or {}).items():
            if callable(some):
                self._bits[name] = {k for k, s in enumerate(states) if some(s)}
            else:
                some = set(some)
                self._bits[name] = {k for k, s in enumerate(states) if s in some}
        self._known, self._fair_sets = {}, None

    # ----- asking -----

    def holds(self, formula):
        """Does a TemporalFormula, or its text, hold from every start on?"""
        return set(range(len(self.starts))) <= self._where(self._state(formula))

    def where(self, formula):
        """The states where it holds, as a list. Without an A or E it must hold for all ways to go on from there."""
        return [self.states[k] for k in sorted(self._where(self._state(formula)))]

    def counterexample(self, formula):
        """A Trace that shows why a formula doesn't hold, or None if it holds.

        It can only show what is wrong with one way to go on. So a formula with an E that doesn't hold gives a ValueError, because there you would
        have to see all ways."""
        tree = self._state(formula)
        where = self._where(tree)
        bad = [k for k in range(len(self.starts)) if k not in where]
        if not bad:
            return None
        found = self._why_not(tree, bad[0])
        if found is None:
            raise ValueError("this says that there is a way, so a single trace can't show that there is none")
        return found

    def example(self, formula):
        """A Trace from a start on where a formula without A and E holds, or None if there is none."""
        tree = TemporalFormula(formula)._tree
        if tree[0] == "E":
            tree = tree[1]
        tree = self._with_states(simple(tree))
        return next((found for k in range(len(self.starts)) for found in [self._path(tree, k)] if found is not None), None)

    def deadlocks(self):
        """The states where nothing can happen."""
        return [self.states[k] for k in self._dead]

    def trace(self, state):
        """A shortest Trace from a start to a state, or to one where a function gives True. None if there is none."""
        goal = state if callable(state) else lambda s: s == state
        came = {k: None for k in range(len(self.starts))}
        todo = deque(came)
        while todo:
            k = todo.popleft()
            if goal(self.states[k]):
                return self._told(came, k)
            for j, name in self._after[k]:
                if j not in came:
                    came[j] = k, name
                    todo.append(j)
        return None

    def _told(self, came, k):
        numbers, names = [k], []
        while came[k] is not None:
            k, name = came[k]
            numbers.append(k)
            names.append(name or "")
        return Trace([self.states[j] for j in reversed(numbers)], reversed(names))

    # ----- where a formula holds -----

    @staticmethod
    def _state(formula):
        """The tree of a formula about states: what has no A or E in front is about all ways to go on."""
        tree = TemporalFormula(formula)._tree

        def about_time(tree):
            return tree[0] in ("X", "F", "G", "U", "W", "R") or tree[0] not in ("A", "E", "var") and any(map(about_time, tree[1:]))
        return simple(("A", tree) if about_time(tree) else tree)

    def _where(self, tree):
        """The numbers of the states where a simple formula about states holds."""
        if tree not in self._known:
            self._known[tree] = self._worked_out(tree)
        return self._known[tree]

    def _worked_out(self, tree):
        op, every = tree[0], range(len(self.states))
        if op in ("true", "false"):
            return set(every) if op == "true" else set()
        if op == "state":
            return self._known[tree]
        if op == "var":
            if tree[1] not in self._bits:
                raise ValueError(f"{tree[1]} isn't one of the values of this system")
            return self._bits[tree[1]]
        if op == "not":
            return set(every) - self._where(tree[1])
        if op in ("and", "or"):
            first, *rest = map(self._where, tree[1:])
            return first.intersection(*rest) if op == "and" else first.union(*rest)
        if op == "A":
            return set(every) - self._some_way(simple(tree[1], False))
        return self._some_way(tree[1])

    def _with_states(self, tree):
        """A formula about one way to go on, with a variable for each part that is only about a state."""
        if tree[0] in ("U", "R", "X"):
            return (tree[0], *map(self._with_states, tree[1:]))
        if tree[0] in ("and", "or") and not self._about_state(tree):
            return (tree[0], *map(self._with_states, tree[1:]))
        if tree[0] in ("true", "false", "var") or tree[0] == "not":
            self._where(tree)                         # so that an unknown name is noticed here
            return tree
        new = "state", tree
        self._known[new] = self._where(tree)
        return new

    def _about_state(self, tree):
        return tree[0] not in ("X", "U", "R") and (tree[0] not in ("and", "or") or all(map(self._about_state, tree[1:])))

    def _some_way(self, tree):
        """Where some way to go on makes a formula true."""
        tree = self._with_states(tree)
        if self._about_state(tree):
            return self._where(tree) & self._fair_states()
        if all(map(self._about_state, tree[1:])):
            if tree[0] == "X":
                some = self._where(tree[1]) & self._fair_states()
                return {k for j in some for k in self._before[j]}
            if tree[0] == "U":
                return self._back(self._where(tree[2]) & self._fair_states(), self._where(tree[1]))
            if tree[0] == "R":                        # b until a and b, or b forever
                a, b = map(self._where, tree[1:])
                return self._back(a & b & self._fair_states() | self._forever(b), b)
        automaton = Automaton(tree)
        product = self._product(automaton, range(len(self.states)))
        good = self._good(product, automaton)
        before = {}
        for pair, arrows in product.items():
            for other, _ in arrows:
                before.setdefault(other, []).append(pair)
        todo, seen = list(good), set(good)
        while todo:
            for pair in before.get(todo.pop(), ()):
                if pair not in seen:
                    seen.add(pair)
                    todo.append(pair)
        starts = set(automaton.starts)
        return {k for k, q in seen if q in starts}

    def _back(self, goal, through):
        """The states from where a way through some states leads to the goal."""
        found, todo = set(goal), list(goal)
        while todo:
            for k in self._before[todo.pop()]:
                if k not in found and k in through:
                    found.add(k)
                    todo.append(k)
        return found

    def _forever(self, some):
        """The states where a fair way starts that never leaves these."""
        arrows = {k: [(j, name) for j, name in self._after[k] if j in some] for k in some}
        good = set().union(*(part for part in _components(arrows) if self._is_fair(part, arrows, lambda k: k)))
        return self._back(good, some)

    def _fair_states(self):
        if self._fair_sets is None:
            self._fair_sets = self._forever(set(range(len(self.states)))) if self.fair else set(range(len(self.states)))
        return self._fair_sets

    def _is_fair(self, part, arrows, state):
        """Can it go around in this component forever without being unfair to a step? state gives the number of the state."""
        if len(part) == 1:
            k, = part
            if not any(j == k for j, _ in arrows[k]):
                return False
        for fair in self.fair:
            if not any(name == fair and j in part for k in part for j, name in arrows[k]) and \
                    all(any(name == fair for _, name in self._after[state(k)]) for k in part):
                return False
        return True

    # ----- with an automaton -----

    def _fits(self, k, now):
        return all((k in self._where(f[1])) != True if f[0] == "not" else k in self._where(f) for f in now)

    def _product(self, automaton, starts):
        """{(state, state of the automaton): [(the next pair, name of the step)]}, as far as it can be reached."""
        fits = {}

        def can(k, q):
            if (k, q) not in fits:
                fits[k, q] = self._fits(k, automaton.now[q])
            return fits[k, q]
        todo = [(k, q) for k in starts for q in automaton.starts if can(k, q)]
        found = dict.fromkeys(todo)
        for pair in todo:
            k, q = pair
            found[pair] = arrows = [((j, r), name) for j, name in self._after[k] for r in automaton.next[q] if can(j, r)]
            for other, _ in arrows:
                if other not in found:
                    found[other] = None
                    todo.append(other)
        return found

    def _good(self, product, automaton):
        """The pairs in components where a path can stay forever with all that it needs."""
        found = set()
        for part in _components(product):
            if all(any(q in again for _, q in part) for again in automaton.again) and self._is_fair(part, product, lambda pair: pair[0]):
                found |= part
        return found

    def _path(self, tree, start):
        """A Trace from a state where a formula about one way holds, or None."""
        automaton = Automaton(tree)
        product = self._product(automaton, [start])
        good = self._good(product, automaton)
        end = None
        came = {pair: None for pair in product if pair[0] == start and pair[1] in automaton.starts}
        todo = deque(came)
        fair = self._fair_states()
        while todo:
            pair = todo.popleft()
            if pair in good or pair[1] in automaton.free and pair[0] in fair:
                end = pair
                break
            for other, name in product[pair]:
                if other not in came:
                    came[other] = pair, name
                    todo.append(other)
        if end is None:
            return None
        pairs, names = [end], []
        while came[pairs[-1]] is not None:
            pair, name = came[pairs[-1]]
            pairs.append(pair)
            names.append(name or "")
        pairs, names = pairs[::-1], names[::-1]
        if end[1] in automaton.free:                  # what comes after this doesn't matter, and the last step may be needless too
            if len(pairs) > 1 and not automaton.now[end[1]]:
                pairs, names = pairs[:-1], names[:-1]
            return Trace([self.states[k] for k, _ in pairs], names)
        part = next(part for part in _components({p: [(o, n) for o, n in product[p] if o in good] for p in good}) if end in part)
        loop = len(pairs) - 1

        def walk(goal):
            """Go to the next pair or step that is a goal, inside the component."""
            came, todo = {pairs[-1]: None}, deque([pairs[-1]])
            while todo:
                pair = todo.popleft()
                for other, name in product[pair]:
                    if other not in part:
                        continue
                    if goal(pair, other, name):
                        back = [(other, name)]
                        while came[pair] is not None:
                            before, how = came[pair]
                            back.append((pair, how))
                            pair = before
                        for other, name in reversed(back):
                            pairs.append(other)
                            names.append(name or "")
                        return
                    if other not in came:
                        came[other] = pair, name
                        todo.append(other)
        for again in automaton.again:
            if not any(q in again for _, q in pairs[loop:]):
                walk(lambda pair, other, name, again=again: other[1] in again)
        for step in self.fair:
            taken = any(name == step for name in names[loop:])
            if not taken and all(any(name == step for _, name in self._after[k]) for k, _ in pairs[loop:]):
                if any(name == step and o in part for p in part for o, name in product[p]):
                    walk(lambda pair, other, name, step=step: name == step)
                else:
                    walk(lambda pair, other, name, step=step: all(n != step for _, n in self._after[other[0]]))
        if len(pairs) - 1 == loop or pairs[-1] != pairs[loop]:
            first = pairs[loop]
            walk(lambda pair, other, name: other == first)
        numbers = [k for k, _ in pairs[:-1]]
        while loop and numbers[loop - 1] == numbers[-1] and names[loop - 1] == names[-1]:       # it goes around from earlier on already
            numbers.pop()
            names.pop()
            loop -= 1
        return Trace([self.states[k] for k in numbers], names, loop)

    def _why_not(self, tree, k):
        """A Trace from state k where a formula about states is false, or None if one trace can't show that."""
        op = tree[0]
        if op == "A":
            found = self._path(self._with_states(simple(tree[1], False)), k)
            if found.loop is not None:
                return found
            # The last state can be where another "for all ways" is false, so go on with that.
            last, inner = self._place[found.states[-1]], self._inner(simple(tree[1]))
            for part in inner:
                if last not in self._where(part):
                    more = self._why_not(part, last)
                    if more is not None and len(more) > 1:
                        loop = None if more.loop is None else more.loop + len(found) - 1
                        return Trace(found.states + more.states[1:], found.steps + more.steps, loop)
            return found
        if op == "and":
            return next(self._why_not(part, k) for part in tree[1:] if k not in self._where(part))
        if op == "or":
            found = [self._why_not(part, k) for part in tree[1:]]
            return None if None in found else max(found, key=len)
        if op == "E":
            return None
        return Trace([self.states[k]], [])

    def _inner(self, tree):
        """The largest "for all ways" in a formula."""
        if tree[0] == "A":
            return [tree]
        return [part for inner in tree[1:] if isinstance(inner, tuple) for part in self._inner(inner)]

    # ----- drawing and text -----

    def _label(self, k):
        true = [name for name, some in self._bits.items() if k in some]
        return f"{_shown(self.states[k])}: {', '.join(true)}" if true else _shown(self.states[k])

    def _arrows(self):
        """For Plot.draw: the steps, the states at the start, and none with a second ring."""
        labels = [self._label(k) for k in range(len(self.states))]
        found = [(labels[k], labels[j], str(name)) for k, arrows in enumerate(self._after) for j, name in arrows if name is not None]
        return found, labels[:len(self.starts)], []

    def _shown_states(self):
        return [self._label(k) for k in range(len(self.states))]

    def graph(self):
        """The states as a DirectedGraph, with an edge wherever a step leads from one to another."""
        from ..graph_theory import DirectedGraph
        return DirectedGraph([(self.states[k], self.states[j]) for k, arrows in enumerate(self._after)
                              for j in dict.fromkeys(j for j, name in arrows if name is not None)], on=self.states)

    def __len__(self):
        return len(self.states)

    def __repr__(self):
        count = sum(name is not None for arrows in self._after for _, name in arrows)
        return f"<TransitionSystem with {len(self.states)} state{'s' if len(self.states) != 1 else ''} and {count} step{'s' if count != 1 else ''}>"


def _components(arrows):
    """The sets of things that can all reach each other (Tarjan's method, without recursion)."""
    number, low, on, stack, found = {}, {}, set(), [], []
    for start in arrows:
        if start in number:
            continue
        number[start] = low[start] = len(number)
        stack.append(start)
        on.add(start)
        todo = [(start, iter(arrows[start]))]
        while todo:
            v, rest = todo[-1]
            for w, _ in rest:
                if w not in number:
                    number[w] = low[w] = len(number)
                    stack.append(w)
                    on.add(w)
                    todo.append((w, iter(arrows[w])))
                    break
                if w in on:
                    low[v] = min(low[v], number[w])
            else:
                todo.pop()
                if todo:
                    low[todo[-1][0]] = min(low[todo[-1][0]], low[v])
                if low[v] == number[v]:
                    part = set()
                    while v not in part:
                        part.add(stack.pop())
                    on -= part
                    found.append(part)
    return found
