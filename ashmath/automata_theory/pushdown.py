"""Pushdown automata: finite automata with a stack, on which they can remember as much as they need."""

from .words import _in_order, _letters, _Machine, _word

__all__ = ["PushdownAutomaton"]


class _Variable(tuple):
    """(p, x, q), so that it can't be mistaken for a letter."""


class PushdownAutomaton(_Machine):
    """A pushdown automaton: a machine with states and a stack.

    Parameters
    ----------
    transitions : iterable of tuples
        Each one is (state, letter, top, next_state, push). It reads the letter, takes top from the top of the stack, and
        puts push there, whose first sign is then on top. The letter "" reads nothing, the top "" takes nothing, and the push ""
        puts nothing there. A push with signs of several letters is a tuple.
    start : state
        Where it starts.
    accept : iterable of states, optional
        The states in which a word may end. Without it, a word may end when the stack is empty.
    bottom : optional
        What is on the stack at the start, or "" for nothing.

    Raises
    ------
    ValueError
        If a transition doesn't have five parts.

    See Also
    --------
    Grammar : The same languages as rules. Its method pushdown gives such a machine.
    FiniteAutomaton : The same without a stack.
    TuringMachine : With a tape instead.
    Plot.draw : Draws it.

    Notes
    -----
    It accepts a word if there is a way through all of its letters to an accepting state or an empty stack. There can
    be several ways, or steps that go on forever without a letter. The answer is always exact, because it
    is worked out with the grammar of the machine.

    Examples
    --------
    >>> M = PushdownAutomaton([("push", "a", "", "push", "A"), ("push", "b", "A", "pop", ""), ("pop", "b", "A", "pop", ""),
    ...                        ("pop", "", "Z", "end", "")], start="push", accept=["end"])
    >>> M.accepts("aaabbb"), M.accepts("aab")
    (True, False)
    >>> for state, rest, stack in M.run("aabb"):
    ...     print(f"{state:5} {rest:5} {stack}")
    push  aabb  Z
    push  abb   AZ
    push  bb    AAZ
    pop   b     AZ
    pop         Z
    end         
    >>> M.grammar().words(3)
    ['ab', 'aabb', 'aaabbb']
    """

    __slots__ = {"states": "All states, as a tuple.", "alphabet": "All letters, as a tuple.", "transitions": "All steps, as "
                 "tuples (state, letter, top, next state, push), where push is a tuple.", "start": "The state where it starts.",
                 "accept": "The set of accepting states, or None if the empty stack accepts.", "bottom": "What is on the stack at "
                 "the start.", "_known": ""}

    def __init__(self, transitions, start, accept=None, bottom="Z"):
        found = []
        for item in transitions:
            item = tuple(item)
            if len(item) != 5:
                raise ValueError(f"{item!r} must be (state, letter, top, next state, push)")
            found.append(item[:4] + (tuple(item[4]) if isinstance(item[4], (str, tuple, list)) else (item[4],),))
        self.transitions, self.start, self.bottom, self._known = tuple(found), start, bottom, {}
        accept = [accept] if isinstance(accept, (str, tuple, int)) else accept
        self.accept = None if accept is None else frozenset(accept)
        self.states = tuple(dict.fromkeys([start] + [q for t in found for q in (t[0], t[3])] + list(accept or ())))
        self.alphabet = tuple(_in_order(t[1] for t in found if t[1] != ""))

    def is_deterministic(self):
        """Is there never more than one step that fits?"""
        for k, (p, a, top, _, _) in enumerate(self.transitions):
            for q, b, other, _, _ in self.transitions[:k]:
                if p == q and (a == b or "" in (a, b)) and (top == other or "" in (top, other)):
                    return False
        return True

    def _rules(self):
        """Rules with variables (p, x, q): what can be read from state p to q while x goes off the stack. It comes with
        the step that belongs to each rule."""
        if "rules" in self._known:
            return self._known["rules"]
        under, begin, end = ("under",), ("begin",), ("end",)      # a sign below the stack, and two more states
        signs = {x for t in self.transitions for x in (t[2], *t[4]) if x != ""} | {under} | ({self.bottom} - {""})
        moves = [(begin, "", under, self.start, ((self.bottom,) if self.bottom != "" else ()) + (under,), None)]
        for t in self.transitions:
            p, a, top, q, push = t
            moves += [(p, a, x, q, push + ((x,) if top == "" else ()), t) for x in (signs if top == "" else [top])]
        if self.accept is None:
            moves += [(p, "", under, end, (), None) for p in self.states]
        else:
            moves += [(p, "", x, end, (), None) for p in self.accept for x in signs]
            moves += [(end, "", x, end, (), None) for x in signs]
        ends, found, more = {}, {}, True
        while more:
            more = False
            for p, a, x, r, push, t in moves:
                ways = [(r, ())]
                for y in push:
                    ways = [(q, way + ((at, y, q),)) for at, way in ways for q in ends.get((at, y), ())]
                for q, way in ways:
                    rule = (p, x, q), ((a,) if a != "" else ()) + tuple(map(_Variable, way))
                    if rule not in found:
                        found[rule] = t
                        ends.setdefault((p, x), set()).add(q)
                        more = True
        self._known["rules"] = found, (begin, under, end)
        return self._known["rules"]

    def _named(self):
        """(the Grammar, {its rule: the step})"""
        from .grammars import Grammar
        if "named" not in self._known:
            rules, start = self._rules()
            names, taken = {start: "S"}, set(self.alphabet) | {"S"}

            def name(v):
                if v not in names:
                    k = len(names)
                    while f"V{k}" in taken:
                        k += 1
                    names[v] = f"V{k}"
                    taken.add(names[v])
                return names[v]
            steps = {}
            for (left, body), t in rules.items():
                body = tuple(name(tuple(x)) if isinstance(x, _Variable) else x for x in body)
                steps.setdefault((name(left), body), t)
            self._known["named"] = Grammar._of(steps, "S", self.alphabet).trim(), steps
        return self._known["named"]

    def grammar(self):
        """A `Grammar` for the same words. Its variables stand for: from this state to that one, with this sign gone."""
        return self._named()[0]

    def accepts(self, word):
        """Is this word in the language?"""
        return self._named()[0].generates(word)

    __contains__ = accepts

    def run(self, word):
        """A way to accept the word, as a list of (state, what is left to read, stack with the top first), or None if there is
        none."""
        grammar, steps = self._named()
        letters = _letters(word)
        tree = grammar.parse(letters)
        if tree is None:
            return None
        state, place = self.start, 0
        stack = (self.bottom,) if self.bottom != "" else ()
        found, todo = [(state, _word(letters), _word(stack))], [tree]
        while todo:                                            # the rules from left to right are the steps in order
            tree = todo.pop()
            if tree.children is None:
                continue
            todo += tree.children[::-1]
            step = steps[tree.symbol, tuple(t.symbol for t in tree.children)]
            if step is not None:
                _, a, top, state, push = step
                place += a != ""
                stack = push + (stack[1:] if top != "" else stack)
                found.append((state, _word(letters[place:]), _word(stack)))
        return found

    def _arrows(self):
        arrows = [(p, q, f"{a if a != '' else 'ε'}, {x if x != '' else 'ε'} → {''.join(map(str, push)) or 'ε'}")
                  for p, a, x, q, push in self.transitions]
        return arrows, [self.start], self.accept or ()

    def _made_by(self):        # for saving plots
        return "PushdownAutomaton", (list(self.transitions), self.start, None if self.accept is None else
                                     [x for x in self.states if x in self.accept], self.bottom)

    def __repr__(self):
        return f"<pushdown automaton with {len(self.states)} states over {{{', '.join(map(str, self.alphabet))}}}>"
