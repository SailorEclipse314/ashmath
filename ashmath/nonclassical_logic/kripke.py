"""Kripke models: worlds, arrows between them, and what is true in each."""

from ..automata_theory.words import _Machine
from .deciding import _boxes_only, _Clauses
from .intuitionistic import IntuitionisticFormula
from .modal import ModalFormula

__all__ = ["KripkeModel"]

_MOST_TO_SHRINK = 100        # worlds. Larger models that were found stay as they are


class KripkeModel(_Machine):
    """Worlds with arrows between them, where each world has its own truths.

    Parameters
    ----------
    worlds : iterable
        The worlds: numbers, names, or anything else that can be in a set.
    arrows : iterable of pairs, Relation, or dict
        (v, w) means that v sees w: from v, the world w is possible. With several kinds of arrows, such as one for each person, give a
        dict from their names to pairs.
    values : dict, optional
        For each variable the worlds where it is true, or a function that says so for a world.

    Raises
    ------
    ValueError
        If an arrow or a value has a world that isn't there.

    See Also
    --------
    ModalFormula : The formulas, and which of them hold in all models.
    IntuitionisticFormula : Its models are of this kind too.

    Notes
    -----
    ``[]p`` is true in a world if p is true in all worlds that it sees, and ``<>p`` if p is true in at least one of them. ``[a]p`` uses
    only the arrows of a. If those lead to all the worlds that a can't tell apart from the real one, it means "a knows that p".

    An IntuitionisticFormula is read in its own way: worlds are what is known so far, and arrows lead to what may be known later. Then
    each world must see itself, arrows must be transitive, and what is true must stay true along them.

    ``Plot().draw(model)`` shows the worlds, each with what is true there. If every world sees itself, those arrows are left out.

    Examples
    --------
    >>> M = KripkeModel("abc", [("a", "b"), ("a", "c"), ("c", "c")], {"p": "bc", "q": "c"})
    >>> M.holds("[]p and <>q and not []q", "a")
    True
    >>> M.where("[]false")                                   # b sees nothing, so there everything "must" be
    ['b']

    Two people have a hat each, red or not, and see only the other one's. Somebody tells them that at least one is red. Then
    Ann says that she doesn't know her own color, and so Bob knows his:

    >>> hats = KripkeModel.knowledge(["rr", "rn", "nr", "nn"], {"ann": lambda w: w[1], "bob": lambda w: w[0]},
    ...                              {"a": lambda w: w[0] == "r", "b": lambda w: w[1] == "r"})
    >>> told = hats.announce("a or b")
    >>> told.where("[bob]b or [bob]not b")
    ['nr']
    >>> told.announce("not [ann]a and not [ann]not a").where("[bob]b")
    ['rr', 'nr']
    """

    __slots__ = {"worlds": "The worlds, as a tuple.", "values": "For each variable the set of worlds where it is true.",
                 "_place": "", "_rows": "", "_bits": ""}

    def __init__(self, worlds, arrows, values=None):
        self.worlds = tuple(dict.fromkeys(worlds))
        if not self.worlds:
            raise ValueError("a model needs at least one world")
        self._place = {w: k for k, w in enumerate(self.worlds)}
        self._rows = {}                    # for each agent and world, the worlds it sees as the bits of an int
        for agent, pairs in (arrows if isinstance(arrows, dict) else {"": arrows}).items():
            rows = self._rows[agent] = [0] * len(self.worlds)
            for pair in pairs:
                a, b = pair
                rows[self._number(a)] |= 1 << self._number(b)
        self.values, self._bits = {}, {}
        for name, some in (values or {}).items():
            some = [w for w in self.worlds if some(w)] if callable(some) else list(some)
            self._bits[name] = sum(1 << k for k in {self._number(w) for w in some})
            self.values[name] = frozenset(some)

    @classmethod
    def knowledge(cls, worlds, sees, values=None):
        """A model of what people know. sees has a function for each of them that gives what they see of a world. They can't
        tell two worlds apart if they see the same in both."""
        worlds, arrows = tuple(dict.fromkeys(worlds)), {}
        for agent, look in sees.items():
            seen = [look(w) for w in worlds]
            arrows[agent] = [(v, w) for v, a in zip(worlds, seen) for w, b in zip(worlds, seen) if a == b]
        return cls(worlds, arrows, values)

    def _number(self, world):
        try:
            return self._place[world]
        except (KeyError, TypeError):
            raise ValueError(f"{world!r} isn't one of the worlds") from None

    def _named(self, bits):
        return [w for k, w in enumerate(self.worlds) if bits >> k & 1]

    @property
    def agents(self):
        """The names of the kinds of arrows. If there is only one kind, its name is ''."""
        return tuple(self._rows)

    def arrows(self, agent=""):
        """The arrows as a list of pairs."""
        return [(v, w) for v, row in zip(self.worlds, self._rows_of(agent)) for w in self._named(row)]

    def _rows_of(self, agent):
        if agent not in self._rows:
            raise ValueError(f"there are no arrows for {agent!r}" if agent else "say whose arrows, such as [a]p")
        return self._rows[agent]

    # ----- what is true -----

    def where(self, formula):
        """The worlds where a formula is true, as a list. It can be a ModalFormula, its text, or an IntuitionisticFormula."""
        return self._named(self._truth(formula))

    def holds(self, formula, world=None):
        """Is a formula true in this world, or in all of them if you don't name one?"""
        bits = self._truth(formula)
        return bits == (1 << len(self.worlds)) - 1 if world is None else bool(bits >> self._number(world) & 1)

    def _truth(self, formula):
        full, known = (1 << len(self.worlds)) - 1, {}
        if isinstance(formula, IntuitionisticFormula):
            self._check_growing()
            tree, later = formula._core(), self._rows_of("")
        else:
            tree, later = _formula(formula)._tree, None

        def everywhere(rows, bits):
            """Where all worlds that can be seen are among these."""
            return sum(1 << k for k, row in enumerate(rows) if not row & ~bits)

        def of(tree):
            if tree not in known:
                known[tree] = work(tree)
            return known[tree]

        def work(tree):
            op = tree[0]
            if op == "var":
                return self._bits.get(tree[1], 0)
            if op in ("true", "false"):
                return full if op == "true" else 0
            if isinstance(op, tuple):
                rows, bits = self._rows_of(op[1]), of(tree[1])
                return everywhere(rows, bits) if op[0] == "box" else full & ~everywhere(rows, full & ~bits)
            first, *rest = map(of, tree[1:])
            if op == "not":
                first ^= full
            for other in rest:
                if op == "and":
                    first &= other
                elif op == "or":
                    first |= other
                elif op == "xor":
                    first ^= other
                elif op == "->":
                    first = full & ~first | other
                else:
                    first = full & ~(first ^ other)
            return everywhere(later, first) if later and op in ("not", "->", "<->") else first

        return of(tree)

    def _check_growing(self):
        rows = self._rows_of("")
        for k, row in enumerate(rows):
            if not row >> k & 1 or any(rows[j] & ~row for j in range(len(rows)) if row >> j & 1):
                raise ValueError("for an IntuitionisticFormula each world must see itself, and arrows must be transitive")
        for name, bits in self._bits.items():
            if any(bits >> k & 1 and row & ~bits for k, row in enumerate(rows)):
                raise ValueError(f"for an IntuitionisticFormula what is true must stay true, but {name} doesn't")

    def holds_for_any_values(self, formula):
        """Is a formula true in all worlds, no matter where its variables are true? Then it says something about the arrows alone, such as
        that each world sees itself for ``[]p -> p``."""
        tree, clauses = _boxes_only(_formula(formula)._tree), _Clauses()
        known, names = [{} for _ in self.worlds], {}

        def literal(tree, k):
            def atom(tree):
                if tree[0] == "var":
                    return names.setdefault((tree[1], k), clauses.new())
                inner = [literal(tree[1], j) for j in range(len(self.worlds)) if self._rows_of(tree[0][1])[k] >> j & 1]
                x = clauses.new()
                clauses.clauses.append([x] + [y ^ 1 for y in inner])
                clauses.clauses.extend([x ^ 1, y] for y in inner)
                return x
            return clauses.literal(tree, atom, known[k])
        clauses.clauses.append([literal(tree, k) ^ 1 for k in range(len(self.worlds))])
        return not clauses.solver().solve()

    def common_knowledge(self, formula, agents=None):
        """The worlds where these agents all know a formula, and all know that all know it, and so on. Without agents it is about
        all of them."""
        if isinstance(agents, str):
            agents = [agents]
        some = [self._rows_of(a) for a in (self.agents if agents is None else agents)]
        bits = left = self._truth(_formula(formula))
        while True:
            for rows in some:
                left &= sum(1 << k for k, row in enumerate(rows) if not row & ~left & ((1 << len(rows)) - 1))
            if left == bits:
                return self._named(bits)
            bits = left

    # ----- other models -----

    def announce(self, formula):
        """The model after everyone hears that a formula is true: only the worlds are left where it was. If it is true nowhere,
        this raises a ValueError."""
        left = self.where(formula)
        if not left:
            raise ValueError("this is true in no world, so nobody can say it truly")
        return self.part(left)

    def part(self, worlds):
        """The model with only some of its worlds."""
        some = self._named(sum(1 << k for k in {self._number(w) for w in worlds}))
        inside = set(some)
        return KripkeModel(some, {agent: [(v, w) for v, w in self.arrows(agent) if v in inside and w in inside]
                                  for agent in self.agents}, {name: found & inside for name, found in self.values.items()})

    def _classes(self):
        """A number for each world, the same for those that no formula can tell apart."""
        kind = [tuple(bits >> k & 1 for bits in self._bits.values()) for k in range(len(self.worlds))]
        count = 0
        while True:
            numbers = {}
            kind = [numbers.setdefault(x, len(numbers)) for x in kind]
            if len(numbers) == count:
                return kind
            count = len(numbers)
            kind = [(kind[k], *(frozenset(kind[j] for j in range(len(rows)) if rows[k] >> j & 1) for rows in self._rows.values()))
                    for k in range(len(self.worlds))]

    def is_bisimilar(self, v, w):
        """Are the same formulas true in both worlds? Then no formula can tell them apart."""
        kind = self._classes()
        return kind[self._number(v)] == kind[self._number(w)]

    def minimal(self):
        """The smallest model with the same truths: worlds that no formula can tell apart become one, the first of them."""
        kind, first = self._classes(), {}
        for world, k in zip(self.worlds, kind):
            first.setdefault(k, world)
        place = {w: first[k] for w, k in zip(self.worlds, kind)}
        kept = set(first.values())
        return KripkeModel(first.values(), {agent: {(place[v], place[w]) for v, w in self.arrows(agent)} for agent in self.agents},
                           {name: found & kept for name, found in self.values.items()})

    def _smallest(self, right):
        """A small model where right(model, world) still holds for the first world, with numbers for the worlds."""
        small, start = self.minimal(), self.worlds[0]
        for world in small.worlds[:0:-1] if len(small) <= _MOST_TO_SHRINK else ():
            less = small.part(w for w in small.worlds if w != world)
            # Without a world all rules still hold, but for "each world sees at least one".
            if all(all(less._rows[a]) or not all(small._rows[a]) for a in small.agents) and right(less, start):
                small = less
        order = [small.worlds[0]]
        for world in order:
            k = small._place[world]
            seen = 0
            for rows in small._rows.values():
                seen |= rows[k]
            order += [w for w in small._named(seen) if w not in order]
        number = {w: k for k, w in enumerate(order)}
        return KripkeModel(range(len(order)), {agent: [(number[v], number[w]) for v, w in small.arrows(agent) if v in number]
                                               for agent in small.agents},
                           {name: sorted(number[w] for w in found if w in number) for name, found in small.values.items()})

    def properties(self, agent=""):
        """What the arrows are like, as a list: reflexive (each world sees itself), serial (each world sees at least one), symmetric,
        transitive, euclidean (what a world sees sees each other), and ends (no way goes on forever)."""
        rows, n = self._rows_of(agent), len(self.worlds)
        some = [(a, b) for a in range(n) for b in range(n) if rows[a] >> b & 1]
        left, before = (1 << n) - 1, None
        while left != before:                              # worlds from which one can go on and on
            before, left = left, sum(1 << a for a in range(n) if rows[a] & left)
        return [name for name, found in (
            ("reflexive", all(rows[a] >> a & 1 for a in range(n))), ("serial", all(rows)),
            ("symmetric", all(rows[b] >> a & 1 for a, b in some)), ("transitive", all(not rows[b] & ~rows[a] for a, b in some)),
            ("euclidean", all(not rows[a] & ~rows[b] for a, b in some)), ("ends", not left)) if found]

    # ----- drawing and text -----

    def _label(self, world):
        true = [name for name, found in self.values.items() if world in found]
        return f"{world}: {', '.join(true)}" if true else str(world)

    def _arrows(self):
        """For Plot.draw: the arrows between worlds, each with whose it is. If all worlds see themselves, those arrows are left out."""
        labels, found = [self._label(w) for w in self.worlds], []
        for agent, rows in self._rows.items():
            loops = not all(row >> k & 1 for k, row in enumerate(rows))
            found += [(labels[a], labels[b], str(agent)) for a, row in enumerate(rows) for b in range(len(rows))
                      if row >> b & 1 and (a != b or loops)]
        return found, [], []

    def _shown_states(self):
        return [self._label(w) for w in self.worlds]

    def graph(self):
        """The worlds as a DirectedGraph, with an edge for each arrow."""
        from ..graph_theory import DirectedGraph
        return DirectedGraph(list(dict.fromkeys(pair for agent in self.agents for pair in self.arrows(agent))), on=self.worlds)

    def __eq__(self, other):
        if not isinstance(other, KripkeModel):
            return NotImplemented
        return (set(self.worlds) == set(other.worlds) and set(self.agents) == set(other.agents) and self.values == other.values
                and all(set(self.arrows(a)) == set(other.arrows(a)) for a in self.agents))

    __hash__ = None

    def __len__(self):
        return len(self.worlds)

    def __repr__(self):
        arrows = self.arrows() if self.agents == ("",) else {agent: self.arrows(agent) for agent in self.agents}
        values = {name: [w for w in self.worlds if w in found] for name, found in self.values.items()}
        return f"KripkeModel({list(self.worlds)}, {arrows}, {values})"


def _formula(formula):
    return formula if isinstance(formula, ModalFormula) else ModalFormula(formula)
