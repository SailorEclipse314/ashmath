"""The game of Hercules and the Hydra."""

from ..graph_theory.trees import _Tree
from .ordinals import Ordinal, _needed

__all__ = ["Hydra"]


class Hydra(_Tree):
    """A hydra: a tree whose ends are heads. Each head that you cut off makes more of them grow, and still you win.

    Parameters
    ----------
    tree : str, list, tuple or Ordinal
        A list of what grows from the root, where each part is a list of the same kind, and an empty one is a head.
        As text it is like ``"(()(()))"``. An ordinal below epsilon_0 gives its hydra.

    Raises
    ------
    ValueError
        If the text has brackets that don't fit, or the ordinal isn't below epsilon_0.

    See Also
    --------
    goodstein_sequence : Numbers that end at 0 for the same reason.
    Ordinal : What proves it.
    Plot.draw : Draws a hydra with its ordinal. Those in a list stand next to each other.

    Notes
    -----
    If the head that you cut grows right from the root, nothing else happens. Otherwise go one step down from where it
    was: the part that is left above there grows again, as often as you say. Usually that is once more in each round.

    Each hydra has an ordinal: 0 for a head alone, and the natural sum of w**a for all parts that grow from the root, where a
    is the ordinal of the part. Every cut makes it smaller, whichever head you take, so the game always ends. Kirby and
    Paris showed that the axioms of Peano aren't enough to prove this.

    Examples
    --------
    >>> h = Hydra("(((())))")
    >>> h.ordinal(), h.count_heads()
    (Ordinal('w^w'), 1)
    >>> h.cut(copies=2)
    Hydra('((()()()))')
    >>> [str(x) for x in Hydra("((()))").play()]
    ['((()))', '(()())', '(())', '()']
    >>> Hydra(omega**2 + 1)
    Hydra('((()())())')
    """

    __slots__ = {"tree": "What grows from the root, as tuples in tuples."}

    def __init__(self, tree):
        if isinstance(tree, Hydra):
            tree = tree.tree
        elif isinstance(tree, str):
            tree = _read(tree)
        elif isinstance(tree, (list, tuple)):
            tree = _tuples(tree)
        else:
            tree = _of_ordinal(_needed(tree))
        self.tree = tree

    @classmethod
    def path(cls, n):
        """A hydra with one head at the end of n edges."""
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"n must be a whole number, not {type(n).__name__}")
        if n < 0:
            raise ValueError("n must be 0 or more")
        tree = ()
        for _ in range(n):
            tree = (tree,)
        return cls(tree)

    def __eq__(self, other):
        return self.tree == other.tree if isinstance(other, Hydra) else NotImplemented

    def __hash__(self):
        return hash(self.tree)

    def ordinal(self):
        """The ordinal of this hydra. It gets smaller with every cut."""
        return _ordinal_of(self.tree)

    def heads(self):
        """Where the heads are, from left to right. (1, 0) is the first part of the second part of the root."""
        return list(_heads(self.tree)) if self.tree else []

    def count_heads(self):
        """How many heads there are."""
        return sum(1 for _ in _heads(self.tree)) if self.tree else 0

    def is_dead(self):
        """Is only the root left?"""
        return not self.tree

    def cut(self, head=None, copies=1):
        """The hydra after a cut.

        head says which one, as in heads(). Without it, it is the last one. copies is how many more of the part
        below it grow. Nothing grows if the head was right at the root."""
        if not self.tree:
            raise ValueError("no heads are left")
        if isinstance(copies, bool) or not isinstance(copies, int):
            raise TypeError(f"copies must be a whole number, not {type(copies).__name__}")
        if copies < 0:
            raise ValueError("copies must be 0 or more")
        if head is None:
            head, part = [], self.tree
            while part:
                head.append(len(part) - 1)
                part = part[-1]
        head = tuple(head)
        part = self.tree
        try:
            for i in head:
                if i < 0:
                    raise IndexError
                part = part[i]
        except IndexError:
            raise ValueError(f"there is no head at {head}") from None
        if part or not head:
            raise ValueError(f"what is at {head} isn't a head")
        return Hydra(_cut(self.tree, head, copies))

    def play(self, rounds=1000, choose=None, copies=None):
        """The hydras of a whole game, with this one first, as a list. It ends when no head is left, or after so many rounds.

        choose is a function that gets a hydra and returns the head to cut, as in heads(). Without it, it is
        always the last one. In round n, copies(n) more parts grow, or 1 in each round without it."""
        found, now = [self], self
        for n in range(1, rounds + 1):
            if now.is_dead():
                break
            now = now.cut(None if choose is None else choose(now), 1 if copies is None else copies(n))
            found.append(now)
        return found

    def graph(self):
        """It as a Graph. The vertices are where the parts are, as in heads(), and the root is ()."""
        from ..graph_theory import Graph
        ways = sorted(self._nodes())
        _, places, edges = self._drawing()
        return Graph([(ways[i], ways[j]) for i, j in edges], on=ways, places=dict(zip(ways, places)))

    def _nodes(self):
        found, todo = {}, [((), self.tree)]
        for way, part in todo:
            found[way] = "" if way else str(self.ordinal())          # what is written at the root
            todo += [(way + (i,), one) for i, one in enumerate(part)]
        return found

    def _made_by(self):        # for saving plots
        return "Hydra", (str(self),)

    def __str__(self):
        return _write(self.tree)

    def __repr__(self):
        return f"Hydra('{self}')"


def _tuples(tree):
    if not isinstance(tree, (list, tuple)):
        raise TypeError(f"a hydra is made of lists in lists, not {type(tree).__name__}")
    return tuple(_tuples(part) for part in tree)


def _read(text):
    open_parts, done = [], None
    for c in text:
        if c.isspace():
            continue
        if done is not None or c not in "()" or c == ")" and not open_parts:
            raise ValueError(f"{text!r} isn't a hydra. It needs brackets in brackets, such as (()(()))")
        if c == "(":
            open_parts.append([])
        else:
            part = tuple(open_parts.pop())
            if open_parts:
                open_parts[-1].append(part)
            else:
                done = part
    if done is None:
        raise ValueError(f"{text!r} isn't a hydra. It needs brackets in brackets, such as (()(()))")
    return done


def _write(tree):
    return "(" + "".join(map(_write, tree)) + ")"


def _of_ordinal(a):
    if a.arguments:
        raise ValueError("only ordinals below epsilon_0 have a hydra")
    return tuple(part for exponent, c in a.terms for part in (_of_ordinal(exponent),) * c)


def _ordinal_of(tree):
    total = Ordinal(0)
    for part in tree:
        total = total.natural_sum(Ordinal(((_ordinal_of(part), 1),)))
    return total


def _heads(tree, way=()):
    if not tree:
        yield way
    for i, part in enumerate(tree):
        yield from _heads(part, way + (i,))


def _cut(tree, head, copies):
    i, *rest = head
    if not rest:
        return tree[:i] + tree[i + 1:]
    if len(rest) == 1:
        k = rest[0]
        left = tree[i][:k] + tree[i][k + 1:]
        return tree[:i] + (left,) * (copies + 1) + tree[i + 1:]
    return tree[:i] + (_cut(tree[i], rest, copies),) + tree[i + 1:]
