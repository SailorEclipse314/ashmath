"""Proofs as trees, which the logics in this folder share."""

from ..graph_theory.trees import _Tree

__all__ = ["ProofTree"]


class _Wide(_Tree):
    """A tree with long texts, such as a proof."""

    __slots__ = ()

    def _drawing(self):
        """As for other trees, but with more room next to each other for long texts."""
        texts, places, edges = super()._drawing()
        rows, wide = {}, 1.0
        for (x, y), text in sorted(zip(places, texts)):
            if y in rows:                                     # the one to the left must end before this one
                left, before = rows[y]
                wide = max(wide, 0.11 * len(before) / (x - left))
            rows[y] = x, text
        return texts, [(x * wide, y) for x, y in places], edges


class ProofTree(_Wide):
    """A proof as a tree. ParaconsistentLogic.proof and RelevantFormula.proof make them, and Plot.draw shows them.

    Parameters
    ----------
    says : str
        What is said here.
    why : str
        Where it comes from, or which rule was used.
    parts : list of ProofTree
        The trees right below this one.

    See Also
    --------
    ParaconsistentLogic : Makes them for logics where a contradiction doesn't prove everything.
    RelevantFormula : Makes them for relevant logic.
    ParseTree : How a grammar makes a word.

    Notes
    -----
    It isn't checked, so you can also make one yourself to draw any proof. A tree that prints on several lines has a step in each one. If a step has
    several parts, they are further in.

    Examples
    --------
    >>> tree = ParaconsistentLogic("LP").proof("p and q", "q")
    >>> tree.says, tree.why, len(tree)
    ('holds: p and q', 'premise', 5)
    >>> ProofTree("a = c", "one after the other", [ProofTree("a = b", "known"), ProofTree("b = c", "known")])
    a = c      one after the other
      a = b    known
      b = c    known
    """

    __slots__ = {"says": "What is said here, as a text.", "why": "Where it comes from, or which rule was used.",
                 "parts": "The trees right below this one, as a list."}

    def __init__(self, says, why, parts=()):
        self.says, self.why, self.parts = says, why, list(parts)

    def __len__(self):
        """How many steps there are in all."""
        return 1 + sum(map(len, self.parts))

    def _lines(self, depth=0):
        yield "  " * depth + self.says, self.why
        for part in self.parts:
            yield from part._lines(depth + (len(self.parts) > 1))

    def _nodes(self, way=()):
        found = {way: self.says}
        for k, part in enumerate(self.parts):
            found.update(part._nodes(way + (k,)))
        return found

    def _made_by(self):        # for saving plots
        return "ProofTree", (self.says, self.why, self.parts)

    def __eq__(self, other):
        return (self.says, self.why, self.parts) == (other.says, other.why, other.parts) if isinstance(other, ProofTree) else NotImplemented

    def __hash__(self):
        return hash((self.says, self.why, *self.parts))

    def __repr__(self):
        lines = list(self._lines())
        width = max(len(text) for text, _ in lines)
        return "\n".join(f"{text.ljust(width)}    {why}".rstrip() for text, why in lines)
