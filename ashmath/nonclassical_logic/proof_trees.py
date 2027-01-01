"""Proofs as trees, which the logics in this folder share."""

from ..graph_theory.trees import _Tree

__all__ = []


class ProofTree(_Tree):
    """A proof as a tree. The logics make them, and Plot.draw shows them."""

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

    def __repr__(self):
        lines = list(self._lines())
        width = max(len(text) for text, _ in lines)
        return "\n".join(f"{text.ljust(width)}    {why}".rstrip() for text, why in lines)
