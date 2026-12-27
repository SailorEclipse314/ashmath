"""Trees that belong to something else, such as a hydra or how a grammar makes a word, and how to draw them."""

__all__ = []


class _Tree:
    """Something that is a tree, which Plot.draw can show."""

    __slots__ = ()

    def _nodes(self):
        """{way: text} for each part, where a way such as (1, 0) is the first part of the second part of the root."""
        raise NotImplementedError

    def _drawing(self):
        """(texts, places, edges as pairs of numbers), with the root at (?, 0), and each part above the middle of its own."""
        nodes = self._nodes()
        ways = sorted(nodes)
        number, places, end = {way: k for k, way in enumerate(ways)}, [None] * len(ways), 0.0
        below = {way: [] for way in ways}
        for way in ways[1:]:
            below[way[:-1]].append(way)
        for way in ways:                                      # the ends from left to right
            if not below[way]:
                places[number[way]] = end, float(len(way))
                end += 1
        for way in sorted(ways, key=len, reverse=True):
            if below[way]:
                x = [places[number[one]][0] for one in below[way]]
                places[number[way]] = (x[0] + x[-1]) / 2, float(len(way))
        return [nodes[way] for way in ways], places, [(number[way[:-1]], number[way]) for way in ways[1:]]
