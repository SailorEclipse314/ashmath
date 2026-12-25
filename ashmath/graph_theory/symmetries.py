"""Graphs that are the same apart from names: isomorphisms and automorphisms."""

from ..logic.relations import _bits

__all__ = []


def _marked(graph):
    """For each vertex its neighbors, each with the weights of the edges there and back."""
    n, weight = len(graph._rows), graph._weight
    return [[(j, (weight(i, j) if graph._rows[i] >> j & 1 else None, weight(j, i) if graph._into[i] >> j & 1 else None))
             for j in _bits(graph._rows[i] | graph._into[i])] for i in range(n)]


def _refine(sides, colors):
    """Give vertices different colors if their neighbors differ, until nothing changes. The colors have the
    same meaning in all graphs. None if some graph has other colors than the first."""
    count = len({c for some in colors for c in some})
    while True:
        seen, new = {}, []
        for near, color in zip(sides, colors):
            row = []
            for i, some in enumerate(near):
                tally = {}
                for j, mark in some:
                    tally[color[j], mark] = tally.get((color[j], mark), 0) + 1
                row.append(seen.setdefault((color[i], frozenset(tally.items())), len(seen)))
            new.append(row)
        if any(sorted(row) != sorted(new[0]) for row in new[1:]):
            return None
        if len(seen) == count:
            return new
        colors, count = new, len(seen)


def _cell(color):
    """The vertices of the smallest group with one color that isn't a single vertex, or None."""
    groups = {}
    for i, c in enumerate(color):
        groups.setdefault(c, []).append(i)
    return min((g for g in groups.values() if len(g) > 1), key=lambda g: (len(g), g), default=None)


def _match(sides, colors):
    """Where each vertex of the first graph goes in the second so that edges, weights and colors stay the
    same, or None."""
    todo = [colors]
    while todo:
        colors = _refine(sides, todo.pop())
        if colors is None:
            continue
        cell = _cell(colors[0])
        if cell is None:
            place = {c: j for j, c in enumerate(colors[1])}
            to = [place[c] for c in colors[0]]
            if all({(to[j], mark) for j, mark in some} == set(sides[1][to[i]]) for i, some in enumerate(sides[0])):
                return to
            continue
        i, old = cell[0], colors[0][cell[0]]
        first = [-1 if k == i else c for k, c in enumerate(colors[0])]
        todo += [[first, [-1 if k == j else c for k, c in enumerate(colors[1])]]
                 for j in reversed(range(len(colors[1]))) if colors[1][j] == old]
    return None


def _symmetries(near):
    """Automorphisms that make all others, as lists that say where each vertex goes."""
    n = len(near)
    color, levels = [0] * n, []
    while True:                                    # fix one vertex after another until nothing can move
        color = _refine([near], [color])[0]
        cell = _cell(color)
        if cell is None:
            break
        levels.append((color, cell))
        color = [-1 if k == cell[0] else c for k, c in enumerate(color)]
    found = []
    for color, cell in reversed(levels):           # those found so far don't move what is fixed here
        i = cell[0]
        orbit = _orbit(found, i)
        for j in cell:
            if j not in orbit:
                to = _match([near, near], [[-1 if k == m else c for k, c in enumerate(color)] for m in (i, j)])
                if to is not None:
                    found.append(to)
                    orbit = _orbit(found, i)
    return found


def _orbit(moves, i):
    """All places that i gets to."""
    orbit, todo = {i}, [i]
    while todo:
        k = todo.pop()
        for to in moves:
            if to[k] not in orbit:
                orbit.add(to[k])
                todo.append(to[k])
    return orbit
