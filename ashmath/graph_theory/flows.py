"""Flows from one vertex to another, how much must go before a graph falls apart, and matchings."""

from collections import deque

from ..logic.relations import _bits
from .walks import _count

__all__ = []


def _max_flow(edges, n, start, end, enough=None):
    """The largest flow through {(i, j): capacity}: how much, the flow in each edge, and the vertices on the
    side of start in a smallest cut. It stops once it has enough."""
    left, near = {}, [[] for _ in range(n)]
    for (i, j), c in edges.items():
        if (i, j) not in left:
            left[i, j] = left[j, i] = 0
            near[i].append(j)
            near[j].append(i)
        left[i, j] += c
    total = 0
    while True:
        came, todo = {start: None}, deque([start])        # Edmonds and Karp: the fewest steps first
        while todo and end not in came:
            i = todo.popleft()
            for j in near[i]:
                if j not in came and left[i, j] > 0:
                    came[j] = i
                    todo.append(j)
        if end not in came or enough is not None and total >= enough:
            break
        way, j = [], end
        while came[j] is not None:
            way.append((came[j], j))
            j = came[j]
        more = min(left[step] for step in way)
        for i, j in way:
            left[i, j] -= more
            left[j, i] += more
        total += more
    flow = {}
    for (i, j), c in edges.items():
        used = c - left[i, j]
        if used > 0:
            flow[i, j] = used
    return total, flow, set(came)


def _edge_connectivity(rows, count):
    """The fewest edges that must go before an undirected graph falls apart. count(i, j) is how many
    join i and j."""
    n = len(rows)
    if n < 2:
        return 0
    edges = {(i, j): count(i, j) for i, row in enumerate(rows) for j in _bits(row)}
    best = min(sum(count(i, j) for j in _bits(row)) for i, row in enumerate(rows))
    for j in range(1, n):
        best = min(best, _max_flow(edges, n, 0, j, best)[0])
    return best


def _vertex_connectivity(rows):
    """The fewest vertices that must go before an undirected graph falls apart or only one is left."""
    n = len(rows)
    if n < 2:
        return 0
    # Vertex i becomes an edge from i to n + i, so that only one path can go through it.
    edges = {(i, n + i): 1 for i in range(n)}
    edges.update({(n + i, j): n for i, row in enumerate(rows) for j in _bits(row)})
    best, i = min(n - 1, min(_count(row) for row in rows)), 0
    while i <= best and i < n:                  # one of the first best + 1 vertices isn't in a smallest cut
        for j in range(i + 1, n):
            if not rows[i] >> j & 1:
                best = min(best, _max_flow(edges, 2 * n, n + i, j, best)[0])
        i += 1
    return best


def _matching(rows):
    """A largest matching, as the partner of each vertex or None, by Edmonds' blossom method."""
    n = len(rows)
    partner = [None] * n
    for i in range(n):                          # a quick start
        if partner[i] is None:
            j = next((j for j in _bits(rows[i]) if partner[j] is None), None)
            if j is not None:
                partner[i], partner[j] = j, i
    for root in range(n):
        if partner[root] is None:
            _improve(rows, partner, root)
    return partner


def _improve(rows, partner, root):
    """Look for a path from root to another vertex without a partner, and swap the partners along it."""
    n = len(rows)
    came, base, used = [None] * n, list(range(n)), {root}
    todo = deque([root])

    def meeting(a, b):
        """Where the paths back from a and b meet."""
        seen = set()
        while True:
            a = base[a]
            seen.add(a)
            if partner[a] is None:
                break
            a = came[partner[a]]
        while base[b] not in seen:
            b = came[partner[base[b]]]
        return base[b]

    def mark(i, top, child, blossom):
        while base[i] != top:
            blossom.update((base[i], base[partner[i]]))
            came[i] = child
            child = partner[i]
            i = came[partner[i]]
    while todo:
        i = todo.popleft()
        for j in _bits(rows[i]):
            if base[i] == base[j] or partner[i] == j:
                continue
            if j == root or partner[j] is not None and came[partner[j]] is not None:
                top, blossom = meeting(i, j), set()       # an odd cycle, which shrinks to one vertex
                mark(i, top, j, blossom)
                mark(j, top, i, blossom)
                for k in range(n):
                    if base[k] in blossom:
                        base[k] = top
                        if k not in used:
                            used.add(k)
                            todo.append(k)
            elif came[j] is None:
                came[j] = i
                if partner[j] is None:
                    while j is not None:
                        i = came[j]
                        partner[i], partner[j], j = j, i, partner[i]
                    return
                used.add(partner[j])
                todo.append(partner[j])
