"""Ways through a graph: connected parts, shortest paths, blocks, and tours over all edges or all vertices.

Vertices are numbers here. Row i is an int whose bit j says if there is an edge from i to j.
"""

from heapq import heappop, heappush

from ..logic.relations import _bits

__all__ = []

_MOST_CITIES = 16          # _shortest_tour stops here


def _count(mask):
    return bin(mask).count("1")


def _reach(rows, start, allowed=-1):
    """All that steps lead to from the vertices in start, as bits."""
    found = todo = start & allowed
    while todo:
        new = 0
        for i in _bits(todo):
            new |= rows[i]
        todo = new & allowed & ~found
        found |= todo
    return found


def _pieces(rows):
    """The connected parts of an undirected graph, as bits."""
    left, found = (1 << len(rows)) - 1, []
    while left:
        piece = _reach(rows, left & -left)
        found.append(piece)
        left &= ~piece
    return found


def _strong_pieces(rows, into):
    """The parts of a directed graph where every vertex leads to every other one, as bits."""
    left, found = (1 << len(rows)) - 1, []
    while left:
        start = left & -left
        piece = _reach(rows, start, left) & _reach(into, start, left)
        found.append(piece)
        left &= ~piece
    return found


# ---------------------------------------------------------------------------
# Shortest paths
# ---------------------------------------------------------------------------

def _steps(rows, start):
    """How many steps it is to each vertex, or None, and the vertex before each one."""
    far, before = [None] * len(rows), [None] * len(rows)
    far[start], seen, todo, k = 0, 1 << start, [start], 0
    while todo:
        k, following = k + 1, []
        for i in todo:
            for j in _bits(rows[i] & ~seen):
                seen |= 1 << j
                far[j], before[j] = k, i
                following.append(j)
        todo = following
    return far, before


def _shortest(rows, weight, start):
    """The same with weights, where weight(i, j) is how long an edge is."""
    n = len(rows)
    far, before = [None] * n, [None] * n
    far[start] = 0
    if all(weight(i, j) >= 0 for i in range(n) for j in _bits(rows[i])):          # Dijkstra
        todo, done = [(0, start)], 0
        while todo:
            d, i = heappop(todo)
            if done >> i & 1:
                continue
            done |= 1 << i
            for j in _bits(rows[i] & ~done):
                new = d + weight(i, j)
                if far[j] is None or new < far[j]:
                    far[j], before[j] = new, i
                    heappush(todo, (new, j))
        return far, before
    changed = [start]                                                            # Bellman and Ford
    for _ in range(n + 1):
        following = {}
        for i in changed:
            for j in _bits(rows[i]):
                new = far[i] + weight(i, j)
                if far[j] is None or new < far[j]:
                    far[j], before[j] = new, i
                    following[j] = True
        if not following:
            return far, before
        changed = list(following)
    raise ValueError("a cycle has a total weight below 0, so going around it makes a path shorter and shorter")


def _way(before, start, end):
    """The path to end, from the vertex before each one."""
    path = [end]
    while path[-1] != start:
        path.append(before[path[-1]])
    return path[::-1]


def _shortest_cycle(rows, directed):
    """A cycle with as few edges as possible, with its first vertex again at the end, or None."""
    best = None
    for start in range(len(rows)):
        if directed:
            far, before = _steps(rows, start)
            ends = [i for i, row in enumerate(rows) if row >> start & 1 and far[i] is not None]
            if ends:
                i = min(ends, key=lambda i: far[i])
                if best is None or far[i] + 2 < len(best):
                    best = _way(before, start, i) + [start]
            continue
        far, before = _steps(rows, start)
        for i in range(len(rows)):
            if far[i] is None or best is not None and 2 * far[i] + 1 >= len(best) - 1:
                continue
            for j in _bits(rows[i]):
                if before[i] != j and before[j] != i and (best is None or far[i] + far[j] + 1 < len(best) - 1):
                    a, b = _way(before, start, i), _way(before, start, j)
                    if set(a) & set(b) == {start}:
                        best = a + b[::-1]
    return best


# ---------------------------------------------------------------------------
# Blocks: what stays in one piece without any one of its vertices
# ---------------------------------------------------------------------------

def _blocks(rows):
    """The blocks of an undirected graph, each as a list of edges. A bridge is a block with one edge, and a
    cut vertex is in more than one block."""
    n = len(rows)
    number, low, found, count = [None] * n, [0] * n, [], 0
    for root in range(n):
        if number[root] is not None:
            continue
        number[root] = low[root] = count
        count += 1
        path, edges = [(root, None, _bits(rows[root]))], []
        while path:
            i, parent, following = path[-1]
            for j in following:
                if number[j] is None:
                    number[j] = low[j] = count
                    count += 1
                    edges.append((i, j))
                    path.append((j, i, _bits(rows[j])))
                    break
                if j != parent and number[j] < number[i]:
                    edges.append((i, j))
                    low[i] = min(low[i], number[j])
            else:
                path.pop()
                if parent is not None:
                    low[parent] = min(low[parent], low[i])
                    if low[i] >= number[parent]:
                        k = edges.index((parent, i))
                        found.append(edges[k:])
                        del edges[k:]
    return found


# ---------------------------------------------------------------------------
# All edges, or all vertices
# ---------------------------------------------------------------------------

def _euler(left, directed):
    """A walk that uses every edge once, which ends where it starts if that's possible, or None. left says for
    each vertex {the next one: how many edges lead there}."""
    n = len(left)
    into, both = [0] * n, [0] * n
    for i, some in enumerate(left):
        for j, k in some.items():
            into[j] += k
            both[i] |= 1 << j
            both[j] |= 1 << i
    used = [i for i in range(n) if both[i]]
    if not used:
        return [0] if n else []
    if _reach(both, 1 << used[0]) != sum(1 << i for i in used):
        return None
    if directed:
        extra = [sum(some.values()) - k for some, k in zip(left, into)]
        odd = [i for i in used if extra[i]]
        if sorted(extra[i] for i in odd) not in ([], [-1, 1]):
            return None
        start = next((i for i in odd if extra[i] == 1), used[0])
    else:
        odd = [i for i in used if (into[i] - left[i].get(i, 0)) % 2]            # a loop doesn't matter
        if len(odd) > 2:
            return None
        start = odd[0] if odd else used[0]
    path, walk = [start], []
    while path:                                       # Hierholzer
        i = path[-1]
        if left[i]:
            j = min(left[i])
            for a, b in [(i, j)] if directed or i == j else [(i, j), (j, i)]:
                left[a][b] -= 1
                if not left[a][b]:
                    del left[a][b]
            path.append(j)
        else:
            walk.append(path.pop())
    return walk[::-1]


def _hamilton(rows, into, directed):
    """A cycle through every vertex once, without its first vertex at the end, or None."""
    n = len(rows)
    if n < (2 if directed else 3):
        return None
    full = (1 << n) - 1
    if not directed:
        side = _sides(rows)
        if side is not None and 2 * _count(side) != n:
            return None                               # it must go from one side to the other all the time
        if any(_count(row) < 2 for row in rows) or len(_pieces(rows)) > 1:
            return None
        if len(_blocks(rows)) > 1:
            return None
    start = min(range(n), key=lambda i: _count(rows[i]))

    def options(end, left):
        """What can come next, the vertices with the fewest ways on first. Empty if it can't work out."""
        if not left:
            return []
        if _reach(rows, 1 << end, left | 1 << end) != left | 1 << end:
            return []
        ends = 1 << start | 1 << end
        for i in _bits(left):
            if directed:
                if not rows[i] & (left | 1 << start) or not into[i] & (left | 1 << end):
                    return []
            elif _count(rows[i] & (left | ends)) < (2 if start != end else min(2, _count(rows[i]))):
                return []
        if start != end and not into[start] & left:
            return []
        return sorted(_bits(rows[end] & left), key=lambda j: -_count(rows[j] & left))
    path, left = [start], full ^ 1 << start
    todo = [options(start, left)]
    while todo:
        if not left and rows[path[-1]] >> start & 1:
            return path
        if todo[-1]:
            j = todo[-1].pop()
            path.append(j)
            left ^= 1 << j
            todo.append(options(j, left))
        else:
            todo.pop()
            left |= 1 << path.pop()
    return None


def _shortest_tour(rows, weight):
    """The cycle through every vertex with the smallest total weight, by Held and Karp's method."""
    n = len(rows)
    if n > _MOST_CITIES:
        raise ValueError(f"shortest_tour works for up to {_MOST_CITIES} vertices, because it takes twice as long "
                         "for each one more")
    if n < 2:
        return None
    # best[i] for the vertices in used: the shortest way from 0 through all of them that ends at i.
    long = [{j: weight(i, j) for j in _bits(row)} for i, row in enumerate(rows)]
    layers = [{1: {0: (0, None)}}]
    for _ in range(n - 1):
        following = {}
        for used, best in layers[-1].items():
            for i, (d, _) in best.items():
                for j, w in long[i].items():
                    if not used >> j & 1:
                        ends = following.setdefault(used | 1 << j, {})
                        if j not in ends or d + w < ends[j][0]:
                            ends[j] = d + w, i
        layers.append(following)
    used = (1 << n) - 1
    ends = [(d + long[i][0], i) for i, (d, _) in layers[-1].get(used, {}).items() if 0 in long[i]]
    if not ends:
        return None
    path, i = [], min(ends)[1]
    for layer in reversed(layers):
        path.append(i)
        i, used = layer[used][i][1], used ^ 1 << i
    return path[::-1]


def _sides(rows):
    """One side of a graph whose edges all go between two sides, as bits, or None if it has no such sides."""
    side = 0
    for piece in _pieces(rows):
        far, _ = _steps(rows, next(_bits(piece)))
        side |= sum(1 << i for i in _bits(piece) if far[i] % 2 == 0)
    if any(row & side if side >> i & 1 else row & ~side for i, row in enumerate(rows)):
        return None
    return side
