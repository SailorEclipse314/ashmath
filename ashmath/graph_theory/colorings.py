"""Cliques, and colors for vertices and edges where neighbors get different ones."""

from ..logic.relations import _bits
from .walks import _count, _pieces, _reach, _sides

__all__ = []

_MOST_GRAPHS = 2 * 10**5          # the chromatic polynomial stops here


# ---------------------------------------------------------------------------
# Cliques
# ---------------------------------------------------------------------------

def _cliques(rows):
    """All cliques that can't get another vertex, as bits, by Bron and Kerbosch's method."""
    todo = [(0, (1 << len(rows)) - 1, 0)]
    while todo:
        clique, more, done = todo.pop()
        if not more:
            if not done and clique:
                yield clique
            continue
        pivot = max(_bits(more | done), key=lambda i: _count(rows[i] & more))
        for i in _bits(more & ~rows[pivot]):
            todo.append((clique | 1 << i, more & rows[i], done & rows[i]))
            more ^= 1 << i
            done |= 1 << i


def _largest_clique(rows):
    """A clique with as many vertices as possible, as bits."""
    best = 0
    # Colors show how large a clique can still get: it has at most one vertex of each color.
    def colored(some):
        order, k = [], 0
        while some:
            k, free = k + 1, some
            while free:
                i = (free & -free).bit_length() - 1
                free &= ~rows[i] & ~(1 << i)
                some ^= 1 << i
                order.append((i, k))
        return order
    everything = (1 << len(rows)) - 1
    todo = [(0, 0, everything, colored(everything))]
    while todo:
        clique, size, some, order = todo[-1]
        if not order or size + order[-1][1] <= _count(best):
            todo.pop()
            continue
        i, _ = order.pop()
        todo[-1] = clique, size, some ^ 1 << i, order
        larger, following = clique | 1 << i, some & rows[i]
        if following:
            todo.append((larger, size + 1, following, colored(following)))
        elif size + 1 > _count(best):
            best = larger
    return best


# ---------------------------------------------------------------------------
# Colors for the vertices
# ---------------------------------------------------------------------------

def _greedy(rows):
    """Colors from 0 for each vertex. Those next to the most colors go first (DSATUR)."""
    n = len(rows)
    color, taken, left = [None] * n, [0] * n, set(range(n))
    while left:
        i = max(left, key=lambda i: (_count(taken[i]), _count(rows[i]), -i))
        left.remove(i)
        free = ~taken[i]
        color[i] = (free & -free).bit_length() - 1
        for j in _bits(rows[i]):
            taken[j] |= 1 << color[i]
    return color


def _with_colors(rows, k):
    """Colors below k for each vertex, or None if there are none."""
    n = len(rows)
    color = [None] * n
    if not n:
        return color
    if k < 1:
        return None
    left, later, changed = (1 << n) - 1, [], True
    while changed:                                # with fewer than k neighbors, a color is left at the end
        changed = False
        for i in _bits(left):
            if _count(rows[i] & left) < k:
                left ^= 1 << i
                later.append(i)
                changed = True
    for piece in _pieces_in(rows, left):
        if not _search(rows, piece, k, color):
            return None
    for i in reversed(later):
        taken = {color[j] for j in _bits(rows[i])}
        color[i] = next(c for c in range(k) if c not in taken)
    return color


def _pieces_in(rows, left):
    while left:
        piece = _reach(rows, left & -left, left)
        yield piece
        left &= ~piece


def _search(rows, piece, k, color):
    """Color one connected part, trying everything if it must."""
    spots = list(_bits(piece))
    taken = {i: [0] * k for i in spots}           # how many neighbors have each color

    def choose():
        """The vertex with the fewest colors left, and those colors."""
        best = None
        for i in spots:
            if color[i] is None:
                free = [c for c in range(k) if not taken[i][c]]
                key = len(free), -_count(rows[i] & piece)
                if best is None or key < best[0]:
                    best = key, i, free
                    if not free:
                        break
        return best

    def put(i, c, by):
        for j in _bits(rows[i] & piece):
            taken[j][c] += by
        color[i] = c if by > 0 else None
    path = []                                     # (vertex, colors to try, colors used before it)
    used = 0
    while True:
        best = choose()
        if best is None:
            return True
        _, i, free = best
        # Colors that nobody has yet are all alike, so one of them is enough.
        path.append((i, [c for c in free if c <= used][::-1], used))
        while path:
            i, options, before = path[-1]
            if color[i] is not None:
                put(i, color[i], -1)
            if options:
                c = options.pop()
                put(i, c, 1)
                used = max(before, c + 1)
                break
            path.pop()
        if not path:
            return False


def _best_colors(rows):
    """Colors for each vertex, as few as possible."""
    best = _greedy(rows)
    k, fewest = max(best, default=-1) + 1, _count(_largest_clique(rows))
    while k > fewest:
        found = _with_colors(rows, k - 1)
        if found is None:
            break
        best, k = found, max(found) + 1
    return best


# ---------------------------------------------------------------------------
# Colors for the edges
# ---------------------------------------------------------------------------

def _edge_colors(rows):
    """{(i, j): color from 0} for i < j, with as few colors as possible. By Vizing's theorem that's the
    largest degree or one more."""
    n = len(rows)
    edges = [(i, j) for i, row in enumerate(rows) for j in _bits(row) if i < j]
    if not edges:
        return {}
    most = max(_count(row) for row in rows)
    if _sides(rows) is not None:
        return _by_fans(rows, edges, most)
    if len(edges) == n * (n - 1) // 2 and n % 2 == 0:       # everyone meets everyone, as in a tournament
        return {(i, j): (i + j) % (n - 1) if j < n - 1 else 2 * i % (n - 1) for i, j in edges}
    found = _by_fans(rows, edges, most + 1)
    if max(found.values()) < most:
        return found
    for piece in _pieces(rows):
        size = _count(piece)
        if sum(_count(rows[i]) for i in _bits(piece)) > 2 * most * (size // 2):
            return found                                    # too many edges, as each color has size//2 at most
    number = {edge: k for k, edge in enumerate(edges)}
    at = [0] * n
    for (i, j), k in number.items():
        at[i] |= 1 << k
        at[j] |= 1 << k
    colors = _with_colors([(at[i] | at[j]) & ~(1 << k) for (i, j), k in number.items()], most)
    return found if colors is None else dict(zip(edges, colors))


def _by_fans(rows, edges, k):
    """Colors for the edges with k colors, where k is above the largest degree, or equal to it if the graph
    has two sides. This is Misra and Gries' method."""
    has = [{} for _ in rows]                      # for each vertex {color: the neighbor at the other end}

    def free(i):
        return next(c for c in range(k) if c not in has[i])

    def flip(i, a, b):
        """Swap colors a and b along the path from i whose first edge has color a."""
        path, c = [i], a
        while c in has[path[-1]]:
            path.append(has[path[-1]][c])
            c = b if c == a else a
        steps = list(zip(path, path[1:]))
        for m, (p, q) in enumerate(steps):
            c = a if m % 2 == 0 else b
            del has[p][c], has[q][c]
        for m, (p, q) in enumerate(steps):
            c = b if m % 2 == 0 else a
            has[p][c], has[q][c] = q, p
    if _sides(rows) is not None:
        for i, j in edges:
            a, b = free(i), free(j)
            if a != b:
                flip(j, a, b)                     # it can't reach i, as that is on the other side
            has[i][a], has[j][a] = j, i
    else:
        for i, j in edges:
            fan = [j]                             # the color of each edge is free at the end of the one before
            while True:
                last = has[fan[-1]]
                following = next((v for c, v in has[i].items() if v not in fan and c not in last), None)
                if following is None:
                    break
                fan.append(following)
            colors = {v: c for c, v in has[i].items()}
            a, b = free(i), free(fan[-1])
            if a != b and b in has[i]:
                flip(i, b, a)
                colors = {v: c for c, v in has[i].items()}
            end = 0                               # the first one with b free that is still a fan up to there
            while b in has[fan[end]]:
                end += 1
            for m in range(end):
                c = colors[fan[m + 1]]
                del has[fan[m + 1]][c]
                has[i][c], has[fan[m]][c] = fan[m], i
            has[i][b], has[fan[end]][b] = fan[end], i
    return {(i, j): c for i, some in enumerate(has) for c, j in some.items() if i < j}


# ---------------------------------------------------------------------------
# How many ways there are
# ---------------------------------------------------------------------------

def _times(p, q):
    result = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i + j] += a * b
    return result


def _chromatic(rows, known):
    """The coefficients of the chromatic polynomial, lowest power first."""
    result, left = [1], (1 << len(rows)) - 1
    while True:                                   # if all neighbors are joined, it can have all but their colors
        for i in _bits(left):
            near = rows[i] & left
            if all(not near & ~rows[j] & ~(1 << j) for j in _bits(near)):
                result = _times(result, [-_count(near), 1])
                left ^= 1 << i
                break
        else:
            break
    for piece in _pieces_in(rows, left):
        spots = sorted(_bits(piece), key=lambda i: (_count(rows[i] & piece), i))
        place = {i: k for k, i in enumerate(spots)}
        small = tuple(sum(1 << place[j] for j in _bits(rows[i] & piece)) for i in spots)
        if small not in known:
            if len(known) >= _MOST_GRAPHS:
                raise ValueError("this graph is too large for its chromatic polynomial")
            known[small] = _split(small, known)
        result = _times(result, known[small])
    return result


def _split(rows, known):
    """Two vertices have the same color or different ones. Being joined means different ones, and being one
    vertex means the same."""
    n = len(rows)
    dense = 3 * sum(map(_count, rows)) > 2 * n * (n - 1)
    # The vertex with the most neighbors, and the one that shares the most with it.
    i = max(range(n), key=lambda i: _count(rows[i]) if not dense or _count(rows[i]) < n - 1 else -1)
    others = [j for j in range(n) if j != i and bool(rows[i] >> j & 1) != dense]
    j = max(others, key=lambda j: _count(rows[i] & rows[j]))
    i, j = min(i, j), max(i, j)
    changed = list(rows)
    changed[i] ^= 1 << j
    changed[j] ^= 1 << i
    low = (1 << j) - 1
    one = []
    for k, row in enumerate(rows):
        if k == j:
            continue
        if k == i:
            row |= rows[j]
        elif row >> j & 1:
            row |= 1 << i
        row &= ~(1 << j) & ~(1 << k)
        one.append(row & low | row >> 1 & ~low)
    a, b = _chromatic(changed, known), _chromatic(one, known)
    sign = 1 if dense else -1
    return [x + sign * (b[k] if k < len(b) else 0) for k, x in enumerate(a)]
