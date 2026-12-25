"""Drawing a graph without crossings: is it possible, and what are the faces?"""

from ..logic.relations import _bits
from .walks import _blocks, _count, _pieces, _reach, _shortest_cycle

__all__ = []


def _rows_of(edges, n):
    rows = [0] * n
    for i, j in edges:
        rows[i] |= 1 << j
        rows[j] |= 1 << i
    return rows


def _block_faces(rows):
    """The faces of a drawing of a graph that no single vertex takes apart, each as a list of vertices. They
    all go around the same way, so that each edge is in one of them each way. None if there is no such
    drawing. This is the method of Demoucron, Malgrange and Pertuiset."""
    everything = sum(1 << i for i, row in enumerate(rows) if row)
    n, m = _count(everything), sum(map(_count, rows)) // 2
    if m == 1:
        i, j = _bits(everything)
        return [[i, j]]
    if m > 3 * n - 6 and n > 2:
        return None
    cycle = _shortest_cycle(rows, False)[:-1]
    faces = [cycle, cycle[::-1]]
    masks = [sum(1 << i for i in cycle)] * 2
    drawn, left = masks[0], list(rows)

    def draw(path):
        for i, j in zip(path, path[1:]):
            left[i] &= ~(1 << j)
            left[j] &= ~(1 << i)
    draw(cycle + cycle[:1])
    while any(left):
        best = None
        for inside, ends in _fragments(left, drawn, everything):
            fits = [k for k, mask in enumerate(masks) if not ends & ~mask]
            if not fits:
                return None
            if best is None or len(fits) < best[0]:
                best = len(fits), fits[0], inside, ends
                if len(fits) == 1:
                    break
        _, k, inside, ends = best
        path = _through(left, inside, ends)
        draw(path)
        face, a, b = faces[k], path[0], path[-1]
        start = face.index(a)
        face = face[start:] + face[:start]
        end = face.index(b)
        faces[k:k + 1] = [path + face[end + 1:], face[:end] + path[:0:-1]]
        masks[k:k + 1] = [sum(1 << i for i in f) for f in faces[k:k + 2]]
        drawn |= sum(1 << i for i in path)
    return faces


def _fragments(left, drawn, everything):
    """What isn't drawn yet, in parts: (new vertices, drawn vertices that they are joined to). A single edge
    has no new vertices."""
    for i in _bits(drawn):
        for j in _bits(left[i] & drawn):
            if i < j:
                yield 0, 1 << i | 1 << j
    new = everything & ~drawn
    while new:
        inside, ends = _reach(left, new & -new, new), 0
        for i in _bits(inside):
            ends |= left[i] & drawn
        yield inside, ends
        new &= ~inside


def _through(left, inside, ends):
    """A path through a fragment from one drawn vertex to another."""
    a = next(_bits(ends))
    if not inside:
        return [a, next(_bits(ends ^ 1 << a))]
    came, todo = {a: None}, [a]
    for i in todo:
        for j in _bits(left[i] & (inside if i == a else inside | ends)):
            if j not in came:
                came[j] = i
                todo.append(j)
                if ends >> j & 1:
                    path = [j]
                    while came[path[-1]] is not None:
                        path.append(came[path[-1]])
                    return path[::-1]
    raise AssertionError("a fragment has only one end")


def _turns(rows):
    """For each vertex its neighbors in the order they go around it in a drawing without crossings, or None if
    there is none."""
    n = len(rows)
    around = [[] for _ in range(n)]
    for block in _blocks(rows):
        faces = _block_faces(_rows_of(block, n))
        if faces is None:
            return None
        after = {}                                   # (vertex, neighbor): the next neighbor
        for face in faces:
            for k, i in enumerate(face):
                after[i, face[k - 1]] = face[(k + 1) % len(face)]
        for i in {i for i, _ in after}:
            first = j = min(b for a, b in after if a == i)
            while True:                              # at a cut vertex the blocks come one after the other
                around[i].append(j)
                j = after[i, j]
                if j == first:
                    break
    return around


def _faces(around):
    """The faces, as closed walks without the first vertex at the end."""
    after = {(i, j): some[(k + 1) % len(some)] for i, some in enumerate(around) for k, j in enumerate(some)}
    faces, used = [], set()
    for i, some in enumerate(around):
        for j in some:
            if (i, j) in used:
                continue
            a, b, face = i, j, []
            while (a, b) not in used:
                used.add((a, b))
                face.append(a)
                a, b = b, after[b, a]
            faces.append(face)
    return faces


def _is_planar(rows):
    return _turns(rows) is not None


def _kuratowski(rows):
    """The edges of a part that can't be drawn without crossings, but could without any one of its edges."""
    n = len(rows)
    block = next(b for b in _blocks(rows) if _block_faces(_rows_of(b, n)) is None)
    edges, k = list(block), 0
    if len(edges) > 3 * n:                           # that many are already too many
        edges = edges[:3 * n]
    while k < len(edges):
        fewer = edges[:k] + edges[k + 1:]
        if _is_planar(_rows_of(fewer, n)):
            k += 1
        else:
            edges = fewer
    return edges


def _in_one_block(rows):
    """The same graph with more edges, so that no single vertex takes it apart. It stays planar."""
    rows = list(rows)

    def join(i, j):
        rows[i] |= 1 << j
        rows[j] |= 1 << i
    first, *others = _pieces(rows)
    for piece in others:
        join(next(_bits(first)), next(_bits(piece)))
    while True:
        blocks = _blocks(rows)
        if len(blocks) < 2:
            return rows
        near = {}
        for block in blocks:
            here = {}
            for i, j in block:
                here.setdefault(i, j)
                here.setdefault(j, i)
            for i, j in here.items():
                near.setdefault(i, []).append(j)
        some = max(near.values(), key=len)           # one neighbor of a cut vertex in each of its blocks
        for i, j in zip(some, some[1:]):
            join(i, j)
