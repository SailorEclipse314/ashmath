"""Where to put the vertices of a graph in a picture, in ordinary floats."""

from ..core.float_functions import atan2, cos, hypot, pi, sin, sqrt
from ..core.randomness import Random
from ..logic.relations import _bits
from .planarity import _block_faces, _in_one_block, _is_planar
from .walks import _count, _pieces, _steps

__all__ = []

_CAREFUL = 60           # up to here, the vertices of a drawing without crossings are moved to nicer places


def _circle(n):
    """n places around a circle, from the top, 1 apart."""
    r = 0.5 / sin(pi / n) if n > 1 else 0.0
    return [(r * sin(2 * pi * k / n), r * cos(2 * pi * k / n)) for k in range(n)]


def _layout(rows, dimensions):
    """A place for each vertex. In 2D there are no crossings if that is possible."""
    parts = []
    for piece in _pieces(rows):
        spots = list(_bits(piece))
        place = {i: k for k, i in enumerate(spots)}
        small = [sum(1 << place[j] for j in _bits(rows[i])) for i in spots]
        parts.append((spots, _one_piece(small, dimensions)))
    # The parts go next to each other in rows, the large ones first.
    sizes = []
    for spots, places in parts:
        low = [min(c) for c in zip(*places)]
        size = [max(c) - a + 1 for c, a in zip(zip(*places), low)]
        sizes.append((size, spots, [[v - a for v, a in zip(p, low)] for p in places]))
    sizes.sort(key=lambda part: (-part[0][1], -part[0][0]))
    wide = max(max(s[0] for s, _, _ in sizes), 1.4 * sqrt(sum(s[0] * s[1] for s, _, _ in sizes))) if sizes else 0
    result, x, y, tall = [None] * len(rows), 0.0, 0.0, 0.0
    for size, spots, places in sizes:
        if x and x + size[0] > wide + 1e-9:
            x, y, tall = 0.0, y - tall, 0.0
        tall = max(tall, size[1])
        for i, p in zip(spots, places):
            result[i] = (p[0] + x, p[1] + y - size[1]) + tuple(p[2:])
        x += size[0]
    return result


def _one_piece(rows, dimensions):
    n = len(rows)
    if n == 1:
        return [(0.0,) * dimensions]
    if n > 400:
        return [p + (0.0,) * (dimensions - 2) for p in _circle(n)]
    far = [_steps(rows, i)[0] for i in range(n)]
    if dimensions == 2:
        if sum(map(_count, rows)) == 2 * (n - 1):
            return _tree(rows, far)
        if sum(map(_count, rows)) == 2 * n and all(_count(row) == 2 for row in rows):
            around, before = [0], None
            while len(around) < n:
                i = next(j for j in _bits(rows[around[-1]]) if j != before)
                before = around[-1]
                around.append(i)
            places = [None] * n
            for i, p in zip(around, _circle(n)):
                places[i] = p
            return places
        if n <= 120 and _is_planar(rows):
            return _flat(rows, far)
    best = None
    random = Random(1)
    for turn in range(1 if dimensions == 3 or n > 40 else 6):
        places = [p + (0.0,) * (dimensions - 2) for p in _circle(n)]
        if turn or dimensions == 3:
            places = [tuple(random.uniform(-n / 6, n / 6) for _ in range(dimensions)) for _ in rows]
        places = _spread(places, far)
        if dimensions == 3:
            return places
        cost = _crossings(places, rows)
        if best is None or cost < best[0]:
            best = cost, places
    return best[1]


def _tree(rows, far):
    """The root on top, and each vertex above the middle of those that hang from it."""
    n = len(rows)
    root = min(range(n), key=lambda i: (max(far[i]), i))       # in the middle, so that the tree isn't tall
    order, parent = [root], {root: None}
    for i in order:
        for j in _bits(rows[i]):
            if j != parent[i]:
                parent[j] = i
                order.append(j)
    below = {i: [j for j in _bits(rows[i]) if j != parent[i]] for i in order}
    x = [0.0] * n
    edges = {}                                                 # the left and right end at each depth below i
    for i in reversed(order):
        left, right = [], []
        for j in below[i]:
            a, b = edges.pop(j)
            shift = max((r - l + 1 for r, l in zip(right, a)), default=0.0)
            x[j] = shift                                       # counted from the first one
            a, b = [v + shift for v in a], [v + shift for v in b]
            left, right = left + a[len(left):], b + right[len(b):]
        middle = (x[below[i][0]] + x[below[i][-1]]) / 2 if below[i] else 0.0
        for j in below[i]:
            x[j] -= middle
        edges[i] = [0.0] + [v - middle for v in left], [0.0] + [v - middle for v in right]
    for i in order[1:]:
        x[i] += x[parent[i]]
    return [(x[i], -1.2 * far[root][i]) for i in range(n)]


# ---------------------------------------------------------------------------
# Loops, and several edges between the same vertices
# ---------------------------------------------------------------------------

def _drawn_edges(graph, places):
    """Each edge as (its points, its weight). An edge that is alone is a straight line, others are bent."""
    groups, crowded = {}, set()
    for i, j, w in graph._all():
        groups.setdefault((min(i, j), max(i, j)), []).append((i, j, w))
    found = []
    for (i, j), some in groups.items():
        if len(some) > 1 and i != j:
            crowded.update((i, j))
    size = min((hypot(*[a - b for a, b in zip(places[i], places[j])]) for i, j in groups if i != j), default=1.0)
    for (i, j), some in groups.items():
        p, q = places[i], places[j]
        if i == j:
            way, wide, room = _free_way(i, groups, places, i in crowded)
            for k, (_, _, w) in enumerate(some):
                long = min(0.45 * size, 0.7 * room) * (k + 1) / len(some)
                found.append((_loop(p, way, wide * (0.4 + 0.6 * (k + 1) / len(some)), long), w))
        elif len(some) < 2:
            found += [([places[a], places[b]], w) for a, b, w in some]
        else:
            high = min(0.12 * hypot(*[a - b for a, b in zip(p, q)]), 0.12 * _room(i, j, groups, places))
            aside = _aside(p, q)
            for k, (a, b, w) in enumerate(some):
                bend = high * (2 * k / (len(some) - 1) - 1)
                line = [tuple(x + (y - x) * t / 16 + 4 * bend * t / 16 * (1 - t / 16) * s for x, y, s in zip(p, q, aside))
                        for t in range(17)]
                found.append((line if a == i else line[::-1], w))
    return found


def _aside(p, q):
    """A direction of length 1 that is square to the way from p to q."""
    way = [b - a for a, b in zip(p, q)]
    long = hypot(way[0], way[1])
    return [-way[1] / long, way[0] / long] + [0.0] * (len(p) - 2) if long > 1e-9 else [1.0] + [0.0] * (len(p) - 1)


def _room(i, j, groups, places):
    """How far the edge from i to j is from everything else in the plane."""
    p, q, best = places[i], places[j], float("inf")
    for k, r in enumerate(places):
        if k not in (i, j) and p[:2] != q[:2]:
            best = min(best, _gap(r, p, q))
    for a, b in groups:
        if places[a][:2] != places[b][:2]:
            best = min([best] + [_gap(places[k], places[a], places[b]) for k in (i, j) if k not in (a, b)])
    return best


def _free_way(i, groups, places, crowded):
    """The middle of the widest gap between the edges at a vertex, as an angle, how wide a loop there can be,
    and how far it is to the other vertices and edges."""
    p, near = places[i], [b if a == i else a for a, b in groups if i in (a, b) and a != b]
    angles = sorted(atan2(places[j][1] - p[1], places[j][0] - p[0]) for j in near)
    way, gap = pi / 2, 2 * pi
    if angles:
        gap, start = max((b - a, a) for a, b in zip(angles, angles[1:] + [angles[0] + 2 * pi]))
        way = start + gap / 2
    others = [hypot(r[0] - p[0], r[1] - p[1]) for k, r in enumerate(places) if k != i and k not in near]
    others += [_gap(p, places[a], places[b]) for a, b in groups if i not in (a, b) and places[a][:2] != places[b][:2]]
    return way, min(1.2, max(0.2, 0.6 * (gap - 0.8 * crowded))), min(others, default=1.0)


def _loop(p, way, wide, long):
    """A curve from p back to p, with two straight sides and a round end, wide as an angle."""
    points = []
    for k in range(25):
        t = pi * k / 24                                    # r = sin(t) goes out and back in
        turn, r = way + wide / 2 * cos(t), long * sin(t) ** 0.5
        points.append((p[0] + r * cos(turn), p[1] + r * sin(turn)) + tuple(p[2:]))
    points[0] = points[-1] = tuple(p)
    return points


# ---------------------------------------------------------------------------
# Without crossings
# ---------------------------------------------------------------------------

def _flat(rows, far):
    """Straight lines without crossings. One face becomes the outside, the others are filled with triangles, and
    then each vertex goes to the middle of its neighbors (Tutte's theorem says that this works)."""
    n = len(rows)
    more = _in_one_block(rows)
    faces = _block_faces(more)
    outside = max(faces, key=len)
    near = [set(_bits(row)) for row in more]
    for face in faces:
        if face is not outside and len(face) > 3:
            for i in face:
                near[i].add(len(near))
            near.append(set(face))
    places = [None] * len(near)
    r = 0.5 / sin(pi / len(outside)) * max(1.0, sqrt(n / len(outside)))
    for i, (x, y) in zip(outside, _circle(len(outside))):
        size = r / hypot(x, y)
        places[i] = x * size, y * size
    free = [i for i, p in enumerate(places) if p is None]
    number = {i: k for k, i in enumerate(free)}
    system = []
    for i in free:
        row = [0.0] * (len(free) + 2)
        row[number[i]] = float(len(near[i]))
        for j in near[i]:
            if j in number:
                row[number[j]] -= 1
            else:
                row[-2] += places[j][0]
                row[-1] += places[j][1]
        system.append(row)
    for k, row in enumerate(system):                           # the diagonal is large enough without swaps
        row[k:] = [v / row[k] for v in row[k:]]
        for other in system[k + 1:]:
            if other[k]:
                c = other[k]
                other[k:] = [a - c * b for a, b in zip(other[k:], row[k:])]
    for k in range(len(system) - 1, -1, -1):
        x, y = system[k][-2:]
        for m in range(k + 1, len(system)):
            c = system[k][m]
            if c:
                x -= c * places[free[m]][0]
                y -= c * places[free[m]][1]
        places[free[k]] = x, y
    places = places[:n]
    return _nicer(places, rows, far) if n <= _CAREFUL else places


def _side(p, q, r):
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _cross(p, q, r, s):
    """Do the lines from p to q and from r to s meet?"""
    return _side(p, q, r) * _side(p, q, s) <= 0 and _side(r, s, p) * _side(r, s, q) <= 0 and \
        max(p[0], q[0]) >= min(r[0], s[0]) and max(r[0], s[0]) >= min(p[0], q[0]) and \
        max(p[1], q[1]) >= min(r[1], s[1]) and max(r[1], s[1]) >= min(p[1], q[1])


def _gap(p, a, b):
    """How far p is from the line between a and b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _nicer(places, rows, far):
    """Move the vertices so that their distances fit the number of steps between them, without making any new
    crossing or putting one too close to an edge."""
    n, places = len(rows), list(places)
    edges = [(i, j) for i, row in enumerate(rows) for j in _bits(row) if i < j]

    def cost(i, p):
        total = 0.0
        for j, q in enumerate(places):
            if j != i:
                total += (hypot(p[0] - q[0], p[1] - q[1]) / far[i][j] - 1) ** 2
        for a, b in edges:
            if i not in (a, b):
                total += 0.05 / (_gap(p, places[a], places[b]) ** 2 + 1e-9)
        for j in _bits(rows[i]):
            for k, q in enumerate(places):
                if k not in (i, j) and p != places[j]:
                    total += 0.05 / (_gap(q, p, places[j]) ** 2 + 1e-9)
        return total

    def clear(i, p):
        ends = [(j, places[j]) for j in _bits(rows[i])]
        for a, b in edges:
            if i in (a, b):
                continue
            pa, pb = places[a], places[b]
            for j, q in ends:
                if j == a or j == b:                           # they share an end, so only lying on it is bad
                    other = pb if j == a else pa
                    if abs(_side(q, p, other)) < 1e-9:
                        return False
                elif _cross(p, q, pa, pb):
                    return False
        return True
    size = sum(hypot(places[a][0] - places[b][0], places[a][1] - places[b][1]) for a, b in edges) / len(edges)
    places = [(x / size, y / size) for x, y in places]
    step = 0.6
    for _ in range(min(40, 1 + 60000 // (n * len(edges)))):
        for i in range(n):
            now, best = cost(i, places[i]), None
            for k in range(8):
                p = places[i][0] + step * cos(pi * k / 4 + 0.3), places[i][1] + step * sin(pi * k / 4 + 0.3)
                c = cost(i, p)
                if c < now - 1e-9 and clear(i, p):
                    now, best = c, p
            if best is not None:
                places[i] = best
        step *= 0.88
    return places


# ---------------------------------------------------------------------------
# With crossings
# ---------------------------------------------------------------------------

def _spread(places, far):
    """Move the vertices so that their distances come close to the number of steps between them (SMACOF, where
    short distances count more)."""
    n = len(places)
    weight = [[1.0 / (d * d) if d else 0.0 for d in row] for row in far]
    total = [sum(row) for row in weight]
    for _ in range(max(10, min(150, 1500000 // (n * n)))):
        columns, moved = list(zip(*places)), []
        for i, p in enumerate(places):
            sums = [0.0] * len(p)
            apart = [hypot(*[a - b for a, b in zip(p, q)]) for q in places]
            pull = [w * d / a if a > 1e-9 else 0.0 for w, d, a in zip(weight[i], far[i], apart)]
            for c, column in enumerate(columns):
                sums[c] = sum(w * b + k * (p[c] - b) for w, k, b in zip(weight[i], pull, column)) / total[i]
            moved.append(tuple(sums))
        places = moved
    return places


def _crossings(places, rows):
    """How many crossings there are, and more if a vertex is almost on an edge."""
    edges, total = [(i, j) for i, row in enumerate(rows) for j in _bits(row) if i < j], 0
    if len(edges) > 400:
        return 0
    for k, (a, b) in enumerate(edges):
        for c, d in edges[:k]:
            total += len({a, b, c, d}) == 4 and _cross(places[a], places[b], places[c], places[d])
        total += sum(5 for i, p in enumerate(places) if i not in (a, b) and _gap(p, places[a], places[b]) < 0.15)
    return total
