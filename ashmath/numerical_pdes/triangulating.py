"""Triangles from points and sides: Delaunay's triangulation, sides that must stay, and better triangles."""

from ..core.float_functions import hypot, inf
from ..core.fraction import Fraction

__all__ = []


# ---------------------------------------------------------------------------
# Points are pairs of floats. A triangulation is a dictionary: across[a, b] is the
# third corner of the triangle to the left of the way from a to b. Each triangle is
# in there three times, and the triangle on the other side is at across[b, a].
#
# Whether a point is left of a line or inside a circle is decided with floats if they
# are sure, and with exact fractions if not. Otherwise rounding errors can make
# triangles that overlap.
# ---------------------------------------------------------------------------

def _turn(p, q, r):
    """Twice the area of p, q, r: positive if they go round to the left. The sign is always right."""
    left, right = (q[0] - p[0]) * (r[1] - p[1]), (q[1] - p[1]) * (r[0] - p[0])
    out = left - right
    if abs(out) > 4e-16 * (abs(left) + abs(right)):
        return out
    (a, b), (c, d), (e, f) = [(Fraction(x), Fraction(y)) for x, y in (p, q, r)]
    out = (c - a) * (f - b) - (d - b) * (e - a)
    return float(out) or (1e-300 if out > 0 else -1e-300 if out < 0 else 0.0)


def _in_circle(p, q, r, s):
    """Is s inside the circle through p, q, r, which go round to the left?"""
    def terms(p, q, r, s):
        a, b, c, d, e, f = p[0] - s[0], p[1] - s[1], q[0] - s[0], q[1] - s[1], r[0] - s[0], r[1] - s[1]
        u, v, w = a * a + b * b, c * c + d * d, e * e + f * f
        return u * (c * f - d * e), v * (e * b - f * a), w * (a * d - b * c), \
            u * (abs(c * f) + abs(d * e)) + v * (abs(e * b) + abs(f * a)) + w * (abs(a * d) + abs(b * c))
    x, y, z, size = terms(p, q, r, s)
    total = x + y + z
    if abs(total) > 2e-15 * size:
        return total > 0
    x, y, z, _ = terms(*[(Fraction(x), Fraction(y)) for x, y in (p, q, r, s)])
    return x + y + z > 0


def _center(p, q, r):
    """The center of the circle through three points, and its radius."""
    a, b, c, d = q[0] - p[0], q[1] - p[1], r[0] - p[0], r[1] - p[1]
    k = 2 * (a * d - b * c)
    if not k:
        return p, inf
    u, v = a * a + b * b, c * c + d * d
    x, y = (d * u - b * v) / k, (a * v - c * u) / k
    return (p[0] + x, p[1] + y), hypot(x, y)


class _Outside(Exception):
    """The way to a point leads out through this side."""


class _Triangulation:
    """The points, the triangles between them, and the sides that no triangle may cross.

    sides is {(a, b): (piece, s, t)} with a < b: this side is the part of a piece of the edge between its parameters s and t."""

    def __init__(self, points):
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        far = 40 * max(max(xs) - min(xs), max(ys) - min(ys))
        self.points = [(x - far, y - far / 2), (x + far, y - far / 2), (x, y + far)]      # one triangle around everything
        self.across, self.sides, self.last = {}, {}, (0, 1)
        self.add(0, 1, 2)

    def add(self, a, b, c):
        self.across[a, b], self.across[b, c], self.across[c, a] = c, a, b
        self.last = a, b

    def remove(self, a, b, c):
        del self.across[a, b], self.across[b, c], self.across[c, a]

    def is_side(self, a, b):
        return ((a, b) if a < b else (b, a)) in self.sides

    def triangles(self):
        return [(a, b, c) for (a, b), c in self.across.items() if a < b and a < c]

    def find(self, p, start=None, stay=False):
        """The triangle where p is. With stay=True, the way there may not cross a side."""
        across, points = self.across, self.points
        a, b = start or self.last
        if (a, b) not in across:
            a, b = next(iter(across))
        came = None
        for _ in range(4 * len(points) + 100):
            c = across[a, b]
            for u, v in ((a, b), (b, c), (c, a)):
                if (v, u) != came and _turn(points[u], points[v], p) < 0:
                    if (v, u) not in across or stay and self.is_side(u, v):
                        raise _Outside(u, v)
                    a, b, came = v, u, (u, v)
                    break
            else:
                return a, b, c
        for (a, b), c in list(across.items()):                 # it went round in circles
            if all(_turn(points[u], points[v], p) >= 0 for u, v in ((a, b), (b, c), (c, a))):
                return a, b, c
        raise _Outside(a, b)

    def insert(self, p, start=None):
        """The number of the point p, after it got its triangles."""
        a, b, c = self.find(p, start)
        for u in (a, b, c):
            if self.points[u] == p:
                return u
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            if not _turn(self.points[u], self.points[v], p):
                return self.split(u, v, p)
        new = len(self.points)
        self.points.append(p)
        self.remove(a, b, c)
        for u, v in ((a, b), (b, c), (c, a)):
            self.add(u, v, new)
        self.settle([(a, b), (b, c), (c, a)], new)
        return new

    def split(self, u, v, p):
        """Put p between u and v, where there is a triangle on one side or on both."""
        new, outer = len(self.points), []
        self.points.append(p)
        for a, b in ((u, v), (v, u)):
            c = self.across.get((a, b))
            if c is not None:
                self.remove(a, b, c)
                self.add(a, new, c)
                self.add(new, b, c)
                outer += [(c, a), (b, c)]
        self.settle(outer, new)
        return new

    def settle(self, waiting, new):
        """Turn edges until no circle around a triangle has another point in it."""
        points = self.points
        while waiting:
            a, b = waiting.pop()
            d = self.across.get((b, a))
            if d is None or self.across.get((a, b)) != new or self.is_side(a, b):
                continue
            if _in_circle(points[a], points[b], points[new], points[d]):
                self.remove(a, b, new)
                self.remove(b, a, d)
                self.add(a, d, new)
                self.add(d, b, new)
                waiting += [(a, d), (d, b)]

    def keep(self, a, b, what):
        """Make the way from a to b an edge, and a side. what is (piece, s, t)."""
        points, across = self.points, self.across
        p, q = points[a], points[b]
        if (a, b) not in across and (b, a) not in across:
            crossed = []
            for (u, v) in across:
                if u < v and a not in (u, v) and b not in (u, v):
                    if _turn(p, q, points[u]) * _turn(p, q, points[v]) < 0 and _turn(points[u], points[v], p) * _turn(points[u], points[v], q) < 0:
                        crossed.append((u, v))
            for _ in range(20 * len(crossed) ** 2 + 100):
                if not crossed:
                    break
                u, v = crossed.pop(0)
                if self.is_side(u, v):
                    raise ValueError("the sides of the shape cross each other")
                c, d = across[u, v], across[v, u]
                if _turn(points[c], points[d], points[v]) <= 0 or _turn(points[d], points[c], points[u]) <= 0:
                    crossed.append((u, v))                      # its four corners don't bulge out, so later
                    continue
                self.remove(u, v, c)
                self.remove(v, u, d)
                self.add(u, d, c)
                self.add(d, v, c)
                if a not in (c, d) and b not in (c, d) and _turn(p, q, points[c]) * _turn(p, q, points[d]) < 0:
                    crossed.append((c, d))
            if (a, b) not in across and (b, a) not in across:
                raise ValueError("the sides of the shape touch or cross each other")
        if self.is_side(a, b):
            raise ValueError("two sides of the shape lie on each other")
        if a > b:
            a, b, what = b, a, (what[0], what[2], what[1])
        self.sides[a, b] = what

    def cut_out(self):
        """Take away what is outside: crossing a side goes from outside to inside or back."""
        inside, waiting = {}, []
        for (a, b), c in self.across.items():
            if 0 in (a, b, c):
                waiting.append((frozenset((a, b, c)), (a, b, c), False))
                break
        while waiting:
            name, (a, b, c), here = waiting.pop()
            if name in inside:
                continue
            inside[name] = here
            for u, v in ((a, b), (b, c), (c, a)):
                w = self.across.get((v, u))
                if w is not None:
                    waiting.append((frozenset((u, v, w)), (v, u, w), here != self.is_side(u, v)))
        for a, b, c in self.triangles():
            if not inside[frozenset((a, b, c))]:
                self.remove(a, b, c)
        self.last = next(iter(self.across))


def _improve(T, pieces, size, floor, most):
    """New points until each triangle is small enough and has no very small angle (Ruppert's method).

    size(x, y) is how long edges may be. Triangles with an edge shorter than floor stay, since a sharp corner of the shape can't be made any better."""
    points, across = T.points, T.across

    def halve(a, b):
        """A new point in the middle of a side."""
        a, b = min(a, b), max(a, b)
        piece, s, t = T.sides[a, b]
        p, q = points[a], points[b]
        middle, half = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), (s + t) / 2
        if pieces[piece].place is not None:
            there = pieces[piece].place(half)
            if all(c is None or _turn(points[u], there, points[c]) > 0 and _turn(there, points[v], points[c]) > 0
                   for u, v in ((a, b), (b, a)) for c in [across.get((u, v))]):
                middle = there
        del T.sides[a, b]
        T.sides[a, len(points)], T.sides[b, len(points)] = (piece, s, half), (piece, t, half)
        new = T.split(a, b, middle)
        waiting.extend((new, v) for (u, v) in around(new))

    def around(new):
        """The edges from a point, one for each of its triangles."""
        start = next(((u, v) for (u, v) in ((new, w) for w in near(new)) if (u, v) in across), None)
        out, edge = [], start
        while edge is not None and edge not in out:
            out.append(edge)
            edge = (new, across[edge])
            edge = edge if edge in across else None
        edge = start
        while edge is not None:                                # the other way round, as far as it goes
            w = across.get((edge[1], new))
            edge = (new, w) if w is not None and (new, w) not in out else None
            if edge is not None:
                out.append(edge)
        return out

    def near(new):
        return [T.last[0], T.last[1], across[T.last]] if new in (*T.last, across[T.last]) else [v for (u, v) in across if u == new]

    def is_near(a, b, p):
        """Is p inside the circle over the side from a to b? Then a triangle with both would be flat."""
        (x, y), (z, w) = points[a], points[b]
        return (x - p[0]) * (z - p[0]) + (y - p[1]) * (w - p[1]) < 0

    waiting = [(a, b) for a, b, c in T.triangles()]
    for a, b in list(T.sides):                                  # a point too close to a side
        todo = [(a, b)]
        while todo:
            u, v = todo.pop()
            if hypot(points[u][0] - points[v][0], points[u][1] - points[v][1]) > 2 * floor and (u, v) in T.sides and any(
                    c is not None and is_near(u, v, points[c]) for c in (across.get((u, v)), across.get((v, u)))):
                new = len(points)
                halve(u, v)
                todo += [(u, new), (v, new)]
    while waiting:
        a, b = waiting.pop()
        c = across.get((a, b))
        if c is None:
            continue
        if len(points) > most:
            raise ValueError(f"this needs more than {most} points. Give a larger size")
        p, q, r = points[a], points[b], points[c]
        center, radius = _center(p, q, r)
        shortest = min(hypot(p[0] - q[0], p[1] - q[1]), hypot(q[0] - r[0], q[1] - r[1]), hypot(r[0] - p[0], r[1] - p[1]))
        wanted = size((p[0] + q[0] + r[0]) / 3, (p[1] + q[1] + r[1]) / 3)
        if radius <= 0.9 * wanted and (radius <= 1.3 * shortest or shortest < floor):
            continue
        if radius <= 0.9 * wanted and any(T.is_side(u, v) and T.is_side(u, w) for u, v, w in ((a, b, c), (b, c, a), (c, a, b))
                                          if hypot(points[v][0] - points[w][0], points[v][1] - points[w][1]) == shortest):
            continue                                            # a sharp corner of the shape
        try:
            place = T.find(center, (a, b), stay=True)
        except _Outside as way:
            side = way.args
            if hypot(*[s - t for s, t in zip(points[side[0]], points[side[1]])]) > floor:
                halve(*side)
                waiting.append((a, b))
            continue
        # the triangles that would go away, and the sides next to them
        seen, todo, blocked = {frozenset(place)}, [place], None
        while todo and blocked is None:
            x, y, z = todo.pop()
            for u, v in ((x, y), (y, z), (z, x)):
                if T.is_side(u, v):
                    if is_near(u, v, center) and hypot(points[u][0] - points[v][0], points[u][1] - points[v][1]) > floor:
                        blocked = u, v
                        break
                    continue
                w = across.get((v, u))
                if w is not None and frozenset((u, v, w)) not in seen and _in_circle(points[v], points[u], points[w], center):
                    seen.add(frozenset((u, v, w)))
                    todo.append((v, u, w))
        if blocked is not None:
            halve(*blocked)
            waiting.append((a, b))
            continue
        count = len(points)
        new = T.insert(center, place[:2])
        if new == count:
            waiting.extend((new, v) for (u, v) in around(new))


def _smooth(points, triangles, still, rounds=3):
    """Move each inner point towards the middle of its neighbors, if its worst triangle doesn't get worse."""
    touching = [[] for _ in points]
    for a, b, c in triangles:
        touching[a].append((b, c))
        touching[b].append((c, a))
        touching[c].append((a, b))

    def worst(p, around):
        out = inf
        for b, c in around:
            q, r = points[b], points[c]
            twice = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
            out = min(out, twice / ((q[0] - p[0])**2 + (q[1] - p[1])**2 + (r[0] - p[0])**2 + (r[1] - p[1])**2 + (q[0] - r[0])**2 + (q[1] - r[1])**2))
        return out
    for _ in range(rounds):
        for k, around in enumerate(touching):
            if k in still or not around:
                continue
            n = len(around)
            p = sum(points[b][0] for b, _ in around) / n, sum(points[b][1] for b, _ in around) / n
            if worst(p, around) > worst(points[k], around):
                points[k] = p
