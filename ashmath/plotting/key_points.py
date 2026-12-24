"""Key points of functions: roots, highest and lowest points, and where two graphs cross.

The search of proven_roots finds them, so that the plot can say that they are really there and whether
any could be missing. Where it can't follow a function, ordinary floats look for them."""

import time
from array import array

from ..calculus.proofs import _Roots
from ..core.expressions import _diff, _evaluate, Expr
from ..core.num import Num
from .axes import ORDINARY
from .drawing import _Function
from .layers import _ends, _listed_all, _PointsLayer

__all__ = []

_WHAT = ("roots", "extremes", "crossings")
_MOST = 400                 # more marks than this would hide the graph
_ONE = {"roots": "root", "extremes": "extreme", "crossings": "crossing"}


class KeyPoint:
    """One of the points that Plot.key_points() finds.

    what is "root", "maximum", "minimum", "saddle", "flat" or "crossing". place has the coordinates
    as floats, and proven says whether it's sure to be there."""

    __slots__ = ("what", "place", "proven")

    def __init__(self, what, place, proven):
        self.what, self.place, self.proven = what, tuple(place), proven

    def __repr__(self):
        place = ", ".join(f"{v:.6g}" for v in self.place)
        return f"<{self.what} at ({place}){'' if self.proven else ', not proven'}>"


class _KeyLayer(_PointsLayer):
    """The key points of some functions, for the part of the plot that can be seen."""

    follows = True              # it has no say in which part that is

    def __init__(self, functions, show, ranges, dimensions, sliders, changed, style):
        super().__init__([[0.0]] * dimensions, changed, dict({"color": "black", "size": 9}, **style))
        self.ranges, self.show, self.functions = ranges, show, functions
        self.sliders, self._found, self.found, self._told = sliders, {}, [], "key points"
        self.found_in = None

    def _usual_text(self):
        return self._told

    def points(self, view, out):
        axes = view.get("axes", ORDINARY)
        ranges = [axes.numbers(d, *view["ranges"][d]) for d in range(self.dimensions - 1)]
        for d, given in enumerate(self.ranges):
            if given is not None:
                low, high = _ends(given)
                ranges[d] = max(low, ranges[d][0]), min(high, ranges[d][1])
        points, complete = self._look(ranges, view["rough"])
        # Those just outside the view stay, so that they are there while it's dragged.
        self.found = [p for p in points if all(a <= v <= b for v, (a, b) in zip(p.place, ranges))]
        many = len(self.found) > _MOST
        self._told = self._words(complete) if not many else "too many key points to show"
        shown = [] if many else points
        self.numbers = [[p.place[d] for p in shown] for d in range(self.dimensions)]
        frame = super().points(view, out)
        frame["hollow"] = [k for k, p in enumerate(shown) if not p.proven]
        frame["texts"] = [p.what for p in shown]
        frame["label"] = self.text()
        return frame

    def _words(self, complete):
        counts = []
        for what in self.show:
            kinds = {"roots": ("root",), "crossings": ("crossing",)}.get(what, ("maximum", "minimum", "saddle", "flat"))
            n = sum(p.what in kinds for p in self.found)
            counts.append(f"{n} {_ONE[what] if n == 1 else what}")
        text = ", ".join(counts)
        if any(p.proven for p in self.found) or complete:
            text += ", in part proven" if not all(p.proven for p in self.found) else \
                ", all proven" if complete else ", proven, but maybe more"
        return text

    def _deep_functions(self):
        return None                     # its proofs are for places that floats can name

    def some_points(self, ranges, axes):
        return [[] for _ in range(self.dimensions)]

    def _look(self, ranges, rough):
        """(points, is it proven that these are all), for a bit more than these ranges."""
        now = tuple(s.value for s in self.sliders.values())
        if any(not a < b for a, b in ranges):
            return [], True
        kept = self._found.get("fine")
        if kept and kept[0] == now and all(low <= a and b <= high and high - low < 6 * (b - a)
                                           for (a, b), (low, high) in zip(ranges, kept[1])):
            return kept[2]
        wide = []
        for d, (a, b) in enumerate(ranges):
            low, high = a - (b - a) * 0.5, b + (b - a) * 0.5
            if self.ranges[d] is not None:
                low, high = max(low, _ends(self.ranges[d])[0]), min(high, _ends(self.ranges[d])[1])
            wide.append((low, high))
        found = self._surface(wide, rough) if self.dimensions == 3 else self._curves(*wide[0], rough)
        if not rough:
            self._found["fine"] = now, wide, found
        return found

    # ---- graphs y = f(x) ----

    def _curves(self, a, b, rough):
        points, complete = [], True
        jobs = [("roots", f, None) for f in self.functions if "roots" in self.show]
        jobs += [("extremes", f, None) for f in self.functions if "extremes" in self.show]
        if "crossings" in self.show:
            jobs += [("crossings", f, g) for k, f in enumerate(self.functions) for g in self.functions[k + 1:]]
        for what, f, g in jobs:
            some, all_ = self._one(what, f, g, a, b, rough)
            points += some
            complete = complete and all_
        return points, complete

    def _one(self, what, f, g, a, b, rough):
        """The roots of f, f' or f - g between a and b, as KeyPoints."""
        tree = None
        if f.trees is not None and (g is None or g.trees is not None):
            tree = _real_only(f._with_numbers()[0])
            if g is not None:
                tree = tree - _real_only(g._with_numbers()[0])

        def value(x):
            return _listed_all(f.drawer.values(array("d", x).tobytes(), 1, f.slider_values()))[1::2]

        def off(x):
            """What should be 0 for these x, in floats."""
            if what == "extremes":
                h = [max(abs(v), (b - a) * 1e-3) * 1e-5 for v in x]
                high, low = value([v + d for v, d in zip(x, h)]), value([v - d for v, d in zip(x, h)])
                return [(p - q) / (2 * d) for p, q, d in zip(high, low, h)]
            if g is None:
                return list(value(x))
            other = _listed_all(g.drawer.values(array("d", x).tobytes(), 1, g.slider_values()))[1::2]
            return [p - q for p, q in zip(value(x), other)]
        found = None
        if tree is not None and not rough:
            found = _proven(tree if what != "extremes" else _slope(tree), a, b)
        proven, possible = found or ([], None)
        spots = [(x, True) for x in proven]
        if possible is None:
            end = time.monotonic() + (0 if rough else _PATIENCE)
            for x in _by_floats(off, a, b, 3000 if f.fast else 400):
                spots.append((x, time.monotonic() < end and _alone(tree, what, x, (b - a) * 1e-7)))
        else:
            spots += [(x, False) for x in _touching(off, value, possible, what, a, b)]
        spots.sort()
        points = []
        for (x, sure), y in zip(spots, value([x for x, _ in spots]) if spots else []):
            if not abs(y) < float("inf"):
                continue
            kind = _ONE[what]
            if what == "extremes":
                h = (b - a) * 1e-4
                left, right = off([x - h])[0], off([x + h])[0]
                kind = "maximum" if left > 0 > right else "minimum" if left < 0 < right else "flat"
            points.append(KeyPoint(kind, (x, 0.0 if what == "roots" else y), sure))
        return points, possible == []

    # ---- graphs z = f(x, y) ----

    def _surface(self, ranges, rough):
        """The places where both slopes are 0, by Newton's method from many places."""
        points = []
        for f in self.functions:
            if f.trees is None:
                continue
            tree = _real_only(f._with_numbers()[0])
            try:
                slopes = [_diff(tree, {}, d) for d in (0, 1)]
                seconds = [_diff(slopes[0], {}, 0), _diff(slopes[0], {}, 1), _diff(slopes[1], {}, 1)]
            except Exception:              # a function whose derivative isn't known
                continue
            every = [tree] + slopes + seconds

            def all_(x, y, every=every):
                memo = {}
                return [_evaluate(t, [x, y], memo) for t in every]
            points += _flat_places(_Function(all_, 2, 6, {}), ranges, 12 if rough else 30)
        return points, False


def _real_only(tree):
    """The same formula, for real numbers only: there real(a) is a, and abs has a slope."""
    if tree.op == "f" and tree.args[0] in ("real", "conjugate"):
        return _real_only(tree.args[1])
    return Expr(tree.op, *[_real_only(a) if isinstance(a, Expr) else a for a in tree.args])


def _slope(tree):
    try:
        return _real_only(_diff(tree, {}))
    except Exception:                  # there is no formula for the slope
        return None


_PATIENCE = 1          # how many seconds a proof may take. The tests wait longer, for slow computers


class _TooLong(Exception):
    pass


class _Quick(_Roots):
    """The search of proven_roots, that gives up after a second."""

    def look(self, a, b):
        if time.monotonic() > self.end:
            raise _TooLong
        return super().look(a, b)


def _alone(tree, what, x, h):
    """Is there proof of exactly one root this close to x?"""
    if tree is not None and what == "extremes":
        tree = _slope(tree)
    found = _proven(tree, x - h, x + h, 0.05)
    return found is not None and len(found[0]) == 1


def _proven(tree, a, b, seconds=1.0):
    """(places that are proven, intervals that may have more), or None if there's no proof."""
    if tree is None:
        return None
    if tree.op == "c":                 # a constant, 0 everywhere or nowhere
        return None if tree.args[0] == 0 else ([], [])
    old = Num.precision
    Num.precision = 20
    try:
        search = _Quick(lambda x: _evaluate(tree, [x], {}), Num(a), Num(b), 16)
        search.end = time.monotonic() + seconds * _PATIENCE
        found = search.find()
    except Exception:                  # it takes too long, or has something that proofs can't follow
        return None
    finally:
        Num.precision = old
    return [float(x.midpoint) for x in found.proven], [(float(x.lower), float(x.upper)) for x in found.possible]


def _by_floats(off, a, b, n):
    """Places between a and b where the function changes its sign without a jump."""
    x = [a + (b - a) * k / n for k in range(n + 1)]
    y = off(x)
    found = [p for p, v in zip(x, y) if v == 0]
    if len(found) > n // 10:           # 0 on a whole stretch
        return []
    pairs = [(p, q, u) for p, q, u, v in zip(x, x[1:], y, y[1:]) if u * v < 0]
    sizes = [abs(u) + abs(v) for u, v in zip(y, y[1:]) if u * v < 0]
    for _ in range(50):
        if not pairs:
            break
        middles = [(p + q) / 2 for p, q, _ in pairs]
        pairs = [(p, m, u) if u * v <= 0 else (m, q, u) for (p, q, u), m, v in zip(pairs, middles, off(middles))]
    ends = off([p for p, _, _ in pairs]) if pairs else []
    # At a pole or a jump the values don't get small.
    return sorted(found + [p for (p, _, _), v, size in zip(pairs, ends, sizes) if abs(v) < 1e-3 * size])


def _touching(off, value, possible, what, a, b):
    """The middles of these intervals where floats also say that something is there."""
    found, last = [], None
    size = sorted(abs(v) for v in value([a + (b - a) * k / 200 for k in range(201)]) if abs(v) < float("inf"))
    size = size[len(size) // 2] if size else 1.0
    for low, high in possible:
        if high - low > (b - a) * 1e-3:
            continue
        x, h = (low + high) / 2, (b - a) * 1e-4
        if abs(x) < h * 1e-3 and low <= 0 <= high:
            x = 0.0
        if last is not None and x - last < h:
            continue
        here, left, right = value([x, x - h, x + h])
        if here != here:
            here = (left + right) / 2
        near = abs(here - left) + abs(here - right) < 0.05 * size
        if what == "extremes":
            good = near and off([x - h])[0] * off([x + h])[0] < 0
        else:
            y = off([x, x - h, x + h])
            good = near and abs(y[0]) <= 1e-6 * size and abs(y[1]) + abs(y[2]) < 0.05 * size
        if good:
            found.append(x)
            last = x
    return found


def _flat_places(f, ranges, n):
    """Where the slopes of a surface are 0. f gives the height, both slopes and the second
    derivatives (xx, xy and yy)."""
    (a, b), (c, d) = ranges
    spots = [(a + (b - a) * (i + 0.5) / n, c + (d - c) * (j + 0.5) / n) for i in range(n) for j in range(n)]
    for round_ in range(25):
        values = f.drawer.values(array("d", [v for s in spots for v in s]).tobytes(), 2, f.slider_values())
        values, moved = _listed_all(values), []
        for k, (x, y) in enumerate(spots):
            _, p, q, xx, xy, yy = values[6 * k:6 * k + 6]
            det = xx * yy - xy * xy
            if not (det == det and abs(det) > 0):
                if p == 0 == q and round_ == 24:
                    moved.append((x, y))
                continue
            dx, dy = (yy * p - xy * q) / det, (xx * q - xy * p) / det
            much = max(abs(dx) / (b - a), abs(dy) / (d - c)) * n / 2
            if much > 1:                         # stay close
                dx, dy = dx / much, dy / much
            x, y = x - dx, y - dy
            if a <= x <= b and c <= y <= d:
                moved.append((x, y))
        spots = moved
        if not spots:
            return []
    values = _listed_all(f.drawer.values(array("d", [v for s in spots for v in s]).tobytes(), 2, f.slider_values()))
    size = [max(abs(values[6 * k + i]) for k in range(len(spots))) for i in range(3, 6)]
    size = max(size) * max(b - a, d - c) or 1.0
    found = []
    for k, (x, y) in enumerate(spots):
        z, p, q, xx, xy, yy = values[6 * k:6 * k + 6]
        if not abs(p) + abs(q) < 1e-9 * size or any(
                abs(x - o.place[0]) < 1e-6 * (b - a) and abs(y - o.place[1]) < 1e-6 * (d - c) for o in found):
            continue
        det = xx * yy - xy * xy
        what = "flat" if abs(det) <= 1e-9 * (abs(xx) + abs(yy) + abs(xy)) ** 2 else \
            "saddle" if det < 0 else "maximum" if xx < 0 else "minimum"
        found.append(KeyPoint(what, (x, y, z), False))
        if len(found) > _MOST:
            break
    return found
