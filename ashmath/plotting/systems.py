"""What systems of differential equations and repeated steps do in the long run: resting points, flow
lines, slices through an attractor and bifurcation diagrams."""

from array import array

from ..core.float_functions import floor, isfinite
from .axes import ORDINARY
from .drawing import _Function, _parts
from .flows import _ACCURACY, _names
from .key_points import KeyPoint
from .layers import _CURVE, _ends, _FIELD, _listed_all, _PointsLayer, _small_floats, Layer
from .sliders import _real

__all__ = []

_NONE = float("nan")


# ---------------------------------------------------------------------------
# Resting points
# ---------------------------------------------------------------------------

class _RestingLayer(_PointsLayer):
    """Where a system stands still, and whether it comes back after a push."""

    follows = True

    def __init__(self, f, ranges, dimensions, sliders, changed, style):
        super().__init__([[0.0]] * dimensions, changed, dict({"color": "black", "size": 10}, **style))
        self.f, self.ranges, self.found, self._known, self._told = f, ranges, [], None, "resting points"
        self.function = _Function(f, dimensions, dimensions, sliders)
        self.function.names = _names(f)
        self.function.try_at(*[0.5 if r is None else sum(_ends(r)) / 2 for r in ranges])

    def _usual_text(self):
        return self._told

    def _deep_functions(self):
        return None

    def some_points(self, ranges, axes):
        return [[] for _ in range(self.dimensions)]

    def points(self, view, out):
        axes = view.get("axes", ORDINARY)
        ranges = [axes.numbers(d, *r) for d, r in enumerate(view["ranges"])]
        for d, given in enumerate(self.ranges):
            if given is not None:
                low, high = _ends(given)
                ranges[d] = max(low, ranges[d][0]), min(high, ranges[d][1])
        now = tuple(s.value for s in self.function.sliders.values()), ranges, view["rough"]
        if self._known != now:
            self._known = now
            self.found = self._look(ranges, view["rough"]) if all(a < b for a, b in ranges) else []
        stable = sum(p.what.startswith("stable") for p in self.found)
        n = len(self.found)
        self._told = f"{n} resting point{'' if n == 1 else 's'}, {stable} stable"
        self.numbers = [[p.place[d] for p in self.found] for d in range(self.dimensions)]
        frame = super().points(view, out)
        return dict(frame, hollow=[k for k, p in enumerate(self.found) if not p.what.startswith("stable")],
                    texts=[p.what for p in self.found], label=self.text())

    def _values(self, spots):
        f, n = self.function, self.dimensions
        values = _listed_all(f.drawer.values(array("d", [v for s in spots for v in s]).tobytes(), n, f.slider_values()))
        return [values[i:i + n] for i in range(0, len(values), n)]

    def _slopes(self, spots, sizes):
        """The matrix of derivatives at each place, by columns."""
        steps = [max(1e-6 * s, 1e-300) for s in sizes]
        moved = [tuple(v + sign * steps[d] * (k == d) for k, v in enumerate(s))
                 for s in spots for d in range(len(sizes)) for sign in (1, -1)]
        values, n, found = self._values(moved), self.dimensions, []
        for i in range(len(spots)):
            found.append([[(p - q) / (2 * steps[d]) for p, q in
                           zip(values[2 * (n * i + d)], values[2 * (n * i + d) + 1])] for d in range(n)])
        return found

    def _look(self, ranges, rough):
        n, sizes = self.dimensions, [b - a for a, b in ranges]
        many = ((14 if rough else 30) if n == 2 else 6 if rough else 9) if self.function.fast else 5
        spots = [()]
        for a, b in ranges:
            spots = [s + (a + (b - a) * (k + 0.5) / many,) for s in spots for k in range(many)]
        for _ in range(30 if self.function.fast else 12):
            if not spots:
                return []
            after = []
            for s, v, columns in zip(spots, self._values(spots), self._slopes(spots, sizes)):
                step = _solve(columns, v)
                if step is None:
                    if not any(v):
                        after.append(s)
                    continue
                much = max(abs(w) / size for w, size in zip(step, sizes)) * many / 2
                s = tuple(p - w / max(much, 1) for p, w in zip(s, step))
                if all(a - size * 1e-9 <= p <= b + size * 1e-9 for p, (a, b), size in zip(s, ranges, sizes)):
                    after.append(s)
            spots = after
        found = []
        slopes = self._slopes(spots, sizes)
        for s, v, columns in zip(spots, self._values(spots), slopes):
            size = max(abs(w) * r for c, r in zip(columns, sizes) for w in c) or 1.0
            if not all(abs(w) < 1e-7 * size for w in v) or \
                    any(all(abs(p - q) < 1e-5 * r for p, q, r in zip(s, o.place, sizes)) for o in found):
                continue
            place = tuple(0.0 if abs(p) < 1e-9 * r else p for p, r in zip(s, sizes))
            found.append(KeyPoint(_kind(columns), place, False))
            if len(found) >= 400:
                break
        return sorted(found, key=lambda p: p.place)


def _solve(columns, v):
    """x with the matrix of these columns times x = v, or None. By Cramer's rule."""
    whole = _det(columns)
    if not abs(whole) > 0 or not isfinite(whole):
        return None
    return [_det([v if k == d else c for k, c in enumerate(columns)]) / whole for d in range(len(v))]


def _det(m):
    if len(m) == 2:
        return m[0][0] * m[1][1] - m[0][1] * m[1][0]
    (a, b, c), (d, e, f), (g, h, i) = m
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _kind(columns):
    """What happens near a resting point, from the eigenvalues of the derivatives there."""
    n = len(columns)
    trace = sum(columns[k][k] for k in range(n))
    if n == 2:
        coefficients = [-trace, _det(columns)]
    else:
        minors = sum(columns[i][i] * columns[j][j] - columns[i][j] * columns[j][i] for i, j in ((0, 1), (0, 2), (1, 2)))
        coefficients = [-trace, minors, -_det(columns)]
    size = max(abs(w) for c in columns for w in c) or 1.0
    roots = [size * complex(0.4, 0.9) ** k for k in range(n)]
    for _ in range(200):                      # Weierstrass: all roots of the polynomial at once
        for k, z in enumerate(roots):
            top, below = 1, 1
            for c in coefficients:
                top = top * z + c
            for j, w in enumerate(roots):
                if j != k:
                    below *= z - w
            if below:
                roots[k] = z - top / below
    parts = [z.real / size for z in roots]
    turns = any(abs(z.imag) > 1e-4 * size for z in roots)
    if min(parts) > 1e-5:
        return "unstable spiral" if turns else "unstable node"
    if max(parts) < -1e-5:
        return "stable spiral" if turns else "stable node"
    if min(parts) < -1e-5 and max(parts) > 1e-5:
        return "saddle"
    return "center" if turns and n == 2 else "undecided"


# ---------------------------------------------------------------------------
# Flow lines
# ---------------------------------------------------------------------------

class _FlowLayer(Layer):
    """Lines along a vector field that fill the plot evenly, with arrows on them."""

    kind, graph = "flow", False

    def __init__(self, f, ranges, dimensions, sliders, changed, style):
        self._defaults = dict(_CURVE, density=_FIELD["density"] if dimensions == 2 else 6, head=8, width=1.5)
        super().__init__(changed, style)
        self.f, self.ranges, self.dimensions = f, ranges, dimensions
        self.function = _Function(f, dimensions, dimensions, sliders)
        self.function.names = _names(f)
        self.function.try_at(*[0.5 if r is None else sum(_ends(r)) / 2 for r in ranges])
        self._evened = None                   # the field with all lengths 1, as it looks in some view

    def some_points(self, ranges, axes):
        return [[] if r is None else list(axes.sight(d, *_ends(r))) for d, r in enumerate(self.ranges)]

    def _along(self, scale):
        """The field in the units of the screen, with a length of 1 everywhere."""
        if self._evened is None or self._evened[0] != scale:
            f, names = self.f, self.function.names

            def even(*x):
                way = _parts(f(*x))
                size = sum((v * s) ** 2 for v, s in zip(way, scale)) ** 0.5
                return [v / size for v in way]
            even._names = names
            made = _Function(even, self.dimensions, self.dimensions, self.function.sliders)
            self._evened = scale, made
        return self._evened[1]

    def points(self, view, out):
        axes, flat, n = view.get("axes", ORDINARY), self.dimensions == 2, self.dimensions
        size = view["size"] if flat else [800] * 3
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [w / (b - a) for w, (a, b) in zip(size, view["ranges"])]
        frame = {"center": center, "scale": scale}
        ranges = [axes.numbers(d, *r) for d, r in enumerate(view["ranges"])]
        for d, given in enumerate(self.ranges):
            if given is not None:
                low, high = _ends(given)
                ranges[d] = max(low, ranges[d][0]), min(high, ranges[d][1])
        if not all(a < b and isfinite(b - a) for a, b in ranges):
            return dict(frame, points=out.add(b""))
        # In the numbers of the axes the lines are found, so there an even scale is used.
        steps = [w / (b - a) for w, (a, b) in zip(size, ranges)]
        f = self._along(steps)
        apart = max(6.0, size[0] / self._style["density"])
        density = max(2, round(size[0] / apart))
        if view["rough"] or not f.fast:
            density = max(2, density // 2)
            apart *= 2
        taken, lines, cell = {}, [], apart * 0.5

        def spot(p):
            return tuple(floor((v - r[0]) * s / cell) for v, r, s in zip(p, ranges, steps))
        counts = [max(2, int(w / apart + 1e-6)) for w in size]
        seeds = [()]
        for (a, b), many in zip(ranges, counts):
            seeds = [s + (a + (b - a) * (k + 0.5) / many,) for s in seeds for k in range(many)]
        # Those in the middle first, because their lines are the longest.
        middle = [sum(r) / 2 for r in ranges]
        seeds.sort(key=lambda p: sum(((v - m) * s) ** 2 for v, m, s in zip(p, middle, steps)))
        long = 1.2 * max(size) if flat else 1.0 * max(size)
        for seed in seeds[:4000]:
            if any(tuple(c + m for c, m in zip(spot(seed), move)) in taken for move in _AROUND[n]):
                continue
            found = f.drawer.solve(False, list(seed), 0.0, -long, long, 1e-5, 2000 if f.fast else 100, f.slider_values())
            steps_, low, high, _ = found
            if not low < high:
                continue
            many = max(8, int((high - low) / 4))
            times = [low + (high - low) * k / many for k in range(many + 1)]
            places = _listed_all(f.drawer.states(steps_, n, low, high, list(range(n)), array("d", times).tobytes()))
            places = [tuple(places[n * k:n * k + n]) for k in range(many + 1)]
            start = min(range(many + 1), key=lambda k: abs(times[k]))
            line = self._free(places, start, spot, taken, len(lines), ranges)
            if len(line) * 4 < apart * 0.8:
                continue
            for p in line:
                taken[spot(p)] = len(lines)
            lines.append(line)
        numbers = array("f")
        for line in lines:
            shown = list(zip(*[axes.places(d, [p[d] for p in line]) for d in range(n)]))
            shown = [[(v - c) * s for v, c, s in zip(p, center, scale)] for p in shown]
            for p in shown:
                numbers.extend(p)
            numbers.extend([_NONE] * n)
            self._arrow(shown, numbers)
        return dict(frame, points=out.add(_small_floats(numbers)))

    @staticmethod
    def _free(places, start, spot, taken, me, ranges):
        """The part of a line around its start that stays away from the others and from itself."""
        def run(numbers):
            kept, mine, last = [], {}, None
            for k in numbers:
                p = places[k]
                if not all(a <= v <= b for v, (a, b) in zip(p, ranges)):
                    break
                here = spot(p)
                if here in taken or (here != last and abs(mine.get(here, k) - k) > 6):
                    break
                mine.setdefault(here, k)
                last = here
                kept.append(p)
            return kept
        back, on = run(range(start, -1, -1)), run(range(start + 1, len(places)))
        return back[::-1] + on

    def _arrow(self, line, numbers):
        """Two short strokes in the middle of the line, that point along it."""
        head = self._style["head"]
        if not head or len(line) < 4:
            return
        k = len(line) // 2
        p, q = line[k - 1], line[k + 1]
        way = [b - a for a, b in zip(p, q)]
        size = sum(v * v for v in way) ** 0.5
        if not size > 0:
            return
        way, tip = [v / size for v in way], line[k]
        if len(way) == 2:
            side = [-way[1], way[0]]
        else:                                  # any direction across it
            a = [0.0, 0.0, 1.0] if abs(way[2]) < 0.9 else [1.0, 0.0, 0.0]
            side = [way[1] * a[2] - way[2] * a[1], way[2] * a[0] - way[0] * a[2], way[0] * a[1] - way[1] * a[0]]
            much = sum(v * v for v in side) ** 0.5
            side = [v / much for v in side]
        for sign in (1, None, -1):
            here = tip if sign is None else [t - w * head + sign * s * head * 0.5 for t, w, s in zip(tip, way, side)]
            numbers.extend(here)
        numbers.extend([_NONE] * len(way))


_AROUND = {2: [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)],
           3: [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]}


# ---------------------------------------------------------------------------
# A slice through an attractor
# ---------------------------------------------------------------------------

class _SectionLayer(_PointsLayer):
    """Where a path in space goes through a plane, in one direction."""

    def __init__(self, f, start, which, at, times, up, dimensions, sliders, changed, style):
        super().__init__([[0.0]] * dimensions, changed, dict({"size": 3}, **style))
        self.f, self.start, self.which, self.at, self.times, self.up = f, start, which, at, times, up
        self.function = _Function(f, 3, 3, sliders)
        self.function.names = _names(f)
        self.function.try_at(*map(_real, start))
        self._known, self.uneven = None, True
        self._find()

    def _find(self):
        now = tuple(s.value for s in self.function.sliders.values()), tuple(map(_real, self.start)), \
            _real(self.at), _ends(self.times)
        if self._known == now:
            return
        self._known, f, d = now, self.function, self.which
        (a, b), height, start = now[3], now[2], list(now[1])
        steps, low, high, self.tired = f.drawer.solve(False, start, 0.0, 0.0, b, _ACCURACY,
                                                      2000000 if f.fast else 3000, f.slider_values())
        low, places = max(a, low), []
        if low < high:
            many = min(400000, max(1000, 3 * (len(steps) // (8 * 17))))
            times = [low + (high - low) * k / many for k in range(many + 1)]

            def heights(t):
                return _listed_all(f.drawer.states(steps, 3, low, high, [d], array("d", t).tobytes()))
            v = heights(times)
            pairs = [(p, q) for p, q, u, w in zip(times, times[1:], v, v[1:])
                     if (u < height <= w if self.up else u > height >= w)][:20000]
            for _ in range(40):                    # halve each until the time is exact
                if not pairs:
                    break
                middles = [(p + q) / 2 for p, q in pairs]
                pairs = [(m, q) if (h < height) == self.up else (p, m)
                         for (p, q), m, h in zip(pairs, middles, heights(middles))]
            found = _listed_all(f.drawer.states(steps, 3, low, high, [0, 1, 2],
                                                array("d", [p for p, _ in pairs]).tobytes())) if pairs else []
            places = [found[k:k + 3] for k in range(0, len(found), 3)]
        shown = [k for k in range(3) if self.dimensions == 3 or k != d]
        self.numbers = [[p[k] if k != d else height for p in places] for k in shown]

    def _usual_text(self):
        self._find()
        n, name = len(self.numbers[0]), self.function.names[self.which]
        return f"slice at {name} = {_real(self.at):.4g}: {n} point{'' if n == 1 else 's'}"

    def _deep_functions(self):
        return None

    def points(self, view, out):
        self._find()
        frame = dict(super().points(view, out), label=self.text())
        if self.tired:
            frame["note"] = "this takes too many steps to solve, so it stops early"
        return frame

    def some_points(self, ranges, axes):
        self._find()
        return super().some_points(ranges, axes)


# ---------------------------------------------------------------------------
# Bifurcation diagrams
# ---------------------------------------------------------------------------

class _BifurcationLayer(Layer):
    """Where x ends up for each r, when x becomes f(r, x) again and again."""

    kind, graph, uneven = "bifurcation", False, True
    _defaults = {"color": None, "opacity": 1, "detail": 1, "label": None, "visible": True}

    def __init__(self, f, r, start, skip, sliders, changed, style):
        super().__init__(changed, style)
        self.dimensions, self.f, self.r, self.start, self.skip = 2, f, r, start, skip
        self.function = _Function(f, 2, 1, sliders)
        self.function.try_at(sum(_ends(r)) / 2, _real(start))

    def _run(self, rs, skip, keep):
        """The values of x after the first `skip` steps, a list for each step."""
        f, x = self.function, array("d", [_real(self.start)]) * len(rs)
        both, found = array("d", [0.0]) * (2 * len(rs)), []
        both[0::2] = array("d", rs)
        for k in range(skip + keep):
            both[1::2] = x
            x = _listed_all(f.drawer.values(both.tobytes(), 2, f.slider_values()))
            if k >= skip:
                found.append(x)
        return found

    def points(self, view, out):
        axes = view.get("axes", ORDINARY)
        (x0, x1), (y0, y1) = view["ranges"]
        size = view["size"]
        frame = {"center": [(x0 + x1) / 2, (y0 + y1) / 2], "scale": [size[0] / (x1 - x0), size[1] / (y1 - y0)], "pictures": []}
        a, b = (axes.shown(0, v) for v in _ends(self.r))
        a, b = max(a, x0), min(b, x1)
        if not a < b:
            return frame
        better = self._style["detail"] * (0.4 if view["rough"] else 1.0) * (1.0 if self.function.fast else 0.2)
        columns = max(2, int(size[0] * (b - a) / (x1 - x0) * better))
        rows = max(2, int(size[1] * better))
        places = [a + (b - a) * (k + 0.5) / columns for k in range(columns)]
        rs = places if not axes.axes[0] else [axes.number(0, v) for v in places]
        keep = max(50, int((160 if view["rough"] else 500) * (1.0 if self.function.fast else 0.2)))
        counts, scale = array("f", [0.0]) * (columns * rows), rows / (y1 - y0)
        for x in self._run(rs, self.skip if self.function.fast else min(self.skip, 100), keep):
            for k, v in enumerate(axes.places(1, x)):
                if y0 <= v < y1:
                    counts[int((v - y0) * scale) * columns + k] += 1
        # A place that x comes back to often is darker.
        full = keep / rows * 4
        shade = array("f", [min(1.0, (c / full) ** 0.5 + 0.25) if c else 0.0 for c in counts])
        return dict(frame, pictures=[{"box": [[a, b], [y0, y1]], "counts": [columns, rows], "values": out.add(shade.tobytes())}])

    def some_points(self, ranges, axes):
        a, b = _ends(self.r)
        rs = [a + (b - a) * k / 200 for k in range(201)]
        values = [v for x in self._run(rs, min(self.skip, 200), 60) for v in x if abs(v) < 1e6]
        return [list(axes.sight(0, a, b)), [v for v in axes.places(1, values) if v == v]]
