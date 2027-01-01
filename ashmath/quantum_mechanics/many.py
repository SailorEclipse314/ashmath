"""Waves of many coordinates that don't separate, with plain floats: integrals on grids or at even points, and motion through any potential."""

from array import array
from functools import lru_cache
from itertools import product

from ..calculus.quadrature import gauss_rule
from ..calculus.vector_calculus import partial
from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _infinite, _rounded
from ..parallel_computing.arrays import _steps_of
from ..parallel_computing.float_mode import use_floats
from ..parallel_computing.plain import apply_steps
from .grids import _plain, bessels

try:
    from .. import _native
except ImportError:            # not built
    _native = None

__all__ = []

PI = floats.pi
BLOCK = 1 << (18 if _native else 13)                                                # points worked out together
_COUNTS = (6, 8, 10, 12, 14, 17, 20, 24, 28, 34, 40, 48, 58, 70, 84, 100, 120, 145, 175, 210, 250, 300)
_SHIFTS = 16


# ----- long lists of floats, as bytes -----

def _bytes(numbers):
    return array("d", numbers).tobytes()


def _list(data):
    return array("d", data)


def _apply(steps, inputs):
    steps, ends = steps
    return _native.array_apply(steps, ends[0], inputs) if _native else apply_steps(steps, ends[0], inputs)


def _sum_of(data):
    return _native.array_sum(data) if _native else floats.fsum(array("d", data))


def along(data, before, n, after, matrix):
    """A matrix (bytes of its rows, each with n floats) times the middle side of a table with the sides before, n and after."""
    if _native:
        return _native.array_along(data, before, n, after, matrix)
    x, rows, out = array("d", data), array("d", matrix), array("d")
    rows = [rows[k:k + n] for k in range(0, len(rows), n)]
    for b in range(before):
        lines = [x[(b * n + i) * after:(b * n + i + 1) * after] for i in range(n)]
        for row in rows:
            if after == 1:
                out.append(sum([c * v[0] for c, v in zip(row, lines)]))
                continue
            total = [0.0] * after
            for c, line in zip(row, lines):
                if c:
                    total = [t + c * v for t, v in zip(total, line)]
            out.extend(total)
    return out.tobytes()


@lru_cache(maxsize=None)
def _formula(name):
    """Small formulas for whole arrays."""
    f, n = {"times": (lambda x, y: x * y, 2),
            "add": (lambda x, y: x + y, 2),
            "sub": (lambda x, y: x - y, 2),
            "both": (lambda a, b, c, d: a * c + b * d, 4),                          # conj(a + bi)*(c + di)
            "cross": (lambda a, b, c, d: a * d - b * c, 4),
            "size": (lambda a, b: a * a + b * b, 2)}[name]
    return _steps_of(f, n)


def _do(name, *inputs):
    return _apply(_formula(name), list(inputs))


def _outer(columns):
    """The products of all numbers of the lists, the last list running fastest."""
    data, count = _bytes([1.0]), 1
    for column in columns:
        data = along(data, count, 1, 1, _bytes(column))
        count *= len(column)
    return data


class Seen:
    """A function of several numbers at many places. If it can be written as a formula, C++ does it."""

    def __init__(self, f, n):
        self.f, self.n = f, n
        try:
            self.steps = _steps_of(f, n)
        except (ValueError, TypeError):
            self.steps = None
        self.complex = self.steps is not None and any(kind == "c" and extra.imag for kind, _, _, extra in self.steps[0])

    @property
    def fast(self):
        """Is it done in C++?"""
        return bool(_native and self.steps)

    def __call__(self, columns):
        """(real parts, imaginary parts or None) for bytes with each coordinate."""
        if self.steps:
            if not self.complex:
                try:
                    out = _apply(self.steps, columns)
                    if floats.isfinite(_sum_of(out)):
                        return out, None
                except ValueError:                                              # something that needs the C++ core
                    pass
            if _native:
                out = _native.array_apply_complex(self.steps[0], self.steps[1][0], columns)
                if all(floats.isfinite(_sum_of(part)) for part in out):
                    return out
        real, imaginary, f = array("d"), array("d"), self.f
        with use_floats():
            for x in zip(*[_list(c) for c in columns]):
                v = f(*x)
                if not isinstance(v, (float, complex, int)):
                    v = _plain(Num(v))
                real.append(v.real)
                imaginary.append(v.imag)
        if not floats.isfinite(floats.fsum(map(abs, real)) + floats.fsum(map(abs, imaginary))):
            raise ArithmeticError("the function has no finite value at some place")
        return real.tobytes(), imaginary.tobytes() if any(imaginary) else None

    def real(self, columns):
        """The same for a function that must be real."""
        real, imaginary = self(columns)
        if imaginary is not None and max(map(abs, _list(imaginary))) > 1e-12 * max(map(abs, _list(real))):
            raise ValueError("the potential must be real")
        return real


def _slope_of(f, k, n):
    """The partial derivative by coordinate k."""
    exact = Seen(partial(f, k), n) if Seen(f, n).steps else None
    if exact and exact.steps:
        return exact

    def slope(*x):                                                             # with an error of h^8
        h = 0.02 * (1 + abs(x[k]) / 50)
        total = 0.0
        for j, c in ((1, 4 / 5), (2, -1 / 5), (3, 4 / 105), (4, -1 / 280)):
            total = total + c * (f(*x[:k], x[k] + j * h, *x[k + 1:]) - f(*x[:k], x[k] - j * h, *x[k + 1:]))
        return total / h
    return Seen(slope, 0) if n == 0 else _unseen(slope, n)


def _unseen(f, n):
    made = Seen.__new__(Seen)
    made.f, made.n, made.steps, made.complex = f, n, None, False
    return made


# ----- rules for one coordinate -----

@lru_cache(maxsize=256)
def _gauss(n):
    return [(float(x), float(w)) for x, w in zip(*gauss_rule("legendre", n))]


def _panels(places, n):
    """[(point, weight)] with n points between each place and the next one."""
    out = []
    for a, b in zip(places, places[1:]):
        out += [((a + b) / 2 + (b - a) / 2 * x, (b - a) / 2 * w) for x, w in _gauss(n)]
    return out


def _slopes_between(points, n):
    """The matrix that takes values at points to slopes, by a polynomial through each n of them."""
    count, out = len(points), array("d")
    for i, x in enumerate(points):
        first = i // n * n
        piece = points[first:first + n]
        scale = 4 / (piece[-1] - piece[0])
        weights = []
        for a in piece:
            w = 1.0
            for b in piece:
                if a != b:
                    w /= (a - b) * scale
            weights.append(w)
        row = [0.0] * count
        for j, a in enumerate(piece):
            if a != x:
                row[first + j] = weights[j] / weights[i - first] / (x - a)
        row[i] = -sum(row)
        out.extend(row)
    return out.tobytes()


class Side:
    """Where one coordinate goes: its ends, the breaks between them, and the weight of its length."""

    def __init__(self, axis):
        self.low = -floats.inf if _infinite(axis.low) else float(axis.low)
        self.high = floats.inf if _infinite(axis.high) else float(axis.high)
        self.breaks = [float(b) for b in axis.breaks]
        self.weight = axis.weight
        self.finite = floats.isfinite(self.low) and floats.isfinite(self.high)
        if self.finite:
            self.center, self.scale = (self.low + self.high) / 2, (self.high - self.low) / 4
        else:
            self.center = float(axis.center) if axis.center is not None else 0.0
            self.scale = float(axis.scale) if axis.scale else 1.0
        self.reach = (self.low, self.high)                                      # where the function isn't tiny

    def rule(self, n, low=None, high=None):
        """About n points in each piece, and only between low and high if they are given."""
        a, b = self.reach
        cut = low is not None and low > a or high is not None and high < b
        a, b = a if low is None else max(a, low), b if high is None else min(b, high)
        if not a < b:
            return []
        if not self.finite and not self.breaks and not cut and not floats.isfinite(self.low) and not floats.isfinite(self.high):
            h = (b - a) / n
            out = [(a + h * (k + 0.5), h) for k in range(n)]                     # the best one for bells
        else:
            out = _panels([a] + [c for c in self.breaks if a < c < b] + [b], n)
        return self.weighed(out)

    def weighed(self, rule):
        return rule if self.weight is None else [(x, w * float(self.weight(Num(x)))) for x, w in rule]


# ----- functions that are given -----

class Cloud:
    """A function of several coordinates that doesn't separate. Integrals use a grid if it can be fine enough, and else points that fill the space evenly.

    points says how many at most."""

    def __init__(self, f, axes, points=None):
        self.f, self.sides, self.dimension = f, [Side(a) for a in axes], len(axes)
        self.seen, self.slopes, self.size = Seen(f, self.dimension), {}, 1.0
        if points is None:
            points = 1 << 26 if self.seen.fast else 1 << 20 if _native else 1 << 17
        self.most, self.counts, self.digits, self.cast, self.kept = points, None, 0, None, None
        self._look()
        total = self._plan()
        if total is None:
            self.cast = self._scatter(min(points, 1 << 21 if self.seen.fast else 1 << 17 if _native else 1 << 14))
            total = sum(self.cast[2]) / _SHIFTS
        if not total > 0:
            raise ValueError("the function is 0")
        self.size = 1 / floats.sqrt(total)

    # ----- where it is -----

    def _spots(self, count, shift):
        """(columns, 1/density) of points that fill the space evenly, denser where the function is."""
        d, seed = self.dimension, 1.5
        for _ in range(60):                                                     # the root of x^(d + 1) = x + 1
            seed = (1 + seed) ** (1 / (d + 1))
        columns, factor = [], [1.0] * count
        for k, side in enumerate(self.sides):
            step, start = seed ** -(k + 1) % 1, shift[k]
            u = [(start + step * i) % 1 for i in range(1, count + 1)]
            if side.finite:
                size = side.high - side.low
                columns.append([side.low + size * v for v in u])
                factor = [f * size for f in factor]
            elif floats.isfinite(side.low) or floats.isfinite(side.high):
                end, sign = (side.low, 1) if floats.isfinite(side.low) else (side.high, -1)
                size = 1.2 * max(abs(side.center - end), side.scale)
                z = [-floats.log(1 - v) for v in u]
                columns.append([end + sign * size * v for v in z])
                factor = [f * size * floats.exp(v) for f, v in zip(factor, z)]
            else:
                size = 0.65                                                     # the logistic bell, a bit wider than the function
                z = [size * floats.log(v / (1 - v)) if 0 < v < 1 else 0.0 for v in u]
                columns.append(z)
                factor = [f * size * (2 + floats.exp(v / size) + floats.exp(-v / size)) for f, v in zip(factor, z)]
        free = [k for k, s in enumerate(self.sides) if floats.isinf(s.low) and floats.isinf(s.high)]
        z = [columns[k] for k in free]
        for i, k in enumerate(free):
            row, middle = self.root[i], self.sides[k].center
            total = [middle] * count
            for c, column in zip(row[:i + 1], z):
                if c:
                    total = [t + c * v for t, v in zip(total, column)]
            columns[k] = total
            factor = [f * row[i] for f in factor]
        return [_bytes(c) for c in columns], _bytes(factor)

    def _weights(self, columns, factor):
        for side, column in zip(self.sides, columns):
            if side.weight is not None:
                factor = _do("times", factor, Seen(side.weight, 1).real([column]))
        return factor

    def _look(self):
        """Finds the center and the spread, also those along slanted directions."""
        free = [k for k, s in enumerate(self.sides) if floats.isinf(s.low) and floats.isinf(s.high)]
        self.root = [[self.sides[k].scale if i == j else 0.0 for j in range(len(free))] for i, k in enumerate(free)]
        count = 8192 if self.seen.fast else 3000
        for step in range(6):
            columns, factor = self._spots(count, [(0.5 + 0.37 * step * (k + 1)) % 1 for k in range(self.dimension)])
            values = self.seen(columns)
            density = _list(_do("times", _do("size", values[0], values[1] or values[0]) if values[1] else _do("times", values[0], values[0]),
                                self._weights(columns, factor)))
            total = sum(density)
            if not total > 0:
                raise ValueError("this function is 0 everywhere that was tried. Give at= and width=, or the interval")
            lists = [_list(c) for c in columns]
            means = [sum([a * b for a, b in zip(density, c)]) / total for c in lists]
            spread = [[sum([p * (x - means[i]) * (y - means[j]) for p, x, y in zip(density, lists[i], lists[j])]) / total for j in range(i + 1)]
                      for i in range(self.dimension)]
            few = total * total / sum([p * p for p in density])                  # how many points really count
            for k, side in enumerate(self.sides):
                if not side.finite:
                    side.center, side.scale = means[k], max(floats.sqrt(max(spread[k][k], 0.0)), side.scale / 20)
            self.root = _root([[spread[i][j] if j <= i else spread[j][i] for j in free] for i in free],
                              [self.sides[k].scale for k in free])
            if few > 0.15 * count and step:
                break
        if few < 5:
            raise ArithmeticError("the function is in too small a part of the space to find it. Give at= and width=")
        self.typical = [[c[k] for c in lists] for k in _heaviest(density, 6)]

    # ----- a grid -----

    def _plan(self):
        """The total of the density on a grid, or None if that needs too many points."""
        lines = []                                                              # for each side: [the density on lines along it]
        for k in range(self.dimension):
            lines.append([(lambda t, k=k, p=p: self._density(t, k, p)) for p in self.typical])
        for k, side in enumerate(self.sides):
            if not side.finite:
                self._stretch(k, side, lines[k])
        for digits in range(10, 3, -1):
            counts, total = [], 1
            for k, side in enumerate(self.sides):
                counts.append(self._needed(side, lines[k], digits))
                total *= len(side.rule(counts[-1]))
                if total > self.most:
                    break
            else:
                self.counts, self.digits = counts, digits
                return self._integral(None, None, None, None)[0].real
        return None

    def _density(self, t, k, spot):
        columns = [_bytes(t) if i == k else _bytes([spot[i]] * len(t)) for i in range(self.dimension)]
        re, im = self.seen(columns)
        return _list(_do("size", re, im) if im else _do("times", re, re))

    def _stretch(self, k, side, lines):
        """How far out the function is above 1e-13 of its top, also where the lines don't go."""
        t = [side.center + side.scale * (j / 5) for j in range(-300, 301)]
        t = [x for x in t if side.low < x < side.high]
        low = high = side.center
        for line in lines:
            values = line(t)
            top, total = max(values), sum(values)
            if not top:
                continue
            middle = sum([x * v for x, v in zip(t, values)]) / total
            width = floats.sqrt(sum([(x - middle) ** 2 * v for x, v in zip(t, values)]) / total) + side.scale * 1e-3
            there = [x for x, v in zip(t, values) if v > 1e-12 * top]
            grow = max(1.0, side.scale / width)
            low = min(low, there[0], side.center + (there[0] - middle) * grow)
            high = max(high, there[-1], side.center + (there[-1] - middle) * grow)
        room = 0.2 * side.scale
        side.reach = (max(side.low, low - room), min(side.high, high + room))

    def _needed(self, side, lines, digits):
        old, before = None, _COUNTS[0]
        for n in _COUNTS:
            rule = side.rule(n)
            points, weights = [x for x, _ in rule], [w for _, w in rule]
            new = [sum([w * v for w, v in zip(weights, line(points))]) for line in lines]
            if old and all(abs(a - b) <= 10.0 ** -digits * abs(b) for a, b in zip(old, new)):
                return before
            old, before = new, n
        return before

    # ----- even points -----

    def _scatter(self, count):
        """[(columns, weights)], and the size of the density, for each of several grids that are moved by chance."""
        from ..stochastic_processes.chances import _randomness
        rng, each, sums = _randomness(1), [], []
        for _ in range(_SHIFTS):
            columns, factor = self._spots(count // _SHIFTS, [rng.random() for _ in self.sides])
            factor = self._weights(columns, factor)
            factor = _do("times", factor, _bytes([_SHIFTS / count] * (count // _SHIFTS)))
            re, im = self.seen(columns)
            each.append((columns, factor, (re, im)))
            sums.append(_sum_of(_do("times", factor, _do("size", re, im) if im else _do("times", re, re))))
        return each, count, sums

    # ----- values -----

    def _seen(self, k):
        """The function, or its slope along coordinate k."""
        if k is None:
            return self.seen
        if k not in self.slopes:
            self.slopes[k] = _slope_of(self.f, k, self.dimension)
        return self.slopes[k]

    def at(self, x, k=None):
        if any(not s.low <= float(c) <= s.high for s, c in zip(self.sides, x)):
            return Num(0)
        if k is None:
            return Num(self.size) * Num(self.f(*x))
        re, im = self._seen(k)([_bytes([float(c)]) for c in x])
        return Num(self.size) * Num(_list(re)[0], _list(im)[0] if im else 0.0)

    def rule(self, k, low, high):
        return self.sides[k].rule(self.counts[k], low, high)

    def over(self, rules, k=None):
        """A function of (start, stop, columns) that gives the values in this part of a grid."""
        if not self.seen.fast and self.counts and rules == [s.rule(n) for s, n in zip(self.sides, self.counts)]:
            re, im = self._kept(rules, k)
            return lambda start, stop, columns: (re[8 * start:8 * stop], im[8 * start:8 * stop] if im else None)
        seen, sides = self._seen(k), self.sides
        inside = all(s.low <= r[0][0] and r[-1][0] <= s.high for s, r in zip(sides, rules))

        def values(start, stop, columns):
            re, im = seen(columns)
            if not inside:
                keep = _bytes([1.0] * (stop - start))
                for s, c in zip(sides, columns):
                    keep = _do("times", keep, _bytes([1.0 if s.low <= x <= s.high else 0.0 for x in _list(c)]))
                re, im = _do("times", re, keep), _do("times", im, keep) if im else None
            return re, im
        return values

    def _kept(self, rules, k):
        """The values on the whole grid, which are found once, and the slopes that follow from them."""
        if self.kept is None:
            self.kept = _everywhere(self.seen, [[x for x, _ in r] for r in rules])
        if k is None:
            return self.kept
        side, n = self.sides[k], len(rules[k])
        before = after = 1
        for i, rule in enumerate(rules):
            if i != k:
                before, after = (before * len(rule), after) if i < k else (before, after * len(rule))
        points = [x for x, _ in rules[k]]
        step = points[1] - points[0]
        if abs(points[-1] - points[0] - (n - 1) * step) < 1e-9 * step:            # the same steps everywhere
            rows = Waves(points[0], n * step, n).rows(points, True)[0]
        else:
            rows = _slopes_between(points, self.counts[k])
        return tuple(along(part, before, n, after, rows) if part else None for part in self.kept)

    def _integral(self, k, other, j, operator, parts=None):
        return grid_integral(self, k, other or self, j, operator, [self.rule(i, *(parts[i] if parts else (None, None))) for i in range(self.dimension)])


def cast_integral(c, a, k, b, j, operator, parts):
    """(the integral, its size, the error) at the even points of c, which is a or b."""
    totals, sizes = [], []
    for columns, factor, known in c.cast[0]:
        left = known if a is c and k is None else a._seen(k)(columns)
        right = left if a is b and j == k else known if b is c and j is None else b._seen(j)(columns)
        total, size = _paired(left, right, operator and operator(columns), _only(columns, factor, parts, a, b))
        totals.append(total)
        sizes.append(size)
    if a is b:                                                                  # the errors of both integrals partly cancel
        whole = sum(c.cast[2])
        value, scale = sum(totals) / whole, _SHIFTS / whole
        error = [t - value * s for t, s in zip(totals, c.cast[2])]
    else:
        scale = a.size * b.size
        value = sum(totals) / _SHIFTS * scale
        error = [t - sum(totals) / _SHIFTS for t in totals]
    spread = floats.sqrt(sum(abs(e) ** 2 for e in error) / (_SHIFTS * (_SHIFTS - 1))) * scale
    return value, sum(sizes) / _SHIFTS * scale, 2.5 * spread


def _only(columns, factor, parts, *clouds):
    """The weights, 0 outside of a box."""
    for k, column in enumerate(columns):
        low = max([c.sides[k].low for c in clouds] + [parts[k][0] if parts and parts[k][0] is not None else -floats.inf])
        high = min([c.sides[k].high for c in clouds] + [parts[k][1] if parts and parts[k][1] is not None else floats.inf])
        if floats.isfinite(low) or floats.isfinite(high):
            factor = _do("times", factor, _bytes([1.0 if low <= x <= high else 0.0 for x in _list(column)]))
    return factor


def _paired(a, b, g, weights):
    """(the sum of weights*conj(a)*b*g, the sum of its sizes)"""
    (p, q), (r, s) = a, b
    if q is None and s is None:
        re, im = _do("times", p, r), None
    else:
        zero = bytes(len(p))
        re, im = _do("both", p, q or zero, r, s or zero), _do("cross", p, q or zero, r, s or zero)
    if g:
        c, d = g
        if d is None:
            re, im = _do("times", re, c), _do("times", im, c) if im else None
        else:
            zero = im or bytes(len(re))
            re, im = _do("sub", _do("times", re, c), _do("times", zero, d)), _do("add", _do("times", re, d), _do("times", zero, c))
    re = _do("times", re, weights)
    im = _do("times", im, weights) if im else None
    size = _sum_of(_do("times", re, _signs(re)))
    return complex(_sum_of(re), _sum_of(im) if im else 0.0), size


def _signs(data):
    steps = _sign_steps()
    return _apply(steps, [data])


@lru_cache(maxsize=None)
def _sign_steps():
    from ..core.functions import sign
    return _steps_of(sign, 1)


def grid_integral(a, k, b, j, operator, rules):
    """(the integral of conj(a)*b*operator, its size) on a grid. k and j ask for slopes. Both must have a size already, or be the same."""
    if any(not r for r in rules):
        return 0j, 0.0
    lengths = [len(r) for r in rules]
    first, inner = len(rules), 1
    while first and inner * lengths[first - 1] <= max(BLOCK, lengths[-1]):
        first -= 1
        inner *= lengths[first]
    ones = [[1.0] * n for n in lengths]
    points = [[x for x, _ in r] for r in rules]
    weights = _outer([[w for _, w in r] for r in rules[first:]])
    columns = [_outer([points[i] if i == m else ones[i] for i in range(first, len(rules))]) for m in range(first, len(rules))]
    left = a.over(rules, k)
    right = left if a is b and k == j else b.over(rules, j)
    total, size, start = 0j, 0.0, 0
    for spot in product(*rules[:first]):
        here = [array("d", [x]).tobytes() * inner for x, _ in spot] + columns
        u = left(start, start + inner, here)
        v = u if right is left else right(start, start + inner, here)
        t, s = _paired(u, v, operator and operator(here), weights)
        factor = 1.0
        for _, w in spot:
            factor *= w
        total, size, start = total + factor * t, size + abs(factor) * s, start + inner
    return total * a.size * b.size, size * a.size * b.size


def _heaviest(density, count):
    """Places that stand for the whole: where the sum of the density passes some fractions."""
    total, wanted, out, now = sum(density), [(k + 0.5) / count for k in range(count)], [], 0.0
    for i, p in enumerate(density):
        now += p
        while wanted and now >= wanted[0] * total:
            out.append(i)
            wanted.pop(0)
    return sorted(set(out))


def _root(A, scales):
    """The lower triangular L with L*L^T = A, kept away from 0."""
    n, L = len(A), []
    for i in range(n):
        row = []
        for j in range(i):
            row.append((A[i][j] - sum(row[m] * L[j][m] for m in range(j))) / L[j][j])
        row.append(floats.sqrt(max(A[i][i] - sum(c * c for c in row), 1e-4 * scales[i] ** 2)))
        L.append(row + [0.0] * (n - i - 1))
    return L


# ----- waves on a grid -----

class Waves:
    """How a wave is made of its numbers on one side of a grid: of plane waves between two ends."""

    def __init__(self, low, length, n):
        self.low, self.length, self.n = low, length, n
        self.high, self.step = low + length, length / n

    def places(self):
        return [self.low + self.step * k for k in range(self.n)]

    def rows(self, points, slope=False):
        """(the matrix from the numbers to the values there or to the slopes, None)"""
        n, out, top = self.n, array("d"), (self.n - 1) // 2
        for x in points:
            if not self.low <= x <= self.high:
                out.extend([0.0] * n)
                continue
            for k in range(n):
                a = PI * ((x - self.low) / self.length - k / n)                 # half of the angle
                a -= PI * round(a / PI)
                s, m = floats.sin(a), 2 * top + 1
                if not slope:
                    value = m if abs(a) < 1e-9 else floats.sin(m * a) / s
                    out.append((value + (floats.cos(n * a) if n % 2 == 0 else 0.0)) / n)
                    continue
                value = 0.0 if abs(a) < 1e-5 else (m * floats.cos(m * a) * s - floats.sin(m * a) * floats.cos(a)) / (s * s)
                if abs(a) < 1e-5:
                    value = -m * (m * m - 1) * a / 3
                out.append((value - (n * floats.sin(n * a) if n % 2 == 0 else 0.0)) / n * PI / self.length)
        return out.tobytes(), None


class Turns:
    """The same for momenta: each number on the grid of places is one plane wave, exp(-i*p*x/hbar)."""

    def __init__(self, waves, hbar):
        self.waves, self.hbar, self.n = waves, hbar, waves.n
        self.step = 2 * PI * hbar / waves.length
        self.low, self.length = -self.step * (self.n // 2), self.step * self.n
        self.high = self.low + self.length - self.step * (1 - self.n % 2)

    def places(self):
        return [self.low + self.step * k for k in range(self.n)]

    def rows(self, points, slope=False):
        re, im, size = array("d"), array("d"), self.waves.step / floats.sqrt(2 * PI * self.hbar)
        places = self.waves.places()
        for p in points:
            for x in places:
                a, c = p * x / self.hbar, size if self.low <= p <= self.high + self.step else 0.0
                u, v = c * floats.cos(a), -c * floats.sin(a)
                re.append(v * x / self.hbar if slope else u)
                im.append(-u * x / self.hbar if slope else v)
        return re.tobytes(), im.tobytes()


class Lattice:
    """A wave function from numbers on a grid."""

    def __init__(self, re, im, kernels, digits=8):
        self.re, self.im, self.kernels, self.digits = re, im, kernels, digits
        self.dimension, self.size, self.cast = len(kernels), 1.0, None

    def grid(self, points, k=None):
        """(real parts, imaginary parts) at all places of another grid."""
        re, im, before, after = self.re, self.im, 1, 1
        for kernel in self.kernels:
            after *= kernel.n
        for i, (kernel, p) in enumerate(zip(self.kernels, points)):
            after //= kernel.n
            a, b = kernel.rows(p, i == k)
            x, y = along(re, before, kernel.n, after, a), along(im, before, kernel.n, after, a)
            if b:
                x, y = (_do("sub", x, along(im, before, kernel.n, after, b)), _do("add", y, along(re, before, kernel.n, after, b)))
            re, im, before = x, y, before * len(p)
        return re, im

    def at(self, x, k=None):
        if any(not s.low <= float(c) <= s.high for s, c in zip(self.kernels, x)):
            return Num(0)
        re, im = self.grid([[float(c)] for c in x], k)
        return Num(_list(re)[0], _list(im)[0])

    def rule(self, k, low, high, finer=1):
        side = self.kernels[k]
        if low is None and high is None or (low is None or low <= side.low) and (high is None or high >= side.high):
            h = side.step / finer
            return [(side.low + h * i, h) for i in range(side.n * finer)]
        a, b = max(low if low is not None else side.low, side.low), min(high if high is not None else side.high, side.high)
        return _panels([a, b], int(3.3 * finer * side.n * (b - a) / side.length) + 14) if a < b else []

    def over(self, rules, k=None):
        re, im = self.grid([[x for x, _ in r] for r in rules], k)
        return lambda start, stop, columns: (re[8 * start:8 * stop], im[8 * start:8 * stop])


def integral(a, k, b, j, operator, parts):
    """The integral of conj(a)*b*operator over a box, as a Num with the digits that are sure."""
    parts = parts or [(None, None)] * a.dimension
    on_grid = [c for c in (a, b) if isinstance(c, Lattice)]
    if on_grid:
        finer = 1 if len(on_grid) == 2 else 2
        rules = []
        for i in range(a.dimension):
            low, high = parts[i]
            for c in (a, b):
                side = c.kernels[i] if isinstance(c, Lattice) else c.sides[i]
                if c is not on_grid[0] and (side.low > on_grid[0].kernels[i].low or side.high < on_grid[0].kernels[i].high) and len(on_grid) == 1:
                    low = side.low if low is None else max(low, side.low)
                    high = side.high if high is None else min(high, side.high)
            rules.append(max(on_grid, key=lambda c: 1 / c.kernels[i].step).rule(i, low, high, finer))
        value, size = grid_integral(a, k, b, j, operator, rules)
        digits = min(c.digits for c in on_grid)
    elif a.cast or b.cast:
        value, size, error = cast_integral(a if a.cast else b, a, k, b, j, operator, parts)
        digits = min(int(floats.log10(size / error)), 10) if 0 < error < size else 10 if not error else 0
        if digits < 1:
            raise ArithmeticError("this function is too hard for even points. Give more of them with points=, or a list of functions if it's a product")
    else:
        fine = a if a is b or a.most <= b.most else b
        rules = []
        for i in range(a.dimension):
            x, y = a.sides[i], b.sides[i]
            low = max([c for c in (parts[i][0], y.low, x.low) if c is not None])
            high = min([c for c in (parts[i][1], y.high, x.high) if c is not None])
            one, two = a.rule(i, low, high), b.rule(i, low, high)
            rules.append(one if a is b or len(one) >= len(two) else two)
        value, size = grid_integral(a, k, b, j, operator, rules)
        digits = min(fine.digits, a.digits, b.digits)
        if k is not None and a.kept or j is not None and b.kept:                 # slopes from values on the grid lose some
            digits = min(digits, 6)
    size = max(size, 1e-30)
    return _rounded(Num(value.real, value.imag), digits, Num(size))


def many_operator(g, n):
    """A function of all coordinates as a function of columns."""
    return None if g is None else Seen(g, n)


# ----- motion -----

def _paths(starts, speeds, V, m, t, d):
    """Where particles go by Newton's laws: (lowest and highest place, largest momentum) for each coordinate."""
    count = len(starts[0])
    x, p = [list(c) for c in starts], [list(c) for c in speeds]
    low, high, top = [min(c) for c in x], [max(c) for c in x], [max(map(abs, c)) for c in p]
    if not t:
        return low, high, top

    def slopes(x):
        steps = [1e-4 * (1 + max(map(abs, c))) for c in x]
        columns = [array("d") for _ in range(d)]
        for k in range(d):
            for sign in (1, -1):
                for i, c in enumerate(x):
                    columns[i].extend([v + sign * steps[k] for v in c] if i == k else c)
        values = _list(V.real([c.tobytes() for c in columns]))
        return [[(a - b) / (2 * steps[k]) for a, b in zip(values[2 * k * count:(2 * k + 1) * count], values[(2 * k + 1) * count:(2 * k + 2) * count])]
                for k in range(d)]
    F = slopes(x)
    bend = 1e-12
    for k in range(d):                                                          # how fast the forces change says how small the steps are
        h = 1e-2 * (1 + high[k] - low[k])
        G = slopes([[v + h for v in c] if i == k else c for i, c in enumerate(x)])
        bend = max(bend, max(abs(a - b) for a, b in zip(G[k], F[k])) / h)
    steps = min(max(int(abs(t) * floats.sqrt(bend / m) * 6) + 1, 40), 3000)
    dt = t / steps
    for _ in range(steps):
        p = [[a - dt / 2 * f for a, f in zip(c, g)] for c, g in zip(p, F)]
        x = [[a + dt / m * b for a, b in zip(c, q)] for c, q in zip(x, p)]
        F = slopes(x)
        p = [[a - dt / 2 * f for a, f in zip(c, g)] for c, g in zip(p, F)]
        for k in range(d):
            low[k], high[k], top[k] = min(low[k], min(x[k])), max(high[k], max(x[k])), max(top[k], max(map(abs, p[k])))
    return low, high, top


def moved(psi, means, V, t, m, h, between):
    """The Lattice of a wave after the time t. means has (place, spread, momentum, its spread) for each coordinate. V takes all coordinates, or is None."""
    from ..stochastic_processes.chances import _randomness
    d, rng = len(means), _randomness(1)
    potential = Seen(V, d) if V is not None else None
    radius, allowed, digits = {1: (6.3, 1e-10, 10), 2: (6.0, 1e-9, 9), 3: (5.6, 1e-8, 8)}.get(d, (5.2, 1e-7, 7))
    count = 120 * d if potential is None or potential.fast else 30 * d
    starts, speeds = [[] for _ in means], [[] for _ in means]
    for _ in range(count):                                                      # on the edge of where the wave is, in all directions
        z = [rng.gauss(0, 1) for _ in range(2 * d)]
        size = radius / floats.sqrt(sum(c * c for c in z))
        for k, (x, dx, p, dp) in enumerate(means):
            starts[k].append(x + size * z[k] * dx)
            speeds[k].append(p + size * z[d + k] * dp)
    for k, (x, dx, p, dp) in enumerate(means):                                   # and the farthest ones
        for side in (-1, 1):
            for i, (a, da, b, db) in enumerate(means):
                starts[i] += [a + (side * radius * da if i == k else 0), a]
                speeds[i] += [b, b + (side * radius * db if i == k else 0)]
    if potential is None:
        ends = [[a + t / m * b for a, b in zip(u, v)] for u, v in zip(starts, speeds)]
        low = [min(min(a), min(b)) for a, b in zip(starts, ends)]
        high = [max(max(a), max(b)) for a, b in zip(starts, ends)]
        top = [max(map(abs, c)) for c in speeds]
    else:
        low, high, top = _paths(starts, speeds, potential, m, t, d)
    low, high = [a - 0.05 * (b - a) for a, b in zip(low, high)], [b + 0.05 * (b - a) for a, b in zip(low, high)]
    top = [1.08 * p for p in top]
    if between is not None:
        low, high = [a for a, _ in between], [b for _, b in between]
    for again in range(8):
        made, edges, fast = _moved_on(psi, low, high, top, potential, t, m, h)
        if max(edges + fast) <= (allowed if between is None else 1e-4):
            made.digits = min(digits, int(-floats.log10(max(edges + fast + [1e-12]))))
            return made
        if between is not None and max(edges) > 1e-4:
            raise ArithmeticError("the wave reaches the end of the grid. Give places farther away with between=")
        for k in range(d):
            if edges[k] > allowed:
                room = 0.12 * (high[k] - low[k])
                low[k], high[k] = low[k] - room, high[k] + room
            if fast[k] > allowed:
                top[k] *= 1.3
    raise ArithmeticError("the wave gets too fast or too far for a grid. Is the potential smooth?")


def _moved_on(psi, low, high, top, potential, t, m, h):
    """(the Lattice, how much is at the ends of each side, how much is at the largest momenta)"""
    kernels = []
    for a, b, p in zip(low, high, top):
        n = max(int(1.05 * (b - a) * p / (PI * h)) + 1, 12)
        if n > 160:
            size = 256
            while size < n:
                size *= 2
            n = size
        kernels.append(Waves(a, b - a, n))
    size = 1
    for kernel in kernels:
        size *= kernel.n
    if size > 1 << 28:
        raise MemoryError(f"this needs a grid of {size:.1e} places, which is more than fits into memory")
    points = [kernel.places() for kernel in kernels]
    re, im = _on(psi, points)
    if potential is None:
        V = bytes(len(re))
    else:
        V = _everywhere(lambda columns: (potential.real(columns), None), points)[0]
    if t:
        re, im = _stepped(re, im, kernels, V, t, m, h)
    made = Lattice(re, im, kernels)
    density = _do("size", re, im)
    edges, fast, before, after = [], [], 1, size
    for kernel in kernels:
        n = kernel.n
        after //= n
        line = _list(along(along(density, 1, before, n * after, _bytes([1.0] * before)), n, after, 1, _bytes([1.0] * after)))
        edges.append(max(line[:2] + line[-2:]) / max(line))
        rows, turns = array("d"), array("d")
        for q in (n // 2, n // 2 - 1, 1 - (n + 1) // 2, 2 - (n + 1) // 2):         # the fastest waves that fit
            rows.extend([floats.cos(2 * PI * q * k / n) / floats.sqrt(n) for k in range(n)])
            turns.extend([-floats.sin(2 * PI * q * k / n) / floats.sqrt(n) for k in range(n)])
        rows, turns = rows.tobytes(), turns.tobytes()
        u = _do("sub", along(re, before, n, after, rows), along(im, before, n, after, turns))
        v = _do("add", along(im, before, n, after, rows), along(re, before, n, after, turns))
        fast.append(_sum_of(_do("size", u, v)) / _sum_of(density) * 4)
        before *= n
    return made, edges, fast


def _on(psi, points):
    """(real parts, imaginary parts) of a wave function on a grid."""
    if psi._factors:
        re, im = _bytes([1.0]), None
        count = 1
        for f, places in zip(psi._factors, points):
            values = [_plain(f(Num(x))) for x in places]
            a, b = _bytes([v.real for v in values]), _bytes([v.imag for v in values])
            zero = im or bytes(len(re))
            re, im = (_do("sub", along(re, count, 1, 1, a), along(zero, count, 1, 1, b)),
                      _do("add", along(re, count, 1, 1, b), along(zero, count, 1, 1, a)))
            count *= len(places)
        return re, im
    cloud = psi._as_cloud()
    if isinstance(cloud, Lattice):
        return cloud.grid(points)
    re, im = _everywhere(cloud.over([[(x, 1.0) for x in p] for p in points]), points, True)
    size = _bytes([cloud.size]) * (len(re) // 8)
    return _do("times", re, size), _do("times", im, size) if im else bytes(len(re))


def _everywhere(f, points, whole=False):
    """A function of columns at all places of a grid."""
    lengths, first, inner = [len(p) for p in points], len(points), 1
    while first and inner * lengths[first - 1] <= max(BLOCK, lengths[-1]):
        first -= 1
        inner *= lengths[first]
    ones = [[1.0] * n for n in lengths]
    columns = [_outer([points[i] if i == m else ones[i] for i in range(first, len(points))]) for m in range(first, len(points))]
    re, im, start = [], [], 0
    for spot in product(*points[:first]):
        here = [array("d", [x]).tobytes() * inner for x in spot] + columns
        a, b = f(start, start + inner, here) if whole else f(here)
        re.append(a)
        im.append(b)
        start += inner
    if any(im):
        im = b"".join(b or bytes(len(a)) for a, b in zip(re, im))
    else:
        im = None
    return b"".join(re), im


def _stepped(re, im, kernels, V, t, m, h):
    """exp(-i*H*t/hbar) of these numbers."""
    motions, fastest = [], 0.0
    for kernel in kernels:
        n = kernel.n
        energy = [(2 * PI * h / kernel.length * (k if 2 * k <= n else k - n)) ** 2 / (2 * m) for k in range(n)]
        fastest += max(energy)
        if n > 160:
            motions.append(energy)
            continue
        line = [sum([e * floats.cos(2 * PI * k * j / n) for k, e in enumerate(energy)]) / n for j in range(n)]
        motions.append([line[abs(i - j)] for i in range(n) for j in range(n)])
    values = _list(V)
    least = min(values)
    cap = least + 2 * fastest
    if max(values) > cap:
        V = _bytes([min(v, cap) for v in values])
    half = (fastest + min(max(values), cap) - least) / 2 * 1.01
    center = least + half
    x = half * abs(t) / h
    numbers = bessels(x, int(x + 12 * (x + 1) ** (1 / 3)) + 25)
    while len(numbers) > 2 and abs(numbers[-1]) < 1e-17:
        numbers.pop()
    if t < 0:                                                                   # back in time: the same for the conjugate wave
        im = _do("sub", bytes(len(im)), im)
    if _native:
        re, im = _native.array_evolve(re, im, [k.n for k in kernels], [_bytes(c) for c in motions], V, numbers, center, half)
    else:
        re, im = _evolved_in_python(re, im, [k.n for k in kernels], motions, V, numbers, center, half)
    a = -center * abs(t) / h
    c, s = floats.cos(a), floats.sin(a)
    count = len(re) // 8
    c, s = _bytes([c]) * count, _bytes([s]) * count
    re, im = _do("sub", _do("times", re, c), _do("times", im, s)), _do("add", _do("times", re, s), _do("times", im, c))
    return re, _do("sub", bytes(len(im)), im) if t < 0 else im


def _evolved_in_python(re, im, lengths, motions, V, numbers, center, half):
    """What array_evolve in cpp/python_waves.cpp does."""
    from .grids import back, transform
    V = [v - center for v in _list(V)]

    def scaled(x):                                                              # (H - center)/half, for a list of complexes
        out, before, after = [v * c for v, c in zip(V, x)], 1, len(x)
        for n, motion in zip(lengths, motions):
            after //= n
            for b in range(before):
                for a in range(after):
                    place = slice(b * n * after + a, (b + 1) * n * after, after)
                    line = x[place]
                    if len(motion) == n:
                        new = back([c * e for c, e in zip(transform(line), motion)])
                    else:
                        new = [sum([e * c for e, c in zip(motion[i * n:(i + 1) * n], line)]) for i in range(n)]
                    out[place] = [p + q for p, q in zip(out[place], new)]
            before *= n
        return [c / half for c in out]
    old = [complex(a, b) for a, b in zip(_list(re), _list(im))]
    now, power = scaled(old), -1j
    total = [numbers[0] * a + 2 * power * numbers[1] * b for a, b in zip(old, now)]
    for c in numbers[2:]:
        old, now = now, [2 * a - b for a, b in zip(scaled(now), old)]
        power *= -1j
        factor = 2 * power * c
        total = [s + factor * a for s, a in zip(total, now)]
    return _bytes([c.real for c in total]), _bytes([c.imag for c in total])


# ----- random places -----

def spots(cloud, axes, count, rng):
    """Random places, each as likely as the density there."""
    if isinstance(cloud, Lattice):
        from bisect import bisect_left
        sums, total = [], 0.0
        for v in _list(_do("size", cloud.re, cloud.im)):
            total += v
            sums.append(total)
        places, out = [k.places() for k in cloud.kernels], []
        for _ in range(count):
            i, spot = min(bisect_left(sums, rng.random() * total), len(sums) - 1), []
            for kernel, p in zip(reversed(cloud.kernels), reversed(places)):
                i, r = divmod(i, kernel.n)
                spot.append(p[r] + (rng.random() - 0.5) * kernel.step)
            out.append(spot[::-1])
        return out
    d, walkers = cloud.dimension, min(count, 400)
    sides = cloud.sides
    now = [[cloud.typical[w % len(cloud.typical)][k] for k in range(d)] for w in range(walkers)]

    def density(rows):
        columns = [_bytes(c) for c in zip(*rows)]
        re, im = cloud.seen(columns)
        return _list(_do("times", _do("size", re, im) if im else _do("times", re, re), cloud._weights(columns, _bytes([1.0] * len(rows)))))
    here, out, size = density(now), [], 1.7 / floats.sqrt(d)
    step = 0
    while len(out) < count:
        new = []
        for row in now:
            jump = size * (1 if step % 5 else 3)
            z = [rng.gauss(0, 1) * jump for _ in range(d)]
            new.append([x + s.scale * c for x, s, c in zip(row, sides, z)])
        inside = [all(s.low < x < s.high for s, x in zip(sides, row)) for row in new]
        there = density([row if ok else old for row, old, ok in zip(new, now, inside)])
        for w in range(walkers):
            if inside[w] and rng.random() * here[w] < there[w]:
                now[w], here[w] = new[w], there[w]
        step += 1
        if step > 150 + 40 * d and step % (15 + 5 * d) == 0:
            out += [list(row) for row in now]
    return out[:count]
