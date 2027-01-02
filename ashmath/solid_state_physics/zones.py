"""What electrons and vibrations in a crystal share: waves in the Brillouin zone, ways through it, and how many states there are at each energy."""

from itertools import permutations, product

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_quantum_chemistry.integrals import eigen
from ..stochastic_processes.chances import _count_of
from .lattices import _turns, angstrom, combined, CrystalLattice, cross, dot, dual, length, points_within, reduced

__all__ = ["ZonePath", "DensityOfStates"]

TURN = 2 * floats.pi


# ----- matrices -----

def hermitian_values(H):
    """The eigenvalues of a Hermitian matrix of complex numbers, the smallest first."""
    n = len(H)
    if n == 1:
        return [H[0][0].real]
    if n == 2:
        middle, half = (H[0][0].real + H[1][1].real) / 2, (H[0][0].real - H[1][1].real) / 2
        r = floats.sqrt(half * half + H[1][0].real ** 2 + H[1][0].imag ** 2)
        return [middle - r, middle + r]
    size = max([abs(x) for row in H for x in row])
    if all(abs(x.imag) <= 1e-15 * size for row in H for x in row):
        return eigen([[x.real for x in row] for row in H])[0]
    return eigen(_doubled(H))[0][::2]


def _doubled(H):
    """A real matrix that has each eigenvalue twice."""
    return [[x.real for x in row] + [-x.imag for x in row] for row in H] + [[x.imag for x in row] + [x.real for x in row] for row in H]


def hermitian_states(H):
    """(eigenvalues, eigenvectors as rows) of a Hermitian matrix of complex numbers."""
    n = len(H)
    size = max([abs(x) for row in H for x in row]) or 1.0
    if all(abs(x.imag) <= 1e-15 * size for row in H for x in row):
        values, vectors = eigen([[x.real for x in row] for row in H])
        return values, [[complex(x) for x in v] for v in vectors]
    values, rows = eigen(_doubled(H))
    vectors, start = [], 0
    while start < 2 * n:                                     # those with the same value together
        end = start + 2
        while end < 2 * n and values[end] - values[end - 1] < 1e-9 * size:
            end += 2
        left = [[complex(x, y) for x, y in zip(row[:n], row[n:])] for row in rows[start:end]]
        for _ in range((end - start) // 2):
            best = max(left, key=lambda v: sum([x.real ** 2 + x.imag ** 2 for x in v]))
            r = floats.sqrt(sum([x.real ** 2 + x.imag ** 2 for x in best]))
            best = [x / r for x in best]
            vectors.append(best)
            for k, v in enumerate(left):
                c = sum([x.conjugate() * y for x, y in zip(best, v)])
                left[k] = [y - c * x for x, y in zip(best, v)]
        start = end
    return values[::2], vectors


def neat_phase(v):
    """The same vector, turned so that its largest part is above 0."""
    top = max(abs(x) for x in v)
    c = next(x for x in v if abs(x) > top * (1 - 1e-6))
    return [x * (abs(c) / c) for x in v]


# ----- the frame: one, two or three directions -----

def frame(lattice):
    """(three vectors, three sides of the usual cell, number of directions, kind) of a lattice. The directions without one get a vector across the others."""
    if isinstance(lattice, CrystalLattice):
        return lattice._vectors, lattice._cell, 3, lattice.kind
    if not isinstance(lattice, (list, tuple)):
        a = angstrom(lattice, "the length of the cell")
        v = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
        return v, v, 1, "chain"
    v = [[float(_real(x, "a coordinate")) for x in row] if isinstance(row, (list, tuple)) or hasattr(row, "__iter__") else [float(_real(row, "a coordinate"))] for row in lattice]
    d = len(v)
    if not 1 <= d <= 3 or any(len(row) != d for row in v):
        raise ValueError("this needs one vector with one part, two with two, or three with three")
    if d == 3:
        found = CrystalLattice(v)
        return found._vectors, found._cell, 3, None
    v = [row + [0.0] * (3 - d) for row in v]
    far = max(map(length, v))
    if d == 1:
        v.append([0.0, far, 0.0])
    v.append([0.0, 0.0, far])
    if abs(dot(v[0], cross(v[1], v[2]))) < 1e-10 * far * far * min(map(length, v)):
        raise ValueError("the vectors point along the same line")
    return v, v, d, "chain" if d == 1 else None


_NAMED = {
    "chain": ({"X": (0.5, 0, 0)}, "G X"),
    "square": ({"X": (0.5, 0, 0), "M": (0.5, 0.5, 0)}, "G X M G"),
    "rectangular": ({"X": (0.5, 0, 0), "Y": (0, 0.5, 0), "S": (0.5, 0.5, 0)}, "G X S Y G"),
    "flat hexagonal": ({"M": (0.5, 0, 0), "K": (1 / 3, 1 / 3, 0)}, "G M K G"),
    "other flat hexagonal": ({"M": (0.5, 0, 0), "K": (2 / 3, 1 / 3, 0)}, "G M K G"),
    "sc": ({"X": (0.5, 0, 0), "M": (0.5, 0.5, 0), "R": (0.5, 0.5, 0.5)}, "G X M G R X"),
    "fcc": ({"X": (1, 0, 0), "L": (0.5, 0.5, 0.5), "W": (1, 0.5, 0), "K": (0.75, 0.75, 0), "U": (1, 0.25, 0.25)}, "L G X U|K G"),
    "bcc": ({"H": (1, 0, 0), "N": (0.5, 0.5, 0), "P": (0.5, 0.5, 0.5)}, "G H N G P H"),
    "hexagonal": ({"M": (0.5, 0, 0), "K": (1 / 3, 1 / 3, 0), "A": (0, 0, 0.5), "L": (0.5, 0, 0.5), "H": (1 / 3, 1 / 3, 0.5)}, "G M K G A L H A"),
    "tetragonal": ({"X": (0.5, 0, 0), "M": (0.5, 0.5, 0), "Z": (0, 0, 0.5), "R": (0.5, 0, 0.5), "A": (0.5, 0.5, 0.5)}, "G X M G Z R A Z"),
    "orthorhombic": ({"X": (0.5, 0, 0), "Y": (0, 0.5, 0), "Z": (0, 0, 0.5), "S": (0.5, 0.5, 0), "U": (0.5, 0, 0.5), "T": (0, 0.5, 0.5), "R": (0.5, 0.5, 0.5)}, "G X S Y G Z U R T Z"),
}
_NAMED["simple cubic"] = _NAMED["sc"]
_GAMMA = ("G", "Gamma", "gamma", "\u0393")


def _flat_kind(v):
    a, b, c = dot(v[0], v[0]), dot(v[1], v[1]), dot(v[0], v[1])
    if abs(a - b) < 1e-9 * a:
        for share, name in ((0, "square"), (-0.5, "flat hexagonal"), (0.5, "other flat hexagonal")):
            if abs(c - share * a) < 1e-9 * a:
                return name
    return "rectangular" if abs(c) < 1e-9 * floats.sqrt(a * b) else None


class ZonePath:
    """Energies or frequencies along straight ways through the Brillouin zone, as they are drawn in books.

    Attributes
    ----------
    ticks : list of (Num, str)
        The corners of the way: how far they are from the start in 1/angstrom, and their names.
    bands : list of list of (Num, Num)
        For each band the points (distance from the start, energy). A band that jumps over a gap in the way has None there.
    waves : list of Vector
        The wave vector of each point.

    See Also
    --------
    BandStructure.along : Makes one for electrons.
    LatticeVibrations.along : Makes one for vibrations.

    Examples
    --------
    >>> way = TightBinding.neighbors("square", [-1]).along("G X M G", 30)
    >>> [(round(x, 4), name) for x, name in way.ticks]
    [(0, 'G'), (3.1416, 'X'), (6.2832, 'M'), (10.7261, 'G')]
    >>> way.bands[0][0], round(max(E for _, E in way.bands[0]), 9)
    ((0, -4), 4)
    """

    def __init__(self, ticks, waves, distances, rows, label):
        from ..core.vector import Vector
        size = max([abs(x) for row in rows if row for x in row] or [1.0])
        self.ticks = [(_rounded(Num(x), 11, 1), name) for x, name in ticks]
        self.waves = [None if k is None else Vector(*(_rounded(Num(x), 11, 1) for x in k)) for k in waves]
        places = [None if x is None else _rounded(Num(x), 11, 1) for x in distances]
        count = min(len(row) for row in rows if row)
        self.bands = [[None if row is None else (x, _rounded(Num(row[n]), 11, size)) for x, row in zip(places, rows)] for n in range(count)]
        self._label = label

    def __repr__(self):
        return f"<ZonePath {' '.join(name for _, name in self.ticks)}: {len(self.bands)} bands>"

    def plot(self, low=None, high=None, colors=None, **options):
        """A picture of the bands, as a Plot. Without the C++ core there are no plots.

        Parameters
        ----------
        low, high : number, optional
            What part of the energies to show. By default everything.
        colors : list of str, optional
            A color for each band. The last one is for all that follow.
        **options
            For Plot, such as title.

        Returns
        -------
        Plot
            Draw more into it, or call its show().

        Examples
        --------
        >>> TightBinding.neighbors("chain", [-1]).along().plot()
        <2D plot of 5 things>
        """
        from ..plotting import Plot
        values = [float(p[1]) for band in self.bands for p in band if p]
        low = min(values) if low is None else float(_real(low, "low"))
        high = max(values) if high is None else float(_real(high, "high"))
        room = (high - low) * 0.14 or 1.0
        end = float(self.ticks[-1][0])
        settings = {"x": (-0.03 * end, 1.03 * end), "y": (low - room, high + room), "legend": False, "x_label": "", "y_label": self._label}
        settings.update(options)
        p = Plot(**settings)
        for x, name in self.ticks:
            p.points([(x, low - room), (x, high + room)], line=True, size=0.5, width=1, color="#999999")
            p.text(name.replace("G", "\u0393"), x, low - 0.7 * room, dot=False)
        colors = list(colors or ["#1f77b4"])
        for n, band in enumerate(self.bands):
            part = []
            for point in [*band, None]:
                if point is not None:
                    part.append(point)
                elif part:
                    p.points(part, line=True, size=0.5, width=2, color=colors[min(n, len(colors) - 1)])
                    part = []
        return p


def neighbor_shells(vectors, d, places, count):
    """[(i, k, way, steps along the vectors, number of the shell)] for the first shells of neighbors, each pair once. Shells are numbered by distance for all atoms together."""
    found, reach = [], 1.01 * length(reduced(vectors)[0] if d == 3 else min(vectors[:d], key=length))
    while True:
        found = []
        for i, a in enumerate(places):
            for k, b in enumerate(places):
                if k < i:
                    continue
                for cell, p in points_within(vectors, reach, [x - y for x, y in zip(a, b)]):
                    if any(cell[d:]) or i == k and next((c for c in cell if c), 0) <= 0:
                        continue
                    way = [x + y - z for x, y, z in zip(p, b, a)]
                    found.append((i, k, way, cell, length(way)))
        sizes = []
        for r in sorted(x[4] for x in found):
            if not sizes or r - sizes[-1] > 1e-7 * r:
                sizes.append(r)
        if len(sizes) > count:
            break
        reach *= 1.4
    out = []
    for i, k, way, cell, r in found:
        n = next(n for n, x in enumerate(sizes) if abs(x - r) <= 1e-6 * r)
        if n < count:
            out.append((i, k, way, cell, n))
    return out


# ----- how many states at each energy -----

def _pieces(d, n, up):
    """The corners of the triangles (or lines, or tetrahedra) that one small box of the grid falls into, as steps on the grid. Its shortest diagonal is in all of them."""
    flips = min(product((0, 1), repeat=d), key=lambda s: round(length(combined([1 - 2 * x for x in s] + [0] * (3 - d), up)), 9))
    out = []
    for order in permutations(range(d)):
        at = list(flips)
        corners = [tuple(at)]
        for axis in order:
            at[axis] = 1 - at[axis]
            corners.append(tuple(at))
        out.append(corners)
    return out


class DensityOfStates:
    """How many states there are at each energy, or vibrations at each frequency, for one cell of the crystal.

    Notes
    -----
    Each band is known on a grid in the Brillouin zone. Between its points, in lines, triangles or tetrahedra, it's taken as straight, and then every integral is exact (Lehmann and Taut, 1972). The
    error falls with the square of the number of points. Sharp corners (van Hove, 1953) stay sharp. A band that's completely flat has a narrow and very high peak.

    See Also
    --------
    BandStructure.density_of_states : Makes one for electrons.
    LatticeVibrations.density_of_states : Makes one for vibrations.

    Examples
    --------
    >>> dos = TightBinding.neighbors("chain", [-1]).density_of_states()
    >>> round(dos(0), 4), round(1/pi(), 4)                                       # with both spins: 2/(pi*sqrt(4 - E**2))
    (0.3183, 0.3183)
    >>> round(dos.count(0), 9), dos.lowest, dos.highest
    (1, -2, 2)
    """

    def __init__(self, dimension, parts, values, weight, extra=None):
        """parts: {points of a piece: how many}, all together 1. values: for each point the energies. extra: a function of (band, point) to add up too."""
        low, high = min(min(v) for v in values), max(max(v) for v in values)
        count = min(len(v) for v in values)
        self._d, self._span = dimension, max(high - low, abs(high) * 1e-3, 1e-12)
        self._low, self._high, self._weight = low, high, weight
        apart = 1e-7 * self._span
        merged = {}
        for points, share in parts.items():
            for n in range(count):
                corners = sorted((values[p][n], p) for p in points)
                key = (tuple(e for e, _ in corners), None if extra is None else tuple(extra(n, p) for _, p in corners))
                merged[key] = merged.get(key, 0.0) + share
        self._pieces = []
        for (e, a), share in merged.items():
            e, middle = list(e), sum(e) / len(e)
            if any(y - x < apart for x, y in zip(e, e[1:])):
                for k in range(1, len(e)):
                    e[k] = max(e[k], e[k - 1] + apart)
                shift = middle - sum(e) / len(e)
                e = [x + shift for x in e]
            self._pieces.append((e, a, share * weight))
        self._pieces.sort(key=lambda piece: piece[0][0])

    def __repr__(self):
        return f"<DensityOfStates from {float(self.lowest):.5g} to {float(self.highest):.5g}>"

    @property
    def lowest(self):
        """The lowest energy on the grid."""
        return _rounded(Num(self._low), 11, self._span)

    @property
    def highest(self):
        """The highest energy on the grid."""
        return _rounded(Num(self._high), 11, self._span)

    def _at(self, E):
        """(states at E, states below E, sums of the extra parts over the states at E)."""
        d, density, below = self._d, 0.0, 0.0
        extra = [0.0] * len(self._pieces[0][1][0]) if self._pieces[0][1] else []
        for e, a, share in self._pieces:
            if e[0] >= E:
                break
            if e[-1] <= E:
                below += share
                continue
            under = [k for k in range(d + 1) if e[k] < E]
            down = 2 * len(under) > d + 1                       # fewer terms from above
            g = n = 0.0
            parts = [0.0] * (d + 1)                             # how much each corner counts
            for i in ([k for k in range(d + 1) if e[k] >= E] if down else under):
                t, c, rest = abs(E - e[i]), 1.0, 1.0
                steps = [0.0] * (d + 1)
                for j in range(d + 1):
                    if j != i:
                        gap = e[i] - e[j] if down else e[j] - e[i]
                        c /= gap
                        steps[j] = t / gap / d
                        rest -= steps[j]
                steps[i] = rest
                c *= t ** (d - 1)
                g += d * c
                n += c * t
                if a:
                    parts = [x + d * c * y for x, y in zip(parts, steps)]
            density += share * g
            below += share * (1 - n if down else n)
            if a:
                for m in range(len(extra)):
                    extra[m] += share * sum([x * y[m] for x, y in zip(parts, a)])
        return density, below, extra

    def __call__(self, energy):
        """The number of states for each unit of energy and each cell."""
        return _rounded(Num(self._at(float(_real(energy, "the energy")))[0]), 9)

    def count(self, energy):
        """How many states of each cell are below an energy."""
        return _rounded(Num(self._at(float(_real(energy, "the energy")))[1]), 6, self._weight)

    def _level(self, count):
        """(highest energy with fewer states below, lowest energy with more) as floats. They are different if there is a gap."""
        out, small = [], 1e-9 * self._weight
        for aim in (count - small, count + small):
            low, high = self._low - 1e-3 * self._span, self._high + 1e-3 * self._span
            for _ in range(60):
                middle = (low + high) / 2
                if self._at(middle)[1] < aim:
                    low = middle
                else:
                    high = middle
            out.append((low + high) / 2)
        return out

    def energy_with(self, count):
        """The energy that has so many states of each cell below it. In a gap it's the middle.

        >>> TightBinding.neighbors("square", [-1]).density_of_states().energy_with(1)
        0
        """
        count = float(_real(count, "the count"))
        if not 0 <= count <= self._at(self._high + self._span)[1] * (1 + 1e-9):
            raise ValueError("there aren't so many states")
        return _rounded(Num(sum(self._level(count)) / 2), 6, self._span)

    def curve(self, points=300):
        """[(energy, states)] from the lowest energy to the highest, for a plot."""
        points = _count_of(points, "points", 2)
        step = self._span / points
        return [(_rounded(Num(E), 9, self._span), _rounded(Num(self._at(E)[0]), 9)) for E in (self._low + (k + 0.5) * step for k in range(points))]


# ----- everything that has bands -----

_ODD = ((0.1372, 0.2945, 0.4127), (0.3319, -0.0786, 0.2253), (-0.2171, 0.1618, 0.0491))       # places without any symmetry


class Waves:
    """Something with a few numbers for each wave in the Brillouin zone. The subclass has _values(k), which gives them in order."""

    _label, _smallest, _rough = "energy", 1e-9, 12            # _rough: points of the first grid when an edge is looked for

    def _frame(self, lattice):
        self._vectors, self._cell, self._d, self._kind = frame(lattice)
        self._up = [[TURN * x for x in v] for v in dual(self._vectors)]
        self._points = {}
        kind = self._kind or (_flat_kind(self._vectors) if self._d == 2 else None)
        names, self._usual = _NAMED.get(kind, ({}, None))
        rows = [[TURN * x for x in v] for v in dual(self._cell)]
        self._points = {name: combined(c, rows) for name, c in names.items()}
        self._known, self._grids, self._large = None, {}, None

    @property
    def dimension(self):
        """In how many directions the crystal repeats."""
        return self._d

    @property
    def special_points(self):
        """The corners and middles of the Brillouin zone that have a name, as {name: wave vector in 1/angstrom}."""
        return {"G": self._shown([0.0] * 3), **{name: self._shown(k) for name, k in self._points.items()}}

    def _shown(self, k):
        from ..core.vector import Vector
        return Vector(*(_rounded(Num(x), 11, 1) for x in k[:self._d]))

    def _wave(self, k):
        """A name or coordinates as three floats."""
        if isinstance(k, str):
            if k in _GAMMA:
                return [0.0, 0.0, 0.0]
            if k in self._points:
                return list(self._points[k])
            try:
                k = [Num(k)]
            except ValueError:
                raise ValueError(f"{k!r} isn't one of {', '.join(['G', *self._points])}. Give the wave vector itself") from None
        if not hasattr(k, "__iter__"):
            k = [k]
        k = [float(_real(x, "a wave number")) for x in k]
        if len(k) != self._d:
            raise ValueError(f"a wave vector needs {self._d} numbers here")
        return k + [0.0] * (3 - self._d)

    def _size(self):
        """About how large the numbers are, to tell what counts as 0."""
        if self._large is None:
            odd = combined([c if i < self._d else 0.0 for i, c in enumerate(_ODD[0])], self._up)
            self._large = max(abs(x) for k in ([0.0] * 3, odd) for x in self._values(k)) or 1.0
        return self._large

    def _near(self, k):
        """A function like _values that is smooth around k."""
        return self._values

    def along(self, path=None, points=60):
        """The bands along straight ways between points of the Brillouin zone.

        Parameters
        ----------
        path : str or list, optional
            Names such as "G X M G", where G is the middle, with | where the way is interrupted. Or a list of names and wave vectors. By default the usual way for the lattice.
        points : int, optional
            How many points the longest part gets.

        Returns
        -------
        ZonePath
            The bands. Its plot() draws them.

        Raises
        ------
        ValueError
            If a name isn't known.
        """
        points = _count_of(points, "points", 1)
        if path is None:
            path = self._usual
            if path is None:
                raise ValueError("this lattice has no usual path, so give one")
        if isinstance(path, str):
            path = [part.split("|") for part in path.split()]
        else:
            path = [[p] for p in path]
        corners = [[(self._wave(p), ("G" if p in _GAMMA else p) if isinstance(p, str) else f"({', '.join(f'{float(Num(x)):.3g}' for x in (p if hasattr(p, '__iter__') else [p]))})")
                    for p in part] for part in path]
        if len(corners) < 2 or any(len(part) > 2 for part in corners):
            raise ValueError("a path needs two points or more, and at most two names with | between them")
        ways = [(a[-1][0], b[0][0]) for a, b in zip(corners, corners[1:])]
        longest = max(length([y - x for x, y in zip(a, b)]) for a, b in ways)
        if not longest:
            raise ValueError("the path has no length")
        ticks, waves, distances, rows, far = [(0.0, corners[0][-1][1])], [corners[0][-1][0]], [0.0], [self._values(corners[0][-1][0])], 0.0
        for (a, b), part in zip(ways, corners[1:]):
            far_here = length([y - x for x, y in zip(a, b)])
            count = max(1, round(points * far_here / longest))
            for k in range(1, count + 1):
                waves.append([x + (y - x) * k / count for x, y in zip(a, b)])
                distances.append(far + far_here * k / count)
                rows.append(self._values(waves[-1]))
            far += far_here
            ticks.append((far, "|".join(name for _, name in part)))
            if len(part) == 2:
                for values, x in ((waves, None), (distances, None), (rows, None), (waves, part[1][0]), (distances, far), (rows, self._values(part[1][0]))):
                    values.append(x)
        return ZonePath(ticks, [k and k[:self._d] for k in waves], distances, rows, self._label)

    # ----- grids -----

    def _symmetries(self):
        """Whole-number matrices that change the coordinates of a wave but not its energies. They are found by trying those of the lattice."""
        if self._known is None:
            odd = [combined([c if i < self._d else 0.0 for i, c in enumerate(k)], self._up) for k in _ODD]
            right = [self._values(k) for k in odd]
            size = max(abs(x) for v in right for x in v) or 1.0
            self._known = []
            for R in _turns(tuple(map(tuple, self._vectors))):
                M = [[dot(a, [dot(row, b) for row in R]) / TURN for b in self._up] for a in self._vectors]
                M = [[round(x) for x in row] for row in M]
                if any(M[i][k] for i in range(3) for k in range(3) if (i < self._d) != (k < self._d)) or any(M[i][i] != 1 for i in range(self._d, 3)):
                    continue
                if all(max(abs(x - y) for x, y in zip(self._values([dot(row, k) for row in R]), v)) < 1e-8 * size for k, v in zip(odd, right)):
                    self._known.append((M, R))
        return self._known

    def _grid(self, n):
        """(number of the really different point for each place on the grid, the waves of those, {points of a piece: its share})."""
        if n not in self._grids:
            d, turns = self._d, [M for M, _ in self._symmetries()]
            which, waves = {}, []
            for c in product(range(n), repeat=d):
                if c not in which:
                    for M in turns:
                        which[tuple(sum([M[i][k] * c[k] for k in range(d)]) % n for i in range(d))] = len(waves)
                    near = [x / n - round(x / n) for x in c] + [0.0] * (3 - d)
                    waves.append(combined(near, self._up))
            parts = {}
            pieces = _pieces(d, n, self._up)
            share = 1.0 / (len(pieces) * n ** d)
            for c in product(range(n), repeat=d):
                for corners in pieces:
                    key = tuple(sorted([which[tuple((x + s) % n for x, s in zip(c, step))] for step in corners]))
                    parts[key] = parts.get(key, 0.0) + share
            self._grids[n] = waves, parts, [self._values(k) for k in waves]
        return self._grids[n]

    def _points_for(self, points):
        return _count_of(points, "points", 2) if points is not None else {1: 600, 2: 60, 3: 16}[self._d]

    def _few_points(self, points):
        return _count_of(points, "points", 2) if points is not None else {1: 150, 2: 16, 3: self._rough}[self._d]

    # ----- slopes and edges -----

    def _step(self):
        return 2e-3 * min(length(b) for b in self._up[:self._d])

    def _slope(self, f, k, n):
        """The gradient of band n by differences."""
        h, out = self._step() / 20, []
        for i in range(self._d):
            at = [f([x + s * h * (i == j) for j, x in enumerate(k)])[n] for s in (-2, -1, 1, 2)]
            out.append((at[0] - 8 * at[1] + 8 * at[2] - at[3]) / (12 * h))
        return out

    def _curvature(self, f, k, n, direction=None):
        """The second derivatives of band n, or the one along a direction."""
        h, d = self._step(), self._d
        middle = f(k)[n]

        def second(way):
            a, b = (sum(f([x + s * c * h * w for x, w in zip(k, way)])[n] for s in (-1, 1)) - 2 * middle for c in (1, 2))
            return (16 * a - b) / (12 * h * h)
        if direction is not None:
            return second(direction)
        axes = [[float(i == j) for j in range(3)] for i in range(d)]
        own = [second(a) for a in axes]
        out = [[0.0] * d for _ in range(d)]
        for i in range(d):
            out[i][i] = own[i]
            for j in range(i):
                out[i][j] = out[j][i] = (second([x + y for x, y in zip(axes[i], axes[j])]) - own[i] - own[j]) / 2
        return out

    def _edge(self, n, sign, points):
        """(the lowest sign*energy of band n, its wave), from the best points of a grid downhill."""
        waves, _, values = self._grid(points)
        starts = sorted(range(len(waves)), key=lambda k: (round(sign * values[k][n], 9), dot(waves[k], waves[k])))[:3]
        found = []
        for start in starts:
            k, h = waves[start], max(map(length, self._up[:self._d])) / points
            for _ in range(3):                               # again, if there is a better function around the place that was found
                f = self._near(k)
                k, best = self._downhill(lambda q: sign * f(q)[n], k, h)
                if abs(sign * self._values(k)[n] - best) < 1e-12 * max(1.0, abs(best)):
                    break
                h /= 8
            found.append((best, k))
        best = min(v for v, _ in found)
        return min((x for x in found if x[0] < best + self._smallest), key=lambda x: dot(x[1], x[1]))

    def _downhill(self, f, k, h):
        """(place, value) of the lowest f around k, with steps of length h at first."""
        best = f(k)
        axes = [[float(i == j) for j in range(3)] for i in range(self._d)]
        for _ in range(60):
            if h <= 1e-7:
                break
            around = [(f([x + s * h * a for x, a in zip(k, axis)]), s, i) for i, axis in enumerate(axes) for s in (-1, 1)]
            value, s, i = min(around)
            steps = [[s * h * a for a in axes[i]]] if value < best else []
            slope = [(around[2 * i + 1][0] - around[2 * i][0]) / (2 * h) for i in range(self._d)]
            steps.append(self._newton(f, k, h, slope, best, around))
            tried = [(f([x + c for x, c in zip(k, step)]), step) for step in steps if step]
            value, step = min(tried, default=(best, None), key=lambda t: t[0])
            if value < best - 1e-13 * max(1.0, abs(best)):
                k, best = [x + c for x, c in zip(k, step)], value
                h = min(h, max(length(step), h / 8))
            elif len(steps) == 1 and steps[0] and length(steps[0]) < 1e-7:
                break                                         # all around is higher, and the parabola has its bottom here
            else:
                h /= 8
        return k, best

    def _newton(self, f, k, h, slope, best, around):
        """The step to where a parabola through the points around k has its bottom, or None."""
        d = self._d
        H = [[0.0] * d for _ in range(d)]
        for i in range(d):
            H[i][i] = (around[2 * i][0] + around[2 * i + 1][0] - 2 * best) / (h * h)
            for j in range(i):
                both = f([x + h * ((m == i) + (m == j)) for m, x in enumerate(k)])
                H[i][j] = H[j][i] = (both - around[2 * i + 1][0] - around[2 * j + 1][0] + best) / (h * h)
        values, vectors = eigen(H) if d > 1 else ([H[0][0]], [[1.0]])
        if values[0] <= 1e-9 * abs(values[-1]):
            return None
        step = [0.0] * 3
        for v, e in zip(vectors, values):
            c = -dot([*slope, 0.0, 0.0][:3], [*v, 0.0, 0.0][:3]) / e
            for i in range(d):
                step[i] += c * v[i]
        return step if length(step) < 10 * h else None
