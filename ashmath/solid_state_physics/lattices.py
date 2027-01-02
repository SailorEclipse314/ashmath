"""Lattices: points that repeat forever in space, their mirror image in the space of waves, and the cells around the points."""

from functools import lru_cache
from itertools import combinations, product

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of

__all__ = ["CrystalLattice", "LatticeCell"]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def combined(c, vectors):
    return [sum([x * v[i] for x, v in zip(c, vectors)]) for i in range(3)]


def length(a):
    return floats.sqrt(dot(a, a))


def dual(vectors):
    """The vectors b with a_i.b_k = 1 for i = k and 0 otherwise."""
    a, b, c = vectors
    V = dot(a, cross(b, c))
    return [[x / V for x in cross(*pair)] for pair in ((b, c), (c, a), (a, b))]


def number(x, digits=11, size=None):
    return _rounded(Num(x), digits, size)


def angstrom(x, what="a length"):
    """A length as a number of angstroms. Plain numbers are in angstroms already."""
    if isinstance(x, str):
        try:
            x = Num(x)
        except ValueError:
            x = Quantity(x)
    out = float(Num(x.to("angstrom").value) if isinstance(x, Quantity) else _real(x, what))
    if out <= 0:
        raise ValueError(f"{what} must be above 0")
    return out


def reduced(vectors):
    """Short vectors for the same lattice, by taking away from the longest what makes it shorter."""
    v = [list(x) for x in vectors]
    while True:
        v.sort(key=lambda x: dot(x, x))
        a, b, c = v
        best = min(([z + i * x + k * y for x, y, z in zip(a, b, c)] for i, k in product(range(-2, 3), repeat=2)), key=lambda x: dot(x, x))
        t = round(dot(a, b) / dot(a, a))
        small = [y - t * x for x, y in zip(a, b)]
        if dot(best, best) < dot(c, c) * (1 - 1e-12):
            v[2] = best
        elif dot(small, small) < dot(b, b) * (1 - 1e-12):
            v[1] = small
        else:
            return v


def points_within(vectors, radius, middle=(0.0, 0.0, 0.0)):
    """[(whole numbers, place)] of all lattice points at most `radius` from `middle`."""
    up = dual(vectors)
    ranges = []
    for b in up:
        center, reach = dot(b, middle), radius * length(b)
        ranges.append(range(floats.ceil(center - reach - 1e-9), floats.floor(center + reach + 1e-9) + 1))
    out, limit = [], radius * radius * (1 + 1e-10)
    for i, k in product(ranges[0], ranges[1]):
        start = [i * x + k * y for x, y in zip(vectors[0], vectors[1])]
        for m in ranges[2]:
            p = [x + m * y for x, y in zip(start, vectors[2])]
            if sum([(x - y) ** 2 for x, y in zip(p, middle)]) <= limit:
                out.append(((i, k, m), p))
    return out


class LatticeCell:
    """All places that are closer to one lattice point than to any other: the cell of Wigner and Seitz, or the first Brillouin zone.

    Attributes
    ----------
    vertices : list of Vector
        The corners.
    faces : list of list of int
        The corners of each side, in order around it.
    volume : Num
        The volume.

    See Also
    --------
    CrystalLattice.brillouin_zone : Makes one.

    Examples
    --------
    >>> zone = CrystalLattice("fcc", 1).brillouin_zone()
    >>> zone.shape(), zone.contains([0, 0, 6]), zone.contains([0, 0, 7])
    ('14 sides, 24 corners', True, False)
    """

    def __init__(self, vectors):
        self._vectors = v = reduced(vectors)
        reach = 2 * length(v[2])
        planes = [p for _, p in points_within(v, reach) if dot(p, p) > 1e-12 * reach ** 2]
        # only those points matter whose middle is closest to 0 and to them alone
        planes = [p for p in planes if all(dot(p, q) <= dot(q, q) * (1 - 1e-9) for q in planes if q is not p)]
        size = length(v[0])
        corners, sides = [], [set() for _ in planes]
        for i, k, m in combinations(range(len(planes)), 3):
            a, b, c = planes[i], planes[k], planes[m]
            V = dot(a, cross(b, c))
            if abs(V) < 1e-9 * size ** 3:
                continue
            x = [(dot(a, a) * p + dot(b, b) * q + dot(c, c) * r) / (2 * V) for p, q, r in zip(cross(b, c), cross(c, a), cross(a, b))]
            if any(dot(x, p) > dot(p, p) / 2 * (1 + 1e-9) for p in planes):
                continue
            for n, y in enumerate(corners):
                if sum((s - t) ** 2 for s, t in zip(x, y)) < 1e-14 * size ** 2:
                    break
            else:
                n = len(corners)
                corners.append(x)
            for side in (i, k, m):
                sides[side].add(n)
        self._planes, self.faces, volume = planes, [], 0.0
        for p, side in zip(planes, sides):
            middle = [x / 2 for x in p]
            first = [x - y for x, y in zip(corners[min(side)], middle)]
            second = cross(p, first)
            first, second = ([x / length(w) for x in w] for w in (first, second))
            around = sorted(side, key=lambda n: floats.atan2(dot(second, [x - y for x, y in zip(corners[n], middle)]), dot(first, [x - y for x, y in zip(corners[n], middle)])))
            self.faces.append(around)
            for a, b in zip(around, around[1:] + around[:1]):
                volume += abs(dot(middle, cross(corners[a], corners[b]))) / 6
        from ..core.vector import Vector
        self._corners = corners
        self.vertices = [Vector(*(number(x, 11, size) for x in c)) for c in corners]
        self.volume = number(volume)

    def __repr__(self):
        return f"<LatticeCell: {self.shape()}>"

    def shape(self):
        """How many sides and corners it has, as text."""
        return f"{len(self.faces)} sides, {len(self.vertices)} corners"

    def edges(self):
        """The pairs of corners with an edge between them."""
        return sorted({(min(a, b), max(a, b)) for face in self.faces for a, b in zip(face, face[1:] + face[:1])})

    def contains(self, place):
        """Whether a place is in the cell or on its edge."""
        x = [float(_real(c, "a coordinate")) for c in place]
        return all(dot(x, p) <= dot(p, p) / 2 * (1 + 1e-10) for p in self._planes)

    def moved_in(self, place):
        """The place in this cell that is the same one, up to a lattice vector.

        >>> CrystalLattice("sc", 1).wigner_seitz_cell().moved_in([2.25, 0, -0.9])
        Vector(0.25, 0, 0.1)
        """
        from ..core.vector import Vector
        x = [float(_real(c, "a coordinate")) for c in place]
        x = [c - s for c, s in zip(x, combined([round(dot(x, b)) for b in dual(self._vectors)], self._vectors))]
        while True:
            for p in self._planes:
                if dot(x, p) > dot(p, p) / 2 * (1 + 1e-10):
                    x = [a - b for a, b in zip(x, p)]
                    break
            else:
                return Vector(*(number(c, 11, length(self._vectors[0])) for c in x))


_SYSTEMS = {48: "cubic", 24: "hexagonal", 16: "tetragonal", 12: "trigonal", 8: "orthorhombic", 4: "monoclinic", 2: "triclinic"}
_CENTERED = {"primitive": [(1, 0, 0), (0, 1, 0), (0, 0, 1)], "body": [(-0.5, 0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, -0.5)],
             "face": [(0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)], "base": [(0.5, 0.5, 0), (-0.5, 0.5, 0), (0, 0, 1)]}
_KINDS = {"sc": ("cubic", "primitive"), "simple cubic": ("cubic", "primitive"), "bcc": ("cubic", "body"), "fcc": ("cubic", "face"),
          "hexagonal": ("hexagonal", "primitive"), "tetragonal": ("tetragonal", "primitive"), "bct": ("tetragonal", "body"),
          "orthorhombic": ("orthorhombic", "primitive"), "base-centered orthorhombic": ("orthorhombic", "base"),
          "body-centered orthorhombic": ("orthorhombic", "body"), "face-centered orthorhombic": ("orthorhombic", "face"),
          "rhombohedral": ("rhombohedral", "primitive"), "monoclinic": ("monoclinic", "primitive"), "base-centered monoclinic": ("monoclinic", "base"),
          "triclinic": ("triclinic", "primitive")}


class CrystalLattice:
    """Points that repeat in three directions.

    Parameters
    ----------
    kind : str or list
        One of the 14 kinds of Bravais: "sc", "bcc", "fcc", "hexagonal", "rhombohedral", "tetragonal", "bct", "orthorhombic", "base-centered orthorhombic",
        "body-centered orthorhombic", "face-centered orthorhombic", "monoclinic", "base-centered monoclinic" or "triclinic". Or a list of any three vectors.
    a, b, c : number, str or Quantity, optional
        The lengths of the sides of the usual cell, in angstrom. Those that must be equal to `a` can be left out.
    alpha, beta, gamma : number, str or Quantity, optional
        The angles between b and c, a and c, a and b, in radians or with a unit such as "103 deg". Only for those kinds whose angles can change.

    Raises
    ------
    ValueError
        If the kind isn't known, a side or angle is missing, or the vectors lie in a plane.

    See Also
    --------
    Crystal : With atoms on it.
    LatticeCell : The cells around the points.

    Notes
    -----
    ``vectors`` is a smallest cell, and ``cell`` the usual one with the right angles. Numbers of planes (h k l) always belong to the usual one. Waves use 2*pi: ``exp(i*k.r)`` is 1 on all
    points for each k of the reciprocal lattice. Everything is worked out with ordinary 16-digit numbers.

    Examples
    --------
    >>> copper = CrystalLattice("fcc", "3.615")
    >>> copper.neighbors(3)                                                     # how far, and how many
    [(2.556191014, 12), (3.615, 6), (4.4274527101, 24)]
    >>> copper.volume, round(copper.packing_fraction(), 4), copper.system()
    (11.810408344, 0.7405, 'cubic')
    """

    def __init__(self, kind, a=None, b=None, c=None, alpha=None, beta=None, gamma=None):
        if not isinstance(kind, str):
            vectors = [[float(_real(x, "a coordinate")) for x in v] for v in kind]
            if len(vectors) != 3 or any(len(v) != 3 for v in vectors):
                raise ValueError("this needs three vectors with three parts")
            self._set(vectors, vectors, None)
            return
        if kind not in _KINDS:
            raise ValueError(f"{kind!r} isn't one of {', '.join(_KINDS)}")
        system, centered = _KINDS[kind]
        needs = {"cubic": "a", "hexagonal": "ac", "tetragonal": "ac", "orthorhombic": "abc", "rhombohedral": "a", "monoclinic": "abc", "triclinic": "abc"}[system]
        angles = {"rhombohedral": ("alpha",), "monoclinic": ("beta",), "triclinic": ("alpha", "beta", "gamma")}.get(system, ())
        given = {"a": a, "b": b, "c": c, "alpha": alpha, "beta": beta, "gamma": gamma}
        for name in (*needs, *angles):
            if given[name] is None:
                raise ValueError(f"a {kind} lattice needs {name}")
        for name, x in given.items():
            if x is not None and name not in (*needs, *angles):
                raise ValueError(f"a {kind} lattice has no {name} of its own")
        a = angstrom(a, "a")
        b = angstrom(b, "b") if "b" in needs else a
        c = angstrom(c, "c") if "c" in needs else a
        right = floats.pi / 2
        x, y, z = {"cubic": (right,) * 3, "tetragonal": (right,) * 3, "orthorhombic": (right,) * 3, "hexagonal": (right, right, 2 * floats.pi / 3)}.get(system) or \
            ((_turn(alpha),) * 3 if system == "rhombohedral" else (right, _turn(beta), right) if system == "monoclinic" else (_turn(alpha), _turn(beta), _turn(gamma)))
        if system in ("cubic", "tetragonal", "orthorhombic"):
            cell = [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
        else:
            cx, cy = floats.cos(y), (floats.cos(x) - floats.cos(y) * floats.cos(z)) / floats.sin(z)
            if cx * cx + cy * cy >= 1 - 1e-12:
                raise ValueError("there is no cell with these angles")
            cell = [[a, 0.0, 0.0], [b * floats.cos(z), b * floats.sin(z), 0.0], [c * cx, c * cy, c * floats.sqrt(1 - cx * cx - cy * cy)]]
        self._set([combined(v, cell) for v in _CENTERED[centered]], cell, kind)

    def _set(self, vectors, cell, kind):
        self._vectors, self._cell, self.kind = vectors, cell, kind
        if abs(dot(vectors[0], cross(vectors[1], vectors[2]))) < 1e-10 * length(vectors[0]) * length(vectors[1]) * length(vectors[2]):
            raise ValueError("the three vectors lie in a plane")

    @classmethod
    def _of(cls, vectors, cell):
        made = cls.__new__(cls)
        made._set(vectors, cell, None)
        return made

    def __repr__(self):
        return f"<CrystalLattice: {self.kind or self.system()}, {float(self.volume):.5g} for each point>"

    def _shown(self, rows):
        from ..core.vector import Vector
        size = max(map(length, rows))
        return [Vector(*(number(x, 12, size) for x in v)) for v in rows]

    @property
    def vectors(self):
        """Three vectors of a smallest cell, in angstrom."""
        return self._shown(self._vectors)

    @property
    def cell(self):
        """The three sides of the usual cell, in angstrom."""
        return self._shown(self._cell)

    @property
    def volume(self):
        """The volume for each lattice point, in cubic angstrom."""
        return number(abs(dot(self._vectors[0], cross(self._vectors[1], self._vectors[2]))))

    def reciprocal(self):
        """The lattice of the waves that are the same on all points, in 1/angstrom.

        >>> zone = CrystalLattice("bcc", 2).reciprocal()
        >>> len(zone.neighbors(1)) and zone.neighbors(1)[0][1]                      # of a bcc lattice it's fcc
        12
        """
        return CrystalLattice._of(*([[2 * floats.pi * x for x in v] for v in dual(rows)] for rows in (self._vectors, self._cell)))

    def points(self, radius):
        """All points up to this distance from the one at 0, the closest first, in angstrom."""
        radius = angstrom(radius, "the radius")
        found = sorted((p for _, p in points_within(reduced(self._vectors), radius)), key=lambda p: (round(dot(p, p), 9), p))
        return self._shown(found) if len(found) > 1 else found and [self._shown([[1.0, 0, 0], found[0]])[1]]

    def neighbors(self, count=3):
        """The first shells of points around one as [(distance, how many)]."""
        count = _count_of(count, "count", 1)
        short = reduced(self._vectors)
        reach = length(short[0]) * 1.5
        while True:
            shells = _shells([length(p) for _, p in points_within(short, reach)])
            if len(shells) > count:
                return [(number(r), n) for r, n in shells[:count]]
            reach *= 1.4

    def packing_fraction(self):
        """How much of space balls fill that are as large as possible."""
        r = float(self.neighbors(1)[0][0]) / 2
        return number(4 / 3 * floats.pi * r ** 3 / float(self.volume))

    def _normal(self, hkl):
        if len(hkl) != 3 or any(int(x) != x for x in hkl) or not any(hkl):
            raise ValueError("a plane needs three whole numbers that aren't all 0")
        return combined([int(x) for x in hkl], dual(self._cell))

    def plane_spacing(self, h, k, l):
        """The distance between the planes (h k l) of the usual cell, in angstrom.

        >>> CrystalLattice("fcc", 4).plane_spacing(2, 0, 0)
        2
        """
        return number(1 / length(self._normal((h, k, l))))

    def plane_angle(self, first, second):
        """The angle between two planes, each as (h, k, l), in radians.

        >>> round(CrystalLattice("sc", 1).plane_angle((1, 0, 0), (1, 1, 1)) * 180/pi(), 3)
        54.736
        """
        a, b = self._normal(first), self._normal(second)
        return number(floats.acos(max(-1.0, min(1.0, dot(a, b) / (length(a) * length(b))))))

    def wigner_seitz_cell(self):
        """All places that are closest to one point."""
        return LatticeCell(self._vectors)

    def brillouin_zone(self):
        """The same for the reciprocal lattice, in 1/angstrom: all waves that are really different."""
        return LatticeCell(self.reciprocal()._vectors)

    def symmetries(self):
        """All rotations and mirrors that put the lattice on itself, as matrices.

        >>> [len(CrystalLattice(*lattice).symmetries()) for lattice in (("fcc", 1), ("hexagonal", 1, None, 2), ("orthorhombic", 1, 2, 3))]
        [48, 24, 8]
        """
        from ..core.matrix import Matrix
        return [Matrix([[number(x, 11, 1) for x in row] for row in M]) for M in _turns(tuple(map(tuple, self._vectors)))]

    def system(self):
        """Its crystal system by its symmetry: "cubic", "hexagonal", "trigonal", "tetragonal", "orthorhombic", "monoclinic" or "triclinic"."""
        return _SYSTEMS[len(_turns(tuple(map(tuple, self._vectors))))]


def _shells(distances):
    """[(distance, how many)] from distances, without 0."""
    out = []
    for r in sorted(distances):
        if r < 1e-9:
            continue
        if out and r - out[-1][0] < 1e-7 * r:
            out[-1][1] += 1
        else:
            out.append([r, 1])
    return [tuple(x) for x in out]


@lru_cache(maxsize=256)
def _turns(vectors):
    """The matrices that keep all lengths and put the lattice on itself."""
    v = reduced(vectors)
    size = dot(v[2], v[2])
    points = [p for _, p in points_within(v, length(v[2]) * (1 + 1e-7))]
    fits = [[p for p in points if abs(dot(p, p) - dot(x, x)) < 1e-7 * size] for x in v]
    up, out = dual(v), []
    for a in fits[0]:
        for b in fits[1]:
            if abs(dot(a, b) - dot(v[0], v[1])) < 1e-7 * size:
                for c in fits[2]:
                    if abs(dot(a, c) - dot(v[0], v[2])) < 1e-7 * size and abs(dot(b, c) - dot(v[1], v[2])) < 1e-7 * size:
                        out.append([[sum(new[i] * d[k] for new, d in zip((a, b, c), up)) for k in range(3)] for i in range(3)])
    return out


def _turn(x):
    from ..nuclear_physics.reactions import _angle
    out = float(_angle(x))
    if not 0 < out < floats.pi:
        raise ValueError("an angle must be above 0 and below 180 degrees")
    return out
