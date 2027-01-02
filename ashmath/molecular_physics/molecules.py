"""Molecules as atoms in space: their shape, how they turn, their symmetry, and how they vibrate."""

from functools import lru_cache

from ..constants import atomic_mass, planck_constant, speed_of_light
from ..core import float_functions as floats
from ..core.functions import pi
from ..core.num import Num
from ..measure_theory.integrating import _rounded
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of, _positive_number
from ..atomic_physics.atoms import SYMBOLS

__all__ = ["Molecule", "PointGroup", "MolecularVibrations"]

# The masses of the most common isotopes, in atomic mass units (AME 2020). Without one, the nearest whole number of a stable one.
MASSES = {"H": "1.00782503190", "D": "2.01410177784", "T": "3.01604928132", "He": "4.00260325413", "Li": "7.0160034342", "Be": "9.012183062", "B": "11.009305167",
          "C": "12", "N": "14.00307400425", "O": "15.99491461926", "F": "18.99840316207", "Ne": "19.9924401753", "Na": "22.98976928195", "Mg": "23.985041689",
          "Al": "26.981538408", "Si": "27.97692653442", "P": "30.97376199768", "S": "31.97207117354", "Cl": "34.968852694", "Ar": "39.96238312204",
          "K": "38.96370648482", "Ca": "39.962590850", "Ti": "47.947940932", "Cr": "51.940504714", "Fe": "55.934935537", "Ni": "57.935341650",
          "Cu": "62.929597119", "Zn": "63.929141776", "Ge": "73.921177760", "As": "74.921594562", "Se": "79.916521761", "Br": "78.918337601", "Kr": "83.911497727", "Mo": "97.905403609",
          "I": "126.904471838", "Xe": "131.904155086", "W": "183.950930916", "Pt": "194.964791719", "Au": "196.966568786", "Hg": "201.970643604", "Pb": "207.976652481",
          "U": "238.050787"}

# Shapes that were measured, in angstrom.
_A = 1.0 / floats.sqrt(3)
_WATER = (0.9584 * floats.sin(floats.radians(104.45 / 2)), 0.9584 * floats.cos(floats.radians(104.45 / 2)))
_AMMONIA = (1.0124 * floats.sin(floats.radians(106.67 / 2)) * 2 / floats.sqrt(3), 1.0124 * floats.sqrt(1 - 4 / 3 * floats.sin(floats.radians(106.67 / 2)) ** 2))


def _ring(symbol, r, n, z=0.0, turn=0.0):
    return [(symbol, r * floats.cos(2 * floats.pi * k / n + turn), r * floats.sin(2 * floats.pi * k / n + turn), z) for k in range(n)]


_KNOWN = {
    "water": [("O", 0, 0, 0), ("H", _WATER[0], 0, _WATER[1]), ("H", -_WATER[0], 0, _WATER[1])],
    "carbon dioxide": [("C", 0, 0, 0), ("O", 0, 0, 1.1600), ("O", 0, 0, -1.1600)],
    "ammonia": [("N", 0, 0, _AMMONIA[1])] + _ring("H", _AMMONIA[0], 3),
    "methane": [("C", 0, 0, 0)] + [("H", 1.087 * _A * a, 1.087 * _A * b, 1.087 * _A * a * b) for a in (1, -1) for b in (1, -1)],
    "benzene": _ring("C", 1.3970, 6) + _ring("H", 1.3970 + 1.0807, 6),
    "ethylene": [("C", 0, 0, a * 0.6695) for a in (1, -1)] + [("H", b * 0.9289, 0, a * 1.2321) for a in (1, -1) for b in (1, -1)],
    "acetylene": [("C", 0, 0, 0.6015), ("C", 0, 0, -0.6015), ("H", 0, 0, 1.6640), ("H", 0, 0, -1.6640)],
    "hydrogen cyanide": [("H", 0, 0, -1.0655), ("C", 0, 0, 0), ("N", 0, 0, 1.1532)],
    "formaldehyde": [("O", 0, 0, 1.2050), ("C", 0, 0, 0), ("H", 0.9429, 0, -0.5876), ("H", -0.9429, 0, -0.5876)],
    "boron trifluoride": [("B", 0, 0, 0)] + _ring("F", 1.3070, 3),
    "sulfur hexafluoride": [("S", 0, 0, 0)] + [("F", *[1.5610 * a if i == k else 0 for i in range(3)]) for k in range(3) for a in (1, -1)],
    "sulfur dioxide": [("S", 0, 0, 0)] + [("O", a * 1.4308 * floats.sin(floats.radians(119.33 / 2)), 0, 1.4308 * floats.cos(floats.radians(119.33 / 2))) for a in (1, -1)],
    "ozone": [("O", 0, 0, 0)] + [("O", a * 1.2717 * floats.sin(floats.radians(116.78 / 2)), 0, 1.2717 * floats.cos(floats.radians(116.78 / 2))) for a in (1, -1)],
    "chloromethane": [("C", 0, 0, 0), ("Cl", 0, 0, 1.7760)] + _ring("H", 1.0278, 3, -0.3432),
}
_KNOWN["ethane"] = [("C", 0, 0, 0.7680), ("C", 0, 0, -0.7680)] + _ring("H", 1.0192, 3, 1.1573) + _ring("H", 1.0192, 3, -1.1573, floats.pi / 3)
_FORMULAS = {"H2O": "water", "CO2": "carbon dioxide", "NH3": "ammonia", "CH4": "methane", "C6H6": "benzene", "C2H4": "ethylene", "C2H2": "acetylene",
             "HCN": "hydrogen cyanide", "CH2O": "formaldehyde", "BF3": "boron trifluoride", "SF6": "sulfur hexafluoride", "SO2": "sulfur dioxide",
             "O3": "ozone", "CH3Cl": "chloromethane", "C2H6": "ethane"}


# ----- small vectors and matrices of floats -----

def _dot(a, b):
    return sum([x * y for x, y in zip(a, b)])


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _unit(a):
    size = floats.sqrt(_dot(a, a))
    return [x / size for x in a]


def _minus(a, b):
    return [x - y for x, y in zip(a, b)]


def _act(M, v):
    return [_dot(row, v) for row in M]


def _times(A, B):
    return [[_dot(row, c) for c in zip(*B)] for row in A]


def _eigen(A):
    """[(eigenvalue, unit vector)] of a symmetric matrix of floats, the smallest first, by Jacobi's method."""
    n = len(A)
    A, V = [list(row) for row in A], [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = sum(A[i][j] ** 2 for i in range(n) for j in range(i))
        if off <= 1e-34 * sum(A[i][i] ** 2 for i in range(n)) or not off:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(A[p][q]) < 1e-300:
                    continue
                t = (A[q][q] - A[p][p]) / (2 * A[p][q])
                t = (1 if t >= 0 else -1) / (abs(t) + floats.sqrt(t * t + 1))
                c = 1 / floats.sqrt(t * t + 1)
                s = t * c
                for M in (A, V):
                    for row in M:
                        row[p], row[q] = c * row[p] - s * row[q], s * row[p] + c * row[q]
                A[p], A[q] = [c * a - s * b for a, b in zip(A[p], A[q])], [s * a + c * b for a, b in zip(A[p], A[q])]
    return sorted(((A[k][k], [row[k] for row in V]) for k in range(n)), key=lambda p: p[0])


def _shown(x, digits=10):
    return _rounded(Num(x), digits)


class Molecule:
    """A molecule, as the places of its atoms.

    Parameters
    ----------
    atoms : str or list
        A name or formula that is known, such as "water" or "CO2" (``Molecule.known()`` lists them), or a list of (symbol, x, y, z) in
        angstrom, 1e-10 m. "D" and "T" are heavy hydrogen.
    masses : list, optional
        The masses in atomic mass units. Without them, those of the most common isotopes.

    Raises
    ------
    ValueError
        If the name or an element isn't known, or two atoms are in the same place.

    See Also
    --------
    DiatomicMolecule : Two atoms, with the levels of their vibration.
    RigidRotor : The levels of a molecule that turns.
    HuckelMolecule : Electrons in flat rings and chains.

    Examples
    --------
    >>> water = Molecule("water")
    >>> round(water.distance(0, 1), 4), round(water.angle(1, 0, 2), 2)
    (0.9584, 104.45)
    >>> water.point_group.name, [round(c.value, 1) for c in water.rotational_constants("1/cm")]
    ('C2v', [27.3, 14.6, 9.5])
    """

    def __init__(self, atoms, masses=None):
        self.name = None
        if isinstance(atoms, str):
            self.name = _FORMULAS.get(atoms, atoms.lower())
            if self.name not in _KNOWN:
                raise ValueError(f"the molecule {atoms!r} isn't known. Molecule.known() lists those that are, and a list of atoms works for all")
            atoms = _KNOWN[self.name]
        atoms = [(a[0], list(a[1]) if len(a) == 2 else list(a[1:])) for a in atoms]
        if not atoms or any(len(p) != 3 for _, p in atoms):
            raise ValueError("each atom is (symbol, x, y, z)")
        self.symbols, self.places = [s for s, _ in atoms], [[float(c) for c in p] for _, p in atoms]
        for s in self.symbols:
            if s not in MASSES and (s not in SYMBOLS or masses is None):
                raise ValueError(f"the mass of {s!r} isn't known, so give masses=")
        self.masses = [Num(MASSES[s]) for s in self.symbols] if masses is None else [_positive_number(m, "a mass") for m in masses]
        if len(self.masses) != len(self.symbols):
            raise ValueError("each atom needs a mass")
        if any(self.distance(i, j) < 1e-6 for i in range(len(atoms)) for j in range(i)):
            raise ValueError("two atoms are in the same place")
        self._group = None

    @staticmethod
    def known():
        """The names of the molecules whose shapes are built in."""
        return sorted(_KNOWN)

    def __repr__(self):
        return f"<{self.name or 'molecule'} {self.formula}>"

    @property
    def formula(self):
        """Such as C2H6: carbon and hydrogen first, and then by the alphabet."""
        for short, name in _FORMULAS.items():
            if name == self.name:
                return short
        counts = {}
        for s in self.symbols:
            counts[s] = counts.get(s, 0) + 1
        order = sorted(counts, key=lambda s: (s != "C", s != "H", s) if "C" in counts else (s != "H", False, s))
        return "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order)

    @property
    def mass(self):
        """The mass of all atoms, in atomic mass units."""
        return sum(self.masses, Num(0))

    def distance(self, i, j):
        """How far two atoms are from each other, in angstrom. Atoms count from 0."""
        d = _minus(self.places[i], self.places[j])
        return _shown(floats.sqrt(_dot(d, d)), 14)

    def angle(self, i, j, k):
        """The angle at atom j between the directions to i and k, in degrees."""
        u, v = _unit(_minus(self.places[i], self.places[j])), _unit(_minus(self.places[k], self.places[j]))
        c = _cross(u, v)
        return _shown(floats.degrees(floats.atan2(floats.sqrt(_dot(c, c)), _dot(u, v))), 12)

    def dihedral(self, i, j, k, m):
        """The angle between the planes of the atoms i, j, k and j, k, m, in degrees, from -180 to 180."""
        b = [_minus(self.places[q], self.places[p]) for p, q in ((i, j), (j, k), (k, m))]
        u, v = _cross(b[0], b[1]), _cross(b[1], b[2])
        return _shown(floats.degrees(floats.atan2(_dot(_cross(u, v), _unit(b[1])), _dot(u, v))), 12)

    def _centered(self):
        m = [float(c) for c in self.masses]
        center = [_dot(m, c) / sum(m) for c in zip(*self.places)]
        return [_minus(p, center) for p in self.places], m

    def _tensor(self):
        places, m = self._centered()
        return [[sum(w * ((_dot(p, p) if i == j else 0.0) - p[i] * p[j]) for w, p in zip(m, places)) for j in range(3)] for i in range(3)]

    def moments_of_inertia(self):
        """The three main moments of inertia, in atomic mass units times square angstroms, the smallest first."""
        values = [v for v, _ in _eigen(self._tensor())]
        return [_shown(v, 12) if v > 1e-10 * max(values[-1], 1e-300) else Num(0) for v in values]

    def is_linear(self):
        """Are all atoms on one line?"""
        return not self.moments_of_inertia()[0]

    def rotational_constants(self, unit="GHz"):
        """A, B and C, the largest first, as frequencies, or wave numbers with unit="1/cm". A linear molecule has only B.

        >>> round(Molecule("CO2").rotational_constants("1/cm")[0].value, 3)
        0.392
        """
        out = []
        for moment in self.moments_of_inertia():
            if moment:
                joules = moment * atomic_mass.value * Num("1e-20")
                value = Num(planck_constant.value) / (8 * pi() ** 2 * joules)
                wave = Quantity(1, unit).si().dimension == Quantity(1, "1/m").si().dimension
                out.append(Quantity(value / (speed_of_light.value if wave else 1), "1/m" if wave else "Hz").to(unit))
        return out[:1] if self.is_linear() else out

    def rotor(self):
        """The RigidRotor with these constants in 1/cm, which has its levels."""
        from .rotation import RigidRotor
        return RigidRotor(*[c.value for c in self.rotational_constants("1/cm")], symmetry_number=self.point_group.rotations)

    @property
    def point_group(self):
        """All rotations and mirrorings that put each atom on one of the same kind, as a `PointGroup`."""
        if self._group is None:
            self._group = PointGroup._of(self)
        return self._group

    def vibrations(self, stretch, bend=None):
        """How the atoms vibrate if springs hold them together.

        Parameters
        ----------
        stretch : dict
            How stiff the bonds are, in N/m: {("O", "H"): 845}. Atoms that are as near as a usual bond count as bound. Pairs of numbers of atoms work too.
        bend : dict, optional
            How stiff the angles are, in J for each square radian and times 1e-18: {("H", "O", "H"): 0.70}.

        Returns
        -------
        MolecularVibrations
            The frequencies, with the motion and the symmetry of each.

        Raises
        ------
        ValueError
            If no bond is found for an entry.

        Examples
        --------
        >>> modes = Molecule("water").vibrations({("O", "H"): 766}, {("H", "O", "H"): 0.645})
        >>> [round(f) for f in modes.frequencies], modes.symmetries              # measured: 1595, 3657, 3756
        ([1594, 3677, 3730], ['A1', 'A1', 'B1'])
        """
        return MolecularVibrations(self, stretch, bend or {})


# ----- symmetry -----

def _same(A, B, small=1e-3):
    return all(abs(a - b) < small for x, y in zip(A, B) for a, b in zip(x, y))


_E = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _det(M):
    return _dot(M[0], _cross(M[1], M[2]))


def _kind(M):
    """(1 for a rotation and -1 for one with a mirror, its angle in turns as (k, n), its axis or None)"""
    d = 1 if _det(M) > 0 else -1
    R = [[d * c for c in row] for row in M]                                   # a mirror is a half turn times an inversion
    c = max(-1.0, min(1.0, (R[0][0] + R[1][1] + R[2][2] - 1) / 2))
    angle = floats.acos(c) / (2 * floats.pi)
    if angle < 1e-4:
        return d, (0, 1), None
    axis = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]]
    if abs(angle - 0.5) < 1e-4:
        columns = [[R[i][j] + (i == j) for i in range(3)] for j in range(3)]
        axis = max(columns, key=lambda v: _dot(v, v))
    axis = _unit(axis)
    first = next(c for c in axis if abs(c) > 1e-3)
    if first < 0:
        axis, angle = [-c for c in axis], 1 - angle
    for n in range(2, 61):
        k = round(angle * n)
        if abs(angle - k / n) < 2e-4:
            return d, (k, n), axis
    raise ValueError("this isn't a symmetry of a molecule")


class PointGroup:
    """The symmetry of a molecule: its name, its operations, and the characters that say how vibrations and orbitals behave.

    You get it from `Molecule.point_group`.

    Parameters
    ----------
    operations : list of Matrix or list
        Orthogonal 3x3 matrices. What they generate is added.

    Raises
    ------
    ValueError
        If they generate more than 200 operations.

    See Also
    --------
    Molecule.point_group : That of a molecule.
    Group.character_table : Characters of any group.

    Notes
    -----
    The names are those of Schoenflies. C3v has a threefold axis and mirrors through it, D6h is a flat hexagon, Td a tetrahedron, Oh an octahedron
    and Ih an icosahedron. Linear molecules have C*v, or D*h if both ends are the same, with infinitely many operations. A name of a representation starts with A
    or B if it has one dimension, E for two and T for three. g and u say if it stays the same under inversion.

    Examples
    --------
    >>> group = Molecule("ammonia").point_group
    >>> group.name, group.order, group.labels()
    ('C3v', 6, ['A1', 'A2', 'E'])
    >>> [Molecule(name).point_group.name for name in ("CO2", "ethane", "benzene", "methane", "SF6")]
    ['D*h', 'D3d', 'D6h', 'Td', 'Oh']
    """

    def __init__(self, operations):
        made = [[[float(c) for c in row] for row in (M.entries if hasattr(M, "entries") else M)] for M in operations]
        found, todo = [_E], list(made)
        for M in made:
            if not _same(_times(M, [list(c) for c in zip(*M)]), _E):
                raise ValueError("an operation must be an orthogonal matrix")
        while todo:
            M = todo.pop()
            if any(_same(M, N) for N in found):
                continue
            found.append(M)
            if len(found) > 200:
                raise ValueError("these operations make too large a group")
            todo += [_times(M, N) for N in made]
        self._set(found, None)

    def _set(self, operations, linear):
        self._operations, self.linear, self._labels = operations, linear, None
        self.name = self._find_name() if linear is None else linear
        return self

    @classmethod
    def _of(cls, molecule):
        places, _ = molecule._centered()
        tolerance = 0.02
        kinds = {}
        for s, m, p in zip(molecule.symbols, molecule.masses, places):
            kinds.setdefault((s, m), []).append(p)

        def fits(M):
            return all(any(floats.sqrt(_dot(_minus(_act(M, p), q), _minus(_act(M, p), q))) < tolerance for q in group)
                       for group in kinds.values() for p in group)
        self = cls.__new__(cls)
        if len(places) == 1:
            return self._set([_E], "K*h")
        far = max(places, key=lambda p: _dot(p, p))
        if all(_dot(_cross(far, p), _cross(far, p)) < 1e-8 * _dot(far, far) for p in places):
            turned = [[-c for c in row] for row in _E]
            return self._set([_E, turned] if fits(turned) else [_E], "D*h" if fits(turned) else "C*v")
        # Two atoms of a small group that aren't on a line with the center fix an operation, up to a mirror.
        best = None
        for group in kinds.values():
            for other in kinds.values():
                for p in group[:1]:
                    for q in other:
                        c = _cross(p, q)
                        if _dot(c, c) > 1e-2 and (best is None or len(group) * len(other) < best[0]):
                            best = len(group) * len(other), p, q, group, other
        _, p, q, group, other = best
        found = []

        def frame(a, b, side):
            x = _unit(a)
            z = _unit(_cross(a, b))
            return [x, _cross(z, x), [side * c for c in z]]
        here = frame(p, q, 1)
        for a in group:
            for b in other:
                if abs(_dot(a, a) - _dot(p, p)) > 0.1 or abs(_dot(b, b) - _dot(q, q)) > 0.1 or abs(_dot(a, b) - _dot(p, q)) > 0.1 or a is b:
                    continue
                for side in (1, -1):
                    there = frame(a, b, side)
                    M = [[sum(there[k][i] * here[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
                    if fits(M) and not any(_same(M, N, 0.05) for N in found):
                        found.append(M)
        found.sort(key=lambda M: not _same(M, _E, 0.05))
        return self._set(found, None)

    def _find_name(self):
        kinds = [_kind(M) for M in self._operations]
        turns = [(k, n, axis) for d, (k, n), axis in kinds if d > 0 and axis]
        inversion = any(d < 0 and axis is None for d, _, axis in kinds)
        mirrors = [axis for d, (_, n), axis in kinds if d < 0 and n == 2]           # the directions across the mirrors
        proper = len(turns) + 1
        if not turns:
            return "Cs" if mirrors else "Ci" if inversion else "C1"
        top = max(n for _, n, _ in turns)
        axes = []
        for _, n, axis in turns:
            if n == top and not any(abs(_dot(axis, a)) > 0.999 for a in axes):
                axes.append(axis)
        if len(axes) > 1 and top > 2:
            letter = {12: "T", 24: "O", 60: "I"}[proper]
            return letter + ("h" if inversion else "d" if mirrors else "")
        main = axes[0]
        across = [axis for _, n, axis in turns if n == 2 and abs(_dot(axis, main)) < 0.01]
        flat = any(abs(_dot(m, main)) > 0.999 for m in mirrors)
        if top == 2 and len(axes) > 1 and mirrors:                                   # D2d and D2h: the main axis is that of S4
            four = [axis for d, (_, n), axis in kinds if d < 0 and n == 4]
            if four:
                return "D2d"
            flat = inversion
        beside = [m for m in mirrors if abs(_dot(m, main)) < 0.01]
        if across:
            return f"D{top}" + ("h" if flat else "d" if beside else "")
        if flat:
            return f"C{top}h"
        if beside:
            return f"C{top}v"
        return f"S{2 * top}" if len(self._operations) > proper else f"C{top}"

    def __repr__(self):
        return f"<point group {self.name}>"

    @property
    def order(self):
        """How many operations there are, or inf for a linear molecule."""
        if self.linear:
            from ..calculus.series import inf
            return inf
        return len(self._operations)

    @property
    def rotations(self):
        """How many of them are rotations, which is the symmetry number of thermodynamics. For linear molecules, 2 if the ends are the same and else 1."""
        return len(self._operations) if self.linear else sum(1 for M in self._operations if _det(M) > 0)

    def operations(self):
        """The operations as matrices."""
        from ..core.matrix import Matrix
        if self.linear:
            raise ValueError("a linear molecule has infinitely many")
        return [Matrix(M) for M in self._operations]

    def _table(self):
        """[(label, its character for each operation)], where pairs of complex ones are put together."""
        if self._labels is None:
            if self.linear:
                raise ValueError("a linear molecule has infinitely many representations")
            self._labels = _labelled(self._operations)
        return self._labels

    def labels(self):
        """The names of the irreducible representations, such as A1 or Eg."""
        return [name for name, _ in self._table()]

    def characters(self, label):
        """The characters of a representation, in the order of operations()."""
        table = dict(self._table())
        if label not in table:
            raise ValueError(f"the representations are {', '.join(table)}")
        return [_shown(c) for c in table[label]]

    def decompose(self, characters):
        """Which irreducible representations are in one with these characters, as {label: how often}.

        >>> group = Molecule("water").point_group
        >>> group.decompose([3 if k == 0 else sum(M[i, i] for i in range(3)) for k, M in enumerate(group.operations())])       # x, y and z
        {'A1': 1, 'B1': 1, 'B2': 1}
        """
        values = [float(c) for c in characters]
        if len(values) != len(self._operations):
            raise ValueError("this needs one character for each operation")
        out = {}
        for name, row in self._table():
            n = _dot(values, row) / _dot(row, row)
            if round(n):
                out[name] = round(n)
        return out

    def _vector(self):
        return [sum(M[i][i] for i in range(3)) for M in self._operations]

    def infrared(self):
        """The representations of vibrations that can take up light: those of x, y and z."""
        return list(self.decompose(self._vector()))

    def raman(self):
        """The representations of vibrations that change scattered light: those of the products of x, y and z."""
        squares = [sum(c * d for row, other in zip(M, zip(*M)) for c, d in zip(row, other)) for M in self._operations]
        return list(self.decompose([(a * a + b) / 2 for a, b in zip(self._vector(), squares)]))


def _labelled(operations):
    return _named_characters(tuple(tuple(tuple(round(c, 9) for c in row) for row in M) for M in operations))


@lru_cache(maxsize=64)
def _named_characters(operations):
    n = len(operations)
    table = []
    for A in operations:
        row = []
        for B in operations:
            C = _times(A, B)
            row.append(min(range(n), key=lambda k: sum(abs(x - y) for p, q in zip(C, operations[k]) for x, y in zip(p, q))))
        table.append(row)
    characters = _characters(table) if n > 1 else [[1.0]]
    return _names(operations, characters)


def _characters(table):
    """The real irreducible characters of a group from its table of products, with pairs of complex ones together (Burnside's method with floats)."""
    n = len(table)
    inverse = [row.index(0) for row in table]
    kinds, place = [], [None] * n
    for x in range(n):
        if place[x] is None:
            members = sorted({table[table[g][x]][inverse[g]] for g in range(n)})
            members = sorted(set(members) | {inverse[m] for m in members})           # a class and its inverse, for real characters
            for m in members:
                place[m] = len(kinds)
            kinds.append(members)
    count = len(kinds)
    # The sums of the classes commute. Their common eigenvectors are the characters.
    weights = [floats.sqrt(2 + 7 * k % 11 + k / 7) for k in range(count)]
    M = [[0.0] * count for _ in range(count)]
    for k, members in enumerate(kinds):
        for j, others in enumerate(kinds):
            for x in members:
                for y in others:
                    i = place[table[x][y]]
                    M[i][j] += weights[k] / floats.sqrt(len(kinds[i]) * len(others)) * 1.0
    M = [[(M[i][j] + M[j][i]) / 2 for j in range(count)] for i in range(count)]
    out = []
    for _, v in _eigen(M):
        row = [v[place[g]] / floats.sqrt(len(kinds[place[g]])) for g in range(n)]
        scale = 1 / row[0]                                                    # first a character with the value 1 at the identity
        row = [c * scale for c in row]
        size = sum(c * c for c in row) / n                                     # 1/degree^2, or twice that for a pair
        degree = floats.sqrt(1 / size)
        if abs(degree - round(degree)) > 1e-6:                                 # two complex ones of the degree d: 2d and the norm 2
            degree *= floats.sqrt(2)
        out.append([c * round(degree) for c in row])
    return out


def _names(operations, characters):
    kinds = [_kind(M) for M in operations]
    inversion = next((k for k, (d, _, axis) in enumerate(kinds) if d < 0 and axis is None), None)
    turns = [(t[1], k, axis) for k, (d, t, axis) in enumerate(kinds) if d > 0 and axis]
    top = max([t[0] for t in turns], default=1)
    main = next((axis for m, _, axis in turns if m == top), None)
    improper = [(t[1], k, axis) for k, (d, t, axis) in enumerate(kinds) if d < 0 and axis and t[1] != 2]
    cubic = top > 2 and sum(1 for m, _, axis in turns if m == 3 and abs(_dot(axis, main)) < 0.999) > 0
    two = [(k, axis) for m, k, axis in turns if m == 2]
    flat = len(two) == 3 and top == 2 and not any(m == 4 for m, _, _ in improper)              # D2 and D2h: three axes that are alike
    if not flat and top == 2 and improper:
        # kinds give S4 as a turn by a quarter with a mirror, here as -1 times a turn
        main = next((axis for m, _, axis in improper if m == 4), main)
    plane = next((k for k, (d, t, axis) in enumerate(kinds) if d < 0 and t[1] == 2 and (main is None or abs(_dot(axis, main)) > 0.999)), None)
    side = [k for k, axis in two if main is not None and abs(_dot(axis, main)) < 0.01]
    upright = [k for k, (d, t, axis) in enumerate(kinds) if d < 0 and t[1] == 2 and main is not None and abs(_dot(axis, main)) < 0.01]
    around = []                                                                 # (angle in turns, operation) of everything around the main axis
    for k, (d, (a, m), axis) in enumerate(kinds):
        if axis and main is not None and abs(_dot(axis, main)) > 0.999:
            turn = a / m if d > 0 else (a / m + 0.5) % 1                         # minus a turn is a mirror and a turn by half more
            if d > 0 or inversion is None:
                around.append((min(turn, 1 - turn), k))
    around = sorted(t for t in around if t[0] > 1e-6)
    marks = []
    for row in characters:
        degree = round(row[0])
        tail = "" if inversion is None else "g" if row[inversion] > 0 else "u"
        if inversion is None and plane is not None and not cubic and main is not None:
            tail = "'" if row[plane] > 0 else "''"
        if main is None and inversion is None and plane is not None:
            tail = "'" if row[plane] > 0 else "''"
        number = ""
        if degree == 1:
            letter = "A"
            if flat:
                values = [round(row[k]) for k, _ in two]
                if min(values) < 0:
                    letter = "B"
                    axis = two[values.index(1)][1]
                    number = str({2: 1, 1: 2, 0: 3}[max(range(3), key=lambda i: abs(axis[i]))])
            elif around and not cubic and row[around[0][1]] < 0:
                letter = "B"
            elif cubic and top == 4 and row[next(k for m, k, _ in turns if m == 4)] < 0 or cubic and top == 3 and any(row[k] < 0 for k in _mirrors(kinds)) and inversion is None:
                number = "2"
            elif cubic and (top == 4 or top == 3 and inversion is None and _mirrors(kinds)):
                number = "1"
            if not flat and not cubic and (side or upright):
                number = "1" if row[(side or upright)[0]] > 0 else "2"
        elif degree == 2:
            letter = "E"
            if around and not cubic:
                turn, k = around[0]
                number = str(round(floats.acos(max(-1.0, min(1.0, row[k] / 2))) / (2 * floats.pi * turn)))
        elif degree == 3:
            letter = "T"
            fours = [k for m, k, _ in turns if m == 4] or [k for m, k, _ in improper if m == 4]
            fives = [k for k, (d, t, _) in enumerate(kinds) if d > 0 and t[1] == 5 and t[0] in (1, 4)]
            if fives:
                number = "1" if row[fives[0]] > 0 else "2"
            elif fours:
                # In Td the operation is minus a quarter turn
                number = "1" if row[fours[0]] > 0 else "2"
        else:
            letter = {4: "G", 5: "H"}.get(degree, f"[{degree}]")
        marks.append([letter, number, tail, row])
    doubles = {(m[1]) for m in marks if m[0] == "E"}
    if len(doubles) < 2:
        for m in marks:
            if m[0] == "E":
                m[1] = ""
    order = {"A": 0, "B": 1, "E": 2, "T": 3, "G": 4, "H": 5}
    marks.sort(key=lambda m: ({"g": 0, "u": 1, "'": 0, "''": 1}.get(m[2], 0), order.get(m[0], 9), m[1]))
    return [(a + b + c, row) for a, b, c, row in marks]


def _mirrors(kinds):
    return [k for k, (d, t, _) in enumerate(kinds) if d < 0 and t[1] == 2]


# ----- vibrations -----

_RADII = {"H": 0.31, "D": 0.31, "T": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39}


class MolecularVibrations:
    """The vibrations of a molecule whose bonds and angles are springs. `Molecule.vibrations` makes it.

    Parameters
    ----------
    molecule : Molecule
        The molecule at rest.
    stretch, bend : dict
        How stiff the bonds and the angles are, see `Molecule.vibrations`.

    Raises
    ------
    ValueError
        If no bond or angle is found for an entry.

    See Also
    --------
    Molecule.vibrations : What the numbers mean.
    infrared_spectrum : The lines in the infrared.

    Notes
    -----
    A molecule with N atoms has 3N - 6 vibrations, or 3N - 5 if it's linear. In each all atoms swing with the same frequency. It takes up infrared light if
    its dipole changes, and is seen in Raman's scattering if it gets easier or harder to polarize. In a molecule with a center no vibration does both.

    Examples
    --------
    >>> modes = Molecule("CO2").vibrations({("C", "O"): 1550}, {("O", "C", "O"): 0.78})
    >>> [(round(f), s) for f, s in zip(modes.frequencies, modes.symmetries)]
    [(672, 'Piu'), (672, 'Piu'), (1282, 'Sigmag+'), (2455, 'Sigmau+')]
    >>> modes.infrared, modes.raman
    ([True, True, False, True], [False, False, True, False])
    """

    def __init__(self, molecule, stretch, bend):
        self.molecule = molecule
        places, m = molecule._centered()
        n = len(places)
        bonds = self._bonds(molecule)
        rows = []                                                              # (stiffness in N/m, the direction in all 3N coordinates)
        for key, k in stretch.items():
            found = [(i, j) for i, j in bonds if self._match(key, (i, j), molecule.symbols)] if isinstance(key[0], str) else [tuple(key)]
            if not found:
                raise ValueError(f"there is no bond {key}")
            for i, j in found:
                u = _unit(_minus(places[i], places[j]))
                row = [0.0] * (3 * n)
                row[3 * i:3 * i + 3], row[3 * j:3 * j + 3] = u, [-c for c in u]
                rows.append((float(k), row))
        near = {i: [b if a == i else a for a, b in bonds if i in (a, b)] for i in range(n)}
        for key, k in bend.items():
            found = [(i, j, q) for j in range(n) for x, i in enumerate(near[j]) for q in near[j][x + 1:] if self._match(key, (i, j, q), molecule.symbols)] \
                if isinstance(key[0], str) else [tuple(key)]
            if not found:
                raise ValueError(f"there is no angle {key}")
            for i, j, q in found:
                rows += [(100 * float(k), row) for row in _bending(places, i, j, q)]                # 1e-18 J/angstrom^2 is 100 N/m
        H = [[0.0] * (3 * n) for _ in range(3 * n)]                            # in N/m
        for k, row in rows:
            for a, x in enumerate(row):
                if x:
                    H[a] = [u + k * x * y for u, y in zip(H[a], row)]
        self._find(H, places, m)

    @classmethod
    def _of(cls, molecule, H):
        """From the matrix of all second derivatives of the energy in N/m. Directions where the energy falls give wave numbers below 0."""
        self = cls.__new__(cls)
        self.molecule = molecule
        self._find(H, *molecule._centered(), signs=True)
        return self

    def _find(self, H, places, m, signs=False):
        self.intensities, n = None, len(places)
        scale = [1 / floats.sqrt(w) for w in m for _ in range(3)]
        H = [[c * s * t for c, t in zip(row, scale)] for row, s in zip(H, scale)]
        # Motions of the whole molecule cost nothing. They are moved away, so that soft vibrations can't mix with them.
        whole = _rigid(places, m)
        if signs:                                                              # and what they have from errors is taken out
            for v in whole:
                H = [_minus(row, [_dot(row, v) * c for c in v]) for row in H]
            H = [list(c) for c in zip(*H)]
            for v in whole:
                H = [_minus(row, [_dot(row, v) * c for c in v]) for row in H]
        top = max([sum(abs(c) for c in row) for row in H] + [1.0])
        for v in whole:
            for a, x in enumerate(v):
                H[a] = [u + 10 * top * x * y for u, y in zip(H[a], v)]
        found = _eigen(H)[:3 * n - len(whole)]
        unit = 1 / (2 * floats.pi * float(speed_of_light.value) * 100) / floats.sqrt(float(atomic_mass.value))
        self.frequencies = [_shown(floats.sqrt(v) * unit, 9) if v > 1e-9 * top else _shown(-floats.sqrt(-v) * unit, 9) if signs and v < -1e-9 * top else Num(0)
                            for v, _ in found]
        self._vectors = [v for _, v in found]
        self._scale = scale
        self.symmetries = self._find_symmetries(places)
        self._active()

    @staticmethod
    def _bonds(molecule):
        out = []
        for i, a in enumerate(molecule.symbols):
            for j in range(i):
                if float(molecule.distance(i, j)) < 1.25 * (_RADII.get(a, 1.4) + _RADII.get(molecule.symbols[j], 1.4)):
                    out.append((j, i))
        return out

    @staticmethod
    def _match(key, atoms, symbols):
        names = tuple(symbols[i] for i in atoms)
        return tuple(key) in (names, names[::-1])

    def __repr__(self):
        return f"<vibrations of {self.molecule.formula}: {', '.join(str(round(f)) for f in self.frequencies)} 1/cm>"

    def _groups(self):
        """Vibrations with the same frequency, as lists of numbers."""
        out = []
        for k, f in enumerate(self.frequencies):
            if out and abs(f - self.frequencies[out[-1][0]]) < Num("1e-5") * (abs(f) + 1):
                out[-1].append(k)
            else:
                out.append([k])
        return out

    def _find_symmetries(self, places):
        group, symbols = self.molecule.point_group, self.molecule.symbols
        out = [None] * len(self.frequencies)
        operations = group._operations
        if group.linear:
            axis = _unit(max(places, key=lambda p: _dot(p, p)))
            for members in self._groups():
                v = self._vectors[members[0]]
                along = sum(_dot(v[3 * i:3 * i + 3], axis) ** 2 for i in range(len(places)))
                name = "Sigma" if along > 0.5 else "Pi"
                if group.name == "D*h":
                    x = self._character(operations[1], members, places, symbols)
                    name += "g" if x > 0 else "u"
                for k in members:
                    out[k] = name + ("+" if along > 0.5 else "")
            return out
        for members in self._groups():
            found = group.decompose([self._character(M, members, places, symbols) for M in operations])
            names = [name for name, count in found.items() for _ in range(count)]
            sizes = {name: round(row[0]) for name, row in group._table()}
            labels = [name for name in names for _ in range(sizes[name])]
            for k, label in zip(members, labels):
                out[k] = label
        return out

    def _character(self, M, members, places, symbols):
        where = []
        for s, p in zip(symbols, places):
            q = _act(M, p)
            where.append(min((i for i, t in enumerate(symbols) if t == s), key=lambda i: _dot(_minus(places[i], q), _minus(places[i], q))))
        total = 0.0
        for k in members:
            v = self._vectors[k]
            for i, j in enumerate(where):
                total += _dot(v[3 * j:3 * j + 3], _act(M, v[3 * i:3 * i + 3]))
        return total

    def _active(self):
        group = self.molecule.point_group
        if group.linear:
            center = group.name == "D*h"
            self.infrared = [not center or s.rstrip("+")[-1] == "u" for s in self.symmetries]
            self.raman = [not center or s.rstrip("+")[-1] == "g" for s in self.symmetries]
        else:
            light, scattered = group.infrared(), group.raman()
            self.infrared, self.raman = [s in light for s in self.symmetries], [s in scattered for s in self.symmetries]

    def motion(self, k):
        """How far each atom moves in the vibration number k, as a list of vectors. The largest has the length 1."""
        from ..core.vector import Vector
        v = [c * s for c, s in zip(self._vectors[_count_of(k, "k")], self._scale)]
        moves = [v[3 * i:3 * i + 3] for i in range(len(v) // 3)]
        size = max(floats.sqrt(_dot(p, p)) for p in moves)
        return [Vector(*[_shown(c / size, 10) if abs(c) > 1e-9 * size else Num(0) for c in p]) for p in moves]

    def zero_point_energy(self):
        """The energy of all vibrations at the absolute zero, half a quantum for each.

        >>> round(Molecule("water").vibrations({("O", "H"): 766}, {("H", "O", "H"): 0.645}).zero_point_energy().value, 3)
        0.558
        """
        wave = sum((f for f in self.frequencies if f > 0), Num(0)) * 50
        return Quantity(wave * planck_constant.value * speed_of_light.value, "J").to("eV")


def _bending(places, i, j, q):
    """The directions in all coordinates that change the angle i-j-q, divided by the lengths. Two of them if it's straight."""
    a, b = _minus(places[i], places[j]), _minus(places[q], places[j])
    r, s = floats.sqrt(_dot(a, a)), floats.sqrt(_dot(b, b))
    u, v = _unit(a), _unit(b)
    c = _cross(u, v)
    if _dot(c, c) < 1e-6:
        helper = [1.0, 0.0, 0.0] if abs(u[0]) < 0.8 else [0.0, 1.0, 0.0]
        first = _unit(_cross(u, helper))
        ways = [(w, w) for w in (first, _cross(u, first))]
    else:
        normal = _unit(c)
        ways = [(_cross(u, normal), [-x for x in _cross(v, normal)])]
    out = []
    for x, y in ways:
        row = [0.0] * (3 * len(places))
        p, t = [e / r for e in x], [e / s for e in y]
        row[3 * i:3 * i + 3], row[3 * q:3 * q + 3] = p, t
        row[3 * j:3 * j + 3] = [-e - f for e, f in zip(p, t)]
        out.append(row)
    return out


def _rigid(places, m):
    """Unit vectors for the motions of the whole molecule, times the roots of the masses."""
    out = []
    for k in range(6):
        v = []
        for p, w in zip(places, m):
            e = [float(i == k % 3) for i in range(3)]
            v += [floats.sqrt(w) * c for c in (e if k < 3 else _cross(e, p))]
        for u in out:
            c = _dot(u, v)
            v = [a - c * b for a, b in zip(v, u)]
        if _dot(v, v) > 1e-8 * sum(m):
            out.append(_unit(v))
    return out
